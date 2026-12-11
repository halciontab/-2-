"""동결한 두 모델을 보류 테스트에서 평가하고 해석 자료를 저장한다."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.experiment import FEATURE_SETS, build_model, make_features
from src.prepare_data import GROUP_LABELS, LEAGUE_TO_GROUP, SEED


CLASSES = tuple(range(len(GROUP_LABELS)))
ID = "GameID"
TARGET = "SkillGroup"
CASE_FEATURES = ("APM", "ActionLatency", "GapBetweenPACs", "SelectByHotkeys")
PERMUTATION_REPEATS = 10


def _check_ids(frame, name):
    ids = frame[ID]
    if ids.isna().any() or ids.duplicated().any() or not pd.api.types.is_integer_dtype(ids):
        raise ValueError(f"{name}의 GameID는 결측과 중복이 없는 정수여야 합니다.")


def _check_id_order(expected, observed, name):
    _check_ids(observed, name)
    if set(expected[ID]) != set(observed[ID]):
        raise ValueError(f"{name}의 GameID 목록이 test.csv와 다릅니다.")
    if not np.array_equal(expected[ID], observed[ID]):
        raise ValueError(f"{name}의 GameID 순서가 test.csv와 다릅니다.")


def _check_groups(values, name, require_all=True):
    if not pd.api.types.is_integer_dtype(values) or not set(values).issubset(CLASSES):
        raise ValueError(f"{name}의 SkillGroup 값은 0, 1, 2 정수 중 하나여야 합니다.")
    if require_all and set(values) != set(CLASSES):
        raise ValueError(f"{name}에서 관측 그룹이 누락되었습니다.")


def validate_submission(submission, sample):
    """제출의 열, 식별자와 순서, 예측 값이 샘플 형식을 따르는지 확인한다."""
    for name, frame in (("submission.csv", submission), ("sample_submission.csv", sample)):
        if list(frame.columns) != [ID, TARGET]:
            raise ValueError(f"{name}의 열은 GameID, SkillGroup 순서여야 합니다.")
    _check_ids(sample, "sample_submission.csv")
    _check_id_order(sample, submission, "submission.csv")
    _check_groups(submission[TARGET], "submission.csv", require_all=False)


def _load_freeze(processed, tables, freeze_name="model_selection.json"):
    freeze = json.loads((tables / freeze_name).read_text(encoding="utf-8"))
    if freeze["seed"] != SEED:
        raise ValueError("동결 실험과 데이터 시드가 다릅니다.")
    for filename, key in (("train.csv", "train_sha256"), ("split_manifest.csv", "manifest_sha256")):
        digest = hashlib.sha256((processed / filename).read_bytes()).hexdigest()
        if digest != freeze[key]:
            raise ValueError(f"{filename}의 해시가 동결 당시와 다릅니다.")
    if freeze["final"]["feature_set"] not in ("B", "C") or freeze["apm_only"]["feature_set"] != "A":
        raise ValueError("동결 파일의 최종 모델 및 APM 비교군 피처 구성이 올바르지 않습니다.")
    return freeze


def _predict(model, spec, data):
    options = {"thread_count": 2} if spec["model"] == "CatBoost" else {}
    return np.asarray(model.predict(make_features(data, spec["feature_set"]), **options)).reshape(-1)


def _score(observed, predicted):
    raw = confusion_matrix(observed, predicted, labels=CLASSES)
    normalized = confusion_matrix(observed, predicted, labels=CLASSES, normalize="true")
    precision, recall, f1, support = precision_recall_fscore_support(
        observed, predicted, labels=CLASSES, zero_division=0
    )
    return {
        "macro_f1": float(f1_score(observed, predicted, labels=CLASSES, average="macro")),
        "accuracy": float(accuracy_score(observed, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(observed, predicted)),
        "weighted_f1": float(f1_score(observed, predicted, labels=CLASSES, average="weighted")),
        "ordinal_mae": float(mean_absolute_error(observed, predicted)),
        "beginner_to_advanced": int(raw[0, 2]),
        "advanced_to_beginner": int(raw[2, 0]),
        "nonadjacent_errors": int(raw[0, 2] + raw[2, 0]),
        "adjacent_errors": int(raw[0, 1] + raw[1, 0] + raw[1, 2] + raw[2, 1]),
        "confusion_raw": raw.tolist(),
        "confusion_normalized": normalized.tolist(),
        "per_class": [
            {"SkillGroup": group, "group": GROUP_LABELS[group], "precision": float(precision[group]),
             "recall": float(recall[group]), "f1": float(f1[group]), "support": int(support[group])}
            for group in CLASSES
        ],
    }


def _write_confusion(values, kind, model_role, figures, tables):
    table = pd.DataFrame(values, index=GROUP_LABELS, columns=GROUP_LABELS)
    table.to_csv(tables / f"confusion_{model_role}_{kind}.csv", index_label="Observed group")
    fig, ax = plt.subplots(figsize=(6.2, 4.7), layout="constrained")
    colors = ax.imshow(table, cmap="Blues", vmin=0, vmax=1 if kind == "normalized" else None)
    fig.colorbar(colors, ax=ax, shrink=0.85, label="Share within observed group" if kind == "normalized" else "Replays")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=GROUP_LABELS, yticklabels=GROUP_LABELS,
           xlabel="Predicted group", ylabel="Observed group")
    name = "Final model" if model_role == "final" else "APM-only model"
    sample_size = round(table.to_numpy().sum())
    suffix = "row-normalized" if kind == "normalized" else f"n = {sample_size}"
    ax.set_title(f"{name} ({suffix})", pad=12)
    for row, col in np.ndindex(3, 3):
        value = table.iat[row, col]
        label = f"{value:.1%}" if kind == "normalized" else f"{value:d}"
        ax.text(col, row, label, ha="center", va="center", fontsize=11,
                color="white" if colors.norm(value) >= 0.55 else "#172636")
    fig.savefig(figures / f"confusion_{model_role}_{kind}.png", dpi=180)
    plt.close(fig)


def _permutation_importance(model, spec, test, observed, baseline):
    # 원시 행동 열 하나를 섞은 뒤 파생변수를 재계산해 피처들 사이의 정의를 유지한다.
    generator = np.random.default_rng(SEED)
    orders = [generator.permutation(len(test)) for _ in range(PERMUTATION_REPEATS)]
    results = []
    for feature in FEATURE_SETS["B"]:
        shuffled = test.copy()
        values = test[feature].to_numpy()
        drops = []
        for order in orders:
            shuffled[feature] = values[order]
            prediction = _predict(model, spec, shuffled)
            score = f1_score(observed, prediction, labels=CLASSES, average="macro")
            drops.append(baseline - score)
        results.append({"feature": feature, "mean_macro_f1_drop": np.mean(drops),
                        "std_macro_f1_drop": np.std(drops),
                        **{f"repeat_{i + 1}": drop for i, drop in enumerate(drops)}})
    return pd.DataFrame(results).sort_values("mean_macro_f1_drop", ascending=False, kind="stable")


def _write_importance_plot(importance, figures, sample_size):
    fig, ax = plt.subplots(figsize=(7.8, 5.2), layout="constrained")
    ordered = importance.iloc[::-1]
    ax.barh(ordered["feature"], ordered["mean_macro_f1_drop"], xerr=ordered["std_macro_f1_drop"],
            color="#287a91", error_kw={"ecolor": "#203d56", "capsize": 2, "elinewidth": 0.8})
    ax.axvline(0, color="#203d56", linewidth=0.8)
    ax.set_xlabel("Drop in Macro F1 (mean ± SD)")
    ax.set_title(f"Final model permutation importance (n = {sample_size}, {PERMUTATION_REPEATS} repeats)")
    fig.savefig(figures / "permutation_importance.png", dpi=180)
    plt.close(fig)


def _error_analysis(root, scored, test, tables):
    # 원본 세부 리그는 예측이 끝난 뒤 해석 표에만 사용한다.
    source = pd.read_csv(root / "data/raw/SkillCraft1_Dataset.csv", usecols=[ID, "LeagueIndex"])
    source = source.drop_duplicates().loc[lambda frame: frame[ID].isin(scored[ID])]
    cases = scored.merge(source, on=ID, validate="one_to_one", how="left", sort=False)
    cases = cases.merge(test[[ID, *CASE_FEATURES]], on=ID, validate="one_to_one", sort=False)
    if cases["LeagueIndex"].isna().any():
        raise ValueError("오분류 해석에 필요한 원본 세부 리그를 모두 찾을 수 없습니다.")
    cases["LeagueIndex"] = cases["LeagueIndex"].astype(int)
    if not np.array_equal(cases["LeagueIndex"].map(LEAGUE_TO_GROUP), cases["observed_group"]):
        raise ValueError("보류 정답이 원본 리그의 그룹 매핑과 다릅니다.")
    ordinal_difference = cases["predicted_group"] - cases["observed_group"]
    cases["group_distance"] = ordinal_difference.abs()
    cases["crossed_adjacent_boundary"] = (
        ((ordinal_difference == 1) & cases["LeagueIndex"].isin([3, 5]))
        | ((ordinal_difference == -1) & cases["LeagueIndex"].isin([4, 6]))
    )
    league_breakdown = cases.groupby(["LeagueIndex", "observed_group"], sort=True).agg(
        support=(ID, "size"),
        correct=("group_distance", lambda values: int((values == 0).sum())),
        adjacent_errors=("group_distance", lambda values: int((values == 1).sum())),
        nonadjacent_errors=("group_distance", lambda values: int((values == 2).sum())),
        errors_crossing_own_boundary=("crossed_adjacent_boundary", "sum"),
    ).reset_index()
    league_breakdown["accuracy"] = league_breakdown["correct"] / league_breakdown["support"]
    league_breakdown.to_csv(tables / "test_league_breakdown.csv", index=False)
    pairs = cases.groupby(["observed_group", "predicted_group"], sort=True)
    pair_stats = pairs[list(CASE_FEATURES)].median().add_suffix("_median")
    pair_stats.insert(0, "count", pairs.size())
    pair_stats.to_csv(tables / "test_behavior_by_prediction_pair.csv")
    errors = cases.loc[cases["group_distance"] > 0].sort_values(
        ["observed_group", "predicted_group", ID]
    )
    errors.to_csv(tables / "test_misclassifications.csv", index=False)
    # 같은 실제·예측 조합마다 가장 작은 GameID를 골라 사례 선택을 재현한다.
    examples = errors.drop_duplicates(["observed_group", "predicted_group"])
    examples.to_csv(tables / "test_error_examples.csv", index=False)
    adjacent = int((errors["group_distance"] == 1).sum())
    at_boundary = int(errors["crossed_adjacent_boundary"].sum())
    return {
        "total_errors": len(errors),
        "adjacent_errors": adjacent,
        "adjacent_errors_crossing_own_boundary": at_boundary,
        "adjacent_errors_crossing_own_boundary_share": at_boundary / adjacent if adjacent else None,
        "example_selection": "Lowest GameID per observed and predicted group pair",
        "permutation_repeats": PERMUTATION_REPEATS,
        "permutation_seed": SEED,
    }


def run_evaluation(root, *, fitted=None, freeze_name="model_selection.json"):
    """동결 확인과 전체 train 재학습이 끝나면 테스트 레이블을 읽는다."""
    started = perf_counter()
    root = Path(root)
    processed = root / "data/processed"
    outputs = root / "outputs"
    tables = outputs / "tables"
    figures = outputs / "figures"
    freeze = _load_freeze(processed, tables, freeze_name)
    train = pd.read_csv(processed / "train.csv", float_precision="round_trip")
    test = pd.read_csv(processed / "test.csv", float_precision="round_trip")
    sample = pd.read_csv(processed / "sample_submission.csv")
    manifest = pd.read_csv(processed / "split_manifest.csv")
    _check_ids(train, "train.csv")
    _check_ids(test, "test.csv")
    _check_ids(manifest, "split_manifest.csv")
    _check_groups(train[TARGET], "train.csv")
    if set(train[ID]) != set(manifest.loc[manifest["Split"] == "train", ID]):
        raise ValueError("split_manifest.csv와 train.csv의 GameID 목록이 다릅니다.")
    _check_id_order(test, manifest.loc[manifest["Split"] == "test"], "split_manifest.csv")
    _check_id_order(test, sample, "sample_submission.csv")
    if set(train[ID]) & set(test[ID]):
        raise ValueError("train과 test가 GameID를 공유합니다.")
    if "LeagueIndex" in train or list(train.drop(columns=TARGET).columns) != list(test.columns):
        raise ValueError("train/test 입력 열 구성이 다르거나 원본 타깃이 포함되어 있습니다.")

    if fitted is None:
        models, predictions, fits = {}, {}, {}
        for role in ("final", "apm_only"):
            spec = freeze[role]
            model = build_model(spec["model"], spec["params"])
            features = make_features(train, spec["feature_set"])
            fit_started = perf_counter()
            with threadpool_limits(limits=2):
                model.fit(features, train[TARGET])
            fits[role] = perf_counter() - fit_started
            models[role] = model
            predictions[role] = test[[ID]].assign(**{TARGET: _predict(model, spec, test)})
    else:
        models, predictions, fits = fitted
    for role in ("final", "apm_only"):
        validate_submission(predictions[role], sample)

    labels = pd.read_csv(processed / "test_labels.csv")
    if list(labels.columns) != [ID, TARGET]:
        raise ValueError("test_labels.csv의 열은 GameID, SkillGroup 순서여야 합니다.")
    _check_id_order(test, labels, "test_labels.csv")
    _check_groups(labels[TARGET], "test_labels.csv")
    figures.mkdir(parents=True, exist_ok=True)

    metrics = {"test_rows": len(test), "seed": SEED}
    class_rows = []
    metric_rows = []
    final_scored = None
    for role, prediction_frame in predictions.items():
        scored = labels.rename(columns={TARGET: "observed_group"}).merge(
            prediction_frame.rename(columns={TARGET: "predicted_group"}),
            on=ID, validate="one_to_one", sort=False,
        )
        _check_id_order(test, scored, f"{role} 평가 병합 결과")
        scores = _score(scored["observed_group"], scored["predicted_group"])
        model_result = {**freeze[role], "refit_seconds": fits[role], **scores}
        metrics[role] = model_result
        metric_rows.append({"role": role, "model": model_result["model"],
                            "feature_set": model_result["feature_set"], "refit_seconds": fits[role],
                            **{key: value for key, value in scores.items() if not isinstance(value, list)}})
        class_rows.extend({"role": role, **row} for row in scores["per_class"])
        for kind in ("raw", "normalized"):
            _write_confusion(scores[f"confusion_{kind}"], kind, role, figures, tables)
        if role == "final":
            final_scored = scored

    importance = _permutation_importance(models["final"], freeze["final"], test,
                                        final_scored["observed_group"], metrics["final"]["macro_f1"])
    importance.to_csv(tables / "permutation_importance.csv", index=False)
    _write_importance_plot(importance, figures, len(test))
    metrics["analysis"] = _error_analysis(root, final_scored, test, tables)
    metrics["analysis"]["permutation_importance"] = importance[
        ["feature", "mean_macro_f1_drop", "std_macro_f1_drop"]
    ].to_dict("records")
    pd.DataFrame(metric_rows).to_csv(tables / "test_metrics.csv", index=False)
    pd.DataFrame(class_rows).to_csv(tables / "test_classification_report.csv", index=False)
    predictions["final"].to_csv(outputs / "submission.csv", index=False)
    metrics["evaluation_seconds"] = perf_counter() - started
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    options = parser.parse_args()
    metrics = run_evaluation(options.root)
    print(pd.DataFrame([{**{"role": role}, **{key: metrics[role][key] for key in
                           ("model", "feature_set", "macro_f1", "accuracy", "ordinal_mae")}}
                        for role in ("final", "apm_only")]).to_string(index=False))
    print(f"Test rows {metrics['test_rows']} | Evaluation {metrics['evaluation_seconds']:.2f}s")


if __name__ == "__main__":
    main()
