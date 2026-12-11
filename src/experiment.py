"""학습 데이터 EDA, 동일 fold의 모델 비교 및 최종 설정 동결."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from src.prepare_data import BEHAVIOR_COLUMNS, GROUP_LABELS, SEED, SELF_REPORT_COLUMNS

CLASS_NAMES = dict(enumerate(GROUP_LABELS))
CLASS_IDS = tuple(CLASS_NAMES)
DERIVED_COLUMNS = (
    "HotkeyActivity", "MinimapActivity", "HotkeySelectShare", "APMPerLatency",
    "ComplexActivity", "PACThroughput",
)
FEATURE_SETS = {
    "A": ("APM",),
    "B": tuple(BEHAVIOR_COLUMNS),
    "C": (*BEHAVIOR_COLUMNS, *DERIVED_COLUMNS),
    "D": (*BEHAVIOR_COLUMNS, *DERIVED_COLUMNS, *SELF_REPORT_COLUMNS),
}
MODELS = {
    "Dummy": (DummyClassifier, {"strategy": "most_frequent"}),
    "LogisticRegression": (LogisticRegression, {"max_iter": 2000, "random_state": SEED}),
    "KNN": (KNeighborsClassifier, {"n_neighbors": 15, "n_jobs": 2}),
    "RandomForest": (RandomForestClassifier, {"n_estimators": 200, "random_state": SEED, "n_jobs": 2}),
    "SVC": (SVC, {"C": 1.0, "gamma": "scale"}),
    "CatBoost": (
        CatBoostClassifier,
        {"iterations": 300, "depth": 4, "learning_rate": 0.1, "random_seed": SEED,
         "thread_count": 2, "verbose": False, "allow_writing_files": False, "nan_mode": "Min"},
    ),
}
# 후보와 불균형 판단 기준은 CV 실행 전에 고정한다.
TUNING_CANDIDATES = {
    "LogisticRegression": ({"C": 0.1}, {"C": 10.0}),
    "KNN": ({"n_neighbors": 7}, {"n_neighbors": 31}),
    "RandomForest": ({"max_depth": 8}, {"min_samples_leaf": 5}),
    "SVC": ({"C": 0.3}, {"C": 3.0}),
    "CatBoost": (
        {"depth": 6}, {"iterations": 600, "learning_rate": 0.03},
        {"depth": 6, "learning_rate": 0.03},
    ),
}
BALANCE_PARAMS = {
    "LogisticRegression": {"class_weight": "balanced"},
    "RandomForest": {"class_weight": "balanced"},
    "SVC": {"class_weight": "balanced"},
    "CatBoost": {"auto_class_weights": "Balanced"},
}
IMBALANCE_RATIO = 1.5
FINAL_TIE_TOLERANCE = 0.001
PALETTE = ["#4575ad", "#eb9a42", "#367f68"]


def make_features(frame, feature_set):
    """행 단위 연산으로만 파생값을 만들고 ID와 타깃을 제외한다."""
    columns = FEATURE_SETS[feature_set]
    if feature_set in ("A", "B"):
        return frame.loc[:, list(columns)].replace([np.inf, -np.inf], np.nan)

    behavior = frame.loc[:, list(BEHAVIOR_COLUMNS)]
    hotkey_activity = behavior["SelectByHotkeys"] + behavior["AssignToHotkeys"]
    latency = behavior["ActionLatency"]
    # eps=0. 분모 0 이하 또는 결측은 비율도 결측. 합과 곱도 결측을 전파한다.
    derived = pd.DataFrame({
        "HotkeyActivity": hotkey_activity,
        "MinimapActivity": behavior["MinimapAttacks"] + behavior["MinimapRightClicks"],
        "HotkeySelectShare": behavior["SelectByHotkeys"].div(hotkey_activity.where(hotkey_activity > 0)),
        "APMPerLatency": behavior["APM"].div(latency.where(latency > 0)),
        # 같은 timestamp 기준의 두 이벤트를 합한 강도 지표다.
        "ComplexActivity": behavior["ComplexUnitsMade"] + behavior["ComplexAbilitiesUsed"],
        "PACThroughput": behavior["NumberOfPACs"] * behavior["ActionsInPAC"],
    })
    combined = pd.concat([frame.loc[:, [name for name in columns if name not in DERIVED_COLUMNS]], derived], axis=1)
    return combined.loc[:, list(columns)].replace([np.inf, -np.inf], np.nan)


def build_model(model_name, params=None):
    """학습형 전처리가 해당 fold의 train에서만 적합되는 모델을 만든다."""
    model_type, defaults = MODELS[model_name]
    classifier = model_type(**(defaults | (params or {})))
    if model_name == "CatBoost":
        return Pipeline([("classifier", classifier)])

    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model_name in ("LogisticRegression", "KNN", "SVC"):
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("classifier", classifier)])


def _train_frame(root):
    train = pd.read_csv(root / "data/processed/train.csv", float_precision="round_trip")
    expected = {"GameID", "SkillGroup", *BEHAVIOR_COLUMNS, *SELF_REPORT_COLUMNS}
    if set(train.columns) != expected or train["GameID"].isna().any() or not train["GameID"].is_unique:
        raise ValueError("train.csv 열 또는 GameID가 유효하지 않습니다.")
    if train["SkillGroup"].isna().any() or set(train["SkillGroup"]) != set(CLASS_IDS):
        raise ValueError("train.csv에 0/1/2 클래스가 모두 필요합니다.")
    return train


def _output_dirs(root):
    figures = root / "outputs/figures"
    tables = root / "outputs/tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return figures, tables


def _save_figure(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_eda(root=None):
    """train만 읽어 표본 분포, 요약표와 EDA 그림을 생성한다."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    figures, tables = _output_dirs(root)
    train = _train_frame(root)
    groups = train["SkillGroup"].map(CLASS_NAMES)
    counts = groups.value_counts().reindex(GROUP_LABELS)
    metrics = {
        "APM": "Actions per minute",
        "ActionLatency": "Recorded units",
        "GapBetweenPACs": "Recorded units",
        "NumberOfPACs": "PACs per timestamp",
        "TotalMapExplored": "24 x 24 map grids viewed (recorded value)",
    }
    summary_path = tables / "eda_behavior_by_group.csv"
    (train.assign(Group=groups).groupby("Group")[list(metrics)].agg(["count", "median", "min", "max"])
     .reindex(GROUP_LABELS).to_csv(summary_path))

    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), layout="constrained")
    bars = ax.bar(counts.index, counts.values, color=PALETTE)
    ax.bar_label(bars, labels=[f"{count:,} ({count / len(train):.1%})" for count in counts], padding=4)
    ax.set(title=f"Training groups (n = {len(train):,})", xlabel="Observed league group", ylabel="Rows",
           ylim=(0, counts.max() * 1.16))
    _save_figure(fig, figures / "eda_class_distribution.png")

    missing = train.loc[:, [*SELF_REPORT_COLUMNS, *BEHAVIOR_COLUMNS]].isna().sum()
    (missing.rename("MissingRows").to_frame().assign(MissingRate=missing / len(train))
     .rename_axis("Feature").to_csv(tables / "eda_missing.csv"))
    fig, ax = plt.subplots(figsize=(7.6, 6.0), layout="constrained")
    bars = ax.barh(missing.index, 100 * missing / len(train), color="#4575ad")
    ax.bar_label(bars, labels=[f"{count} / {len(train):,}" for count in missing], padding=4, fontsize=8)
    ax.set(title=f"Missing features in training rows (n = {len(train):,})", xlabel="Missing rows (%)",
           ylabel="Feature", xlim=(0, max(0.5, 100 * missing.max() / len(train) * 1.30)))
    _save_figure(fig, figures / "eda_missing.png")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), layout="constrained")
    plot_frame = train.assign(Group=groups)
    for ax, feature in zip(axes, list(metrics)[:3]):
        sns.boxplot(data=plot_frame, x="Group", y=feature, hue="Group", order=GROUP_LABELS,
                    palette=dict(zip(GROUP_LABELS, PALETTE)), legend=False, fliersize=2, ax=ax)
        labels = [f"{name}\n(n={plot_frame.loc[groups.eq(name), feature].count():,})" for name in GROUP_LABELS]
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set(title=feature, xlabel="", ylabel=metrics[feature])
    fig.suptitle("Behavior by observed league group (training only)")
    _save_figure(fig, figures / "eda_behavior_boxplots.png")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained")
    for ax, feature in zip(axes, ("APM", "NumberOfPACs", "TotalMapExplored")):
        sns.histplot(data=plot_frame, x=feature, hue="Group", hue_order=GROUP_LABELS,
                     palette=PALETTE, stat="density", common_norm=False, element="step",
                     fill=False, bins=28, ax=ax)
        ax.set(title=f"{feature} (n = {train[feature].count():,})", xlabel=metrics[feature], ylabel="Density")
    fig.suptitle("Representative behavior distributions (training only)")
    _save_figure(fig, figures / "eda_behavior_distributions.png")

    behavior = train.loc[:, list(BEHAVIOR_COLUMNS)]
    correlations = behavior.corr(method="spearman")
    correlations.to_csv(tables / "eda_spearman.csv")
    fig, ax = plt.subplots(figsize=(9.9, 8.0), layout="constrained")
    sns.heatmap(correlations, vmin=-1, vmax=1, center=0, cmap="vlag", square=True,
                cbar_kws={"label": "Spearman correlation"}, ax=ax)
    ax.set_title(f"Behavior correlations (training only, up to n = {len(train):,} per pair)")
    _save_figure(fig, figures / "eda_spearman.png")
    print(f"EDA 완료 | train {len(train):,}행 | {dict(counts)}")


def _cv_indices(train, manifest_path):
    manifest = pd.read_csv(manifest_path)
    if manifest["GameID"].isna().any() or not manifest["GameID"].is_unique:
        raise ValueError("split manifest의 GameID가 유효하지 않습니다.")
    if set(manifest["Split"]) != {"train", "test"}:
        raise ValueError("split manifest의 분할 이름이 유효하지 않습니다.")
    if manifest["GroupKey"].isna().any() or manifest.loc[manifest["Split"].eq("test"), "CVFold"].notna().any():
        raise ValueError("split manifest의 행동 그룹 키 또는 test의 CV fold가 유효하지 않습니다.")
    if manifest.groupby("GroupKey")["Split"].nunique().gt(1).any():
        raise ValueError("같은 행동 입력이 train/test에 걸쳐 있습니다.")
    train_manifest = manifest.loc[manifest["Split"].eq("train")].set_index("GameID")
    if set(train_manifest.index) != set(train["GameID"]):
        raise ValueError("train.csv와 split manifest의 학습 ID가 다릅니다.")
    train_manifest = train_manifest.reindex(train["GameID"])
    if train_manifest["CVFold"].isna().any() or set(train_manifest["CVFold"]) != set(range(5)):
        raise ValueError("다섯 CV fold 배정이 유효하지 않습니다.")
    if train_manifest.groupby("GroupKey")["CVFold"].nunique().gt(1).any():
        raise ValueError("같은 행동 입력이 여러 CV fold에 걸쳐 있습니다.")

    assignment = train_manifest["CVFold"].to_numpy()
    target = train["SkillGroup"].to_numpy()
    indices = []
    for fold in range(5):
        fit = np.flatnonzero(assignment != fold)
        valid = np.flatnonzero(assignment == fold)
        if set(target[fit]) != set(CLASS_IDS) or set(target[valid]) != set(CLASS_IDS):
            raise ValueError(f"CV fold {fold}의 학습/검증에 모든 클래스가 필요합니다.")
        indices.append((fit, valid))
    return indices


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rank(result):
    # 평균 Macro F1을 먼저 비교하고, 동률이면 표준편차와 피처 수를 비교한다.
    return (-result["mean_macro_f1"], result["std_macro_f1"], result["n_features"], result["run_id"])


def _frozen_run(result):
    _, defaults = MODELS[result["model"]]
    return {**result, "params": defaults | result["params"]}


def _score_candidate(run_id, stage, model_name, feature_set, params, features, target, indices):
    scores = []
    matrix = features[feature_set]
    prediction_options = {"thread_count": 2} if model_name == "CatBoost" else {}
    for fold, (fit, valid) in enumerate(indices):
        model = build_model(model_name, params)
        start = perf_counter()
        model.fit(matrix.iloc[fit], target.iloc[fit])
        fit_seconds = perf_counter() - start
        prediction = model.predict(matrix.iloc[valid], **prediction_options).ravel()
        scores.append({
            "run_id": run_id, "stage": stage, "model": model_name, "feature_set": feature_set,
            "fold": fold, "macro_f1": f1_score(target.iloc[valid], prediction, labels=CLASS_IDS,
                                                average="macro", zero_division=0),
            "fit_seconds": fit_seconds, "train_rows": len(fit), "validation_rows": len(valid),
        })
    values = pd.Series([row["macro_f1"] for row in scores])
    result = {
        "run_id": run_id, "stage": stage, "model": model_name, "feature_set": feature_set,
        "params": params, "n_features": matrix.shape[1], "mean_macro_f1": float(values.mean()),
        "std_macro_f1": float(values.std(ddof=1)), "fit_seconds": sum(row["fit_seconds"] for row in scores),
        **{f"fold_{row['fold']}_macro_f1": row["macro_f1"] for row in scores},
    }
    print(f"{run_id}: Macro F1 {result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f}, "
          f"fit {result['fit_seconds']:.2f}s", flush=True)
    return result, scores


def _plot_cv(frame, path, title):
    fig, ax = plt.subplots(figsize=(8.4, max(3.2, 0.54 * len(frame) + 1.3)), layout="constrained")
    centers = frame["mean_macro_f1"]
    widths = frame["std_macro_f1"]
    ax.errorbar(centers, frame["Label"], xerr=widths, fmt="o", color="#224e79", capsize=4)
    ax.set(xlim=(max(0, (centers - widths).min() - 0.04), min(1, (centers + widths).max() + 0.07)),
           title=title, xlabel="5-fold validation Macro F1 (mean ± sample SD)")
    ax.invert_yaxis()
    _save_figure(fig, path)


def run_cv(root=None):
    """학습 fold만으로 모델과 피처 선택을 마치고 평가 설정을 파일에 기록한다."""
    start = perf_counter()
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    figures, tables = _output_dirs(root)
    train_path = root / "data/processed/train.csv"
    manifest_path = root / "data/processed/split_manifest.csv"
    train_digest, manifest_digest = _sha256(train_path), _sha256(manifest_path)
    train = _train_frame(root)
    fold_indices = _cv_indices(train, manifest_path)
    target = train["SkillGroup"]
    features = {name: make_features(train, name) for name in FEATURE_SETS}
    results, fold_rows = [], []

    def record(run_id, stage, model, feature_set, params=None):
        result, rows = _score_candidate(run_id, stage, model, feature_set, params or {},
                                        features, target, fold_indices)
        results.append(result)
        fold_rows.extend(rows)
        return result

    class_counts = target.value_counts().sort_index()
    class_ratio = float(class_counts.max() / class_counts.min())
    with threadpool_limits(limits=2):
        baselines = {name: record(f"{name}_B", "baseline", name, "B") for name in MODELS}
        feature_runs = {"B": baselines["CatBoost"]}
        for name in ("A", "C", "D"):
            feature_runs[name] = record(f"CatBoost_{name}", "feature", "CatBoost", name)

        eligible = [row for row in baselines.values() if row["model"] != "Dummy"] + [feature_runs["C"]]
        tuning_base = min(eligible, key=_rank)
        tuning_model = tuning_base["model"]
        tuning_features = tuning_base["feature_set"]
        tuned = [record(f"{tuning_model}_{tuning_features}_tune_{number}", "tuning", tuning_model,
                        tuning_features, params)
                 for number, params in enumerate(TUNING_CANDIDATES[tuning_model], start=1)]
        eligible.extend(tuned)
        balanced_base = None
        if class_ratio >= IMBALANCE_RATIO:
            balanced_base = min((row for row in eligible if row["model"] in BALANCE_PARAMS), key=_rank)
            name = balanced_base["model"]
            balanced_features = balanced_base["feature_set"]
            eligible.append(record(f"{name}_{balanced_features}_balanced", "class_weight", name, balanced_features,
                                   balanced_base["params"] | BALANCE_PARAMS[name]))

    if (_sha256(train_path), _sha256(manifest_path)) != (train_digest, manifest_digest):
        raise ValueError("CV 도중 학습 데이터 또는 split manifest가 변경되었습니다.")
    best_score = max(row["mean_macro_f1"] for row in eligible)
    near_best = [row for row in eligible if best_score - row["mean_macro_f1"] <= FINAL_TIE_TOLERANCE]
    chosen = min(near_best, key=lambda row: (row["n_features"], row["std_macro_f1"], -row["mean_macro_f1"],
                                           row["run_id"]))
    cv_frame = pd.DataFrame(results)
    cv_frame.assign(params=cv_frame["params"].map(lambda value: json.dumps(value, sort_keys=True))).to_csv(
        tables / "cv_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(tables / "cv_fold_scores.csv", index=False)

    paired_rows = []
    for first, second in (("A", "B"), ("B", "C"), ("C", "D")):
        differences = pd.Series([feature_runs[second][f"fold_{fold}_macro_f1"] -
                                 feature_runs[first][f"fold_{fold}_macro_f1"] for fold in range(5)])
        paired_rows.append({"contrast": f"{second}-{first}", "mean_delta_macro_f1": differences.mean(),
                            "std_delta_macro_f1": differences.std(ddof=1),
                            **{f"fold_{fold}_delta": delta for fold, delta in enumerate(differences)}})
    pd.DataFrame(paired_rows).to_csv(tables / "paired_feature_differences.csv", index=False)

    sns.set_theme(style="whitegrid")
    baseline_frame = pd.DataFrame(sorted(baselines.values(), key=_rank))
    _plot_cv(baseline_frame.assign(Label=baseline_frame["model"]), figures / "cv_models_b.png",
             "Baseline models on 15 behavior features (B)")
    feature_frame = pd.DataFrame([feature_runs[name] for name in FEATURE_SETS])
    _plot_cv(feature_frame.assign(Label=["A | APM", "B | Behavior", "C | B + derived", "D | C + self-report"]),
             figures / "cv_feature_sets.png", "CatBoost feature sets on identical folds")

    selection = {
        "seed": SEED, "metric": "macro_f1", "cv_folds": len(fold_indices),
        "std_ddof": 1, "train_sha256": train_digest, "manifest_sha256": manifest_digest,
        "eligible_feature_sets": ["B", "C"], "final": _frozen_run(chosen),
        "apm_only": _frozen_run(feature_runs["A"]), "final_tie_tolerance": FINAL_TIE_TOLERANCE,
        "tuning_base_run": tuning_base["run_id"],
        "balance_base_run": balanced_base["run_id"] if balanced_base is not None else None,
        "training_max_to_min_group_ratio": class_ratio, "balance_ratio_threshold": IMBALANCE_RATIO,
        "cv_wall_seconds": perf_counter() - start,
    }
    freeze_path = tables / "model_selection.json"
    temporary = freeze_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(freeze_path)
    print(f"설정 동결 | {chosen['run_id']} / CatBoost_A | CV {selection['cv_wall_seconds']:.2f}s", flush=True)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("eda", "cv"))
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    {"eda": run_eda, "cv": run_cv}[args.phase](args.root)


if __name__ == "__main__":
    main()
