"""UCI 원본 감사와 고정된 Kaggle 스타일 분할을 생성한다."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = Path("data/raw/SkillCraft1_Dataset.csv")
PROCESSED_PATH = Path("data/processed")
TABLES_PATH = Path("outputs/tables")
ID_COLUMN = "GameID"
LEAGUE_COLUMN = "LeagueIndex"
TARGET_COLUMN = "SkillGroup"
GROUP_LABELS = ("Beginner", "Intermediate", "Advanced")
LEAGUE_TO_GROUP = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 7: 2}
SELF_REPORT_COLUMNS = ["Age", "HoursPerWeek", "TotalHours"]
BEHAVIOR_COLUMNS = [
    "APM", "SelectByHotkeys", "AssignToHotkeys", "UniqueHotkeys", "MinimapAttacks",
    "MinimapRightClicks", "NumberOfPACs", "GapBetweenPACs", "ActionLatency", "ActionsInPAC",
    "TotalMapExplored", "WorkersMade", "UniqueUnitsMade", "ComplexUnitsMade", "ComplexAbilitiesUsed",
]
FEATURE_COLUMNS = SELF_REPORT_COLUMNS + BEHAVIOR_COLUMNS
RAW_COLUMNS = [ID_COLUMN, LEAGUE_COLUMN, *FEATURE_COLUMNS]
SEED = 42
N_FOLDS = 5
MAX_DATA_BYTES = 25_000_000
MISSING_TOKENS = {"", "?", "NA", "N/A"}


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_csv(table, path):
    table.to_csv(path, index=False, lineterminator="\n")


def _counts_by_value(values, levels):
    return {str(level): int(values.eq(level).sum()) for level in levels}


def _column_counts(mask):
    return {name: int(count) for name, count in mask.sum().items()}


def _read_raw(root):
    tokens = pd.read_csv(root / RAW_PATH, dtype="string", keep_default_na=False)
    if list(tokens.columns) != RAW_COLUMNS or not isinstance(tokens.index, pd.RangeIndex):
        raise ValueError(f"원본 열과 순서를 확인하세요. 실제 열 {tokens.columns.tolist()}")

    tokens = tokens.apply(lambda column: column.str.strip())
    missing = tokens.apply(lambda column: column.str.upper().isin(MISSING_TOKENS))
    numeric = tokens.mask(missing).apply(pd.to_numeric, errors="coerce").astype(float)
    conversion_errors = numeric.isna() & ~missing
    nonfinite = numeric.notna() & ~np.isfinite(numeric)
    numeric = numeric.mask(nonfinite)
    return numeric, {
        "missing_tokens_by_column": _column_counts(missing),
        "conversion_errors_by_column": _column_counts(conversion_errors),
        "nonfinite_by_column": _column_counts(nonfinite),
        "recognized_missing_token_counts": {
            token: int(tokens.apply(lambda column: column.str.upper().eq(token)).to_numpy().sum())
            for token in sorted(MISSING_TOKENS)
        },
    }


def _range_violations(raw):
    invalid = raw[FEATURE_COLUMNS].lt(0)
    invalid["HoursPerWeek"] |= raw["HoursPerWeek"].gt(7 * 24)
    # 정수로 보고된 나이의 미만 단위를 허용하고, 모든 해가 366일이라고 두어 상한을 넉넉히 둔다.
    lifetime_hours = (raw["Age"] + 1) * 366 * 24
    invalid["TotalHours"] |= raw["TotalHours"].gt(lifetime_hours) & ~invalid["Age"]
    return invalid


def _clean_raw(raw):
    invalid = _range_violations(raw)
    corrected = raw.copy()
    corrected[FEATURE_COLUMNS] = corrected[FEATURE_COLUMNS].mask(invalid)
    valid_league = corrected[LEAGUE_COLUMN].isin(range(1, 9))
    professional = corrected[LEAGUE_COLUMN].eq(8)
    eligible = corrected.loc[valid_league & ~professional].sort_values(ID_COLUMN, kind="stable")

    # 같은 입력과 원 등급이면 가장 작은 ID만 보존한다. 다른 등급의 표본은 그룹으로 함께 배정한다.
    deduplicated = eligible.drop_duplicates(subset=[*FEATURE_COLUMNS, LEAGUE_COLUMN]).copy()
    deduplicated[TARGET_COLUMN] = deduplicated[LEAGUE_COLUMN].map(LEAGUE_TO_GROUP).astype(int)
    exclusions = {
        "missing_league_rows": int(corrected[LEAGUE_COLUMN].isna().sum()),
        "invalid_league_rows": int((corrected[LEAGUE_COLUMN].notna() & ~valid_league).sum()),
        "professional_rows": int(professional.sum()),
        "redundant_input_and_league_rows": int(len(eligible) - len(deduplicated)),
    }
    return corrected, deduplicated, invalid, exclusions


def _conflicting_groups(data, features):
    league_counts = data.groupby(features, dropna=False)[LEAGUE_COLUMN].nunique()
    return int(league_counts.gt(1).sum())


def _missing_table(raw, corrected, analysis):
    records = []
    for stage, frame in (("Raw", raw), ("AfterRangeChecks", corrected), ("Analysis", analysis)):
        for league, rows in frame.groupby(LEAGUE_COLUMN, dropna=False):
            for column, missing in rows[FEATURE_COLUMNS].isna().sum().items():
                records.append({
                    "Stage": stage, LEAGUE_COLUMN: league, "Rows": len(rows), "Column": column,
                    "MissingCount": int(missing), "MissingPct": 100 * int(missing) / len(rows),
                })
    return pd.DataFrame(records)


def _range_table(raw):
    records = []
    for column in FEATURE_COLUMNS:
        values = raw[column].dropna()
        quartile1, quartile3 = values.quantile([0.25, 0.75])
        iqr = quartile3 - quartile1
        lower, upper = quartile1 - 1.5 * iqr, quartile3 + 1.5 * iqr
        records.append({
            "Column": column, "NonMissing": len(values), "Min": values.min(), "Q1": quartile1,
            "Median": values.median(), "Q3": quartile3, "Max": values.max(), "IQRLower": lower,
            "IQRUpper": upper, "IQRFlagCount": int((values.lt(lower) | values.gt(upper)).sum()),
        })
    return pd.DataFrame(records)


def audit_data(root=ROOT):
    """원본 데이터의 집계 감사 결과를 기록한다."""
    root = Path(root)
    raw, parse_stats = _read_raw(root)
    corrected, analysis, invalid, exclusions = _clean_raw(raw)
    ids = raw[ID_COLUMN].dropna()
    summary = {
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "raw_bytes": (root / RAW_PATH).stat().st_size,
        "raw_sha256": file_sha256(root / RAW_PATH),
        **parse_stats,
        "missing_game_ids": int(raw[ID_COLUMN].isna().sum()),
        "noninteger_game_ids": int(ids.mod(1).ne(0).sum()),
        "duplicate_game_id_rows": int(ids.duplicated(keep=False).sum()),
        "redundant_full_raw_rows": int(raw.duplicated().sum()),
        "duplicate_full_feature_rows": int(corrected.duplicated(FEATURE_COLUMNS, keep=False).sum()),
        "duplicate_behavior_rows": int(corrected.duplicated(BEHAVIOR_COLUMNS, keep=False).sum()),
        "conflicting_league_groups_full_features": _conflicting_groups(corrected, FEATURE_COLUMNS),
        "conflicting_league_groups_behavior": _conflicting_groups(corrected, BEHAVIOR_COLUMNS),
        "physical_range_violations_by_column": _column_counts(invalid),
        "physical_range_violation_rows": int(invalid.any(axis=1).sum()),
        "raw_league_counts": _counts_by_value(raw[LEAGUE_COLUMN], range(1, 9)),
        "analysis_rows": len(analysis),
        "analysis_group_counts": _counts_by_value(analysis[TARGET_COLUMN], range(len(GROUP_LABELS))),
        "analysis_missing_by_column": _column_counts(analysis[FEATURE_COLUMNS].isna()),
        "excluded_rows": sum(exclusions.values()),
        "exclusions": exclusions,
    }
    tables = root / TABLES_PATH
    tables.mkdir(parents=True, exist_ok=True)
    _write_json(tables / "data_audit.json", summary)
    _write_csv(_missing_table(raw, corrected, analysis), tables / "data_missing_by_league.csv")
    _write_csv(_range_table(raw), tables / "data_ranges.csv")
    return summary


def _behavior_keys(frame):
    # float.hex은 정밀도를 유지한다. 부호 있는 0과 서로 다른 NaN 표기는 같은 값으로 처리한다.
    def fingerprint(row):
        tokens = [float(0.0 if value == 0 else value).hex() for value in row]
        return hashlib.sha256("|".join(tokens).encode("ascii")).hexdigest()

    keys = [fingerprint(row) for row in frame[BEHAVIOR_COLUMNS].itertuples(index=False, name=None)]
    return pd.Series(keys, index=frame.index, name="GroupKey")


def _split_rows(data, keys):
    if keys.duplicated().any():
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        train_rows, test_rows = next(splitter.split(data, data[TARGET_COLUMN], keys))
        method = "StratifiedGroupKFold (first validation fold, behavior vectors grouped)"
    else:
        train_rows, test_rows = train_test_split(
            np.arange(len(data)), test_size=0.20, random_state=SEED, stratify=data[TARGET_COLUMN],
        )
        method = "train_test_split (stratified)"
    train = data.iloc[np.sort(train_rows)].reset_index(drop=True)
    test = data.iloc[np.sort(test_rows)].reset_index(drop=True)
    return train, test, method


def _cv_assignments(train, keys):
    if keys.duplicated().any():
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        splits = splitter.split(train, train[TARGET_COLUMN], keys)
    else:
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        splits = splitter.split(train, train[TARGET_COLUMN])

    assignment = pd.Series(-1, index=train.index, dtype="Int64", name="CVFold")
    records = []
    for fold, (fit_idx, validation_idx) in enumerate(splits):
        if assignment.iloc[validation_idx].ne(-1).any():
            raise ValueError("CV 검증 fold가 서로 겹칩니다.")
        assignment.iloc[validation_idx] = fold
        for group, name in enumerate(GROUP_LABELS):
            fit_count = int(train.iloc[fit_idx][TARGET_COLUMN].eq(group).sum())
            validation_count = int(train.iloc[validation_idx][TARGET_COLUMN].eq(group).sum())
            if min(fit_count, validation_count) == 0:
                raise ValueError(f"CV fold {fold}에서 {name} 클래스가 빠졌습니다.")
            records.append({"CVFold": fold, TARGET_COLUMN: group, "Group": name,
                            "FitCount": fit_count, "ValidationCount": validation_count})
    if assignment.eq(-1).any():
        raise ValueError("검증 fold가 할당되지 않은 학습 행이 있습니다.")
    return assignment, pd.DataFrame(records), splitter.__class__.__name__


def prepare_data(root=ROOT):
    """원본으로부터 분할을 재생성한다. 생성된 테스트 정답 파일을 다시 읽지 않는다."""
    root = Path(root)
    raw, _ = _read_raw(root)
    if raw[ID_COLUMN].isna().any() or raw[ID_COLUMN].mod(1).ne(0).any():
        raise ValueError("GameID에 누락 또는 정수가 아닌 값이 있습니다. 원본을 확인하세요.")
    if raw.drop_duplicates()[ID_COLUMN].duplicated().any():
        raise ValueError("동일 GameID에 다른 내용이 있습니다. 원본을 확인하세요.")

    _, data, _, _ = _clean_raw(raw)
    data[ID_COLUMN] = data[ID_COLUMN].astype(int)
    train, test, method = _split_rows(data, _behavior_keys(data))
    train_keys, test_keys = _behavior_keys(train), _behavior_keys(test)
    cv_folds, fold_counts, cv_method = _cv_assignments(train, train_keys)
    train_manifest = train[[ID_COLUMN]].assign(Split="train", CVFold=cv_folds, GroupKey=train_keys)
    test_folds = pd.Series(pd.NA, index=test.index, dtype="Int64")
    test_manifest = test[[ID_COLUMN]].assign(Split="test", CVFold=test_folds, GroupKey=test_keys)
    manifest = pd.concat([train_manifest, test_manifest], ignore_index=True)
    if manifest[ID_COLUMN].duplicated().any() or len(manifest) != len(data):
        raise ValueError("분할 후 GameID 중복 또는 행 누락이 발생했습니다.")
    if (manifest.groupby("GroupKey")["Split"].nunique() > 1).any():
        raise ValueError("같은 행동 입력이 train과 test에 동시에 있습니다.")
    if (train_manifest.groupby("GroupKey")["CVFold"].nunique() > 1).any():
        raise ValueError("같은 행동 입력이 여러 CV 검증 fold에 있습니다.")
    train_counts = _counts_by_value(train[TARGET_COLUMN], range(len(GROUP_LABELS)))
    test_counts = _counts_by_value(test[TARGET_COLUMN], range(len(GROUP_LABELS)))
    if min(*train_counts.values(), *test_counts.values()) == 0:
        raise ValueError("train 또는 test에 타깃 클래스가 빠졌습니다.")

    processed = root / PROCESSED_PATH
    tables = root / TABLES_PATH
    processed.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    inputs = [ID_COLUMN, *FEATURE_COLUMNS]
    _write_csv(train[[*inputs, TARGET_COLUMN]], processed / "train.csv")
    _write_csv(test[inputs], processed / "test.csv")
    _write_csv(test[[ID_COLUMN]].assign(SkillGroup=0), processed / "sample_submission.csv")
    _write_csv(test[[ID_COLUMN, TARGET_COLUMN]], processed / "test_labels.csv")
    _write_csv(manifest, processed / "split_manifest.csv")
    _write_csv(fold_counts, tables / "split_fold_counts.csv")
    manifest_hash = file_sha256(processed / "split_manifest.csv")
    (processed / "split_manifest.sha256").write_text(f"{manifest_hash}  split_manifest.csv\n", encoding="ascii", newline="\n")

    data_bytes = sum(path.stat().st_size for path in (root / "data").rglob("*") if path.is_file())
    if data_bytes >= MAX_DATA_BYTES:
        raise ValueError(f"배포 데이터 총량 {data_bytes:,} bytes가 제한을 넘었습니다.")
    summary = {
        "seed": SEED,
        "split_method": method,
        "cv_method": cv_method,
        "cv_folds": N_FOLDS,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_fraction": len(test) / len(data),
        "train_group_counts": train_counts,
        "test_group_counts": test_counts,
        "split_manifest_sha256": manifest_hash,
        "data_directory_bytes": data_bytes,
    }
    _write_json(tables / "split_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("audit", "split", "all"), default="all")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.phase in ("audit", "all"):
        audit = audit_data(args.root)
        print(f"Audit: {audit['raw_rows']} raw rows, {audit['analysis_rows']} analysis rows")
    if args.phase in ("split", "all"):
        split = prepare_data(args.root)
        print(f"Split: {split['train_rows']} train rows, {split['test_rows']} test rows")
        print(f"Manifest SHA256: {split['split_manifest_sha256']}")


if __name__ == "__main__":
    main()
