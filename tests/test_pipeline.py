"""배포 데이터와 평가 산출물의 재현성 조건을 검증한다."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import validate_submission
from src.experiment import FEATURE_SETS, make_features
from src.prepare_data import BEHAVIOR_COLUMNS, FEATURE_COLUMNS, RAW_COLUMNS, file_sha256


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
ID = "GameID"
TARGET = "SkillGroup"


@pytest.fixture(scope="module")
def frames():
    return {
        name: pd.read_csv(PROCESSED / f"{name}.csv", float_precision="round_trip")
        for name in ("train", "test", "sample_submission", "split_manifest")
    }


def test_raw_snapshot_and_data_limit():
    raw = DATA / "raw/SkillCraft1_Dataset.csv"
    assert file_sha256(raw) == "9201edfe8fa842a9a5a53ed2952a2d630cb42b2e7dca6ce982e99455f82abc8b"
    assert list(pd.read_csv(raw, nrows=0).columns) == RAW_COLUMNS
    assert sum(path.stat().st_size for path in DATA.rglob("*") if path.is_file()) < 25_000_000


def test_kaggle_schema_and_target_mapping(frames):
    train, test = frames["train"], frames["test"]
    assert list(train.columns) == [ID, *FEATURE_COLUMNS, TARGET]
    assert list(test.columns) == [ID, *FEATURE_COLUMNS]
    assert (len(train), len(test)) == (2671, 668)

    raw = pd.read_csv(DATA / "raw/SkillCraft1_Dataset.csv", usecols=[ID, "LeagueIndex"])
    raw_league = raw.set_index(ID)["LeagueIndex"]
    expected = train[ID].map(raw_league).map({1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 7: 2})
    np.testing.assert_array_equal(train[TARGET], expected)
    assert not test[ID].map(raw_league).eq(8).any()


def test_split_id_and_behavior_isolation(frames):
    train, test, manifest = frames["train"], frames["test"], frames["split_manifest"]
    assert train[ID].is_unique and test[ID].is_unique and manifest[ID].is_unique
    assert set(train[ID]).isdisjoint(test[ID])
    assert manifest.groupby("GroupKey")["Split"].nunique().le(1).all()
    indexed_train = manifest.loc[manifest["Split"].eq("train")].set_index(ID)
    assert set(indexed_train.index) == set(train[ID])
    np.testing.assert_array_equal(manifest.loc[manifest["Split"].eq("test"), ID], test[ID])
    assert manifest.loc[manifest["Split"].eq("test"), "CVFold"].isna().all()
    assert indexed_train.groupby("GroupKey")["CVFold"].nunique().le(1).all()
    folds = train[ID].map(indexed_train["CVFold"])
    assert folds.notna().all() and set(folds) == set(range(5))
    for fold in range(5):
        assert set(train.loc[folds.eq(fold), TARGET]) == {0, 1, 2}
        assert set(train.loc[folds.ne(fold), TARGET]) == {0, 1, 2}

    # manifest의 그룹 키와 별개로 행동 벡터 자체가 양쪽에 있는지 확인한다.
    train_inputs = pd.MultiIndex.from_frame(train[BEHAVIOR_COLUMNS])
    test_inputs = pd.MultiIndex.from_frame(test[BEHAVIOR_COLUMNS])
    assert train_inputs.intersection(test_inputs).empty


@pytest.mark.parametrize("feature_set", ("A", "B", "C", "D"))
def test_feature_columns_and_finite_inputs(frames, feature_set):
    frame = frames["train"].head(3).copy()
    frame.loc[0, ["SelectByHotkeys", "AssignToHotkeys", "ActionLatency"]] = 0
    frame.loc[1, "ActionLatency"] = np.nan
    features = make_features(frame.assign(LeagueIndex=7), feature_set)
    assert list(features.columns) == list(FEATURE_SETS[feature_set])
    assert set(features.columns).isdisjoint({ID, TARGET, "LeagueIndex", "GroupKey", "CVFold"})
    assert not np.isinf(features.to_numpy()).any()
    if feature_set in ("C", "D"):
        assert features.loc[0, ["HotkeySelectShare", "APMPerLatency"]].isna().all()
        assert pd.isna(features.loc[1, "APMPerLatency"])


def test_submission_schema_and_order(frames):
    submission = pd.read_csv(ROOT / "outputs/submission.csv")
    sample = frames["sample_submission"]
    validate_submission(submission, sample)
    np.testing.assert_array_equal(submission[ID], frames["test"][ID])
    with pytest.raises(ValueError, match="순서"):
        validate_submission(submission.iloc[::-1], sample)
    with pytest.raises(ValueError, match="목록"):
        validate_submission(submission.iloc[:-1], sample)
    invalid = submission.copy()
    invalid.loc[1, ID] = invalid.loc[0, ID]
    with pytest.raises(ValueError, match="중복"):
        validate_submission(invalid, sample)
