"""Oracles for the splits: exact counts and conservation laws."""

import numpy as np
import pandas as pd
import pytest

from splits import (
    build_splits, chronological_split, first_controls, matched_random_split,
    months_ahead_split, original_splits,
)


@pytest.fixture
def toy():
    # Two channels, two campaigns. Segment ids are deliberately not in time order.
    n = 40
    january = pd.Timestamp("2022-01-10", tz="UTC").timestamp()
    june = pd.Timestamp("2022-06-01", tz="UTC").timestamp()
    start = np.r_[june + np.arange(20) * 60, january + np.arange(20) * 60]
    return pd.DataFrame({
        "segment": np.arange(1, n + 1), "start_s": start,
        "channel": np.tile(["A", "B"], n // 2),
        "anomaly": np.r_[np.tile([0, 0, 1, 1], 5), np.tile([0, 0, 0, 0, 1], 4)],
        "published_train": np.r_[np.ones(30, int), np.zeros(10, int)],
    })


def test_time_splits_never_train_on_the_future(toy):
    for mask in (months_ahead_split(toy, "2022-03-01"), chronological_split(toy, 27)):
        assert toy["start_s"][mask].max() <= toy["start_s"][~mask].min()


def test_months_ahead_uses_the_calendar_not_the_segment_id(toy):
    assert toy["segment"][months_ahead_split(toy, "2022-03-01")].tolist() == list(range(21, 41))


def test_control_keeps_every_channel_by_class_count(toy):
    reference = chronological_split(toy, 27)
    control = matched_random_split(toy, reference, seed=5)
    cells = [toy["channel"], toy["anomaly"]]
    pd.testing.assert_series_equal(
        pd.Series(control).groupby(cells).sum(), pd.Series(reference).groupby(cells).sum()
    )
    assert not np.array_equal(control, reference)


def test_controls_are_reproducible_and_distinct(toy):
    reference = chronological_split(toy, 27)
    first, again, other = (matched_random_split(toy, reference, s) for s in (1, 1, 2))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_every_split_uses_every_segment_once(toy):
    splits = build_splits(toy, "2022-03-01", n_controls=3, seed=1)
    assert splits["split"].nunique() == 1 + 2 * (1 + 3)
    for _, rows in splits.groupby("split"):
        assert sorted(rows["segment"]) == toy["segment"].tolist()


def test_future_flag_equals_test_set_of_time_split(toy):
    splits = build_splits(toy, "2022-03-01", n_controls=1, seed=1)
    time_rows = splits[splits["kind"] == "time"]
    assert (time_rows["future"] == 1 - time_rows["is_train"]).all()


def test_slow_detectors_get_the_same_splits_as_the_others(toy):
    splits = build_splits(toy, "2022-03-01", n_controls=4, seed=1)
    assert set(original_splits(splits)["kind"]) == {"original", "time"}
    assert original_splits(splits)["split"].nunique() == 3
    few = first_controls(splits, "months_ahead", 2)
    assert set(few["split"]) == {"months_ahead-control-001", "months_ahead-control-002"}
    same = splits[splits["split"].isin(few["split"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(few, same)
    with pytest.raises(ValueError, match="does not have"):
        first_controls(splits, "months_ahead", 5)


def test_errors(toy):
    with pytest.raises(ValueError):
        chronological_split(toy, len(toy))
    with pytest.raises(ValueError):
        matched_random_split(toy, np.ones(3, dtype=bool), seed=1)
