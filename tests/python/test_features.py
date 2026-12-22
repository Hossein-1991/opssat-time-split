"""Oracles for the features: hand calculations and the authors' own file."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import (
    build_curves, build_features, build_normalised_features,
    count_peaks, curve_names, epoch_seconds, feature_names,
    harmonise_sampling, moving_average, resample_curve, segment_features,
)

DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.fixture(scope="module")
def telemetry():
    return pd.read_csv(DATA / "segments.csv")


@pytest.fixture(scope="module")
def ours(telemetry):
    return build_features(telemetry)


@pytest.fixture(scope="module")
def published():
    return pd.read_csv(DATA / "dataset.csv").sort_values("segment", ignore_index=True)


def toy_segments(sampling, n, segment=1, value=None):
    start = pd.Timestamp("2022-01-01", tz="UTC")
    return pd.DataFrame({
        "channel": "C", "segment": segment, "anomaly": 0, "train": 1,
        "sampling": sampling,
        "timestamp": [(start + pd.Timedelta(seconds=sampling * i)).isoformat() for i in range(n)],
        "value": np.arange(n, dtype=float) if value is None else value,
    })


# --- Hand-calculated oracle -------------------------------------------------

def test_segment_features_by_hand():
    # Values 0, 1, 0, 3 at t = 0, 5, 10, 20 s. Mean 1, variance (1+0+1+4)/4 = 1.5.
    # First differences 1, -1, 3: mean 1, variance (0+4+4)/3 = 8/3.
    # Second differences -2, 4: mean 1, variance 9.
    # Third central moment (-1 + 0 - 1 + 8)/4 = 1.5, so skew = 1.5 / 1.5**1.5.
    # Fourth central moment (1 + 0 + 1 + 16)/4 = 4.5, so excess kurtosis = 4.5/2.25 - 3 = -1.
    result = segment_features(np.array([0.0, 1.0, 0.0, 3.0]), np.array([0.0, 5.0, 10.0, 20.0]), 5)
    expected = {
        "mean": 1.0, "var": 1.5, "std": 1.5 ** 0.5, "len": 4, "duration": 20,
        "len_weighted": 20, "gaps_squared": 25 + 25 + 100, "var_div_duration": 0.075,
        "var_div_len": 0.375, "diff_var": 8 / 3, "diff2_var": 9.0,
        "skew": 1.5 ** -0.5, "kurtosis": -1.0, "n_peaks": 1,
    }
    for name, value in expected.items():
        assert result[name] == pytest.approx(value, rel=1e-12), name


def test_count_peaks_ignores_ripples_below_ten_percent_of_range():
    assert count_peaks(np.array([0, 10, 0, 0.5, 0, 10, 0])) == 2


# --- Golden dataset: the authors' published features --------------------------

@pytest.mark.parametrize("name", [n for n in feature_names() if not n.startswith("smooth")])
def test_matches_published_file(ours, published, name):
    np.testing.assert_array_equal(ours["segment"], published["segment"])
    np.testing.assert_allclose(ours[name], published[name], rtol=1e-6, atol=1e-15)


@pytest.mark.parametrize("name", ["smooth10_n_peaks", "smooth20_n_peaks"])
def test_smoothed_peak_counts_match_except_at_ties(ours, published, name):
    # On 12 of 4,246 counts the authors' np.convolve rounding decides whether a
    # flat top is one peak or two. Correct rounding gives a different count.
    different = ours[name].to_numpy() != published[name].to_numpy()
    assert different.sum() == 6
    assert np.abs(ours[name] - published[name]).max() <= 2


def test_identity_columns_match_published_file(ours, published):
    for mine, theirs in {"anomaly": "anomaly", "published_train": "train",
                         "channel": "channel", "sampling": "sampling"}.items():
        assert ours[mine].tolist() == published[theirs].tolist()


# --- Reference implementation --------------------------------------------------

@pytest.mark.parametrize("window", [10, 20])
@pytest.mark.parametrize("n", [5, 15, 40, 301])
def test_moving_average_agrees_with_numpy(window, n):
    values = np.random.default_rng(1).normal(size=n)
    reference = np.convolve(values, np.ones(window) / window, mode="same")
    np.testing.assert_allclose(moving_average(values, window), reference, atol=1e-12)


# --- Invariants ----------------------------------------------------------------

def test_shifting_the_signal_only_moves_the_mean():
    seconds = np.arange(50.0)
    values = np.random.default_rng(2).normal(size=50)
    before, after = (segment_features(v, seconds, 1) for v in (values, values + 7))
    assert after["mean"] == pytest.approx(before["mean"] + 7)
    for name in ("var", "kurtosis", "skew", "diff_var", "n_peaks"):
        assert after[name] == pytest.approx(before[name], rel=1e-9), name


def test_harmonise_keeps_every_fifth_sample_and_is_idempotent():
    fast = toy_segments(sampling=1, n=23)
    once = harmonise_sampling(fast, 5)
    assert once["value"].tolist() == [0, 5, 10, 15, 20]
    pd.testing.assert_frame_equal(harmonise_sampling(once, 5), once)


def test_harmonise_leaves_slow_segments_and_its_input_alone(telemetry):
    before = telemetry.copy()
    result = harmonise_sampling(telemetry, 5)
    pd.testing.assert_frame_equal(telemetry, before)
    slow = telemetry[telemetry["sampling"] == 5]
    assert (result["segment"].isin(slow["segment"])).sum() == len(slow)
    assert set(result["segment"]) == set(telemetry["segment"])


# --- Raw curves --------------------------------------------------------------------

def test_resampled_curve_by_hand():
    # Values 0, 2, 4 at t = 0, 1, 3 s: mean 2, variance 8/3. On the grid
    # 0, 1, 2, 3 s, interpolation gives 0, 2, 3, 4.
    result = resample_curve(np.array([0.0, 2.0, 4.0]), np.array([0.0, 1.0, 3.0]), 4)
    np.testing.assert_allclose(result, np.array([-2, 0, 1, 2]) / (8 / 3) ** 0.5)


def test_curve_keeps_shape_but_not_level_size_or_clock():
    values, seconds = np.random.default_rng(3).normal(size=40), np.arange(40.0)
    np.testing.assert_allclose(
        resample_curve(values, seconds, 256),
        resample_curve(5 + 1e-5 * values, 100 + 2 * seconds, 256), atol=1e-9,
    )


def test_constant_curve_is_zero_not_nan():
    np.testing.assert_array_equal(resample_curve(np.ones(5), np.arange(5.0), 8), np.zeros(8))


def test_build_curves_has_one_complete_row_per_segment(telemetry, published):
    curves = build_curves(telemetry, 256)
    assert curves["segment"].tolist() == published["segment"].tolist()
    assert curves["anomaly"].tolist() == published["anomaly"].tolist()
    assert np.isfinite(curves[list(curve_names(256))].to_numpy()).all()


def test_normalised_features_ignore_level_size_and_sampling_rate():
    # The same wave: slow and small, or five times as many readings, larger and higher.
    slow = toy_segments(5, 60, segment=1, value=np.sin(np.arange(60) * 5 / 20))
    fast = toy_segments(1, 296, segment=2, value=7 + 100 * np.sin(np.arange(296) / 20))
    rows = build_normalised_features(build_curves(pd.concat([slow, fast]), 256), 256)
    for name in ("len", "duration", "mean", "n_peaks", "smooth10_n_peaks"):
        assert rows[name][0] == pytest.approx(rows[name][1], abs=0.01), name
    for name in ("var", "skew", "kurtosis"):
        assert rows[name][0] == pytest.approx(rows[name][1], abs=0.02), name


def test_normalised_features_of_a_constant_segment_are_finite():
    flat = toy_segments(1, 20, value=np.ones(20))
    rows = build_normalised_features(build_curves(flat, 64), 64)
    assert np.isfinite(rows.to_numpy(dtype=float)).all()


# --- Bad input fails loudly -----------------------------------------------------

def test_errors():
    with pytest.raises(ValueError, match="too short"):
        segment_features(np.zeros(3), np.arange(3.0), 1)
    with pytest.raises(ValueError, match="same length"):
        segment_features(np.zeros(5), np.arange(4.0), 1)
    with pytest.raises(ValueError, match="finer"):
        harmonise_sampling(toy_segments(sampling=5, n=6), 1)
    with pytest.raises(ValueError, match="not constant"):
        build_features(toy_segments(1, 6).assign(anomaly=[0, 0, 0, 1, 1, 1]))
    with pytest.raises(ValueError, match="not increasing"):
        build_features(toy_segments(1, 6).iloc[::-1])
    with pytest.raises(ValueError, match="not increasing"):
        resample_curve(np.arange(3.0), np.array([0.0, 2.0, 1.0]), 8)
    with pytest.raises(ValueError):
        epoch_seconds(["not a date"])
