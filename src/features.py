"""Turn raw OPS-SAT telemetry into model inputs: 18 features, or the curve itself.

The feature definitions follow the dataset authors' `dataset_generator.ipynb`.
Every function is pure: inputs come in as arguments, a new object goes out.
"""

import math

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew


def feature_names():
    """The 18 model inputs, in the order used by the dataset authors."""
    return (
        "mean", "var", "std", "len", "duration", "len_weighted",
        "gaps_squared", "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks",
        "var_div_duration", "var_div_len", "diff_peaks", "diff2_peaks",
        "diff_var", "diff2_var", "kurtosis", "skew",
    )


def count_peaks(values):
    """Count peaks whose prominence is at least 10% of the signal's range."""
    prominence = 0.1 * (np.max(values) - np.min(values))
    return len(find_peaks(values, prominence=prominence)[0])


def moving_average(values, window):
    """Centred moving average, zero-padded, aligned like np.convolve(mode="same").

    `math.fsum` gives the correctly rounded sum. `np.convolve` does not: its
    rounding depends on the CPU, and a 1e-17 difference is enough to change a
    peak count when the signal has a flat top.
    """
    if len(values) < 1 or window < 1:
        raise ValueError("moving_average needs at least one value and window >= 1")
    padded = np.concatenate(
        [np.zeros(window - 1), np.asarray(values, dtype=float), np.zeros(window - 1)]
    )
    n_full = len(values) + window - 1
    full = [math.fsum(padded[i:i + window]) / window for i in range(n_full)]
    size = max(len(values), window)
    offset = (n_full - size) // 2
    return np.array(full[offset:offset + size])


def segment_features(values, seconds, sampling):
    """Features of one segment, from its values and timestamps in seconds."""
    if len(values) != len(seconds):
        raise ValueError("values and seconds must have the same length")
    if len(values) < 4:
        raise ValueError(f"segment too short for second differences: {len(values)}")
    diff1 = np.diff(values)
    diff2 = np.diff(values, n=2)
    duration = float(seconds[-1] - seconds[0])
    variance = float(np.var(values))
    return {
        "mean": float(np.mean(values)),
        "var": variance,
        "std": float(np.std(values)),
        "len": float(len(values)),
        "duration": duration,
        "len_weighted": float(sampling * len(values)),
        "gaps_squared": float(np.sum(np.diff(seconds) ** 2)),
        "n_peaks": float(count_peaks(values)),
        "smooth10_n_peaks": float(count_peaks(moving_average(values, 10))),
        "smooth20_n_peaks": float(count_peaks(moving_average(values, 20))),
        "var_div_duration": variance / duration,
        "var_div_len": variance / len(values),
        "diff_peaks": float(count_peaks(diff1)),
        "diff2_peaks": float(count_peaks(diff2)),
        "diff_var": float(np.var(diff1)),
        "diff2_var": float(np.var(diff2)),
        "kurtosis": float(kurtosis(values)),
        "skew": float(skew(values)),
    }


def epoch_seconds(timestamps):
    """UTC timestamps (text or datetime) as seconds since 1970."""
    parsed = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True), utc=True)
    if parsed.isna().any():
        raise ValueError("unparseable timestamp in telemetry")
    return ((parsed - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy()


def build_features(segments):
    """One row per segment: identity columns, start/end time, 18 features."""
    ordered = segments.assign(seconds=epoch_seconds(segments["timestamp"]))
    rows = []
    for segment_id, group in ordered.groupby("segment", sort=True):
        constant = ("channel", "sampling", "anomaly", "train")
        for column in constant:
            if group[column].nunique() != 1:
                raise ValueError(f"segment {segment_id}: {column} is not constant")
        seconds = group["seconds"].to_numpy()
        if np.any(np.diff(seconds) <= 0):
            raise ValueError(f"segment {segment_id}: timestamps are not increasing")
        first = group.iloc[0]
        identity = {
            "segment": int(segment_id),
            "channel": str(first["channel"]),
            "sampling": int(first["sampling"]),
            "anomaly": int(first["anomaly"]),
            "published_train": int(first["train"]),
            "start_s": float(seconds[0]),
            "end_s": float(seconds[-1]),
        }
        rows.append(
            identity
            | segment_features(group["value"].to_numpy(), seconds, identity["sampling"])
        )
    return pd.DataFrame(rows)


def curve_names(n_points):
    """Column names of a resampled curve: p000, p001, ..."""
    return tuple(f"p{i:03d}" for i in range(n_points))


def resample_curve(values, seconds, n_points):
    """The shape of one segment: `n_points` values, evenly spaced in time.

    Linear interpolation gives every segment the same length. Subtracting the
    mean and dividing by the standard deviation leaves only the shape, so the
    level, size and duration of the signal are not passed on. A constant
    segment becomes all zeros.
    """
    if len(values) != len(seconds) or len(values) < 2:
        raise ValueError("need at least two values, and one timestamp per value")
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("timestamps are not increasing")
    grid = np.linspace(seconds[0], seconds[-1], n_points)
    spread = np.std(values)
    return (np.interp(grid, seconds, values) - np.mean(values)) / (spread if spread > 0 else 1.0)


def build_curves(segments, n_points):
    """One row per segment: id, label and the resampled raw curve."""
    ordered = segments.assign(seconds=epoch_seconds(segments["timestamp"]))
    groups = [(int(key), group) for key, group in ordered.groupby("segment", sort=True)]
    curves = np.stack([
        resample_curve(group["value"].to_numpy(), group["seconds"].to_numpy(), n_points)
        for _, group in groups
    ])
    identity = pd.DataFrame({
        "segment": [key for key, _ in groups],
        "anomaly": [int(group["anomaly"].iloc[0]) for _, group in groups],
    })
    return pd.concat([identity, pd.DataFrame(curves, columns=curve_names(n_points))], axis=1)


def build_normalised_features(curves, n_points):
    """The same 18 features, computed on curves from `build_curves`.

    Every curve has the same length, mean and spread, so only features that
    describe its shape still vary. This separates the effect of normalising a
    segment from the effect of learning from the raw curve. A constant curve
    has no skew or kurtosis; both are set to 0.
    """
    clock = np.arange(n_points, dtype=float)
    values = curves[list(curve_names(n_points))].to_numpy()
    features = pd.DataFrame([segment_features(curve, clock, 1) for curve in values])
    return pd.concat([curves[["segment", "anomaly"]], features.fillna(0.0)], axis=1)


def harmonise_sampling(segments, step):
    """Thin every segment to one sample per `step` seconds.

    January telemetry was sampled every 5 s, most June telemetry every 1 s.
    Keeping the first sample of each `step`-second bin puts both campaigns on
    the same footing. Segments already sampled at `step` are left untouched.
    """
    if (segments["sampling"] > step).any():
        raise ValueError("cannot thin a segment to a finer step than it was sampled at")
    seconds = pd.Series(epoch_seconds(segments["timestamp"]), index=segments.index)
    elapsed = seconds - seconds.groupby(segments["segment"]).transform("min")
    bins = pd.DataFrame({"segment": segments["segment"], "bin": elapsed // step})
    keep = (segments["sampling"] == step) | ~bins.duplicated()
    return segments[keep].assign(sampling=step).reset_index(drop=True)
