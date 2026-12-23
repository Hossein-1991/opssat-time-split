"""Train/test splits: the published one, two time-based ones, matched controls."""

import numpy as np
import pandas as pd


def published_split(features):
    """The authors' stratified random split, as a boolean training mask."""
    return features["published_train"].to_numpy() == 1


def months_ahead_split(features, cutoff):
    """Train on every segment that starts before `cutoff`, test on the rest."""
    cutoff_s = pd.Timestamp(cutoff, tz="UTC").timestamp()
    return features["start_s"].to_numpy() < cutoff_s


def chronological_split(features, n_train):
    """Train on the `n_train` oldest segments (ties broken by segment id)."""
    if not 0 < n_train < len(features):
        raise ValueError("n_train must leave at least one training and one test segment")
    order = np.lexsort((features["segment"].to_numpy(), features["start_s"].to_numpy()))
    mask = np.zeros(len(features), dtype=bool)
    mask[order[:n_train]] = True
    return mask


def matched_random_split(features, reference_mask, seed):
    """Random split with the reference split's exact composition.

    Within each channel x class cell, the same number of segments goes to
    training as in `reference_mask`. Training size, test size, anomaly rate and
    channel mix are therefore identical; only the time order is destroyed.
    """
    if len(reference_mask) != len(features):
        raise ValueError("reference_mask must have one entry per segment")
    generator = np.random.default_rng(seed)
    cells = (features["channel"] + "|" + features["anomaly"].astype(str)).to_numpy()
    mask = np.zeros(len(features), dtype=bool)
    for cell in np.unique(cells):
        members = np.flatnonzero(cells == cell)
        n_train = int(reference_mask[members].sum())
        mask[generator.choice(members, size=n_train, replace=False)] = True
    return mask


def build_splits(features, cutoff, n_controls, seed):
    """Long table: one row per split and segment.

    `future` marks segments in the test window of the design's time split, so
    controls can also be scored on exactly that period.
    """
    published = published_split(features)
    time_splits = {
        "months_ahead": months_ahead_split(features, cutoff),
        "chronological": chronological_split(features, int(published.sum())),
    }

    def as_rows(design, kind, rep, mask, future):
        return pd.DataFrame({
            "split": f"{design}-{kind}-{rep:03d}",
            "design": design,
            "kind": kind,
            "rep": rep,
            "segment": features["segment"].to_numpy(),
            "is_train": mask.astype(int),
            "future": future.astype(int),
        })

    everything = np.ones(len(features), dtype=bool)
    parts = [as_rows("published", "original", 0, published, everything)]
    for index, (design, mask) in enumerate(time_splits.items()):
        parts.append(as_rows(design, "time", 0, mask, ~mask))
        for rep in range(1, n_controls + 1):
            control = matched_random_split(features, mask, [seed, index, rep])
            parts.append(as_rows(design, "control", rep, control, ~mask))
    return pd.concat(parts, ignore_index=True)


def original_splits(splits):
    """The published split and the two time splits, without controls."""
    return splits[splits["kind"] != "control"].reset_index(drop=True)


def first_controls(splits, design, n_controls):
    """The first `n_controls` matched controls of one design, for slow detectors."""
    chosen = splits[(splits["kind"] == "control") & (splits["design"] == design)
                    & (splits["rep"] <= n_controls)]
    if chosen["split"].nunique() != n_controls:
        raise ValueError(f"{design} does not have {n_controls} controls")
    return chosen.reset_index(drop=True)
