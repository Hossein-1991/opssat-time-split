"""Does the GRU need curves of equal length? A side experiment, run by hand.

    nix develop --command python -B experiments/gru_original_length.py

The pipeline's GRU reads every segment as 256 normalised points. Here the same
GRU also reads segments at their original length. Only the input changes:

  resized          256 points, normalised (as in the pipeline)
  original         every reading, normalised
  original_5s      one reading per 5 seconds, normalised
  original_values  every reading, not normalised per segment

Network, training settings and seeds are the same for all four. The settings
were chosen for `resized`, which may favour it a little.
"""

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import (  # noqa: E402
    build_curves, build_features, curve_names, harmonise_sampling,
)
from splits import chronological_split, months_ahead_split, published_split  # noqa: E402

SEEDS = {"months_ahead": 5, "chronological": 3, "published": 3}
INPUTS = ("resized", "original", "original_5s", "original_values")


class VariableLengthGRU(torch.nn.Module):
    """`RecurrentNetwork` from src/detectors.py, for a batch of unequal lengths."""

    def __init__(self, units=32, dropout=0.2):
        super().__init__()
        self.reader = torch.nn.GRU(1, units, batch_first=True, bidirectional=True)
        self.output = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(4 * units, 1)
        )

    def forward(self, series):
        lengths = torch.tensor([len(one) for one in series])
        padded = torch.nn.utils.rnn.pad_sequence(series, batch_first=True).unsqueeze(2)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            padded, lengths, batch_first=True, enforce_sorted=False
        )
        states, _ = torch.nn.utils.rnn.pad_packed_sequence(self.reader(packed)[0], batch_first=True)
        # Mean and maximum over the real readings only, never over the padding.
        padding = (torch.arange(states.shape[1])[None, :] >= lengths[:, None]).unsqueeze(2)
        mean = states.masked_fill(padding, 0).sum(dim=1) / lengths[:, None]
        largest = states.masked_fill(padding, -torch.inf).amax(dim=1)
        return self.output(torch.cat([mean, largest], dim=1)).squeeze(1)


def train_and_score(series, truth, train, seed):
    """Same recipe as `recurrent_probability` in src/detectors.py."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    inputs = [torch.tensor(np.asarray(one), dtype=torch.float32) for one in series]
    target = torch.tensor(truth, dtype=torch.float32)
    rows, epochs, batch_size = np.flatnonzero(train), 40, 64
    network = VariableLengthGRU()
    optimiser = torch.optim.AdamW(network.parameters(), lr=1e-2, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, 1e-2, total_steps=epochs * (len(rows) // batch_size)
    )
    loss_function = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        order = rows[torch.randperm(len(rows)).numpy()]
        for start in range(0, len(rows) - batch_size + 1, batch_size):
            batch = order[start:start + batch_size]
            optimiser.zero_grad()
            loss_function(network([inputs[i] for i in batch]), target[batch]).backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
            schedule.step()
    network.eval()
    with torch.no_grad():
        return torch.sigmoid(network([inputs[i] for i in np.flatnonzero(~train)])).numpy()


def series_of(telemetry):
    """One array of readings per segment, ordered by segment id."""
    return [group["value"].to_numpy(dtype=float) for _, group in telemetry.groupby("segment", sort=True)]


def normalise(values):
    spread = np.std(values)
    return (values - np.mean(values)) / (spread if spread > 0 else 1.0)


def make_inputs(name, telemetry, channel, truth, train):
    if name == "resized":
        return list(build_curves(telemetry, 256)[list(curve_names(256))].to_numpy())
    if name == "original":
        return [normalise(values) for values in series_of(telemetry)]
    if name == "original_5s":
        return [normalise(values) for values in series_of(harmonise_sampling(telemetry, 5))]
    # Channels have very different units, so scale per channel, on normal training data only.
    series = series_of(telemetry)
    scaled = [None] * len(series)
    for one in np.unique(channel):
        nominal = np.concatenate([series[i] for i in np.flatnonzero((channel == one) & train & (truth == 0))])
        for i in np.flatnonzero(channel == one):
            scaled[i] = (series[i] - nominal.mean()) / nominal.std()
    return scaled


def run(name, design, seed):
    telemetry = pd.read_csv(ROOT / "data/segments.csv")
    features = build_features(telemetry)
    truth = features["anomaly"].to_numpy()
    published = published_split(features)
    train = {
        "published": published,
        "months_ahead": months_ahead_split(features, "2022-03-01"),
        "chronological": chronological_split(features, int(published.sum())),
    }[design]
    series = make_inputs(name, telemetry, features["channel"].to_numpy(), truth, train)
    score = train_and_score(series, truth, train, seed)
    return {
        "input": name, "design": design, "seed": seed,
        "auc_pr": round(average_precision_score(truth[~train], score), 4),
        "f1": round(f1_score(truth[~train], score >= 0.5), 4),
    }


def main():
    jobs = [(name, design, 2137 + k) for design, n in SEEDS.items() for k in range(n) for name in INPUTS]
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for done in as_completed([pool.submit(run, *job) for job in jobs]):
            rows.append(done.result())
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows).sort_values(["design", "input", "seed"])
    table.to_csv(Path(__file__).with_name("gru_original_length.csv"), index=False)
    print(table.groupby(["design", "input"])[["auc_pr", "f1"]].agg(["mean", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
