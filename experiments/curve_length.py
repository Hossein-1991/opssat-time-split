"""How many points should a curve have? A side experiment, run by hand.

    nix develop --command python -B experiments/curve_length.py

5-fold cross-validation inside the published training set, so no test segment
is used. The GRU and the CNN keep their settings; only the curve length changes.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detectors import fit_score  # noqa: E402
from features import build_curves, build_features, curve_names  # noqa: E402
from splits import published_split  # noqa: E402

LENGTHS = (32, 64, 128, 256, 512)
MODELS = ("gru", "raw_cnn")


def run(n_points, fold):
    torch.set_num_threads(1)
    telemetry = pd.read_csv(ROOT / "data/segments.csv")
    features = build_features(telemetry)
    truth = features["anomaly"].to_numpy()
    inside = np.flatnonzero(published_split(features))
    folds = StratifiedKFold(5, shuffle=True, random_state=0).split(inside, truth[inside])
    train, held_out = [inside[rows] for rows in list(folds)[fold]]
    curves = build_curves(telemetry, n_points)[list(curve_names(n_points))].to_numpy()
    return [
        pd.DataFrame({
            "points": n_points, "model": model, "truth": truth[held_out],
            "score": fit_score(model, curves[train], truth[train], curves[held_out], 2137)[0],
        })
        for model in MODELS
    ]


def main():
    points, folds = zip(*product(LENGTHS, range(5)))
    with ProcessPoolExecutor(2) as pool:
        predictions = pd.concat([part for parts in pool.map(run, points, folds) for part in parts])
    table = pd.DataFrame([
        {"points": n, "model": model, "auc_pr": round(average_precision_score(g["truth"], g["score"]), 3)}
        for (n, model), g in predictions.groupby(["points", "model"])
    ])
    table.to_csv(Path(__file__).with_name("curve_length.csv"), index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
