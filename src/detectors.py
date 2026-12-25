"""Anomaly detectors, all behind one interface.

`fit_score(name, x_train, y_train, x_test, seed)` returns a score per test
segment (higher = more anomalous) and a 0/1 flag at the model's own default
threshold. No threshold is tuned on test data anywhere.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def as_float_tensor(values):
    """Copy to a 32-bit tensor; Arrow hands us read-only arrays."""
    return torch.from_numpy(np.array(values, dtype=np.float32, copy=True))


def make_dense_network(n_inputs, hidden=(64, 32), dropout=0.2):
    """Fully connected net with batch normalisation and dropout, for features."""
    layers = []
    width = n_inputs
    for units in hidden:
        layers += [
            torch.nn.Linear(width, units),
            torch.nn.BatchNorm1d(units),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
        ]
        width = units
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))


class CurveNetwork(torch.nn.Module):
    """1D convolutional net for raw curves.

    Four convolution layers look for local shapes such as jumps. Taking the
    mean and the maximum over time then asks "how common is this shape?" and
    "does it occur at all?".
    """

    def __init__(self, channels=16, dropout=0.2):
        super().__init__()
        layers = []
        sizes = [(1, channels, 9, 4), (channels, channels, 5, 2),
                 (channels, 2 * channels, 5, 2), (2 * channels, 2 * channels, 3, 1)]
        for n_in, n_out, kernel, stride in sizes:
            layers += [
                torch.nn.Conv1d(n_in, n_out, kernel, stride=stride, padding=kernel // 2),
                torch.nn.BatchNorm1d(n_out),
                torch.nn.ReLU(),
            ]
        self.convolutions = torch.nn.Sequential(*layers)
        self.output = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(4 * channels, 1)
        )

    def forward(self, curves):
        shapes = self.convolutions(curves.unsqueeze(1))
        return self.output(torch.cat([shapes.mean(dim=2), shapes.amax(dim=2)], dim=1))


class RecurrentNetwork(torch.nn.Module):
    """Bidirectional GRU for raw curves.

    It reads the curve point by point, once in each direction, and carries a
    memory along. Mean and maximum over time follow, as in `CurveNetwork`.
    """

    def __init__(self, units=32, dropout=0.2):
        super().__init__()
        self.reader = torch.nn.GRU(1, units, batch_first=True, bidirectional=True)
        self.output = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(4 * units, 1)
        )

    def forward(self, curves):
        states, _ = self.reader(curves.unsqueeze(2))
        return self.output(torch.cat([states.mean(dim=1), states.amax(dim=1)], dim=1))


def train_network(x, y, seed, make_network, epochs, batch_size, learning_rate, weight_decay=1e-4,
                  one_cycle=False, max_gradient=None):
    """Train one network. The caller's random state is left untouched.

    With `one_cycle`, the learning rate rises to `learning_rate` and then falls
    to almost zero, which helps short training runs settle. `max_gradient`
    limits the size of each update, which keeps recurrent networks stable.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        inputs = as_float_tensor(x)
        target = as_float_tensor(y)
        network = make_network()
        optimiser = torch.optim.AdamW(
            network.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        n_steps = epochs * (len(inputs) // batch_size)
        schedule = (
            torch.optim.lr_scheduler.OneCycleLR(optimiser, learning_rate, total_steps=n_steps)
            if one_cycle else None
        )
        loss_function = torch.nn.BCEWithLogitsLoss()
        network.train()
        for _ in range(epochs):
            order = torch.randperm(len(inputs))
            # Drop the incomplete last batch: batch norm needs a full one.
            for start in range(0, len(inputs) - batch_size + 1, batch_size):
                batch = order[start:start + batch_size]
                optimiser.zero_grad()
                loss = loss_function(network(inputs[batch]).squeeze(1), target[batch])
                loss.backward()
                if max_gradient is not None:
                    torch.nn.utils.clip_grad_norm_(network.parameters(), max_gradient)
                optimiser.step()
                if schedule is not None:
                    schedule.step()
        network.eval()
    return network


def anomaly_probability(network, x):
    """Probability of an anomaly for each row of `x`."""
    with torch.no_grad():
        return torch.sigmoid(network(as_float_tensor(x)).squeeze(1)).double().numpy()


def train_dense_members(x_train, y_train, seed, n_members=3):
    """Three dense nets with different seeds; their mean damps seed noise."""
    return [
        train_network(x_train, y_train, seed + member,
                      make_network=lambda: make_dense_network(x_train.shape[1]),
                      epochs=60, batch_size=256, learning_rate=5e-3)
        for member in range(n_members)
    ]


def convolution_probability(x_train, y_train, x_test, seed):
    """Probability from one convolutional net on raw curves."""
    network = train_network(x_train, y_train, seed, make_network=CurveNetwork,
                            epochs=20, batch_size=64, learning_rate=6e-3,
                            weight_decay=1e-3, one_cycle=True)
    return anomaly_probability(network, x_test)


def recurrent_probability(x_train, y_train, x_test, seed):
    """Probability from one GRU on raw curves.

    Learning rate and epochs were chosen by cross-validation inside the
    published training set, on a GPU (see colab/README.md).
    """
    network = train_network(x_train, y_train, seed, make_network=RecurrentNetwork,
                            epochs=40, batch_size=64, learning_rate=1e-2,
                            weight_decay=1e-3, one_cycle=True, max_gradient=1.0)
    return anomaly_probability(network, x_test)


def line_error(curves, first=32, horizon=16, recent=8):
    """How badly does a straight line continue each curve, in its worst window?

    A line through the `recent` last points predicts the next `horizon` points.
    This slides along the curve in both directions; the largest mean absolute
    error is the score. Nothing is learned from data.
    """
    n_points = curves.shape[1]
    if n_points < first + horizon or first < recent:
        raise ValueError("curves are too short for these windows")
    worst = np.zeros(len(curves))
    for direction in (curves, curves[:, ::-1]):
        for start in range(first, n_points - horizon + 1, horizon):
            slope, level = np.polyfit(np.arange(recent), direction[:, start - recent:start].T, 1)
            steps = np.arange(recent, recent + horizon)
            line = level[:, None] + slope[:, None] * steps
            error = np.abs(direction[:, start:start + horizon] - line).mean(axis=1)
            worst = np.maximum(worst, error)
    return worst


def feature_model_names():
    """The detectors that read features and can be saved for later use."""
    return ("logistic", "random_forest", "xgboost", "neural_network", "isolation_forest")


def fit_feature_model(name, x_train, y_train, seed):
    """Train detector `name` on features and return the trained model."""
    if name == "isolation_forest":  # never sees the labels
        return IsolationForest(contamination=0.2, random_state=seed).fit(x_train)
    if name == "neural_network":
        return train_dense_members(x_train, y_train, seed)
    if name == "logistic":
        model = LogisticRegression(max_iter=5000)
    elif name == "random_forest":
        model = RandomForestClassifier(n_estimators=200, random_state=seed)
    elif name == "xgboost":
        model = XGBClassifier(random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"unknown detector: {name}")
    return model.fit(x_train, y_train)


def apply_feature_model(name, model, x):
    """Score and 0/1 flag of a trained feature model for each row of `x`."""
    if name == "isolation_forest":
        return -model.score_samples(x), (model.predict(x) == -1).astype(int)
    if name == "neural_network":
        score = np.mean([anomaly_probability(network, x) for network in model], axis=0)
    else:
        score = model.predict_proba(x)[:, 1]
    return score, (score >= 0.5).astype(int)


def fit_score(name, x_train, y_train, x_test, seed):
    """Fit detector `name`; return (score, flag) for the test rows."""
    if name == "straight_line":  # no training; flags the top 20%, as the isolation forest does
        score = line_error(x_test)
        return score, (score > np.quantile(line_error(x_train), 0.8)).astype(int)
    if name in ("raw_cnn", "gru"):
        train_and_score = {"raw_cnn": convolution_probability, "gru": recurrent_probability}[name]
        score = train_and_score(x_train, y_train, x_test, seed)
        return score, (score >= 0.5).astype(int)
    return apply_feature_model(name, fit_feature_model(name, x_train, y_train, seed), x_test)


def standardise(x_train, y_train, x_test):
    """Scale with the mean and SD of *nominal training* rows, as the authors do."""
    scaler = StandardScaler().fit(x_train[y_train == 0])
    return scaler.transform(x_train), scaler.transform(x_test)


def predict_splits(inputs, splits, name, variant, columns, seed, scale=True, label=None):
    """Test-set predictions of one detector on every split.

    `inputs` has one row per segment: features, or raw curves. Curves are
    already normalised one by one, so they use `scale=False`. `label` renames the
    detector in the output.
    """
    torch.set_num_threads(1)  # one thread: identical results on every core count
    indexed = inputs.set_index("segment")
    parts = []
    for split, rows in splits.groupby("split", sort=True):
        train_ids = rows.loc[rows["is_train"] == 1, "segment"]
        test_rows = rows[rows["is_train"] == 0]
        x_train = indexed.loc[train_ids, list(columns)].to_numpy(dtype=float)
        y_train = indexed.loc[train_ids, "anomaly"].to_numpy()
        x_test = indexed.loc[test_rows["segment"], list(columns)].to_numpy(dtype=float)
        if scale:
            x_train, x_test = standardise(x_train, y_train, x_test)
        score, flag = fit_score(name, x_train, y_train, x_test, seed)
        parts.append(pd.DataFrame({
            "detector": name if label is None else label,
            "variant": variant,
            "split": split,
            "segment": test_rows["segment"].to_numpy(),
            "score": score,
            "flag": flag,
        }))
    return pd.concat(parts, ignore_index=True)


def predict_variants(as_sampled, harmonised, splits, name, columns, seed, scale=True, label=None):
    """Run `predict_splits` on the original and the 5-second telemetry."""
    return pd.concat(
        [
            predict_splits(as_sampled, splits, name, "as_sampled", columns, seed, scale, label),
            predict_splits(harmonised, splits, name, "harmonised", columns, seed, scale, label),
        ],
        ignore_index=True,
    )


def train_saved_models(features, columns, seed):
    """Fit every feature model on the published training segments and keep it.

    The result is a plain dictionary of library objects, so it can be pickled.
    """
    torch.set_num_threads(1)
    train = features[features["published_train"] == 1]
    x = train[list(columns)].to_numpy(dtype=float)
    y = train["anomaly"].to_numpy()
    scaler = StandardScaler().fit(x[y == 0])  # nominal rows only, as in `standardise`
    scaled = scaler.transform(x)
    return {
        "columns": list(columns),
        "scaler": scaler,
        "models": {name: fit_feature_model(name, scaled, y, seed) for name in feature_model_names()},
    }


def predict_saved(saved, table):
    """One row per row of `table` and model: score, and 1 if it is an alarm."""
    missing = [name for name in saved["columns"] if name not in table.columns]
    if len(missing) > 0:
        raise ValueError(f"missing features: {', '.join(missing)}")
    x = table[saved["columns"]].to_numpy(dtype=float)
    scaled = saved["scaler"].transform(x)
    parts = []
    for name, model in saved["models"].items():
        score, flag = apply_feature_model(name, model, scaled)
        parts.append(pd.DataFrame({"row": range(len(table)), "detector": name, "score": score, "flag": flag}))
    return pd.concat(parts, ignore_index=True)
