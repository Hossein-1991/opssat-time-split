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


def train_network(x, y, seed, make_network, epochs, batch_size, learning_rate, weight_decay=1e-4,
                  one_cycle=False):
    """Train one network. The caller's random state is left untouched.

    With `one_cycle`, the learning rate rises to `learning_rate` and then falls
    to almost zero, which helps short training runs settle.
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
                optimiser.step()
                if schedule is not None:
                    schedule.step()
        network.eval()
    return network


def anomaly_probability(network, x):
    """Probability of an anomaly for each row of `x`."""
    with torch.no_grad():
        return torch.sigmoid(network(as_float_tensor(x)).squeeze(1)).double().numpy()


def dense_probability(x_train, y_train, x_test, seed, n_members=3):
    """Mean probability of three dense nets, to damp seed noise."""
    members = [
        train_network(x_train, y_train, seed + member,
                      make_network=lambda: make_dense_network(x_train.shape[1]),
                      epochs=60, batch_size=256, learning_rate=5e-3)
        for member in range(n_members)
    ]
    return np.mean([anomaly_probability(network, x_test) for network in members], axis=0)


def curve_probability(x_train, y_train, x_test, seed):
    """Probability from one convolutional net on raw curves."""
    network = train_network(x_train, y_train, seed, make_network=CurveNetwork,
                            epochs=20, batch_size=64, learning_rate=6e-3,
                            weight_decay=1e-3, one_cycle=True)
    return anomaly_probability(network, x_test)


def fit_score(name, x_train, y_train, x_test, seed):
    """Fit detector `name`; return (score, flag) for the test rows."""
    if name == "isolation_forest":  # never sees the labels
        model = IsolationForest(contamination=0.2, random_state=seed).fit(x_train)
        return -model.score_samples(x_test), (model.predict(x_test) == -1).astype(int)
    if name in ("neural_network", "raw_cnn"):
        probability = dense_probability if name == "neural_network" else curve_probability
        score = probability(x_train, y_train, x_test, seed)
        return score, (score >= 0.5).astype(int)
    if name == "logistic":
        model = LogisticRegression(max_iter=5000)
    elif name == "random_forest":
        model = RandomForestClassifier(n_estimators=200, random_state=seed)
    elif name == "xgboost":
        model = XGBClassifier(random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"unknown detector: {name}")
    score = model.fit(x_train, y_train).predict_proba(x_test)[:, 1]
    return score, (score >= 0.5).astype(int)


def standardise(x_train, y_train, x_test):
    """Scale with the mean and SD of *nominal training* rows, as the authors do."""
    scaler = StandardScaler().fit(x_train[y_train == 0])
    return scaler.transform(x_train), scaler.transform(x_test)


def predict_splits(inputs, splits, name, variant, columns, seed, scale=True, label=None):
    """Test-set predictions of one detector on every split.

    `inputs` has one row per segment: features, or raw curves. Curves are
    already normalised one by one, so they use `scale=False`. `label` renames the detector in the output.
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


def predict_variants(as_sampled, harmonised, splits, name, columns, seed, label=None):
    """Run `predict_splits` on the original and the 5-second telemetry."""
    return pd.concat(
        [
            predict_splits(as_sampled, splits, name, "as_sampled", columns, seed, label=label),
            predict_splits(harmonised, splits, name, "harmonised", columns, seed, label=label),
        ],
        ignore_index=True,
    )
