"""Anomaly detectors, all behind one interface.

`fit_score(name, x_train, y_train, x_test, seed)` returns a score per test
segment (higher = more anomalous) and a 0/1 flag at the model's own default
threshold. No threshold is tuned on test data anywhere.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def as_float_tensor(values):
    """Copy to a 32-bit tensor; Arrow hands us read-only arrays."""
    return torch.from_numpy(np.array(values, dtype=np.float32, copy=True))


def make_network(n_inputs, hidden, dropout):
    """Fully connected net with batch normalisation and dropout."""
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


def train_network(x, y, seed, hidden=(64, 32), dropout=0.2, epochs=60,
                  batch_size=256, learning_rate=5e-3, weight_decay=1e-4):
    """Train one network. The caller's random state is left untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        inputs = as_float_tensor(x)
        target = as_float_tensor(y)
        network = make_network(inputs.shape[1], hidden, dropout)
        optimiser = torch.optim.AdamW(
            network.parameters(), lr=learning_rate, weight_decay=weight_decay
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
        network.eval()
    return network


def network_probability(x_train, y_train, x_test, seed, n_members=3):
    """Mean anomaly probability of a small ensemble, to damp seed noise."""
    inputs = as_float_tensor(x_test)
    members = []
    for member in range(n_members):
        network = train_network(x_train, y_train, seed + member)
        with torch.no_grad():
            members.append(torch.sigmoid(network(inputs).squeeze(1)).double().numpy())
    return np.mean(members, axis=0)


def fit_score(name, x_train, y_train, x_test, seed):
    """Fit detector `name`; return (score, flag) for the test rows."""
    if name == "isolation_forest":  # never sees the labels
        model = IsolationForest(contamination=0.2, random_state=seed).fit(x_train)
        return -model.score_samples(x_test), (model.predict(x_test) == -1).astype(int)
    if name == "neural_network":
        score = network_probability(x_train, y_train, x_test, seed)
        return score, (score >= 0.5).astype(int)
    if name == "logistic":
        model = LogisticRegression(max_iter=5000)
    elif name == "random_forest":
        model = RandomForestClassifier(n_estimators=200, random_state=seed)
    elif name == "gradient_boosting":
        model = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(f"unknown detector: {name}")
    score = model.fit(x_train, y_train).predict_proba(x_test)[:, 1]
    return score, (score >= 0.5).astype(int)


def standardise(x_train, y_train, x_test):
    """Scale with the mean and SD of *nominal training* rows, as the authors do."""
    scaler = StandardScaler().fit(x_train[y_train == 0])
    return scaler.transform(x_train), scaler.transform(x_test)


def predict_splits(features, splits, name, variant, columns, seed):
    """Test-set predictions of one detector on every split."""
    indexed = features.set_index("segment")
    parts = []
    for split, rows in splits.groupby("split", sort=True):
        train_ids = rows.loc[rows["is_train"] == 1, "segment"]
        test_rows = rows[rows["is_train"] == 0]
        x_train = indexed.loc[train_ids, list(columns)].to_numpy(dtype=float)
        y_train = indexed.loc[train_ids, "anomaly"].to_numpy()
        x_test = indexed.loc[test_rows["segment"], list(columns)].to_numpy(dtype=float)
        z_train, z_test = standardise(x_train, y_train, x_test)
        score, flag = fit_score(name, z_train, y_train, z_test, seed)
        parts.append(pd.DataFrame({
            "detector": name,
            "variant": variant,
            "split": split,
            "segment": test_rows["segment"].to_numpy(),
            "score": score,
            "flag": flag,
        }))
    return pd.concat(parts, ignore_index=True)


def predict_variants(as_sampled, harmonised, splits, name, columns, seed):
    """Run `predict_splits` on the original and the 5-second telemetry."""
    torch.set_num_threads(1)  # one thread: identical results on every core count
    return pd.concat(
        [
            predict_splits(as_sampled, splits, name, "as_sampled", columns, seed),
            predict_splits(harmonised, splits, name, "harmonised", columns, seed),
        ],
        ignore_index=True,
    )
