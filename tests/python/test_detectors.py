"""Oracles for the detectors: known answers, invariants and no leakage."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from detectors import fit_score, line_error, predict_splits, standardise
from features import feature_names

DATA = Path(__file__).resolve().parents[2] / "data"
SUPERVISED = ["logistic", "random_forest", "xgboost", "neural_network"]


@pytest.fixture(scope="module")
def published():
    table = pd.read_csv(DATA / "dataset.csv")
    x = table[list(feature_names())].to_numpy(dtype=float)
    y = table["anomaly"].to_numpy()
    train = table["train"].to_numpy() == 1
    z_train, z_test = standardise(x[train], y[train], x[~train])
    return z_train, y[train], z_test, y[~train]


def test_logistic_regression_reproduces_the_paper(published):
    # Ruszczak et al. 2025, Scientific Data 12:710, Table 3, row LR.
    z_train, y_train, z_test, y_test = published
    score, flag = fit_score("logistic", z_train, y_train, z_test, seed=0)
    assert f1_score(y_test, flag) == pytest.approx(0.800, abs=0.0005)
    assert average_precision_score(y_test, score) == pytest.approx(0.931, abs=0.005)
    assert roc_auc_score(y_test, score) == pytest.approx(0.969, abs=0.005)


@pytest.mark.parametrize("name", SUPERVISED)
def test_detectors_separate_two_distant_clouds(name):
    generator = np.random.default_rng(0)
    y = np.repeat([0, 1], 300)
    x = generator.normal(size=(600, 4)) + 8 * y[:, None]
    score, flag = fit_score(name, x, y, x, seed=1)
    assert np.array_equal(flag, y)
    assert score[y == 1].min() > score[y == 0].max()


@pytest.mark.parametrize("name", ["raw_cnn", "gru", "straight_line"])
def test_curve_detectors_find_a_short_jump_anywhere(name):
    # Smooth waves against the same waves with one jump at a random place.
    generator = np.random.default_rng(5)
    y = np.tile([0, 1], 200)
    grid = np.linspace(0, 2 * np.pi, 256)
    x = np.sin(grid + generator.uniform(0, 6, (400, 1))) + generator.normal(0, 0.05, (400, 256))
    for row in np.flatnonzero(y):
        start = generator.integers(0, 246)
        x[row, start:start + 10] += 4
    score, _ = fit_score(name, x[:300], y[:300], x[300:], seed=1)
    assert roc_auc_score(y[300:], score) > 0.98


def test_line_error_by_hand():
    # Zero everywhere, then 2 from point 40 on. The line through the zeros says 0.
    # Forwards, the window 32-47 holds eight errors of 2: mean 1. Backwards the step
    # lies at point 24, before the first window, so every window there is flat.
    step = np.zeros((1, 64))
    step[0, 40:] = 2
    assert line_error(step)[0] == pytest.approx(1.0)


def test_line_error_is_zero_for_straight_lines_and_the_same_backwards():
    lines = np.outer([1.0, -3.0], np.arange(64)) + 5
    np.testing.assert_allclose(line_error(lines), 0, atol=1e-9)
    curves = np.random.default_rng(8).normal(size=(3, 64))
    np.testing.assert_allclose(line_error(curves), line_error(curves[:, ::-1]))
    with pytest.raises(ValueError, match="too short"):
        line_error(np.zeros((1, 40)))


def test_isolation_forest_ignores_labels(published):
    z_train, y_train, z_test, _ = published
    truth, _ = fit_score("isolation_forest", z_train, y_train, z_test, seed=3)
    flipped, _ = fit_score("isolation_forest", z_train, 1 - y_train, z_test, seed=3)
    np.testing.assert_allclose(truth, flipped)


def test_scaler_uses_nominal_training_rows_only():
    x_train = np.array([[0.0], [2.0], [1000.0]])
    z_train, z_test = standardise(x_train, np.array([0, 0, 1]), np.array([[3.0]]))
    np.testing.assert_allclose(z_train[:2], [[-1.0], [1.0]])
    np.testing.assert_allclose(z_test, [[2.0]])


@pytest.mark.parametrize("name", ["random_forest", "xgboost", "neural_network", "raw_cnn", "gru"])
def test_same_seed_same_answer_and_global_state_untouched(name):
    generator = np.random.default_rng(4)
    x, y = generator.normal(size=(400, 64)), generator.integers(0, 2, 400)
    before = torch.random.get_rng_state()
    first, _ = fit_score(name, x, y, x, seed=9)
    second, _ = fit_score(name, x, y, x, seed=9)
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)
    assert torch.equal(before, torch.random.get_rng_state())


def test_test_labels_cannot_reach_the_model():
    generator = np.random.default_rng(6)
    features = pd.DataFrame({"segment": range(80), "a": generator.normal(size=80),
                             "b": generator.normal(size=80), "anomaly": np.tile([0, 1], 40)})
    splits = pd.DataFrame({"split": "s", "segment": range(80),
                           "is_train": np.repeat([1, 0], 40)})
    corrupted = features.assign(
        anomaly=np.where(features["segment"] >= 40, 1 - features["anomaly"], features["anomaly"])
    )
    args = (splits, "random_forest", "as_sampled", ("a", "b"), 1)
    pd.testing.assert_frame_equal(
        predict_splits(features, *args), predict_splits(corrupted, *args)
    )


def test_unknown_detector_is_an_error():
    with pytest.raises(ValueError, match="unknown detector"):
        fit_score("magic", np.zeros((4, 1)), np.array([0, 1, 0, 1]), np.zeros((1, 1)), 0)
