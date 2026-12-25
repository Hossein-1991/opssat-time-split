"""The saved models: same answers as the pipeline, and readable input errors."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from detectors import feature_model_names, fit_score, predict_saved, standardise, train_saved_models
from features import build_features, feature_names

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def features():
    # Our own features, as in the pipeline; the authors' file differs a little
    return build_features(pd.read_csv(ROOT / "data/segments.csv"))


@pytest.fixture(scope="module")
def saved():
    return pickle.loads((ROOT / "models/feature_models.pkl").read_bytes())


def run_predict(*arguments):
    return subprocess.run([sys.executable, "-B", str(ROOT / "predict.py"), *arguments],
                          capture_output=True, text=True, check=False)


def test_kept_models_answer_like_the_detectors_of_the_pipeline(features):
    columns = list(feature_names())
    train = features["published_train"].to_numpy() == 1
    x, y = features[columns].to_numpy(dtype=float), features["anomaly"].to_numpy()
    z_train, z_test = standardise(x[train], y[train], x[~train])
    # Through pickle, as the pipeline stores them
    kept = pickle.loads(pickle.dumps(train_saved_models(features, columns, seed=2137)))
    answers = predict_saved(kept, features[~train])
    for name in feature_model_names():
        score, flag = fit_score(name, z_train, y[train], z_test, seed=2137)
        rows = answers[answers["detector"] == name]
        np.testing.assert_allclose(rows["score"], score, rtol=0, atol=1e-12)
        assert np.array_equal(rows["flag"], flag)


# F1 on the published split, from results/real_splits.csv (calculated in R)
@pytest.mark.parametrize("name, label", [
    ("logistic", "Logistic regression"), ("random_forest", "Random forest"), ("xgboost", "XGBoost"),
    ("neural_network", "Neural network"), ("isolation_forest", "Isolation forest"),
])
def test_stored_file_reaches_the_published_results(features, saved, name, label):
    results = pd.read_csv(ROOT / "results/real_splits.csv")
    row = results[(results["split"] == "published") & (results["readings"] == "original") & (results["model"] == label)]
    test = features[features["published_train"] == 0]
    answers = predict_saved(saved, test)
    flag = answers.loc[answers["detector"] == name, "flag"]
    assert f1_score(test["anomaly"], flag) == pytest.approx(row["f1"].item(), abs=0.0006)


def test_a_missing_feature_is_an_error(features, saved):
    with pytest.raises(ValueError, match="missing features: skew"):
        predict_saved(saved, features.drop(columns="skew"))


def test_changing_a_feature_changes_the_answer():
    result = run_predict("--segment", "1665", "--set", "smooth10_n_peaks=2")
    assert result.returncode == 0, result.stderr
    assert "Changed: smooth10_n_peaks from" in result.stdout
    line = next(row for row in result.stdout.splitlines() if row.startswith("Neural network"))
    assert line.split()[3] == "normal" and line.split()[5] == "anomaly"


def test_save_edit_and_read_back(tmp_path):
    path = tmp_path / "my.csv"
    assert run_predict("--segment", "104", "--save", str(path)).returncode == 0
    result = run_predict("--csv", str(path))
    assert result.returncode == 0, result.stderr
    assert "1.00 anomaly" in result.stdout


@pytest.mark.parametrize("change", ["size=3", "len", "len=many"])
def test_wrong_changes_give_a_short_message(change):
    result = run_predict("--segment", "104", "--set", change)
    assert result.returncode != 0 and "Traceback" not in result.stderr
