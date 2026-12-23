"""The table the pipeline reads must say what the Colab run returned."""

import json
import sys
from pathlib import Path

import pandas as pd

COLAB = Path(__file__).resolve().parents[2] / "colab"
sys.path.insert(0, str(COLAB))

from make_table import results_table  # noqa: E402


def test_results_table_matches_the_untouched_colab_output():
    results = json.loads((COLAB / "colab_results.json").read_text())
    pd.testing.assert_frame_equal(results_table(results), pd.read_csv(COLAB / "results.csv"))


def test_gru_row_by_hand():
    # Mean of the five seeds in colab_results.json, 0.9440 0.9533 0.9441 0.9445 0.9601
    table = pd.read_csv(COLAB / "results.csv").set_index("detector")
    assert abs(table.loc["GRU on curves", "months_ahead"] - 0.9492) < 5e-5
