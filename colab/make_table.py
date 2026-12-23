"""Turn colab_results.json into results.csv, the table the pipeline reads.

Run by hand after a new Colab run:  python colab/make_table.py
"""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def results_table(results):
    """One row per detector, AUC-PR only. Zero-shot detectors have no twins."""
    def row(detector, labels, entry, twins=None):
        score = {k: v["auc_pr"] if isinstance(v, dict) else v for k, v in entry.items()
                 if k in ("months", "hours", "published")}
        return {"detector": detector, "uses_labels": labels, "months_ahead": score["months"],
                "hours_ahead": score["hours"], "published": score["published"], "twins": twins}

    networks = results["networks"]
    rows = [row(f"{name} on curves", "yes", networks[name], networks[name]["twins"]["auc_pr"])
            for name in ("GRU", "CNN", "LSTM")]
    embedding = results["embedding"]
    rows.append(row("Chronos-3 embedding + logistic regression", "yes", embedding,
                    embedding["twins"]["auc_pr"]))
    zero_shot = results["zero_shot"]
    rows.append(row("Straight-line forecast error", "no", zero_shot["straight_line"]))
    rows.append(row("Chronos-3 zero-shot forecast error", "no", zero_shot["chronos_error"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = results_table(json.loads((HERE / "colab_results.json").read_text()))
    table.to_csv(HERE / "results.csv", index=False)
