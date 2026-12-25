"""Change features and see what the trained models say.

    python predict.py --segment 1665                            # an existing segment
    python predict.py --segment 1665 --features                 # ... and list its 18 features
    python predict.py --segment 1665 --set smooth10_n_peaks=2   # change one or more features
    python predict.py --segment 1665 --save my.csv              # write its features to a file
    python predict.py --csv my.csv                              # predict every row of a file

Nothing is trained here: the models come from models/feature_models.pkl.
"""

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from detectors import predict_saved  # noqa: E402
from features import build_features  # noqa: E402

LABELS = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "neural_network": "Neural network",
    "isolation_forest": "Isolation forest *",
}
FOOTNOTE = "* Its score is not a probability, but how unusual the segment is."


def parse_change(text, columns):
    """'len=35' -> ('len', 35.0)"""
    name, sign, number = text.partition("=")
    if sign == "" or name not in columns:
        raise SystemExit(f"Cannot use '{text}'. Write feature=number, with one of: {', '.join(columns)}")
    try:
        return name, float(number)
    except ValueError:
        raise SystemExit(f"'{number}' is not a number (in '{text}')") from None


def segment_row(segment_id):
    """Features of one segment, calculated from its raw readings."""
    telemetry = pd.read_csv(ROOT / "data/segments.csv")
    chosen = telemetry[telemetry["segment"] == segment_id]
    if chosen.empty:
        raise SystemExit(f"There is no segment {segment_id}. Segments go from 1 to {telemetry['segment'].max()}.")
    return build_features(chosen)


def answers(saved, table):
    """One row per row of `table` and one text column per model, such as '0.94 anomaly'."""
    result = predict_saved(saved, table)
    result["text"] = [f"{score:.2f} {'anomaly' if flag == 1 else 'normal'}"
                      for score, flag in zip(result["score"], result["flag"])]
    return result.pivot(index="row", columns="detector", values="text")[list(LABELS)].rename(columns=LABELS)


def show_segment(saved, segment_id, changes, list_features, save_to):
    row = segment_row(segment_id)
    first = row.iloc[0]
    truth = "anomaly" if first["anomaly"] == 1 else "normal"
    seen = "used for training, so the models have seen it" if first["published_train"] == 1 else "not used for training"
    print(f"Segment {segment_id}: really {truth}, {seen}.\n")
    changed = row.astype({name: float for name in changes}).assign(**changes)
    if list_features:
        print(changed[saved["columns"]].iloc[0].map("{:.6g}".format).to_string(), "\n")
    for name, value in changes.items():
        print(f"Changed: {name} from {first[name]:.6g} to {value:.6g}")
    table = answers(saved, row).T.set_axis(["original" if len(changes) > 0 else "answer"], axis=1)
    if len(changes) > 0:
        table["changed"] = answers(saved, changed).T[0]
        print()
    print(table.rename_axis(None).to_string())
    print(f"\n{FOOTNOTE}")
    if save_to is not None:
        changed[["segment", *saved["columns"]]].to_csv(save_to, index=False)
        print(f"\nSaved the features to {save_to}. Edit them, then run: python predict.py --csv {save_to}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--segment", type=int, help="number of a segment in data/segments.csv")
    source.add_argument("--csv", type=Path, help="file with one row per segment and the 18 features as columns")
    parser.add_argument("--set", nargs="+", default=[], metavar="FEATURE=NUMBER", help="features to change")
    parser.add_argument("--features", action="store_true", help="also list the 18 features")
    parser.add_argument("--save", type=Path, help="write the features to a CSV file")
    chosen = parser.parse_args()

    # Only load files you trust with pickle. This one comes from the pipeline.
    saved = pickle.loads((ROOT / "models/feature_models.pkl").read_bytes())
    if chosen.segment is not None:
        changes = dict(parse_change(text, saved["columns"]) for text in chosen.set)
        show_segment(saved, chosen.segment, changes, chosen.features, chosen.save)
        return
    if len(chosen.set) > 0 or chosen.features or chosen.save is not None:
        parser.error("--set, --features and --save only work together with --segment")
    try:
        table = pd.read_csv(chosen.csv)
        result = answers(saved, table)
    except (OSError, ValueError) as problem:
        raise SystemExit(f"Cannot use {chosen.csv}: {problem}") from None
    if "segment" in table.columns:
        result.insert(0, "Segment", table["segment"])
    print(result.rename_axis(index="Row", columns=None).to_string())
    print(f"\n{FOOTNOTE}")


if __name__ == "__main__":
    main()
