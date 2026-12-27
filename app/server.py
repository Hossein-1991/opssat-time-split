"""A small web page to change features and see what the saved models say.

    python app/server.py            # then open http://localhost:8000

It uses only Python's own web server. Nothing is trained and nothing is saved.
"""

import argparse
import json
import math
import pickle
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detectors import predict_saved  # noqa: E402
from features import build_features, epoch_seconds  # noqa: E402

LABELS = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "neural_network": "Neural network",
    "isolation_forest": "Isolation forest",
}
MEANINGS = {
    "Level and spread": {
        "mean": "average of all readings",
        "var": "how strongly the readings vary",
        "std": "square root of var",
    },
    "Length": {
        "len": "number of readings",
        "duration": "seconds from the first to the last reading",
        "len_weighted": "number of readings × seconds between them",
        "gaps_squared": "sum of the squared gaps between readings",
        "var_div_duration": "var divided by duration",
        "var_div_len": "var divided by len",
    },
    "Peaks": {
        "n_peaks": "peaks in the signal",
        "smooth10_n_peaks": "peaks after smoothing over 10 readings",
        "smooth20_n_peaks": "peaks after smoothing over 20 readings",
        "diff_peaks": "peaks in the changes between readings",
        "diff2_peaks": "peaks in the changes of those changes",
    },
    "Changes and shape": {
        "diff_var": "how strongly the changes vary",
        "diff2_var": "how strongly the changes of the changes vary",
        "kurtosis": "how extreme the rare values are",
        "skew": "whether the values lean to one side",
    },
}
LARGEST_REQUEST = 10_000  # bytes; 18 numbers need far less


def slider_stops(values):
    """Values a slider can take: those in the data, or 101 of them if there are many."""
    unique = np.unique(values)
    if len(unique) > 101:
        unique = np.unique(np.quantile(values, np.linspace(0, 1, 101)))
    return unique.tolist()


class Models:
    """The saved models and all segments, loaded once."""

    def __init__(self, root):
        # Only load files you trust with pickle. This one comes from the pipeline.
        self.saved = pickle.loads((root / "models/feature_models.pkl").read_bytes())
        telemetry = pd.read_csv(root / "data/segments.csv")
        self.features = build_features(telemetry).set_index("segment", drop=False)
        self.readings = dict(tuple(telemetry.groupby("segment")))
        self.lock = threading.Lock()  # one prediction at a time

    def start(self):
        """What the page needs once: all segments and all features."""
        table = self.features
        return {
            "segments": [
                {"segment": int(row.segment), "anomaly": int(row.anomaly), "training": int(row.published_train)}
                for row in table.itertuples()
            ],
            "groups": [
                {"title": title, "features": [
                    {"name": name, "meaning": meaning, "stops": slider_stops(table[name])}
                    for name, meaning in members.items()
                ]}
                for title, members in MEANINGS.items()
            ],
        }

    def segment(self, segment_id):
        """One segment: its signal, its features and the answers for them."""
        row = self.features.loc[segment_id]
        readings = self.readings[segment_id]
        seconds = epoch_seconds(readings["timestamp"])
        features = {name: float(row[name]) for name in self.saved["columns"]}
        return {
            "segment": segment_id,
            "channel": row["channel"],
            "sampling": int(row["sampling"]),
            "anomaly": int(row["anomaly"]),
            "training": int(row["published_train"]),
            "seconds": (seconds - seconds[0]).round(3).tolist(),
            "values": readings["value"].tolist(),
            "features": features,
            "answers": self.answers(features),
        }

    def answers(self, features):
        """Score, limit and yes/no answer of every model for one set of features."""
        columns = self.saved["columns"]
        if not isinstance(features, dict) or set(features) != set(columns):
            raise ValueError("send exactly the 18 features")
        for name, value in features.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} is not a number")
            if abs(value) > 1e30:
                raise ValueError(f"{name} is too large")
        with self.lock:
            result = predict_saved(self.saved, pd.DataFrame([features])).set_index("detector")
        limit = dict.fromkeys(LABELS, 0.5) | {
            "isolation_forest": -float(self.saved["models"]["isolation_forest"].offset_)}
        return [
            {"model": label, "score": float(result.at[name, "score"]),
             "alarm": int(result.at[name, "flag"]), "limit": limit[name]}
            for name, label in LABELS.items()
        ]


def make_handler(models, page):
    """The request handler for these models and this page."""

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802 (name set by Python's web server)
            if self.path == "/":
                self.reply(200, page, "text/html")
            elif self.path == "/api/start":
                self.reply(200, models.start())
            elif self.path.startswith("/api/segment/"):
                number = self.path.removeprefix("/api/segment/")
                if number.isascii() and number.isdigit() and int(number) in models.readings:
                    self.reply(200, models.segment(int(number)))
                else:
                    self.reply(404, {"error": "There is no such segment."})
            else:
                self.reply(404, {"error": "There is no such page."})

        def do_POST(self):  # noqa: N802
            if self.path != "/api/predict":
                self.reply(404, {"error": "There is no such page."})
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
                if not 0 < size <= LARGEST_REQUEST:
                    raise ValueError("the request has a wrong size")
                answers = models.answers(json.loads(self.rfile.read(size)))
            except ValueError as problem:
                self.close_connection = True
                self.reply(400, {"error": str(problem)})
                return
            self.reply(200, answers)

        def log_message(self, *arguments):
            """Keep the terminal quiet."""

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Change features in the browser and see what the models say.")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer")
    parser.add_argument("--port", type=int, default=8000)
    chosen = parser.parse_args()

    print("Loading the models and all segments ...", flush=True)
    handler = make_handler(Models(ROOT), (ROOT / "app/index.html").read_bytes())
    server = ThreadingHTTPServer((chosen.host, chosen.port), handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so that `docker stop` works at once
    print(f"Ready. Open http://localhost:{chosen.port} in your browser. Stop with Ctrl+C.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
