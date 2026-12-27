"""The web page: same answers as predict.py, and clear errors for wrong input."""

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from features import feature_names

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def address():
    spec = importlib.util.spec_from_file_location("app_server", ROOT / "app/server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    page = (ROOT / "app/index.html").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(module.Models(ROOT), page))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def ask(url, body=None):
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data)) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as problem:
        return problem.code, json.loads(problem.read())


def test_page_lists_every_segment_and_every_feature_once(address):
    with urllib.request.urlopen(address) as reply:
        assert b"<title>Change the features</title>" in reply.read()
    _, start = ask(f"{address}/api/start")
    names = [feature["name"] for group in start["groups"] for feature in group["features"]]
    assert len(start["segments"]) == 2123
    assert sorted(names) == sorted(feature_names())


def test_one_more_peak_changes_the_neural_network_only_where_expected(address):
    _, segment = ask(f"{address}/api/segment/1665")
    assert segment["anomaly"] == 0 and segment["training"] == 0
    assert len(segment["values"]) == segment["features"]["len"] == len(segment["seconds"])
    status, answers = ask(f"{address}/api/predict", segment["features"] | {"smooth10_n_peaks": 2})
    before = {row["model"]: row["alarm"] for row in segment["answers"]}
    after = {row["model"]: row["alarm"] for row in answers}
    assert status == 200 and set(before.values()) == {0}
    assert after["Neural network"] == 1 and after["XGBoost"] == 0


def test_unchanged_features_give_the_same_answers_and_alarms_follow_the_limit(address):
    for number in (104, 122, 1069):
        _, segment = ask(f"{address}/api/segment/{number}")
        _, answers = ask(f"{address}/api/predict", segment["features"])
        assert answers == segment["answers"]
        for row in answers:
            assert row["alarm"] == int(row["score"] >= row["limit"])


@pytest.mark.parametrize("path", ["/api/segment/99999", "/api/segment/x", "/api/segment/-1", "/../predict.py"])
def test_unknown_addresses_are_not_found(address, path):
    assert ask(address + path)[0] == 404


@pytest.mark.parametrize("change", [{"len": "many"}, {"len": None}, {"len": float("nan")}, {"len": 1e300}, {"new": 1}])
def test_wrong_features_are_refused(address, change):
    _, segment = ask(f"{address}/api/segment/104")
    status, answer = ask(f"{address}/api/predict", segment["features"] | change)
    assert status == 400 and answer["error"]


@pytest.mark.parametrize("body", [b"", b"no json", b"[1, 2]", b" " * 20_000])
def test_wrong_requests_are_refused(address, body):
    assert ask(f"{address}/api/predict", body)[0] == 400
