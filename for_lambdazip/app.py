import base64
import json
import math
import os
import time

import boto3
import joblib
import numpy as np

_T0 = time.perf_counter()

BUCKET = os.environ["ARTIFACT_BUCKET"]
PREFIX = os.environ.get("ARTIFACT_PREFIX", "")
TMP = "/tmp/artifacts"
os.makedirs(TMP, exist_ok=True)

_s3 = boto3.client("s3")


def _fetch(name):
    path = os.path.join(TMP, name)
    _s3.download_file(BUCKET, PREFIX + name, path)
    return path


# ---- everything below runs once per container (the cold start) ----
MODEL = joblib.load(_fetch("model.joblib"))
MODEL.n_jobs = 1  # no thread pool overhead for single-row predictions

with open(_fetch("scaler.json")) as f:
    _S = json.load(f)
FEATURES = _S["features"]
MEAN = np.array(_S["mean"], dtype=np.float64)
STD = np.array(_S["std"], dtype=np.float64)

ROWS = np.load(_fetch("features.npy"))  # RAW (unstandardized) values

with open(_fetch("index.json")) as f:
    IDX = json.load(f)

with open(_fetch("top_features.json")) as f:
    TOP = json.load(f)["features"]

COL = {n: i for i, n in enumerate(FEATURES)}
TOP_NAMES = {t["name"] for t in TOP}
INIT_MS = (time.perf_counter() - _T0) * 1000
_first = True
# --------------------------------------------------------------------

HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
}


def _resp(code, body):
    return {
        "statusCode": code,
        "headers": HEADERS,
        "body": "" if body is None else json.dumps(body),
    }


def _route(event):
    rc = event.get("requestContext", {})
    if "http" in rc:  # HTTP API (payload v2)
        return rc["http"]["method"], event.get("rawPath", "")
    return event.get("httpMethod", ""), event.get("path", "")  # REST API


def _score(raw_row):
    z = (raw_row - MEAN) / STD
    return float(MODEL.predict(z.reshape(1, -1))[0])


def _predict(body):
    iso = str(body.get("iso", "")).upper()
    try:
        year = int(body.get("year"))
    except (TypeError, ValueError):
        raise ValueError("year must be an integer")

    i = IDX["rows"].get(f"{iso}|{year}")
    if i is None:
        raise ValueError("no data for that country and year")

    row = ROWS[i].astype(np.float64)
    baseline = _score(row)

    overrides = body.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("overrides must be an object")

    adjusted = row.copy()
    for name, v in overrides.items():
        if name not in TOP_NAMES:
            raise ValueError(f"cannot edit: {name}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"value for {name} must be a finite number")
        adjusted[COL[name]] = float(v)

    predicted = _score(adjusted) if overrides else baseline

    return {
        "predicted": round(predicted, 3),
        "baseline": round(baseline, 3),
        "actual": IDX["actual"].get(f"{iso}|{year}"),
        "features": [
            {
                "name": t["name"],
                "value": round(float(row[COL[t["name"]]]), 4),
                "lo": t["lo"],
                "hi": t["hi"],
            }
            for t in TOP
        ],
    }


def lambda_handler(event, context):
    global _first
    t0 = time.perf_counter()
    cold, _first = _first, False

    method, path = _route(event)
    if method == "OPTIONS":
        return _resp(204, None)

    try:
        if method == "GET" and path.endswith("/countries"):
            out = {"countries": IDX["countries"]}
        elif method == "POST" and path.endswith("/predict"):
            raw = event.get("body") or "{}"
            if event.get("isBase64Encoded"):
                raw = base64.b64decode(raw).decode("utf-8")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError("body must be valid JSON")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            out = _predict(body)
        else:
            return _resp(404, {"error": "not found"})
    except ValueError as e:
        return _resp(400, {"error": str(e)})

    out["meta"] = {
        "cold": cold,
        "init_ms": round(INIT_MS, 1) if cold else 0,
        "handler_ms": round((time.perf_counter() - t0) * 1000, 2),
	"request_id": context.aws_request_id,  # lets loadtest.py match this call to Lambda's REPORT log line
    }
    return _resp(200, out)