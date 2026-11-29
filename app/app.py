import hashlib
import os
import time
from flask import Flask, Response, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

WORK_ITERS = int(os.getenv("WORK_ITERS", "20000"))
MAX_ITERS = WORK_ITERS * 20

app = Flask(__name__)

REQUESTS = Counter("app_requests_total", "Requests received", ["endpoint"])
RESPONSES = Counter("app_responses_total", "Responses sent", ["endpoint", "code"])
LATENCY = Histogram(
    "app_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
)
INFLIGHT = Gauge("app_inflight_requests", "Requests currently being processed")


def burn(n):
    h = b"kscale"
    for _ in range(n):
        h = hashlib.sha256(h).digest()
    return h.hex()


@app.route("/work")
def work():
    REQUESTS.labels("work").inc()
    INFLIGHT.inc()
    t0 = time.perf_counter()
    code = "200"
    try:
        n = max(1, min(int(request.args.get("n", WORK_ITERS)), MAX_ITERS))
        return jsonify(n=n, h=burn(n)[:16])
    except ValueError:
        code = "400"
        return jsonify(error="bad n"), 400
    finally:
        LATENCY.labels("work").observe(time.perf_counter() - t0)
        RESPONSES.labels("work", code).inc()
        INFLIGHT.dec()


@app.route("/healthz")
def healthz():
    return "ok"


@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)
