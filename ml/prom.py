import numpy as np
import pandas as pd
import requests
from . import config as C

SEL = f'namespace="{C.NAMESPACE}",pod=~"{C.DEPLOYMENT}-.*",container!="",container!="POD"'
APP = f'namespace="{C.NAMESPACE}",pod=~"{C.DEPLOYMENT}-.*"'
W = C.RATE_WINDOW

POD_QUERIES = {
    "usage": f"sum by (pod) (rate(container_cpu_usage_seconds_total{{{SEL}}}[{W}]))",
    "thr_periods": f"sum by (pod) (rate(container_cpu_cfs_throttled_periods_total{{{SEL}}}[{W}]))",
    "periods": f"sum by (pod) (rate(container_cpu_cfs_periods_total{{{SEL}}}[{W}]))",
    "thr_seconds": f"sum by (pod) (rate(container_cpu_cfs_throttled_seconds_total{{{SEL}}}[{W}]))",
    "psi": f"sum by (pod) (rate(container_pressure_cpu_waiting_seconds_total{{{SEL}}}[{W}]))",
}

SCALAR_QUERIES = {
    "replicas": f'sum(kube_deployment_status_replicas_available{{namespace="{C.NAMESPACE}",deployment="{C.DEPLOYMENT}"}})',
    "rps": f'sum(rate(app_requests_total{{{APP},endpoint="work"}}[{W}]))',
    "inflight": f"sum(app_inflight_requests{{{APP}}})",
    "p95": f'histogram_quantile(0.95, sum by (le) (rate(app_request_latency_seconds_bucket{{{APP},endpoint="work"}}[{W}])))',
    "p99": f'histogram_quantile(0.99, sum by (le) (rate(app_request_latency_seconds_bucket{{{APP},endpoint="work"}}[{W}])))',
}

MAX_POINTS = 10000


def _range(query, start, end, step):
    r = requests.get(
        f"{C.PROM_URL}/api/v1/query_range",
        params={"query": query, "start": start, "end": end, "step": step},
        timeout=60,
    )
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "success":
        raise RuntimeError(body)
    cols = {}
    for s in body["data"]["result"]:
        key = s["metric"].get("pod", "value")
        v = np.array(s["values"], dtype=float)
        cols[key] = pd.Series(v[:, 1], index=pd.to_datetime(v[:, 0], unit="s"))
    return pd.DataFrame(cols)


def range_query(query, start, end, step=C.STEP):
    chunk = MAX_POINTS * step
    parts = []
    t = start
    while t <= end:
        parts.append(_range(query, t, min(t + chunk, end), step))
        t += chunk + step
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    return df[~df.index.duplicated()].sort_index()


def grid(start, end, step=C.STEP):
    return pd.to_datetime(np.arange(start, end + 1, step), unit="s")
