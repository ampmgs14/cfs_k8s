import argparse
import json
import time
import numpy as np
import pandas as pd
from . import config as C
from .prom import POD_QUERIES, SCALAR_QUERIES, range_query, grid


def _pods(start, end):
    idx = grid(start, end)
    raw = {k: range_query(q, start, end) for k, q in POD_QUERIES.items()}
    if raw["usage"].empty:
        raise RuntimeError("no cpu usage series found for deployment")
    pods = sorted(set().union(*[set(v.columns) for v in raw.values() if not v.empty]))
    return {
        k: v.reindex(index=idx, columns=pods) if not v.empty else pd.DataFrame(np.nan, index=idx, columns=pods)
        for k, v in raw.items()
    }


def reconstruct(usage, theta, gamma):
    return (usage / (1.0 - gamma * theta).clip(lower=0.02)).sum(axis=1, min_count=1)


def calibrate_gamma(usage, theta, df, free_th=0.02, busy_th=0.1, min_n=30):
    rps = df["rps"]
    if rps.isna().all():
        return None, None
    ok = rps > 0.5
    free = ok & (df["theta"] < free_th)
    busy = ok & (df["theta"] > busy_th)
    if free.sum() < min_n or busy.sum() < min_n:
        return None, None
    c = float(np.median(df.loc[free, "usage"] / rps[free]))
    ref = c * rps[busy]
    gammas = np.linspace(0.0, 0.98, 99)
    err = [
        np.nanmedian(np.abs(np.log(reconstruct(usage.loc[busy], theta.loc[busy], g) / ref)))
        for g in gammas
    ]
    return float(gammas[int(np.nanargmin(err))]), c


def build_frame(start, end, gamma=None):
    start = int(start) - int(start) % C.STEP
    end = int(end) - int(end) % C.STEP
    p = _pods(start, end)
    usage = p["usage"]
    alive = usage.notna()
    theta = (p["thr_periods"] / p["periods"].where(p["periods"] > 0)).fillna(0).clip(0, 1).where(alive)
    df = pd.DataFrame(index=usage.index)
    df["usage"] = usage.sum(axis=1, min_count=1)
    tp = p["thr_periods"].sum(axis=1, min_count=1)
    pe = p["periods"].sum(axis=1, min_count=1)
    df["theta"] = (tp / pe.where(pe > 0)).fillna(0).clip(0, 1)
    df["thr_s"] = p["thr_seconds"].sum(axis=1, min_count=1).fillna(0)
    df["psi"] = p["psi"].sum(axis=1, min_count=1)
    df["pods"] = alive.sum(axis=1)
    for k, q in SCALAR_QUERIES.items():
        s = range_query(q, start, end)
        df[k] = s.iloc[:, 0].reindex(df.index) if not s.empty else np.nan
    meta = {"gamma": C.GAMMA_DEFAULT if gamma is None else float(gamma), "cores_per_req": None, "calibrated": False}
    if gamma is None:
        g, c = calibrate_gamma(usage, theta, df)
        if g is not None:
            meta.update(gamma=g, cores_per_req=c, calibrated=True)
    df["demand"] = reconstruct(usage, theta, meta["gamma"])
    df = df.dropna(subset=["usage", "demand"])
    return df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--out", default="dataset.csv")
    a = ap.parse_args()
    end = a.end or time.time()
    start = a.start or end - a.minutes * 60
    df, meta = build_frame(start, end, a.gamma)
    path = C.DATA_DIR / a.out
    df.to_csv(path, index_label="ts")
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"{path} rows={len(df)} gamma={meta['gamma']:.3f} calibrated={meta['calibrated']}")
    print(df.describe().T[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
