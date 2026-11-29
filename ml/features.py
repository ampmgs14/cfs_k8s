import numpy as np
import pandas as pd
from . import config as C

KERNEL_PREFIX = ("d_", "theta", "thr_s", "psi")


def _slope(s, w):
    t = np.arange(w) - (w - 1) / 2.0
    den = float((t ** 2).sum())
    return s.rolling(w).apply(lambda v: float(np.dot(t, v)) / den, raw=True)


def _holt(s, h, a=0.3, b=0.1):
    v = s.to_numpy(float)
    out = np.full(len(v), np.nan)
    if len(v) == 0:
        return pd.Series(out, index=s.index)
    lvl, tr = v[0], 0.0
    for i, x in enumerate(v):
        if not np.isnan(x):
            prev = lvl
            lvl = a * x + (1 - a) * (lvl + tr)
            tr = b * (lvl - prev) + (1 - b) * tr
        out[i] = lvl + h * tr
    return pd.Series(out, index=s.index)


def _block(X, s, p, h, period):
    for l in (0, 1, 2, 3, 6, 12):
        X[f"{p}_lag{l}"] = s.shift(l)
    for w in (6, 12, 36):
        r = s.rolling(w)
        X[f"{p}_mean{w}"] = r.mean()
        X[f"{p}_std{w}"] = r.std()
        X[f"{p}_max{w}"] = r.max()
        X[f"{p}_slope{w}"] = _slope(s, w)
    X[f"{p}_accel"] = X[f"{p}_slope6"] - X[f"{p}_slope6"].shift(6)
    for a in (0.1, 0.3):
        X[f"{p}_ewm{a}"] = s.ewm(alpha=a, adjust=False).mean()
    X[f"{p}_holt"] = _holt(s, h)


def build(df, h, step=C.STEP, season_s=C.SEASON_S):
    P = season_s // step
    X = pd.DataFrame(index=df.index)
    _block(X, df["usage"], "u", h, P)
    _block(X, df["demand"], "d", h, P)
    for c in ("theta", "thr_s", "psi", "rps", "inflight", "replicas"):
        if c in df and df[c].notna().mean() > 0.9:
            s = df[c].ffill()
            for l in (0, 1, 3, 6):
                X[f"{c}_lag{l}"] = s.shift(l)
            X[f"{c}_mean12"] = s.rolling(12).mean()
            X[f"{c}_slope12"] = _slope(s, 12)
    sec = (df.index.astype("int64") // 10**9) % season_s
    for k in (1, 2, 3):
        X[f"f_sin{k}"] = np.sin(2 * np.pi * k * sec / season_s)
        X[f"f_cos{k}"] = np.cos(2 * np.pi * k * sec / season_s)
    return X.dropna(axis=1, how="all")


def target(df, h):
    d = df["demand"]
    return d[::-1].rolling(h, min_periods=h).max()[::-1].shift(-1)


def make_xy(df, h):
    X = build(df, h)
    y = target(df, h)
    m = y.notna() & X["d_mean36"].notna() & X["u_accel"].notna()
    return X.dropna(axis=1, how="all")[m], y[m]


def groups(cols):
    kern = [c for c in cols if c.startswith(KERNEL_PREFIX)]
    return {"base": [c for c in cols if c not in kern], "kernel": list(cols)}
