import argparse
import time
from collections import deque
import joblib
import numpy as np
import pandas as pd
from . import config as C
from .dataset import build_frame
from .features import build
from .models import replicas_for


class Forecaster:
    def __init__(self, model_dir=C.MODEL_DIR, window=500, lr=C.ACI_LR):
        self.b = {}
        for p in sorted(model_dir.glob("kaps_h*.joblib")):
            b = joblib.load(p)
            self.b[b["h"]] = b
        if not self.b:
            raise FileNotFoundError("no models found, run python -m ml.train first")
        first = next(iter(self.b.values()))
        self.gamma = first["gamma"]
        self.step = first["step"]
        self.season_s = first["season_s"]
        self.target = {h: b["alpha"] for h, b in self.b.items()}
        self.alpha = dict(self.target)
        self.scores = {h: deque(list(b["scores"])[-window:], maxlen=window) for h, b in self.b.items()}
        self.pending = deque()
        self.lr = lr
        self.lookback = self.season_s + 80 * self.step

    def _corr(self, h):
        s = np.asarray(self.scores[h])
        a = min(max(self.alpha[h], 1e-3), 0.5)
        return float(np.quantile(s, 1 - a)) if len(s) else 0.0

    def _update(self, df):
        now = df.index[-1]
        keep = deque()
        for t, h, base, corr in self.pending:
            end = t + pd.Timedelta(seconds=h * self.step)
            if end > now:
                keep.append((t, h, base, corr))
                continue
            win = df["demand"][(df.index > t) & (df.index <= end)]
            if win.empty:
                continue
            y = float(win.max())
            self.scores[h].append(y - base)
            self.alpha[h] += self.lr * (self.target[h] - float(y > base + corr))
        self.pending = keep

    def forecast(self, now=None):
        now = now or time.time()
        df, _ = build_frame(now - self.lookback, now, gamma=self.gamma)
        self._update(df)
        t = df.index[-1]
        out = {}
        for h, b in self.b.items():
            x = build(df, h, self.step, self.season_s).reindex(columns=b["features"]).iloc[[-1]]
            base = float(b["model"].predict_base(x)[0])
            corr = self._corr(h)
            self.pending.append((t, h, base, corr))
            out[h] = {"base": base, "upper": max(base + corr, 0.0), "alpha": self.alpha[h]}
        peak = max(v["upper"] for v in out.values())
        last = df.iloc[-1]
        return {
            "t": t,
            "usage": float(last["usage"]),
            "theta": float(last["theta"]),
            "demand": float(last["demand"]),
            "replicas": None if pd.isna(last["replicas"]) else int(last["replicas"]),
            "horizons": out,
            "peak_upper": peak,
            "recommended": replicas_for(peak),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    f = Forecaster()
    for _ in range(a.iters):
        r = f.forecast()
        hz = " ".join(f"h{h}={v['upper']:.3f}" for h, v in r["horizons"].items())
        print(f"{r['t']} usage={r['usage']:.3f} theta={r['theta']:.2f} demand={r['demand']:.3f} {hz} rec={r['recommended']} cur={r['replicas']}")
        time.sleep(f.step)


if __name__ == "__main__":
    main()
