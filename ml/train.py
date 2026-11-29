import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from . import config as C
from .features import groups, make_xy
from .models import make, metrics

SPECS = [
    ("reactive", "kernel"),
    ("holt", "kernel"),
    ("ridge", "base"),
    ("ridge", "kernel"),
    ("gbq", "base"),
    ("gbq", "kernel"),
]


def load(names):
    dfs, metas = [], []
    for n in names:
        p = C.DATA_DIR / n
        dfs.append(pd.read_csv(p, index_col="ts", parse_dates=True))
        j = p.with_suffix(".json")
        metas.append(json.loads(j.read_text()) if j.exists() else {"gamma": C.GAMMA_DEFAULT})
    return dfs, metas


def evaluate(X, y, h, splits):
    rows = []
    g = groups(list(X.columns))
    for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=splits, gap=h).split(X)):
        for name, fs in SPECS:
            cols = g[fs]
            m = make(name, h).fit(X.iloc[tr][cols], y.iloc[tr])
            r = metrics(y.iloc[te].to_numpy(float), m.predict(X.iloc[te][cols]))
            r.update(h=h, fold=fold, model=name, features=fs)
            rows.append(r)
    return rows


def importance(model, X, y, h):
    k = int(len(X) * 0.8) + h
    if len(X) - k < 50:
        return
    pi = permutation_importance(
        model.base, X.iloc[k:], y.iloc[k:], n_repeats=5, random_state=0, scoring="neg_mean_absolute_error"
    )
    imp = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean}).sort_values("importance", ascending=False)
    imp["group"] = np.where(imp["feature"].isin(groups(list(X.columns))["base"]), "base", "kernel")
    imp.to_csv(C.RESULT_DIR / f"importance_h{h}.csv", index=False)
    print(imp.groupby("group")["importance"].sum().round(5).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["dataset.csv"])
    ap.add_argument("--splits", type=int, default=5)
    a = ap.parse_args()
    dfs, metas = load(a.data)
    gamma = float(np.median([m["gamma"] for m in metas]))
    rows = []
    for h in C.HORIZONS:
        parts = [make_xy(df, h) for df in dfs]
        X = pd.concat([p[0] for p in parts]).sort_index()
        y = pd.concat([p[1] for p in parts]).reindex(X.index)
        if len(X) < 200:
            raise SystemExit(f"h={h}: only {len(X)} samples, collect more data")
        print(f"\nh={h} steps ({h * C.STEP}s) samples={len(X)} features={X.shape[1]}")
        rows += evaluate(X, y, h, a.splits)
        final = make("gbq", h).fit(X, y)
        importance(final, X, y, h)
        joblib.dump(
            {
                "h": h,
                "features": list(X.columns),
                "model": final,
                "gamma": gamma,
                "step": C.STEP,
                "season_s": C.SEASON_S,
                "quantile": C.QUANTILE,
                "alpha": C.ALPHA,
                "scores": final.scores,
            },
            C.MODEL_DIR / f"kaps_h{h}.joblib",
        )
    res = pd.DataFrame(rows)
    res.to_csv(C.RESULT_DIR / "cv_folds.csv", index=False)
    summary = res.drop(columns="fold").groupby(["h", "model", "features"]).mean().round(4)
    summary.to_csv(C.RESULT_DIR / "cv_summary.csv")
    print("\n" + summary.to_string())


if __name__ == "__main__":
    main()
