import math
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import config as C


def conformal_level(n, alpha):
    return min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)


class Column:
    def __init__(self, col):
        self.col = col

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[self.col].to_numpy(float)

    def predict_base(self, X):
        return self.predict(X)


class Conformal:
    def __init__(self, base, alpha=C.ALPHA, cal_frac=0.2, gap=0):
        self.base = base
        self.alpha = alpha
        self.cal_frac = cal_frac
        self.gap = gap
        self.q = 0.0
        self.scores = np.array([])

    def fit(self, X, y):
        k = int(len(X) * (1 - self.cal_frac))
        self.base.fit(X.iloc[:k], y.iloc[:k])
        Xc, yc = X.iloc[k + self.gap:], y.iloc[k + self.gap:]
        if len(Xc):
            self.scores = yc.to_numpy(float) - self.base.predict(Xc)
            self.q = float(np.quantile(self.scores, conformal_level(len(self.scores), self.alpha), method="higher"))
        return self

    def predict_base(self, X):
        return self.base.predict(X)

    def predict(self, X):
        return np.maximum(self.base.predict(X) + self.q, 0.0)


def make(name, h=0):
    if name == "reactive":
        return Column("u_lag0")
    if name == "holt":
        return Conformal(Column("d_holt"), gap=h)
    if name == "ridge":
        return Conformal(
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)),
            gap=h,
        )
    if name == "gbq":
        return Conformal(
            HistGradientBoostingRegressor(
                loss="quantile",
                quantile=C.QUANTILE,
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=0,
            ),
            gap=h,
        )
    raise ValueError(name)


def replicas_for(cores, limit=C.CPU_LIMIT, util=C.TARGET_UTIL, lo=C.MIN_REPLICAS, hi=C.MAX_REPLICAS):
    return int(min(hi, max(lo, math.ceil(max(cores, 0.0) / (limit * util)))))


def metrics(y, yhat, q=C.QUANTILE):
    e = y - yhat
    cap = C.CPU_LIMIT * C.TARGET_UTIL
    need = np.ceil(np.maximum(y, 1e-9) / cap)
    give = np.ceil(np.maximum(yhat, 1e-9) / cap)
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "pinball": float(np.mean(np.maximum(q * e, (q - 1) * e))),
        "coverage": float(np.mean(y <= yhat)),
        "under_cores": float(np.mean(np.maximum(e, 0))),
        "over_cores": float(np.mean(np.maximum(-e, 0))),
        "under_rep_rate": float(np.mean(give < need)),
        "excess_reps": float(np.mean(np.maximum(give - need, 0))),
    }
