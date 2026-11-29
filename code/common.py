"""Shared data preparation, classical models, readouts and metrics."""
import os, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             roc_auc_score, average_precision_score, f1_score, brier_score_loss)
from scipy.stats import spearmanr, norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
CACHE = os.path.join(RES, "cache")
os.makedirs(CACHE, exist_ok=True)

REGIONS = ["North", "Central", "South"]
INPUTS = ["log_wf_cells", "log_wf_frp", "tmax_z", "dtr", "wspd_z", "log_prcp_7d", "log_dry_streak", "dpres"]
INPUT_LABELS = ["fire cells", "FRP", "T_max anomaly", "diurnal range", "wind anomaly",
                "7-day precip.", "dry streak", "pressure tendency"]
WASHOUT = 21
EVENT_CELLS = 10           # "significant fire day": >= 10 active 1-km fire cells in the region
HORIZONS = [1, 3, 7]
ALPHAS = np.logspace(-3, 4, 15)


def load_data():
    d = pd.read_csv(os.path.join(PROC, "ca_firewx_daily.csv"), parse_dates=["date"])
    d["log_wf_cells"] = np.log1p(d.wf_cells)
    d["log_wf_frp"] = np.log1p(d.wf_frp)
    d["log_prcp_7d"] = np.log1p(d.prcp_7d)
    d["log_dry_streak"] = np.log1p(d.dry_streak)
    d = d.sort_values(["region", "date"])
    dates = np.sort(d.date.unique())
    T = len(dates)
    raw = np.stack([d[d.region == r][INPUTS].to_numpy() for r in REGIONS])          # (R,T,d)
    split = d[d.region == REGIONS[0]].split.to_numpy()
    tr = split == "train"
    lo = np.percentile(raw[:, tr].reshape(-1, raw.shape[2]), 1, axis=0)
    hi = np.percentile(raw[:, tr].reshape(-1, raw.shape[2]), 99, axis=0)
    X = np.clip((raw - lo) / (hi - lo), 0, 1)
    cells = np.stack([d[d.region == r].wf_cells.to_numpy() for r in REGIONS])
    doy = pd.DatetimeIndex(dates).dayofyear.to_numpy()
    month = pd.DatetimeIndex(dates).month.to_numpy()
    return dict(df=d, dates=pd.DatetimeIndex(dates), X=X, raw=raw, cells=cells, ylog=np.log1p(cells),
                split=split, doy=doy, month=month, T=T, R=len(REGIONS))


def esn_features(X, N=64, rho=0.9, leak=0.6, s_in=1.0, density=0.2, seed=0):
    R, T, d = X.shape
    rng = np.random.default_rng(seed)
    Win = rng.uniform(-1, 1, size=(N, d + 1)) * s_in
    W = rng.normal(size=(N, N)) * (rng.uniform(size=(N, N)) < density)
    W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
    S = np.zeros((R, T, N))
    r = np.zeros((R, N))
    for t in range(T):
        u = np.concatenate([np.ones((R, 1)), X[:, t]], axis=1)
        r = (1 - leak) * r + leak * np.tanh(u @ Win.T + r @ W.T)
        S[:, t] = r
    return S


def lag_features(X, L=14):
    R, T, d = X.shape
    out = np.zeros((R, T, d * L))
    for k in range(L):
        sh = np.zeros_like(X)
        sh[:, k:] = X[:, :T - k]
        out[:, :, k * d:(k + 1) * d] = sh
    return out


def design(data, feats=None, include_inputs=True, extras=True):
    """Stack per-region blocks into (R*T, F) design matrix with region/season extras."""
    R, T = data["R"], data["T"]
    blocks = []
    if feats is not None:
        blocks.append(feats)
    if include_inputs:
        blocks.append(data["X"])
    if extras:
        s = np.sin(2 * np.pi * data["doy"] / 365.25); c = np.cos(2 * np.pi * data["doy"] / 365.25)
        seas = np.broadcast_to(np.stack([s, c], -1), (R, T, 2))
        reg = np.broadcast_to(np.eye(R)[:, None, :], (R, T, R))
        blocks.append(seas); blocks.append(reg)
    return np.concatenate(blocks, axis=-1)


def samples(data, h):
    """Index arrays (region, origin t) and split label of target date t+h."""
    R, T = data["R"], data["T"]
    rr, tt = np.meshgrid(np.arange(R), np.arange(WASHOUT, T - h), indexing="ij")
    rr, tt = rr.ravel(), tt.ravel()
    sp = data["split"][tt + h]
    return rr, tt, sp


def _z(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def fit_eval(data, Phi, h, task="reg", return_pred=False):
    """Tune ridge/logistic strength on val, refit on train+val, score on test."""
    rr, tt, sp = samples(data, h)
    A = Phi[rr, tt]
    y_log = data["ylog"][rr, tt + h]
    y_evt = (data["cells"][rr, tt + h] >= EVENT_CELLS).astype(int)
    tr, va, te = sp == "train", sp == "val", sp == "test"
    trva = tr | va
    out = {}
    if task == "reg":
        Atr, Ava = _z(A[tr], A[va])
        best = min(ALPHAS, key=lambda a: mean_squared_error(y_log[va], Ridge(alpha=a).fit(Atr, y_log[tr]).predict(Ava)))
        Atv, Ate = _z(A[trva], A[te])
        m = Ridge(alpha=best).fit(Atv, y_log[trva])
        p_te = m.predict(Ate)
        p_va = Ridge(alpha=best).fit(Atr, y_log[tr]).predict(Ava)
        out = dict(alpha=float(best),
                   val_rmse=float(np.sqrt(mean_squared_error(y_log[va], p_va))),
                   **reg_metrics(y_log[te], p_te))
        out["per_region_rmse"] = {REGIONS[r]: float(np.sqrt(mean_squared_error(y_log[te][rr[te] == r], p_te[rr[te] == r])))
                                  for r in range(data["R"])}
        if return_pred:
            out["_pred"] = dict(r=rr[te], t=tt[te] + h, y=y_log[te], p=p_te)
    else:
        Cs = 1.0 / ALPHAS
        Atr, Ava = _z(A[tr], A[va])
        def fitc(C, Xa, ya):
            return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xa, ya)
        best = max(Cs, key=lambda C: average_precision_score(y_evt[va], fitc(C, Atr, y_evt[tr]).predict_proba(Ava)[:, 1]))
        pv = fitc(best, Atr, y_evt[tr]).predict_proba(Ava)[:, 1]
        thr_grid = np.linspace(0.05, 0.95, 91)
        thr = max(thr_grid, key=lambda th: f1_score(y_evt[va], pv >= th, zero_division=0))
        Atv, Ate = _z(A[trva], A[te])
        pt = fitc(best, Atv, y_evt[trva]).predict_proba(Ate)[:, 1]
        out = dict(C=float(best), thr=float(thr), **clf_metrics(y_evt[te], pt, thr))
        if return_pred:
            out["_pred"] = dict(r=rr[te], t=tt[te] + h, y=y_evt[te], p=pt)
    return out


def reg_metrics(y, p):
    return dict(rmse=float(np.sqrt(mean_squared_error(y, p))), mae=float(mean_absolute_error(y, p)),
                r2=float(r2_score(y, p)), spearman=float(spearmanr(y, p).statistic))


def clf_metrics(y, p, thr):
    return dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
                f1=float(f1_score(y, p >= thr, zero_division=0)), brier=float(brier_score_loss(y, p)),
                event_rate=float(y.mean()))


def diebold_mariano(e1, e2, lag=5):
    """DM test on squared-error loss differential with Newey-West variance."""
    dlt = e1 ** 2 - e2 ** 2
    n = len(dlt); dbar = dlt.mean(); dc = dlt - dbar
    gam = [np.dot(dc[k:], dc[:n - k]) / n for k in range(lag + 1)]
    var = gam[0] + 2 * sum((1 - k / (lag + 1)) * gam[k] for k in range(1, lag + 1))
    stat = dbar / np.sqrt(var / n)
    return float(stat), float(2 * (1 - norm.cdf(abs(stat))))


def save_json(obj, name):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
