"""Main experiment: baselines, hyper-parameter search (equal budget for ESN and
QRC), and 10-seed evaluation at horizons h = 1, 3, 7 days."""
import itertools, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from common import *
from qrc_engine import QuantumReservoir

D = load_data()
LOG = open(os.path.join(RES, "log_main.txt"), "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def qrc_feats(n=8, na=4, M=4, g=np.pi / 2, tau=1.0, s=1.0, seed=0, p_dep=0.0, memoryless=False):
    key = f"qrc_{n}_{na}_M{M}_g{g:.4f}_tau{tau}_s{s}_seed{seed}_p{p_dep}_ml{int(memoryless)}.npy"
    f = os.path.join(CACHE, key)
    if os.path.exists(f):
        return np.load(f)
    t0 = time.time()
    F = QuantumReservoir(n, na, M=M, g=g, tau=tau, s_in=s, seed=seed).run(D["X"], p_dep=p_dep, memoryless=memoryless)
    np.save(f, F)
    log(f"  [qrc] {key} {time.time() - t0:.1f}s")
    return F

def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}

if __name__ == "__main__":
    out = {"baselines": {}, "tuning": {}, "final": {}}
    rr1, tt1, sp1 = samples(D, 1)

    # ------------------------------------------------------------------ baselines
    lags = lag_features(D["X"], 14)
    for h in HORIZONS:
        rr, tt, sp = samples(D, h)
        te = sp == "test"; trva = sp != "test"
        y = D["ylog"][rr, tt + h]; ye = (D["cells"][rr, tt + h] >= EVENT_CELLS).astype(int)
        res = {}
        p = D["ylog"][rr, tt]
        res["Persistence"] = {"reg": reg_metrics(y[te], p[te]),
                              "clf": clf_metrics(ye[te], p[te] / p.max(), np.log1p(EVENT_CELLS) / p.max())}
        mon = D["month"][tt + h]
        clim = np.zeros(len(y)); climp = np.zeros(len(y))
        for r in range(D["R"]):
            for mth in range(1, 13):
                sel = trva & (rr == r) & (mon == mth)
                tgt = (rr == r) & (mon == mth)
                clim[tgt] = y[sel].mean() if sel.any() else y[trva & (rr == r)].mean()
                climp[tgt] = ye[sel].mean() if sel.any() else ye[trva & (rr == r)].mean()
        res["Climatology"] = {"reg": reg_metrics(y[te], clim[te]), "clf": clf_metrics(ye[te], climp[te], 0.5)}
        res["Linear (no memory)"] = {"reg": strip(fit_eval(D, design(D), h)), "clf": strip(fit_eval(D, design(D), h, "clf"))}
        res["Ridge-AR(14)"] = {"reg": strip(fit_eval(D, design(D, lags), h)), "clf": strip(fit_eval(D, design(D, lags), h, "clf"))}
        # gradient boosting on 14-day lags
        A = design(D, lags)[rr, tt]
        tr, va = sp == "train", sp == "val"
        grid = list(itertools.product([0.03, 0.1], [15, 31]))
        best = min(grid, key=lambda gp: mean_squared_error(y[va], HistGradientBoostingRegressor(
            learning_rate=gp[0], max_leaf_nodes=gp[1], max_iter=300, l2_regularization=1.0, random_state=0)
            .fit(A[tr], y[tr]).predict(A[va])))
        m = HistGradientBoostingRegressor(learning_rate=best[0], max_leaf_nodes=best[1], max_iter=300,
                                          l2_regularization=1.0, random_state=0).fit(A[trva], y[trva])
        bestc = max(grid, key=lambda gp: average_precision_score(ye[va], HistGradientBoostingClassifier(
            learning_rate=gp[0], max_leaf_nodes=gp[1], max_iter=300, l2_regularization=1.0, random_state=0,
            class_weight="balanced").fit(A[tr], ye[tr]).predict_proba(A[va])[:, 1]))
        mc_va = HistGradientBoostingClassifier(learning_rate=bestc[0], max_leaf_nodes=bestc[1], max_iter=300,
                                               l2_regularization=1.0, random_state=0, class_weight="balanced").fit(A[tr], ye[tr])
        pv = mc_va.predict_proba(A[va])[:, 1]
        from sklearn.metrics import f1_score
        thr = max(np.linspace(0.05, 0.95, 91), key=lambda th: f1_score(ye[va], pv >= th, zero_division=0))
        mc = HistGradientBoostingClassifier(learning_rate=bestc[0], max_leaf_nodes=bestc[1], max_iter=300,
                                            l2_regularization=1.0, random_state=0, class_weight="balanced").fit(A[trva], ye[trva])
        res["GBM (14 lags)"] = {"reg": reg_metrics(y[te], m.predict(A[te])),
                                "clf": clf_metrics(ye[te], mc.predict_proba(A[te])[:, 1], thr)}
        # MLP on 14-day lags (5 seeds)
        mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-9
        Az = (A - mu) / sd
        best_a = min([1e-3, 1e-2, 1e-1, 1.0], key=lambda a: mean_squared_error(y[va], MLPRegressor(
            hidden_layer_sizes=(64,), alpha=a, max_iter=600, random_state=0, early_stopping=False).fit(Az[tr], y[tr]).predict(Az[va])))
        mu2, sd2 = A[trva].mean(0), A[trva].std(0) + 1e-9
        Az2 = (A - mu2) / sd2
        mets = [reg_metrics(y[te], MLPRegressor(hidden_layer_sizes=(64,), alpha=best_a, max_iter=600, random_state=s)
                            .fit(Az2[trva], y[trva]).predict(Az2[te])) for s in range(5)]
        res["MLP (14 lags)"] = {"reg": {k: float(np.mean([mm[k] for mm in mets])) for k in mets[0]}}
        out["baselines"][h] = res
        log(f"h={h} baselines:", {k: round(v['reg']['rmse'], 4) for k, v in res.items()})
    save_json(out, "main_results.json")

    # ------------------------------------------------------------------ equal-budget tuning (seed 0)
    esn_grid = list(itertools.product([0.3, 0.6, 0.9], [0.3, 0.6, 1.0], [0.5, 1.0]))     # rho, leak, s_in
    qrc_grid = list(itertools.product([np.pi / 4, np.pi / 2, 3 * np.pi / 4], [0.5, 1.0, 2.0], [0.5, 1.0]))  # g, tau, s
    tun_e = []
    for rho, leak, s in esn_grid:
        S = esn_features(D["X"], 64, rho, leak, s, seed=0)
        r = fit_eval(D, design(D, S), 1)
        tun_e.append(dict(rho=rho, leak=leak, s_in=s, val_rmse=r["val_rmse"]))
    best_e = min(tun_e, key=lambda d: d["val_rmse"])
    log("best ESN", best_e)
    tun_q = []
    for g, tau, s in qrc_grid:
        F = qrc_feats(g=g, tau=tau, s=s, seed=0)
        r = fit_eval(D, design(D, F), 1)
        tun_q.append(dict(g=g, tau=tau, s_in=s, val_rmse=r["val_rmse"]))
        log("  qrc tune", round(g, 3), tau, s, round(r["val_rmse"], 4))
    best_q = min(tun_q, key=lambda d: d["val_rmse"])
    log("best QRC", best_q)
    out["tuning"] = {"esn": tun_e, "qrc": tun_q, "best_esn": best_e, "best_qrc": best_q}
    save_json(out, "main_results.json")

    # ------------------------------------------------------------------ final 10-seed evaluation
    seeds = range(10)
    models = {
        "ESN-64": lambda sd: esn_features(D["X"], 64, best_e["rho"], best_e["leak"], best_e["s_in"], seed=sd),
        "ESN-256": lambda sd: esn_features(D["X"], 256, best_e["rho"], best_e["leak"], best_e["s_in"], seed=sd),
        "HA-QRC (8+4)": lambda sd: qrc_feats(g=best_q["g"], tau=best_q["tau"], s=best_q["s_in"], seed=sd),
    }
    preds = {}
    for name, fn in models.items():
        per = {h: {"reg": [], "clf": []} for h in HORIZONS}
        pr = {h: [] for h in HORIZONS}; pc = {h: [] for h in HORIZONS}
        for sd in seeds:
            Phi = design(D, fn(sd))
            for h in HORIZONS:
                r = fit_eval(D, Phi, h, return_pred=True); c = fit_eval(D, Phi, h, "clf", return_pred=True)
                per[h]["reg"].append(strip(r)); per[h]["clf"].append(strip(c))
                pr[h].append(r["_pred"]); pc[h].append(c["_pred"])
        summ = {}
        for h in HORIZONS:
            summ[h] = {}
            for task in ("reg", "clf"):
                keys = [k for k, v in per[h][task][0].items() if isinstance(v, float)]
                summ[h][task] = {k: [float(np.mean([m[k] for m in per[h][task]])),
                                     float(np.std([m[k] for m in per[h][task]]))] for k in keys}
            # seed-ensemble forecasts
            ens_p = np.mean([p["p"] for p in pr[h]], 0)
            ens_c = np.mean([p["p"] for p in pc[h]], 0)
            summ[h]["ensemble_reg"] = reg_metrics(pr[h][0]["y"], ens_p)
            summ[h]["ensemble_clf_auprc"] = float(average_precision_score(pc[h][0]["y"], ens_c))
            preds[(name, h)] = dict(r=pr[h][0]["r"], t=pr[h][0]["t"], y=pr[h][0]["y"], p=ens_p,
                                    p_seeds=np.array([p["p"] for p in pr[h]]),
                                    yc=pc[h][0]["y"], pc=ens_c)
        out["final"][name] = summ
        log(name, {h: (round(summ[h]["reg"]["rmse"][0], 4), round(summ[h]["reg"]["rmse"][1], 4),
                       round(summ[h]["clf"]["auprc"][0], 4)) for h in HORIZONS})
        save_json(out, "main_results.json")

    # Diebold-Mariano: HA-QRC vs ESN-64 and vs Ridge-AR on seed-ensemble forecasts
    dm = {}
    for h in HORIZONS:
        q = preds[("HA-QRC (8+4)", h)]; e = preds[("ESN-64", h)]
        dm[h] = {"QRC_vs_ESN64": diebold_mariano(q["y"] - q["p"], e["y"] - e["p"], lag=max(5, h)),
                 "QRC_vs_ESN256": diebold_mariano(q["y"] - q["p"], preds[("ESN-256", h)]["y"] - preds[("ESN-256", h)]["p"], lag=max(5, h))}
        # per-seed DM (QRC seed i vs ESN seed i)
        pv = [diebold_mariano(q["y"] - q["p_seeds"][i], e["y"] - e["p_seeds"][i], lag=max(5, h))[1] for i in range(len(seeds))]
        dm[h]["per_seed_pvalues_QRC_vs_ESN64"] = pv
    out["diebold_mariano"] = dm
    log("DM", dm)
    save_json(out, "main_results.json")
    np.savez(os.path.join(RES, "test_predictions.npz"),
             **{f"{n}|{h}|{k}": v for (n, h), d in preds.items() for k, v in d.items()})
    log("done main")
