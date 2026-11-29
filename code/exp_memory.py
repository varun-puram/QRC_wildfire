"""Reservoir diagnostics: linear/quadratic memory capacity, echo-state (washout)
check on the wildfire inputs, and effective rank of the reservoir features."""
import json, os, sys
import numpy as np
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from qrc_engine import QuantumReservoir
from exp_main import qrc_feats, D, log

best = json.load(open(os.path.join(RES, "main_results.json")))["tuning"]
bq, be = best["best_qrc"], best["best_esn"]
g0, tau0, s0 = bq["g"], bq["tau"], bq["s_in"]
out = {}
KMAX = 12
T, W0, NTR = 1000, 100, 600
u = np.random.default_rng(7).uniform(size=T)
Xm = np.repeat(u[None, :, None], 8, axis=2)            # same scalar on every input channel


def capacities(F):
    Ftr, Fte = F[W0:W0 + NTR], F[W0 + NTR:]
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    lin, quad = [], []
    for k in range(KMAX + 1):
        for store, tgt in ((lin, u), (quad, 0.5 * (3 * (2 * u - 1) ** 2 - 1))):   # Legendre P2
            y = np.roll(tgt, k)
            m = Ridge(alpha=1e-2).fit(Ftr, y[W0:W0 + NTR])
            c = np.corrcoef(m.predict(Fte), y[W0 + NTR:])[0, 1] ** 2
            store.append(float(max(c, 0.0)))
    return dict(linear=lin, quadratic=quad, MC_lin=float(sum(lin)), MC_quad=float(sum(quad)))


def avg(caps):
    return {k: (np.mean([c[k] for c in caps], 0).tolist()) for k in caps[0]}


cfgs = {"2:1 (8+4), M=4": (8, 4, 4), "1:1 (6+6), M=1": (6, 6, 1), "3:1 (9+3), M=8": (9, 3, 8)}
out["mc"] = {}
for name, (n, na, M) in cfgs.items():
    caps = [capacities(QuantumReservoir(n, na, M=M, g=g0, tau=tau0, s_in=s0, seed=sd).run(Xm)[0]) for sd in range(3)]
    out["mc"][name] = avg(caps); log("MC", name, out["mc"][name]["MC_lin"], out["mc"][name]["MC_quad"])
caps = [capacities(esn_features(Xm, 64, be["rho"], be["leak"], be["s_in"], seed=sd)[0]) for sd in range(3)]
out["mc"]["ESN-64"] = avg(caps); log("MC ESN", out["mc"]["ESN-64"]["MC_lin"], out["mc"]["ESN-64"]["MC_quad"])
save_json(out, "memory_results.json")

out["mc_vs_g"] = {}
for g in [np.pi / 16, np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]:
    caps = [capacities(QuantumReservoir(8, 4, M=4, g=g, tau=tau0, s_in=s0, seed=sd).run(Xm)[0]) for sd in range(3)]
    c = avg(caps); out["mc_vs_g"][f"{g:.4f}"] = {"MC_lin": c["MC_lin"], "MC_quad": c["MC_quad"]}
    log("MC g", g, c["MC_lin"], c["MC_quad"])
save_json(out, "memory_results.json")

# echo-state / washout check on the real inputs
F = qrc_feats(8, 4, 4, g0, tau0, s0, seed=0)
rng = np.random.default_rng(0)
days = rng.choice(np.arange(60, D["T"]), size=60, replace=False)
qr = QuantumReservoir(8, 4, M=4, g=g0, tau=tau0, s_in=s0, seed=0)
out["washout"] = {}
for L in [1, 2, 4, 8, 16, 32]:
    Xw = np.stack([D["X"][r, t - L + 1:t + 1] for r in range(D["R"]) for t in days])
    Fw = qr.run(Xw)[:, -1]
    ref = np.stack([F[r, t] for r in range(D["R"]) for t in days])
    out["washout"][L] = float(np.abs(Fw - ref).sum(1).mean() / 4)     # mean TV distance per virtual node x2
    log("washout", L, out["washout"][L])
save_json(out, "memory_results.json")

# effective rank of training-period features
def eff_rank(F):
    A = F[:, WASHOUT:][:, D["split"][WASHOUT:] == "train"].reshape(-1, F.shape[-1])
    A = (A - A.mean(0)) / (A.std(0) + 1e-9)
    s = np.linalg.svd(A, compute_uv=False)
    p = s / s.sum()
    e = s ** 2 / (s ** 2).sum()
    return dict(entropy_rank=float(np.exp(-(p * np.log(p + 1e-12)).sum())),
                n99=int(np.searchsorted(np.cumsum(e), 0.99) + 1), spectrum=(e[:40]).tolist())
out["rank"] = {"HA-QRC (8+4)": eff_rank(F),
               "ESN-64": eff_rank(esn_features(D["X"], 64, be["rho"], be["leak"], be["s_in"], seed=0)),
               "1:1 (6+6), M=1": eff_rank(qrc_feats(6, 6, 1, g0, tau0, s0, seed=0))}
log("rank", {k: (v["entropy_rank"], v["n99"]) for k, v in out["rank"].items()})
save_json(out, "memory_results.json")
log("done memory")
