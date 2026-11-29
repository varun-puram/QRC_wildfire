"""Ablations on the half-ancilla design (uses the tuned g, tau, s from exp_main):
  (a) data:ancilla ratio at a fixed 12-qubit budget and equal readout width (64)
  (b) virtual nodes M, (c) memoryless QELM control, (d) coupling-angle sweep,
  (e) depolarising noise, (f) finite-shot sampling of the readout."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from exp_main import qrc_feats, D, log, strip

best = json.load(open(os.path.join(RES, "main_results.json")))["tuning"]["best_qrc"]
g0, tau0, s0 = best["g"], best["tau"], best["s_in"]
out = {"best": best}

def score(F, hs=(1,)):
    Phi = design(D, F)
    return {h: {"reg": strip(fit_eval(D, Phi, h)), "clf": strip(fit_eval(D, Phi, h, "clf"))} for h in hs}

def agg(lst):
    keys = ["rmse", "mae", "r2"]
    o = {k: [float(np.mean([x[1]["reg"][k] for x in lst])), float(np.std([x[1]["reg"][k] for x in lst]))] for k in keys}
    o["auprc"] = [float(np.mean([x[1]["clf"]["auprc"] for x in lst])), float(np.std([x[1]["clf"]["auprc"] for x in lst]))]
    return o

def save():
    save_json(out, "ablation_results.json")

# (a) ratio at 12 qubits, 64 readout features
ratio_cfg = {"1:1 (6+6), M=1": (6, 6, 1, [0, 1, 2]),
             "2:1 (8+4), M=4": (8, 4, 4, [0, 1, 2]),
             "3:1 (9+3), M=8": (9, 3, 8, [0, 1])}
out["ratio"] = {}
for name, (n, na, M, seeds) in ratio_cfg.items():
    res = [score(qrc_feats(n, na, M, g0, tau0, s0, seed=sd)) for sd in seeds]
    out["ratio"][name] = agg(res); log("ratio", name, out["ratio"][name]); save()
# same budget, conventional 1:1 but with M=4 (4x the readout width)
res = [score(qrc_feats(6, 6, 4, g0, tau0, s0, seed=sd)) for sd in [0, 1, 2]]
out["ratio"]["1:1 (6+6), M=4 (256 feats)"] = agg(res); save()

# (b) virtual nodes for 8+4
out["virtual_nodes"] = {}
for M in [1, 2, 4, 8]:
    res = [score(qrc_feats(8, 4, M, g0, tau0, s0, seed=sd)) for sd in [0, 1, 2]]
    out["virtual_nodes"][M] = agg(res); log("M", M, out["virtual_nodes"][M]); save()

# (c) memoryless control (data register reset every day = quantum extreme learning machine)
res = [score(qrc_feats(8, 4, 4, g0, tau0, s0, seed=sd, memoryless=True)) for sd in [0, 1, 2]]
out["memoryless"] = agg(res); log("memoryless", out["memoryless"]); save()

# (d) coupling angle sweep
out["g_sweep"] = {}
for g in [np.pi / 16, np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]:
    res = [score(qrc_feats(8, 4, 4, g, tau0, s0, seed=sd)) for sd in [0, 1, 2]]
    out["g_sweep"][f"{g:.4f}"] = agg(res); log("g", g, out["g_sweep"][f"{g:.4f}"]); save()

# (e) depolarising noise on data qubits (per virtual node)
out["noise"] = {"0": agg([score(qrc_feats(8, 4, 4, g0, tau0, s0, seed=sd)) for sd in [0, 1, 2]])}
for p in [1e-3, 1e-2, 3e-2]:
    res = [score(qrc_feats(8, 4, 4, g0, tau0, s0, seed=sd, p_dep=p)) for sd in [0, 1, 2]]
    out["noise"][str(p)] = agg(res); log("noise", p, out["noise"][str(p)]); save()

# (f) finite shots: multinomial resampling of the exact ancilla statistics
out["shots"] = {}
rng = np.random.default_rng(123)
P = 16
for N in [64, 256, 1024, 4096, 16384]:
    res = []
    for sd in range(5):
        F = qrc_feats(8, 4, 4, g0, tau0, s0, seed=sd)
        for rep in range(2):
            Fs = np.empty_like(F)
            for j in range(4):
                p = np.clip(F[..., j * P:(j + 1) * P], 0, None)
                p = p / p.sum(-1, keepdims=True)
                Fs[..., j * P:(j + 1) * P] = rng.multinomial(N, p.reshape(-1, P)).reshape(p.shape) / N
            res.append(score(Fs))
    out["shots"][N] = agg(res); log("shots", N, out["shots"][N]); save()
out["shots"]["inf"] = agg([score(qrc_feats(8, 4, 4, g0, tau0, s0, seed=sd)) for sd in range(5)])
save()
log("done ablation")
