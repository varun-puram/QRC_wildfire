"""Finite-shot study across ancilla layouts and a low-order readout.
For each layout, exact ancilla statistics are resampled with N shots per
virtual node. Two readouts are compared:
  joint : the sampled joint distribution over all 2^{n_a} ancilla outcomes
  pauli : single-ancilla <Z_k> and pairwise <Z_k Z_l> estimated from the same shots
Low-order Pauli features average over many outcomes and so carry less sampling noise."""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

D = load_data()
best = json.load(open(os.path.join(RES, "main_results.json")))["tuning"]["best_qrc"]
g0, tau0, s0 = best["g"], best["tau"], best["s_in"]
key = lambda n, na, M, sd: os.path.join(CACHE, f"qrc_{n}_{na}_M{M}_g{g0:.4f}_tau{tau0}_s{s0}_seed{sd}_p0.0_ml0.npy")
layouts = {"2:1 (8+4), M=4": (8, 4, 4, [0, 1, 2]), "1:1 (6+6), M=1": (6, 6, 1, [0, 1, 2]),
           "1:1 (6+6), M=4": (6, 6, 4, [0, 1, 2]), "3:1 (9+3), M=8": (9, 3, 8, [0, 1])}
rng = np.random.default_rng(2026)


def pauli(Pj, na):
    """<Z_k> and <Z_k Z_l> from a joint distribution over na bits (index = sum b_k 2^k)."""
    idx = np.arange(2 ** na)
    bits = ((idx[:, None] >> np.arange(na)[None, :]) & 1)
    z = 1 - 2 * bits                                          # (2^na, na)
    feats = [Pj @ z[:, k] for k in range(na)]
    feats += [Pj @ (z[:, k] * z[:, l]) for k, l in itertools.combinations(range(na), 2)]
    return np.stack(feats, -1)


def transform(F, na, M, kind):
    P = 2 ** na
    if kind == "joint":
        return F
    return np.concatenate([pauli(F[..., j * P:(j + 1) * P], na) for j in range(M)], -1)


def sample(F, na, M, N):
    P = 2 ** na
    out = np.empty_like(F)
    for j in range(M):
        p = np.clip(F[..., j * P:(j + 1) * P], 0, None); p = p / p.sum(-1, keepdims=True)
        out[..., j * P:(j + 1) * P] = rng.multinomial(N, p.reshape(-1, P)).reshape(p.shape) / N
    return out


out = {}
for name, (n, na, M, seeds) in layouts.items():
    out[name] = {}
    for kind in ("joint", "pauli"):
        out[name][kind] = {}
        for N in [1024, 4096, 16384, 65536, "inf"]:
            vals = []
            for sd in seeds:
                F = np.load(key(n, na, M, sd))
                for rep in range(1 if N == "inf" else 2):
                    Fs = F if N == "inf" else sample(F, na, M, N)
                    vals.append(fit_eval(D, design(D, transform(Fs, na, M, kind)), 1)["rmse"])
            out[name][kind][str(N)] = [float(np.mean(vals)), float(np.std(vals))]
            print(name, kind, N, out[name][kind][str(N)], flush=True)
        save_json(out, "shots_results.json")
print("done shots")
