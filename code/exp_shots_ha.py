"""Shot-aware settings for the 8+4 half-ancilla layout (cached exact features)."""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
D = load_data()
b = json.load(open(os.path.join(RES, "main_results.json")))["tuning"]["best_qrc"]
rng = np.random.default_rng(7)
def pauli(Pj, na):
    idx = np.arange(2 ** na); z = 1 - 2 * ((idx[:, None] >> np.arange(na)[None, :]) & 1)
    f = [Pj @ z[:, k] for k in range(na)] + [Pj @ (z[:, k] * z[:, l]) for k, l in itertools.combinations(range(na), 2)]
    return np.stack(f, -1)
def sample(F, P, M, N):
    out = np.empty_like(F)
    for j in range(M):
        p = np.clip(F[..., j*P:(j+1)*P], 0, None); p = p / p.sum(-1, keepdims=True)
        out[..., j*P:(j+1)*P] = rng.multinomial(N, p.reshape(-1, P)).reshape(p.shape) / N
    return out
cfgs = [(1, b["g"]), (2, b["g"]), (4, np.pi/4), (4, np.pi/2), (4, b["g"]), (4, np.pi)]
out = {}
for M, g in cfgs:
    name = f"M={M}, g={g/np.pi:.2f}pi"; out[name] = {}
    for N in [4096, 16384, "inf"]:
        for kind in ("joint", "pauli"):
            v = []
            for sd in (0, 1, 2):
                F = np.load(os.path.join(CACHE, f"qrc_8_4_M{M}_g{g:.4f}_tau{b['tau']}_s{b['s_in']}_seed{sd}_p0.0_ml0.npy"))
                for rep in range(1 if N == "inf" else 2):
                    Fs = F if N == "inf" else sample(F, 16, M, N)
                    if kind == "pauli":
                        Fs = np.concatenate([pauli(Fs[..., j*16:(j+1)*16], 4) for j in range(M)], -1)
                    v.append(fit_eval(D, design(D, Fs), 1)["rmse"])
            out[name][f"{kind}_{N}"] = [float(np.mean(v)), float(np.std(v))]
        print(name, {k: round(x[0], 4) for k, x in out[name].items()}, flush=True)
save_json(out, "shots_ha_results.json")
