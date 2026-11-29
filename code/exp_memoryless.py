"""Memory vs. memoryless (data register reset daily) HA-QRC at h = 1, 3, 7 (cached features)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
D = load_data()
b = json.load(open(os.path.join(RES, "main_results.json")))["tuning"]["best_qrc"]
k = lambda sd, ml: os.path.join(CACHE, f"qrc_8_4_M4_g{b['g']:.4f}_tau{b['tau']}_s{b['s_in']}_seed{sd}_p0.0_ml{ml}.npy")
out = {}
for ml in (0, 1):
    out[ml] = {}
    for h in (1, 3, 7):
        r = [fit_eval(D, design(D, np.load(k(sd, ml))), h)["rmse"] for sd in (0, 1, 2)]
        c = [fit_eval(D, design(D, np.load(k(sd, ml))), h, "clf")["auprc"] for sd in (0, 1, 2)]
        out[ml][h] = dict(rmse=[float(np.mean(r)), float(np.std(r))], auprc=[float(np.mean(c)), float(np.std(c))])
save_json({"memory": out[0], "memoryless": out[1]}, "memoryless_horizons.json")
print(out)
