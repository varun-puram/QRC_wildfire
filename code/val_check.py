"""Cross-check the channel engine against Qiskit Aer and complex64 vs complex128."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from qrc_engine import validate, QuantumReservoir
out = {}
for n, na, M in [(8, 4, 2), (6, 6, 2), (9, 3, 2), (4, 2, 3)]:
    out[f"{n}+{na}"] = validate(T=3, n_data=n, n_anc=na, M=M)
X = np.random.default_rng(0).random((3, 150, 8))
a = QuantumReservoir(8, 4, M=4, seed=0, dtype=np.complex128).run(X)
b = QuantumReservoir(8, 4, M=4, seed=0, dtype=np.complex64).run(X)
out["c64_vs_c128_max_feature_diff"] = float(np.abs(a - b).max())
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "validation.json"), "w"), indent=2)
print(out)
