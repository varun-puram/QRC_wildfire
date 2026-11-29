"""Fig. 3: one day of the 12-qubit half-ancilla reservoir, drawn with Qiskit."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from figstyle import *
from qrc_engine import QuantumReservoir, coupling_circuit
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter

FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
q = QuantumReservoir(8, 4, M=1, seed=0, dtype=np.complex128)
qd, qa = QuantumRegister(8, "d"), QuantumRegister(4, "a")
creg = ClassicalRegister(4, "b")
qc = QuantumCircuit(qd, qa, creg)
th = [Parameter(f"θ{i + 1}") for i in range(8)]
for i in range(8):
    qc.ry(th[i], qd[i])
qc.barrier(label="encode")
qc.append(q.res_qc.to_gate(label="U_res"), list(qd))
for k in range(4):
    qc.append(coupling_circuit(2, q.g).to_gate(label="C(g)"), [qd[2 * k], qd[2 * k + 1], qa[k]])
for k in range(4):
    qc.measure(qa[k], creg[k])
for k in range(4):
    qc.reset(qa[k])
qc.barrier(label="× M")
order = []
for k in range(4):
    order += [2 * k, 2 * k + 1, 8 + k]
style = {"fontsize": 17, "subfontsize": 13,
         "displaycolor": {"ry": (BLUE, "#ffffff"), "U_res": (ORANGE, "#ffffff"), "C(g)": (AQUA, "#ffffff"),
                          "measure": ("#b8b7b2", INK), "reset": ("#b8b7b2", INK)},
         "barrierfacecolor": "#ecebe6"}
fig = qc.draw("mpl", fold=-1, wire_order=order, style=style, cregbundle=True, scale=0.62)
fig.savefig(os.path.join(FIG, "fig_circuit.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig_circuit.png"), dpi=200, bbox_inches="tight")
dec = coupling_circuit(2, q.g).decompose()
print("C(g) native gates:", dict(dec.count_ops()), "| U_res gates:", dict(q.res_qc.count_ops()))
