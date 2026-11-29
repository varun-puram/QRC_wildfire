"""Half-ancilla quantum reservoir computer (HA-QRC).

Register: n_data data (memory) qubits + n_anc ancilla (readout) qubits.
Each ancilla is shared by a contiguous group of m = n_data / n_anc data
qubits (m = 2 for the 8+4 design studied in the paper; m = 1 recovers the
conventional one-ancilla-per-qubit layout).

One day t of the reservoir map, for an input vector x_t in [0,1]^d:
    1. encode   : rho <- E(x_t) rho E(x_t)^dag,  E = prod_i RZ(phi_i) RY(theta_i)
    2. repeat M times (virtual nodes):
         a. scramble : rho <- V rho V^dag, V = Trotterised random Ising evolution
         b. couple   : ancilla k <- XX+YY exchange with each data qubit of group k
         c. readout  : p_t^{(j)}(b) = Tr[rho * (x)_k E^{(k)}_{b_k}]   (ancilla statistics)
         d. reset    : rho <- (x)_k Phi_k(rho), Phi_k = sum_b K_b rho K_b^dag
         e. (optional) single-qubit depolarising noise on every data qubit
The ancilla measurement + reset is simulated exactly as a non-selective quantum
channel on the data register (Kraus operators obtained from the Qiskit
Operator of the local coupling circuit), so the data register never has to be
measured and carries fading memory forward. Circuits are built in Qiskit; a
cross-check against Qiskit Aer's density-matrix simulator is in validate().
"""
import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Operator


def ising_reservoir_circuit(n, tau, rng, J_scale=1.0, h_scale=1.0, trotter=2):
    """Trotterised H = sum_{i<j} J_ij X_i X_j + sum_i h_i Z_i (all-to-all, disordered)."""
    J = rng.uniform(-J_scale / 2, J_scale / 2, size=(n, n))
    h = rng.uniform(0.0, h_scale, size=n)
    qc = QuantumCircuit(n, name="U_res")
    for _ in range(trotter):
        for i in range(n):
            for j in range(i + 1, n):
                qc.rxx(2 * J[i, j] * tau / trotter, i, j)
        for i in range(n):
            qc.rz(2 * h[i] * tau / trotter, i)
    return qc, J, h


def coupling_circuit(m, g):
    """Local circuit on m data qubits (0..m-1) and one ancilla (index m)."""
    qc = QuantumCircuit(m + 1, name="C")
    for q in range(m):
        qc.append(XXPlusYYGate(g, 0.0), [q, m])
    return qc


def kraus_from_coupling(m, g):
    U = Operator(coupling_circuit(m, g)).data            # little endian, ancilla = MSB
    Dg = 2 ** m
    return [U[b * Dg:(b + 1) * Dg, 0:Dg] for b in (0, 1)]


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def _apply_axes(rho_t, K, row_ax, col_ax):
    """K rho K^dag on the given row/col tensor axes of a batched density tensor."""
    t = np.moveaxis(rho_t, row_ax, -1) @ K.T
    t = np.moveaxis(t, -1, row_ax)
    t = np.moveaxis(t, col_ax, -1) @ K.conj().T
    return np.moveaxis(t, -1, col_ax)


class QuantumReservoir:
    def __init__(self, n_data=8, n_anc=4, M=4, g=np.pi / 2, tau=1.0, s_in=1.0,
                 seed=0, d_in=8, trotter=2, dtype=np.complex64):
        assert n_data % n_anc == 0, "data qubits must split evenly over ancillas"
        self.n, self.na, self.m = n_data, n_anc, n_data // n_anc
        self.M, self.g, self.tau, self.s_in, self.d_in = M, g, tau, s_in, d_in
        self.D, self.Dg = 2 ** n_data, 2 ** self.m
        rng = np.random.default_rng(seed)
        self.res_qc, self.J, self.h = ising_reservoir_circuit(n_data, tau, rng, trotter=trotter)
        self.dtype = dtype
        self.V = Operator(self.res_qc).data.astype(dtype)
        self.K = [k.astype(dtype) for k in kraus_from_coupling(self.m, g)]
        self.E = [Kb.conj().T @ Kb for Kb in self.K]           # POVM effects on a group
        self.n_feat = M * 2 ** n_anc
        self._build_prob_einsum()

    # ------------------------------------------------------------ encoding
    def angles(self, x):
        """Round-robin feature-to-qubit map. Returns (theta for RY, phi for RZ)."""
        x = np.asarray(x, float)
        theta = np.array([np.pi * self.s_in * x[i % self.d_in] for i in range(self.n)])
        phi = np.zeros(self.n)
        for j in range(self.n, self.d_in):                 # surplus features -> RZ phases
            phi[j - self.n] = np.pi * self.s_in * x[j]
        return theta, phi

    def encoder(self, x):
        th, ph = self.angles(x)
        E = np.array([[1.0 + 0j]])
        for q in reversed(range(self.n)):                  # kron(U_{n-1}, ..., U_0)
            E = np.kron(E, _rz(ph[q]) @ _ry(th[q]))
        return E

    # ------------------------------------------------------------ readout
    def _build_prob_einsum(self):
        L = "abcdefghijklmnopqrstuvwxy"
        na = self.na
        rows, cols, outs = L[:na], L[na:2 * na], L[2 * na:3 * na]
        # tensor axes: z, rows (group na-1 ... 0), cols (group na-1 ... 0)
        terms = ["z" + rows + cols]
        for k in range(na):                                # group k sits at axis position na-1-k
            pos = na - 1 - k
            terms.append(outs[k] + cols[pos] + rows[pos])  # E_k[b][J_k, I_k]
        self._ein = ",".join(terms) + "->z" + outs[::-1]   # out axes ordered b_{na-1}..b_0
        self._shape = None

    def probs(self, rho):
        R = rho.shape[0]
        t = rho.reshape((R,) + (self.Dg,) * (2 * self.na))
        Es = [np.stack(self.E)] * self.na
        if self._shape != t.shape:
            self._path = np.einsum_path(self._ein, t, *Es, optimize="optimal")[0]
            self._shape = t.shape
        p = np.einsum(self._ein, t, *Es, optimize=self._path).real
        return p.reshape(R, -1)                            # index = sum_k b_k 2^k

    @staticmethod
    def _local_channel(rho, Ks, dloc, nloc):
        """Apply sum_b K_b . K_b^dag on every one of the nloc local subsystems
        (each of dimension dloc) of a batched density matrix, using one
        superoperator tensordot per subsystem."""
        R, D = rho.shape[0], rho.shape[1]
        S = sum(np.einsum("ij,kl->ikjl", Kb, Kb.conj()) for Kb in Ks).astype(rho.dtype)  # (out_r,out_c,in_r,in_c)
        t = rho.reshape((R,) + (dloc,) * (2 * nloc))
        for pos in range(nloc):                                             # tensor axis position
            row_ax, col_ax = 1 + pos, 1 + nloc + pos
            t = np.tensordot(S, t, axes=([2, 3], [row_ax, col_ax]))         # new axes in front
            t = np.moveaxis(t, [0, 1], [row_ax, col_ax])
        return np.ascontiguousarray(t).reshape(R, D, D)

    def reset_channel(self, rho):
        return self._local_channel(rho, self.K, self.Dg, self.na)

    def depolarize(self, rho, p):
        if p <= 0:
            return rho
        X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1.]).astype(complex)
        Ks = [np.sqrt(1 - 3 * p / 4) * np.eye(2), np.sqrt(p / 4) * X, np.sqrt(p / 4) * Y, np.sqrt(p / 4) * Z]
        return self._local_channel(rho, Ks, 2, self.n)

    # ------------------------------------------------------------ dynamics
    def initial_state(self, R):
        rho = np.zeros((R, self.D, self.D), self.dtype)
        rho[:, 0, 0] = 1.0
        return rho

    def run(self, X, p_dep=0.0, memoryless=False, rho0=None, return_state=False):
        """X: (R, T, d) inputs in [0,1]. Returns exact ancilla statistics (R, T, M*2^na)."""
        R, T, _ = X.shape
        rho = self.initial_state(R) if rho0 is None else rho0
        Vh = self.V.conj().T
        F = np.zeros((R, T, self.n_feat))
        P = 2 ** self.na
        for t in range(T):
            if memoryless:
                rho = self.initial_state(R)
            U = np.stack([self.V @ self.encoder(X[r, t]).astype(self.dtype) for r in range(R)])
            for j in range(self.M):
                if j == 0:
                    rho = U @ rho @ U.conj().transpose(0, 2, 1)
                else:
                    rho = self.V @ rho @ Vh
                F[:, t, j * P:(j + 1) * P] = self.probs(rho)
                rho = self.reset_channel(rho)
                rho = self.depolarize(rho, p_dep)
        return (F, rho) if return_state else F

    # ------------------------------------------------------------ circuits
    def step_circuit(self, x, measure=True, save_probs=False, label_prefix=""):
        """Full (n_data + n_anc)-qubit circuit for one day (Qiskit ordering: data first)."""
        qd = QuantumRegister(self.n, "d")
        qa = QuantumRegister(self.na, "a")
        qc = QuantumCircuit(qd, qa)
        if measure:
            qc.add_register(ClassicalRegister(self.na * self.M, "c"))
        th, ph = self.angles(x)
        for q in range(self.n):
            qc.ry(th[q], qd[q])
            if abs(ph[q]) > 0:
                qc.rz(ph[q], qd[q])
        res_gate = self.res_qc.to_gate(label="U_res")
        cgate = coupling_circuit(self.m, self.g).to_gate(label="C(g)")
        for j in range(self.M):
            qc.append(res_gate, list(qd))
            for k in range(self.na):
                qc.append(cgate, [qd[k * self.m + i] for i in range(self.m)] + [qa[k]])
            if save_probs:
                qc.save_probabilities(list(qa), label=f"{label_prefix}p{j}")
            if measure:
                for k in range(self.na):
                    qc.measure(qa[k], qc.clbits[j * self.na + k])
            qc.reset(list(qa))
        return qc


def validate(T=3, n_data=8, n_anc=4, M=2, seed=3):
    """Compare the channel engine with Qiskit Aer density-matrix simulation."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    rng = np.random.default_rng(seed)
    qrc = QuantumReservoir(n_data, n_anc, M=M, g=np.pi / 3, tau=1.0, seed=seed, dtype=np.complex128)
    X = rng.uniform(size=(1, T, 8))
    F = qrc.run(X)[0]
    qc = QuantumCircuit(n_data + n_anc)
    for t in range(T):
        qc.compose(qrc.step_circuit(X[0, t], measure=False, save_probs=True, label_prefix=f"t{t}"),
                   inplace=True)
    sim = AerSimulator(method="density_matrix")
    res = sim.run(transpile(qc, sim, optimization_level=0), shots=1).result().data()
    err = 0.0
    P = 2 ** n_anc
    for t in range(T):
        for j in range(M):
            p_aer = np.asarray(res[f"t{t}p{j}"])
            err = max(err, np.abs(p_aer - F[t, j * P:(j + 1) * P]).max())
    return err
