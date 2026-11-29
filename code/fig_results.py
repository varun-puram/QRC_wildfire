"""Fig. 4 (test-period forecasts) and Fig. 5 (mechanism and ablations)."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
sys.path.insert(0, os.path.dirname(__file__))
from figstyle import *
from common import load_data, REGIONS, RES
from qrc_engine import kraus_from_coupling

FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
D = load_data()
main = json.load(open(os.path.join(RES, "main_results.json")))
abl = json.load(open(os.path.join(RES, "ablation_results.json")))
mem = json.load(open(os.path.join(RES, "memory_results.json")))
pred = np.load(os.path.join(RES, "test_predictions.npz"))
g0 = main["tuning"]["best_qrc"]["g"]

# ------------------------------------------------------------------ Fig. 4
fig, axs = plt.subplots(3, 1, figsize=(COL_W, 2.4), sharex=True)
q = {k: pred[f"HA-QRC (8+4)|1|{k}"] for k in ("r", "t", "y", "p")}
e = {k: pred[f"ESN-64|1|{k}"] for k in ("r", "t", "y", "p")}
for i, reg in enumerate(REGIONS):
    a = axs[i]
    m = q["r"] == i
    dts = D["dates"][q["t"][m]]
    a.fill_between(dts, 0, q["y"][m], step="mid", color="#d9d8d3", lw=0, label="observed")
    a.plot(dts, q["p"][m], color=BLUE, lw=1.0, label="HA-QRC (8+4)")
    me = e["r"] == i
    a.plot(D["dates"][e["t"][me]], e["p"][me], color=ORANGE, lw=0.9, ls=(0, (3, 1.5)), label="ESN-64")
    a.set_yticks(np.log1p([0, 10, 100])); a.set_yticklabels(["0", "10", "100"])
    a.set_ylim(0, np.log1p(200))
    a.text(0.01, 0.80, reg, transform=a.transAxes, fontweight="bold", fontsize=7.5)
axs[1].set_ylabel("fire cells (log scale)")
axs[0].legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.42), fontsize=6.5, handlelength=1.6, columnspacing=1.0)
axs[2].xaxis.set_major_locator(mdates.MonthLocator()); axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
axs[2].set_xlabel("2025 (test period, 1-day-ahead seed-ensemble forecasts)")
fig.subplots_adjust(hspace=0.12)
fig.savefig(os.path.join(FIG, "fig_forecast.pdf")); fig.savefig(os.path.join(FIG, "fig_forecast.png"), dpi=200)

# ------------------------------------------------------------------ Fig. 5
fig, axs = plt.subplots(2, 3, figsize=(PAGE_W, 2.85))
fig.subplots_adjust(wspace=0.32, hspace=0.55)

# (a) dissipation of bright/dark two-qubit modes, pure coupling+reset channel
a = axs[0, 0]
Kp = kraus_from_coupling(2, g0); K1 = kraus_from_coupling(1, g0)
K11 = [np.kron(x, y) for x in K1 for y in K1]
def decay(v, Ks, n=8):
    rho = np.outer(v, v.conj()); out = [1.0]
    for _ in range(n):
        rho = sum(K @ rho @ K.conj().T for K in Ks)
        out.append(float(np.real(rho[1, 1] + rho[2, 2] + 2 * rho[3, 3])))
    return out
dark = np.array([0, 1, -1, 0]) / np.sqrt(2); bright = np.array([0, 1, 1, 0]) / np.sqrt(2)
nn = np.arange(9)
a.plot(nn, decay(dark, Kp), color=BLUE, marker="o", ms=3, label="shared, dark $|\\Psi^-\\rangle$")
a.plot(nn, decay(bright, Kp), color=BLUE, ls=(0, (3, 1.5)), marker="s", ms=3, label="shared, bright $|\\Psi^+\\rangle$")
a.plot(nn, decay(dark, K11), color=ORANGE, marker="^", ms=3, label="1:1, either")
a.set_xlabel("virtual nodes (reset rounds)"); a.set_ylabel("excitation left")
a.legend(fontsize=5.8, loc="upper right", handlelength=1.8); a.set_ylim(0, 1.05)
panel_label(a, "(a)", x=-0.18)

# (b) linear memory capacity profile
a = axs[0, 1]
styles = {"2:1 (8+4), M=4": (BLUE, "-", "o"), "1:1 (6+6), M=1": (ORANGE, "-", "^"),
          "3:1 (9+3), M=8": (AQUA, "-", "s"), "ESN-64": (INK2, (0, (3, 1.5)), "")}
for name, (c, ls, mk) in styles.items():
    v = mem["mc"][name]
    a.plot(range(len(v["linear"])), v["linear"], color=c, ls=ls, marker=mk, ms=2.6, lw=1.0,
           label=f"{name.split(',')[0]}  (MC={v['MC_lin']:.2f})")
a.set_xlabel("delay $k$ (days)"); a.set_ylabel("$r^2(u_{t-k},\\hat u_{t-k})$")
a.legend(fontsize=5.6, loc="upper right", handlelength=1.6); a.set_ylim(0, 1.05)
panel_label(a, "(b)", x=-0.18)

# (c) memory vs coupling angle
a = axs[0, 2]
gs = sorted(mem["mc_vs_g"], key=float)
gx = [float(x) / np.pi for x in gs]
a.plot(gx, [mem["mc_vs_g"][x]["MC_lin"] for x in gs], color=BLUE, marker="o", ms=3, label="linear MC")
a.plot(gx, [mem["mc_vs_g"][x]["MC_quad"] for x in gs], color=AQUA, marker="s", ms=3, ls=(0, (3, 1.5)), label="quadratic MC")
a.axvline(g0 / np.pi, color=MUTED, lw=0.7, ls=":")
a.set_xlabel("coupling angle $g/\\pi$"); a.set_ylabel("capacity (sum over $k$)")
a.legend(fontsize=5.8, loc="best")
panel_label(a, "(c)", x=-0.18)

esn_rmse = main["final"]["ESN-64"]["1"]["reg"]["rmse"]

# (d) ratio ablation at 12 qubits (test RMSE, h=1)
a = axs[1, 0]
keys = ["1:1 (6+6), M=1", "2:1 (8+4), M=4", "3:1 (9+3), M=8", "1:1 (6+6), M=4 (256 feats)"]
labels = ["1:1\n6+6", "2:1\n8+4", "3:1\n9+3", "1:1\n$M$=4"]
cols = [ORANGE, BLUE, AQUA, "#f2a27f"]
vals = [abl["ratio"][k]["rmse"] for k in keys]
ml = abl["memoryless"]["rmse"]
xs = np.arange(len(keys) + 1)
a.bar(xs[:-1], [v[0] for v in vals], yerr=[v[1] for v in vals], color=cols, width=0.62, capsize=1.5,
      error_kw=dict(lw=0.6, ecolor=INK2))
a.bar(xs[-1], ml[0], yerr=ml[1], color="#cfcec9", width=0.62, capsize=1.5, error_kw=dict(lw=0.6, ecolor=INK2))
a.axhline(esn_rmse[0], color=INK2, ls=(0, (3, 1.5)), lw=0.8); a.text(4.42, esn_rmse[0], "ESN\n-64", fontsize=5.5, va="center", ha="left", color=INK2, linespacing=0.9)
a.set_xlim(-0.5, 5.15)
a.set_xticks(xs); a.set_xticklabels(labels + ["no\nmemory"], fontsize=6)
lo = min([v[0] for v in vals] + [ml[0], esn_rmse[0]]); hi = max([v[0] for v in vals] + [ml[0]])
a.set_ylim(lo - 0.03, hi + 0.03); a.set_ylabel("test RMSE ($h$=1)"); a.grid(axis="x", visible=False)
panel_label(a, "(d)", x=-0.18)

# (e) finite shots: layouts x readouts (3 seeds x 2 resamples)
a = axs[1, 1]
shs = json.load(open(os.path.join(RES, "shots_results.json")))
Ns = ["1024", "4096", "16384", "65536"]
for lay, c, mk in (("2:1 (8+4), M=4", BLUE, "o"), ("1:1 (6+6), M=1", ORANGE, "^")):
    for kind, ls in (("joint", "-"), ("pauli", (0, (3, 1.5)))):
        v = shs[lay][kind]
        a.errorbar([int(n) for n in Ns], [v[n][0] for n in Ns], yerr=[v[n][1] for n in Ns], color=c, ls=ls, marker=mk,
                   ms=2.8, lw=1.0, capsize=1.2, label=f"{lay.split(' ')[0]} {'joint' if kind == 'joint' else '$Z$/$ZZ$'}")
a.axhline(esn_rmse[0], color=INK2, lw=0.8, ls=":", label="ESN-64")
a.set_xscale("log"); a.set_xlabel("shots per virtual node"); a.set_ylabel("test RMSE ($h$=1)")
a.set_ylim(0.975, 1.115)
a.legend(fontsize=5.4, loc="upper center", ncol=3, handlelength=1.8, columnspacing=0.8, borderaxespad=0.1)
panel_label(a, "(e)", x=-0.18)

# (f) depolarising noise
a = axs[1, 2]
ps = sorted(abl["noise"], key=float)
px = [max(float(p), 3e-4) for p in ps]
a.errorbar(px, [abl["noise"][p]["rmse"][0] for p in ps], yerr=[abl["noise"][p]["rmse"][1] for p in ps],
           color=BLUE, marker="o", ms=3, lw=1.0, capsize=1.5, label="HA-QRC")
a.axhline(esn_rmse[0], color=INK2, lw=0.8, ls=(0, (3, 1.5)), label="ESN-64")
a.set_xscale("log"); a.set_xticks([3e-4, 1e-3, 1e-2, 3e-2]); a.set_xticklabels(["0", "$10^{-3}$", "$10^{-2}$", "$3{\\cdot}10^{-2}$"])
a.set_xlabel("depolarizing prob. per qubit per node"); a.set_ylabel("test RMSE ($h$=1)")
a.legend(fontsize=5.8, loc="upper right"); a.set_ylim(min(esn_rmse[0], 0.98) - 0.01, 1.01)
panel_label(a, "(f)", x=-0.18)
fig.savefig(os.path.join(FIG, "fig_analysis.pdf")); fig.savefig(os.path.join(FIG, "fig_analysis.png"), dpi=200)
print("figures saved")
