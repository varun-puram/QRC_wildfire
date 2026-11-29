"""Generate numbers.tex and the result tables from the JSON outputs, so every
number in the paper comes straight from the experiment files."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from qrc_engine import kraus_from_coupling

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES, PAPER = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper")
main = json.load(open(os.path.join(RES, "main_results.json")))
abl = json.load(open(os.path.join(RES, "ablation_results.json")))
mem = json.load(open(os.path.join(RES, "memory_results.json")))
ds = json.load(open(os.path.join(ROOT, "data", "processed", "dataset_summary.json")))
B, F = main["baselines"], main["final"]
f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
macros = {}

# ---------------- dataset
macros.update(FirmsRaw=f"{ds['firms_in_window']:,}", FirmsKept=f"{ds['after_california_clip']:,}",
              NStations=str(ds["stations_used"]), NCalfire=f"{ds['calfire_wildfires_in_ca']:,}",
              NMasked=f"{ds['masked_static_cells'] + ds['masked_persistent_cells']:,}",
              NCellDays=f"{ds['unique_fire_cell_days']:,}", WfShare=f"{100 * ds['share_cells_in_wildfire_clusters']:.1f}",
              NCalHundred=str(ds["calfire_100ac_ignitions_in_overlap"]),
              CalHit=f"{100 * ds['share_100ac_ignitions_with_firms_wf_within_3d']:.1f}",
              EventRate=f"{100 * F['HA-QRC (8+4)']['1']['clf']['event_rate'][0]:.1f}")

# ---------------- main results
def fin(m, h, task, k):
    return F[m][str(h)][task][k]
q, e, e2 = "HA-QRC (8+4)", "ESN-64", "ESN-256"
macros.update(QRCrmseA=f3(fin(q, 1, "reg", "rmse")[0]), QRCrmseAsd=f3(fin(q, 1, "reg", "rmse")[1]),
              ESNrmseA=f3(fin(e, 1, "reg", "rmse")[0]), ESNrmseAsd=f3(fin(e, 1, "reg", "rmse")[1]),
              QRCauprcA=f3(fin(q, 1, "clf", "auprc")[0]), ESNauprcA=f3(fin(e, 1, "clf", "auprc")[0]),
              QRCfA=f3(fin(q, 1, "clf", "f1")[0]), ESNfA=f3(fin(e, 1, "clf", "f1")[0]),
              PERrmseA=f3(B["1"]["Persistence"]["reg"]["rmse"]), CLIrmseA=f3(B["1"]["Climatology"]["reg"]["rmse"]),
              LINrmseA=f3(B["1"]["Linear (no memory)"]["reg"]["rmse"]), ARrmseA=f3(B["1"]["Ridge-AR(14)"]["reg"]["rmse"]),
              GBMrmseA=f3(B["1"]["GBM (14 lags)"]["reg"]["rmse"]))
macros.update(QRCauprcC=f3(fin(q, 3, "clf", "auprc")[0]), ESNauprcC=f3(fin(e, 3, "clf", "auprc")[0]),
              QRCauprcG=f3(fin(q, 7, "clf", "auprc")[0]), QRCauprcGsd=f3(fin(q, 7, "clf", "auprc")[1]),
              ESNauprcG=f3(fin(e, 7, "clf", "auprc")[0]), ESNbigauprcG=f3(fin(e2, 7, "clf", "auprc")[0]),
              LINauprcA=f3(B["1"]["Linear (no memory)"]["clf"]["auprc"]), LINauprcG=f3(B["7"]["Linear (no memory)"]["clf"]["auprc"]),
              ESNbigrmseA=f3(fin(e2, 1, "reg", "rmse")[0]))
dm = main["diebold_mariano"]
macros["DMpA"] = f2(dm["1"]["QRC_vs_ESN64"][1])
macros["DMpAbig"] = f2(dm["1"]["QRC_vs_ESN256"][1])
macros["DMseedfrac"] = str(int(sum(p > 0.05 for p in dm["1"]["per_seed_pvalues_QRC_vs_ESN64"])))
macros["PerImprove"] = f"{100 * (1 - fin(q, 1, 'reg', 'rmse')[0] / B['1']['Persistence']['reg']['rmse']):.0f}"

def rm(m, h):
    return fin(m, h, "reg", "rmse")[0] if m in F else B[str(h)][m]["reg"]["rmse"]
hz = []
for h in (3, 7):
    hz.append(f"At $h{{=}}{h}$, HA-QRC and ESN-64 score {f3(rm(q, h))} and {f3(rm(e, h))} (DM $p={f2(dm[str(h)]['QRC_vs_ESN64'][1])}$)")
allm = ["Persistence", "Climatology", "Linear (no memory)", "Ridge-AR(14)", "GBM (14 lags)", "MLP (14 lags)", e, e2, q]
best7 = min(allm, key=lambda m: rm(m, 7))
best3 = min(allm, key=lambda m: rm(m, 3))
nm = lambda m: {"Linear (no memory)": "the memoryless linear readout", "GBM (14 lags)": "GBM", "Ridge-AR(14)": "Ridge-AR",
                "MLP (14 lags)": "the MLP", "Climatology": "climatology", "Persistence": "persistence"}.get(m, m)
macros["HorizonText"] = (f"At $h{{=}}3$ and $h{{=}}7$ HA-QRC and ESN-64 remain tied ({f3(rm(q, 3))} vs.\\ {f3(rm(e, 3))}, DM $p={f2(dm['3']['QRC_vs_ESN64'][1])}$; "
                         f"{f3(rm(q, 7))} vs.\\ {f3(rm(e, 7))}, $p={f2(dm['7']['QRC_vs_ESN64'][1])}$), ESN-256 is best ({f3(rm(best3, 3))}, {f3(rm(best7, 7))}), "
                         f"and persistence collapses ({f3(rm('Persistence', 7))} at a week), so week-ahead skill comes mostly from season and weather.")

# ---------------- ratio ablation
R = abl["ratio"]
r11, r21, r31, r14 = (R["1:1 (6+6), M=1"], R["2:1 (8+4), M=4"], R["3:1 (9+3), M=8"], R["1:1 (6+6), M=4 (256 feats)"])
mc = mem["mc"]
mc21, mc11, mc31 = mc["2:1 (8+4), M=4"]["MC_lin"], mc["1:1 (6+6), M=1"]["MC_lin"], mc["3:1 (9+3), M=8"]["MC_lin"]
order = sorted([("1:1", r11), ("2:1", r21), ("3:1", r31)], key=lambda t: t[1]["rmse"][0])
txt = (f"The 2:1 layout is the most accurate ({f3(r21['rmse'][0])}$\\pm${f3(r21['rmse'][1])} vs.\\ {f3(r11['rmse'][0])}$\\pm${f3(r11['rmse'][1])} for 1:1 and "
       f"{f3(r31['rmse'][0])}$\\pm${f3(r31['rmse'][1])} for 3:1). A 1:1 layout with four times the readout width (256 features, 24 measurements/day) "
       f"matches it ({f3(r14['rmse'][0])}), so width can substitute for register size at this data scale.")
macros["RatioText"] = txt
macros["MCratioText"] = (f"a linear memory capacity of {f2(mc21)} versus {f2(mc11)} for the 1:1 layout and "
                         f"{'lower' if r21['rmse'][0] < r11['rmse'][0] else 'comparable'} forecast error")
vn = abl["virtual_nodes"]
macros["VNText"] = ("Virtual nodes help up to $M{=}4$ (RMSE " + ", ".join(f"{vn[str(M)]['rmse'][0]:.3f}" for M in (1, 2, 4, 8))
                    + f" for $M=1,2,4,8$; $M{{=}}8$ is unstable across seeds).")
mlh = json.load(open(os.path.join(RES, "memoryless_horizons.json")))
macros["MemlessText"] = (f"Resetting the data register every day (no memory) gives {f3(mlh['memoryless']['1']['rmse'][0])}, {f3(mlh['memoryless']['3']['rmse'][0])} and "
    f"{f3(mlh['memoryless']['7']['rmse'][0])} at $h=1,3,7$ versus {f3(mlh['memory']['1']['rmse'][0])}, {f3(mlh['memory']['3']['rmse'][0])} and {f3(mlh['memory']['7']['rmse'][0])} "
    f"with memory: recurrence adds a small gain up to three days, and most of the gain over the linear readout ({f3(B['1']['Linear (no memory)']['reg']['rmse'])}) "
    "comes from the nonlinear quantum feature map.")
macros["Memless"] = f"{f3(abl['memoryless']['rmse'][0])}$\\pm${f3(abl['memoryless']['rmse'][1])}"
macros.update(MCtwo=f2(mc21), MCone=f2(mc11), MCesn=f2(mc["ESN-64"]["MC_lin"]),
              MCqtwo=f2(mc["2:1 (8+4), M=4"]["MC_quad"]), MCqesn=f2(mc["ESN-64"]["MC_quad"]))
gsw = mem["mc_vs_g"]
gk = sorted(gsw, key=float)
gbest_mc = max(gk, key=lambda k: gsw[k]["MC_lin"])
gs_r = abl["g_sweep"]; gkr = sorted(gs_r, key=float)
gbest_r = min(gkr, key=lambda k: gs_r[k]["rmse"][0])
pi_frac = lambda v: {0.0625: "\\pi/16", 0.125: "\\pi/8", 0.25: "\\pi/4", 0.5: "\\pi/2", 0.75: "3\\pi/4", 1.0: "\\pi"}[round(float(v) / np.pi, 4)]
macros["GsweepText"] = (f"linear capacity peaks at $g={pi_frac(gbest_mc)}$ ({f2(gsw[gbest_mc]['MC_lin'])}) and drops for weaker coupling "
                        f"({f2(gsw[gk[0]]['MC_lin'])} at ${pi_frac(gk[0])}$, little information reaches the ancillas) and stronger coupling "
                        f"({f2(gsw[gk[-1]]['MC_lin'])} at ${pi_frac(gk[-1])}$, the past is erased), yet test RMSE is lowest at $g={pi_frac(gbest_r)}$ "
                        f"({f3(gs_r[gbest_r]['rmse'][0])}; {f3(gs_r[gkr[0]]['rmse'][0])} at ${pi_frac(gkr[0])}$): the task rewards a strong, fresh readout over long memory.")
macros.update(WashOne=f"{mem['washout']['1']:.3f}", WashTwo=f"{mem['washout']['2']:.4f}",
              WashFour="{:.0e}".format(mem['washout']['4']).replace("e-0", "\\times10^{-") + "}",
              RankOneOne=f"{mem['rank']['1:1 (6+6), M=1']['entropy_rank']:.1f}",
              RankQRC=f"{mem['rank']['HA-QRC (8+4)']['entropy_rank']:.1f}", RankESN=f"{mem['rank']['ESN-64']['entropy_rank']:.1f}")
shs = json.load(open(os.path.join(RES, "shots_results.json")))
ha, o1 = shs["2:1 (8+4), M=4"], shs["1:1 (6+6), M=1"]
macros["HAfourk"] = f3(ha["joint"]["4096"][0]); macros["HAsixteenk"] = f3(ha["joint"]["16384"][0])
macros["HAsixtyfourk"] = f3(ha["joint"]["65536"][0]); macros["HAexact"] = f3(ha["joint"]["inf"][0])
macros["HApaulifourk"] = f3(ha["pauli"]["4096"][0])
macros["OneOnePauliOnek"] = f3(o1["pauli"]["1024"][0]); macros["OneOneJointfourk"] = f3(o1["joint"]["4096"][0])
macros["OneOnePauliExact"] = f3(o1["pauli"]["inf"][0])
shha = json.load(open(os.path.join(RES, "shots_ha_results.json")))
macros["HAbestfourk"] = f3(min(v["joint_4096"][0] for v in shha.values()))
nz = abl["noise"]
macros["NoiseDelta"] = f3(max(abs(nz[p]["rmse"][0] - nz["0"]["rmse"][0]) for p in nz))
bq = main["tuning"]["best_qrc"]
macros["Gbest"] = pi_frac(bq["g"])
macros["TauBest"] = f"{bq['tau']:g}"; macros["SBest"] = f"{bq['s_in']:g}"
be = main["tuning"]["best_esn"]
macros["ESNbest"] = f"$\\varrho={be['rho']:g}$, $a={be['leak']:g}$, $s_{{\\rm in}}={be['s_in']:g}$"

def loss(Ks, v):
    rho = np.outer(v, v.conj()); r2 = sum(K @ rho @ K.conj().T for K in Ks)
    return 100 * (1 - np.real(r2[1, 1] + r2[2, 2] + 2 * r2[3, 3]))
g0 = bq["g"]
Kp = kraus_from_coupling(2, g0); K1 = kraus_from_coupling(1, g0); K11 = [np.kron(a, b) for a in K1 for b in K1]
dark = np.array([0, 1, -1, 0]) / np.sqrt(2); bright = np.array([0, 1, 1, 0]) / np.sqrt(2)
macros.update(BrightLoss=f"{loss(Kp, bright):.0f}", DarkLoss=f"{loss(Kp, dark):.0f}", OneLoss=f"{loss(K11, dark):.0f}")

with open(os.path.join(PAPER, "numbers.tex"), "w") as fh:
    fh.write("% Auto-generated by code/make_numbers.py -- do not edit by hand.\n")
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------- Table: dataset
evt_train = None
tab = r"""\begin{table}[t]
\caption{CA-FireWx construction summary}
\label{tab:data}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lr@{}}
\toprule
Stage / item & Count \\
\midrule
VIIRS detections (box, study window) & %s \\
\quad after confidence filter & %s \\
\quad after static/persistent-source mask & %s \\
\quad after California clip & %s \\
Unique 1-km fire cell-days (both satellites) & %s \\
Daily clusters / wildfire clusters ($\ge$3 cells) & %s / %s \\
Weather stations (North/Central/South) & %d (%d/%d/%d) \\
CAL FIRE wildfire records (git-history union) & %s \\
Region-days (train/val/test days) & %s (%d/%d/%d) \\
\bottomrule
\end{tabular}
\end{table}
""" % (f"{ds['firms_in_window']:,}", f"{ds['after_confidence_filter']:,}", f"{ds['after_static_mask']:,}",
       f"{ds['after_california_clip']:,}", f"{ds['unique_fire_cell_days']:,}", f"{ds['clusters_total']:,}",
       f"{ds['clusters_wildfire']:,}", ds["stations_used"], ds["stations_per_region"]["North"],
       ds["stations_per_region"]["Central"], ds["stations_per_region"]["South"], f"{ds['calfire_wildfires_in_ca']:,}",
       f"{ds['rows']:,}", ds["split_days"]["train"], ds["split_days"]["val"], ds["split_days"]["test"])
open(os.path.join(PAPER, "tab_data.tex"), "w").write(tab)

# ---------------- Table: main results
rows = [("Persistence", "Persistence"), ("Climatology (monthly)", "Climatology"), ("Linear, no memory", "Linear (no memory)"),
        ("Ridge-AR (14 lags)", "Ridge-AR(14)"), ("MLP (14 lags)", "MLP (14 lags)"), ("GBM (14 lags)", "GBM (14 lags)"),
        ("ESN-64", e), ("ESN-256", e2), ("\\textbf{HA-QRC (8+4), ours}", q)]
cols = [(1, "reg", "rmse", -1), (1, "reg", "mae", -1), (1, "reg", "r2", 1), (1, "clf", "auprc", 1), (1, "clf", "f1", 1),
        (3, "reg", "rmse", -1), (3, "clf", "auprc", 1), (7, "reg", "rmse", -1), (7, "clf", "auprc", 1)]
def val(m, h, task, k):
    if m in F:
        return F[m][str(h)][task][k]
    d = B[str(h)][m].get(task)
    return None if d is None else [d[k], None]
best = {}
for c in cols:
    vs = [(val(m, *c[:3])[0] if val(m, *c[:3]) else None) for _, m in rows]
    vv = [v for v in vs if v is not None]
    best[c] = (min(vv) if c[3] < 0 else max(vv))
lines = []
for lab, m in rows:
    cells = [lab]
    for c in cols:
        v = val(m, *c[:3])
        if v is None:
            cells.append("--"); continue
        s = f"{v[0]:.3f}"
        if abs(v[0] - best[c]) < 5e-4:
            s = f"\\textbf{{{s}}}"
        if v[1] is not None:
            s += f"{{\\tiny$\\pm${v[1]:.3f}}}"
        cells.append(s)
    lines.append(" & ".join(cells) + r" \\")
    if m == "GBM (14 lags)":
        lines.append(r"\midrule")
tab = r"""\begin{table*}[t]
\caption{Test results (Mar.--Aug.~2025). Regression on $y=\ln(1+N)$; detection of significant fire days ($N\ge10$). Reservoirs: mean{\tiny$\pm$s.d.} over 10 seeds. Best per column in bold.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{@{}l ccccc cc cc@{}}
\toprule
 & \multicolumn{5}{c}{$h=1$ day} & \multicolumn{2}{c}{$h=3$ days} & \multicolumn{2}{c}{$h=7$ days}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}
Model & RMSE$\downarrow$ & MAE$\downarrow$ & $R^2\uparrow$ & AUPRC$\uparrow$ & F1$\uparrow$ & RMSE$\downarrow$ & AUPRC$\uparrow$ & RMSE$\downarrow$ & AUPRC$\uparrow$\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(PAPER, "tab_main.tex"), "w").write(tab)

# ---------------- Table: ratio ablation
rr = [("1:1", 6, 6, 1, "1:1 (6+6), M=1", "1:1 (6+6), M=1"), ("\\textbf{2:1}", 8, 4, 4, "2:1 (8+4), M=4", "2:1 (8+4), M=4"),
      ("3:1", 9, 3, 8, "3:1 (9+3), M=8", "3:1 (9+3), M=8"), ("1:1", 6, 6, 4, "1:1 (6+6), M=4 (256 feats)", None)]
lines = []
for lab, n, na, M, key, mkey in rr:
    r = R[key]
    mcv = f2(mc[mkey]["MC_lin"]) if mkey else "--"
    lines.append(f"{lab} & {n}+{na} & {2 ** n} & {M} & {na * M} & {M * 2 ** na} & {mcv} & {r['rmse'][0]:.3f}{{\\tiny$\\pm${r['rmse'][1]:.3f}}} & {r['auprc'][0]:.3f} \\\\")
tab = r"""\begin{table}[t]
\caption{Data:ancilla ratio at a fixed budget of 12 qubits ($h{=}1$, tuned $g,\tau,s$). dim: memory Hilbert-space dimension; meas: ancilla measurements per day; MC: linear memory capacity.}
\label{tab:ratio}
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Ratio & $n{+}n_a$ & dim & $M$ & meas & feats & MC & RMSE & AUPRC\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(PAPER, "tab_ratio.tex"), "w").write(tab)
print("\n".join(f"{k} = {v}" for k, v in macros.items()))
