"""Fig. 2: study area map and regional wildfire-activity time series."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from figstyle import *
from ca_geo import CA_POLY, LAT_NORTH, LAT_SOUTH, in_california

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P = os.path.join(ROOT, "data", "processed")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

cl = pd.read_csv(os.path.join(P, "firms_daily_clusters.csv"), parse_dates=["date"])
st = pd.read_csv(os.path.join(P, "stations_used.csv"))
inc = pd.read_csv(os.path.join(P, "calfire_incidents.csv"), parse_dates=["start"])
d = pd.read_csv(os.path.join(P, "ca_firewx_daily.csv"), parse_dates=["date"])

fig = plt.figure(figsize=(PAGE_W, 2.55))
gs = fig.add_gridspec(3, 2, width_ratios=[0.78, 2.2], wspace=0.22, hspace=0.18)
ax = fig.add_subplot(gs[:, 0])
ax.fill(CA_POLY[:, 0], CA_POLY[:, 1], color="#f3f2ee", ec=INK2, lw=0.6, zorder=0)
for lat in (LAT_NORTH, LAT_SOUTH):
    xs = np.linspace(-124.6, -114.0, 400)
    m = in_california(xs, np.full_like(xs, lat), 0.0)
    ax.plot(xs[m], np.full(m.sum(), lat), ls=(0, (3, 2)), color=INK2, lw=0.6, zorder=1)
wf = cl[cl.wildfire]
for reg, c in REGION_COLORS.items():
    s = wf[wf.region == reg]
    ax.scatter(s.lon, s.lat, s=np.clip(s.n_cells, 3, 60) * 0.35, c=c, alpha=0.45, lw=0, zorder=2)
big = inc[(inc.AcresBurned >= 1000) & (inc.start >= "2023-09-09")]
ax.scatter(big.Longitude, big.Latitude, s=9, marker="o", facecolors="none", edgecolors=INK, lw=0.5, zorder=3,
           label="CAL FIRE\n$\\geq$1000 ac")
ax.scatter(st.longitude, st.latitude, s=11, marker="^", c=INK, lw=0, zorder=4, label="station")
for reg, (x, y) in (("North", (-119.6, 40.4)), ("Central", (-117.4, 37.6)), ("South", (-115.8, 36.2))):
    ax.text(x, y, reg, color=REGION_COLORS[reg], fontsize=7.5, fontweight="bold", ha="left")
ax.set_xlim(-126.3, -113.9); ax.set_ylim(32.3, 42.2); ax.set_aspect(1 / np.cos(np.radians(37)))
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(False)
ax.legend(loc="lower left", fontsize=6, handletextpad=0.1, borderaxespad=0.2, markerscale=1.0)
panel_label(ax, "(a)", x=-0.12)

dates = np.sort(d.date.unique())
tv0 = d[d.split == "val"].date.min(); te0 = d[d.split == "test"].date.min()
for i, reg in enumerate(["North", "Central", "South"]):
    a = fig.add_subplot(gs[i, 1])
    s = d[d.region == reg].set_index("date")
    a.axvspan(tv0, te0, color="#ecebe6", lw=0, zorder=0)
    a.axvspan(te0, s.index.max(), color="#dddcd6", lw=0, zorder=0)
    a.fill_between(s.index, 0, np.log1p(s.wf_cells), color=REGION_COLORS[reg], alpha=0.25, lw=0, step="mid")
    a.plot(s.index, np.log1p(s.wf_cells), color=REGION_COLORS[reg], lw=0.7, drawstyle="steps-mid")
    a.set_yticks(np.log1p([0, 10, 100])); a.set_yticklabels(["0", "10", "100"]); a.set_ylim(0, np.log1p(520))
    a.text(0.005, 0.80, reg, transform=a.transAxes, color=INK, fontsize=7.5, fontweight="bold")
    a.set_xlim(s.index.min(), s.index.max())
    if i < 2:
        a.set_xticklabels([])
    if i == 1:
        a.set_ylabel("active 1-km fire cells / day")
    if i == 0:
        ymax = np.log1p(520)
        for x0, x1, lab in ((s.index.min(), tv0, "train"), (tv0, te0, "val"), (te0, s.index.max(), "test")):
            a.text(x0 + (x1 - x0) / 2, ymax * 1.02, lab, ha="center", va="bottom", fontsize=6.8, color=INK2)
        panel_label(a, "(b)", x=-0.05, y=1.08)
    import matplotlib.dates as mdates
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y") if i == 2 else mdates.DateFormatter(""))
fig.savefig(os.path.join(FIG, "fig_data.pdf"))
fig.savefig(os.path.join(FIG, "fig_data.png"), dpi=200)
print("saved")
