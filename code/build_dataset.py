"""Build the CA-FireWx daily regional dataset used in the paper.

Sources (all public):
  1. NASA FIRMS VIIRS 375 m active-fire detections, Collection 2, for the
     California bounding box (-125, 32, -114, 42):
       S-NPP  archive (SV-C2) + near-real-time (NRT) files
       NOAA-20 archive (J1V-C2) + NRT files
     The archive request files (IDs 654728/654729) were obtained from a public
     GitHub mirror (Sivarohitk/wildfire-risk-forecast, data/raw/firms_archive).
  2. Meteostat daily station weather (tmin, tmax, tavg, prcp, wspd, pres)
     for the stations inside the same box (same mirror, data/raw).
  3. CAL FIRE incident records, recovered by mining the git history of the
     Los Angeles Times Data Desk scraper (github.com/datadesk/calfire-wildfires,
     MIT licence), which commits the CAL FIRE incident API response daily.
     The last snapshot of each year (and the last one before the scraper
     stopped in mid-2025) is unioned by incident UniqueId.

Output: data/processed/ca_firewx_daily.csv (one row per region per day) and
         data/processed/calfire_incidents.csv, plus summary JSON.
"""
import ast, glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

sys.path.insert(0, os.path.dirname(__file__))
from ca_geo import in_california, region_of, REGIONS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

START, END = pd.Timestamp("2023-09-09"), pd.Timestamp("2025-08-29")
TRAIN_END = pd.Timestamp("2024-10-31")      # station z-scores use train period only
CELL = 0.01            # deg, ~1.1 km grid used to de-duplicate S-NPP/NOAA-20 pixels
EPS_KM = 3.0           # DBSCAN radius for same-day fire clusters
MIN_CELLS_WF = 3       # cluster must cover >= 3 grid cells to count as wildfire activity
PERSIST_MONTHS = 4     # cells hot in >= 4 distinct months are persistent (non-wildfire) sources

summary = {}

# ---------------------------------------------------------------- 1. FIRMS
files = sorted(glob.glob(os.path.join(RAW, "firms", "*.csv")))
frames = []
for f in files:
    df = pd.read_csv(f)
    df["product"] = os.path.basename(f).split("_")[1]           # archive / nrt
    df["sat"] = "NOAA-20" if "J1V" in f else "S-NPP"
    frames.append(df)
fd = pd.concat(frames, ignore_index=True)
summary["firms_raw_detections"] = int(len(fd))
fd["date"] = pd.to_datetime(fd["acq_date"])
fd = fd[(fd.date >= START) & (fd.date <= END)]
summary["firms_in_window"] = int(len(fd))

fd = fd[fd["confidence"] != "l"]                                   # drop low confidence
summary["after_confidence_filter"] = int(len(fd))
fd["ci"] = np.round(fd.latitude / CELL).astype(int)
fd["cj"] = np.round(fd.longitude / CELL).astype(int)
fd["cell"] = fd.ci.astype(str) + "_" + fd.cj.astype(str)

static_cells = set(fd.loc[fd["type"].isin([1, 2, 3]), "cell"])     # volcano/static/offshore
months_hot = fd.groupby("cell")["date"].apply(lambda s: s.dt.to_period("M").nunique())
persistent = set(months_hot[months_hot >= PERSIST_MONTHS].index)
mask_cells = static_cells | persistent
summary["masked_static_cells"] = len(static_cells)
summary["masked_persistent_cells"] = len(persistent - static_cells)
fd = fd[~fd.cell.isin(mask_cells)]
summary["after_static_mask"] = int(len(fd))

fd = fd[in_california(fd.longitude, fd.latitude, 0.03)]
summary["after_california_clip"] = int(len(fd))

# unique (date, cell) after merging both satellites and day/night passes
cells = (fd.groupby(["date", "cell"])
           .agg(lat=("latitude", "mean"), lon=("longitude", "mean"),
                frp=("frp", "sum"), n_det=("frp", "size"))
           .reset_index())
summary["unique_fire_cell_days"] = int(len(cells))

# same-day spatial clustering into fire events
cl_rows = []
R_EARTH = 6371.0
for day, g in cells.groupby("date"):
    X = np.radians(g[["lat", "lon"]].to_numpy())
    lab = DBSCAN(eps=EPS_KM / R_EARTH, min_samples=1, metric="haversine").fit_predict(X)
    g = g.assign(cluster=lab)
    agg = g.groupby("cluster").agg(n_cells=("cell", "size"), frp=("frp", "sum"),
                                   lat=("lat", "mean"), lon=("lon", "mean")).reset_index()
    agg["date"] = day
    cl_rows.append(agg)
clusters = pd.concat(cl_rows, ignore_index=True)
clusters["region"] = region_of(clusters.lat)
clusters["wildfire"] = clusters.n_cells >= MIN_CELLS_WF
summary["clusters_total"] = int(len(clusters))
summary["clusters_wildfire"] = int(clusters.wildfire.sum())
summary["share_cells_in_wildfire_clusters"] = float(
    clusters.loc[clusters.wildfire, "n_cells"].sum() / clusters.n_cells.sum())
clusters.to_csv(os.path.join(OUT, "firms_daily_clusters.csv"), index=False)

idx = pd.MultiIndex.from_product([pd.date_range(START, END), REGIONS], names=["date", "region"])
allc = clusters.groupby(["date", "region"]).agg(fire_cells_all=("n_cells", "sum"))
wf = (clusters[clusters.wildfire].groupby(["date", "region"])
      .agg(wf_cells=("n_cells", "sum"), wf_frp=("frp", "sum"), wf_clusters=("n_cells", "size")))
fire = allc.join(wf, how="outer").reindex(idx).fillna(0.0)

# ---------------------------------------------------------------- 2. Weather
st = pd.read_parquet(os.path.join(RAW, "meteostat", "stations.parquet"))
w = pd.read_parquet(os.path.join(RAW, "meteostat", "weather_daily.parquet"))
w["date"] = pd.to_datetime(w["date"])
st = st[(st.region == "CA") & in_california(st.longitude, st.latitude, 0.05)]
good = w.groupby("station")["tmax"].count()
st = st[st.station.isin(good[good >= 600].index)].copy()
st["sregion"] = region_of(st.latitude)
summary["stations_used"] = int(len(st))
summary["stations_per_region"] = st.sregion.value_counts().to_dict()
st[["station", "name", "latitude", "longitude", "elevation", "sregion"]].to_csv(
    os.path.join(OUT, "stations_used.csv"), index=False)

w = w[w.station.isin(st.station) & (w.date >= START) & (w.date <= END)].merge(
    st[["station", "sregion"]], on="station")
for v in ["tmax", "tmin", "tavg", "wspd", "pres"]:
    tr = w[w.date <= TRAIN_END].groupby("station")[v].agg(["mean", "std"])
    w = w.merge(tr.rename(columns={"mean": v + "_mu", "std": v + "_sd"}), left_on="station",
                right_index=True, how="left")
    w[v + "_z"] = (w[v] - w[v + "_mu"]) / w[v + "_sd"]
w["dtr"] = w["tmax"] - w["tmin"]
w["wet"] = (w["prcp"] >= 1.0).astype(float).where(w["prcp"].notna())
wx = (w.groupby(["date", "sregion"])
        .agg(tmax_z=("tmax_z", "mean"), tmin_z=("tmin_z", "mean"), wspd_z=("wspd_z", "mean"),
             pres_z=("pres_z", "mean"), dtr=("dtr", "mean"), prcp=("prcp", "mean"),
             wet_frac=("wet", "mean"), tmax_c=("tmax", "mean"), wspd_kmh=("wspd", "mean"))
        .rename_axis(["date", "region"]))
wx = wx.reindex(idx)
wx = wx.groupby(level="region", group_keys=False).apply(lambda g: g.interpolate(limit=5).ffill().bfill())
summary["weather_missing_after_fill"] = int(wx.isna().sum().sum())

def per_region(df, fn):
    return df.groupby(level="region", group_keys=False).apply(fn)

wx["prcp_7d"] = per_region(wx["prcp"], lambda s: s.rolling(7, min_periods=1).sum())
def dry_streak(s):
    out, c = [], 0
    for v in (s.fillna(0) < 0.2).to_numpy():
        c = c + 1 if v else 0
        out.append(c)
    return pd.Series(out, index=s.index)
wx["dry_streak"] = per_region(wx["wet_frac"], dry_streak)   # days since >=20% of stations got >=1 mm
wx["dpres"] = per_region(wx["pres_z"], lambda s: s.diff().fillna(0.0))

# ---------------------------------------------------------------- 3. CAL FIRE incidents
recs = {}
for f in sorted(glob.glob(os.path.join(RAW, "calfire_snapshots", "*.json"))):
    txt = open(f).read()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        obj = ast.literal_eval(txt)          # scraper writes Python-repr text
    for feat in obj["features"]:
        p = feat["properties"]
        recs[p["UniqueId"]] = p               # later snapshots overwrite earlier ones
inc = pd.DataFrame(recs.values())
summary["calfire_records"] = int(len(inc))
inc["start"] = pd.to_datetime(inc["StartedDateOnly"], errors="coerce")
inc = inc[(inc["Type"].fillna("Wildfire") == "Wildfire") & inc.Latitude.notna()]
inc = inc[in_california(inc.Longitude, inc.Latitude, 0.05)]
inc["region"] = region_of(inc.Latitude)
inc = inc[["UniqueId", "Name", "start", "County", "AcresBurned", "Latitude", "Longitude", "region", "CalFireIncident"]]
inc.to_csv(os.path.join(OUT, "calfire_incidents.csv"), index=False)
CAL_END = pd.Timestamp("2025-06-11")
summary["calfire_wildfires_in_ca"] = int(len(inc))
summary["calfire_wildfires_in_window"] = int(((inc.start >= START) & (inc.start <= CAL_END)).sum())
newinc = (inc[(inc.start >= START) & (inc.start <= END)]
          .groupby(["start", "region"]).agg(cf_new=("UniqueId", "size"),
                                            cf_new_acres=("AcresBurned", "sum"))
          .rename_axis(["date", "region"]))
cf = newinc.reindex(idx).fillna(0.0)
cf.loc[cf.index.get_level_values("date") > CAL_END, :] = np.nan   # scraper gap

# ---------------------------------------------------------------- 4. assemble
ds = fire.join(wx).join(cf).reset_index()
ds["doy"] = ds.date.dt.dayofyear
ds["sin_doy"] = np.sin(2 * np.pi * ds.doy / 365.25)
ds["cos_doy"] = np.cos(2 * np.pi * ds.doy / 365.25)
ds["split"] = np.where(ds.date <= TRAIN_END, "train",
               np.where(ds.date <= pd.Timestamp("2025-02-28"), "val", "test"))
ds.to_csv(os.path.join(OUT, "ca_firewx_daily.csv"), index=False)

summary["n_days"] = int(ds.date.nunique())
summary["rows"] = int(len(ds))
summary["split_days"] = ds.groupby("split").date.nunique().to_dict()
summary["wf_cells_per_region_total"] = ds.groupby("region").wf_cells.sum().to_dict()
summary["wf_active_day_share"] = ds.assign(a=ds.wf_cells > 0).groupby("region").a.mean().round(3).to_dict()
# agreement between satellite-derived activity and reported CAL FIRE ignitions
ov = ds[ds.date <= CAL_END].copy()
ov["wf_next3"] = ov.groupby("region").wf_cells.transform(lambda s: s[::-1].rolling(3, min_periods=1).max()[::-1])
hit = ov[ov.cf_new_acres >= 100]
summary["calfire_100ac_ignitions_in_overlap"] = int(len(hit))
summary["share_100ac_ignitions_with_firms_wf_within_3d"] = float((hit.wf_next3 > 0).mean())
summary["spearman_wfcells_vs_cfacres_weekly"] = float(
    ov.set_index("date").groupby("region")[["wf_cells", "cf_new_acres"]].resample("W").sum()
      .corr(method="spearman").iloc[0, 1])
json.dump(summary, open(os.path.join(OUT, "dataset_summary.json"), "w"), indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
