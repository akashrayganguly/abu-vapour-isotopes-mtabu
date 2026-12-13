# %% [markdown]
# # HYSPLIT moisture-source analysis: Gurushikhar, Mt Abu (Mar–May 2023), revision v2
# 
# What's new compared with v1:
# * **Two sources only: Ocean and Land.** The 2.5° and 1° boxes are dropped because GDAS at 1° can't resolve them.
# * **Objective, automatic choice of k** (2–5, with 2–4 preferred) for any period, by majority vote of four criteria (Section 6). Periods with fewer than `MIN_N_CLUSTER` trajectories are *not clustered*. Their individual trajectories are plotted and labelled instead.
# * **Periods of interest** taken from the manuscript, each with its own figure and a row in the consolidated table.
# * **Every figure carries** cluster number, n, % of trajectories and q-weighted % of q delivered to Abu, plus a footer with the HYSPLIT settings, the k-selection criterion, the uptake/loss rule and the land mask.
# * **Uncertainty:** bootstrap 95 % CI over days (sampling), plus the min–max over alternative attribution choices (method).
# * **Main attribution rule (unchanged from v1):** *every* increase in q goes to the surface the parcel is over (land or ocean), at any height. The boundary-layer variant sits on its own in Section 11 and is kept out of the main tables and figures.
# 
# Run the cells top to bottom. Section 1 holds every setting.
# `pip install global-land-mask` (if it's missing, the code falls back to Natural Earth land polygons).

# %% [markdown]
# ## 1. Configuration

# %%
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["NUMEXPR_NUM_THREADS"] = "1"

import glob, textwrap, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
try:
    from IPython.display import display
except ImportError:
    display = print

# ---------------- paths ----------------
# --- paths -----------------------------------------------------------------
# Inputs are read from, and outputs written to, the repository's data/ folder.
# To use another folder, set the environment variable ABU_DATA_DIR.
import os as _os
def _abu_data_dir():
    if _os.environ.get("ABU_DATA_DIR"):
        return _os.environ["ABU_DATA_DIR"]
    d = _os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd()
    for _ in range(6):
        if _os.path.isfile(_os.path.join(d, ".abu_repo_root")):
            return _os.path.join(d, "data")
        d = _os.path.dirname(d)
    raise FileNotFoundError("Repository root not found: set ABU_DATA_DIR to the data folder.")
BASE_DIR = _abu_data_dir()
TRAJ_DIR  = os.path.join(BASE_DIR, "traj", "traj")
FILE_GLOB = "tdump*"
OUT_DIR   = os.path.join(os.path.dirname(TRAJ_DIR.rstrip("\\/")), "traj_analysis_v2")
FIG_DIR   = os.path.join(OUT_DIR, "figures"); BL_DIR = os.path.join(OUT_DIR, "boundary_layer_supplementary")
for d in (OUT_DIR, FIG_DIR, BL_DIR): os.makedirs(d, exist_ok=True)

# ---------------- site & HYSPLIT description (for figure footers) ----------------
SITE_NAME = "Gurushikhar, Mt Abu"
SITE_LAT, SITE_LON = 24.65, 72.77
MET_LABEL = "GDAS1 (1°×1°, 3-hourly)"      # edit if a different archive was used
YEAR = 2023

# ---------------- trajectories ----------------
N_HOURS = 120
SEASON  = [3, 4, 5]

# ---------------- periods of interest (arrival dates, inclusive; from the manuscript) ----------------
PERIODS = {
    "Mar–May":   ("2023-03-01", "2023-05-31"),
    "March":     ("2023-03-01", "2023-03-31"),
    "April":     ("2023-04-01", "2023-04-30"),
    "May":       ("2023-05-01", "2023-05-31"),
    "8–10 Mar":  ("2023-03-08", "2023-03-10"),   # rain + downdrafts, isotopic depletion
    "11–18 Mar": ("2023-03-11", "2023-03-18"),   # dry spell, enrichment
    "19–20 Mar": ("2023-03-19", "2023-03-20"),   # consecutive rain
    "23–28 Mar": ("2023-03-23", "2023-03-28"),   # Fig. S8
    "23–25 Mar": ("2023-03-23", "2023-03-25"),   # rain-vapour equilibration
    "26–28 Mar": ("2023-03-26", "2023-03-28"),   # no rain, low wind/RH
    "1–10 Apr":  ("2023-04-01", "2023-04-10"),
    "11–17 Apr": ("2023-04-11", "2023-04-17"),
    "24–28 Apr": ("2023-04-24", "2023-04-28"),   # Fig. S13
    "8–10 May":  ("2023-05-08", "2023-05-10"),   # baseline shift, q drop
    "1–15 May":  ("2023-05-01", "2023-05-15"),
    "16–31 May": ("2023-05-16", "2023-05-31"),   # 'after 15 May' increased marine contribution
}
# rainy days at the site (Table S2 of the supplement)
RAIN_DAYS = {3: [5, 6, 7, 8, 9, 19, 20, 23, 25, 30, 31], 4: [1, 29], 5: [1, 3, 4, 27, 29, 31]}

# ---------------- clustering ----------------
CLUSTER_STEP_H = 12            # lat/lon/h_MSL every 12 h -> 33 features (as in the original submission)
PCA_VAR        = 0.95
K_MIN, K_MAX, K_PREF_MAX = 2, 5, 4
MIN_N_CLUSTER  = 10            # below this, a period is not clustered (individual trajectories are shown)
KMEANS_KW      = dict(init="k-means++", n_init=1000, max_iter=1000, random_state=0)

# ---------------- attribution ----------------
ATTR_DEFAULT = dict(initial_mode="surface", bl_filter=False, bl_factor=1.0, dq_min=0.0)
METHOD_VARIANTS = {            # used for the 'method range' column (all WITHOUT boundary-layer filter)
    "default":            {},
    "dq_min 0.05 g/kg/h": dict(dq_min=0.05),
    "dq_min 0.10 g/kg/h": dict(dq_min=0.10),
    "initial q separate": dict(initial_mode="separate"),
}
N_BOOT, MIN_N_BOOT = 2000, 5   # bootstrap CI only when n_days >= MIN_N_BOOT, otherwise the day range is given

# ---------------- plotting ----------------
PC = ccrs.PlateCarree()
Q_CMAP = mpl.colormaps["RdYlBu"]                       # red = dry -> blue = moist
LAND_FC, OCEAN_FC, COAST_C = "#dcdcdc", "#ffffff", "0.35"
CL_COLORS = ["#7b2cbf", "#1b998b", "#ff7f11", "#2d3047", "#e84855"]
plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.dpi": 110, "savefig.dpi": 300})

# %% [markdown]
# ## 2. Read tdump files and compute specific humidity
# 
# q (g kg⁻¹) = 0.622·e/(P − 0.378·e), with e = RH/100 · 6.112·exp(17.67·Tc/(Tc+243.5)) (Bolton 1980). If a file has `SPCHUMID`, that value is used.
# The tdump height column is AGL. MSL height = AGL + TERR_MSL.

# %%
BASE_COLS = ["traj", "grid", "yr", "mon", "day", "hr", "minute", "fhour", "age", "lat", "lon", "h_agl"]
RENAME = {"PRESSURE": "P", "THETA": "theta", "AIR_TEMP": "T", "RAINFALL": "rain", "MIXDEPTH": "mixdepth",
          "RELHUMID": "RH", "SPCHUMID": "q_file", "TERR_MSL": "terr", "SUN_FLUX": "sun", "H2OMIXRA": "mixr"}

def specific_humidity(P_hpa, T_k, RH_pct):
    Tc = np.asarray(T_k, float) - 273.15
    e = np.clip(np.asarray(RH_pct, float), 0, None) / 100.0 * 6.112 * np.exp(17.67 * Tc / (Tc + 243.5))
    return 1000.0 * 0.622 * e / (np.asarray(P_hpa, float) - 0.378 * e)

def read_tdump(path):
    with open(path) as f:
        lines = f.read().splitlines()
    i = 0
    n_grid = int(lines[i].split()[0]); i += 1
    met = [lines[i + k].split()[0] for k in range(n_grid)]; i += n_grid
    hdr = lines[i].split(); n_traj = int(hdr[0]); direction = hdr[1]; vmotion = hdr[2] if len(hdr) > 2 else ""; i += 1
    starts = []
    for k in range(n_traj):
        p = lines[i + k].split(); starts.append(dict(start_lat=float(p[4]), start_lon=float(p[5]), start_h=float(p[6])))
    i += n_traj
    p = lines[i].split(); n_var = int(p[0]); var_names = p[1:1 + n_var]; i += 1
    cols = BASE_COLS + [RENAME.get(v, v.lower()) for v in var_names]
    rows = [l.split() for l in lines[i:] if l.strip()]
    if any(len(r) != len(cols) for r in rows):
        raise ValueError(f"{os.path.basename(path)}: rows without {len(cols)} columns (merged fixed-width fields?)")
    d = pd.DataFrame(np.array(rows, float), columns=cols)
    for c in ["traj", "yr", "mon", "day", "hr", "minute"]: d[c] = d[c].astype(int)
    d["time"] = pd.to_datetime(dict(year=np.where(d.yr < 50, 2000 + d.yr, 1900 + d.yr), month=d.mon, day=d.day,
                                    hour=d.hr, minute=d.minute))
    header = dict(file=os.path.basename(path), met=",".join(met), direction=direction, vmotion=vmotion,
                  variables=" ".join(var_names))
    return [(g.reset_index(drop=True), {**header, **starts[t - 1]}) for t, g in d.groupby("traj")]

def prepare(g):
    g = g.copy()
    if not {"P", "T", "RH"}.issubset(g.columns):
        raise ValueError("tdump lacks PRESSURE / AIR_TEMP / RELHUMID output")
    g["q_rh"] = specific_humidity(g.P, g["T"], g.RH)
    g["q"] = g["q_file"] if "q_file" in g.columns else g["q_rh"]
    g["h_msl"] = g.h_agl + (g.terr if "terr" in g.columns else 0.0)
    return g.sort_values("age").reset_index(drop=True)          # oldest (-120 h) first

def load_all(traj_dir=TRAJ_DIR, pattern=FILE_GLOB):
    files = sorted(f for f in glob.glob(os.path.join(traj_dir, pattern))
                   if os.path.isfile(f) and not f.lower().endswith((".xlsx", ".csv", ".png", ".pdf")))
    TRAJ, meta = {}, []
    for f in files:
        try:
            parsed = read_tdump(f)
        except Exception as e:
            print(f"  ! skipped {os.path.basename(f)}: {e}"); continue
        for g, h in parsed:
            g = prepare(g)
            arrival = g.loc[g.age == 0, "time"].iloc[0] if (g.age == 0).any() else g.time.iloc[-1]
            tid = f"{arrival:%Y%m%d_%H}"
            while tid in TRAJ: tid += "b"
            g["tid"] = tid; TRAJ[tid] = g
            meta.append(dict(tid=tid, arrival=arrival, date=arrival.normalize(), month=arrival.month,
                             n_points=len(g), complete=(len(g) == N_HOURS + 1) and (g.age.min() == -N_HOURS),
                             q_arr=g.q.iloc[-1], h_arr_agl=g.h_agl.iloc[-1], h_arr_msl=g.h_msl.iloc[-1],
                             rain_day=arrival.day in RAIN_DAYS.get(arrival.month, []), **h))
    return TRAJ, pd.DataFrame(meta).sort_values("arrival").reset_index(drop=True)

TRAJ, META = load_all()
print(f"files read: {META.file.nunique()} | trajectories: {len(META)} | complete (121 pts): {META.complete.sum()}")
if (~META.complete).any():
    print("incomplete (excluded):"); print(META.loc[~META.complete, ["tid", "file", "n_points"]].to_string(index=False))
missing = pd.date_range(f"{YEAR}-03-01", f"{YEAR}-05-31").difference(META.date)
print("missing days:", [d.strftime("%d-%b") for d in missing])
print(f"arrival hour(s) UTC: {sorted(META.arrival.dt.hour.unique())} | start height(s): {sorted(META.start_h.unique())} m "
      f"| arrival AGL above model terrain: {META.h_arr_agl.min():.0f}–{META.h_arr_agl.max():.0f} m")
print(f"met files: {sorted(set(m for s in META.met for m in s.split(',')))} | vertical motion: {list(META.vmotion.unique())}")

# %% [markdown]
# ## 3. Land–ocean mask and HYSPLIT settings text
# 
# One mask decides land vs ocean at every step. With the GLOBE ~1 km mask, the Rann of Kutch counts as land and the Gulf of Kutch, Gulf of Khambhat and Persian Gulf count as ocean.

# %%
try:
    from global_land_mask import globe
    def is_land(lat, lon):
        return globe.is_land(np.clip(np.asarray(lat, float), -89.99, 89.99), ((np.asarray(lon, float) + 180) % 360) - 180)
    MASK_SOURCE = "GLOBE 1-km land mask (global-land-mask)"
except ImportError:
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union
    from shapely import contains_xy, prepare as _prep
    _LAND = unary_union(list(shpreader.Reader(shpreader.natural_earth("10m", "physical", "land")).geometries())); _prep(_LAND)
    def is_land(lat, lon): return contains_xy(_LAND, np.asarray(lon, float), np.asarray(lat, float))
    MASK_SOURCE = "Natural Earth 10-m land polygons"

for tid, g in TRAJ.items():
    g["cat"] = np.where(is_land(g.lat.values, g.lon.values), "land", "ocean")
    mlat = 0.5 * (g.lat.values[1:] + g.lat.values[:-1]); mlon = 0.5 * (g.lon.values[1:] + g.lon.values[:-1])
    g["cat_step"] = np.r_[[""], np.where(is_land(mlat, mlon), "land", "ocean")]   # class of step (t-1 -> t), at its midpoint

C = META[META.complete]
HYSPLIT_TXT = (f"HYSPLIT {N_HOURS}-h back trajectories, {MET_LABEL}, vertical motion: {C.vmotion.iloc[0].lower()}; "
               f"one trajectory per day arriving {C.arrival.dt.hour.iloc[0]:02d} UTC at {C.start_h.iloc[0]:.0f} m MSL "
               f"({SITE_LAT}°N, {SITE_LON}°E); endpoints output hourly (121 per trajectory).")
UPTAKE_TXT = ("Moisture attribution: every hourly increase in q is credited to the surface below the step midpoint "
              f"(land/ocean from {MASK_SOURCE}); decreases remove moisture proportionally from all sources; "
              "q at −120 h is credited to the surface below it.")
print(HYSPLIT_TXT); print(UPTAKE_TXT)
for name, (la, lo) in {"Mt Abu": (24.65, 72.77), "Arabian Sea": (20, 65), "Gulf of Kutch": (22.6, 69.8),
                       "Great Rann": (23.9, 70.5), "Gulf of Khambhat": (21.8, 72.4), "Persian Gulf": (27, 51)}.items():
    print(f"  {name:17s} -> {'land' if is_land(la, lo) else 'ocean'}")

# %% [markdown]
# ## 4. Moisture attribution (main rule) and uncertainty
# 
# The bookkeeping runs hourly from −120 h to arrival:
# * **Start:** q₀ is credited to the surface below the first point.
# * **Uptake** (Δq > 0): credited to the surface under the step, whatever the parcel's height.
# * **Loss** (Δq < 0): every source is scaled by q(t)/q(t−1).
# 
# The components add up exactly to q at Abu.
# 
# Two averages are reported for any set of days:
# * **(i) simple:** the mean of the daily fractions.
# * **(ii) amount-weighted:** Σ q_src / Σ q_Abu, i.e. each day weighted by q at Abu.
# 
# Uncertainty comes in two parts:
# * **Sampling:** a 95 % bootstrap CI over days when n ≥ 5. For shorter periods the min–max across days is given instead.
# * **Method:** the min–max of the (ii) ocean share across the attribution variants in `METHOD_VARIANTS`.

# %%
CATS = ["ocean", "land", "initial", "above_bl"]

def attribute_moisture(g, initial_mode="surface", bl_filter=False, bl_factor=1.0, dq_min=0.0, return_series=False):
    q = g.q.values.astype(float); n = len(q)
    comp = dict.fromkeys(CATS, 0.0)
    comp["initial" if initial_mode == "separate" else g.cat.iloc[0]] = q[0]
    h = g.h_agl.values; mdp = g.mixdepth.values if "mixdepth" in g else np.full(n, np.inf)
    series = np.zeros((n, len(CATS))); series[0] = [comp[c] for c in CATS]
    for t in range(1, n):
        dq = q[t] - q[t - 1]; tot = sum(comp.values())
        if dq < 0 or abs(dq) <= dq_min:
            s = q[t] / tot if tot > 0 else 0.0
            for c in comp: comp[c] *= s
            if tot <= 0 and q[t] > 0: comp[g.cat_step.iloc[t]] = q[t]
        else:
            c = g.cat_step.iloc[t]
            if bl_filter and 0.5 * (h[t] + h[t - 1]) > bl_factor * 0.5 * (mdp[t] + mdp[t - 1]):
                c = "above_bl"
            comp[c] += q[t] - tot
        series[t] = [comp[c] for c in CATS]
    assert abs(sum(comp.values()) - q[-1]) < 1e-6
    out = {"q_start": q[0], "q_arr": q[-1], "frac_hours_in_bl": float(np.mean(h <= mdp)),
           **{f"q_{c}": comp[c] for c in CATS}}
    return (out, pd.DataFrame(series, columns=CATS, index=g.age.values)) if return_series else out

def attribute_all(**kw):
    p = {**ATTR_DEFAULT, **kw}
    return pd.DataFrame([{"tid": m.tid, "date": m.date, "month": m.month, **attribute_moisture(TRAJ[m.tid], **p)}
                         for _, m in META[META.complete].iterrows()])

ATT = attribute_all()
ATT_VAR = {name: attribute_all(**kw) for name, kw in METHOD_VARIANTS.items()}

def in_period(df, period):
    a, b = PERIODS[period] if isinstance(period, str) else period
    return df[(df.date >= pd.Timestamp(a)) & (df.date <= pd.Timestamp(b))]

def shares(att, n_boot=N_BOOT, seed=0, srcs=("ocean", "land")):
    """Simple (i) and amount-weighted (ii) % per source, with uncertainty."""
    d = att.groupby("date")[[f"q_{s}" for s in CATS] + ["q_arr"]].mean()      # one value per day
    n = len(d); out = {"n_days": n, "mean q at Abu (g/kg)": d.q_arr.mean() if n else np.nan}
    if n == 0: return out
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n)) if (n >= MIN_N_BOOT and n_boot > 0) else None
    for s in srcs:
        f = (d[f"q_{s}"] / d.q_arr).values; qs = d[f"q_{s}"].values; qa = d.q_arr.values
        out[f"{s} % (i)"] = 100 * f.mean(); out[f"{s} % (ii)"] = 100 * qs.sum() / qa.sum()
        if idx is not None:
            bi = 100 * f[idx].mean(1); bw = 100 * qs[idx].sum(1) / qa[idx].sum(1)
            out[f"{s} (i) unc."] = f"{np.percentile(bi, 2.5):.1f}–{np.percentile(bi, 97.5):.1f}"
            out[f"{s} (ii) unc."] = f"{np.percentile(bw, 2.5):.1f}–{np.percentile(bw, 97.5):.1f}"
            out[f"{s} (ii) ±"] = (np.percentile(bw, 97.5) - np.percentile(bw, 2.5)) / 2
        else:
            out[f"{s} (i) unc."] = out[f"{s} (ii) unc."] = f"{100*f.min():.1f}–{100*f.max():.1f}"
            out[f"{s} (ii) ±"] = np.nan
    out["uncertainty type"] = "bootstrap 95% CI" if idx is not None else f"day range (n<{MIN_N_BOOT})"
    return out

def method_range(period, src="ocean"):
    v = [shares(in_period(a, period), n_boot=0, srcs=(src,)).get(f"{src} % (ii)", np.nan) for a in ATT_VAR.values()]
    return f"{np.nanmin(v):.1f}–{np.nanmax(v):.1f}"

def share_label(att):
    s = shares(att)
    pm = f" ± {s['ocean (ii) ±']:.0f}" if np.isfinite(s.get("ocean (ii) ±", np.nan)) else ""
    return f"Ocean {s['ocean % (ii)']:.0f}%{pm}, Land {s['land % (ii)']:.0f}%{pm}"
print("Mar–May:", share_label(ATT))

# %% [markdown]
# ## 5. Plot helpers (red→blue q colour scale, annotations, settings footer)

# %%
Q_NORM = Normalize(0, np.ceil(np.nanpercentile(pd.concat([TRAJ[t].q for t in C.tid]), 99)))

def _base_map(ax, extent):
    ax.set_extent(extent, crs=PC)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=OCEAN_FC, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND_FC, zorder=0)
    ax.coastlines("50m", lw=0.6, color=COAST_C, zorder=1)
    gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.5", alpha=0.6, ls="--")
    gl.top_labels = gl.right_labels = False; gl.xlabel_style = gl.ylabel_style = {"size": 8}
    ax.plot(SITE_LON, SITE_LAT, marker="*", ms=16, mfc="gold", mec="k", mew=0.8, transform=PC, zorder=9)

def _qline(ax, lon, lat, q, lw=2.0, alpha=1.0, z=4, edge=0.8):
    ax.plot(lon, lat, color="0.15", lw=lw + edge, alpha=alpha, transform=PC, zorder=z - 0.1, solid_capstyle="round")
    pts = np.column_stack([lon, lat]).reshape(-1, 1, 2); seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(seg, cmap=Q_CMAP, norm=Q_NORM, lw=lw, alpha=alpha, transform=PC, zorder=z, capstyle="round")
    lc.set_array(0.5 * (np.asarray(q)[:-1] + np.asarray(q)[1:])); ax.add_collection(lc)
    return lc

def _extent(tids, pad=2.0, top=0.0):
    a = pd.concat([TRAJ[t] for t in tids])
    return [a.lon.min() - pad, max(a.lon.max(), SITE_LON) + pad, a.lat.min() - pad, max(a.lat.max(), SITE_LAT) + pad + top]

def _footer(fig, extra, y=0.0):
    txt = "\n".join(textwrap.wrap(HYSPLIT_TXT + " " + UPTAKE_TXT + " " + extra, 175))
    fig.text(0.02, y, txt, fontsize=7, color="0.25", va="top", ha="left")

def _label(ax, lon, lat, text, color):
    ax.text(lon, lat, text, transform=PC, fontsize=8.5, fontweight="bold", color=color, ha="center", va="bottom",
            zorder=10, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=1.2, alpha=0.92))

def _period_title(period):
    a, b = PERIODS[period]; a, b = pd.Timestamp(a), pd.Timestamp(b)
    return a.strftime("%d %b %Y") if a == b else f"{a:%d %b} – {b:%d %b %Y}"

def _safe(name): return name.replace("–", "-").replace(" ", "_")

# %% [markdown]
# ## 6. Objective choice of k (2–5)
# 
# For each k = 2…5 (capped at n/3) k-means is run on the same features as in the original submission (PCA if n > 33, otherwise standardised features). Four criteria then vote:
# 
# | criterion | best k |
# |---|---|
# | Silhouette (Rousseeuw 1987) | max |
# | Calinski–Harabasz (1974) | max |
# | Davies–Bouldin (1979) | min |
# | Elbow knee (Kneedle, Satopää et al. 2011), on SSE for k = 1…5 | knee |
# 
# **Decision rule:** the k with most votes wins, and ties go to the smaller k. k = 5 is accepted only with at least 3 of 4 votes. Otherwise the best k in 2–4 by silhouette is used. This makes k objective and reproducible, and it's printed on every figure. A mean silhouette < 0.25 is flagged as *weak cluster structure*, which is worth stating honestly in the text.

# %%
def build_features(tids, step_h=CLUSTER_STEP_H):
    hrs = np.arange(0, N_HOURS + 1, step_h); X = []
    for t in tids:
        g = TRAJ[t].set_index("age")
        X.append(np.ravel([[g.at[-h, "lat"], g.at[-h, "lon"], g.at[-h, "h_msl"]] for h in hrs]))
    return np.array(X)

def reduce_features(X):
    Xs = StandardScaler().fit_transform(X)
    if X.shape[0] <= X.shape[1]:
        return Xs, f"no PCA (n={X.shape[0]} ≤ {X.shape[1]} features)"
    pca = PCA().fit(Xs); cum = np.cumsum(pca.explained_variance_ratio_)
    n_pc = int(np.searchsorted(cum, PCA_VAR) + 1)
    return pca.transform(Xs)[:, :n_pc], f"PCA, {n_pc} PCs ({100*cum[n_pc-1]:.0f}% var.)"

def knee(ks, sse):
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0]); y = (sse[0] - np.array(sse)) / (sse[0] - sse[-1])
    return ks[int(np.argmax(y - x))]

def choose_k(Z):
    n = len(Z); kmax = max(K_MIN, min(K_MAX, n // 3)); ks = list(range(K_MIN, kmax + 1))
    fits = {k: KMeans(n_clusters=k, **KMEANS_KW).fit(Z) for k in ks}
    tab = pd.DataFrame({"k": ks, "SSE": [fits[k].inertia_ for k in ks],
                        "silhouette": [silhouette_score(Z, fits[k].labels_) for k in ks],
                        "calinski_harabasz": [calinski_harabasz_score(Z, fits[k].labels_) for k in ks],
                        "davies_bouldin": [davies_bouldin_score(Z, fits[k].labels_) for k in ks]}).set_index("k")
    sse1 = ((Z - Z.mean(0)) ** 2).sum()
    k_knee = knee([1] + ks, [sse1] + list(tab.SSE)); k_knee = max(k_knee, K_MIN)
    votes = {"silhouette": tab.silhouette.idxmax(), "Calinski–Harabasz": tab.calinski_harabasz.idxmax(),
             "Davies–Bouldin": tab.davies_bouldin.idxmin(), "elbow knee": k_knee}
    cnt = Counter(votes.values()); top = max(cnt.values())
    k = min(kk for kk, c in cnt.items() if c == top)
    if k > K_PREF_MAX and cnt[k] < 3:
        k = tab.loc[[kk for kk in ks if kk <= K_PREF_MAX], "silhouette"].idxmax()
    tab["votes"] = [", ".join(c for c, v in votes.items() if v == kk) for kk in ks]
    return int(k), tab, votes, fits[int(k)].labels_

def plot_k_diagnostics(tab, k, title, fname):
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.8))
    for ax, col, best in zip(axs, ["SSE", "silhouette", "calinski_harabasz", "davies_bouldin"],
                             ["knee", "max", "max", "min"]):
        ax.plot(tab.index, tab[col], "o-", color="#2d3047"); ax.axvline(k, color="#e84855", ls="--", lw=1)
        ax.set_title(f"{col.replace('_', '–')} ({best})", fontsize=9); ax.set_xlabel("k"); ax.grid(alpha=0.3)
        ax.set_xticks(tab.index)
    fig.suptitle(f"{title}: selected k = {k} (dashed)", fontsize=10, fontweight="bold", y=1.04)
    plt.tight_layout(); fig.savefig(os.path.join(FIG_DIR, fname), bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 7. Figure for any period: clusters (n ≥ MIN_N_CLUSTER) or individual trajectories
# 
# `plot_period("Mar–May")`, `plot_period("23–28 Mar")`, or any key from `PERIODS`. To add a custom period, put it in `PERIODS` first.
# * **Clustered:** thin member trajectories in cluster colours, and the mean trajectory per cluster coloured by q. Each cluster gets a label box with **C#, n (% of trajectories), % of q delivered to Abu (amount-weighted)**, and its Ocean/Land share with ± bootstrap half-width.
# * **Not clustered:** every trajectory coloured by q, with a label at its origin giving the date, q at Abu and Ocean/Land %. Panels on the right show q and height along the path.

# %%
RESULTS = {}

def plot_period(period, k=None, save=True):
    a, b = PERIODS[period]
    sel = C[(C.date >= pd.Timestamp(a)) & (C.date <= pd.Timestamp(b))]
    tids = sel.tid.tolist(); att = ATT[ATT.tid.isin(tids)]
    if not tids:
        print(f"{period}: no trajectories"); return
    tot = shares(att)
    head = (f"{period} ({_period_title(period)}), n = {len(tids)} days  |  Ocean {tot['ocean % (ii)']:.0f}% "
            f"[{tot['ocean (ii) unc.']}], Land {tot['land % (ii)']:.0f}% [{tot['land (ii) unc.']}] (amount-weighted, {tot['uncertainty type']})")
    if len(tids) >= MIN_N_CLUSTER:
        Z, how = reduce_features(build_features(tids))
        k_sel, tab, votes, lab = choose_k(Z)
        if k is not None and k != k_sel:
            lab = KMeans(n_clusters=k, **KMEANS_KW).fit(Z).labels_; crit = f"k = {k} set manually (objective choice was {k_sel})"
        else:
            k = k_sel; crit = f"k = {k} by majority vote of silhouette, Calinski–Harabasz, Davies–Bouldin and elbow knee over k = {K_MIN}–{tab.index.max()}"
        sil = silhouette_score(Z, lab)
        crit += f" (k-means on {how}; mean silhouette {sil:.2f}{', weak structure' if sil < 0.25 else ''})."
        print(f"{period}: n={len(tids)}, {how}, votes {votes} -> k={k}"); display(tab.round(3))
        plot_k_diagnostics(tab, k, f"Cluster-number criteria, {period}", f"kselect_{_safe(period)}.png")
        order = pd.Series(lab).value_counts().index; lab = np.array([list(order).index(l) + 1 for l in lab])
        cl = sel[["tid", "date", "q_arr"]].copy(); cl["cluster"] = lab
        rows = []
        fig = plt.figure(figsize=(12, 9)); ax = fig.add_axes([0.04, 0.22, 0.92, 0.70], projection=PC)
        _base_map(ax, _extent(tids, top=2.5))
        for c in range(1, k + 1):
            col = CL_COLORS[c - 1]
            for t in cl[cl.cluster == c].tid:
                g = TRAJ[t]; ax.plot(g.lon, g.lat, color=col, lw=0.6, alpha=0.35, transform=PC, zorder=2)
        for c in range(1, k + 1):
            col = CL_COLORS[c - 1]; mem = cl[cl.cluster == c]
            m = pd.concat([TRAJ[t][["age", "lat", "lon", "h_msl", "q"]] for t in mem.tid]).groupby("age").mean()
            lc = _qline(ax, m.lon.values, m.lat.values, m.q.values, lw=4.5, z=5, edge=2.2)
            d24 = m[m.index % 24 == 0]
            ax.scatter(d24.lon, d24.lat, s=22, c="w", edgecolors="k", lw=0.8, transform=PC, zorder=6)
            s = shares(att[att.tid.isin(mem.tid)])
            pct_n = 100 * len(mem) / len(cl); pct_q = 100 * mem.q_arr.sum() / cl.q_arr.sum()
            pm = f"±{s['ocean (ii) ±']:.0f}" if np.isfinite(s.get("ocean (ii) ±", np.nan)) else ""
            o = m.loc[-N_HOURS]
            _label(ax, o.lon, o.lat + 0.6, f"C{c}: n = {len(mem)} ({pct_n:.0f}%)\nq to Abu: {pct_q:.0f}%\n"
                                            f"Ocean {s['ocean % (ii)']:.0f}{pm}% | Land {s['land % (ii)']:.0f}{pm}%", col)
            rows.append({"period": period, "cluster": f"C{c}", "n_traj": len(mem), "% trajectories": pct_n,
                         "% q to Abu (amount-weighted)": pct_q, "mean q at Abu": mem.q_arr.mean(), **s})
        cb = fig.colorbar(lc, cax=fig.add_axes([0.30, 0.165, 0.40, 0.018]), orientation="horizontal", extend="max")
        cb.set_label("Specific humidity along mean trajectory, q (g kg$^{-1}$)")
        ax.set_title(f"Mean back trajectories per cluster → {SITE_NAME}\n{head}", fontsize=10)
        _footer(fig, "Clustering: features = lat, lon, MSL height every 12 h, standardised; " + crit +
                " Dots every 24 h. Label: % q to Abu = Σq at Abu in cluster / Σq at Abu (amount-weighted); ± = half-width of bootstrap 95% CI.",
                y=0.095)
        RESULTS[period] = dict(kind="clusters", k=k, k_table=tab, members=cl, table=pd.DataFrame(rows))
    else:
        fig = plt.figure(figsize=(14, 7.2))
        ax = fig.add_axes([0.03, 0.22, 0.58, 0.68], projection=PC); _base_map(ax, _extent(tids, top=1.0))
        a1 = fig.add_axes([0.68, 0.50, 0.30, 0.26]); a2 = fig.add_axes([0.68, 0.22, 0.30, 0.24], sharex=a1)
        rows = []
        for j, t in enumerate(tids):
            g = TRAJ[t]; r = att[att.tid == t].iloc[0]
            lc = _qline(ax, g.lon.values, g.lat.values, g.q.values, lw=2.2, z=5 + j * 0.01, edge=1.0)
            d24 = g[g.age % 24 == 0]; ax.scatter(d24.lon, d24.lat, s=10, c="k", transform=PC, zorder=7)
            fo = 100 * r.q_ocean / r.q_arr
            col = mpl.colormaps["tab10"](j % 10)
            ax.text(g.lon.iloc[0], g.lat.iloc[0], f"{j + 1}", transform=PC, fontsize=8, fontweight="bold", color="w",
                    ha="center", va="center", zorder=10, bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="k", lw=0.8))
            a1.plot(g.age, g.q, color=col, lw=1.3,
                    label=f"{j + 1}: {r.date:%d %b} | q {r.q_arr:.1f} g/kg | Ocean {fo:.0f}% Land {100 - fo:.0f}%")
            a2.plot(g.age, g.h_agl, color=col, lw=1.3)
            rows.append({"period": period, "date": r.date, "q at Abu": r.q_arr, "ocean %": fo, "land %": 100 - fo})
        a1.set_ylabel("q (g kg$^{-1}$)"); a1.grid(alpha=0.3)
        a1.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False,
                  title="origin no.: arrival date | q at Abu | source share", title_fontsize=7.5)
        a2.set_ylabel("height AGL (m)"); a2.set_xlabel("hours before arrival"); a2.grid(alpha=0.3)
        a1.set_xlim(-N_HOURS, 0); plt.setp(a1.get_xticklabels(), visible=False)
        
        cb = fig.colorbar(lc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.06, extend="max")
        cb.set_label("Specific humidity, q (g kg$^{-1}$)")
        ax.set_title(f"Individual back trajectories → {SITE_NAME}\n{head}", fontsize=10)
        _footer(fig, f"Not clustered: n = {len(tids)} < {MIN_N_CLUSTER} trajectories (too few for objective clustering). "
                "Numbered circles mark each trajectory origin (−120 h). Dots every 24 h.", y=0.10)
        RESULTS[period] = dict(kind="individual", table=pd.DataFrame(rows))
    if save:
        fig.savefig(os.path.join(FIG_DIR, f"traj_{_safe(period)}.png"), bbox_inches="tight")
    plt.show()
    display(RESULTS[period]["table"].round(1))

# %% [markdown]
# ## 8. Figures: Mar–May (Fig. S5), months, and every period of interest (incl. Fig. S8 = 23–28 Mar, Fig. S13 = 24–28 Apr)

# %%
for p in PERIODS:
    plot_period(p)

# %% [markdown]
# ## 9. Tables
# 
# * **Table S3 (daily):** ocean/land contribution for each arrival day, with q at Abu, rain-day flag and Mar–May cluster.
# * **Consolidated table:** Mar–May, each month and every period, with both averages, uncertainty and method range.

# %%
# ---- Table S3: daily ----
mm = RESULTS.get("Mar–May", {}).get("members")
TABLE_S3 = ATT.merge(C[["tid", "arrival", "rain_day"]], on="tid")
TABLE_S3["ocean %"] = 100 * TABLE_S3.q_ocean / TABLE_S3.q_arr
TABLE_S3["land %"] = 100 * TABLE_S3.q_land / TABLE_S3.q_arr
if mm is not None:
    TABLE_S3 = TABLE_S3.merge(mm[["tid", "cluster"]].rename(columns={"cluster": "Mar–May cluster"}), on="tid", how="left")
TABLE_S3 = TABLE_S3.rename(columns={"q_arr": "q at Abu (g/kg)", "q_ocean": "ocean q (g/kg)", "q_land": "land q (g/kg)"})
cols = ["arrival", "q at Abu (g/kg)", "ocean q (g/kg)", "land q (g/kg)", "ocean %", "land %", "rain_day"] + \
       (["Mar–May cluster"] if mm is not None else [])
TABLE_S3 = TABLE_S3[cols]
display(TABLE_S3.round(2))

# ---- consolidated period table ----
rows = []
for p, (a, b) in PERIODS.items():
    s = shares(in_period(ATT, p))
    rows.append({"period": p, "dates": _period_title(p), "n days": s["n_days"],
                 "mean q at Abu (g/kg)": s["mean q at Abu (g/kg)"],
                 "Ocean % (i) simple": s.get("ocean % (i)"), "Ocean (i) unc.": s.get("ocean (i) unc."),
                 "Land % (i) simple": s.get("land % (i)"), "Land (i) unc.": s.get("land (i) unc."),
                 "Ocean % (ii) q-weighted": s.get("ocean % (ii)"), "Ocean (ii) unc.": s.get("ocean (ii) unc."),
                 "Land % (ii) q-weighted": s.get("land % (ii)"), "Land (ii) unc.": s.get("land (ii) unc."),
                 "uncertainty type": s.get("uncertainty type"),
                 "Ocean (ii) method range": method_range(p)})
PERIOD_TABLE = pd.DataFrame(rows).set_index("period")
T_SIMPLE = PERIOD_TABLE[["dates", "n days", "mean q at Abu (g/kg)", "Ocean % (i) simple", "Ocean (i) unc.",
                         "Land % (i) simple", "Land (i) unc.", "uncertainty type"]]
T_WEIGHTED = PERIOD_TABLE[["dates", "n days", "mean q at Abu (g/kg)", "Ocean % (ii) q-weighted", "Ocean (ii) unc.",
                           "Land % (ii) q-weighted", "Land (ii) unc.", "uncertainty type", "Ocean (ii) method range"]]
print("(i) Simple average of daily fractions"); display(T_SIMPLE.round(1))
print("(ii) Amount-weighted (by q at Abu)");   display(T_WEIGHTED.round(1))

# ---- method sensitivity (Mar–May, no BL filter) ----
SENS = pd.DataFrame({name: shares(a, n_boot=0) for name, a in ATT_VAR.items()}).T[
    ["ocean % (i)", "land % (i)", "ocean % (ii)", "land % (ii)"]].astype(float)
print("Method sensitivity, Mar–May"); display(SENS.round(1))

# %% [markdown]
# ## 10. Daily ocean/land contribution, Mar–May (new supplementary figure)

# %%
def plot_daily():
    d = TABLE_S3.sort_values("arrival"); x = d.arrival.dt.normalize()
    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.bar(x, d["ocean %"], width=0.85, color="#2c7bb6", label="Ocean")
    ax.bar(x, d["land %"], width=0.85, bottom=d["ocean %"], color="#d7a26a", label="Land")
    for j, p in enumerate([p for p in PERIODS if p not in ("Mar–May", "March", "April", "May", "23–28 Mar", "1–15 May")]):
        a, b = map(pd.Timestamp, PERIODS[p])
        ax.axvspan(a - pd.Timedelta(hours=12), b + pd.Timedelta(hours=12), color="k", alpha=0.06)
        ax.text(a + (b - a) / 2, 102 + 5 * (j % 2), p, ha="center", fontsize=7)
    ax.scatter(x[d.rain_day], np.full(d.rain_day.sum(), -4), marker="^", color="#1a9641", s=18, label="rain day", clip_on=False, zorder=5)
    ax.tick_params(axis="x", pad=11)
    ax.set_ylim(0, 100); ax.set_ylabel("contribution to q at Abu (%)")
    a2 = ax.twinx(); a2.plot(x, d["q at Abu (g/kg)"], color="k", lw=1.4, marker="o", ms=2.5, label="q at Abu")
    a2.set_ylabel("q at Abu (g kg$^{-1}$)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.06, 1), fontsize=8)
    s = shares(ATT)
    ax.set_title(f"Daily marine vs terrestrial contribution to vapour at {SITE_NAME}, Mar–May {YEAR}  |  "
                 f"amount-weighted: Ocean {s['ocean % (ii)']:.0f}% [{s['ocean (ii) unc.']}], "
                 f"Land {s['land % (ii)']:.0f}% [{s['land (ii) unc.']}]", fontsize=10, pad=24)
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b")); ax.margins(x=0.005)
    _footer(fig, "Shaded: periods of interest. 95% CI from bootstrap over days.", y=-0.04)
    fig.savefig(os.path.join(FIG_DIR, "daily_ocean_land.png"), bbox_inches="tight"); plt.show()
plot_daily()

# %% [markdown]
# ## 11. Boundary-layer variant (separate supplementary material, *not* part of the main results)
# 
# Here an uptake counts as surface uptake only when the parcel is inside the mixed layer (mean h_AGL ≤ `bl_factor` × HYSPLIT mixing depth over the step). Anything else goes to **above-BL** (moisture gained by free-tropospheric mixing or convection, or from reanalysis interpolation). The run uses factors 1.0 and 1.5. Outputs go to `boundary_layer_supplementary/` and are kept out of the main tables.

# %%
BL_RUNS = {f: attribute_all(bl_filter=True, bl_factor=f) for f in (1.0, 1.5)}
rows = []
for f, a in BL_RUNS.items():
    for p in PERIODS:
        s = shares(in_period(a, p), srcs=("ocean", "land", "above_bl"))
        rows.append({"bl_factor": f, "period": p, "n days": s["n_days"],
                     "in-BL ocean % (ii)": s.get("ocean % (ii)"), "in-BL land % (ii)": s.get("land % (ii)"),
                     "above-BL % (ii)": s.get("above_bl % (ii)"), "above-BL unc.": s.get("above_bl (ii) unc."),
                     "in-BL ocean % (i)": s.get("ocean % (i)"), "in-BL land % (i)": s.get("land % (i)"),
                     "above-BL % (i)": s.get("above_bl % (i)"),
                     "% hours parcel inside BL": 100 * in_period(a, p).frac_hours_in_bl.mean()})
BL_TABLE = pd.DataFrame(rows).set_index(["bl_factor", "period"])
display(BL_TABLE.round(1))

fig, axs = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, (f, a) in zip(axs, BL_RUNS.items()):
    t = BL_TABLE.loc[f]
    ax.bar(t.index, t["in-BL ocean % (ii)"], color="#2c7bb6", label="in-BL ocean")
    ax.bar(t.index, t["in-BL land % (ii)"], bottom=t["in-BL ocean % (ii)"], color="#d7a26a", label="in-BL land")
    ax.bar(t.index, t["above-BL % (ii)"], bottom=t["in-BL ocean % (ii)"] + t["in-BL land % (ii)"], color="#bdbdbd", label="above BL")
    ax.set_title(f"uptake counted only if h ≤ {f} × mixing depth", fontsize=10); ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
axs[0].set_ylabel("% of q at Abu (amount-weighted)"); axs[1].legend(fontsize=8)
fig.suptitle("Boundary-layer-constrained attribution (supplementary)", fontweight="bold")
plt.tight_layout(); fig.savefig(os.path.join(BL_DIR, "bl_attribution_periods.png"), bbox_inches="tight"); plt.show()

def plot_budget(day, folder=BL_DIR, **kw):
    t = C[C.date == pd.Timestamp(day)].tid.iloc[0]; g = TRAJ[t]
    res, s = attribute_moisture(g, **{**ATTR_DEFAULT, **kw}, return_series=True)
    cols = {"ocean": "#2c7bb6", "land": "#d7a26a", "initial": "#cccccc", "above_bl": "#9e9e9e"}
    keep = [c for c in CATS if s[c].abs().max() > 1e-9]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.stackplot(s.index, *[s[c] for c in keep], colors=[cols[c] for c in keep], labels=keep, alpha=0.9)
    ax.plot(g.age, g.q, "k", lw=1.2, label="q"); ax.set_xlim(-N_HOURS, 0); ax.grid(alpha=0.3)
    ax.set_xlabel("hours before arrival"); ax.set_ylabel("q (g kg$^{-1}$)"); ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Moisture budget, arrival {pd.Timestamp(day):%d %b %Y} ({'BL-constrained' if kw.get('bl_filter') else 'main rule'})", fontsize=10)
    plt.tight_layout(); fig.savefig(os.path.join(folder, f"budget_{pd.Timestamp(day):%Y%m%d}_{'bl' if kw.get('bl_filter') else 'main'}.png"), bbox_inches="tight"); plt.show()

plot_budget(C.date.iloc[len(C) // 2], folder=FIG_DIR)                 # main rule
plot_budget(C.date.iloc[len(C) // 2], bl_filter=True)                 # BL variant
BL_TABLE.to_excel(os.path.join(BL_DIR, "boundary_layer_attribution.xlsx"))

# %% [markdown]
# ## 12. Export

# %%
out = os.path.join(OUT_DIR, "Abu_HYSPLIT_ocean_land_v2.xlsx")
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    T_WEIGHTED.to_excel(xw, sheet_name="periods_(ii)_q-weighted")
    T_SIMPLE.to_excel(xw, sheet_name="periods_(i)_simple")
    PERIOD_TABLE.to_excel(xw, sheet_name="periods_consolidated")
    TABLE_S3.to_excel(xw, sheet_name="Table_S3_daily", index=False)
    SENS.to_excel(xw, sheet_name="method_sensitivity")
    for p, r in RESULTS.items():
        r["table"].to_excel(xw, sheet_name=f"fig_{_safe(p)}"[:31], index=False)
        if r["kind"] == "clusters":
            r["k_table"].to_excel(xw, sheet_name=f"k_{_safe(p)}"[:31])
    pd.DataFrame({"item": ["HYSPLIT", "attribution", "clustering", "k rule", "uncertainty"],
                  "text": [HYSPLIT_TXT, UPTAKE_TXT,
                           f"k-means ({KMEANS_KW}) on lat/lon/MSL height every {CLUSTER_STEP_H} h; PCA ({PCA_VAR:.0%} var.) if n > features",
                           f"majority vote of silhouette, Calinski–Harabasz, Davies–Bouldin, elbow knee over k={K_MIN}–{K_MAX}; "
                           f"ties -> smaller k; k=5 needs 3 votes; not clustered if n < {MIN_N_CLUSTER}",
                           f"bootstrap ({N_BOOT}) 95% CI over days if n ≥ {MIN_N_BOOT}, else day range; method range over {list(METHOD_VARIANTS)}"]}
                 ).to_excel(xw, sheet_name="methods", index=False)
print("written:", out, "\nfigures:", FIG_DIR)
