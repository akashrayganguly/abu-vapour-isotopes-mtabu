# =====================================================================================================
# SECTION 3.1 TESTS, ALL IN ONE: main mechanism tests + linearity check + follow-up tests.
# Run: python section31_all_in_one.py (or %run in Jupyter; the '# %%' lines mark cells). Paths come from data/.
# =====================================================================================================
# %% [markdown]
# # Mt Abu, Section 3.1: testing the mechanisms behind each isotope episode (R1-14)
#
# Reviewer 1, comment 14: "Section 3.1 attributes fluctuations to rain-vapor equilibrium, dynamic fractionation,
# subsidence, and local recycling, but the same fluctuation can often be explained by multiple mechanisms ...
# Please recast the attributions as explicit hypotheses and provide quantitative tests capable of discriminating
# among mechanisms."
#
# Also touches R1-11 (ground-based vs ERA5 attribution), R1-17 / R2-2 (HYSPLIT: local vs regional recycling,
# uncertainty), R2-1 (marine moisture not negligible) and R2-8 (use 850 hPa, not 900/1000 hPa).
#
# What it does, in order (each step writes its own table / figure):
#   0. Configuration: paths, episodes of Section 3.1, hypotheses H1-H7 and their PREDICTED signatures (a priori).
#   1. Hourly CRDS vapour (local time), q from the CRDS H2O ppm, d-excess, rain hours.
#   2. ERA5 (Met_abu_.csv, UTC -> local +5 h): corrected conditional instability (theta fix), vertical velocity,
#      PV, latent heat flux, 850 hPa wind, humidity. 850 hPa and above only (900/1000 hPa are below the station).
#   3. HYSPLIT tdumps (one 120-h trajectory per day, 12 UTC = 17 LST): ocean share, recent land uptake inside the
#      mixed layer (local/regional recycling), far-land uptake older than 24/48/72 h (H7), parcel descent
#      (subsidence), rainfall along the track (upstream rainout), RH at uptake. Falls back to the v2 xlsx.
#   4. Optional: TROPESS AIRS HDO (dry free-tropospheric end-member; daily regional delta-D), ceilometer BLH.
#   5. Daily tables: all-hours daily means (episodes) and 14-20 LST means matched to the trajectory arrival.
#   TEST 1  delta-q diagram (Noone 2012): Rayleigh curve + dry-air mixing curve; hourly classification and the
#           "excess over dry-air mixing" (mix_resid), with an end-member sensitivity grid.
#   TEST 2  Episode signature scoring: every episode x every hypothesis, change vs the 5 days before, expressed as
#           a z-score against all same-length windows of the season; verdict per hypothesis; "discriminated?".
#   TEST 3  Rain-vapour equilibration without rain isotopes: (a) rain-day effect with and without the HYSPLIT
#           ocean share, (b) ocean-matched rain vs dry days, (c) hourly composite around rain onsets,
#           (d) delta-D / delta-18O slope and d-excess change of each event.
#   TEST 4  Daily regression of delta-18O, d-excess and mix_resid on all mechanism proxies, standardised,
#           HAC errors, VIF, general dominance analysis with moving-block bootstrap intervals.
#   TEST 5  d-excess vs 850 hPa wind (Fig. 4b): partial correlations controlling for humidity and source.
#   TEST 6  delta-18O vs conditional instability (Fig. 4a), old and corrected theta, per month, with partial r.
#   7. Excel workbook, figures, and summary.txt with the numbers for the revised text and the R1-14 response.
#
# Statistics: hourly and daily series are autocorrelated, so every correlation uses the Bretherton et al. (1999)
# effective sample size and every interval is a moving-block bootstrap (blocks of BLOCK_DAYS days).
#
# Run top to bottom in Jupyter (or `python abu_section31_mechanism_tests.py`). Only edit Section 0.
# Needs numpy, pandas, scipy, matplotlib, openpyxl; global_land_mask (or cartopy) for the tdumps, as in HYSPLIT v2.
# No xarray: everything is CSV / xlsx / text / npz.

# %% ------------------------------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------------------------------
import os, glob, re, itertools, warnings, textwrap
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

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
VAPOUR_XLSX = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
MET_CSV_CANDIDATES = [os.path.join(BASE_DIR, "Press_2023_", "Met_abu_.csv"),
                      os.path.join(BASE_DIR, "Met_abu_.csv")]
TRAJ_DIR    = os.path.join(BASE_DIR, "traj", "traj")             # tdump files (HYSPLIT v2 input)
HYSPLIT_XLSX = None        # None = search BASE_DIR for "*ocean_land_v2*.xlsx" (fallback if no tdumps)
TROPESS_NPZ = os.path.join(BASE_DIR, "tropess_hdo_MarMay2023_subset.npz")   # optional
CEILO_CSV   = None         # optional ceilometer BLH: CSV with columns time (local), blh_m
OUT_DIR     = os.path.join(BASE_DIR, "section31_mechanisms")

YEAR = 2023
MONTHS = {3: "March", 4: "April", 5: "May"}
LOCAL_SHIFT_H = 5           # ERA5 UTC -> local clock of the vapour file (same +5 h as the utccorr notebook)
PPM_MIN = 5000              # same filter as the published pipeline
CAL_RANGE_PPM = (10000, 30000)   # range bracketed by the standards; outside = extrapolated (flagged)
MIN_HOURS_DAY = 12          # a day counts in the all-hours daily table with at least this many valid hours
ARRIVAL_WINDOW = (14, 20)   # local hours averaged to match the 12 UTC (17 LST) trajectory arrival
MIN_HOURS_WINDOW = 4

# Rain days, Supplementary Table S2 (day of month). The hourly RAIN column of the vapour file is used as well.
RAIN_DAYS = {3: [5, 6, 7, 8, 9, 19, 20, 23, 25, 30, 31], 4: [1, 29], 5: [1, 3, 4, 27, 29, 31]}

# ---- Section 3.1 episodes (dates as in the manuscript) and the mechanism(s) the text claims ---------------
# Hypothesis keys: see HYPOTHESES below. "claimed" lists what Section 3.1 currently says.
EPISODES = [
    # id,   label,                start,        end,          claimed,        what the text says
    ("E01", "7 Mar hail",          "2023-03-07", "2023-03-07", [],             "kinetic fractionation under supersaturation (not testable with these proxies)"),
    ("E02", "8-10 Mar",            "2023-03-08", "2023-03-10", ["H1", "H3"],   "downdrafts suppress convection; rain-vapour equilibration"),
    ("E03", "11-18 Mar",           "2023-03-11", "2023-03-18", ["H2", "H6"],   "recycling with rising instability; turbulent diffusion at higher wind"),
    ("E04", "19-20 Mar",           "2023-03-19", "2023-03-20", ["H1"],         "rain-vapour equilibration (flat d-excess)"),
    ("E05", "23-25 Mar",           "2023-03-23", "2023-03-25", ["H1"],         "rain-vapour equilibration (flat d-excess)"),
    ("E06", "26-28 Mar",           "2023-03-26", "2023-03-28", ["H6"],         "molecular diffusion at low wind and RH over wet ground"),
    ("E07", "1-10 Apr",            "2023-04-01", "2023-04-10", ["H2", "H6"],   "recovery after rain; recycling with instability; falling wind"),
    ("E08", "6-7 Apr",             "2023-04-06", "2023-04-07", ["H3"],         "high PV, low q, reduced recycling"),
    ("E09", "11-17 Apr",           "2023-04-11", "2023-04-17", ["H6"],         "no updraft, high wind (opposite of 1-10 Apr)"),
    ("E10", "24-28 Apr",           "2023-04-24", "2023-04-28", ["H4", "H2"],   "advection after upstream rain, then convection"),
    ("E11", "3-7 May",             "2023-05-03", "2023-05-07", ["H2", "H6"],   "recycling after rain; low wind, high d-excess"),
    ("E12", "8-15 May",            "2023-05-08", "2023-05-15", ["H3"],         "downdrafts of cool dry air, low q"),
    ("E13", "16-31 May",           "2023-05-16", "2023-05-31", ["H4", "H6"],   "mixing of recycled and marine monsoon vapour; rising wind"),
]
PRE_DAYS = 5                # reference window: the PRE_DAYS days before each episode

# ---- Hypotheses and their predicted signatures (written down BEFORE looking at the results) --------------
# drivers  : (daily variable, expected sign of its change). The driver is "active" if ANY driver moves in the
#            expected direction by >= Z_ACTIVE (z-score vs all same-length windows). "rain_any" is boolean.
# responses: (variable, sign); sign 0 = "no clear change" (|z| < Z_FLAT).
# vetoes   : a competitor's driver; if it is active too, the verdict is flagged "confounded".
HYPOTHESES = {
    "H1": dict(name="Rain-vapour equilibration",
               drivers=[("rain_any", +1)],
               responses=[("d18O", -1), ("dxs", 0)],
               vetoes=[("f_ocean", +1)]),
    "H2": dict(name="Local/regional recycling (ET addition)",
               drivers=[("instab_new", +1), ("w_850", -1), ("ET_Wm2", +1), ("f_land_ml24", +1)],
               responses=[("d18O", +1), ("q_crds", +1)],   # mix_resid removed: needs absolute q + end-members
               vetoes=[("f_ocean", +1)]),
    "H3": dict(name="Subsidence of dry free-tropospheric air",
               drivers=[("descent24_m", +1), ("w_500", +1), ("pv_700", +1)],
               responses=[("q_crds", -1), ("d18O", -1), ("dxs", +1)],
               vetoes=[]),
    "H4": dict(name="Marine advection",
               drivers=[("f_ocean", +1), ("q_marine", +1)],
               responses=[("q_crds", +1), ("dxs", -1)],
               vetoes=[]),
    "H5": dict(name="Upstream rainout (Rayleigh)",
               drivers=[("traj_rain72", +1)],
               responses=[("d18O", -1), ("q_crds", -1), ("dxs", 0)],
               vetoes=[]),
    "H6": dict(name="Wind-driven kinetic fractionation",
               drivers=[("wind850", 0)],        # special: d-excess must move OPPOSITE to the wind change
               responses=[("dxs", "-wind")],
               vetoes=[("f_ocean", +1)]),
    "H7": dict(name="Far-continental advection (evaporated lakes)",
               drivers=[("f_far48", +1)],
               responses=[("dxs", -1)],
               vetoes=[]),
}
Z_ACTIVE = 1.0     # driver must move >= 1 robust SD of the seasonal window distribution
Z_RESP   = 0.5     # response sign counts as matched at >= 0.5 robust SD
Z_FLAT   = 0.75    # "no change" response: |z| below this
Z_CONTRA = 1.0     # response counts as contradicting at >= 1 robust SD in the wrong direction

# ---- delta-q diagram end-members (TEST 1) ------------------------------------------------------------------
MARINE_SST_C, MARINE_RH = 28.0, 75.0     # Arabian Sea surface: initial q of the Rayleigh/mixing curves
MARINE_dD   = [-80.0, -70.0, -90.0]      # marine boundary-layer vapour delta-D, main first (assumption; cite)
DRY_dD      = [-250.0, -200.0, -300.0]   # free-tropospheric (500 hPa) vapour delta-D, main first
DRY_Q_SRC   = "era5_q500"                # dry q: Mar-May median ERA5 q_500 ("era5_q500") or a number in g/kg
USE_TROPESS_DRY = True                   # add the TROPESS ~510 hPa Abu-box median as one more dry end-member
TROPESS_DOF_MIN = 1.0
ET_dD = -35.3                            # transpired vapour ~ plant source water (groundwater mean), for the plot
RAYLEIGH_P_HPA = 800.0                   # pressure at which the condensation temperature is taken
CRDS_ACC_D = 1.0                         # delta-D accuracy bound (doubled outside the calibrated range)

# ---- regression (TEST 4) and partial correlations (TEST 5) ---------------------------------------------------
REG_PREDICTORS = ["f_ocean", "traj_rain72", "descent24_m", "instab_new", "ET_Wm2", "wind850", "r_850",
                  "rain_day", "f_far48"]
REG_TARGETS = ["d18O", "dxs", "mix_resid"]
PCOR_CONTROL_SETS = {
    "none": [],
    "RH850": ["r_850"],
    "RH850 + q": ["r_850", "q_crds"],
    "RH850 + q + uptake RH + ocean": ["r_850", "q_crds", "uptake_RH", "f_ocean"],
}
INSTAB_CONTROL_SETS = {"none": [], "ocean": ["f_ocean"], "ocean + q": ["f_ocean", "q_crds"]}

# ---- TROPESS regions (only differences between regions are used; absolute values are biased light) -------
TROPESS_REGIONS = {
    "Abu_2deg":        dict(lat=(23.65, 25.65), lon=(71.77, 73.77)),
    "NE_ArabianSea":   dict(lat=(15.0, 23.0), lon=(60.0, 70.0), land=0),
    "W_NW_land":       dict(lat=(23.0, 30.0), lon=(66.0, 72.0), land=1),
    "Arabia_Iran":     dict(lat=(22.0, 32.0), lon=(45.0, 60.0), land=1),
}
TROPESS_LEV_825, TROPESS_LEV_510 = 3, 7     # level indices in the 17-level TROPESS grid

FARLAND_CUTOFFS_H = [24, 48, 72]
RECENT_H = 24
N_BOOT, BLOCK_DAYS, SEED = 2000, 5, 42
N_BOOT_DOMINANCE = 300
HAC_LAGS = 3

os.makedirs(OUT_DIR, exist_ok=True)
FIG_DIR = os.path.join(OUT_DIR, "figures"); os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 110, "savefig.dpi": 300})
C_MONTH = {3: "#257de0", 4: "#f47230", 5: "#00b894"}     # fixed categorical order: blue, orange, aqua
C_GREY, C_INK = "#9c9c9c", "#333333"
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

# %% ------------------------------------------------------------------------------------------------
# Helpers: physics and statistics
# ---------------------------------------------------------------------------------------------------
def es_hpa(T_c):                       # saturation vapour pressure over water (Bolton 1980)
    return 6.112 * np.exp(17.67 * T_c / (T_c + 243.5))

def q_from_ppm(ppm):                   # CRDS H2O mole fraction (ppmv) -> specific humidity g/kg
    x = np.asarray(ppm, float) * 1e-6
    w = 0.622 * x / (1 - x)
    return 1000 * w / (1 + w)

def q_sat_gkg(T_c, p_hpa):
    e = es_hpa(T_c); return 1000 * 0.622 * e / (p_hpa - 0.378 * e)

def alpha_D(T_k):                      # equilibrium liquid(ice)-vapour fractionation factor for D
    T_k = np.asarray(T_k, float)
    liq = np.exp(24.844e3 / T_k ** 2 - 76.248 / T_k + 52.612e-3)          # Majoube (1971)
    ice = np.exp(16289.0 / T_k ** 2 - 0.0945)                             # Merlivat & Nief (1967)
    return np.where(T_k >= 273.15, liq, ice)

def dewpoint_c_for_q(q_gkg, p_hpa):    # inverse of q_sat at fixed pressure
    e = q_gkg / 1000 * p_hpa / (0.622 + 0.378 * q_gkg / 1000)
    l = np.log(np.clip(e, 1e-6, None) / 6.112)
    return 243.5 * l / (17.67 - l)

def rayleigh_curve(q0, d0, q_grid, p_hpa=RAYLEIGH_P_HPA):
    """delta-D of the vapour left after Rayleigh rainout from (q0, d0), alpha at the condensation (dew) T."""
    q_grid = np.sort(np.asarray(q_grid, float))[::-1]
    lnR, out, qp = np.log(1 + d0 / 1000), [], q0
    for q in q_grid:
        if q >= q0:
            out.append(d0); continue
        qm = np.sqrt(q * qp)
        a = alpha_D(dewpoint_c_for_q(qm, p_hpa) + 273.15)
        lnR += (a - 1) * np.log(q / qp); qp = q
        out.append((np.exp(lnR) - 1) * 1000)
    return q_grid[::-1], np.array(out)[::-1]

def mixing_curve(q, qd, dd, qm, dm):
    """Two-end-member mixing hyperbola in delta-q space (dry: qd, dd; moist: qm, dm)."""
    A = qd * qm * (dd - dm) / (qm - qd); B = (qm * dm - qd * dd) / (qm - qd)
    return A / np.asarray(q, float) + B

def lag1(x):
    x = pd.Series(x).dropna().values
    return np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 3 else 0.0

def n_eff_pair(a, b):                  # Bretherton et al. (1999), eq. 31
    r1, r2 = lag1(a), lag1(b); n = len(a)
    return max(3.0, n * (1 - r1 * r2) / (1 + r1 * r2))

def residualise(y, X):
    if X is None or X.shape[1] == 0:
        return y - y.mean()
    Xc = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return y - Xc @ beta

def block_indices(n, block, rng):
    """Moving-block bootstrap: indices of one resample of length n built from blocks of `block` rows."""
    if block <= 1 or n <= block:
        return rng.integers(0, n, n)
    starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]

def partial_r(df, x, y, controls, block, n_boot=N_BOOT, seed=SEED):
    """Partial correlation of x and y given controls, Bretherton n_eff p-value, moving-block bootstrap CI."""
    d = df[[x, y] + controls].dropna()
    n = len(d)
    if n < 8:
        return dict(n=n, r=np.nan, lo=np.nan, hi=np.nan, n_eff=np.nan, p=np.nan)
    C = d[controls].values if controls else None
    rx, ry = residualise(d[x].values, C), residualise(d[y].values, C)
    r = np.corrcoef(rx, ry)[0, 1]
    ne = n_eff_pair(rx, ry); dfree = max(1.0, ne - 2 - len(controls))
    t = r * np.sqrt(dfree / max(1e-12, 1 - r ** 2)); p = 2 * stats.t.sf(abs(t), dfree)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        i = block_indices(n, block, rng)
        Ci = C[i] if C is not None else None
        a, b = residualise(d[x].values[i], Ci), residualise(d[y].values[i], Ci)
        if a.std() > 0 and b.std() > 0:
            bs.append(np.corrcoef(a, b)[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return dict(n=n, r=r, lo=lo, hi=hi, n_eff=ne, p=p)

def ols_hac(y, X, lags=HAC_LAGS):
    """OLS with Newey-West (Bartlett) standard errors. X without constant; returns beta, se (constant first)."""
    Xc = np.column_stack([np.ones(len(y)), X]); n, k = Xc.shape
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None); u = y - Xc @ beta
    XtX_inv = np.linalg.pinv(Xc.T @ Xc)
    S = (Xc * u[:, None]).T @ (Xc * u[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (Xc[L:] * u[L:, None]).T @ (Xc[:-L] * u[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * n / max(1, n - k)
    r2 = 1 - (u ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return beta, np.sqrt(np.clip(np.diag(V), 0, None)), r2

def r2_of(y, X):
    if X.shape[1] == 0:
        return 0.0
    Xc = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None); u = y - Xc @ beta
    return 1 - (u ** 2).sum() / ((y - y.mean()) ** 2).sum()

def general_dominance(y, X):
    """General dominance weights (Azen & Budescu 2003): each predictor's average R2 gain over all subset sizes."""
    k = X.shape[1]; cache = {}
    def R2(S):
        if S not in cache:
            cache[S] = r2_of(y, X[:, list(S)]) if S else 0.0
        return cache[S]
    w = np.zeros(k)
    for j in range(k):
        others = [i for i in range(k) if i != j]; by_size = []
        for s in range(k):
            gains = [R2(tuple(sorted(S + (j,)))) - R2(tuple(sorted(S))) for S in itertools.combinations(others, s)]
            by_size.append(np.mean(gains))
        w[j] = np.mean(by_size)
    return w

def vif(X):
    out = []
    for j in range(X.shape[1]):
        r2 = r2_of(X[:, j], np.delete(X, j, axis=1))
        out.append(1 / max(1e-9, 1 - r2))
    return np.array(out)

def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig); log("   figure:", name)

# %% ------------------------------------------------------------------------------------------------
# 1. CRDS VAPOUR: hourly, local time
# ---------------------------------------------------------------------------------------------------
raw = pd.read_excel(VAPOUR_XLSX)
raw = raw.rename(columns={"18O": "raw_18O", "dD": "raw_dD", "PPM": "PPM_raw"})       # raw first: avoids duplicates
raw = raw.rename(columns={"Date": "time", "PPM.1": "ppm", "Corr_18O": "d18O", "Corr_dD": "dD"})
raw["time"] = pd.to_datetime(raw["time"])
raw["RAIN"] = pd.to_numeric(raw["RAIN"], errors="coerce").fillna(0) if "RAIN" in raw else 0.0
raw = raw.dropna(subset=["d18O", "dD", "ppm"])
raw = raw[raw.ppm > PPM_MIN]
raw["extrap"] = ((raw.ppm < CAL_RANGE_PPM[0]) | (raw.ppm > CAL_RANGE_PPM[1])).astype(float)

H = raw.set_index("time")[["d18O", "dD", "ppm", "extrap"]].resample("h").mean()
H["RAIN"] = raw.set_index("time")["RAIN"].resample("h").max()
H = H.dropna(subset=["d18O"]).reset_index()
H = H[H.time.dt.month.isin(MONTHS) & (H.time.dt.year == YEAR)].reset_index(drop=True)
H["dxs"] = H.dD - 8 * H.d18O
H["q_crds"] = q_from_ppm(H.ppm)
H["date"] = H.time.dt.normalize()
H["month"] = H.time.dt.month
H["rain_hour"] = (H.RAIN > 0).astype(float)

# Is the RAIN column hourly, or a daily flag copied to every hour?
_rd = H[H.rain_hour > 0].groupby("date").rain_hour.size()
_all = H[H.date.isin(_rd.index)].groupby("date").size()
RAIN_IS_HOURLY = bool(len(_rd) and (_rd / _all).median() < 0.9)
log(f"[1] CRDS: {len(raw)} raw rows -> {len(H)} hourly values, {H.date.nunique()} days, "
    f"{H.time.min():%d %b} to {H.time.max():%d %b %Y}; {100 * H.extrap.mean():.1f} % of hours outside "
    f"{CAL_RANGE_PPM[0]}-{CAL_RANGE_PPM[1]} ppm (extrapolated calibration)")
log(f"    q from CRDS: median {H.q_crds.median():.2f} g/kg; RAIN column looks "
    f"{'HOURLY' if RAIN_IS_HOURLY else 'like a DAILY FLAG (onset composites fall back to daily resolution)'}")

# %% ------------------------------------------------------------------------------------------------
# 2. ERA5 (grid-mean over the 4 Abu points), UTC -> local, corrected conditional instability
# ---------------------------------------------------------------------------------------------------
MET_CSV = next((p for p in MET_CSV_CANDIDATES if os.path.isfile(p)), None)
if MET_CSV is None:
    raise FileNotFoundError(f"Met_abu_.csv not found in {MET_CSV_CANDIDATES}")
met = pd.read_csv(MET_CSV)
met["time"] = pd.to_datetime(met["time"])
for lev in (850, 700, 500):
    if f"t_{lev}" in met and f"q_{lev}" in met:
        for corr in (True, False):
            T = met[f"t_{lev}"]; q = met[f"q_{lev}"]; r = q / (1 - q)
            f = (1000.0 / lev) ** 0.286
            th = T * f if corr else T / f                              # old (published) form divides
            met[f"thetae_{lev}_{'new' if corr else 'old'}"] = th * np.exp(2.5e6 * r / (1004.0 * T))
met["instab_new"] = met.thetae_850_new - met.thetae_500_new            # theta-e(850) - theta-e(500), K
met["instab_old"] = met.thetae_850_old - met.thetae_500_old
met["wind850"] = np.hypot(met.u_850, met.v_850)
met["wdir850"] = (np.degrees(np.arctan2(-met.u_850, -met.v_850)) + 360) % 360     # direction wind comes FROM
if "slhf" in met: met["ET_Wm2"] = -met.slhf / 3600.0                  # ERA5 hourly accumulation, J m-2 -> W m-2 upward
if "e" in met:    met["evap_mmh"] = -met.e * 1000.0
if "tp" in met:   met["tp_mm"] = met.tp * 1000.0
for lev in (850, 700, 500):
    if f"q_{lev}" in met: met[f"q_{lev}"] = met[f"q_{lev}"] * 1000.0   # kg/kg -> g/kg (after theta-e)
for lev in (850, 700):
    if f"crwc_{lev}" in met: met[f"crwc_{lev}"] = met[f"crwc_{lev}"] * 1e6   # kg/kg -> mg/kg
ERA_VARS = [c for c in ["instab_new", "instab_old", "w_850", "w_700", "w_500", "pv_850", "pv_700", "pv_500",
                        "d_850", "ET_Wm2", "evap_mmh", "tp_mm", "cape", "blh", "wind850", "wdir850", "u_850",
                        "v_850", "r_850", "r_700", "q_850", "q_700", "q_500", "t_850", "crwc_850", "crwc_700",
                        "skt", "ttr"] if c in met]
E5 = met[["time"] + ERA_VARS].copy()
E5["time"] = E5.time + pd.Timedelta(hours=LOCAL_SHIFT_H)
E5 = E5.groupby("time").mean().reset_index()
H = H.merge(E5, on="time", how="left")
log(f"[2] ERA5: {MET_CSV}; {len(E5)} hours; variables: {', '.join(ERA_VARS)}")
log(f"    corrected instability (theta-e 850-500, K): mean {met.instab_new.mean():.2f}, "
    f"old form mean {met.instab_old.mean():.2f}")

# optional ceilometer
if CEILO_CSV and os.path.isfile(CEILO_CSV):
    ce = pd.read_csv(CEILO_CSV); ce["time"] = pd.to_datetime(ce["time"]).dt.floor("h")
    H = H.merge(ce.groupby("time").blh_m.mean().rename("ceilo_blh").reset_index(), on="time", how="left")
    log("    ceilometer BLH merged:", H.ceilo_blh.notna().sum(), "hours")

# %% ------------------------------------------------------------------------------------------------
# 3. HYSPLIT: per-trajectory mechanism proxies (same parser and Lagrangian bookkeeping as HYSPLIT v2)
# ---------------------------------------------------------------------------------------------------
BASE_COLS = ["traj", "grid", "yr", "mon", "day", "hr", "minute", "fhour", "age", "lat", "lon", "h_agl"]
RENAME = {"PRESSURE": "P", "THETA": "theta", "AIR_TEMP": "T", "RAINFALL": "rain", "MIXDEPTH": "mixdepth",
          "RELHUMID": "RH", "SPCHUMID": "q_file", "TERR_MSL": "terr", "SUN_FLUX": "sun", "H2OMIXRA": "mixr"}

def read_tdump(path):
    with open(path) as f:
        lines = f.read().splitlines()
    i = 0
    n_grid = int(lines[i].split()[0]); i += 1 + n_grid
    n_traj = int(lines[i].split()[0]); i += 1 + n_traj
    p = lines[i].split(); n_var = int(p[0]); var_names = p[1:1 + n_var]; i += 1
    cols = BASE_COLS + [RENAME.get(v, v.lower()) for v in var_names]
    rows = [l.split() for l in lines[i:] if l.strip()]
    if any(len(r) != len(cols) for r in rows):
        raise ValueError("rows without the expected number of columns")
    d = pd.DataFrame(np.array(rows, float), columns=cols)
    for c in ["traj", "yr", "mon", "day", "hr", "minute"]:
        d[c] = d[c].astype(int)
    d["time"] = pd.to_datetime(dict(year=np.where(d.yr < 50, 2000 + d.yr, 1900 + d.yr), month=d.mon, day=d.day,
                                    hour=d.hr, minute=d.minute))
    return [g.reset_index(drop=True) for _, g in d.groupby("traj")]

def is_land_fn():
    try:
        from global_land_mask import globe
        return lambda la, lo: globe.is_land(np.clip(np.asarray(la, float), -89.99, 89.99),
                                            ((np.asarray(lo, float) + 180) % 360) - 180)
    except ImportError:
        try:
            import cartopy.io.shapereader as shpreader
            from shapely.ops import unary_union
            from shapely import contains_xy, prepare as _prep
            L = unary_union(list(shpreader.Reader(shpreader.natural_earth("10m", "physical", "land")).geometries()))
            _prep(L)
            return lambda la, lo: contains_xy(L, np.asarray(lo, float), np.asarray(la, float))
        except Exception:
            return None

def surviving_uptakes(q):
    """Per hourly step: the part of each uptake that survives to arrival (losses scale all sources equally)."""
    dq = np.diff(q)
    ratio = np.where(dq < 0, q[1:] / np.where(q[:-1] > 0, q[:-1], np.nan), 1.0)
    ratio = np.nan_to_num(ratio, nan=0.0)
    surv_after = np.r_[np.cumprod(ratio[::-1])[::-1][1:], 1.0]
    return np.where(dq > 0, dq, 0.0) * surv_after, q[0] * np.prod(ratio)

def traj_proxies(g, is_land):
    g = g.sort_values("age").reset_index(drop=True)            # oldest first
    Tc = g["T"].values - 273.15
    e = np.clip(g.RH.values, 0, None) / 100 * es_hpa(Tc)
    g["q"] = g["q_file"] if "q_file" in g else 1000 * 0.622 * e / (g.P.values - 0.378 * e)
    g["h_msl"] = g.h_agl + (g.terr if "terr" in g else 0.0)
    q = g.q.values; qa = q[-1]
    up, init = surviving_uptakes(q)
    mlat = 0.5 * (g.lat.values[1:] + g.lat.values[:-1]); mlon = 0.5 * (g.lon.values[1:] + g.lon.values[:-1])
    land = np.asarray(is_land(mlat, mlon), bool)
    age = 0.5 * (g.age.values[1:] + g.age.values[:-1])
    h_mid = 0.5 * (g.h_agl.values[1:] + g.h_agl.values[:-1])
    md = g.mixdepth.values if "mixdepth" in g else np.full(len(g), np.inf)
    in_ml = h_mid <= 0.5 * (md[1:] + md[:-1])
    init_land = bool(np.asarray(is_land(g.lat.iloc[0], g.lon.iloc[0])))
    rh_mid = 0.5 * (g.RH.values[1:] + g.RH.values[:-1])
    def at(a, col):
        s = g.loc[g.age == a, col]; return s.iloc[0] if len(s) else np.nan
    rec = dict(date=g.loc[g.age == 0, "time"].iloc[0].normalize() if (g.age == 0).any() else g.time.iloc[-1].normalize(),
               q_arr=qa,
               f_ocean=(up[~land].sum() + (0 if init_land else init)) / qa,
               f_land_recent24=up[land & (age >= -RECENT_H)].sum() / qa,
               f_land_ml24=up[land & (age >= -RECENT_H) & in_ml].sum() / qa,
               f_inML=up[in_ml].sum() / qa,
               descent24_m=at(-24, "h_msl") - at(0, "h_msl"),
               descent48_m=at(-48, "h_msl") - at(0, "h_msl"),
               dp24_hPa=at(0, "P") - at(-24, "P"),
               traj_rain24=g.loc[g.age >= -24, "rain"].sum() if "rain" in g else np.nan,
               traj_rain72=g.loc[g.age >= -72, "rain"].sum() if "rain" in g else np.nan,
               uptake_RH=(up * rh_mid).sum() / up.sum() if up.sum() > 0 else np.nan,
               mixdepth_arr=g.mixdepth.iloc[-1] if "mixdepth" in g else np.nan,
               h_agl_arr=g.h_agl.iloc[-1])
    rec["q_marine"] = rec["f_ocean"] * qa
    for c in FARLAND_CUTOFFS_H:
        rec[f"f_far{c}"] = (up[land & (age < -c)].sum() + (init if init_land else 0.0)) / qa
    return rec

TRAJ_OK = False
if os.path.isdir(TRAJ_DIR):
    is_land = is_land_fn()
    files = sorted(f for f in glob.glob(os.path.join(TRAJ_DIR, "tdump*")) if os.path.isfile(f))
    if is_land is None:
        log("[3] ! no land mask package (global_land_mask or cartopy): tdumps skipped")
    recs = []
    for f in files if is_land is not None else []:
        try:
            for g in read_tdump(f):
                if len(g) == 121 and g.age.min() == -120:
                    recs.append(traj_proxies(g, is_land))
        except Exception as ex:
            log("    ! skipped", os.path.basename(f), ex)
    if recs:
        HYS = pd.DataFrame(recs).groupby("date").mean().reset_index()
        TRAJ_OK = True
        log(f"[3] HYSPLIT tdumps: {len(HYS)} days from {len(files)} files")

if HYSPLIT_XLSX is None:
    hits = sorted(glob.glob(os.path.join(BASE_DIR, "**", "*ocean_land_v2*.xlsx"), recursive=True))
    HYSPLIT_XLSX = hits[0] if hits else None
if HYSPLIT_XLSX:
    hx = pd.read_excel(HYSPLIT_XLSX, sheet_name="Table_S3_daily")
    hx["date"] = pd.to_datetime(hx["arrival"]).dt.normalize()
    hx = hx.rename(columns={"ocean %": "f_ocean_xlsx"})[["date", "f_ocean_xlsx"]]
    hx["f_ocean_xlsx"] /= 100
    if TRAJ_OK:
        chk = HYS.merge(hx, on="date")
        log(f"    check vs HYSPLIT v2 xlsx: mean |f_ocean diff| = "
            f"{100 * (chk.f_ocean - chk.f_ocean_xlsx).abs().mean():.2f} %-points over {len(chk)} days (should be ~0)")
    else:
        hq = pd.read_excel(HYSPLIT_XLSX, sheet_name="Table_S3_daily")
        HYS = pd.DataFrame({"date": pd.to_datetime(hq["arrival"]).dt.normalize(), "f_ocean": hq["ocean %"] / 100,
                            "q_marine": hq["ocean q (g/kg)"], "q_arr": hq["q at Abu (g/kg)"]})
        log(f"[3] ! tdumps not available: only f_ocean and q_marine from {os.path.basename(HYSPLIT_XLSX)}. "
            "Descent, upstream rain, mixed-layer and far-land proxies are missing, so H3/H5/H7 lose drivers.")
        TRAJ_OK = "xlsx"
if TRAJ_OK is False:
    HYS = pd.DataFrame(columns=["date", "f_ocean", "q_marine"])
    log("[3] ! no HYSPLIT input found: H4/H5/H7 cannot be tested")
HYS_VARS = [c for c in HYS.columns if c != "date"]
missing_days = pd.date_range(f"{YEAR}-03-01", f"{YEAR}-05-31").difference(pd.to_datetime(HYS.date))
log(f"    HYSPLIT days missing: {[d.strftime('%d %b') for d in missing_days]}")

# %% ------------------------------------------------------------------------------------------------
# 4. Optional: TROPESS AIRS HDO (dry end-member and daily regional delta-D near 825 hPa)
# ---------------------------------------------------------------------------------------------------
TROP_DRY, TROP_DAILY = None, None
if os.path.isfile(TROPESS_NPZ):
    z = np.load(TROPESS_NPZ)
    ok = z["dof"] >= TROPESS_DOF_MIN
    dD_all = (z["x"] / 3.1152e-4 - 1) * 1000
    xh = z["x_h2o"]; q_all = 1000 * 0.622 * xh / (1 + 0.622 * xh - xh)      # mol/mol -> g/kg (approx.)
    lat, lon, land = z["lat"], z["lon"], z["land"]
    dates = pd.to_datetime(z["date"])
    rows = []
    for name, R in TROPESS_REGIONS.items():
        m = ok & (lat >= R["lat"][0]) & (lat <= R["lat"][1]) & (lon >= R["lon"][0]) & (lon <= R["lon"][1])
        if "land" in R:
            m &= land == R["land"]
        for lev, tag in ((TROPESS_LEV_825, "825"), (TROPESS_LEV_510, "510")):
            rows.append(pd.DataFrame({"date": dates[m], "region": name, "lev": tag,
                                      "dD": dD_all[m, lev], "q": q_all[m, lev]}))
    TR = pd.concat(rows, ignore_index=True)
    TROP_DAILY = (TR[TR.lev == "825"].groupby(["date", "region"]).dD.median().unstack())
    if "Abu_2deg" in TROP_DAILY:
        for c in [c for c in TROP_DAILY.columns if c != "Abu_2deg"]:
            TROP_DAILY[f"trop_{c}_minus_Abu"] = TROP_DAILY[c] - TROP_DAILY["Abu_2deg"]
    TROP_DAILY = TROP_DAILY.add_prefix("trop825_").rename(columns=lambda c: c.replace("trop825_trop_", "trop_"))
    TROP_DAILY = TROP_DAILY.reset_index()
    d510 = TR[(TR.lev == "510") & (TR.region == "Abu_2deg") & TR.date.dt.month.isin(MONTHS)]
    if len(d510) > 10:
        TROP_DRY = (float(d510.q.median()), float(d510.dD.median()))
        log(f"[4] TROPESS: {ok.sum()} retrievals with DOF >= {TROPESS_DOF_MIN}; Abu-box ~510 hPa median "
            f"q = {TROP_DRY[0]:.2f} g/kg, dD = {TROP_DRY[1]:.0f} permil (biased light; one end-member option only)")
else:
    log("[4] TROPESS npz not found: skipped (optional)")

# %% ------------------------------------------------------------------------------------------------
# 5. Daily tables
# ---------------------------------------------------------------------------------------------------
ISO_VARS = ["d18O", "dD", "dxs", "q_crds", "ppm", "extrap"]

def daily_table(h, hours=None, min_hours=MIN_HOURS_DAY):
    s = h if hours is None else h[(h.time.dt.hour >= hours[0]) & (h.time.dt.hour <= hours[1])]
    num = [c for c in ISO_VARS + ERA_VARS + (["ceilo_blh"] if "ceilo_blh" in s else []) if c in s]
    d = s.groupby("date")[num].mean()
    d["n_hours"] = s.groupby("date").size()
    d["rain_hours"] = h.groupby("date").rain_hour.sum().reindex(d.index)       # whole day, whatever the window
    d = d[d.n_hours >= min_hours].reset_index()
    d["month"] = d.date.dt.month
    d["rain_day"] = [float(dt.day in RAIN_DAYS.get(dt.month, []) or rh > 0) for dt, rh in zip(d.date, d.rain_hours)]
    d["rain_any"] = d.rain_day
    d = d.merge(HYS, on="date", how="left")
    if TROP_DAILY is not None:
        d = d.merge(TROP_DAILY, on="date", how="left")
    return d

# full calendar for the episode z-scores (missing days stay NaN)
CAL = pd.DataFrame({"date": pd.date_range(f"{YEAR}-03-01", f"{YEAR}-05-31")})

# %% ------------------------------------------------------------------------------------------------
# TEST 1. delta-q diagram: Rayleigh and dry-air mixing curves; hourly classification; mix_resid
# ---------------------------------------------------------------------------------------------------
q_marine0 = q_sat_gkg(MARINE_SST_C, 1010.0) * MARINE_RH / 100
if DRY_Q_SRC == "era5_q500":
    q_dry0 = float(H.q_500.median()) if "q_500" in H else 1.0
else:
    q_dry0 = float(DRY_Q_SRC)
ENDMEMBERS = [dict(name=f"marine {dm:.0f} / dry {dd:.0f} (q {q_dry0:.2f})", qm=q_marine0, dm=dm, qd=q_dry0, dd=dd)
              for dm in MARINE_dD for dd in DRY_dD]
if USE_TROPESS_DRY and TROP_DRY is not None:
    ENDMEMBERS.append(dict(name=f"marine {MARINE_dD[0]:.0f} / TROPESS 510 hPa ({TROP_DRY[1]:.0f}, q {TROP_DRY[0]:.2f})",
                           qm=q_marine0, dm=MARINE_dD[0], qd=TROP_DRY[0], dd=TROP_DRY[1]))
EM0 = ENDMEMBERS[0]
log(f"[T1] end-members: marine q = {q_marine0:.1f} g/kg (SST {MARINE_SST_C} C, RH {MARINE_RH} %), "
    f"dry q = {q_dry0:.2f} g/kg; {len(ENDMEMBERS)} combinations")

def classify(q, dD, em, tol):
    mix = mixing_curve(q, em["qd"], em["dd"], em["qm"], em["dm"])
    qg, ray = rayleigh_curve(em["qm"], em["dm"], np.r_[np.linspace(0.2, em["qm"], 400)])
    rl = np.interp(q, qg, ray)
    cls = np.where(dD > mix + tol, "above mixing (moisture addition)",
                   np.where(dD < rl - tol, "below Rayleigh (rain evaporation / exchange)",
                            "between (mixing and/or rainout)"))
    return cls, dD - mix, dD - rl

tol = CRDS_ACC_D * (1 + H.extrap.fillna(0).values)
H["dq_class"], H["mix_resid"], H["rayl_resid"] = classify(H.q_crds.values, H.dD.values, EM0, tol)
CLASSES = ["above mixing (moisture addition)", "between (mixing and/or rainout)",
           "below Rayleigh (rain evaporation / exchange)"]

def episode_mask(h, start, end):
    return (h.date >= pd.Timestamp(start)) & (h.date <= pd.Timestamp(end))

def class_shares(h, rng, n_boot=N_BOOT):
    """Share of hours in each class with a moving-block (BLOCK_DAYS x 24 h) bootstrap CI."""
    out = {}
    v = h.dq_class.values; n = len(v)
    for c in CLASSES:
        x = (v == c).astype(float)
        bs = [x[block_indices(n, BLOCK_DAYS * 24, rng)].mean() for _ in range(n_boot)] if n > 5 else [np.nan]
        out[c] = (100 * x.mean() if n else np.nan, *np.nanpercentile(100 * np.array(bs), [2.5, 97.5]))
    return out

rng = np.random.default_rng(SEED)
rows = []
groups = [("Mar-May", H)] + [(MONTHS[m], H[H.month == m]) for m in MONTHS] + \
         [(f"{e[0]} {e[1]}", H[episode_mask(H, e[2], e[3])]) for e in EPISODES]
for name, h in groups:
    sh = class_shares(h, rng, n_boot=500)
    rows.append({"group": name, "n_hours": len(h), "median mix_resid (permil dD)": h.mix_resid.median(),
                 **{f"% {c}": f"{v[0]:.0f} ({v[1]:.0f}-{v[2]:.0f})" for c, v in sh.items()}})
T1_SHARES = pd.DataFrame(rows)

# sensitivity: share above the mixing curve for every end-member combination
rows = []
for em in ENDMEMBERS:
    cls, res, _ = classify(H.q_crds.values, H.dD.values, em, tol)
    r = {"end-members": em["name"], "Mar-May": 100 * np.mean(cls == CLASSES[0])}
    for m in MONTHS:
        r[MONTHS[m]] = 100 * np.mean(cls[H.month.values == m] == CLASSES[0])
    for e in EPISODES:
        msk = episode_mask(H, e[2], e[3]).values
        r[e[0]] = 100 * np.mean(cls[msk] == CLASSES[0]) if msk.any() else np.nan
    rows.append(r)
T1_SENS = pd.DataFrame(rows)
log("[T1] hours above the dry-air mixing curve (moisture addition), % [range over end-members]:")
for c in ["Mar-May"] + list(MONTHS.values()):
    log(f"     {c:8s} {T1_SENS[c].iloc[0]:5.1f}  [{T1_SENS[c].min():.0f}-{T1_SENS[c].max():.0f}]")

# figure: delta-q diagram
fig, ax = plt.subplots(figsize=(6.4, 4.8))
qq = np.linspace(0.5, q_marine0, 300)
for em in ENDMEMBERS:
    ax.plot(qq, mixing_curve(qq, em["qd"], em["dd"], em["qm"], em["dm"]), color=C_GREY, lw=0.6, alpha=0.5, zorder=1)
ax.plot(qq, mixing_curve(qq, EM0["qd"], EM0["dd"], EM0["qm"], EM0["dm"]), color=C_INK, lw=2, label="dry-air mixing (main)")
qg, ray = rayleigh_curve(EM0["qm"], EM0["dm"], qq)
ax.plot(qg, ray, color=C_INK, lw=2, ls="--", label="Rayleigh rainout")
ax.plot(qq, mixing_curve(qq, EM0["qd"], EM0["dd"], 25.0, ET_dD), color=C_INK, lw=1, ls=":",
        label=f"mixing with ET vapour ({ET_dD:.0f} permil)")
for m, c in C_MONTH.items():
    s = H[H.month == m]
    ax.scatter(s.q_crds, s.dD, s=4, color=c, alpha=0.25, lw=0, zorder=2)
    d = s.groupby("date")[["q_crds", "dD"]].mean()
    ax.scatter(d.q_crds, d.dD, s=22, color=c, edgecolor="white", lw=0.8, zorder=3, label=f"{MONTHS[m]} (daily mean)")
ax.set_xlim(0, max(16, H.q_crds.quantile(0.995) * 1.1)); ax.set_ylim(min(-200, H.dD.quantile(0.005) - 10), -20)
ax.set_xlabel("specific humidity from CRDS (g/kg)"); ax.set_ylabel("delta-D of vapour (permil)")
ax.set_title("Vapour at Gurushikhar in delta-D vs q space, Mar-May 2023")
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.text(0.01, 0.99, "Thin grey lines: other end-member choices. Hourly values small, daily means large.",
        transform=ax.transAxes, fontsize=6.5, color=C_GREY, va="top")
savefig(fig, "T1_delta_q_diagram")

# daily tables now that mix_resid exists
ISO_VARS += ["mix_resid", "rayl_resid"]
DAY = daily_table(H)
DAYW = daily_table(H, hours=ARRIVAL_WINDOW, min_hours=MIN_HOURS_WINDOW)
DAYC = CAL.merge(DAY, on="date", how="left")                         # full calendar for episodes
log(f"[5] daily tables: all-hours {len(DAY)} days; arrival window {ARRIVAL_WINDOW} LST {len(DAYW)} days; "
    f"with HYSPLIT {DAYW.f_ocean.notna().sum() if 'f_ocean' in DAYW else 0}")

# %% ------------------------------------------------------------------------------------------------
# TEST 2. Episode signature scoring
# ---------------------------------------------------------------------------------------------------
def window_delta(series, start_idx, L, pre=PRE_DAYS):
    """mean over [start, start+L) minus mean over the `pre` days before; needs half of each window valid."""
    a = series[start_idx:start_idx + L]; b = series[max(0, start_idx - pre):start_idx]
    if len(b) < pre or np.isfinite(a).sum() < max(1, L / 2) or np.isfinite(b).sum() < max(1, pre / 2):
        return np.nan
    return np.nanmean(a) - np.nanmean(b)

def zscore_episode(var, start, L):
    """z of the episode change against all same-length windows of the season (robust: median and MAD)."""
    s = DAYC[var].values.astype(float) if var in DAYC else np.full(len(DAYC), np.nan)
    i0 = int(np.where(DAYC.date == pd.Timestamp(start))[0][0])
    obs = window_delta(s, i0, L)
    null = np.array([window_delta(s, i, L) for i in range(PRE_DAYS, len(s) - L + 1)])
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or len(null) < 10:
        return obs, np.nan, len(null)
    mad = 1.4826 * np.median(np.abs(null - np.median(null)))
    sd = mad if mad > 0 else null.std()
    return obs, (obs - np.median(null)) / sd if sd > 0 else np.nan, len(null)

SCORE_VARS = sorted({v for h in HYPOTHESES.values() for v, _ in h["drivers"] + h["responses"] + h["vetoes"]}
                    | {"d18O", "dD", "dxs", "q_crds", "mix_resid"})
rows_z = []
for eid, lab, s, e, claimed, txt in EPISODES:
    L = (pd.Timestamp(e) - pd.Timestamp(s)).days + 1
    r = {"episode": eid, "label": lab, "days": L}
    for v in SCORE_VARS:
        if v == "rain_any":
            m = (DAYC.date >= s) & (DAYC.date <= e)
            r["rain_any"] = float(DAYC.loc[m, "rain_day"].fillna(0).max() > 0) if "rain_day" in DAYC else np.nan
            r["z_rain_any"] = r["rain_any"]
            continue
        obs, z, nn = zscore_episode(v, s, L)
        r[v], r[f"z_{v}"] = obs, z
    rows_z.append(r)
T2_Z = pd.DataFrame(rows_z)

def verdict(row, hk):
    hy = HYPOTHESES[hk]
    zs = lambda v: row.get(f"z_{v}", np.nan)
    # driver
    if hk == "H6":
        zw = zs("wind850")
        if not np.isfinite(zw):
            return "not testable", np.nan, "wind missing"
        active = abs(zw) >= Z_ACTIVE; dz = abs(zw)
        exp_sign = -np.sign(zw)
        zd = zs("dxs")
        if not active:
            return "driver absent", np.nan, f"wind z={zw:+.1f}"
        if not np.isfinite(zd):
            return "not testable", np.nan, "d-excess missing"
        m = exp_sign * zd
        v = "consistent" if m >= Z_RESP else ("inconsistent" if m <= -Z_CONTRA else "weak/indeterminate")
        notes = f"wind z={zw:+.1f}, dxs z={zd:+.1f}"
        score = np.clip(m / 2, -1, 1)
    else:
        dvals = []
        for v, sgn in hy["drivers"]:
            z = zs(v)
            if v == "rain_any":
                z = (2.0 if row.get("rain_any", 0) > 0 else -2.0) if np.isfinite(row.get("rain_any", np.nan)) else np.nan
            if np.isfinite(z):
                dvals.append((v, sgn * z))
        if not dvals:
            return "not testable", np.nan, "no driver data"
        best = max(dvals, key=lambda t: t[1])
        if best[1] < Z_ACTIVE:
            return "driver absent", np.nan, "max driver z=" + f"{best[1]:+.1f} ({best[0]})"
        ms, notes_r = [], []
        for v, sgn in hy["responses"]:
            z = zs(v)
            if not np.isfinite(z):
                continue
            if sgn == 0:
                ms.append(1.0 if abs(z) < Z_FLAT else (-1.0 if abs(z) >= 1.5 else 0.0))
            else:
                m = sgn * z
                ms.append(1.0 if m >= Z_RESP else (-1.0 if m <= -Z_CONTRA else 0.0))
            notes_r.append(f"{v} z={z:+.1f}")
        if not ms:
            return "not testable", np.nan, "no response data"
        score = float(np.mean(ms))
        v = "consistent" if min(ms) == 1.0 else ("inconsistent" if min(ms) == -1.0 else "weak/indeterminate")
        notes = f"driver {best[0]} z={best[1]:+.1f}; " + ", ".join(notes_r)
    for vv, sgn in hy["vetoes"]:
        z = zs(vv)
        if np.isfinite(z) and sgn * z >= Z_ACTIVE and v == "consistent":
            v = "consistent but confounded"; notes += f"; competitor {vv} z={z:+.1f}"
    return v, score, notes

rows_v, rows_sum = [], []
for _, row in T2_Z.iterrows():
    row = row.to_dict()
    ep = next(e for e in EPISODES if e[0] == row["episode"])
    res = {hk: verdict(row, hk) for hk in HYPOTHESES}
    for hk, (v, sc, nt) in res.items():
        rows_v.append({"episode": ep[0], "label": ep[1], "hypothesis": hk, "name": HYPOTHESES[hk]["name"],
                       "claimed in text": hk in ep[4], "verdict": v, "score": sc, "evidence": nt})
    cons = [hk for hk, (v, *_) in res.items() if v.startswith("consistent")]
    claimed = ep[4]; cv = [res[c][0] for c in claimed]
    if not claimed:
        disc = "no testable claim"
    elif all(v == "consistent" for v in cv) and set(cons) <= set(claimed):
        disc = "claim supported and discriminated"
    elif any(v.startswith("consistent") for v in cv):
        disc = ("claim consistent, alternatives not excluded" if set(cons) - set(claimed) else
                "claim partly consistent (confounded, or only part of a joint claim)")
    elif any(v == "inconsistent" for v in cv):
        disc = "claim contradicted (driver present, response opposite)"
    elif all(v in ("driver absent", "not testable") for v in cv):
        disc = ("claimed driver not observed" if any(v == "driver absent" for v in cv)
                else "claim not testable with available proxies")
    else:
        disc = "indeterminate (weak signals)"
    rows_sum.append({"episode": ep[0], "label": ep[1], "text claims": ", ".join(claimed) or "-",
                     "consistent hypotheses": ", ".join(cons) or "none",
                     "outcome": disc, "text": ep[5]})
T2_VERDICT = pd.DataFrame(rows_v)
T2_SUMMARY = pd.DataFrame(rows_sum)
log("[T2] episode outcomes:")
for _, r in T2_SUMMARY.iterrows():
    log(f"     {r.episode} {r.label:11s} claims {r['text claims']:7s} | consistent: {r['consistent hypotheses']:22s} | {r.outcome}")

# figure: hypothesis x episode matrix
VCOL = {"consistent": "#257de0", "consistent but confounded": "#9dc8f7", "weak/indeterminate": "#e6e6e6",
        "driver absent": "#ffffff", "inconsistent": "#f47230", "not testable": "#cfcfcf"}
hk_list = list(HYPOTHESES); ep_list = [e[0] for e in EPISODES]
fig, ax = plt.subplots(figsize=(1.1 + 0.62 * len(ep_list), 0.6 + 0.42 * len(hk_list)))
for i, hk in enumerate(hk_list):
    for j, eid in enumerate(ep_list):
        r = T2_VERDICT[(T2_VERDICT.hypothesis == hk) & (T2_VERDICT.episode == eid)].iloc[0]
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=VCOL[r.verdict], edgecolor="white", lw=2))
        if r["claimed in text"]:
            ax.add_patch(plt.Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fill=False, edgecolor=C_INK, lw=1.4))
        sym = {"consistent": "+", "consistent but confounded": "(+)", "inconsistent": "x",
               "weak/indeterminate": "~", "driver absent": "", "not testable": "n/a"}[r.verdict]
        ax.text(j + 0.5, i + 0.5, sym, ha="center", va="center", fontsize=8, color=C_INK)
ax.set_xlim(0, len(ep_list)); ax.set_ylim(len(hk_list), 0)
ax.set_xticks(np.arange(len(ep_list)) + 0.5)
ax.set_xticklabels([f"{e[0]}\n{e[1]}" for e in EPISODES], fontsize=6.5, rotation=90)
ax.set_yticks(np.arange(len(hk_list)) + 0.5)
ax.set_yticklabels([f"{hk} {HYPOTHESES[hk]['name']}" for hk in hk_list], fontsize=7)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.tick_params(length=0)
handles = [mpl.patches.Patch(facecolor=c, edgecolor=C_GREY, label=k) for k, c in VCOL.items()]
handles.append(mpl.patches.Patch(facecolor="white", edgecolor=C_INK, label="mechanism claimed in Section 3.1"))
ax.legend(handles=handles, frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_title("Predicted vs observed signatures, each Section 3.1 episode", fontsize=9)
savefig(fig, "T2_episode_hypothesis_matrix")

# figure: daily overview with episodes shaded
pan = [("d18O", "delta-18O (permil)"), ("dxs", "d-excess (permil)"), ("q_crds", "q CRDS (g/kg)"),
       ("mix_resid", "excess over mixing (permil dD)"), ("f_ocean", "HYSPLIT ocean share"),
       ("descent24_m", "parcel descent 24 h (m)"), ("instab_new", "instability, corrected (K)"),
       ("wind850", "wind 850 hPa (m/s)")]
pan = [p for p in pan if p[0] in DAYC and DAYC[p[0]].notna().any()]
fig, axs = plt.subplots(len(pan), 1, figsize=(7.5, 1.15 * len(pan) + 0.6), sharex=True)
for ax, (v, lab) in zip(np.atleast_1d(axs), pan):
    for k, ep in enumerate(EPISODES):
        ax.axvspan(pd.Timestamp(ep[2]) - pd.Timedelta(hours=12), pd.Timestamp(ep[3]) + pd.Timedelta(hours=12),
                   color="#eeeeee" if k % 2 else "#e2e2e2", lw=0, zorder=0)
    ax.plot(DAYC.date, DAYC[v], color=C_INK, lw=1.2, marker="o", ms=2.5, zorder=2)
    rd = DAYC[DAYC.rain_day == 1] if "rain_day" in DAYC else DAYC.iloc[:0]
    ax.scatter(rd.date, rd[v], s=14, color="#257de0", zorder=3)
    ax.set_ylabel(lab, fontsize=7)
for ep in EPISODES:
    np.atleast_1d(axs)[0].text(pd.Timestamp(ep[2]), 1.02, ep[0], transform=np.atleast_1d(axs)[0].get_xaxis_transform(),
                               fontsize=5.5, color=C_GREY)
np.atleast_1d(axs)[0].set_title("Daily series with the Section 3.1 episodes shaded (blue dots = rain days)", fontsize=9)
savefig(fig, "T2_daily_overview")

# %% ------------------------------------------------------------------------------------------------
# TEST 3. Rain-vapour equilibration without rain isotopes
# ---------------------------------------------------------------------------------------------------
# (a) rain-day effect with and without the HYSPLIT ocean share (month fixed effects, HAC errors, block bootstrap)
def reg_table(d, y, xs, label):
    dd = d[[y] + xs + ["month"]].dropna()
    if len(dd) < 15:
        return []
    M = pd.get_dummies(dd.month, prefix="m", drop_first=True).astype(float)
    X = np.column_stack([dd[xs].values] + ([M.values] if M.shape[1] else []))
    beta, se, r2 = ols_hac(dd[y].values, X)
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(N_BOOT):
        i = block_indices(len(dd), BLOCK_DAYS, rng)
        b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(i)), X[i]]), dd[y].values[i], rcond=None)
        bs.append(b[1:1 + len(xs)])
    bs = np.array(bs)
    return [{"model": label, "target": y, "term": x, "coef": beta[1 + k], "HAC se": se[1 + k],
             "p (HAC)": 2 * stats.norm.sf(abs(beta[1 + k] / se[1 + k])) if se[1 + k] > 0 else np.nan,
             "boot lo": np.percentile(bs[:, k], 2.5), "boot hi": np.percentile(bs[:, k], 97.5),
             "n days": len(dd), "R2": r2} for k, x in enumerate(xs)]

rows = []
base = DAYW if "f_ocean" in DAYW and DAYW.f_ocean.notna().sum() > 20 else DAY
for y in ["d18O", "dD", "dxs", "mix_resid", "q_crds"]:
    rows += reg_table(base, y, ["rain_day"], "rain only")
    if "f_ocean" in base:
        rows += reg_table(base, y, ["rain_day", "f_ocean"], "rain + ocean share")
        rows += reg_table(base, y, ["f_ocean"], "ocean share only")
T3A = pd.DataFrame(rows)
if len(T3A):
    for y in ["d18O", "dxs"]:
        a = T3A[(T3A.target == y) & (T3A.term == "rain_day")]
        if len(a) == 2:
            log(f"[T3a] rain-day effect on {y}: {a.coef.iloc[0]:+.2f} permil alone -> {a.coef.iloc[1]:+.2f} "
                f"({a['boot lo'].iloc[1]:+.2f} to {a['boot hi'].iloc[1]:+.2f}) after controlling for ocean share")
if "f_ocean" in base:
    log(f"     ocean share on rain vs dry days: {100 * base[base.rain_day == 1].f_ocean.mean():.0f} % vs "
        f"{100 * base[base.rain_day == 0].f_ocean.mean():.0f} %")

# (b) ocean-matched comparison: each rain day vs dry days of the same month with |delta f_ocean| < 0.10
rows = []
if "f_ocean" in base:
    for _, r in base[(base.rain_day == 1) & base.f_ocean.notna()].iterrows():
        pool = base[(base.rain_day == 0) & (base.month == r.month) & ((base.f_ocean - r.f_ocean).abs() < 0.10)]
        if len(pool) >= 2:
            rows.append({"date": r.date, "f_ocean": r.f_ocean, "n matched dry": len(pool),
                         **{f"diff {v}": r[v] - pool[v].mean() for v in ["d18O", "dD", "dxs", "q_crds", "mix_resid"]}})
T3B = pd.DataFrame(rows)
if len(T3B):
    rng = np.random.default_rng(SEED)
    for v in ["diff d18O", "diff dxs"]:
        x = T3B[v].dropna().values
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
        log(f"[T3b] ocean-matched rain minus dry, {v[5:]}: {x.mean():+.2f} permil "
            f"(95 % CI {np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}, n = {len(x)} rain days)")

# (c) composite around rain onsets and (d) delta-D/delta-18O slope of each event
COMP_VARS = [v for v in ["d18O", "dD", "dxs", "q_crds", "wind850", "u_850", "v_850", "w_850"] if v in H]
rows_c, rows_s = [], []
if RAIN_IS_HOURLY:
    Hs = H.set_index("time").reindex(pd.date_range(H.time.min(), H.time.max(), freq="h"))
    rain = Hs.rain_hour.fillna(0).values
    onsets = [i for i in range(6, len(rain)) if rain[i] > 0 and rain[i - 6:i].sum() == 0]
    lags = np.arange(-12, 25)
    for i in onsets:
        if i + 24 >= len(Hs):
            continue
        pre = Hs.iloc[i - 6:i]
        if pre.d18O.notna().sum() < 3:
            continue
        for v in COMP_VARS:
            seg = Hs[v].values[i - 12:i + 25] - np.nanmean(pre[v].values)
            rows_c.append(pd.DataFrame({"onset": Hs.index[i], "var": v, "lag_h": lags, "anom": seg}))
        win = Hs.iloc[i - 3:i + 13][["d18O", "dD"]].dropna()
        if len(win) >= 6 and win.d18O.std() > 0.05:
            sl, ic, rr, pp, se = stats.linregress(win.d18O, win.dD)
            post = Hs.iloc[i:i + 7]
            rows_s.append({"onset": Hs.index[i], "n hours": len(win), "slope dD/d18O": sl, "slope se": se, "r": rr,
                           "delta d18O (0..+6 h minus pre)": post.d18O.mean() - pre.d18O.mean(),
                           "delta dxs (0..+6 h minus pre)": post.dxs.mean() - pre.dxs.mean(),
                           "delta q (0..+6 h minus pre)": post.q_crds.mean() - pre.q_crds.mean()})
    log(f"[T3c] rain onsets (after >= 6 dry hours): {len(onsets)}; with usable vapour: {len(rows_s)}")
else:
    # daily fallback: first day of each rain spell
    d = DAYC.copy(); rd = d.rain_day.fillna(0).values
    onsets = [i for i in range(3, len(d)) if rd[i] > 0 and rd[i - 1] == 0]
    lags = np.arange(-3, 4)
    for i in onsets:
        if i + 3 >= len(d):
            continue
        for v in [c for c in COMP_VARS if c in d]:
            seg = d[v].values[i - 3:i + 4] - np.nanmean(d[v].values[i - 3:i])
            rows_c.append(pd.DataFrame({"onset": d.date.iloc[i], "var": v, "lag_h": lags * 24, "anom": seg}))
        win = d.iloc[i - 1:i + 3][["d18O", "dD", "dxs", "q_crds"]].dropna()
        if len(win) >= 3 and win.d18O.std() > 0.05:
            sl, ic, rr, pp, se = stats.linregress(win.d18O, win.dD)
            rows_s.append({"onset": d.date.iloc[i], "n days": len(win), "slope dD/d18O": sl, "slope se": se, "r": rr,
                           "delta d18O (day0-1 minus pre)": d.d18O.iloc[i:i + 2].mean() - d.d18O.iloc[i - 3:i].mean(),
                           "delta dxs (day0-1 minus pre)": d.dxs.iloc[i:i + 2].mean() - d.dxs.iloc[i - 3:i].mean()})
    log(f"[T3c] daily fallback: {len(onsets)} rain spells")
T3C = pd.concat(rows_c, ignore_index=True) if rows_c else pd.DataFrame(columns=["onset", "var", "lag_h", "anom"])
T3D = pd.DataFrame(rows_s)
if len(T3D):
    log(f"[T3d] event slope dD/d18O: median {T3D['slope dD/d18O'].median():.1f} "
        f"(IQR {T3D['slope dD/d18O'].quantile(.25):.1f}-{T3D['slope dD/d18O'].quantile(.75):.1f}); "
        "~8 expected for equilibrium exchange, lower for evaporation-affected vapour")

if len(T3C):
    vv = [v for v in ["d18O", "dxs", "q_crds", "wind850"] if v in T3C["var"].unique()]
    fig, axs = plt.subplots(1, len(vv), figsize=(2.2 * len(vv), 2.4))
    rng = np.random.default_rng(SEED)
    for ax, v in zip(np.atleast_1d(axs), vv):
        P = T3C[T3C["var"] == v].pivot_table(index="onset", columns="lag_h", values="anom")
        mean = P.mean()
        bs = np.array([P.iloc[rng.integers(0, len(P), len(P))].mean().values for _ in range(500)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        ax.fill_between(P.columns, lo, hi, color="#9dc8f7", lw=0)
        ax.plot(P.columns, mean, color="#257de0", lw=2)
        ax.axvline(0, color=C_GREY, lw=0.8); ax.axhline(0, color=C_GREY, lw=0.8)
        ax.set_title(v, fontsize=8); ax.set_xlabel("hours from rain onset")
    np.atleast_1d(axs)[0].set_ylabel("change from pre-onset mean")
    fig.suptitle(f"Composite around {T3C.onset.nunique()} rain onsets (95 % bootstrap band)", fontsize=9)
    savefig(fig, "T3_rain_onset_composite")

# %% ------------------------------------------------------------------------------------------------
# TEST 4. Daily regression with variance partitioning (dominance analysis)
# ---------------------------------------------------------------------------------------------------
preds = [p for p in REG_PREDICTORS if p in DAYW and DAYW[p].notna().sum() > 20 and DAYW[p].std() > 0]
log(f"[T4] predictors available: {preds}")
rows_b, rows_d = [], []
for y in [t for t in REG_TARGETS if t in DAYW]:
    d = DAYW[[y] + preds].dropna()
    if len(d) < len(preds) + 10:
        log(f"     {y}: too few complete days ({len(d)})"); continue
    Z = (d[preds] - d[preds].mean()) / d[preds].std()
    yz = ((d[y] - d[y].mean()) / d[y].std()).values
    beta, se, r2 = ols_hac(yz, Z.values)
    V = vif(Z.values)
    dom = general_dominance(yz, Z.values)
    rng = np.random.default_rng(SEED); bs_dom, bs_beta = [], []
    for _ in range(N_BOOT_DOMINANCE):
        i = block_indices(len(d), BLOCK_DAYS, rng)
        Zi = Z.values[i]; yi = yz[i]
        if np.any(Zi.std(axis=0) == 0):
            continue
        bs_dom.append(general_dominance(yi, Zi))
        bs_beta.append(np.linalg.lstsq(np.column_stack([np.ones(len(i)), Zi]), yi, rcond=None)[0][1:])
    bs_dom, bs_beta = np.array(bs_dom), np.array(bs_beta)
    resid = yz - np.column_stack([np.ones(len(yz)), Z.values]) @ beta
    for k, p in enumerate(preds):
        rows_b.append({"target": y, "predictor": p, "std beta": beta[1 + k], "HAC se": se[1 + k],
                       "boot lo": np.percentile(bs_beta[:, k], 2.5), "boot hi": np.percentile(bs_beta[:, k], 97.5),
                       "VIF": V[k], "dominance (share of R2, %)": 100 * dom[k] / dom.sum() if dom.sum() > 0 else np.nan,
                       "dominance R2": dom[k], "dom lo": np.percentile(bs_dom[:, k], 2.5),
                       "dom hi": np.percentile(bs_dom[:, k], 97.5)})
    rows_d.append({"target": y, "n days": len(d), "R2": r2, "lag-1 autocorr of residual": lag1(resid),
                   "n_eff (Bretherton, residual)": len(d) * (1 - lag1(resid)) / (1 + lag1(resid))})
    top = sorted(zip(preds, dom), key=lambda t: -t[1])[:3]
    log(f"     {y}: R2 = {r2:.2f}, n = {len(d)}; largest shares: " +
        ", ".join(f"{p} {100 * w / dom.sum():.0f} %" for p, w in top))
T4_BETA, T4_FIT = pd.DataFrame(rows_b), pd.DataFrame(rows_d)

if len(T4_BETA):
    tg = T4_BETA.target.unique()
    fig, axs = plt.subplots(1, len(tg), figsize=(2.9 * len(tg), 0.35 * len(preds) + 1.2), sharey=True)
    for ax, y in zip(np.atleast_1d(axs), tg):
        s = T4_BETA[T4_BETA.target == y].set_index("predictor").reindex(preds)
        yy = np.arange(len(preds))
        ax.barh(yy, s["dominance R2"], color="#257de0", height=0.6)
        ax.errorbar(s["dominance R2"], yy, xerr=[(s["dominance R2"] - s["dom lo"]).clip(lower=0),
                                                 (s["dom hi"] - s["dominance R2"]).clip(lower=0)],
                    fmt="none", ecolor=C_INK, lw=0.8)
        ax.set_yticks(yy); ax.set_yticklabels(preds, fontsize=7); ax.invert_yaxis()
        fit = T4_FIT[T4_FIT.target == y].iloc[0]
        ax.set_title(f"{y} (R2 {fit.R2:.2f}, n {int(fit['n days'])})", fontsize=8)
        ax.set_xlabel("general dominance (R2 units)")
    fig.suptitle("Share of explained daily variance by mechanism proxy (95 % block-bootstrap)", fontsize=9)
    savefig(fig, "T4_dominance")

# %% ------------------------------------------------------------------------------------------------
# TEST 5. d-excess vs 850 hPa wind (Fig. 4b): partial correlations
# ---------------------------------------------------------------------------------------------------
rows = []
for scale, d, block in [("daily (14-20 LST)", DAYW, BLOCK_DAYS), ("hourly", H, BLOCK_DAYS * 24)]:
    for sub, m in [("Mar-May", None)] + [(MONTHS[k], k) for k in MONTHS]:
        dd = d if m is None else d[d.month == m]
        for cname, ctrl in PCOR_CONTROL_SETS.items():
            ctrl = [c for c in ctrl if c in dd and dd[c].notna().any()]
            if scale == "hourly" and any(c in HYS_VARS for c in ctrl):
                continue
            res = partial_r(dd, "wind850", "dxs", ctrl, block, n_boot=500 if scale == "hourly" else N_BOOT)
            rows.append({"scale": scale, "subset": sub, "controls": cname, **res})
T5 = pd.DataFrame(rows)
log("[T5] d-excess vs wind850, Mar-May, daily: " + "; ".join(
    f"{r.controls}: r = {r.r:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})" for _, r in
    T5[(T5.scale.str.startswith("daily")) & (T5.subset == "Mar-May")].iterrows()))

# TEST 6. delta-18O vs conditional instability (Fig. 4a), old and corrected, with partial r
rows = []
for scale, d, block in [("daily (all hours)", DAY, BLOCK_DAYS), ("hourly", H, BLOCK_DAYS * 24)]:
    for sub, m in [("Mar-May", None)] + [(MONTHS[k], k) for k in MONTHS]:
        dd = d if m is None else d[d.month == m]
        for xv in ["instab_old", "instab_new", "w_850", "ET_Wm2"]:
            if xv not in dd:
                continue
            for cname, ctrl in INSTAB_CONTROL_SETS.items():
                ctrl = [c for c in ctrl if c in dd and dd[c].notna().any()]
                if scale == "hourly" and any(c in HYS_VARS for c in ctrl):
                    continue
                res = partial_r(dd, xv, "d18O", ctrl, block, n_boot=500 if scale == "hourly" else N_BOOT)
                rows.append({"scale": scale, "subset": sub, "x": xv, "controls": cname, **res})
T6 = pd.DataFrame(rows)
log("[T6] r(daily d18O, corrected instability), no controls: " + ", ".join(
    f"{r.subset} {r.r:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})" for _, r in
    T6[(T6.scale.str.startswith("daily")) & (T6.x == "instab_new") & (T6.controls == "none")].iterrows()))

fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
for ax, (tab, title, xlab) in zip(axs, [(T5[T5.scale.str.startswith("daily")], "d-excess vs wind 850 hPa (daily)", "r"),
                                        (T6[(T6.scale.str.startswith("daily")) & (T6.x == "instab_new")],
                                         "delta-18O vs corrected instability (daily)", "r")]):
    subs = ["Mar-May"] + list(MONTHS.values()); ctrls = tab.controls.unique()
    for j, c in enumerate(ctrls):
        s = tab[tab.controls == c].set_index("subset").reindex(subs)
        y = np.arange(len(subs)) + (j - (len(ctrls) - 1) / 2) * 0.18
        col = ["#257de0", "#f47230", "#00b894", "#f2a600"][j % 4]
        ax.errorbar(s.r, y, xerr=[(s.r - s.lo).clip(lower=0), (s.hi - s.r).clip(lower=0)], fmt="o", ms=4, color=col, lw=1, label=c)
    ax.axvline(0, color=C_GREY, lw=0.8)
    ax.set_yticks(np.arange(len(subs))); ax.set_yticklabels(subs); ax.invert_yaxis()
    ax.set_title(title, fontsize=8); ax.set_xlabel("partial r (95 % block bootstrap)")
    ax.legend(frameon=False, fontsize=6, title="controls", title_fontsize=6)
savefig(fig, "T5_T6_partial_correlations")

# %% ------------------------------------------------------------------------------------------------
# 7. OUTPUT: Excel, summary text
# ---------------------------------------------------------------------------------------------------
SETTINGS = pd.DataFrame([
    ("vapour file", VAPOUR_XLSX), ("ERA5 file", MET_CSV), ("HYSPLIT", f"tdumps in {TRAJ_DIR}" if TRAJ_OK is True
                                                             else str(HYSPLIT_XLSX)),
    ("local shift ERA5", f"+{LOCAL_SHIFT_H} h"), ("arrival window (LST)", str(ARRIVAL_WINDOW)),
    ("episode reference window", f"{PRE_DAYS} days before"), ("thresholds", f"Z_ACTIVE {Z_ACTIVE}, Z_RESP {Z_RESP}, "
                                                                            f"Z_FLAT {Z_FLAT}, Z_CONTRA {Z_CONTRA}"),
    ("marine end-member", f"q {q_marine0:.1f} g/kg, dD {MARINE_dD}"), ("dry end-member", f"q {q_dry0:.2f}, dD {DRY_dD}"),
    ("bootstrap", f"{N_BOOT} moving-block resamples, {BLOCK_DAYS}-day blocks, seed {SEED}"),
    ("rain column", "hourly" if RAIN_IS_HOURLY else "daily flag"),
], columns=["item", "value"])
HYP_TABLE = pd.DataFrame([{"hypothesis": k, "name": v["name"],
                           "drivers (var, expected sign)": ", ".join(f"{a} {b:+d}" if isinstance(b, int) else f"{a} {b}"
                                                                     for a, b in v["drivers"]),
                           "responses": ", ".join(f"{a} {b:+d}" if isinstance(b, int) and b != 0 else
                                                  (f"{a} ~0" if b == 0 else f"{a} {b}") for a, b in v["responses"]),
                           "competitor flagged": ", ".join(a for a, _ in v["vetoes"]) or "-"}
                          for k, v in HYPOTHESES.items()])

xlsx = os.path.join(OUT_DIR, "section31_mechanism_tests.xlsx")
with pd.ExcelWriter(xlsx) as xw:
    SETTINGS.to_excel(xw, sheet_name="settings", index=False)
    HYP_TABLE.to_excel(xw, sheet_name="hypotheses_a_priori", index=False)
    T2_SUMMARY.to_excel(xw, sheet_name="T2_episode_outcomes", index=False)
    T2_VERDICT.to_excel(xw, sheet_name="T2_verdicts", index=False)
    T2_Z.to_excel(xw, sheet_name="T2_episode_changes_z", index=False)
    T1_SHARES.to_excel(xw, sheet_name="T1_dq_classes", index=False)
    T1_SENS.to_excel(xw, sheet_name="T1_endmember_sensitivity", index=False)
    T3A.to_excel(xw, sheet_name="T3a_rain_vs_ocean_reg", index=False)
    T3B.to_excel(xw, sheet_name="T3b_ocean_matched", index=False)
    T3D.to_excel(xw, sheet_name="T3d_event_slopes", index=False)
    (T3C.groupby(["var", "lag_h"]).anom.agg(["mean", "std", "count"]).reset_index()
     .to_excel(xw, sheet_name="T3c_onset_composite", index=False))
    T4_FIT.to_excel(xw, sheet_name="T4_fit", index=False)
    T4_BETA.to_excel(xw, sheet_name="T4_beta_dominance", index=False)
    T5.to_excel(xw, sheet_name="T5_dxs_wind_partial", index=False)
    T6.to_excel(xw, sheet_name="T6_d18O_instab_partial", index=False)
    DAY.to_excel(xw, sheet_name="daily_all_hours", index=False)
    DAYW.to_excel(xw, sheet_name="daily_arrival_window", index=False)
log(f"[7] workbook: {xlsx}")

with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("Section 3.1 mechanism tests (R1-14): run log\n" + "=" * 60 + "\n")
    f.write("\n".join(LOG) + "\n\n")
    f.write("Episode outcomes\n" + T2_SUMMARY.to_string(index=False) + "\n")
log("done:", OUT_DIR)


# %% ------------------------------------------------------------------------------------------------
# PART 2: linearity check for Tests 5 and 6 (runs after part 1 above; it reuses DAY, DAYW, H, partial_r, PCOR_CONTROL_SETS, INSTAB_CONTROL_SETS ...)
#
#  1. Spearman partial correlations: the same tests as T5/T6, on ranks (catches any monotonic relation).
#     Ranks are taken within each subset (month or Mar-May); same controls, same block bootstrap.
#  2. Residual scatter plots per month (what the partial correlation actually sees), for the supplement.
#  3. ONE pre-specified threshold test: d-excess residual (after RH850 + q + month) on days with
#     850 hPa wind >= 7 m/s vs < 7 m/s (smooth/rough regime, Merlivat & Jouzel 1979). No other cut-offs.
# Outputs go to OUT_DIR/linearity_check/.
# ---------------------------------------------------------------------------------------------------
LIN_DIR = os.path.join(OUT_DIR, "linearity_check"); os.makedirs(LIN_DIR, exist_ok=True)
WIND_THRESHOLD = 7.0     # m/s, fixed in advance

def ranked(d, cols):
    r = d.copy()
    for c in cols:
        r[c] = d[c].rank()
    return r

def both_partials(d, x, y, ctrl, block, n_boot):
    cols = [x, y] + ctrl
    dd = d[cols].dropna()
    p = partial_r(dd, x, y, ctrl, block, n_boot=n_boot)
    s = partial_r(ranked(dd, cols), x, y, ctrl, block, n_boot=n_boot)
    return p, s

rows = []
TESTS = [("T5", "wind850", "dxs", PCOR_CONTROL_SETS, DAYW, "daily (14-20 LST)"),
         ("T6", "instab_new", "d18O", INSTAB_CONTROL_SETS, DAY, "daily (all hours)")]
for tname, x, y, csets, d, scale in TESTS:
    for sub, m in [("Mar-May", None)] + [(MONTHS[k], k) for k in MONTHS]:
        dd = d if m is None else d[d.month == m]
        for cname, ctrl in csets.items():
            ctrl = [c for c in ctrl if c in dd and dd[c].notna().any()]
            p, s = both_partials(dd, x, y, ctrl, BLOCK_DAYS, N_BOOT)
            rows.append({"test": tname, "x": x, "y": y, "scale": scale, "subset": sub, "controls": cname,
                         "n": p["n"], "Pearson r": p["r"], "P lo": p["lo"], "P hi": p["hi"], "P p": p["p"],
                         "Spearman r": s["r"], "S lo": s["lo"], "S hi": s["hi"], "S p": s["p"],
                         "Spearman - Pearson": s["r"] - p["r"]})
LIN = pd.DataFrame(rows)
LIN["same conclusion"] = ((LIN["P lo"] > 0) == (LIN["S lo"] > 0)) & ((LIN["P hi"] < 0) == (LIN["S hi"] < 0))
log("[LIN] Pearson vs Spearman partial r (daily):")
for _, r in LIN.iterrows():
    log(f"     {r.test} {r.subset:8s} {r.controls:32s} Pearson {r['Pearson r']:+.2f} ({r['P lo']:+.2f} to {r['P hi']:+.2f})"
        f" | Spearman {r['Spearman r']:+.2f} ({r['S lo']:+.2f} to {r['S hi']:+.2f})"
        f"{'' if r['same conclusion'] else '   <-- DIFFERENT CONCLUSION'}")
log(f"     same conclusion in {LIN['same conclusion'].sum()} of {len(LIN)} rows; "
    f"largest |Spearman - Pearson| = {LIN['Spearman - Pearson'].abs().max():.2f}")

# 2. residual scatter plots per month (main control set of each test)
PLOT_SETS = [("wind850", "dxs", ["r_850", "q_crds"], DAYW, "wind 850 hPa | RH850, q", "d-excess | RH850, q"),
             ("instab_new", "d18O", ["f_ocean", "q_crds"], DAY, "instability | ocean, q", "delta-18O | ocean, q")]
fig, axs = plt.subplots(2, 3, figsize=(9, 5.6))
for i, (x, y, ctrl, d, xl, yl) in enumerate(PLOT_SETS):
    for j, m in enumerate(MONTHS):
        ax = axs[i, j]
        dd = d[d.month == m][[x, y] + ctrl].dropna()
        if len(dd) < 6:
            ax.set_visible(False); continue
        C = dd[ctrl].values
        rx, ry = residualise(dd[x].values, C), residualise(dd[y].values, C)
        ax.scatter(rx, ry, s=18, color=C_MONTH[m], edgecolor="white", lw=0.6)
        o = np.argsort(rx)
        if len(dd) >= 10:                       # running median, only to show shape (no fitting)
            k = max(3, len(dd) // 5)
            med = pd.Series(ry[o]).rolling(k, center=True, min_periods=2).median()
            ax.plot(rx[o], med, color=C_INK, lw=1.2)
        rr = LIN[(LIN.x == x) & (LIN.subset == MONTHS[m]) &
                 (LIN.controls == ("RH850 + q" if x == "wind850" else "ocean + q"))]
        if len(rr):
            ax.set_title(f"{MONTHS[m]}: Pearson {rr['Pearson r'].iloc[0]:+.2f}, Spearman {rr['Spearman r'].iloc[0]:+.2f}",
                         fontsize=7.5)
        ax.axhline(0, color=C_GREY, lw=0.6); ax.axvline(0, color=C_GREY, lw=0.6)
        ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl if j == 0 else "", fontsize=7)
fig.suptitle("Partial residuals by month (black: running median, shape only)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(LIN_DIR, "residual_scatter_by_month.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(LIN_DIR, "residual_scatter_by_month.pdf"), bbox_inches="tight"); plt.close(fig)

# 3. pre-specified wind threshold test
d = DAYW[["dxs", "wind850", "r_850", "q_crds", "month"]].dropna().reset_index(drop=True)
M = pd.get_dummies(d.month, prefix="m", drop_first=True).astype(float).values
d["dxs_resid"] = residualise(d.dxs.values, np.column_stack([d[["r_850", "q_crds"]].values, M]))
hi = d.wind850 >= WIND_THRESHOLD
THR = {"threshold m/s": WIND_THRESHOLD, "n days >= thr": int(hi.sum()), "n days < thr": int((~hi).sum()),
       "months of high-wind days": ", ".join(f"{MONTHS[k]} {v}" for k, v in d[hi].month.value_counts().sort_index().items())}
if hi.sum() >= 3 and (~hi).sum() >= 3:
    diff = d.dxs_resid[hi].mean() - d.dxs_resid[~hi].mean()
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(N_BOOT):
        a = d.dxs_resid[hi].values[rng.integers(0, hi.sum(), hi.sum())]
        b = d.dxs_resid[~hi].values[rng.integers(0, (~hi).sum(), (~hi).sum())]
        bs.append(a.mean() - b.mean())
    THR.update({"d-excess residual, high minus low wind (permil)": diff,
                "95% lo": np.percentile(bs, 2.5), "95% hi": np.percentile(bs, 97.5),
                "Mann-Whitney p": stats.mannwhitneyu(d.dxs_resid[hi], d.dxs_resid[~hi]).pvalue})
    log(f"[LIN] wind >= {WIND_THRESHOLD} m/s vs below: d-excess residual difference {diff:+.2f} permil "
        f"({THR['95% lo']:+.2f} to {THR['95% hi']:+.2f}), n = {hi.sum()} vs {(~hi).sum()} days; "
        f"high-wind days: {THR['months of high-wind days']}")
else:
    log(f"[LIN] too few days above {WIND_THRESHOLD} m/s ({hi.sum()}) for the threshold test")
THR = pd.DataFrame([THR])

with pd.ExcelWriter(os.path.join(LIN_DIR, "linearity_check.xlsx")) as xw:
    LIN.to_excel(xw, sheet_name="pearson_vs_spearman", index=False)
    THR.to_excel(xw, sheet_name="wind_threshold_7ms", index=False)
with open(os.path.join(LIN_DIR, "linearity_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(l for l in LOG if l.startswith("[LIN]") or l.startswith("     ")) + "\n")
log("[LIN] written to", LIN_DIR)


# %% [markdown]
# # Section 3.1 follow-up tests (R1-14, round 2)
#
# This part reuses H (hourly), DAY / DAYC (daily),
# met (ERA5), HYS (HYSPLIT daily), read_tdump, is_land_fn, partial_r, block_indices, ols_hac, verdict, T2_Z ...
#
# Every test below was written down BEFORE looking at its result:
#   F1  Manually curated segments, split by a PHYSICAL criterion (ocean-share jump, end of rain, wind regime),
#       never by the isotope pattern. For each pair of adjacent segments: step change of every proxy (hourly,
#       day-block bootstrap), and HYSPLIT values day by day.
#   F2  Within-segment wind vs d-excess, HOURLY, mean diurnal cycle removed first (so the day/night co-variation of
#       wind and humidity cannot pose as a wind effect), partial on RH850 and q; Pearson and Spearman.
#   F3  Rain: (a) epoch composite around the first day of each rain spell (days -3..+4): does recycling (ET, d18O,
#       excess over mixing) rise after rain in most events, not only 3-7 May? (b) before / rain day 1 / rain day 2+ /
#       after / other dry days, with and without ocean share.
#   F4  Instability: (a) interaction: is r(d18O, instability) stronger on moist days (rain in the last 3 days, or
#       q850 above median) than on dry days? (b) decomposition of theta-e(850) - theta-e(500) into a temperature term
#       and a moisture term, plus independent convection proxies (CAPE, OLR, w850, w700) - instead of controlling q.
#   F5  Trajectory geometry from the tdumps: path length (120 h, 48 h), mean speed, maximum distance from the site.
#       Sign tested, not assumed.
#   F6  Automatic change points (binary segmentation on daily d18O, d-excess, q) - CROSS-CHECK of the manual
#       segments only.
#   F7  H3 (subsidence) re-scored WITHOUT the d-excess requirement - a POST HOC rule change, justified physically
#       (the d-excess of subsiding air depends on its condensation history), reported next to the original.
#
# Outputs: OUT_DIR/followup/ (followup_tests.xlsx, followup_summary.txt, 4 figures).

# %% ------------------------------------------------------------------------------------------------
# F0. CONFIGURATION (edit segments here; keep the reason column honest)
# ---------------------------------------------------------------------------------------------------
FU_DIR = os.path.join(OUT_DIR, "followup"); os.makedirs(FU_DIR, exist_ok=True)
FLOG = []
def flog(*a):
    s = " ".join(str(x) for x in a); print(s); FLOG.append(s)

SEGMENTS = [
    # id,    start,        end,          physical reason for the boundary (NOT the isotope pattern)
    ("M11-14", "2023-03-11", "2023-03-14", "continental air, ocean share 0-10 %"),
    ("M15-18", "2023-03-15", "2023-03-18", "ocean share jumps to 27-67 %"),
    ("M23-25", "2023-03-23", "2023-03-25", "rain days 23 and 25 Mar"),
    ("M26-28", "2023-03-26", "2023-03-28", "first dry days after rain, ocean share 0-13 %"),
    ("A01-05", "2023-04-01", "2023-04-05", "850 hPa wind regime 4-9 m/s"),
    ("A06-10", "2023-04-06", "2023-04-10", "850 hPa wind regime < 3 m/s"),
    ("A11-17", "2023-04-11", "2023-04-17", "wind rises again"),
    ("Y01-07", "2023-05-01", "2023-05-07", "rain 1, 3, 4 May and following days"),
    ("Y08-10", "2023-05-08", "2023-05-10", "no rain, ocean share 0 %"),
    ("Y11-15", "2023-05-11", "2023-05-15", "wind rises, ocean share still 0-19 %"),
    ("Y16-31", "2023-05-16", "2023-05-31", "monsoon flow sets in (q > 13 g/kg)"),
]
PAIRS = [("M11-14", "M15-18"), ("M23-25", "M26-28"), ("A01-05", "A06-10"), ("A06-10", "A11-17"),
         ("Y01-07", "Y08-10"), ("Y08-10", "Y11-15"), ("Y11-15", "Y16-31")]
WIND_SEGMENTS = ["M11-14", "M15-18", "A01-05", "A06-10", "A11-17", "Y01-07", "Y08-10", "Y11-15", "Y16-31"]
STEP_VARS_H = [v for v in ["d18O", "dD", "dxs", "q_crds", "mix_resid", "wind850", "r_850", "instab_new", "w_850",
                           "w_700", "w_500", "pv_700", "ET_Wm2", "cape"] if v in H]
STEP_VARS_D = [v for v in ["f_ocean", "q_marine", "f_land_ml24", "f_far48", "descent24_m", "traj_rain72",
                           "uptake_RH"] if v in HYS]
EPOCH_LAGS = range(-3, 5)
EPOCH_VARS = [v for v in ["d18O", "dxs", "q_crds", "mix_resid", "ET_Wm2", "instab_new", "w_850", "f_ocean"] if v in DAYC]
MOIST_RAIN_DAYS = 3          # "moist" = rain on this day or the 2 days before
CP_MIN_SEG, CP_MAX_BREAKS = 3, 12
SITE = (24.65, 72.77)

def seg_mask_h(s, e):
    return (H.date >= pd.Timestamp(s)) & (H.date <= pd.Timestamp(e))

def boot_mean_diff(a, b, day_a, day_b, n_boot=N_BOOT, seed=SEED):
    """Difference of means b - a, resampling whole DAYS (hours of one day are not independent)."""
    rng = np.random.default_rng(seed)
    ua, ub = np.unique(day_a), np.unique(day_b)
    ga = {d: a[day_a == d] for d in ua}; gb = {d: b[day_b == d] for d in ub}
    bs = []
    for _ in range(n_boot):
        xa = np.concatenate([ga[d] for d in rng.choice(ua, len(ua))])
        xb = np.concatenate([gb[d] for d in rng.choice(ub, len(ub))])
        bs.append(np.nanmean(xb) - np.nanmean(xa))
    return np.nanmean(b) - np.nanmean(a), *np.nanpercentile(bs, [2.5, 97.5])

# %% ------------------------------------------------------------------------------------------------
# F1. Step changes between adjacent manual segments
# ---------------------------------------------------------------------------------------------------
SEG = {s[0]: s for s in SEGMENTS}
rows = []
for a, b in PAIRS:
    _, sa, ea, ra = SEG[a]; _, sb, eb, rb = SEG[b]
    ha, hb = H[seg_mask_h(sa, ea)], H[seg_mask_h(sb, eb)]
    for v in STEP_VARS_H:
        xa, xb = ha[[v, "date"]].dropna(), hb[[v, "date"]].dropna()
        if xa[v].size < 6 or xb[v].size < 6 or xa.date.nunique() < 2 or xb.date.nunique() < 2:
            continue
        d, lo, hi = boot_mean_diff(xa[v].values, xb[v].values, xa.date.values, xb.date.values)
        sd = H[v].std()
        rows.append({"pair": f"{a} -> {b}", "variable": v, "source": "hourly", "mean A": xa[v].mean(),
                     "mean B": xb[v].mean(), "B - A": d, "95% lo": lo, "95% hi": hi,
                     "B - A in season SD": d / sd if sd > 0 else np.nan, "days A": xa.date.nunique(),
                     "days B": xb.date.nunique(), "CI excludes 0": (lo > 0) or (hi < 0)})
    da = HYS[(HYS.date >= sa) & (HYS.date <= ea)]; db = HYS[(HYS.date >= sb) & (HYS.date <= eb)]
    for v in STEP_VARS_D:
        if da[v].notna().sum() and db[v].notna().sum():
            rows.append({"pair": f"{a} -> {b}", "variable": v, "source": "HYSPLIT daily",
                         "mean A": da[v].mean(), "mean B": db[v].mean(), "B - A": db[v].mean() - da[v].mean(),
                         "95% lo": np.nan, "95% hi": np.nan,
                         "B - A in season SD": (db[v].mean() - da[v].mean()) / HYS[v].std(),
                         "days A": da[v].notna().sum(), "days B": db[v].notna().sum(), "CI excludes 0": np.nan,
                         "values A": ", ".join(f"{x:.2f}" for x in da[v].dropna()),
                         "values B": ", ".join(f"{x:.2f}" for x in db[v].dropna())})
F1 = pd.DataFrame(rows)
flog("[F1] step changes between segments (hourly, CI from day resampling); |shift| >= 1 season SD shown:")
for p in F1.pair.unique():
    s = F1[(F1.pair == p) & (F1["B - A in season SD"].abs() >= 1)]
    flog(f"     {p}: " + ", ".join(f"{r.variable} {r['B - A']:+.2f}{'*' if r['CI excludes 0'] == True else ''}"
                              for _, r in s.iterrows()))
flog("     (* = 95 % CI excludes 0; HYSPLIT rows have no CI, values per day in the workbook)")

fig_vars = [v for v in ["d18O", "dxs", "q_crds", "wind850", "instab_new", "w_500", "ET_Wm2", "f_ocean",
                        "descent24_m"] if v in F1.variable.unique()]
fig, axs = plt.subplots(1, len(PAIRS), figsize=(1.9 * len(PAIRS), 0.32 * len(fig_vars) + 1.4), sharey=True)
for ax, (a, b) in zip(np.atleast_1d(axs), PAIRS):
    s = F1[F1.pair == f"{a} -> {b}"].set_index("variable").reindex(fig_vars)
    y = np.arange(len(fig_vars))
    col = ["#257de0" if c == True else C_GREY for c in s["CI excludes 0"]]
    ax.barh(y, s["B - A in season SD"], color=col, height=0.6)
    ax.axvline(0, color=C_INK, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(fig_vars, fontsize=7); ax.invert_yaxis()
    ax.set_title(f"{a}\n-> {b}", fontsize=7); ax.set_xlabel("shift (season SD)", fontsize=7)
fig.suptitle("Step change between adjacent segments (blue: hourly 95 % CI excludes 0; grey: not, or HYSPLIT daily)",
             fontsize=8)
fig.savefig(os.path.join(FU_DIR, "F1_segment_steps.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# %% ------------------------------------------------------------------------------------------------
# F2. Within-segment wind vs d-excess, hourly, diurnal cycle removed
# ---------------------------------------------------------------------------------------------------
HA = H.copy(); HA["hour"] = HA.time.dt.hour
for v in ["dxs", "wind850", "r_850", "q_crds", "d18O"]:
    if v in HA:
        HA[v + "_an"] = HA[v] - HA.groupby(["month", "hour"])[v].transform("mean")
rows = []
for sid in WIND_SEGMENTS:
    _, s, e, why = SEG[sid]
    d = HA[seg_mask_h(s, e)]
    for cname, ctrl in [("none", []), ("RH850 + q", ["r_850_an", "q_crds_an"])]:
        dd = d[["wind850_an", "dxs_an"] + ctrl].dropna()
        if len(dd) < 24:
            continue
        p = partial_r(dd, "wind850_an", "dxs_an", ctrl, 24, n_boot=1000)
        sp = partial_r(dd.rank(), "wind850_an", "dxs_an", ctrl, 24, n_boot=1000)
        rows.append({"segment": sid, "reason": why, "controls": cname, "n hours": p["n"], "days": d.date.nunique(),
                     "Pearson r": p["r"], "P lo": p["lo"], "P hi": p["hi"], "P p (n_eff)": p["p"],
                     "Spearman r": sp["r"], "S lo": sp["lo"], "S hi": sp["hi"], "n_eff": p["n_eff"]})
F2 = pd.DataFrame(rows)
flog("[F2] hourly wind vs d-excess inside segments, diurnal cycle removed, controls RH850 + q:")
for _, r in F2[F2.controls == "RH850 + q"].iterrows():
    flog(f"     {r.segment}: Pearson {r['Pearson r']:+.2f} ({r['P lo']:+.2f} to {r['P hi']:+.2f}), "
         f"Spearman {r['Spearman r']:+.2f}, {int(r['n hours'])} h, n_eff {r.n_eff:.0f}")

fig, ax = plt.subplots(figsize=(5.2, 0.35 * len(WIND_SEGMENTS) + 1))
for j, (c, col) in enumerate([("none", C_GREY), ("RH850 + q", "#257de0")]):
    s = F2[F2.controls == c].set_index("segment").reindex(WIND_SEGMENTS)
    y = np.arange(len(WIND_SEGMENTS)) + (j - 0.5) * 0.25
    ax.errorbar(s["Pearson r"], y, xerr=[(s["Pearson r"] - s["P lo"]).clip(lower=0),
                                         (s["P hi"] - s["Pearson r"]).clip(lower=0)],
                fmt="o", ms=4, color=col, lw=1, label=f"controls: {c}")
ax.axvline(0, color=C_INK, lw=0.6)
ax.set_yticks(np.arange(len(WIND_SEGMENTS))); ax.set_yticklabels(WIND_SEGMENTS); ax.invert_yaxis()
ax.set_xlabel("partial r, hourly, diurnal cycle removed (95 % day-block bootstrap)")
ax.set_title("Wind 850 hPa vs d-excess within segments", fontsize=9); ax.legend(frameon=False, fontsize=7)
fig.savefig(os.path.join(FU_DIR, "F2_wind_dxs_within_segments.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# %% ------------------------------------------------------------------------------------------------
# F3. Rain: epoch composite after rain, and before / during / after categories
# ---------------------------------------------------------------------------------------------------
rd = DAYC.rain_day.fillna(0).values if "rain_day" in DAYC else np.zeros(len(DAYC))
# a day without CRDS data still counts as a rain day if it is in Table S2
rd = np.array([1.0 if (dt.day in RAIN_DAYS.get(dt.month, [])) else r for dt, r in zip(DAYC.date, rd)])
DAYC["rain_s2"] = rd
spell_start = [i for i in range(len(rd)) if rd[i] > 0 and (i == 0 or rd[i - 1] == 0)]
rows = []
for i in spell_start:
    for v in EPOCH_VARS:
        pre = DAYC[v].values[max(0, i - 3):i]
        base = np.nanmean(pre) if np.isfinite(pre).sum() else np.nan
        for L in EPOCH_LAGS:
            j = i + L
            if 0 <= j < len(DAYC):
                rows.append({"spell start": DAYC.date.iloc[i].date(), "var": v, "lag day": L,
                             "value": DAYC[v].iloc[j], "anom": DAYC[v].iloc[j] - base})
F3A = pd.DataFrame(rows)
# per event: did recycling proxies rise after rain (days +1..+3 vs days -3..-1)?
ev = []
for sd_, g in F3A.groupby("spell start"):
    r = {"spell start": sd_}
    for v in EPOCH_VARS:
        x = g[(g["var"] == v) & g["lag day"].between(1, 3)].anom
        r[f"{v} after (d+1..+3 minus d-3..-1)"] = x.mean() if x.notna().any() else np.nan
    ev.append(r)
F3_EVENTS = pd.DataFrame(ev)
for v in ["ET_Wm2", "d18O", "mix_resid", "q_crds"]:
    c = f"{v} after (d+1..+3 minus d-3..-1)"
    if c in F3_EVENTS:
        x = F3_EVENTS[c].dropna()
        flog(f"[F3a] after rain, {v} rose in {int((x > 0).sum())} of {len(x)} spells (mean change {x.mean():+.2f})")

# categories
cat = np.full(len(DAYC), "other dry", dtype=object)
for i in range(len(DAYC)):
    if rd[i] > 0:
        cat[i] = "rain day 1" if (i == 0 or rd[i - 1] == 0) else "rain day 2+"
    elif i + 1 < len(DAYC) and rd[i + 1] > 0:
        cat[i] = "day before rain"
    elif i > 0 and rd[i - 1] > 0:
        cat[i] = "day after rain"
    elif i > 1 and rd[i - 2] > 0:
        cat[i] = "2nd day after rain"
DAYC["rain_cat"] = cat
CATS_ORDER = ["day before rain", "rain day 1", "rain day 2+", "day after rain", "2nd day after rain", "other dry"]
rows = []
for v in ["d18O", "dD", "dxs", "q_crds", "mix_resid"]:
    if v not in DAYC:
        continue
    d = DAYC[["date", "month", "rain_cat", v] + (["f_ocean"] if "f_ocean" in DAYC else [])].dropna(subset=[v])
    d = d.assign(anom=d[v] - d.groupby("month")[v].transform("mean"))       # within-month anomaly
    ref = d[d.rain_cat == "other dry"].anom.values
    rng = np.random.default_rng(SEED)
    for c in CATS_ORDER:
        x = d[d.rain_cat == c].anom.values
        if len(x) == 0:
            continue
        bs = [x[rng.integers(0, len(x), len(x))].mean() - ref[rng.integers(0, len(ref), len(ref))].mean()
              for _ in range(N_BOOT)] if c != "other dry" and len(x) > 1 else [np.nan]
        r = {"variable": v, "category": c, "n days": len(x), "mean within-month anomaly": x.mean(),
             "minus other dry": x.mean() - ref.mean() if c != "other dry" else 0.0,
             "95% lo": np.nanpercentile(bs, 2.5), "95% hi": np.nanpercentile(bs, 97.5)}
        rows.append(r)
    # with ocean share: category dummies + month FE + f_ocean
    if "f_ocean" in d:
        dd = d.dropna(subset=["f_ocean"])
        X = pd.get_dummies(dd.rain_cat).reindex(columns=CATS_ORDER[:-1], fill_value=0).astype(float)
        X = X.loc[:, X.sum() > 0]
        M = pd.get_dummies(dd.month, prefix="m", drop_first=True).astype(float)
        Xa = np.column_stack([X.values, M.values, dd.f_ocean.values])
        beta, se, r2 = ols_hac(dd[v].values, Xa)
        for k, c in enumerate(X.columns):
            rows.append({"variable": v, "category": c + " | with ocean share", "n days": int(X[c].sum()),
                         "minus other dry": beta[1 + k], "95% lo": beta[1 + k] - 1.96 * se[1 + k],
                         "95% hi": beta[1 + k] + 1.96 * se[1 + k]})
F3B = pd.DataFrame(rows)
s = F3B[(F3B.variable == "d18O") & ~F3B.category.str.contains("ocean")]
flog("[F3b] d18O, within-month anomaly minus other dry days: " +
     "; ".join(f"{r.category} {r['minus other dry']:+.2f} ({r['95% lo']:+.2f} to {r['95% hi']:+.2f}, n {r['n days']})"
               for _, r in s.iterrows() if r.category != "other dry"))

if len(F3A):
    vv = [v for v in ["d18O", "dxs", "ET_Wm2", "mix_resid"] if v in F3A["var"].unique()]
    fig, axs = plt.subplots(1, len(vv), figsize=(2.3 * len(vv), 2.4))
    rng = np.random.default_rng(SEED)
    for ax, v in zip(np.atleast_1d(axs), vv):
        P = F3A[F3A["var"] == v].pivot_table(index="spell start", columns="lag day", values="anom")
        for _, row in P.iterrows():
            ax.plot(P.columns, row.values, color=C_GREY, lw=0.6, alpha=0.6)
        bs = np.array([P.iloc[rng.integers(0, len(P), len(P))].mean().values for _ in range(500)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        ax.fill_between(P.columns, lo, hi, color="#9dc8f7", lw=0)
        ax.plot(P.columns, P.mean(), color="#257de0", lw=2)
        ax.axvline(0, color=C_INK, lw=0.6); ax.axhline(0, color=C_INK, lw=0.6)
        ax.set_title(v, fontsize=8); ax.set_xlabel("days from first rain day")
    np.atleast_1d(axs)[0].set_ylabel("change from days -3..-1")
    fig.suptitle(f"Rain spells (n = {len(spell_start)}): grey = each spell, blue = mean with 95 % band", fontsize=8)
    fig.savefig(os.path.join(FU_DIR, "F3_post_rain_epochs.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# %% ------------------------------------------------------------------------------------------------
# F4. Instability: moisture interaction, and decomposition instead of controlling q
# ---------------------------------------------------------------------------------------------------
# (b) decomposition. ln theta_e = ln theta + Lv r / (cp T). In K: instab ~ theta_e_mean * (d ln theta + d moist)
mm = met.copy()
for lev in (850, 500):
    T = mm[f"t_{lev}"]; qk = mm[f"q_{lev}"] / 1000.0; r = qk / (1 - qk)
    mm[f"lnth_{lev}"] = np.log(T * (1000.0 / lev) ** 0.286)
    mm[f"moist_{lev}"] = 2.5e6 * r / (1004.0 * T)
th_mean = 0.5 * (mm.thetae_850_new + mm.thetae_500_new)
mm["instab_temp_term"] = th_mean * (mm.lnth_850 - mm.lnth_500)       # dry static stability part (K), < 0 if stable
mm["instab_moist_term"] = th_mean * (mm.moist_850 - mm.moist_500)     # moisture part (K)
if "ttr" in mm:
    mm["OLR_Wm2"] = -mm.ttr / 3600.0
add = ["instab_temp_term", "instab_moist_term"] + [c for c in ["OLR_Wm2"] if c in mm]
E5b = mm[["time"] + add].copy(); E5b["time"] = E5b.time + pd.Timedelta(hours=LOCAL_SHIFT_H)
E5b["date"] = E5b.time.dt.normalize()
dayb = E5b.groupby("date")[add].mean().reset_index()
DI = DAYC.merge(dayb, on="date", how="left")
rows = []
for sub, m in [("Mar-May", None)] + [(MONTHS[k], k) for k in MONTHS]:
    d = DI if m is None else DI[DI.month == m]
    for xv in ["instab_new", "instab_temp_term", "instab_moist_term", "cape", "OLR_Wm2", "w_850", "w_700", "q_850"]:
        if xv not in d:
            continue
        dd = d[["d18O", xv, "month"]].dropna()
        if m is None:            # pooled: within-month anomalies, so the seasonal cycle does not drive r
            dd = dd.assign(**{c: dd[c] - dd.groupby("month")[c].transform("mean") for c in ["d18O", xv]})
        p = partial_r(dd, xv, "d18O", [], BLOCK_DAYS)
        sp = partial_r(dd.rank(), xv, "d18O", [], BLOCK_DAYS)
        rows.append({"subset": sub + (" (within-month anomalies)" if m is None else ""), "x": xv, "n": p["n"],
                     "Pearson r": p["r"], "P lo": p["lo"], "P hi": p["hi"], "Spearman r": sp["r"],
                     "S lo": sp["lo"], "S hi": sp["hi"]})
F4B = pd.DataFrame(rows)
flog("[F4b] r(daily d18O, x) by month: " + " | ".join(
    f"{sub}: " + ", ".join(f"{r.x} {r['Pearson r']:+.2f}" for _, r in F4B[F4B.subset == sub].iterrows())
    for sub in ["March", "April", "May"]))

# (a) interaction: moist vs dry days (two definitions fixed in advance), within-month anomalies
DI["rain_recent"] = pd.Series(rd).rolling(MOIST_RAIN_DAYS, min_periods=1).max().values
DI["q850_high"] = (DI.q_850 > DI.q_850.median()).astype(float) if "q_850" in DI else np.nan
rows = []
for flag in ["rain_recent", "q850_high"]:
    d = DI[["d18O", "instab_new", "month", flag]].dropna()
    d = d.assign(**{c: d[c] - d.groupby("month")[c].transform("mean") for c in ["d18O", "instab_new"]})
    for val, lab in [(1, "moist"), (0, "dry")]:
        s = d[d[flag] == val]
        p = partial_r(s, "instab_new", "d18O", [], BLOCK_DAYS)
        rows.append({"moisture flag": flag, "subset": lab, "n days": p["n"], "r": p["r"], "lo": p["lo"], "hi": p["hi"]})
    X = np.column_stack([d.instab_new, d[flag], d.instab_new * d[flag]])
    beta, se, _ = ols_hac(d.d18O.values, X)
    rows.append({"moisture flag": flag, "subset": "interaction term (instab x moist)", "n days": len(d),
                 "r": beta[3], "lo": beta[3] - 1.96 * se[3], "hi": beta[3] + 1.96 * se[3]})
    for k, mo in MONTHS.items():
        rows.append({"moisture flag": flag, "subset": f"{mo}: share of moist days", "n days": int((DI.month == k).sum()),
                     "r": DI.loc[DI.month == k, flag].mean()})
F4A = pd.DataFrame(rows)
for flag in ["rain_recent", "q850_high"]:
    s = F4A[F4A["moisture flag"] == flag].set_index("subset")
    flog(f"[F4a] {flag}: r(d18O, instability) moist {s.loc['moist', 'r']:+.2f} (n {s.loc['moist', 'n days']}) vs "
         f"dry {s.loc['dry', 'r']:+.2f} (n {s.loc['dry', 'n days']}); interaction "
         f"{s.loc['interaction term (instab x moist)', 'r']:+.3f} permil/K "
         f"({s.loc['interaction term (instab x moist)', 'lo']:+.3f} to {s.loc['interaction term (instab x moist)', 'hi']:+.3f})")

# %% ------------------------------------------------------------------------------------------------
# F5. Trajectory geometry from the tdumps
# ---------------------------------------------------------------------------------------------------
def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

GEO = pd.DataFrame()
if os.path.isdir(TRAJ_DIR):
    recs = []
    for f in sorted(f for f in glob.glob(os.path.join(TRAJ_DIR, "tdump*")) if os.path.isfile(f)):
        try:
            for g in read_tdump(f):
                g = g.sort_values("age").reset_index(drop=True)
                if len(g) != 121:
                    continue
                seg_km = hav_km(g.lat.values[:-1], g.lon.values[:-1], g.lat.values[1:], g.lon.values[1:])
                age_mid = 0.5 * (g.age.values[1:] + g.age.values[:-1])
                dist = hav_km(SITE[0], SITE[1], g.lat.values, g.lon.values)
                o = g[g.age == -120].iloc[0]
                recs.append({"date": g.loc[g.age == 0, "time"].iloc[0].normalize(),
                             "path_km_120h": seg_km.sum(), "path_km_48h": seg_km[age_mid >= -48].sum(),
                             "speed_kmh_48h": seg_km[age_mid >= -48].sum() / 48.0,
                             "max_dist_km": dist.max(), "origin_dist_km": dist[0],
                             "origin_lat": o.lat, "origin_lon": o.lon})
        except Exception as ex:
            flog("    ! skipped", os.path.basename(f), ex)
    GEO = pd.DataFrame(recs).groupby("date").mean().reset_index() if recs else GEO
rows = []
if len(GEO):
    DG = DAYC.merge(GEO, on="date", how="left")
    for xv in ["path_km_120h", "path_km_48h", "speed_kmh_48h", "max_dist_km"]:
        for yv in ["d18O", "dxs", "q_crds", "f_ocean"]:
            if yv not in DG:
                continue
            for sub, m in [("Mar-May (within-month anomalies)", None)] + [(MONTHS[k], k) for k in MONTHS]:
                d = DG[[xv, yv, "month"]].dropna()
                d = d if m is None else d[d.month == m]
                if m is None:
                    d = d.assign(**{c: d[c] - d.groupby("month")[c].transform("mean") for c in [xv, yv]})
                p = partial_r(d, xv, yv, [], BLOCK_DAYS); sp = partial_r(d.rank(), xv, yv, [], BLOCK_DAYS)
                rows.append({"x": xv, "y": yv, "subset": sub, "n": p["n"], "Pearson r": p["r"], "P lo": p["lo"],
                             "P hi": p["hi"], "Spearman r": sp["r"]})
    F5 = pd.DataFrame(rows)
    s = F5[(F5.x == "path_km_48h") & F5.subset.str.startswith("Mar-May")]
    flog("[F5] 48-h path length vs (within-month anomalies): " +
         ", ".join(f"{r.y} r = {r['Pearson r']:+.2f} ({r['P lo']:+.2f} to {r['P hi']:+.2f})" for _, r in s.iterrows()))
    for sid in ["M11-14", "M15-18", "M26-28", "A01-05", "A06-10", "Y08-10", "Y11-15", "Y16-31"]:
        _, s0, e0, _ = SEG[sid]
        g = GEO[(GEO.date >= s0) & (GEO.date <= e0)]
        if len(g):
            flog(f"     {sid}: 48-h path {g.path_km_48h.mean():.0f} km, 120-h path {g.path_km_120h.mean():.0f} km, "
                 f"origin {g.origin_lat.mean():.1f}N {g.origin_lon.mean():.1f}E")
else:
    F5 = pd.DataFrame(); flog("[F5] no tdumps: trajectory geometry skipped")

# %% ------------------------------------------------------------------------------------------------
# F6. Automatic change points (cross-check only)
# ---------------------------------------------------------------------------------------------------
cpv = [v for v in ["d18O", "dxs", "q_crds"] if v in DAYC]
Z = DAYC[["date"] + cpv].dropna().reset_index(drop=True)
Zs = ((Z[cpv] - Z[cpv].mean()) / Z[cpv].std()).values
def seg_cost(a, b):
    x = Zs[a:b]; return ((x - x.mean(axis=0)) ** 2).sum()
pen = 2 * len(cpv) * np.log(len(Zs))          # BIC-type penalty per break
breaks, segs = [], [(0, len(Zs))]
while len(breaks) < CP_MAX_BREAKS:
    best = None
    for (a, b) in segs:
        for t in range(a + CP_MIN_SEG, b - CP_MIN_SEG + 1):
            gain = seg_cost(a, b) - seg_cost(a, t) - seg_cost(t, b)
            if best is None or gain > best[0]:
                best = (gain, a, b, t)
    if best is None or best[0] < pen:
        break
    _, a, b, t = best
    segs.remove((a, b)); segs += [(a, t), (t, b)]; breaks.append(t)
CP = pd.DataFrame({"break before": [Z.date.iloc[t].date() for t in sorted(breaks)]})
manual_starts = sorted({pd.Timestamp(s[1]) for s in SEGMENTS})
CP["nearest manual boundary"] = [min(manual_starts, key=lambda m: abs((pd.Timestamp(d) - m).days)).date()
                                 for d in CP["break before"]]
CP["days apart"] = [(pd.Timestamp(a) - pd.Timestamp(b)).days for a, b in zip(CP["break before"],
                                                                             CP["nearest manual boundary"])]
flog("[F6] automatic breaks (d18O, d-excess, q): " +
     ", ".join(f"{r['break before']:%d %b} ({r['days apart']:+d} d from manual)" for _, r in CP.iterrows()))

# %% ------------------------------------------------------------------------------------------------
# F7. H3 without the d-excess requirement (post hoc, reported next to the original)
# ---------------------------------------------------------------------------------------------------
HYPOTHESES["H3_no_dxs"] = dict(name="Subsidence (no d-excess requirement, post hoc)",
                               drivers=HYPOTHESES["H3"]["drivers"], responses=[("q_crds", -1), ("d18O", -1)],
                               vetoes=[])
rows = []
for _, row in T2_Z.iterrows():
    row = row.to_dict()
    for hk in ["H3", "H3_no_dxs"]:
        v, sc, nt = verdict(row, hk)
        rows.append({"episode": row["episode"], "label": row["label"], "rule": hk, "verdict": v, "evidence": nt})
F7 = pd.DataFrame(rows).pivot_table(index=["episode", "label"], columns="rule", values="verdict", aggfunc="first")
F7 = F7.reset_index()
ch = F7[F7["H3"] != F7["H3_no_dxs"]]
flog("[F7] H3 verdict changes without the d-excess requirement: " +
     (", ".join(f"{r.episode} {r.label}: {r['H3']} -> {r['H3_no_dxs']}" for _, r in ch.iterrows()) or "none"))
del HYPOTHESES["H3_no_dxs"]

# %% ------------------------------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------------------------------
with pd.ExcelWriter(os.path.join(FU_DIR, "followup_tests.xlsx")) as xw:
    pd.DataFrame(SEGMENTS, columns=["id", "start", "end", "physical reason"]).to_excel(xw, sheet_name="segments", index=False)
    F1.to_excel(xw, sheet_name="F1_segment_steps", index=False)
    F2.to_excel(xw, sheet_name="F2_wind_dxs_hourly", index=False)
    F3_EVENTS.to_excel(xw, sheet_name="F3a_post_rain_events", index=False)
    F3A.to_excel(xw, sheet_name="F3a_epoch_long", index=False)
    F3B.to_excel(xw, sheet_name="F3b_rain_categories", index=False)
    F4A.to_excel(xw, sheet_name="F4a_instab_moisture", index=False)
    F4B.to_excel(xw, sheet_name="F4b_instab_decomposition", index=False)
    if len(F5): F5.to_excel(xw, sheet_name="F5_traj_geometry", index=False)
    if len(GEO): GEO.to_excel(xw, sheet_name="F5_geometry_daily", index=False)
    CP.to_excel(xw, sheet_name="F6_change_points", index=False)
    F7.to_excel(xw, sheet_name="F7_H3_rule_variant", index=False)
with open(os.path.join(FU_DIR, "followup_summary.txt"), "w", encoding="utf-8") as f:
    f.write("Section 3.1 follow-up tests\n" + "=" * 40 + "\n" + "\n".join(FLOG) + "\n")
flog("[F] written to", FU_DIR)
