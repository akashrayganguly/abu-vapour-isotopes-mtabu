# %% [markdown]
# # Mt Abu: evaporation / transpiration partitioning with advected-vapour correction,
# # Craig–Gordon evaporation end-member and Monte Carlo uncertainty
#
# Answers R1-5, R1-6, R1-7 and R2-1, R2-3, R2-4, R2-10 (mixing-model part of the revision).
#
# What it does, in order:
#  1. Hourly → monthly DAYTIME vapour means (SI table: mean, SD, n, % valid hours, % hours in extrapolated ppm bins).
#  2. ERA5 T and RH at Nakki-lake height (~1200 m, ln-p interpolation between 900 and 850 hPa).
#  3. Advected fraction f_A (HYSPLIT v2, ocean, q-weighted, bootstrap CI); optional far-land variants from the tdumps.
#  4. Isotopic composition of advected vapour δ_A:
#       MAIN – TROPESS AIRS-Aqua L2 HDO at ~825 hPa (≈ site altitude), anchored to the CRDS:
#              δD_A = δD_CRDS,Abu + (δD_sat,region − δD_sat,Abu); δ18O_A from δD_A and a d-excess range;
#              ±10 ‰ δD uniform-bias error + sampling SE propagated in the Monte Carlo
#       Supplement – dry-day regression on HYSPLIT advected fraction; marine closure equation (Merlivat & Jouzel 1979)
#              at HYSPLIT ocean-uptake points; Ahmedabad Mar–May surface vapour and the same lifted to 2 km
#  5. Remove advected vapour: δ_ET = (δ_obs − f_A·δ_A)/(1 − f_A)
#  6. Evaporation end-member two ways:
#       S1 (MAIN) – published geometry (equilibrium vapour + kinetic line of slope 0.88–1, Horita & Wesolowski 1994)
#       CG (supplement / response letter) – Craig–Gordon (Gibson et al. 2016 form), n ∈ [0.5, 1]
#  7. Transpiration end-member: groundwater (Mar), Nakki lake (May), interpolated (Apr) + root-zone enrichment
#  8. Monte Carlo (common random numbers across all sensitivity rows) → median and 95 % interval
#  9. Sensitivity table (published numbers = row 0), Spearman tornado, figures, Excel + methods text.
#
# Run top to bottom in Jupyter. Only edit Section 0. Every assumption is in Section 0 and is written to the Excel.

# %% ------------------------------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------------------------------
import os, glob, re, json, warnings, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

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
VAPOUR_XLSX  = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
MET_CSV      = os.path.join(BASE_DIR, "Press_2023_", "Met_abu_.csv")   # ERA5 pressure levels (UTC), grid-mean
P900_DIR     = os.path.join(BASE_DIR, "900_950hPa")             # ERA5 netCDFs with the 900 hPa level (as in the utccorr notebook)
SST_NC       = os.path.join(BASE_DIR, "sst_abu.nc")             # ERA5 single levels: sst, t2m, d2m, u10, v10 (UTC)
AHMD_CSV     = os.path.join(BASE_DIR, "dmc_dmpt.csv")           # Ahmedabad / Hyderabad / Roorkee vapour
TRAJ_DIR     = os.path.join(BASE_DIR, "traj", "traj")           # tdump files (optional: far-land variants + closure at uptake points)
TROPESS_NPZ  = os.path.join(BASE_DIR, "tropess", "tropess_hdo_MarMay2023_subset.npz")  # or tropess_hdo_subset.npz
HYSPLIT_XLSX = None   # None = search BASE_DIR for "*ocean_land_v2*.xlsx"; or give the full path
OUT_DIR      = os.path.join(BASE_DIR, "mixing_model_revision")

YEAR = 2023
MONTHS = {"Mar": 3, "Apr": 4, "May": 5}
LOCAL_SHIFT_H = 5          # ERA5 UTC -> local clock of the vapour file (same +5 h as the utccorr notebook)
DAY_HOURS = (6, 18)        # daytime window, inclusive, local clock (published choice)

# Rain days, Supplementary Table S2 (day of month)
RAIN_DAYS = {3: [5, 6, 7, 8, 9, 19, 20, 23, 25, 30, 31], 4: [1, 29], 5: [1, 3, 4, 27, 29, 31]}

# CRDS analytical uncertainty
CRDS_PREC = {"18O": 0.05, "D": 0.5}   # random, per 15-min/hourly value (Padhya et al.) – quoted in main text
CRDS_SYS  = {"18O": 0.25, "D": 1.0}   # systematic calibration/accuracy bound, one offset per Monte Carlo draw
CAL_RANGE_PPM = (10000, 30000)        # range bracketed by standards; outside = extrapolated (sys term doubled)

# Source waters (only composite means available)
GW_MAR   = {"18O": -5.20, "D": -35.30}   # 3 hand-pump samples, March 2023 (pooled)
LAKE_JUN = {"18O": -3.62, "D": -28.75}   # Nakki lake, early June 2023 (1 sample)
SRC_SD_18O   = 0.5      # assumed natural + analytical spread of each composite (δ18O, ‰)
SRC_SD_D_RES = 2.0      # residual δD spread around an LMWL-coherent shift (δD = mean + 8·Δ18O + N(0, this))
APR_W_RANGE  = (0.25, 0.75)   # April source = w·GW + (1−w)·lake, w ~ U(range)
ROOTZONE_ENRICH = (0.0, 0.0)  # MAIN: transpiration = source water (no root-zone enrichment); 0–2 ‰ tested as a supplement row
EVAP_LINE_SLOPE = 5.0         # δD/δ18O slope along which root-zone enrichment acts
POOL_SOLVE_X  = np.arange(0.0, 15.01, 0.05)   # 'pool solved' case: enrichment of the evaporating pool searched, Δ18O ‰
POOL_LEL_SLOPE = 5.0                          # local evaporation line slope along which the pool is enriched
LAKE_POOL_SD_18O = 1.5        # 'evaporating pool = Nakki lake' variant: wide σ (Padhya et al.: −8 to +0.7 ‰ in 2023)

# Lake meteorology (Craig–Gordon)
LAKE_ELEV_M = 1200.0
T_ERR_K   = 1.5                # ERA5 grid-mean air T error at the lake (1σ, K)
RH_ERR    = 5.0                # ERA5 RH error (1σ, % absolute)
TW_MINUS_TA = (-2.0, 2.0)      # water-surface T − air T, U(range) K
N_RANGE   = (0.5, 1.0)         # turbulence exponent n: 0.5 open water … 1 fully diffusive (soil)
CK = {"18O": 28.5, "D": 25.1}  # (1 − Di/D)·1000, Merlivat (1978)

# Marine closure equation
SEAWATER = {"18O": (0.8, 0.3), "D": (5.0, 2.0)}   # northern Arabian Sea surface water (mean, 1σ) – assumption, cite
CLOSURE_METHOD_SD = {"18O": 1.0, "D": 8.0}        # extra 1σ for closure-model error (no rainout/mixing en route)

# Published (original manuscript) inputs, for row 0
PUB_EPS = {3: (9.49, 81.6), 4: (9.21, 77.2), 5: (9.05, 75.1)}
PUB_FT  = {3: 38.0, 4: 30.0, 5: 41.0}             # % of recycled
PUB_FTOT = {3: 29.0, 4: 24.0, 5: 32.0}            # % of total

# Padhya et al. Table S3 Arabian Sea % (sensitivity row)
PADHYA_FA = {3: 15.0, 4: 23.0, 5: 36.0}

# Ahmedabad surface vapour lifted to the advection height (sensitivity): vapour depletes with height
LIFT_GRAD_18O = 1.5        # ‰ per km in δ18O (lower-troposphere gradient, typical 1–2 ‰/km); δ2H shifted by 8×
LIFT_DZ_KM    = (2000 - 52) / 1000

# TROPESS δ_A (MAIN). Boxes: (lat_min, lat_max, lon_min, lon_max, land_flag or None)
TRO_ABU_BOX = (23.65, 25.65, 71.77, 73.77, None)          # 2°×2° around Gurushikhar (same as the TES figure)
TRO_REGIONS = {"region":    (18.0, 30.0, 60.0, 73.0, None),   # MAIN: regional box around Abu (Arabian Sea + NW India)
               "NW land":   (23.0, 30.0, 66.0, 72.0, 1),
               "NE Arabian Sea": (15.0, 23.0, 60.0, 70.0, 0),
               "Arabia/Iran": (22.0, 32.0, 45.0, 60.0, 1)}
TRO_P_HPA, TRO_P_TOL = 825.0, 30.0       # level nearest 825 hPa (≈ 1.7 km, site altitude)
TRO_R_STD = 3.1152e-4                    # 2 × VSMOW D/H
TRO_BIAS_SD_D = 10.0                     # 1σ (‰ δD) for a non-uniform retrieval bias between Abu and the region
TRO_DXS_ALT = 10.0                       # δ18O_A uses d-excess ~ U(between Abu's monthly d-excess and this value)

KIN_SLOPE = (0.88, 1.0)   # S1 kinetic-line slope ~U(range): 0.88 = CkD/Ck18 = 25.1/28.5 (Merlivat 1978), 1.0 = published
FARLAND_CUTOFFS_H = [24, 48, 72]   # land uptake older than this counts as advected (variant)
N_MC   = 10000
N_BOOT = 2000
SEED   = 42
WLS_SD = {"18O": 1.0, "D": 8.0}    # weights for the joint δ18O+δD solve of f_T (scale ~ GMWL slope)

os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "figure.dpi": 110, "savefig.dpi": 300})
ISO = ["18O", "D"]

# %% ------------------------------------------------------------------------------------------------
# 1. VAPOUR DATA → hourly → monthly daytime statistics (SI table)
# ---------------------------------------------------------------------------------------------------
raw = pd.read_excel(VAPOUR_XLSX)
raw = raw.rename(columns={"18O": "raw_18O", "dD": "raw_dD", "PPM": "PPM_raw"})
raw = raw.rename(columns={"Date": "time", "PPM.1": "ppm", "Corr_18O": "d18O", "Corr_dD": "dD"})
raw["RAIN"] = raw["RAIN"].fillna(0) if "RAIN" in raw else 0
raw = raw.dropna(subset=["d18O", "dD", "ppm"])
raw["time"] = pd.to_datetime(raw["time"])
raw["extrap"] = (raw.ppm < CAL_RANGE_PPM[0]) | (raw.ppm > CAL_RANGE_PPM[1])

def hourly(df):
    h = df.set_index("time")[["d18O", "dD", "ppm", "extrap"]].resample("h").mean()
    h["n_sub"] = df.set_index("time")["d18O"].resample("h").count()
    return h.dropna(subset=["d18O"]).reset_index()

HR_ALL  = hourly(raw)
HR_CAL  = hourly(raw[~raw.extrap])          # 'drop extrapolated-ppm' variant

def month_mask(t, m, published=False):
    if not published:
        return (t.dt.year == YEAR) & (t.dt.month == m)
    last = {3: 31, 4: 30, 5: 31}[m]           # replicates the notebook filter (> 'YYYY-MM-01', < 'YYYY-MM-last')
    return (t > f"{YEAR}-{m:02d}-01") & (t < f"{YEAR}-{m:02d}-{last}")

def obs_stats(hours=DAY_HOURS, drop_extrap=False, published=False, apr_before20=False):
    """Monthly daytime vapour means (+ SD, n) and the daily dry/rain table used for the δ_A regression."""
    h = (HR_CAL if drop_extrap else HR_ALL).copy()
    if hours is not None:
        h = h[(h.time.dt.hour >= hours[0]) & (h.time.dt.hour <= hours[1])]
    out = {}
    for name, m in MONTHS.items():
        s = h[month_mask(h.time, m, published)]
        if apr_before20 and m == 4:
            s = s[s.time.dt.day < 20]
        daily = s.groupby(s.time.dt.date)[["d18O", "dD"]].mean()
        n_possible = pd.Period(f"{YEAR}-{m:02d}").days_in_month * ((hours[1] - hours[0] + 1) if hours else 24)
        out[m] = dict(month=name, d18O=s.d18O.mean(), dD=s.dD.mean(), dxs=(s.dD - 8 * s.d18O).mean(),
                      sd18O_hourly=s.d18O.std(), sdD_hourly=s.dD.std(),
                      sd18O_daily=daily.d18O.std(), sdD_daily=daily.dD.std(),
                      n_hours=len(s), n_days=len(daily), pct_valid_hours=100 * len(s) / n_possible,
                      pct_extrap=100 * s.extrap.mean(), mean_ppm=s.ppm.mean())
    st = pd.DataFrame(out).T
    d = h[h.time.dt.month.isin(MONTHS.values())]
    day = d.groupby(d.time.dt.normalize()).agg(d18O=("d18O", "mean"), dD=("dD", "mean"), n=("d18O", "size")).reset_index()
    day = day[day.n >= 6].rename(columns={"time": "date"})
    day["month"] = day.date.dt.month
    day["rain_day"] = [dt.day in RAIN_DAYS.get(dt.month, []) for dt in day.date]
    return st, day

OBS, DAILY = obs_stats()
OBS_ALLHOURS, _ = obs_stats(hours=None)
SI_TABLE = OBS[["month", "d18O", "dD", "dxs", "sd18O_hourly", "sdD_hourly", "n_hours", "n_days",
                "pct_valid_hours", "pct_extrap", "mean_ppm"]].copy()
print("Monthly DAYTIME vapour means (SI table):")
print(SI_TABLE.astype({c: float for c in SI_TABLE.columns if c != "month"}).round(2).to_string())

# %% ------------------------------------------------------------------------------------------------
# 2. ERA5 T and RH at lake height (ln-p interpolation 900 → 850 hPa), daytime monthly means
# ---------------------------------------------------------------------------------------------------
met = pd.read_csv(MET_CSV)
met["time"] = pd.to_datetime(met["time"])

def load_900(path=P900_DIR):
    try:
        import xarray as xr
    except ImportError:
        return None
    files = sorted(glob.glob(os.path.join(path, "*"))) if os.path.isdir(path) else []
    parts = []
    for f in files:
        try:
            ds = xr.open_dataset(f)
        except Exception:
            continue
        if "pressure_level" in ds.coords:
            pl = np.atleast_1d(ds["pressure_level"].values)
            if 900 not in pl:
                continue
            if ds["pressure_level"].ndim == 1:
                ds = ds.sel(pressure_level=900)
        keep = [v for v in ("t", "r") if v in ds.data_vars]
        if not keep:
            continue
        tname = "valid_time" if "valid_time" in ds.coords else "time"
        df = ds[keep].mean(dim=["latitude", "longitude"]).to_dataframe().reset_index()
        parts.append(df.rename(columns={tname: "time"})[["time"] + keep])
    if not parts:
        return None
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on="time", how="outer", suffixes=("", "_dup"))
        for v in ("t", "r"):
            if v + "_dup" in out:
                out[v] = out[v].fillna(out.pop(v + "_dup"))
    return out.rename(columns={"t": "t_900", "r": "r_900"}).groupby("time").mean().reset_index()

P900 = load_900()
if P900 is not None and {"t_900", "r_900"}.issubset(P900.columns):
    met = met.merge(P900, on="time", how="left")
    HAVE_900 = met["t_900"].notna().mean() > 0.9
else:
    HAVE_900 = False
print(f"900 hPa T/RH available: {HAVE_900}")

met["time_local"] = met["time"] + pd.Timedelta(hours=LOCAL_SHIFT_H)
P_LAKE = 1013.25 * (1 - 2.25577e-5 * LAKE_ELEV_M) ** 5.25588          # ISA pressure at 1200 m ≈ 878 hPa
W_850 = np.log(900 / P_LAKE) / np.log(900 / 850)                       # ln-p weight on 850 hPa
Z850_ISA = 44330.8 * (1 - (850 / 1013.25) ** 0.190263)                 # ≈ 1457 m

def lake_met(source="interp", hours=DAY_HOURS):
    m = met.copy()
    if hours is not None:
        m = m[(m.time_local.dt.hour >= hours[0]) & (m.time_local.dt.hour <= hours[1])]
    if source == "interp" and HAVE_900:
        T = (1 - W_850) * m.t_900 + W_850 * m.t_850
        RH = (1 - W_850) * m.r_900 + W_850 * m.r_850
    elif source in ("interp", "850"):      # fallback / variant: 850 hPa with dry-ish lapse adjustment to 1200 m
        T = m.t_850 + 0.0065 * (Z850_ISA - LAKE_ELEV_M)
        RH = m.r_850
    elif source == "pub1000_850":          # published: mean of 1000 and 850 hPa
        T = 0.5 * (m.t_1000 + m.t_850)
        RH = 0.5 * (m.r_1000 + m.r_850)
    m = m.assign(T=T, RH=RH)
    out = {}
    for name, mo in MONTHS.items():
        s = m[(m.time_local.dt.year == YEAR) & (m.time_local.dt.month == mo)]
        out[mo] = dict(T=s["T"].mean(), RH=s["RH"].clip(1, 100).mean())
    return pd.DataFrame(out).T

LAKE_MET = lake_met()
print(f"Lake-level met (daytime, {'900/850 interp' if HAVE_900 else '850 hPa + lapse (NO 900 hPa FOUND)'}):")
print(LAKE_MET.round(2).to_string())

# %% ------------------------------------------------------------------------------------------------
# 3. Fractionation, Craig–Gordon, closure-equation functions
# ---------------------------------------------------------------------------------------------------
def alpha_lv(T, iso):
    """Equilibrium liquid/vapour fractionation factor α (>1), Horita & Wesolowski (1994). T in K."""
    T = np.asarray(T, float)
    if iso == "18O":
        l = -7.685 + 6.7123e3 / T - 1.6664e6 / T**2 + 0.35041e9 / T**3
    else:
        l = 1158.8 * T**3 / 1e9 - 1620.1 * T**2 / 1e6 + 794.84 * T / 1e3 - 161.04 + 2.9992e9 / T**3
    return np.exp(l / 1000.0)

def es_hpa(T):
    Tc = np.asarray(T, float) - 273.15
    return 6.112 * np.exp(17.67 * Tc / (Tc + 243.5))

def eq_vapour(dL, T, iso):
    """Vapour in isotopic equilibrium with liquid dL (‰) at T (K)."""
    return (dL + 1000.0) / alpha_lv(T, iso) - 1000.0

def craig_gordon(dL, dA, T_w, h, n, iso):
    """δE (‰), Gibson et al. (2016) form of Craig & Gordon (1965). h normalised to water-surface T; θ = 1."""
    a = alpha_lv(T_w, iso)
    eps_eq = (a - 1.0) * 1000.0
    eps_k = n * (1.0 - h) * CK[iso]
    return ((dL - eps_eq) / a - h * dA - eps_k) / (1.0 - h + eps_k / 1000.0)

def closure_vapour(sst, h, u, d_sw, iso):
    """Merlivat & Jouzel (1979) closure: marine vapour (‰). h = RH normalised to SST, u = 10 m wind (m/s)."""
    k18 = np.where(u < 7.0, 6.0, 0.285 * u + 0.82)
    k = k18 if iso == "18O" else 0.88 * k18
    a = alpha_lv(sst, iso)
    return ((1 + d_sw / 1000.0) / a * (1 - k / 1000.0) / (1 - k / 1000.0 * h) - 1.0) * 1000.0

def slope1_fT(E18, ED, T18, TD, P18, PD, k=1.0):
    """Published geometry: intersection of the kinetic line (slope k) through P with line E–T; f_T = (x*−xE)/(xT−xE)."""
    m = (TD - ED) / (T18 - E18)
    c = ED - m * E18
    ck = PD - k * P18
    xs = (ck - c) / (m - k)
    return (xs - E18) / (T18 - E18)

def joint_fT(E18, ED, T18, TD, P18, PD):
    """Two-isotope weighted least-squares mixing fraction of T, plus the single-isotope solutions."""
    w18, wD = 1 / WLS_SD["18O"]**2, 1 / WLS_SD["D"]**2
    t18, tD, d18, dD = T18 - E18, TD - ED, P18 - E18, PD - ED
    f = (w18 * d18 * t18 + wD * dD * tD) / (w18 * t18**2 + wD * tD**2)
    return f, d18 / t18, dD / tD

# %% ------------------------------------------------------------------------------------------------
# 4. HYSPLIT advected fraction (f_A) – xlsx, plus optional tdump-based variants and ocean-uptake points
# ---------------------------------------------------------------------------------------------------
if HYSPLIT_XLSX is None:
    hits = sorted(glob.glob(os.path.join(BASE_DIR, "**", "*ocean_land_v2*.xlsx"), recursive=True))
    if not hits:
        raise FileNotFoundError("HYSPLIT v2 xlsx not found under BASE_DIR – set HYSPLIT_XLSX.")
    HYSPLIT_XLSX = hits[0]
print("HYSPLIT file:", HYSPLIT_XLSX)

def _ci(s):
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*", str(s))]
    return (v[0], v[1]) if len(v) >= 2 else (np.nan, np.nan)

def fa_from_sheet(sheet, col_val, col_unc):
    t = pd.read_excel(HYSPLIT_XLSX, sheet_name=sheet)
    out = {}
    for name, mo in MONTHS.items():
        row = t[t["period"].astype(str).str.startswith({3: "March", 4: "April", 5: "May"}[mo])].iloc[0]
        lo, hi = _ci(row[col_unc])
        out[mo] = dict(f=row[col_val] / 100, sd=(hi - lo) / 100 / 3.92,
                       q_abu=row["mean q at Abu (g/kg)"], n_days=row["n days"])
    return pd.DataFrame(out).T

FA_MAIN   = fa_from_sheet("periods_(ii)_q-weighted", "Ocean % (ii) q-weighted", "Ocean (ii) unc.")
FA_SIMPLE = fa_from_sheet("periods_(i)_simple", "Ocean % (i) simple", "Ocean (i) unc.")
FA_PADHYA = FA_MAIN.copy(); FA_PADHYA["f"] = [PADHYA_FA[m] / 100 for m in FA_PADHYA.index]
W_MONTH = (FA_MAIN.q_abu * FA_MAIN.n_days).astype(float)        # amount weights for the Mar–May aggregate
HYS_DAILY = pd.read_excel(HYSPLIT_XLSX, sheet_name="Table_S3_daily")
HYS_DAILY["date"] = pd.to_datetime(HYS_DAILY["arrival"]).dt.normalize()
HYS_DAILY["f_ocean"] = HYS_DAILY["ocean %"] / 100
print("f_A (ocean, q-weighted):"); print(FA_MAIN.round(3).to_string())

# --- optional: tdumps (same parser / mask / bookkeeping as the v2 HYSPLIT notebook) ---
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
    d = pd.DataFrame(np.array(rows, float), columns=cols)
    for c in ["traj", "yr", "mon", "day", "hr", "minute"]:
        d[c] = d[c].astype(int)
    d["time"] = pd.to_datetime(dict(year=np.where(d.yr < 50, 2000 + d.yr, 1900 + d.yr), month=d.mon, day=d.day,
                                    hour=d.hr, minute=d.minute))
    return [g.reset_index(drop=True) for _, g in d.groupby("traj")]

def q_gkg(P, T, RH):
    e = np.clip(RH, 0, None) / 100 * es_hpa(T)
    return 1000 * 0.622 * e / (P - 0.378 * e)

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

def surviving_uptakes(g):
    """Per hourly step: uptake that SURVIVES to arrival (v2 bookkeeping: losses scale every source equally)."""
    q = g.q.values
    dq = np.diff(q)
    ratio = np.where(dq < 0, q[1:] / np.where(q[:-1] > 0, q[:-1], np.nan), 1.0)
    ratio = np.nan_to_num(ratio, nan=0.0)
    # survival of something present at the END of step t = product of ratios of steps t+1 … end
    surv_after = np.r_[np.cumprod(ratio[::-1])[::-1][1:], 1.0]
    up = np.where(dq > 0, dq, 0.0) * surv_after
    init = q[0] * np.prod(ratio)
    return up, init

TRAJ_OK = False
if os.path.isdir(TRAJ_DIR):
    is_land = is_land_fn()
    files = sorted(f for f in glob.glob(os.path.join(TRAJ_DIR, "tdump*")) if os.path.isfile(f))
    if is_land is not None and files:
        steps, days = [], []
        for f in files:
            try:
                trajs = read_tdump(f)
            except Exception as e:
                print("  ! skipped", os.path.basename(f), e); continue
            for g in trajs:
                g = g.sort_values("age").reset_index(drop=True)
                if len(g) != 121 or g.age.min() != -120:
                    continue
                g["q"] = g["q_file"] if "q_file" in g else q_gkg(g.P, g["T"], g.RH)
                arr = g.loc[g.age == 0, "time"].iloc[0]
                mlat = 0.5 * (g.lat.values[1:] + g.lat.values[:-1]); mlon = 0.5 * (g.lon.values[1:] + g.lon.values[:-1])
                land_step = is_land(mlat, mlon)
                up, init = surviving_uptakes(g)
                age_mid = 0.5 * (g.age.values[1:] + g.age.values[:-1])
                tmid = g.time.values[:-1] + (g.time.values[1:] - g.time.values[:-1]) / 2
                init_land = bool(is_land(g.lat.iloc[0], g.lon.iloc[0]))
                q_arr = g.q.iloc[-1]
                rec = dict(date=arr.normalize(), q_arr=q_arr,
                           f_ocean_traj=(up[~land_step].sum() + (0 if init_land else init)) / q_arr)
                for cut in FARLAND_CUTOFFS_H:
                    far = up[land_step & (age_mid < -cut)].sum() + (init if init_land else 0)
                    rec[f"f_adv_{cut}h"] = rec["f_ocean_traj"] + far / q_arr
                days.append(rec)
                o = ~land_step & (up > 0)
                steps.append(pd.DataFrame(dict(date=arr.normalize(), lat=mlat[o], lon=mlon[o], time=tmid[o], w=up[o])))
        if days:
            TRAJ_DAYS = pd.DataFrame(days).groupby("date").mean().reset_index()
            OCEAN_STEPS = pd.concat(steps, ignore_index=True)
            TRAJ_OK = True
            chk = TRAJ_DAYS.merge(HYS_DAILY[["date", "f_ocean"]], on="date")
            print(f"tdumps: {len(TRAJ_DAYS)} days; ocean fraction vs HYSPLIT v2 xlsx: "
                  f"mean |diff| = {100 * (chk.f_ocean_traj - chk.f_ocean).abs().mean():.2f} %-points (should be ~0)")
if not TRAJ_OK:
    print("tdumps not available → far-land variants skipped; closure uses an ocean-box fallback.")

def fa_traj(col):
    """Monthly q-weighted advected fraction from the tdumps, bootstrap SD over days."""
    rng = np.random.default_rng(SEED); out = {}
    for name, mo in MONTHS.items():
        d = TRAJ_DAYS[TRAJ_DAYS.date.dt.month == mo]
        q, f = d.q_arr.values, d[col].values
        b = [np.sum(q[i] * f[i]) / np.sum(q[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(N_BOOT))]
        out[mo] = dict(f=np.sum(q * f) / np.sum(q), sd=np.std(b), q_abu=FA_MAIN.loc[mo, "q_abu"], n_days=len(d))
    return pd.DataFrame(out).T

# %% ------------------------------------------------------------------------------------------------
# 5. δ_A – (a) regression on daily advected fraction (MAIN), (b) marine closure, (c) Ahmedabad
# ---------------------------------------------------------------------------------------------------
def delta_A_regression(daily, fcol="f_ocean", fsource=None, dry_only=True, n_boot=N_BOOT, seed=SEED):
    """Fit δ_day = (1 − f)·δ_ET,month + f·δ_A (no intercept), separately per isotope, paired bootstrap over days."""
    src = HYS_DAILY[["date", "f_ocean", "rain_day"]].rename(columns={"rain_day": "rain_hys"}) if fsource is None else fsource
    d = daily.merge(src, on="date", how="inner").rename(columns={fcol: "f"})
    if dry_only:
        rain_hys = d["rain_hys"].astype(bool) if "rain_hys" in d else False
        d = d[~(d.rain_day | rain_hys)]
    d = d.dropna(subset=["f", "d18O", "dD"]).reset_index(drop=True)
    mos = list(MONTHS.values())
    def design(dd):
        X = np.column_stack([(1 - dd.f) * (dd.month == m) for m in mos] + [dd.f])
        return X
    def fit(dd):
        X = design(dd)
        return {iso: np.linalg.lstsq(X, dd["d18O" if iso == "18O" else "dD"].values, rcond=None)[0] for iso in ISO}
    est = fit(d)
    rng = np.random.default_rng(seed)
    boots = {iso: [] for iso in ISO}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(d.index[d.month == m], (d.month == m).sum()) for m in mos])
        b = fit(d.loc[idx])
        for iso in ISO:
            boots[iso].append(b[iso])
    boots = {iso: np.array(v) for iso, v in boots.items()}
    r2 = {}
    for iso in ISO:
        y = d["d18O" if iso == "18O" else "dD"].values
        r2[iso] = 1 - np.sum((y - design(d) @ est[iso])**2) / np.sum((y - y.mean())**2)
    summ = dict(n_days=len(d), f_range=(d.f.min(), d.f.max()),
                dA18=est["18O"][-1], dA18_ci=np.percentile(boots["18O"][:, -1], [2.5, 97.5]),
                dAD=est["D"][-1], dAD_ci=np.percentile(boots["D"][:, -1], [2.5, 97.5]),
                dET18={m: est["18O"][i] for i, m in enumerate(mos)}, dETD={m: est["D"][i] for i, m in enumerate(mos)},
                r2=r2)
    return dict(summary=summ, boot18=boots["18O"][:, -1], bootD=boots["D"][:, -1], data=d, est=est)

REG_MAIN = delta_A_regression(DAILY)
s = REG_MAIN["summary"]
print(f"δ_A regression (dry days, n={s['n_days']}, f range {s['f_range'][0]:.2f}–{s['f_range'][1]:.2f}): "
      f"δ18O_A = {s['dA18']:.2f} ‰ [{s['dA18_ci'][0]:.2f}, {s['dA18_ci'][1]:.2f}], "
      f"δD_A = {s['dAD']:.1f} ‰ [{s['dAD_ci'][0]:.1f}, {s['dAD_ci'][1]:.1f}], R² = {s['r2']['18O']:.2f}/{s['r2']['D']:.2f}")
print("   implied pure-ET vapour per month (δ18O, δD):",
      {m: (round(s['dET18'][m], 2), round(s['dETD'][m], 1)) for m in MONTHS.values()})
if not (-25 < s["dA18"] < 0):
    print("   ! δ_A from the regression is outside a physically plausible range – inspect Fig. 2 before using it.")

# (b) marine closure at HYSPLIT ocean-uptake points
CLOSURE = None
if os.path.exists(SST_NC):
    import xarray as xr
    ds = xr.open_dataset(SST_NC)
    tname = "valid_time" if "valid_time" in ds.coords else "time"
    if TRAJ_OK and len(OCEAN_STEPS):
        P = OCEAN_STEPS.copy()
        lon = ((P.lon.values + 180) % 360) - 180
        # fast path: load only the Mar–May (±6 d) time block into memory once, then index with integer arrays
        tt = pd.to_datetime(P.time).values
        blk = ds[["sst", "d2m", "u10", "v10"]].sel(**{tname: slice(tt.min() - np.timedelta64(1, "D"),
                                                                  tt.max() + np.timedelta64(1, "D"))})
        times = blk[tname].values
        lats, lons = blk.latitude.values, blk.longitude.values
        it = np.abs(times[None, :] - tt[:, None]).argmin(1)
        ia = np.abs(lats[None, :] - P.lat.values[:, None]).argmin(1)
        io = np.abs(lons[None, :] - lon[:, None]).argmin(1)
        print(f"   loading ERA5 block {blk[tname].size} times × {lats.size} × {lons.size} for {len(P)} uptake points …")
        arr = {v: blk[v].values for v in ("sst", "d2m", "u10", "v10")}
        P["sst"], P["d2m"] = arr["sst"][it, ia, io], arr["d2m"][it, ia, io]
        P["u"] = np.hypot(arr["u10"][it, ia, io], arr["v10"][it, ia, io])
        del arr
        P["month"] = pd.to_datetime(P.date).dt.month
        P = P.dropna(subset=["sst"])
        how = "HYSPLIT ocean-uptake points, weighted by surviving uptake"
    else:
        box = ds[["sst", "d2m", "u10", "v10"]].sel(latitude=slice(25, 15), longitude=slice(60, 72))
        box = box.sel(**{tname: (box[tname].dt.month.isin(list(MONTHS.values())))}).load()
        df = box.to_dataframe().reset_index().dropna(subset=["sst"])
        P = pd.DataFrame(dict(sst=df.sst, d2m=df.d2m, u=np.hypot(df.u10, df.v10),
                              month=pd.to_datetime(df[tname]).dt.month, w=1.0))
        how = "FALLBACK: all ocean cells 15–25°N, 60–72°E (no tdumps)"
    P["h"] = np.clip(es_hpa(P.d2m) / es_hpa(P.sst), 0.3, 1.0)
    rows = {}
    for mo in MONTHS.values():
        s_ = P[P.month == mo]
        if s_.empty:
            continue
        r = dict(n_points=len(s_), sst=np.average(s_.sst, weights=s_.w) - 273.15, h=np.average(s_.h, weights=s_.w),
                 u=np.average(s_.u, weights=s_.w))
        for iso in ISO:
            v = closure_vapour(s_.sst.values, s_.h.values, s_.u.values, SEAWATER[iso][0], iso)
            r[f"dA{iso}"] = np.average(v, weights=s_.w)
            r[f"sd{iso}"] = np.hypot(SEAWATER[iso][1], CLOSURE_METHOD_SD[iso])
        rows[mo] = r
    CLOSURE = pd.DataFrame(rows).T
    print(f"Closure-equation δ_A ({how}):"); print(CLOSURE.round(2).to_string())

# (c) Ahmedabad Mar–May surface vapour (~52 m a.s.l.)
ah = pd.read_csv(AHMD_CSV); ah.columns = [c.strip() for c in ah.columns]
ah["date"] = pd.to_datetime(ah["date"], dayfirst=True, errors="coerce")
ah = ah[(ah.Place.str.strip() == "Ahmedabad") & ah.date.dt.month.isin([3, 4, 5])]
AHMD = dict(n=len(ah), d18O=ah.vapour_O.mean(), sd18O=ah.vapour_O.std(), dD=ah.vapour_D.mean(), sdD=ah.vapour_D.std(),
            years=f"{ah.date.dt.year.min()}–{ah.date.dt.year.max()}")
print(f"Ahmedabad Mar–May surface vapour ({AHMD['years']}, n={AHMD['n']}): "
      f"{AHMD['d18O']:.2f}±{AHMD['sd18O']:.2f} / {AHMD['dD']:.1f}±{AHMD['sdD']:.1f} ‰")

# (d) MAIN – TROPESS AIRS-Aqua L2 HDO at ~825 hPa, anchored to the CRDS at Abu
def load_tropess(path):
    """Per-retrieval δD and H2O at the level nearest TRO_P_HPA (keys from either extraction-script version)."""
    z_ = np.load(path, allow_pickle=False)
    k = lambda *names: next(z_[n] for n in names if n in z_.files)
    p = k("pressure"); i = np.nanargmin(np.abs(p - TRO_P_HPA), axis=1); r = np.arange(len(p))
    ok = np.abs(p[r, i] - TRO_P_HPA) <= TRO_P_TOL
    t = pd.DataFrame(dict(date=pd.to_datetime(k("date").astype(str)), lat=k("lat"), lon=k("lon"),
                          land=k("land", "land_flag"), dof=k("dof", "signal_dof"),
                          dD=(k("x")[r, i] / TRO_R_STD - 1) * 1000, q=k("x_h2o")[r, i],
                          ak=k("ak", "averaging_kernel")[r, i, i]))
    t = t[ok & np.isfinite(t.dD)]
    return t[(t.date.dt.year == YEAR) & t.date.dt.month.isin(MONTHS.values())].assign(month=lambda d: d.date.dt.month)

def tro_box(t, box):
    m = (t.lat >= box[0]) & (t.lat <= box[1]) & (t.lon >= box[2]) & (t.lon <= box[3])
    if box[4] is not None:
        m &= (t.land.round() == box[4])
    return t[m]

TRO_TABLE, TRO_DA = None, {}
if not os.path.exists(TROPESS_NPZ):                       # look anywhere under BASE_DIR (and Downloads) before giving up
    hits = sorted(glob.glob(os.path.join(BASE_DIR, "**", "tropess_hdo*subset*.npz"), recursive=True)
                  + glob.glob(os.path.join(os.path.expanduser("~"), "Downloads", "tropess_hdo*subset*.npz")))
    if hits:
        TROPESS_NPZ = hits[0]
        print("Using TROPESS file:", TROPESS_NPZ)
    else:
        raise FileNotFoundError(
            f"TROPESS file not found. Copy tropess_hdo_MarMay2023_subset.npz (or tropess_hdo_subset.npz) to "
            f"{os.path.join(BASE_DIR, 'tropess')} and re-run. (The main δ_A comes from this file.)")
if os.path.exists(TROPESS_NPZ):
    TRO = load_tropess(TROPESS_NPZ)
    rows_ = []
    abu_t = tro_box(TRO, TRO_ABU_BOX)
    for reg, box in {"Abu (2°)": TRO_ABU_BOX, **TRO_REGIONS}.items():
        bt = tro_box(TRO, box)
        for mo in MONTHS.values():
            b, a = bt[bt.month == mo], abu_t[abu_t.month == mo]
            # SE from daily means (retrievals on the same day are not independent)
            bd, ad = b.groupby(b.date).dD.mean(), a.groupby(a.date).dD.mean()
            diff = b.dD.mean() - a.dD.mean()
            se = np.hypot(bd.std(ddof=1) / np.sqrt(len(bd)), ad.std(ddof=1) / np.sqrt(len(ad)))
            crds = OBS_ALLHOURS.loc[mo]
            rows_.append(dict(region=reg, month=mo, n_retrievals=len(b), n_days=len(bd), sat_dD=b.dD.mean(),
                              sat_dD_se_days=bd.std(ddof=1) / np.sqrt(len(bd)), mean_dof=b.dof.mean(),
                              mean_AK_diag=b.ak.mean(), sat_minus_abu=diff, diff_se=se,
                              crds_dD=crds.dD, crds_d18O=crds.d18O, crds_dxs=crds.dxs,
                              sat_bias_at_abu=a.dD.mean() - crds.dD, dA_D=crds.dD + diff))
    TRO_TABLE = pd.DataFrame(rows_)
    for reg in TRO_REGIONS:
        TRO_DA[reg] = TRO_TABLE[TRO_TABLE.region == reg].set_index("month")
    print("TROPESS δD at ~825 hPa and anchored δ_A (δD_A = CRDS + sat_region − sat_Abu):")
    print(TRO_TABLE.round(2).to_string(index=False))
else:
    print(f"! {TROPESS_NPZ} not found – TROPESS δ_A rows are skipped and MAIN falls back to δ_A = regression.")

# %% ------------------------------------------------------------------------------------------------
# 6. MONTE CARLO ENGINE
# ---------------------------------------------------------------------------------------------------
MAIN = dict(method="S1", advect=True, dA="tropess", tro_region="region", fa="main", n_fixed=None, src="published",
            rootzone=ROOTZONE_ENRICH, pool="source", met="interp", hours=DAY_HOURS, drop_extrap=False,
            apr_before20=False, dry_only=True, sys=True, published_filters=False, solve="joint", lel=None, kslope=KIN_SLOPE)

if not TRO_DA:
    MAIN["dA"] = "regression"

_cache = {}
def cached(key, fn):
    if key not in _cache:
        _cache[key] = fn()
    return _cache[key]

def run_case(cfg, n=N_MC, seed=SEED, keep=False):
    c = {**MAIN, **cfg}
    rng = np.random.default_rng(seed)
    obs, daily = cached(("obs", c["hours"], c["drop_extrap"], c["published_filters"], c["apr_before20"]),
                        lambda: obs_stats(c["hours"], c["drop_extrap"], c["published_filters"], c["apr_before20"]))
    amb, _ = cached(("amb", c["drop_extrap"]), lambda: obs_stats(None, c["drop_extrap"]))
    lm = cached(("met", c["met"], c["hours"]), lambda: lake_met(c["met"], c["hours"] or (0, 23)))

    # ---- shared draws (same for all months in a draw) ----
    z = lambda: rng.standard_normal(n)
    sh = {}
    sh["sys18"] = (CRDS_SYS["18O"] * z()) if c["sys"] else np.zeros(n)
    sh["sysD"] = (CRDS_SYS["D"] * z()) if c["sys"] else np.zeros(n)
    sh["gw_dev18"] = SRC_SD_18O * z(); sh["gw_resD"] = SRC_SD_D_RES * z()
    sh["lake_dev18"] = SRC_SD_18O * z(); sh["lake_resD"] = SRC_SD_D_RES * z()
    sh["apr_w"] = rng.uniform(*APR_W_RANGE, n)
    rz = c["rootzone"] if isinstance(c["rootzone"], tuple) else (c["rootzone"], c["rootzone"])
    sh["rootzone18"] = rng.uniform(*rz, n)
    sh["n"] = np.full(n, c["n_fixed"]) if c["n_fixed"] is not None else rng.uniform(*N_RANGE, n)
    sh["dTw"] = rng.uniform(*TW_MINUS_TA, n)
    sh["pool_dev18"] = LAKE_POOL_SD_18O * z()
    ks = c["kslope"] if isinstance(c["kslope"], tuple) else (c["kslope"], c["kslope"])
    sh["kslope"] = rng.uniform(*ks, n)

    # δ_A draws
    if c["dA"] == "regression":
        if c["fa"].startswith("far"):
            cut = int(c["fa"][3:])
            fsrc = TRAJ_DAYS[["date", f"f_adv_{cut}h"]].merge(HYS_DAILY[["date", "rain_day"]], on="date")
            fsrc = fsrc.rename(columns={"rain_day": "rain_hys"})
            reg = cached(("reg", c["hours"], c["drop_extrap"], c["fa"], c["dry_only"]),
                         lambda: delta_A_regression(daily, fcol=f"f_adv_{cut}h", fsource=fsrc, dry_only=c["dry_only"]))
        else:
            reg = cached(("reg", c["hours"], c["drop_extrap"], "ocean", c["dry_only"]),
                         lambda: delta_A_regression(daily, dry_only=c["dry_only"]))
        k = rng.integers(0, len(reg["boot18"]), n)
        dA = {m: (reg["boot18"][k], reg["bootD"][k]) for m in MONTHS.values()}
    elif c["dA"] in ("tropess", "abu_vapour"):
        # δD_A = CRDS all-hours monthly mean + satellite (region − Abu) difference ± SE ± non-uniform-bias term.
        # 'abu_vapour' = the same with the difference set to 0 (advected vapour isotopically like Abu's).
        e_bias = TRO_BIAS_SD_D * z()                    # shared across months within a draw
        u_dx = rng.uniform(0, 1, n)
        dA = {}
        for m in MONTHS.values():
            crds = amb.loc[m]
            if c["dA"] == "tropess":
                t_ = TRO_DA[c["tro_region"]].loc[m]
                dD_ = crds.dD + t_.sat_minus_abu + t_.diff_se * z() + e_bias
            else:
                dD_ = crds.dD + e_bias
            lo, hi = sorted((crds.dxs, TRO_DXS_ALT))
            dx_ = lo + (hi - lo) * u_dx
            dA[m] = ((dD_ - dx_) / 8.0, dD_)
    elif c["dA"] == "closure":
        e1, e2 = z(), z()
        dA = {m: (CLOSURE.loc[m, "dA18O"] + CLOSURE.loc[m, "sd18O"] * e1,
                  CLOSURE.loc[m, "dAD"] + CLOSURE.loc[m, "sdD"] * e2) for m in MONTHS.values()}
    elif c["dA"] in ("ahmedabad", "ahmedabad_lifted"):
        e1 = z(); e2 = 0.6 * e1 + 0.8 * z()         # moderately paired δ18O/δD scatter
        sh18 = 0.0 if c["dA"] == "ahmedabad" else -LIFT_GRAD_18O * LIFT_DZ_KM * rng.uniform(2 / 3, 4 / 3, n)
        dA = {m: (AHMD["d18O"] + sh18 + AHMD["sd18O"] * e1, AHMD["dD"] + 8 * sh18 + AHMD["sdD"] * e2)
              for m in MONTHS.values()}
    sh["dA18"] = dA[3][0]; sh["dAD"] = dA[3][1]

    FA = {"main": FA_MAIN, "simple": FA_SIMPLE, "padhya": FA_PADHYA}.get(c["fa"]) if not c["fa"].startswith("far") \
        else cached(("fa", c["fa"]), lambda: fa_traj(f"f_adv_{c['fa'][3:]}h"))

    gw18 = GW_MAR["18O"] + sh["gw_dev18"]; gwD = GW_MAR["D"] + 8 * sh["gw_dev18"] + sh["gw_resD"]
    lk18 = LAKE_JUN["18O"] + sh["lake_dev18"]; lkD = LAKE_JUN["D"] + 8 * sh["lake_dev18"] + sh["lake_resD"]

    res, inputs = {}, {}
    for name, mo in MONTHS.items():
        o = obs.loc[mo]
        # observed daytime mean + analytical error (random/√n + systematic, doubled in extrapolated-ppm share)
        infl = 1 + o.pct_extrap / 100
        P18 = o.d18O + CRDS_PREC["18O"] / np.sqrt(o.n_hours) * z() + sh["sys18"] * infl
        PD = o.dD + CRDS_PREC["D"] / np.sqrt(o.n_hours) * z() + sh["sysD"] * infl
        # source water (transpiration end-member)
        if c["src"] == "gw":
            s18, sD = gw18, gwD
        elif c["src"] == "lake":
            s18, sD = lk18, lkD
        else:
            s18, sD = {3: (gw18, gwD), 5: (lk18, lkD),
                       4: (sh["apr_w"] * gw18 + (1 - sh["apr_w"]) * lk18, sh["apr_w"] * gwD + (1 - sh["apr_w"]) * lkD)}[mo]
        T18 = s18 + sh["rootzone18"]; TD = sD + EVAP_LINE_SLOPE * sh["rootzone18"]
        # evaporating pool
        if c["pool"] == "lake":
            L18 = LAKE_JUN["18O"] + sh["pool_dev18"]; LD = LAKE_JUN["D"] + 8 * sh["pool_dev18"] + sh["lake_resD"]
        else:
            L18, LD = s18, sD
        # advected correction
        if c["advect"]:
            fA = np.clip(FA.loc[mo, "f"] + FA.loc[mo, "sd"] * z(), 0.0, 0.9)
            dA18, dAD = dA[mo]
            ET18 = (P18 - fA * dA18) / (1 - fA); ETD = (PD - fA * dAD) / (1 - fA)
        else:
            fA = np.zeros(n); dA18 = dAD = np.full(n, np.nan); ET18, ETD = P18, PD
        # meteorology at the lake
        Ta = lm.loc[mo, "T"] + T_ERR_K * z()
        RH = np.clip(lm.loc[mo, "RH"] + RH_ERR * z(), 5, 99)
        if c["method"] == "S1":
            E18 = eq_vapour(L18, Ta, "18O"); ED = eq_vapour(LD, Ta, "D")
            fT = slope1_fT(E18, ED, T18, TD, ET18, ETD, sh["kslope"]); f18 = fD = np.full(n, np.nan); pool_info = {}
        else:
            Tw = Ta + sh["dTw"]
            h = np.clip(RH / 100 * es_hpa(Ta) / es_hpa(Tw), 0.05, 0.98)
            amb18 = amb.loc[mo, "d18O"] + amb.loc[mo, "sd18O_daily"] / np.sqrt(amb.loc[mo, "n_days"]) * z()
            ambD = amb.loc[mo, "dD"] + amb.loc[mo, "sdD_daily"] / np.sqrt(amb.loc[mo, "n_days"]) * z()
            if c["pool"] == "solve":
                # inverse step: find the pool enrichment x (along the local evaporation line) that makes
                # δ18O and δ2H give the SAME f_T, i.e. a CG evaporate consistent with the observed d-excess
                lel = c["lel"] or POOL_LEL_SLOPE
                best = np.full(n, np.inf); bx = np.full(n, np.nan)
                for x in POOL_SOLVE_X:
                    e18 = craig_gordon(s18 + x, amb18, Tw, h, sh["n"], "18O")
                    eD = craig_gordon(sD + lel * x, ambD, Tw, h, sh["n"], "D")
                    _, a18, aD = joint_fT(e18, eD, T18, TD, ET18, ETD)
                    mis = np.abs(a18 - aD)
                    better = mis < best
                    best[better] = mis[better]; bx[better] = x
                L18, LD = s18 + bx, sD + lel * bx
                pool_info = dict(pool_x=bx, pool18=L18, poolD=LD, pool_misfit=best)
            else:
                pool_info = {}
            E18 = craig_gordon(L18, amb18, Tw, h, sh["n"], "18O"); ED = craig_gordon(LD, ambD, Tw, h, sh["n"], "D")
            fT, f18, fD = joint_fT(E18, ED, T18, TD, ET18, ETD)
            fT = {"joint": fT, "18O": f18, "D": fD}[c["solve"]]
        res[mo] = dict(fT=fT, fTtot=fT * (1 - fA), fA=fA, f18=f18, fD=fD,
                       E18=E18, ED=ED, T18=T18, TD=TD, ET18=ET18, ETD=ETD, P18=P18, PD=PD, dA18=dA18, dAD=dAD,
                       **pool_info)
        inputs[mo] = {"CRDS systematic δ18O": sh["sys18"], "CRDS systematic δD": sh["sysD"],
                      "groundwater δ18O": sh["gw_dev18"], "Nakki lake δ18O": sh["lake_dev18"],
                      "April GW/lake weight": sh["apr_w"], "root-zone enrichment": sh["rootzone18"],
                      "f_A (advected fraction)": fA, "δ_A δ18O": dA18, "δ_A δD": dAD,
                      "air T at lake": Ta, "RH at lake": RH}
        if c["method"] == "S1":
            inputs[mo]["kinetic-line slope"] = sh["kslope"]
        if c["method"] == "CG":
            inputs[mo].update({"turbulence n": sh["n"], "water − air T": sh["dTw"]})
    # Mar–May aggregate (amount-weighted: ET share weighted by monthly ET amount, total share by monthly q)
    w = W_MONTH
    et_w = {m: w[m] * (1 - res[m]["fA"]) for m in MONTHS.values()}
    res["MAM"] = dict(fT=sum(et_w[m] * res[m]["fT"] for m in et_w) / sum(et_w.values()),
                      fTtot=sum(w[m] * res[m]["fTtot"] for m in MONTHS.values()) / w.sum())
    return (res, inputs, c) if keep else res

def summarise(res, label):
    rows = []
    for k in list(MONTHS.values()) + ["MAM"]:
        r = res[k]
        name = "Mar–May" if k == "MAM" else [n for n, v in MONTHS.items() if v == k][0]
        row = dict(case=label, period=name)
        for key, lab in (("fT", "T % of recycled"), ("fTtot", "T % of total")):
            v = 100 * r[key]
            row[f"{lab} median"] = np.nanmedian(v)
            row[f"{lab} 2.5%"], row[f"{lab} 97.5%"] = np.nanpercentile(v, [2.5, 97.5])
        row["% draws with f_T outside 0–1"] = 100 * np.mean((r["fT"] < 0) | (r["fT"] > 1))
        if k != "MAM" and np.isfinite(r["f18"]).any():
            row["median |f(δ18O) − f(δD)|"] = np.nanmedian(np.abs(r["f18"] - r["fD"]))
        rows.append(row)
    return rows

# %% ------------------------------------------------------------------------------------------------
# 7. ROW 0 – reproduce the published numbers (deterministic, published filters, ε and sources)
# ---------------------------------------------------------------------------------------------------
pub_obs, _ = obs_stats(DAY_HOURS, published=True, apr_before20=True)
src_pub = {3: (GW_MAR["18O"], GW_MAR["D"]), 5: (LAKE_JUN["18O"], LAKE_JUN["D"]),
           4: (0.5 * (GW_MAR["18O"] + LAKE_JUN["18O"]), 0.5 * (GW_MAR["D"] + LAKE_JUN["D"]))}
pub_rows = []
for name, mo in MONTHS.items():
    s18, sD = src_pub[mo]
    E18, ED = s18 - PUB_EPS[mo][0], sD - PUB_EPS[mo][1]
    fT = slope1_fT(E18, ED, s18, sD, pub_obs.loc[mo, "d18O"], pub_obs.loc[mo, "dD"])
    fA_pub = {3: 0.25, 4: 0.20, 5: 0.23}[mo]
    pub_rows.append(dict(case="0. Published (reproduced)", period=name,
                         **{"T % of recycled median": 100 * fT, "T % of total median": 100 * fT * (1 - fA_pub),
                            "published T % of recycled": PUB_FT[mo], "published T % of total": PUB_FTOT[mo]}))
PUB_CHECK = pd.DataFrame(pub_rows)
print("Row 0 – published reproduction:"); print(PUB_CHECK.round(1).to_string(index=False))

# %% ------------------------------------------------------------------------------------------------
# 8. SENSITIVITY ROWS (common random numbers → differences between rows are due to the change only)
# ---------------------------------------------------------------------------------------------------
CG = dict(method="CG")
CASES = [
    ("1. S1 Original-submission method, full months, no advection", dict(advect=False)),
    ("2. MAIN: S1 + advected correction (δ_A TROPESS, regional)", dict()),
    ("3. CG + advected correction (same δ_A as MAIN) [supplement]", CG),
    # δ_A alternatives
    ("δ_A = TROPESS NW land box",                         dict(tro_region="NW land")),
    ("δ_A = TROPESS NE Arabian Sea (ocean) box",          dict(tro_region="NE Arabian Sea")),
    ("δ_A = TROPESS Arabia/Iran land box",                dict(tro_region="Arabia/Iran")),
    ("δ_A = Abu vapour (no isotopic contrast)",           dict(dA="abu_vapour")),
    ("δ_A = dry-day regression on HYSPLIT f",             dict(dA="regression")),
    ("δ_A = marine closure equation",                     dict(dA="closure")),
    ("δ_A = Ahmedabad surface vapour (enriched bound)",   dict(dA="ahmedabad")),
    ("δ_A = Ahmedabad lifted to 2 km (1–2 ‰/km)",          dict(dA="ahmedabad_lifted")),
    # kinetic line
    ("Kinetic slope 1.0 (Original submission)",                     dict(kslope=1.0)),
    ("Kinetic slope 0.88 (Merlivat CkD/Ck18)",            dict(kslope=0.88)),
    ("Kinetic slope 1.25",                                dict(kslope=1.25)),
    ("Kinetic slope 1.5",                                 dict(kslope=1.5)),
    # f_A
    ("f_A = HYSPLIT simple mean (i)",                     dict(fa="simple")),
    ("f_A = Padhya et al. Table S3",                      dict(fa="padhya")),
    # end-members and met
    ("T source = groundwater, all months",                dict(src="gw")),
    ("T source = Nakki lake, all months",                 dict(src="lake")),
    ("Root-zone enrichment 0–2 ‰ (supplement)",           dict(rootzone=(0.0, 2.0))),
    ("Root-zone enrichment +3 ‰",                         dict(rootzone=3.0)),
    ("T at 850 hPa (lapse-adjusted)",                     dict(met="850")),
    ("T = mean of 1000 & 850 hPa (Original submission)",            dict(met="pub1000_850")),
    # data selection
    ("Daytime 08–18 h",                                   dict(hours=(8, 18))),
    ("Daytime 10–16 h",                                   dict(hours=(10, 16))),
    ("All hours",                                         dict(hours=None)),
    ("Drop extrapolated-ppm data (<10k or >30k ppm)",     dict(drop_extrap=True)),
    ("April 1–19 only (Original submission)",                       dict(apr_before20=True)),
    ("CRDS precision only (no systematic term)",          dict(sys=False)),
    # Craig–Gordon diagnostics (supplement / response letter)
    ("CG without advected correction",                    dict(CG, advect=False)),
    ("CG, solved from δ18O only",                         dict(CG, solve="18O")),
    ("CG, solved from δ2H only",                          dict(CG, solve="D")),
    ("CG, n = 0.5 (open water)",                          dict(CG, n_fixed=0.5)),
    ("CG, n = 1.0 (fully diffusive, soil)",               dict(CG, n_fixed=1.0)),
    ("CG, evaporating pool = Nakki lake (σ 1.5 ‰)",       dict(CG, pool="lake")),
    ("CG, evaporating pool SOLVED (δ18O/δ2H consistent)", dict(CG, pool="solve")),
    ("CG, T/RH at 850 hPa",                               dict(CG, met="850")),
]
if TRAJ_OK:
    CASES += [(f"Advected = ocean + land uptake older than {h} h", dict(fa=f"far{h}")) for h in FARLAND_CUTOFFS_H]
if CLOSURE is None:
    CASES = [c for c in CASES if c[1].get("dA") != "closure"]
if not TRO_DA:
    CASES = [c for c in CASES if "tro_region" not in c[1] and c[1].get("dA") != "abu_vapour"]
    CASES[1] = ("2. MAIN: S1 + advected correction (δ_A regression – TROPESS file missing)", dict())

rows = []
for label, cfg in CASES:
    try:
        rows += summarise(run_case(cfg), label)
    except Exception as e:
        print(f"  ! case '{label}' failed: {e}")
SENS = pd.DataFrame(rows)
MAIN_RES, MAIN_IN, _ = run_case({}, keep=True)       # S1 + TROPESS δ_A
CG_RES = run_case(CG)                                   # Craig–Gordon, same δ_A (supplement)
pd.set_option("display.width", 220)
show = ["case", "period", "T % of recycled median", "T % of recycled 2.5%", "T % of recycled 97.5%",
        "T % of total median", "T % of total 2.5%", "T % of total 97.5%", "% draws with f_T outside 0–1"]
print(SENS[SENS.period == "Mar–May"][show].round(1).to_string(index=False))

# End-member diagnostic: d-excess of each end-member. A two-end-member mix can only produce a d-excess
# BETWEEN those of T and E. If δ_ET lies outside that range, δ18O and δ2H give different f_T (see misfit column).
diag = []
for lab, R in (("S1 + advection (MAIN)", MAIN_RES), ("CG", CG_RES)):
    for mo in MONTHS.values():
        r = R[mo]; md = lambda k: float(np.nanmedian(r[k]))
        diag.append(dict(case=lab, month={v: k for k, v in MONTHS.items()}[mo],
                         E_d18O=md("E18"), E_dD=md("ED"), E_dxs=md("ED") - 8 * md("E18"),
                         T_d18O=md("T18"), T_dD=md("TD"), T_dxs=md("TD") - 8 * md("T18"),
                         ET_d18O=md("ET18"), ET_dD=md("ETD"), ET_dxs=md("ETD") - 8 * md("ET18"),
                         fT=md("fT"), f_from_d18O=md("f18") if lab.startswith("CG") else np.nan,
                         f_from_d2H=md("fD") if lab.startswith("CG") else np.nan))
DIAG = pd.DataFrame(diag)
print("End-member medians and d-excess:"); print(DIAG.round(2).to_string(index=False))

MN = {v: k for k, v in MONTHS.items()}
# Solved evaporating pool: what composition would make CG consistent, and is it plausible?
POOL_RES = run_case(dict(CG, pool="solve"))
pool_rows = []
for mo in MONTHS.values():
    r = POOL_RES[mo]
    q = lambda v: np.nanpercentile(v, [50, 2.5, 97.5])
    p18, pD = q(r["pool18"]), q(r["poolD"])
    dx = q(r["poolD"] - 8 * r["pool18"])
    pool_rows.append(dict(month=MN[mo], **{"pool δ18O median": p18[0], "pool δ18O 2.5%": p18[1], "pool δ18O 97.5%": p18[2],
                                           "pool δ2H median": pD[0], "pool d-excess median": dx[0],
                                           "pool d-excess 2.5%": dx[1], "pool d-excess 97.5%": dx[2],
                                           "enrichment vs source Δ18O median": np.nanmedian(r["pool_x"]),
                                           "% draws consistent (|f18−fD|<0.05)": 100 * np.mean(r["pool_misfit"] < 0.05),
                                           "% draws at search limit": 100 * np.mean(r["pool_x"] >= POOL_SOLVE_X[-1] - 1e-9),
                                           "T % of recycled median": 100 * np.nanmedian(r["fT"]),
                                           "T % of recycled 2.5%": 100 * np.nanpercentile(r["fT"], 2.5),
                                           "T % of recycled 97.5%": 100 * np.nanpercentile(r["fT"], 97.5)}))
POOL_TABLE = pd.DataFrame(pool_rows)
print("Evaporating pool needed for a consistent CG solution (compare: Nakki early-June −3.62 ‰; "
      "Padhya et al. lake range −8 to +0.7 ‰ in 2023):")
print(POOL_TABLE.round(2).to_string(index=False))

# %% ------------------------------------------------------------------------------------------------
# 9. TORNADO (Spearman rank correlation of each input with f_T of recycled, MAIN = S1 case)
# ---------------------------------------------------------------------------------------------------
torn = []
for mo in MONTHS.values():
    y = MAIN_RES[mo]["fT"]
    for k, x in MAIN_IN[mo].items():
        x = np.asarray(x, float)
        if np.nanstd(x) == 0:
            continue
        rho = stats.spearmanr(x, y, nan_policy="omit").statistic
        torn.append(dict(month=mo, input=k, rho=rho))
TORN = pd.DataFrame(torn)

# %% ------------------------------------------------------------------------------------------------
# 10. FIGURES
# ---------------------------------------------------------------------------------------------------
MN = {v: k for k, v in MONTHS.items()}
# Fig 1 – dual-isotope diagram per month (MAIN)
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
rng = np.random.default_rng(1); sub = rng.choice(N_MC, 600, replace=False)
xx = np.linspace(-45, 2, 50)
for ax, mo in zip(axs, MONTHS.values()):
    r = MAIN_RES[mo]; r1 = CG_RES[mo]
    ax.plot(xx, 8 * xx + 10, "k--", lw=1, alpha=.5, label="GMWL")
    for (a, b, col, lab) in [("T18", "TD", "tab:blue", "T (source water + root zone)"),
                             ("E18", "ED", "orange", "E, equilibrium (S1, MAIN)"),
                             ("ET18", "ETD", "tab:green", "δ_ET (advection removed)"),
                             ("dA18", "dAD", "tab:purple", "δ_A (TROPESS, anchored)")]:
        ax.scatter(r[a][sub], r[b][sub], s=3, alpha=.25, color=col)
        ax.scatter(np.nanmedian(r[a]), np.nanmedian(r[b]), s=80, color=col, ec="k", label=lab, zorder=5)
    ax.scatter(r1["E18"][sub], r1["ED"][sub], s=3, alpha=.15, color="tab:red")
    ax.scatter(np.nanmedian(r1["E18"]), np.nanmedian(r1["ED"]), s=80, color="tab:red", ec="k", label="E, Craig–Gordon (suppl.)", zorder=5)
    ax.scatter(OBS.loc[mo, "d18O"], OBS.loc[mo, "dD"], marker="*", s=250, color="k", label="observed daytime mean", zorder=6)
    ax.plot([np.nanmedian(r["E18"]), np.nanmedian(r["T18"])], [np.nanmedian(r["ED"]), np.nanmedian(r["TD"])], color="0.4", lw=1)
    ax.set_title(f"{MN[mo]} – T share of recycled: {100*np.nanmedian(r['fT']):.0f} % "
                 f"[{100*np.nanpercentile(r['fT'],2.5):.0f}–{100*np.nanpercentile(r['fT'],97.5):.0f}]")
    ax.set_xlabel("δ¹⁸O (‰)"); ax.set_xlim(-45, 0)
axs[0].set_ylabel("δ²H (‰)"); axs[0].set_ylim(-190, 0); axs[0].legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Fig_mixing_dual_isotope.png")); plt.show()

# Fig 2 – δ_A regression
d = REG_MAIN["data"]; est = REG_MAIN["est"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
cols = {3: "tab:red", 4: "tab:green", 5: "tab:blue"}
ff = np.linspace(0, 1, 20)
for ax, iso, ycol in ((axs[0], "18O", "d18O"), (axs[1], "D", "dD")):
    for i, mo in enumerate(MONTHS.values()):
        s_ = d[d.month == mo]
        ax.scatter(s_.f, s_[ycol], color=cols[mo], s=25, label=MN[mo])
        ax.plot(ff, (1 - ff) * est[iso][i] + ff * est[iso][-1], color=cols[mo], lw=1.2)
    ax.axvline(1, color="k", lw=.6); ax.set_xlabel("daily advected (ocean) fraction, HYSPLIT")
    ax.set_ylabel(f"daily daytime vapour {'δ¹⁸O' if iso == '18O' else 'δ²H'} (‰)")
axs[0].legend(); axs[0].set_title(f"δ_A (f = 1) = {est['18O'][-1]:.2f} ‰"); axs[1].set_title(f"δ_A (f = 1) = {est['D'][-1]:.1f} ‰")
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Fig_deltaA_regression.png")); plt.show()

# Fig 3 – forest plot of sensitivity rows (Mar–May, T % of total)
mam = SENS[SENS.period == "Mar–May"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, 0.32 * len(mam) + 1.5))
yy = np.arange(len(mam))[::-1]
for col, key, off in (("tab:blue", "T % of recycled", 0.12), ("tab:red", "T % of total", -0.12)):
    ax.errorbar(mam[f"{key} median"], yy + off,
                xerr=[mam[f"{key} median"] - mam[f"{key} 2.5%"], mam[f"{key} 97.5%"] - mam[f"{key} median"]],
                fmt="o", color=col, ms=4, capsize=2, label=key)
ax.axvline(np.mean(list(PUB_FT.values())), color="tab:blue", ls=":", lw=1)
ax.axvline(np.mean(list(PUB_FTOT.values())), color="tab:red", ls=":", lw=1)
ax.set_yticks(yy); ax.set_yticklabels(mam.case, fontsize=8); ax.set_xlabel("transpiration share, Mar–May (%)")
ax.legend(fontsize=8); ax.set_title("Sensitivity (median, 95 % interval); dotted = published")
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Fig_sensitivity_forest.png")); plt.show()

# Fig 4 – tornado
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
order = TORN.groupby("input").rho.apply(lambda v: np.nanmean(np.abs(v))).sort_values().index
for ax, mo in zip(axs, MONTHS.values()):
    t = TORN[TORN.month == mo].set_index("input").reindex(order)
    ax.barh(t.index, t.rho, color=np.where(t.rho > 0, "tab:red", "tab:blue"))
    ax.axvline(0, color="k", lw=.6); ax.set_title(f"{MN[mo]}: rank correlation with f_T"); ax.set_xlim(-1, 1)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Fig_tornado.png")); plt.show()

# Fig 5 – posterior distributions S1 vs CG
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, k in zip(axs, list(MONTHS.values()) + ["MAM"]):
    for r, col, lab in ((MAIN_RES, "orange", "S1 + advection (MAIN)"), (CG_RES, "tab:red", "Craig–Gordon (suppl.)")):
        ax.hist(100 * r[k]["fT"], bins=np.linspace(-20, 120, 71), color=col, alpha=.5, density=True, label=lab)
    ax.set_title("Mar–May" if k == "MAM" else MN[k]); ax.set_xlabel("T % of recycled vapour")
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Fig_posteriors.png")); plt.show()

# %% ------------------------------------------------------------------------------------------------
# 11. EXPORT (Excel + methods/response text with the numbers filled in)
# ---------------------------------------------------------------------------------------------------
reg_s = REG_MAIN["summary"]
assump = pd.DataFrame([
    ("CRDS random precision (δ18O, δD)", f"{CRDS_PREC['18O']}, {CRDS_PREC['D']} ‰ (Padhya et al.)"),
    ("CRDS systematic term (δ18O, δD)", f"{CRDS_SYS['18O']}, {CRDS_SYS['D']} ‰ per draw; ×(1+extrapolated share)"),
    ("Calibrated ppm range", f"{CAL_RANGE_PPM}"),
    ("Groundwater (Mar)", f"{GW_MAR} ± {SRC_SD_18O} ‰ δ18O, LMWL-coherent δD + N(0,{SRC_SD_D_RES})"),
    ("Nakki lake (early Jun)", f"{LAKE_JUN} ± {SRC_SD_18O} ‰"),
    ("April source weight w (GW)", f"U{APR_W_RANGE}"),
    ("Root-zone enrichment Δ18O", f"U{ROOTZONE_ENRICH} ‰ along slope {EVAP_LINE_SLOPE}"),
    ("Lake met", f"ERA5 {'900/850 hPa ln-p interp' if HAVE_900 else '850 hPa + lapse'} to {P_LAKE:.0f} hPa (1200 m), daytime"),
    ("Air T / RH error", f"{T_ERR_K} K / {RH_ERR} % (1σ)"),
    ("Water − air T", f"U{TW_MINUS_TA} K"),
    ("Turbulence n", f"U{N_RANGE}; Ck = {CK}"),
    ("Equilibrium fractionation", "Horita & Wesolowski (1994)"),
    ("CG ambient vapour δA", "observed all-hours monthly mean at Abu, σ = SD(daily)/√n"),
    ("f_A", "HYSPLIT v2 ocean share, q-weighted, normal with σ = CI width/3.92, clipped 0–0.9"),
    ("δ_A (main)", "TROPESS AIRS L2 HDO ~825 hPa: δD_A = CRDS all-hours mean + (sat region − sat Abu 2°) "
                   f"± SE(daily) ± {TRO_BIAS_SD_D} ‰; d-excess U(Abu monthly, {TRO_DXS_ALT}); region {TRO_REGIONS['region'][:4]}"),
    ("δ_A (supplement)", f"dry-day regression: {reg_s['dA18']:.2f} / {reg_s['dAD']:.1f} ‰, paired bootstrap ({N_BOOT}); closure; Ahmedabad"),
    ("Seawater for closure", f"{SEAWATER} (mean, σ); closure method σ {CLOSURE_METHOD_SD}"),
    ("Ahmedabad bound", f"{AHMD['d18O']:.2f}±{AHMD['sd18O']:.2f} / {AHMD['dD']:.1f}±{AHMD['sdD']:.1f} ‰, n={AHMD['n']}, {AHMD['years']}"),
    ("Joint solve weights", f"σ = {WLS_SD}"),
    ("Monte Carlo", f"N = {N_MC}, seed {SEED}, common random numbers across rows"),
    ("Daytime window", f"{DAY_HOURS} h local (vapour clock); ERA5 shifted +{LOCAL_SHIFT_H} h"),
], columns=["item", "value"])

xlsx = os.path.join(OUT_DIR, "mixing_model_results.xlsx")
with pd.ExcelWriter(xlsx) as xw:
    SI_TABLE.to_excel(xw, sheet_name="SI_monthly_daytime_vapour", index=False)
    LAKE_MET.rename(index=MN).to_excel(xw, sheet_name="lake_met")
    FA_MAIN.rename(index=MN).to_excel(xw, sheet_name="f_A_main")
    pd.DataFrame({k: [str(v)] for k, v in reg_s.items()}).T.to_excel(xw, sheet_name="delta_A_regression")
    REG_MAIN["data"].to_excel(xw, sheet_name="delta_A_regression_days", index=False)
    if CLOSURE is not None:
        CLOSURE.rename(index=MN).to_excel(xw, sheet_name="delta_A_closure")
    pd.DataFrame([AHMD]).to_excel(xw, sheet_name="delta_A_ahmedabad", index=False)
    if TRO_TABLE is not None:
        TRO_TABLE.to_excel(xw, sheet_name="delta_A_TROPESS", index=False)
    PUB_CHECK.to_excel(xw, sheet_name="row0_published_check", index=False)
    SENS.to_excel(xw, sheet_name="sensitivity_all", index=False)
    SENS[SENS.period == "Mar–May"].to_excel(xw, sheet_name="sensitivity_MarMay", index=False)
    TORN.to_excel(xw, sheet_name="tornado_spearman", index=False)
    DIAG.to_excel(xw, sheet_name="endmember_dexcess_check", index=False)
    POOL_TABLE.to_excel(xw, sheet_name="solved_evaporating_pool", index=False)
    assump.to_excel(xw, sheet_name="assumptions", index=False)
print("Saved", xlsx)

def g(case, period, key):
    r = SENS[(SENS.case == case) & (SENS.period == period)].iloc[0]
    return r[f"{key} median"], r[f"{key} 2.5%"], r[f"{key} 97.5%"]

M = CASES[1][0]
MCG = CASES[2][0]
cg_labels = {lab for lab, cfg in CASES if cfg.get("method") == "CG"}
mam_rows = SENS[(SENS.period == "Mar–May") & ~SENS.case.isin(cg_labels) & ~SENS.case.str.startswith("1.")]
stable = mam_rows[mam_rows["% draws with f_T outside 0–1"] < 5]   # unstable configurations reported separately
lo_all, hi_all = stable["T % of total median"].min(), stable["T % of total median"].max()
lo_rec, hi_rec = stable["T % of recycled median"].min(), stable["T % of recycled median"].max()
tro_txt = ""
if TRO_TABLE is not None:
    t_ = TRO_DA["region"]; a_ = TRO_TABLE[TRO_TABLE.region == "Abu (2°)"].set_index("month")
    tro_txt = (f"Its isotopic composition δ_A was estimated from TROPESS AIRS-Aqua L2 HDO retrievals at ~825 hPa (≈ site altitude). "
               f"Because the retrievals over Mt Abu are biased low relative to the in-situ CRDS (by "
               f"{abs(a_.sat_bias_at_abu).min():.0f}–{abs(a_.sat_bias_at_abu).max():.0f} ‰ in δD, monthly; DOF ≈ {a_.mean_dof.mean():.1f}), "
               f"δ_A was taken as the CRDS value plus the satellite-derived regional difference (18–30°N, 60–73°E minus a 2° box around Abu: "
               f"{t_.loc[3,'sat_minus_abu']:+.0f}, {t_.loc[4,'sat_minus_abu']:+.0f}, {t_.loc[5,'sat_minus_abu']:+.0f} ‰ for Mar, Apr, May), "
               f"assuming a regionally uniform retrieval bias; a ±{TRO_BIAS_SD_D:.0f} ‰ (1σ) term for non-uniform bias was propagated. "
               f"Limited vertical sensitivity means satellite differences likely underestimate the true regional contrast.")
txt = f"""
METHODS (draft) – Isotopic partitioning of evaporation and transpiration
Observed daytime vapour was first corrected for advected moisture. The advected fraction f_A was the HYSPLIT ocean share
(q-weighted; March {100*FA_MAIN.loc[3,'f']:.0f} %, April {100*FA_MAIN.loc[4,'f']:.0f} %, May {100*FA_MAIN.loc[5,'f']:.0f} %).
{tro_txt}
The evapotranspired vapour, δ_ET = (δ_obs − f_A·δ_A)/(1 − f_A), was partitioned with the equilibrium-vapour line
(Horita & Wesolowski, 1994; ERA5 T at ~1200 m) and a kinetic line of slope 0.88–1.0 (ratio of diffusive fractionation
factors; Merlivat, 1978). All inputs were propagated by Monte Carlo ({N_MC} draws): CRDS precision (0.05/0.5 ‰;
Padhya et al.) plus a systematic calibration term, source-water spread, f_A and δ_A. Transpired vapour was taken as
isotopically identical to the source water (isotopic steady state); allowing 0–2 ‰ root-zone enrichment is shown in the supplement.

RESULT (MAIN, S1 + advected correction): transpiration = {g(M,'Mar–May','T % of recycled')[0]:.0f} % of recycled vapour
[95 %: {g(M,'Mar–May','T % of recycled')[1]:.0f}–{g(M,'Mar–May','T % of recycled')[2]:.0f}] and {g(M,'Mar–May','T % of total')[0]:.0f} % of total vapour
[{g(M,'Mar–May','T % of total')[1]:.0f}–{g(M,'Mar–May','T % of total')[2]:.0f}] in Mar–May.
By month (% of recycled): Mar {g(M,'Mar','T % of recycled')[0]:.0f}, Apr {g(M,'Apr','T % of recycled')[0]:.0f}, May {g(M,'May','T % of recycled')[0]:.0f}.
Across {len(stable)} stable slope-1 sensitivity configurations (<5 % of draws outside 0–1; δ_A, kinetic slope, f_A, sources,
meteorology, data selection) the Mar–May median ranged {lo_rec:.0f}–{hi_rec:.0f} % of recycled and {lo_all:.0f}–{hi_all:.0f} % of total vapour.
Craig–Gordon (supplement): {g(MCG,'Mar–May','T % of recycled')[0]:.0f} % of recycled, but δ¹⁸O and δ²H disagree (endmember_dexcess_check):
the observed negative d-excess of δ_ET cannot be produced by open-water evaporation, so the CG assumptions are violated here.
Original submission values (two-end-member, no advection): 36.5 % of recycled, 28.3 % of total.
"""
with open(os.path.join(OUT_DIR, "methods_and_results_draft.txt"), "w", encoding="utf-8") as f:
    f.write(txt)
print(txt)
