#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=============================================================================
 Mt. Abu vapour isotopes -- COMPREHENSIVE ML / SHAP ANALYSIS v6
 (revision, part 1)
 v6 = v4 (unchanged, stages A-G) + stage H. It writes to the SAME folder as
 v4 (ml_comprehensive_v4) with the same settings, so stages C-G are loaded
 from the v4 cache; A and B recompute in seconds; only H is new.

 H. INTERVENTIONAL SHAP FIGURE (the manuscript's ozone figure)
    new19, models with the published hyperparameters on all data (all
    months, Feb and Dec included), interventional TreeSHAP on Mar-May rows
    against a fixed 200-row Mar-May background (the Fig 6 SHAP type).
    50 refits on a 2-day block bootstrap of the training rows. Figure: all
    Mar-May hours as points + ONE band = 95 % bootstrap range of the binned
    median curve. o3_900 hinge breakpoint with CI (report only, not drawn),
    SHAP ranges (individual hours vs typical curve), and a check of how many
    of new19 an interventional ranking of the candidates would keep.
=============================================================================

 A. SELECTION, REPRODUCED
    Pareto -> coupling -> family-wise uncentred VIF on the table the
    published run used (SELECTION_TABLE, default the uncorrected one), with
    o3_1000 dropped. Checked against the saved notebook outputs (913/56
    windows, cell 27, cell 28, cell 29).

 B. PREDICTOR SETS (fixed rule, never chosen by test score)
    RANK RULE (as v2): one dart model with the published settings, fitted on
    ALL months of the time-corrected table, d18O; TreeSHAP (path-dependent)
    on Mar-May rows; mean |SHAP|; top 19 after removing skt (the manuscript
    procedure: top 20 minus skt). Checks logged: d2H ranking, combined
    ranking, all-months ranking.
        published19 : the paper's 19 (cell 51)
        new19       : the rule's top 19
        core15      : published19 AND new19 (15 expected)

 C. MEMORY / BLOCK LENGTH
    e-folding time of the d18O anomaly ACF (hour x month mean removed).
    Main block length MAIN_BLOCK_DAYS (2 d). Supplementary curve over
    1-30 d blocks.

 D. MAIN PERFORMANCE (2-day blocks, all sets on the SAME blocks)
    Random contiguous blocks (no gap) never touching Feb/Dec, plus blocks
    inside Mar-May. One model per block trained on all other rows (all
    months). single LGBMRegressor and MultiOutputRegressor, both isotopes.
    Pooled RMSE / R2 / skill vs hour x month climatology, block-bootstrap
    95 % CI, paired differences between sets. One extra row: gbdt + hour
    sin/cos on new19 (tuned once on blocked folds; comparison only).

 E. THRESHOLD SENSITIVITY (full chain, one at a time)
    For each Pareto / coupling / VIF value, the others at baseline:
    selection -> candidates -> whole-data model -> SHAP ranking -> top 19
    (fewer if fewer survive) -> paired blocked dRMSE vs baseline (2-day
    blocks, bootstrap CI), single and multi, both isotopes. Unique candidate
    and final sets are computed once. Recall / precision vs published19 and
    new19. Supplement: full grid of the SELECTION part (no model scores) as
    heatmaps.

 F. TREE vs KERNEL SHAP (Mar-May)
    Path-dependent and interventional TreeSHAP, KernelSHAP at several
    nsamples with repeats, same background. Background check.

 G. SHAP UNCERTAINTY
    2-day block bootstrap of the training data, B refits per set; fixed
    Mar-May rows: importance CIs, rank CIs, top-k frequency, dependence
    bands, hinge breakpoint CIs (o3_900 in ppbv), group SHAP (by variable
    and by level), and a day-of-year confound run (doy sin/cos added).

 Every stage is cached in OUTDIR/cache (delete a file to redo that stage).

 Run:   python abu_ml_comprehensive_v6.py              (real data)
        python abu_ml_comprehensive_v6.py --selftest   (synthetic, minutes)
        Jupyter: %run the file, or import it and call main() / main(True)
        --stages AH       runs only some stages (A and B always run), e.g.
                          only the new figure: --stages H
=============================================================================
"""

import os
import sys
import json
import time
import pickle
import hashlib
import argparse
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # 1 thread per process; parallelism via joblib

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# =============================================================================
#                                  CONFIG
# =============================================================================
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
DIR_900   = os.path.join(BASE_DIR, "900_950hPa")
MET_CSV   = os.path.join(BASE_DIR, "Press_2023_", "Met_abu_.csv")
XLSX_CRDS = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
OUTDIR    = os.path.join(BASE_DIR, "ml_comprehensive_v4")
TABLES_CACHE = os.path.join(BASE_DIR, "ml_blocked_v3", "tables_cache.pkl")
#   ^ reuses the v2/v3 table cache if it exists; otherwise rebuilt from raw

N_JOBS = -1                      # joblib workers; LightGBM itself uses 1 thread
BLOCK_CHUNK = 48                 # blocks per saved chunk (progress + resume)

# ---- A. selection ----------------------------------------------------------
SELECTION_TABLE = "uncorrected"  # 'uncorrected' reproduces the published run
                                 # exactly | 'corrected' = time-corrected table
VIF_MODE   = "uncentered"        # as the original (statsmodels < 0.14)
DROP_VARS  = ["o3_1000"]         # no 1000-hPa variables
MANUAL_DROP = ["skt"]            # dropped by hand after ranking (as the paper)
BASELINE   = dict(pareto=0.70, coupling=0.40, vif=50.0)
LEGACY_COUPLING = True           # coupling 0.40 -> cut-offs 373 (6 h) / 22 (5 d)
N_TOP      = 19

# ---- B. ranking rule ---------------------------------------------------------
RANK_TARGET = "Corr_18O"
SHAP_MONTHS = [3, 4, 5]
RANK_SEED   = 42

# ---- models (published hyperparameters, no grid search) -------------------
TARGETS = ["Corr_18O", "Corr_dD"]
TAG = {"Corr_18O": "18O", "Corr_dD": "dD"}
LGB_PARAMS = dict(objective="regression", boosting_type="dart", metric="mse",
                  n_estimators=300, max_depth=7, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=0,
                  reg_alpha=0.05, reg_lambda=0.04, verbose=-1)
MODEL_TYPES = ["single", "multi"]          # LGBMRegressor | MultiOutputRegressor
GBDT_HOUR_ROW = True                        # extra comparison row on new19
GBDT_BASE = dict(objective="regression", boosting_type="gbdt", n_estimators=400,
                 learning_rate=0.05, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
GBDT_GRID = [dict(max_depth=d, num_leaves=2 ** d - 1, min_child_samples=m)
             for d in (3, 5) for m in (50, 200)]
INNER_FOLDS, INNER_GROUP_DAYS = 3, 7

# ---- C/D. blocks -----------------------------------------------------------
MAIN_BLOCK_DAYS = 2
N_MAIN_RANDOM   = 500             # random 2-day blocks (anywhere but Feb/Dec)
N_MAIN_MAM      = 100             # 2-day blocks inside Mar-May
MAM_WINDOW      = ("2023-03-01", "2023-06-01")
EXCLUDE_TEST_MONTHS = []        # [] = every month can be tested (as v2); [2, 12] = v3
N_BOOT_CI       = 2000            # bootstrap resamples of blocks for CIs
CURVE_LENGTHS   = [1, 2, 3, 5, 7, 15, 30]
CURVE_SEEDS     = {1: 200, 2: 200, 3: 200, 5: 100, 7: 100, 15: 60, 30: 60}
CURVE_MAM       = 40
CURVE_SETS      = ["published19", "new19"]

# ---- E. sensitivity ----------------------------------------------------------
SWEEP = dict(pareto=[0.60, 0.70, 0.80, 0.90],
             coupling=[0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80],
             vif=[5, 10, 20, 35, 50, 70])
N_ABL_BLOCKS   = 150              # the first N of the main random 2-day blocks
N_ABL_MAM      = 40               # the first N of the main Mar-May blocks
ABL_MODEL_TYPES = ["single", "multi"]
GRID_HEATMAPS  = True             # selection-only grid for the supplement

# ---- F. Tree vs Kernel -------------------------------------------------------
KERNEL_SETS     = ["new19", "published19"]
KERNEL_TARGETS  = ["Corr_18O"]
KERNEL_ROWS     = 200             # Mar-May rows explained by KernelSHAP
KERNEL_BG       = 50              # background rows (same for Tree-interv.)
KERNEL_BG_FROM  = "all"           # 'all' months (as the original X_train) | 'mam'
KERNEL_NSAMPLES = [100, 500, 2000]
KERNEL_REPEATS  = 3               # repeats at each nsamples (noise)
BG_CHECK        = [("mam", 100), ("mam", 1000), ("all", 1000)]

# ---- G. SHAP uncertainty -------------------------------------------------------
UNC_SETS     = ["candidates", "new19", "core15", "published19"]
#   candidates = all post-VIF candidates: gives how often each makes the top 19
B_BOOT       = 100
B_DOY        = 50                 # day-of-year confound run (main set only)
UNC_MAIN_SET = "new19"
DEP_FEATURES = ["o3_900", "t_300", "pv_700", "q_700"]   # + top of each set
N_DEP_EXTRA  = 2
N_DEP_BINS   = 15
BREAK_FEATURES = ["o3_900"]
TOPK_FREQ    = [5, 10]
O3_TO_PPBV   = 1e9 * 0.6035      # kg/kg -> ppbv

# ---- H. interventional SHAP figure ------------------------------------------
H_SET        = "new19"
H_FEATURES   = ["o3_900", "t_300", "pv_700", "q_700"]     # the Fig 6 panels
H_COLORS     = {"o3_900": "red", "t_300": "tab:blue", "pv_700": "green", "q_700": "green"}
H_B          = 50                 # bootstrap refits
H_BG         = 200                # fixed Mar-May background rows
H_BG_SEED    = 3
H_RANK_CHECK = True

# ---- published selection, from the saved notebook outputs -------------------
PUBLISHED_WINDOWS = {"6h": 913, "5d": 56}
LEGACY_CUTOFF = {"6h": 373, "5d": 22}
WINDOWS = {"6h": (pd.Timedelta(hours=6), 2), "5d": (pd.Timedelta(days=5), 10)}
PUBLISHED_AA3 = ['t_850', 'e', 'r_500', 'w_900', 'w_500', 'o3_850', 'pv_850',
                 'vo_850', 'ttr', 'u_300', 'skt', 'vo_300', 'd_700', 'o3_300',
                 'clwc_850', 'r_700', 'vo_500', 'q_850', 'pv_700', 'd_300',
                 'd_500', 'v_700', 'q_900', 't_500', 'o3_700', 'q_300', 'd_850',
                 'o3_500', 'pv_500', 'sshf', 'u_900', 'u_850', 'v_900', 'u_500',
                 'w_850', 'r_900', 'q_500', 'u_700', 'pv_900', 'r_300',
                 'D-excess', 'o3_900', 't_700', 'slhf', 'd_900', 'w_300',
                 't_300', 'r_850', 't_900', 'q_700', 'pv_300', 'v_850', 'w_700',
                 'vo_700', 'v_300', 'blh', 'vo_900', 'v_500']   # cell 27
PUBLISHED_AFTER_VIF = ['t_500', 't_700', 't_300', 'pv_850', 'pv_700', 'pv_500',
                       'pv_900', 'pv_300', 'vo_850', 'vo_300', 'vo_500',
                       'vo_700', 'vo_900', 'q_850', 'q_900', 'q_300', 'q_500',
                       'q_700', 'r_500', 'r_700', 'r_900', 'r_300', 'r_850',
                       'u_300', 'u_500', 'u_700', 'v_700', 'v_300', 'v_500',
                       'd_700', 'd_300', 'd_500', 'd_850', 'd_900', 'w_900',
                       'o3_300', 'o3_700', 'o3_500', 'o3_900', 'ttr', 'skt',
                       'sshf', 'D-excess', 'blh']               # cell 28
PUBLISHED_CELL29_VIF = {'q_700': 8.835610, 'r_500': 5.065814,
                        'r_900': 22.959229, 'r_850': 23.705669}
PUBLISHED_19 = ['t_500', 't_300', 'pv_700', 'vo_900', 'q_700', 'r_700',
                'r_900', 'r_850', 'u_300', 'u_500', 'v_700', 'v_500',
                'o3_700', 'pv_850', 'r_500', 'pv_900', 'o3_500', 'q_850',
                'o3_900']                                        # cell 51

VIF_FAMILIES = ["t_", "pv_", "vo_", "q_", "r_", "u_", "v_", "d_", "w_", "o3_"]
NOT_PREDICTORS = ["Corr_18O", "Corr_dD", "D-excess", "PPM.1", "RAIN"]
HOUR_FEATURES = ["hour_sin", "hour_cos"]
DOY_FEATURES = ["doy_sin", "doy_cos"]

COLS_ = ['blh', 'cape', 'e', 'skt', 'slhf', 'sshf', 'ttr',
         'tp', 'd_300', 'd_500', 'd_700', 'd_850', 'd_900', 'o3_300', 'o3_500',
         'o3_700', 'o3_850', 'o3_900', 'pv_300', 'pv_500', 'pv_700', 'pv_850',
         'pv_900', 'r_300', 'r_500', 'r_700', 'r_850', 'r_900', 'ciwc_300',
         'ciwc_500', 'ciwc_700', 'ciwc_850', 'ciwc_900', 'clwc_300', 'clwc_500',
         'clwc_700', 'clwc_850', 'clwc_900', 'q_300', 'q_500', 'q_700', 'q_850',
         'q_900', 'crwc_300', 'crwc_500', 'crwc_700', 'crwc_850', 'crwc_900',
         'cswc_300', 'cswc_500', 'cswc_700', 'cswc_850', 'cswc_900', 't_300',
         't_500', 't_700', 't_850', 't_900', 'u_300', 'u_500', 'u_700', 'u_850',
         'o3_1000',
         'u_900', 'v_300', 'v_500', 'v_700', 'v_850', 'v_900', 'w_300',
         'w_500', 'w_700', 'w_850', 'w_900', 'vo_300', 'vo_500', 'vo_700',
         'vo_850', 'vo_900', 'PPM.1', 'Corr_18O', 'Corr_dD',
         'D-excess', 'RAIN', 'time']


# =============================================================================
#                                   DATA
# =============================================================================
def build_merged():
    """Cells 2, 4, 5, 7: ERA5 + CRDS merged on the raw (UTC) time stamp."""
    import xarray as xr
    print("[data] reading raw files ...")
    df_press, cntr_ = pd.DataFrame(), 0
    for f in sorted(os.listdir(DIR_900)):
        path = os.path.join(DIR_900, f)
        if not os.path.isfile(path):
            continue
        try:
            ds = xr.open_dataset(path)
        except Exception:
            continue
        if 'pressure_level' not in ds.coords and 'pressure_level' not in ds.variables:
            ds.close(); continue
        if not np.all(ds['pressure_level'].values == 900):
            ds.close(); continue
        a = ds.mean(dim=['latitude', 'longitude']).to_dataframe().reset_index()
        a = a.drop(columns=['pressure_level'])
        df_press = a if cntr_ == 0 else df_press.merge(a, on='valid_time', how='inner')
        cntr_ += 1
        ds.close()
    if cntr_ == 0:
        raise RuntimeError("No 900-hPa NetCDF files in " + DIR_900)
    df_press = df_press[['valid_time', 'o3', 'r', 'clwc', 'crwc', 't', 'v', 'vo',
                         'd', 'pv', 'ciwc', 'q', 'cswc', 'u', 'w']]
    df_press.columns = df_press.columns + '_900'
    df_press = df_press.rename(columns={'valid_time_900': 'time'})

    met_cols = ['time'] + [c for c in COLS_ if not c.endswith('_900') and c not in
                           ('PPM.1', 'Corr_18O', 'Corr_dD', 'D-excess', 'RAIN', 'time')]
    df_met = pd.read_csv(MET_CSV)[met_cols]
    df_met['time'] = pd.to_datetime(df_met['time'])
    df_met = df_met.merge(df_press, on='time', how='inner').dropna().drop_duplicates()

    crds = pd.read_excel(XLSX_CRDS)
    crds['RAIN'] = crds['RAIN'].fillna(0)
    crds = crds.dropna()
    h = crds.resample('h', on='Date').mean(numeric_only=True)
    h['time'] = h.index
    h = h.reset_index(drop=True)[['time', 'PPM', '18O', 'dD', 'PPM.1', 'Corr_18O',
                                  'Corr_dD', 'D-excess', 'RAIN']]
    out = df_met.merge(h, on='time', how='inner').dropna().reset_index(drop=True)
    out['time'] = pd.to_datetime(out['time'])
    return out


def finish(df):
    """Cells 12-13: dropna, column order, PPM.1 > 5000, Month."""
    df = df.dropna()[COLS_].reset_index(drop=True)
    df = df[df['PPM.1'] > 5000].reset_index(drop=True)
    df['Month'] = df['time'].dt.month
    return df


def utc_to_lst(df):
    """Cell 9: ERA5 columns +5 h, CRDS columns unchanged, outer merge."""
    lst = [c for c in ['PPM', '18O', 'dD', 'PPM.1', 'Corr_18O', 'Corr_dD',
                       'D-excess', 'RAIN'] if c in df.columns]
    utc = [c for c in df.columns if c not in lst + ['time']]
    a = df[['time'] + utc].copy()
    a['time'] = a['time'] + pd.to_timedelta(5, unit='h')
    b = df[['time'] + lst].copy()
    return pd.merge(a, b, on='time', how='outer').sort_values('time').reset_index(drop=True)


def load_tables():
    if os.path.exists(TABLES_CACHE):
        print("[data] loading cache", TABLES_CACHE)
        with open(TABLES_CACHE, "rb") as fh:
            return pickle.load(fh)
    merged = build_merged()
    t = dict(uncorrected=finish(merged), corrected=finish(utc_to_lst(merged)))
    os.makedirs(os.path.dirname(TABLES_CACHE), exist_ok=True)
    with open(TABLES_CACHE, "wb") as fh:
        pickle.dump(t, fh)
    return t


def synthetic_tables(seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2023-02-21 11:00", "2023-12-29 02:00", freq="h")
    t = t[rng.random(len(t)) > 0.15]
    n, hours = len(t), t.hour.values
    lat = np.cumsum(rng.normal(size=(n, 6)), axis=0) / 30.0
    lat += np.sin(2 * np.pi * hours / 24)[:, None] * rng.normal(size=6)
    df = pd.DataFrame({c: lat @ rng.normal(size=6) + rng.normal(scale=.5, size=n)
                       for c in COLS_ if c != 'time'})
    df['PPM.1'] = 12000 + 3000 * rng.random(n)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.97 * ar[i - 1] + rng.normal(scale=0.4)
    df['Corr_18O'] = (-10 + 1.5 * df['t_300'] - df['o3_900'] + .8 * df['q_700']
                      + ar + rng.normal(scale=.5, size=n))
    df['Corr_dD'] = 8 * df['Corr_18O'] + 10 + rng.normal(scale=4, size=n)
    df['D-excess'] = df['Corr_dD'] - 8 * df['Corr_18O']
    df['RAIN'] = (rng.random(n) > 0.97).astype(float)
    df['time'] = t
    merged = df
    return dict(uncorrected=finish(merged), corrected=finish(utc_to_lst(merged)))




def add_time_features(df):
    """hour and day-of-year sin/cos, stored as float32-exact values (shap's
    interventional TreeSHAP works in float32; few distinct values could
    otherwise round onto a split threshold and break additivity)."""
    df = df.copy()
    h = df['time'].dt.hour.to_numpy()
    d = df['time'].dt.day_of_year.to_numpy()
    f32 = lambda v: v.astype(np.float32).astype(float)
    df['hour_sin'], df['hour_cos'] = f32(np.sin(2 * np.pi * h / 24)), f32(np.cos(2 * np.pi * h / 24))
    df['doy_sin'], df['doy_cos'] = f32(np.sin(2 * np.pi * d / 365.25)), f32(np.cos(2 * np.pi * d / 365.25))
    return df


# =============================================================================
#                               CACHING + LOG
# =============================================================================
class Run:
    """Output folder, cache and report log."""

    def __init__(self, outdir):
        self.out = outdir
        self.cache_dir = os.path.join(outdir, "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.lines = []

    def log(self, s=""):
        print(s, flush=True)
        self.lines.append(str(s))

    def path(self, name):
        return os.path.join(self.out, name)

    def cached(self, name, key, fn):
        """Return fn() cached under name; recomputed if key (config) changed."""
        h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:10]
        p = os.path.join(self.cache_dir, "%s_%s.pkl" % (name, h))
        if os.path.exists(p):
            with open(p, "rb") as fh:
                self.log("   (cached: %s)" % os.path.basename(p))
                return pickle.load(fh)
        t = time.time()
        r = fn()
        with open(p, "wb") as fh:
            pickle.dump(r, fh)
        self.log("   (%s computed in %.1f min)" % (name, (time.time() - t) / 60))
        return r

    def save_report(self):
        with open(self.path("report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.lines))


# =============================================================================
#                          A. SELECTION (cached covariances)
# =============================================================================
def scaled(df, drop=()):
    cols = [c for c in COLS_ if c != 'time' and c not in drop and c in df.columns]
    X = df[cols].to_numpy(float)
    lo, hi = X.min(0), X.max(0)
    return pd.DataFrame((X - lo) / np.where(hi > lo, hi - lo, 1.0), columns=cols)


def window_covs(times, Xs, length, min_rows):
    """Non-overlapping windows from the first time stamp; kept if they end
    before the last time stamp and hold >= min_rows rows (original loop)."""
    t0, tl = times.iloc[0], times.iloc[-1]
    k = ((times - t0) // length).to_numpy().astype(int)
    ends = t0 + (np.arange(k.max() + 1) + 1) * length
    valid = (ends < tl) & (np.bincount(k, minlength=len(ends)) >= min_rows)
    X = Xs.to_numpy()
    out = []
    for w in np.flatnonzero(valid):
        W = X[k == w]
        W = W - W.mean(0)
        out.append(np.abs(W.T @ W) / (W.shape[0] - 1))
    return np.array(out)


def pareto_thr(covs, frac):
    il = np.tril_indices(covs.shape[1], k=-1)
    thr = np.zeros(len(covs))
    for i, C in enumerate(covs):
        h, b = np.histogram(C[il], bins='auto')
        c = b[:-1] + np.diff(b) / 2
        js = np.flatnonzero(np.cumsum(h)[:-1] > frac * h.sum()) + 1
        thr[i] = c[js[0]] if len(js) else 0.0
    return thr


def vif_values(X, mode=None):
    """VIF_i = G_ii (G^-1)_ii. Uncentred = OLS without intercept on the
    MinMax-scaled values, as statsmodels < 0.14 (the original run)."""
    mode = mode or VIF_MODE
    X = np.asarray(X, float)
    if X.shape[1] == 1:
        return np.array([1.0])
    if mode == 'centered':
        X = X - X.mean(0)
    G = X.T @ X
    v = np.diag(G) * np.diag(np.linalg.pinv(G))
    return np.where(np.isfinite(v), v, np.inf)


def family_vif(Xs, cands, vif_max, mode=None):
    """Cell 26: one pass per family, keep VIF < vif_max, keep the first if
    the whole family fails; single-level set (no '_') separately."""
    kept = []
    for fam in VIF_FAMILIES:
        m = [c for c in cands if c.startswith(fam)]
        if not m:
            continue
        ok = [c for c, v in zip(m, vif_values(Xs[m], mode)) if v < vif_max]
        kept += ok if ok else [m[0]]
    single = [c for c in cands if '_' not in c]
    if single:
        kept += [c for c, v in zip(single, vif_values(Xs[single], mode)) if v < vif_max]
    return kept


class Selection:
    def __init__(self, df):
        t = time.time()
        self.Xs = scaled(df, DROP_VARS)
        self.cols = list(self.Xs.columns)
        self.i18, self.iD = self.cols.index('Corr_18O'), self.cols.index('Corr_dD')
        self.covs = {n: window_covs(df['time'], self.Xs, L, mr)
                     for n, (L, mr) in WINDOWS.items()}
        self.n_win = {n: len(c) for n, c in self.covs.items()}
        self._thr = {}
        self.secs = time.time() - t

    def thr(self, name, frac):
        k = (name, round(frac, 6))
        if k not in self._thr:
            self._thr[k] = pareto_thr(self.covs[name], frac)
        return self._thr[k]

    def cutoff(self, name, coupling):
        if LEGACY_COUPLING and abs(coupling - 0.40) < 1e-9:
            return LEGACY_CUTOFF[name]
        return coupling * self.n_win[name]

    def coupled(self, pareto, coupling):
        keep = set()
        for name, covs in self.covs.items():
            th = self.thr(name, pareto)[:, None]
            score = (covs[:, :, self.i18] > th).sum(0) + (covs[:, :, self.iD] > th).sum(0)
            sc = pd.Series(score, index=self.cols).drop(['PPM.1'], errors='ignore')
            keep |= set(sc[sc > self.cutoff(name, coupling)].index)
        return keep - set(TARGETS)

    def run(self, pareto, coupling, vif):
        aa3 = self.coupled(pareto, coupling)
        # published aa3 order first (the VIF 'keep first' rule depends on it)
        order = [c for c in PUBLISHED_AA3 if c in aa3] + sorted(aa3 - set(PUBLISHED_AA3))
        after = family_vif(self.Xs, order, vif)
        cands = [c for c in after if c not in NOT_PREDICTORS]
        return dict(aa3=order, after_vif=after, candidates=cands)


def check_reproduction(sel, base, R):
    v29 = vif_values(sel.Xs[list(PUBLISHED_CELL29_VIF)])
    d29 = float(np.max(np.abs(v29 - np.array(list(PUBLISHED_CELL29_VIF.values())))))
    ok_aa3 = set(base['aa3']) == set(PUBLISHED_AA3)
    ok_vif = set(base['after_vif']) == set(PUBLISHED_AFTER_VIF)
    R.log("   windows 6h/5d: %d/%d (published %d/%d)"
          % (sel.n_win['6h'], sel.n_win['5d'], PUBLISHED_WINDOWS['6h'], PUBLISHED_WINDOWS['5d']))
    R.log("   coupling list = cell 27: %s | post-VIF list = cell 28: %s | "
          "cell-29 VIF max diff %.4f" % (ok_aa3, ok_vif, d29))
    if not ok_aa3:
        R.log("      coupling missing %s extra %s" % (sorted(set(PUBLISHED_AA3) - set(base['aa3'])),
                                                    sorted(set(base['aa3']) - set(PUBLISHED_AA3))))
    if not ok_vif:
        R.log("      VIF missing %s extra %s" % (sorted(set(PUBLISHED_AFTER_VIF) - set(base['after_vif'])),
                                               sorted(set(base['after_vif']) - set(PUBLISHED_AFTER_VIF))))
    return dict(aa3_exact=ok_aa3, vif_exact=ok_vif, cell29_maxdiff=d29)


# =============================================================================
#                          MODELS + B. RANKING RULE
# =============================================================================
def make_model(seed, kind="dart", params=None):
    import lightgbm as lgb
    if kind == "dart":
        return lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed, n_jobs=1)
    return lgb.LGBMRegressor(**GBDT_BASE, **(params or {}), random_state=seed, n_jobs=1)


def fit_predict(train, test, feats, seed, kind="dart", model_type="single", params=None):
    """Returns {target: predictions}. 'multi' = sklearn MultiOutputRegressor
    (one clone per target, same random_state)."""
    out = {}
    if model_type == "multi":
        from sklearn.multioutput import MultiOutputRegressor
        m = MultiOutputRegressor(make_model(seed, kind, params))
        m.fit(train[feats], train[TARGETS])
        P = m.predict(test[feats])
        return {tg: P[:, i] for i, tg in enumerate(TARGETS)}
    for tg in TARGETS:
        p = params[tg] if (kind == "gbdt" and params and tg in params) else params
        m = make_model(seed, kind, p)
        m.fit(train[feats], train[tg])
        out[tg] = m.predict(test[feats])
    return out


def shap_rank(df, feats, target=RANK_TARGET, months=SHAP_MONTHS, seed=RANK_SEED):
    """Whole-data dart model; mean |path-dependent TreeSHAP| on `months`."""
    m = make_model(seed).fit(df[feats], df[target])
    X = df.loc[df['Month'].isin(months), feats] if months else df[feats]
    c = m.predict(X, pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(c).mean(0), index=feats).sort_values(ascending=False)


def top_n(rank, n=N_TOP):
    return [f for f in rank.index if f not in MANUAL_DROP][:n]


# =============================================================================
#                          C. DECORRELATION
# =============================================================================
def acf_hourly(df, col, max_lag_h=24 * 20):
    s = df.set_index('time')[col]
    s = s[~s.index.duplicated()]
    x = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq='h')).to_numpy()
    out = np.full(max_lag_h + 1, np.nan)
    for k in range(max_lag_h + 1):
        a, b = x[:len(x) - k], x[k:]
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() > 50:
            out[k] = np.corrcoef(a[ok], b[ok])[0, 1]
    return out


def decorrelation(df):
    d = df[['time']].copy()
    g = df.groupby([df['time'].dt.month, df['time'].dt.hour])
    res = {}
    for tg in TARGETS:
        d['raw_' + TAG[tg]] = df[tg]
        d['anom_' + TAG[tg]] = df[tg] - g[tg].transform('mean')
    acf = pd.DataFrame({k: acf_hourly(d, k) for k in d.columns if k != 'time'})
    acf.index.name = 'lag_h'
    for c in acf:
        below = np.flatnonzero(acf[c].to_numpy() < 1 / np.e)
        res[c] = int(below[0]) if len(below) else len(acf) - 1
    return acf, res


# =============================================================================
#                          BLOCKS + EVALUATION
# =============================================================================
def touches_excluded(start, end):
    if not EXCLUDE_TEST_MONTHS:
        return False
    hrs = pd.date_range(start, end - pd.Timedelta(hours=1), freq='h')
    return bool(np.isin(hrs.month, EXCLUDE_TEST_MONTHS).any())


def draw_block(times, days, seed, mode="random"):
    """Contiguous block of `days` days, start uniform at random (seeded, so a
    seed gives the same block for every set); redrawn if it touches an
    excluded month or < 1/3 of its hours have data. Same seeds as v2/v3."""
    rng = np.random.default_rng((10_000 if mode == "random" else 50_000) + 97 * days + seed)
    if mode == "mam":
        t0, t1 = pd.Timestamp(MAM_WINDOW[0]), pd.Timestamp(MAM_WINDOW[1])
    else:
        t0, t1 = times.min(), times.max()
    span = (t1 - t0) - pd.Timedelta(days=days)
    need = max(12, int(0.33 * 24 * days))
    for _ in range(5000):
        start = (t0 + span * rng.random()).floor('h')
        end = start + pd.Timedelta(days=days)
        if touches_excluded(start, end):
            continue
        if ((times >= start) & (times < end)).sum() >= need:
            return start, end
    raise RuntimeError("no block with enough rows for %d days" % days)


def make_blocks(times, days, n_random, n_mam):
    bl = [dict(days=days, mode="random", seed=s) for s in range(n_random)]
    bl += [dict(days=days, mode="mam", seed=s) for s in range(n_mam)]
    for i, b in enumerate(bl):
        b['start'], b['end'] = draw_block(times, days, b['seed'], b['mode'])
        b['bid'] = "%s_%02dd_%03d" % (b['mode'], days, b['seed'])
    return bl


def climatology(train, test, target):
    tr = train.assign(h=train['time'].dt.hour, m=train['time'].dt.month)
    te = test.assign(h=test['time'].dt.hour, m=test['time'].dt.month)
    hm = tr.groupby(['h', 'm'])[target].mean().to_dict()
    hh = tr.groupby('h')[target].mean()
    p = pd.Series([hm.get((a, b), np.nan) for a, b in zip(te['h'], te['m'])],
                  index=te.index, dtype=float)
    return p.fillna(te['h'].map(hh)).fillna(tr[target].mean()).to_numpy()


def eval_block(df, block, specs):
    """specs: {name: dict(feats, kind, model_types, params)}. One block:
    train on everything else, predict the block, for every spec."""
    mask = ((df['time'] >= block['start']) & (df['time'] < block['end'])).to_numpy()
    train, test = df.loc[~mask], df.loc[mask]
    seed = block['seed']
    clim = {tg: climatology(train, test, tg) for tg in TARGETS}
    rows = []
    for name, sp in specs.items():
        for mt in sp['model_types']:
            pr = fit_predict(train, test, sp['feats'], seed, sp['kind'], mt, sp.get('params'))
            for tg in TARGETS:
                rows.append(pd.DataFrame(dict(
                    bid=block['bid'], mode=block['mode'], days=block['days'],
                    time=test['time'].to_numpy(), set=name, model=mt,
                    target=TAG[tg], obs=test[tg].to_numpy(), pred=pr[tg],
                    clim=clim[tg])))
    return pd.concat(rows, ignore_index=True)


def run_blocks(df, blocks, specs, R, label):
    """Runs the blocks in chunks of BLOCK_CHUNK. Each finished chunk is saved
    in the cache folder, so an interrupted run resumes where it stopped.
    One block is first timed in the main process (a hang there is not a
    parallel problem) and a progress line with an ETA follows every chunk.
    LightGBM is pinned to 1 thread inside the workers (no OpenMP
    oversubscription)."""
    from joblib import Parallel, delayed, parallel_config
    cols = sorted(set(sum([sp['feats'] for sp in specs.values()], []))
                  | set(TARGETS) | {'time', 'Month'})
    d = df[cols]
    key = hashlib.md5(json.dumps(dict(s={k: [v['feats'], v['kind'], v['model_types'], v.get('params')]
                                          for k, v in specs.items()},
                                       b=[x['bid'] for x in blocks], p=LGB_PARAMS, g=GBDT_BASE),
                                  sort_keys=True, default=str).encode()).hexdigest()[:10]
    n_fits = sum(len(sp['model_types']) * len(TARGETS) for sp in specs.values())
    R.log("   %s: %d blocks x %d specs (%d model fits per block)" % (label, len(blocks), len(specs), n_fits))
    t = time.time()
    first = eval_block(d, blocks[0], specs)
    t1 = time.time() - t
    R.log("   one block in the main process: %.1f s -> rough total %.0f min on %d workers"
          % (t1, t1 * len(blocks) / max(1, os.cpu_count() if N_JOBS == -1 else N_JOBS) / 60,
             os.cpu_count() if N_JOBS == -1 else N_JOBS))
    out, t0 = [first], time.time()
    rest = blocks[1:]
    chunks = [rest[i:i + BLOCK_CHUNK] for i in range(0, len(rest), BLOCK_CHUNK)]
    for ci, ch in enumerate(chunks):
        p = os.path.join(R.cache_dir, "%s_%s_chunk%03d.pkl" % (label.replace(' ', '_'), key, ci))
        if os.path.exists(p):
            out.append(pd.read_pickle(p))
            continue
        with parallel_config(backend="loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=N_JOBS)(delayed(eval_block)(d, b, specs) for b in ch)
        r = pd.concat(res, ignore_index=True)
        r.to_pickle(p)
        out.append(r)
        done = sum(len(c) for c in chunks[:ci + 1])
        el = time.time() - t0
        print("   [%s] %d/%d blocks, %.1f min, ETA %.1f min"
              % (label, done + 1, len(blocks), el / 60, el / max(done, 1) * (len(rest) - done) / 60),
              flush=True)
    out = pd.concat(out, ignore_index=True)
    for c in ('mode', 'set', 'model', 'target', 'bid'):
        out[c] = out[c].astype('category')
    return out


# ---- pooled metrics with block-bootstrap CIs ----------------------------------
def block_stats(pred, subset):
    """Per block sums for each (set, model, target). subset 'all' = random
    blocks, 'MAM' = Mar-May blocks."""
    s = pred[pred['mode'] == ('random' if subset == 'all' else 'mam')]
    s = s.assign(se=(s['pred'] - s['obs']) ** 2, sec=(s['clim'] - s['obs']) ** 2,
                 yy=s['obs'] ** 2, n=1.0)
    g = s.groupby(['set', 'model', 'target', 'bid'], observed=True)[['n', 'se', 'sec', 'obs', 'yy']].sum()
    return g


def _pooled(n, se, sec, sy, syy):
    rmse = np.sqrt(se / n)
    rmse_c = np.sqrt(sec / n)
    sst = syy - sy ** 2 / n
    return rmse, rmse_c, 1 - se / sst, 1 - rmse / rmse_c


def summarise(pred, ref_set="published19", seed=0):
    """Pooled RMSE / R2 / skill with 95 % block-bootstrap CIs, and paired
    differences vs `ref_set` (same model type) on the same resampled blocks.
    Note: random blocks can overlap, so the CI is the Monte-Carlo spread of
    the pooled score over blocks, not an independent-sample interval."""
    rows, diffs = [], []
    ci = lambda a: np.nanpercentile(a, [2.5, 97.5])
    for subset in ('all', 'MAM'):
        g = block_stats(pred, subset)
        if g.empty:
            continue
        for tag in ('18O', 'dD'):
            sub = g.xs(tag, level='target')
            keys = sorted(set(zip(sub.index.get_level_values('set'),
                                  sub.index.get_level_values('model'))))
            bids = sorted(set(sub.index.get_level_values('bid')))
            nb = len(bids)
            rng = np.random.default_rng(seed)
            W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb)
                          for _ in range(N_BOOT_CI)]).astype(float)
            boot, full = {}, {}
            for k in keys:
                t = sub.loc[k].reindex(bids)
                if t['n'].isna().any():          # spec missing on some block
                    continue
                cols = [t[c].to_numpy() for c in ('n', 'se', 'sec', 'obs', 'yy')]
                full[k] = _pooled(*[c.sum() for c in cols])
                boot[k] = _pooled(*[W @ c for c in cols])
                bs = boot[k]
                beats = np.sqrt(cols[1] / cols[0]) < np.sqrt(cols[2] / cols[0])
                rows.append(dict(subset=subset, target=tag, set=k[0], model=k[1],
                                 n_blocks=nb, n_hours=int(cols[0].sum()),
                                 RMSE=full[k][0], RMSE_lo=ci(bs[0])[0], RMSE_hi=ci(bs[0])[1],
                                 clim_RMSE=full[k][1], R2=full[k][2], R2_lo=ci(bs[2])[0],
                                 R2_hi=ci(bs[2])[1], skill=full[k][3],
                                 skill_lo=ci(bs[3])[0], skill_hi=ci(bs[3])[1],
                                 beats_clim_pct=100 * beats.mean()))
            for k in boot:
                r = (ref_set, k[1])
                if k[0] == ref_set or r not in boot:
                    continue
                d = boot[k][0] - boot[r][0]
                diffs.append(dict(subset=subset, target=tag, set=k[0], model=k[1],
                                  ref=ref_set, dRMSE=full[k][0] - full[r][0],
                                  dRMSE_lo=np.percentile(d, 2.5), dRMSE_hi=np.percentile(d, 97.5),
                                  dskill=full[k][3] - full[r][3],
                                  p_better=float(np.mean(d < 0))))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def tune_gbdt(df, feats, target, seed=42):
    """Small grid on blocked folds (whole 7-day chunks) of `df`."""
    from sklearn.model_selection import GroupKFold
    grp = ((df['time'] - df['time'].min()) // pd.Timedelta(days=INNER_GROUP_DAYS)).to_numpy()
    X, y = df[feats].to_numpy(), df[target].to_numpy()
    best, best_rmse = None, np.inf
    for g in GBDT_GRID:
        err = []
        for tr, va in GroupKFold(n_splits=INNER_FOLDS).split(X, y, grp):
            m = make_model(seed, "gbdt", g).fit(X[tr], y[tr])
            err.append(np.sqrt(np.mean((m.predict(X[va]) - y[va]) ** 2)))
        if np.mean(err) < best_rmse:
            best, best_rmse = g, np.mean(err)
    return best


# =============================================================================
#                          E. THRESHOLD SENSITIVITY
# =============================================================================
def _rank_many(cor, cand_sets):
    """SHAP ranking for every unique candidate set (parallel)."""
    from joblib import Parallel, delayed
    cand_sets = [c for c in cand_sets if len(c)]
    res = Parallel(n_jobs=N_JOBS)(delayed(shap_rank)(cor, list(c)) for c in cand_sets)
    return dict(zip(cand_sets, res))


def selection_table(sel, cor, configs, sets):
    """configs: list of (name, param, value, cfg). Selection -> ranking ->
    final set for each, with overlap metrics."""
    out = [(n, p, v, cfg, sel.run(**cfg)) for n, p, v, cfg in configs]
    ranks = _rank_many(cor, sorted({tuple(s['candidates']) for *_, s in out}))
    rows = []
    for n, p, v, cfg, s in out:
        c = tuple(s['candidates'])
        final = top_n(ranks[c]) if c in ranks else []
        P, N = set(sets['published19']), set(sets['new19'])
        F = set(final)
        rows.append(dict(config=n, param=p, value=v, **cfg,
                         n_coupled=len(s['aa3']), n_after_vif=len(s['after_vif']),
                         n_candidates=len(c), n_final=len(final),
                         recall_pub=len(F & P) / len(P), precision_pub=len(F & P) / max(len(F), 1),
                         recall_new=len(F & N) / len(N), jaccard_new=len(F & N) / max(len(F | N), 1),
                         candidates=json.dumps(list(c)), final=json.dumps(final)))
    return pd.DataFrame(rows)


def oat_configs():
    cf = [("baseline", "baseline", np.nan, dict(BASELINE))]
    for p, vals in SWEEP.items():
        for v in vals:
            if abs(v - BASELINE[p]) < 1e-9:
                continue
            c = dict(BASELINE)
            c[p] = float(v)
            cf.append(("%s=%g" % (p, v), p, float(v), c))
    return cf


def grid_configs():
    return [("p%g_c%g_v%g" % (p, c, v), "grid", np.nan,
             dict(pareto=float(p), coupling=float(c), vif=float(v)))
            for p in SWEEP['pareto'] for c in SWEEP['coupling'] for v in SWEEP['vif']]


def sensitivity(sel, cor, sets, blocks, R):
    oat = R.cached("sens_oat_selection",
                   dict(s=SWEEP, b=BASELINE, t=SELECTION_TABLE, v=VIF_MODE, l=LEGACY_COUPLING,
                        n=N_TOP, p=LGB_PARAMS, d=DROP_VARS, m=MANUAL_DROP),
                   lambda: selection_table(sel, cor, oat_configs(), sets))
    # unique final sets -> ids
    uniq = {}
    for f in oat['final']:
        if f not in uniq and len(json.loads(f)):
            uniq[f] = "S%02d" % len(uniq)
    oat['set_id'] = oat['final'].map(uniq)
    base_id = oat.loc[oat['config'] == 'baseline', 'set_id'].iloc[0]
    R.log("   %d OAT settings -> %d unique candidate sets, %d unique final sets "
          "(each evaluated once)" % (len(oat), oat['candidates'].nunique(), len(uniq)))
    specs = {sid: dict(feats=json.loads(f), kind="dart", model_types=ABL_MODEL_TYPES)
             for f, sid in uniq.items()}
    pred = R.cached("sens_blocks", dict(sp={k: v['feats'] for k, v in specs.items()},
                                        b=[b['bid'] for b in blocks], p=LGB_PARAMS,
                                        mt=ABL_MODEL_TYPES, x=EXCLUDE_TEST_MONTHS),
                    lambda: run_blocks(cor, blocks, specs, R, "sensitivity"))
    summ, diff = summarise(pred, ref_set=base_id)
    # attach dRMSE to each config (baseline row gets 0)
    for subset in ('all', 'MAM'):
        for tag in ('18O', 'dD'):
            for mt in ABL_MODEL_TYPES:
                d = diff[(diff['subset'] == subset) & (diff['target'] == tag) & (diff['model'] == mt)]
                d = d.set_index('set')
                k = "%s_%s_%s" % (tag, subset, mt)
                for col in ('dRMSE', 'dRMSE_lo', 'dRMSE_hi', 'p_better'):
                    oat[col + '_' + k] = oat['set_id'].map(d[col]) if len(d) else np.nan
                    oat.loc[oat['set_id'] == base_id, col + '_' + k] = 0.0 if col != 'p_better' else np.nan
                s = summ[(summ['subset'] == subset) & (summ['target'] == tag) & (summ['model'] == mt)]
                oat['RMSE_' + k] = oat['set_id'].map(s.set_index('set')['RMSE'])
    oat.to_csv(R.path("E_sensitivity_oat.csv"), index=False)
    summ.to_csv(R.path("E_sensitivity_set_scores.csv"), index=False)
    if len(ABL_MODEL_TYPES) > 1 and 'multi' in ABL_MODEL_TYPES:
        a = pred[pred['model'] == 'single'].reset_index(drop=True)
        b = pred[pred['model'] == 'multi'].reset_index(drop=True)
        R.log("   single vs MultiOutput: max |prediction difference| = %.2e"
              % float(np.max(np.abs(a['pred'].to_numpy() - b['pred'].to_numpy()))))
    show = ['config', 'n_candidates', 'n_final', 'recall_pub', 'precision_pub', 'recall_new',
            'set_id', 'dRMSE_18O_all_single', 'dRMSE_lo_18O_all_single',
            'dRMSE_hi_18O_all_single', 'dRMSE_dD_all_single']
    show = [c for c in show if c in oat]
    R.log(oat[show].round(3).to_string(index=False))

    grid = None
    if GRID_HEATMAPS:
        grid = R.cached("sens_grid_selection",
                        dict(s=SWEEP, t=SELECTION_TABLE, v=VIF_MODE, n=N_TOP, p=LGB_PARAMS,
                             l=LEGACY_COUPLING, d=DROP_VARS, m=MANUAL_DROP),
                        lambda: selection_table(sel, cor, grid_configs(), sets))
        grid.to_csv(R.path("E_supp_grid_selection.csv"), index=False)
    return oat, grid


# =============================================================================
#                          F. TREE vs KERNEL SHAP
# =============================================================================
def _kernel_job(model, bg, rows, ns, rep):
    import shap
    np.random.seed(1000 + rep)
    cols = list(bg.columns)                              # plain function: shap
    f = lambda A: model.predict(pd.DataFrame(np.asarray(A, float), columns=cols))
    e = shap.KernelExplainer(f, np.asarray(bg, float))  # cannot wrap LGBMRegressor
    v = e.shap_values(np.asarray(rows, float), nsamples=ns, silent=True)
    return ns, rep, np.asarray(v).reshape(len(rows), -1)


def _interv(model, bg, X):
    import shap
    e = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
    return np.asarray(e.shap_values(X, check_additivity=False))


def tree_vs_kernel(cor, sets, R):
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    mam = cor[cor['Month'].isin(SHAP_MONTHS)]
    rows_out, store = [], {}
    for sname in KERNEL_SETS:
        feats = sets[sname]
        for tg in KERNEL_TARGETS:
            m = make_model(RANK_SEED).fit(cor[feats], cor[tg])
            X = mam[feats].sample(min(KERNEL_ROWS, len(mam)), random_state=0)
            src = cor[feats] if KERNEL_BG_FROM == 'all' else mam[feats]
            bg = src.sample(min(KERNEL_BG, len(src)), random_state=1)
            meth = {'tree_path': m.predict(X, pred_contrib=True)[:, :-1],
                    'tree_interv': _interv(m, bg, X)}
            res = Parallel(n_jobs=N_JOBS)(delayed(_kernel_job)(m, bg, X, ns, r)
                                          for ns in KERNEL_NSAMPLES for r in range(KERNEL_REPEATS))
            for ns, r, v in res:
                meth['kernel_%d_r%d' % (ns, r)] = v
            ref = meth['tree_interv']
            imp_ref = np.abs(ref).mean(0)
            for k, v in meth.items():
                imp = np.abs(v).mean(0)
                top_ref, top_k = set(np.argsort(-imp_ref)[:10]), set(np.argsort(-imp)[:10])
                rows_out.append(dict(set=sname, target=TAG[tg], method=k,
                                     nsamples=int(k.split('_')[1]) if k.startswith('kernel') else np.nan,
                                     spearman_rank_vs_interv=spearmanr(imp, imp_ref)[0],
                                     top10_overlap=len(top_ref & top_k),
                                     r_values_vs_interv=np.corrcoef(v.ravel(), ref.ravel())[0, 1],
                                     rel_rmse_vs_interv=np.sqrt(np.mean((v - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)),
                                     **{'imp_' + f: i for f, i in zip(feats, imp)}))
            # background check on all Mar-May rows
            Xa = mam[feats]
            bgc = {'path_dependent': m.predict(Xa, pred_contrib=True)[:, :-1]}
            for frm, n in BG_CHECK:
                s2 = cor[feats] if frm == 'all' else mam[feats]
                bgc['interv_%s_%d' % (frm, n)] = _interv(m, s2.sample(min(n, len(s2)), random_state=2), Xa)
            imp_p = np.abs(bgc['path_dependent']).mean(0)
            for k, v in bgc.items():
                imp = np.abs(v).mean(0)
                rows_out.append(dict(set=sname, target=TAG[tg], method='bgcheck_' + k,
                                     spearman_rank_vs_interv=spearmanr(imp, imp_p)[0],
                                     top10_overlap=len(set(np.argsort(-imp_p)[:10]) & set(np.argsort(-imp)[:10])),
                                     **{'imp_' + f: i for f, i in zip(feats, imp)}))
            store[(sname, TAG[tg])] = dict(feats=feats, meth=meth, bgc=bgc, X=X)
    tab = pd.DataFrame(rows_out)
    return tab, store


# =============================================================================
#                          G. SHAP UNCERTAINTY
# =============================================================================
def var_group(f):
    if f in HOUR_FEATURES:
        return 'hour'
    if f in DOY_FEATURES:
        return 'doy'
    return f.rsplit('_', 1)[0] if '_' in f else f


def level_group(f):
    if f in HOUR_FEATURES + DOY_FEATURES:
        return 'time'
    s = f.rsplit('_', 1)[-1]
    return s + ' hPa' if s.isdigit() else 'single level'


def to_units(f, x):
    x = np.asarray(x, float)
    if f.startswith('o3_'):
        return x * O3_TO_PPBV, '%s (ppbv)' % f
    if f.startswith('pv_'):
        return x * 1e6, '%s (PVU)' % f
    if f.startswith('q_'):
        return x * 1e3, '%s (g/kg)' % f
    if f.startswith('t_'):
        return x, '%s (K)' % f
    return x, f


def hinge_fit(x, y):
    """Continuous one-break piecewise-linear fit; break searched over the
    5-95 % quantiles of x. Returns break, slope below, slope above."""
    best = (np.nan, np.nan, np.nan, np.inf)
    for c in np.unique(np.quantile(x, np.linspace(.05, .95, 91))):
        A = np.column_stack([np.ones_like(x), x, np.maximum(x - c, 0)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = np.sum((A @ coef - y) ** 2)
        if sse < best[3]:
            best = (c, coef[1], coef[1] + coef[2], sse)
    return best[:3]


def chunk_rows(times, days):
    k = ((times - times.min()) // pd.Timedelta(days=days)).to_numpy()
    return [np.flatnonzero(k == i) for i in np.unique(k)]


def boot_one(df, feats, b, chunks, mam_idx, dep, brk_feats):
    """b = 0: the full data (reference fit, RANK_SEED); b > 0: 2-day block
    bootstrap of the training rows. SHAP on the fixed Mar-May rows."""
    if b == 0:
        idx, seed = np.arange(len(df)), RANK_SEED
    else:
        rng = np.random.default_rng(777_000 + b)
        idx, seed = np.concatenate([chunks[i] for i in rng.integers(0, len(chunks), len(chunks))]), b
    tr = df.iloc[idx]
    Xm = df.iloc[mam_idx][feats]
    vg = pd.Series([var_group(f) for f in feats])
    lg = pd.Series([level_group(f) for f in feats])
    out = {}
    for tg in TARGETS:
        m = make_model(seed).fit(tr[feats], tr[tg])
        sv = m.predict(Xm, pred_contrib=True)[:, :-1]
        r = dict(imp=np.abs(sv).mean(0))
        r['grp_var'] = {g: np.abs(sv[:, (vg == g).to_numpy()].sum(1)).mean() for g in vg.unique()}
        r['grp_lev'] = {g: np.abs(sv[:, (lg == g).to_numpy()].sum(1)).mean() for g in lg.unique()}
        r['dep'] = {}
        for f, (bidx, nb) in dep.items():
            y = sv[:, feats.index(f)]
            r['dep'][f] = np.array([np.median(y[bidx == i]) if (bidx == i).any() else np.nan
                                    for i in range(nb)])
        r['brk'] = {f: hinge_fit(to_units(f, Xm[f].to_numpy())[0], sv[:, feats.index(f)])
                    for f in brk_feats if f in feats}
        if b == 0:
            r['sv'] = sv.astype(np.float32)
        out[TAG[tg]] = r
    return out


def shap_bootstrap(cor, feats, B, R, label):
    from joblib import Parallel, delayed
    mam_idx = np.flatnonzero(cor['Month'].isin(SHAP_MONTHS).to_numpy())
    Xm = cor.iloc[mam_idx]
    rank0 = shap_rank(cor, feats)
    dep_f = [f for f in DEP_FEATURES if f in feats]
    dep_f += [f for f in top_n(rank0, len(feats)) if f not in dep_f][:N_DEP_EXTRA]
    dep, edges = {}, {}
    for f in dep_f:
        x = to_units(f, Xm[f].to_numpy())[0]
        e = np.unique(np.quantile(x, np.linspace(0, 1, N_DEP_BINS + 1)))
        edges[f] = e
        dep[f] = (np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2), len(e) - 1)
    chunks = chunk_rows(cor['time'], MAIN_BLOCK_DAYS)
    d = cor[sorted(set(feats) | set(TARGETS) | {'time', 'Month'})]
    R.log("   %s: %d features, %d refits, %d Mar-May rows, %d bootstrap chunks of %d d"
          % (label, len(feats), B, len(mam_idx), len(chunks), MAIN_BLOCK_DAYS))
    res = Parallel(n_jobs=N_JOBS, verbose=1)(
        delayed(boot_one)(d, feats, b, chunks, mam_idx, dep, BREAK_FEATURES) for b in range(B + 1))
    return dict(feats=feats, res=res, edges=edges, dep_f=dep_f, mam_idx=mam_idx)


def summarise_boot(bt, sname):
    feats, res = bt['feats'], bt['res']
    rows, grows, brows = [], [], []
    for tag in ('18O', 'dD'):
        I = np.array([r[tag]['imp'] for r in res[1:]])
        ranks = (-I).argsort(1).argsort(1) + 1
        drop = np.array([f in MANUAL_DROP for f in feats])
        Ix = np.where(drop[None, :], -np.inf, I)        # rank after removing skt
        ranks_x = (-Ix).argsort(1).argsort(1) + 1
        for j, f in enumerate(feats):
            rows.append(dict(set=sname, target=tag, feature=f, imp_full=res[0][tag]['imp'][j],
                             imp_mean=I[:, j].mean(), imp_lo=np.percentile(I[:, j], 2.5),
                             imp_hi=np.percentile(I[:, j], 97.5),
                             rank_full=int((-res[0][tag]['imp']).argsort().argsort()[j] + 1),
                             rank_median=np.median(ranks[:, j]),
                             rank_lo=np.percentile(ranks[:, j], 2.5), rank_hi=np.percentile(ranks[:, j], 97.5),
                             **{'freq_top%d' % k: (np.nan if drop[j] else np.mean(ranks_x[:, j] <= k))
                                for k in TOPK_FREQ + [N_TOP]}))
        for kind in ('grp_var', 'grp_lev'):
            for g in res[0][tag][kind]:
                v = np.array([r[tag][kind][g] for r in res[1:]])
                grows.append(dict(set=sname, target=tag, grouping=kind[4:], group=g,
                                  full=res[0][tag][kind][g], mean=v.mean(),
                                  lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
        for f in res[0][tag]['brk']:
            v = np.array([r[tag]['brk'][f] for r in res[1:]])
            f0 = res[0][tag]['brk'][f]
            brows.append(dict(set=sname, target=tag, feature=f, break_full=f0[0],
                              break_median=np.median(v[:, 0]), break_lo=np.percentile(v[:, 0], 2.5),
                              break_hi=np.percentile(v[:, 0], 97.5),
                              slope_below_full=f0[1], slope_above_full=f0[2],
                              slope_below_lo=np.percentile(v[:, 1], 2.5), slope_below_hi=np.percentile(v[:, 1], 97.5),
                              slope_above_lo=np.percentile(v[:, 2], 2.5), slope_above_hi=np.percentile(v[:, 2], 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(grows), pd.DataFrame(brows)


# =============================================================================
#            H. INTERVENTIONAL SHAP FIGURE WITH BOOTSTRAP BAND (v6)
# =============================================================================
def _interv_sv(model, bg, X):
    import shap
    e = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
    return np.asarray(e.shap_values(X, check_additivity=False), dtype=np.float32)


def h_boot_one(d, feats, b, chunks, mam_idx, bg_idx):
    """b = 0: full data, RANK_SEED (the figure's points). b > 0: 2-day block
    bootstrap of the training rows (same seeds as stage G). Interventional
    SHAP on the fixed Mar-May rows against a fixed Mar-May background."""
    if b == 0:
        idx, seed = np.arange(len(d)), RANK_SEED
    else:
        rng = np.random.default_rng(777_000 + b)
        idx, seed = np.concatenate([chunks[i] for i in rng.integers(0, len(chunks), len(chunks))]), b
    tr = d.iloc[idx]
    Xm, bg = d.iloc[mam_idx][feats], d.iloc[bg_idx][feats]
    return {TAG[tg]: _interv_sv(make_model(seed).fit(tr[feats], tr[tg]), bg, Xm) for tg in TARGETS}


def h_run(cor, feats, R):
    from joblib import Parallel, delayed, parallel_config
    mam_idx = np.flatnonzero(cor['Month'].isin(SHAP_MONTHS).to_numpy())
    bg_idx = np.sort(np.random.default_rng(H_BG_SEED).choice(mam_idx, min(H_BG, len(mam_idx)),
                                                              replace=False))
    chunks = chunk_rows(cor['time'], MAIN_BLOCK_DAYS)
    d = cor[sorted(set(feats) | set(TARGETS) | {'time', 'Month'})]
    R.log("   %d refits + full-data fit, %d Mar-May rows, background %d Mar-May rows, "
          "%d chunks of %d d" % (H_B, len(mam_idx), len(bg_idx), len(chunks), MAIN_BLOCK_DAYS))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=N_JOBS, verbose=5)(
            delayed(h_boot_one)(d, feats, b, chunks, mam_idx, bg_idx) for b in range(H_B + 1))
    return dict(feats=feats, res=res, mam_idx=mam_idx, bg_idx=bg_idx)


def h_rank_check(cor, cands, new19, R):
    """Would an interventional ranking of the candidates keep new19?"""
    mam_idx = np.flatnonzero(cor['Month'].isin(SHAP_MONTHS).to_numpy())
    bg_idx = np.sort(np.random.default_rng(H_BG_SEED).choice(mam_idx, min(H_BG, len(mam_idx)),
                                                              replace=False))
    m = make_model(RANK_SEED).fit(cor[cands], cor[RANK_TARGET])
    sv = _interv_sv(m, cor.iloc[bg_idx][cands], cor.iloc[mam_idx][cands])
    rank = pd.Series(np.abs(sv).mean(0), index=cands).sort_values(ascending=False)
    top = top_n(rank)
    return rank, top


def h_summarise(h, cor, R):
    feats, res = h['feats'], h['res']
    Xm = cor.iloc[h['mam_idx']]
    rows, brk = [], []
    for tag in ('18O', 'dD'):
        for f in [f for f in H_FEATURES if f in feats]:
            j = feats.index(f)
            x = to_units(f, Xm[f].to_numpy())[0]
            y0 = res[0][tag][:, j].astype(float)
            e = np.unique(np.quantile(x, np.linspace(0, 1, N_DEP_BINS + 1)))
            bi = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
            med = np.array([[np.median(r[tag][bi == i, j]) if (bi == i).any() else np.nan
                             for i in range(len(e) - 1)] for r in res[1:]])
            lo, hi = np.nanpercentile(med, 2.5, 0), np.nanpercentile(med, 97.5, 0)
            rows.append(dict(target=tag, feature=f,
                             hours_p1=np.percentile(y0, 1), hours_p99=np.percentile(y0, 99),
                             hours_min=y0.min(), hours_max=y0.max(),
                             curve_min=np.nanmin(np.nanmedian(med, 0)),
                             curve_max=np.nanmax(np.nanmedian(med, 0)),
                             band_min=np.nanmin(lo), band_max=np.nanmax(hi)))
            h.setdefault('band', {})[(tag, f)] = (0.5 * (e[:-1] + e[1:]), lo, hi)
            if f in BREAK_FEATURES:
                v = np.array([hinge_fit(x, r[tag][:, j].astype(float)) for r in res[1:]])
                b0 = hinge_fit(x, y0)
                brk.append(dict(target=tag, feature=f, break_full=b0[0],
                                break_median=np.median(v[:, 0]), break_lo=np.percentile(v[:, 0], 2.5),
                                break_hi=np.percentile(v[:, 0], 97.5),
                                slope_below_full=b0[1], slope_above_full=b0[2],
                                slope_below_lo=np.percentile(v[:, 1], 2.5),
                                slope_below_hi=np.percentile(v[:, 1], 97.5),
                                slope_above_lo=np.percentile(v[:, 2], 2.5),
                                slope_above_hi=np.percentile(v[:, 2], 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(brk)


def h_plot(h, cor, R):
    plt = _plt()
    feats, res = h['feats'], h['res']
    Xm = cor.iloc[h['mam_idx']]
    pf = [f for f in H_FEATURES if f in feats]
    ncol = 2 if len(pf) == 4 else len(pf)
    nrow = int(np.ceil(len(pf) / ncol))
    for tag in ('18O', 'dD'):
        fig, ax = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.3 * nrow))
        for a, f, lab in zip(np.ravel(ax), pf, 'abcdefgh'):
            x, xl = to_units(f, Xm[f].to_numpy())
            col = H_COLORS.get(f, '#c0392b')
            a.scatter(x, res[0][tag][:, feats.index(f)], s=5, color=col, alpha=.55,
                      edgecolors='none', rasterized=True, zorder=2, label='hours (full-data model)')
            mid, lo, hi = h['band'][(tag, f)]
            a.fill_between(mid, lo, hi, color='0.15', alpha=.25, lw=0, zorder=1,
                           label='95 %% bootstrap band (%d refits)' % (len(res) - 1))
            a.axhline(0, color='k', lw=.6)
            a.set_xlabel(xl); a.set_ylabel('Impact on %s (‰)' % ISO[tag])
            a.text(-0.12, 1.04, lab + ')', transform=a.transAxes, fontsize=12, fontweight='bold')
        np.ravel(ax)[0].legend(fontsize=7, loc='upper right')
        for a in np.ravel(ax)[len(pf):]:
            a.set_visible(False)
        fig.tight_layout()
        fig.savefig(R.path("H_shap_interventional_%s_%s.png" % (H_SET, tag)), dpi=300)
        plt.close(fig)


def stage_h(cor, sets, R):
    feats = sets[H_SET]
    R.log("\n[H] interventional SHAP (Mar-May background) on %s, 2-day block bootstrap" % H_SET)
    h = R.cached("H_interv_" + H_SET, dict(f=feats, B=H_B, bg=H_BG, s=H_BG_SEED,
                                          L=MAIN_BLOCK_DAYS, p=LGB_PARAMS),
                 lambda: h_run(cor, feats, R))
    rng_tab, brk = h_summarise(h, cor, R)
    rng_tab.to_csv(R.path("H_shap_ranges.csv"), index=False)
    brk.to_csv(R.path("H_breakpoints.csv"), index=False)
    R.log("   SHAP ranges (‰): hours = individual Mar-May hours; curve = typical effect "
          "(median of binned medians); band = 95 % bootstrap band")
    R.log(rng_tab.round(3).to_string(index=False))
    R.log("   o3_900 breakpoint (hinge fit, ppbv), interventional SHAP:")
    R.log(brk.round(3).to_string(index=False))
    h_plot(h, cor, R)
    if H_RANK_CHECK and 'candidates' in sets:
        rank, top = R.cached("H_rank_check", dict(c=sets['candidates'], bg=H_BG, s=H_BG_SEED,
                                                  p=LGB_PARAMS),
                             lambda: h_rank_check(cor, sets['candidates'], sets['new19'], R))
        rank.to_csv(R.path("H_interventional_ranking_candidates.csv"), header=['mean_abs_shap'])
        R.log("   check: an interventional ranking of the %d candidates keeps %d/%d of new19; "
              "would add %s, drop %s" % (len(sets['candidates']), len(set(top) & set(sets['new19'])),
                                         len(sets['new19']), sorted(set(top) - set(sets['new19'])),
                                         sorted(set(sets['new19']) - set(top))))


# =============================================================================
#                                  PLOTS
# =============================================================================
SET_COL = {'published19': '#7f8c8d', 'core15': '#2e86c1', 'new19': '#c0392b',
           'new19_gbdt_hour': '#e67e22', 'candidates': '#8e44ad'}
ISO = {'18O': 'δ¹⁸O', 'dD': 'δ²H'}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_acf(acf, ef, R):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, tag in zip(ax, ('18O', 'dD')):
        a.plot(acf.index / 24, acf['raw_' + tag], color='0.5', label='%s' % ISO[tag])
        a.plot(acf.index / 24, acf['anom_' + tag], color='#c0392b',
               label='%s anomaly (hour x month mean removed)' % ISO[tag])
        a.axhline(1 / np.e, color='0.6', ls=':')
        a.axvline(ef['anom_' + tag] / 24, color='#c0392b', lw=1)
        a.set_title('anomaly e-folding time: %.1f d' % (ef['anom_' + tag] / 24), fontsize=10)
        a.set_xlabel('lag (days)'); a.set_ylabel('autocorrelation'); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(R.path("C_acf_memory.png"), dpi=200); plt.close(fig)


def plot_main_perf(summ, R, fname="D_main_performance_2d.png"):
    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for i, subset in enumerate(('all', 'MAM')):
        for j, tag in enumerate(('18O', 'dD')):
            a = ax[i, j]
            s = summ[(summ['subset'] == subset) & (summ['target'] == tag)].reset_index(drop=True)
            if s.empty:
                continue
            lab = ['%s\n%s' % (r['set'], r['model']) for _, r in s.iterrows()]
            x = np.arange(len(s))
            for k, r in s.iterrows():
                a.errorbar(k, r['RMSE'], yerr=[[r['RMSE'] - r['RMSE_lo']], [r['RMSE_hi'] - r['RMSE']]],
                           fmt='o', color=SET_COL.get(r['set'], 'k'), capsize=3)
                a.text(k, r['RMSE_hi'], ' R² %.2f\n skill %.2f' % (r['R2'], r['skill']),
                       fontsize=7, ha='center', va='bottom')
            a.axhline(s['clim_RMSE'].iloc[0], color='k', ls='--', lw=1, label='hour x month climatology')
            a.set_xticks(x); a.set_xticklabels(lab, fontsize=7)
            a.set_ylabel('pooled RMSE %s (‰)' % ISO[tag])
            a.set_title('%s, %s blocks (%d)' % (ISO[tag], 'random' if subset == 'all' else 'Mar-May',
                                                s['n_blocks'].iloc[0]), fontsize=10)
            a.legend(fontsize=7, loc='lower right')
            a.margins(y=0.25)
    fig.suptitle('Held-out %d-day blocks: pooled RMSE with 95 %% block-bootstrap CI' % MAIN_BLOCK_DAYS)
    fig.tight_layout(); fig.savefig(R.path(fname), dpi=200); plt.close(fig)


def plot_pred_obs(pred, sname, model, R):
    plt = _plt()
    d = pred[(pred['set'] == sname) & (pred['model'] == model) & (pred['mode'] == 'random')]
    if d.empty:
        return
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    for j, tag in enumerate(('18O', 'dD')):
        s = d[d['target'] == tag]
        mam = s['time'].dt.month.isin(SHAP_MONTHS)
        ax = fig.add_subplot(gs[0, j])
        ax.scatter(s.loc[~mam, 'obs'], s.loc[~mam, 'pred'], s=4, alpha=.3, color='0.55',
                   label='other months', rasterized=True)
        ax.scatter(s.loc[mam, 'obs'], s.loc[mam, 'pred'], s=4, alpha=.3, color='#c0392b',
                   label='Mar-May', rasterized=True)
        lo, hi = np.nanmin(s[['obs', 'pred']].to_numpy()), np.nanmax(s[['obs', 'pred']].to_numpy())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
        txt = []
        for nm, q in (('all', s), ('Mar-May', s[mam])):
            if len(q):
                e = q['pred'] - q['obs']
                rm, rc = np.sqrt((e ** 2).mean()), np.sqrt(((q['clim'] - q['obs']) ** 2).mean())
                r2 = 1 - (e ** 2).sum() / ((q['obs'] - q['obs'].mean()) ** 2).sum()
                txt.append('%s: RMSE %.2f (clim %.2f)  R² %.2f' % (nm, rm, rc, r2))
        ax.text(.02, .98, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=8,
                bbox=dict(fc='white', ec='0.7'))
        ax.set_xlabel('observed %s (‰)' % ISO[tag]); ax.set_ylabel('predicted %s (‰), held out' % ISO[tag])
        ax.legend(loc='lower right', fontsize=8, markerscale=3)
    s = d[d['target'] == '18O'].groupby('time')[['obs', 'pred', 'clim']].mean()
    dl = s.resample('D').mean()
    ax = fig.add_subplot(gs[1, :])
    ax.plot(s.index, s['obs'], '.', ms=1, color='0.75')
    ax.plot(dl.index, dl['obs'], '-o', ms=2.5, lw=1, color='k', label='observed (daily mean)')
    ax.plot(dl.index, dl['pred'], '-o', ms=2.5, lw=1, color=SET_COL.get(sname, 'b'),
            label='predicted, held out (daily mean)')
    ax.plot(dl.index, dl['clim'], '--', lw=1, color='0.45', label='climatology')
    ax.axvspan(pd.Timestamp(MAM_WINDOW[0]), pd.Timestamp(MAM_WINDOW[1]), color='#c0392b', alpha=.07)
    ax.set_ylabel('δ¹⁸O (‰)'); ax.legend(fontsize=8, ncol=3, loc='lower left')
    fig.suptitle('Held-out %d-day blocks: %s, %s (%d blocks)'
                 % (MAIN_BLOCK_DAYS, sname, model, d['bid'].nunique()))
    fig.tight_layout()
    fig.savefig(R.path("D_pred_vs_obs_2d_%s_%s.png" % (sname, model)), dpi=200); plt.close(fig)


def plot_curve(cs, ef, R):
    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for j, tag in enumerate(('18O', 'dD')):
        for subset, ls in (('all', '-o'), ('MAM', '--s')):
            for sname in CURVE_SETS:
                s = cs[(cs['subset'] == subset) & (cs['target'] == tag) & (cs['set'] == sname)
                       ].sort_values('days')
                if s.empty:
                    continue
                for i, (col, lo, hi) in enumerate((('RMSE', 'RMSE_lo', 'RMSE_hi'),
                                                    ('skill', 'skill_lo', 'skill_hi'))):
                    ax[i, j].plot(s['days'], s[col], ls, color=SET_COL.get(sname), label='%s, %s' % (sname, subset))
                    ax[i, j].fill_between(s['days'], s[lo], s[hi], color=SET_COL.get(sname), alpha=.12)
            s = cs[(cs['subset'] == subset) & (cs['target'] == tag) & (cs['set'] == CURVE_SETS[0])
                   ].sort_values('days')
            ax[0, j].plot(s['days'], s['clim_RMSE'], ls, color='k', alpha=.4, label='climatology, ' + subset)
        ax[0, j].set_ylabel('pooled RMSE %s (‰)' % ISO[tag])
        ax[1, j].set_ylabel('skill vs climatology'); ax[1, j].axhline(0, color='k', lw=.7)
        for a in ax[:, j]:
            a.set_xscale('log'); a.set_xticks(CURVE_LENGTHS); a.set_xticklabels(CURVE_LENGTHS)
            a.axvline(ef['anom_18O'] / 24, color='#c0392b', lw=1)
            a.set_xlabel('held-out block length (days)'); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(R.path("C_supp_blocklength_curve.png"), dpi=200); plt.close(fig)


def plot_oat(oat, R):
    plt = _plt()
    base = oat[oat['config'] == 'baseline'].iloc[0]
    params = list(SWEEP)
    fig, ax = plt.subplots(4, len(params), figsize=(5 * len(params), 13), sharey='row')
    for j, p in enumerate(params):
        s = pd.concat([oat[oat['param'] == p], base.to_frame().T.assign(value=BASELINE[p])])
        s = s.astype({'value': float}).sort_values('value')
        x = s['value'].to_numpy(float)
        a = ax[0, j]
        a.plot(x, s['n_candidates'].astype(float), '-o', color='0.5', label='candidates after VIF')
        a.plot(x, s['n_final'].astype(float), '-s', color='k', label='final (≤ %d)' % N_TOP)
        a.set_ylabel('number of variables'); a.legend(fontsize=7)
        a = ax[1, j]
        a.plot(x, s['recall_pub'].astype(float), '-o', color=SET_COL['published19'], label='recall of published 19')
        a.plot(x, s['precision_pub'].astype(float), '--o', color=SET_COL['published19'], label='precision vs published 19')
        a.plot(x, s['recall_new'].astype(float), '-s', color=SET_COL['new19'], label='recall of new 19')
        a.set_ylim(-0.05, 1.05); a.set_ylabel('overlap'); a.legend(fontsize=7)
        for i, subset in ((2, 'all'), (3, 'MAM')):
            a = ax[i, j]
            for tag, mk, col in (('18O', 'o', '#c0392b'), ('dD', 's', '#2e86c1')):
                k = '%s_%s_single' % (tag, subset)
                if 'dRMSE_' + k not in s:
                    continue
                y = s['dRMSE_' + k].astype(float).to_numpy()
                lo = s['dRMSE_lo_' + k].astype(float).to_numpy()
                hi = s['dRMSE_hi_' + k].astype(float).to_numpy()
                a.errorbar(x + (0 if tag == '18O' else 0.004 * (x.max() - x.min() + 1)), y,
                           yerr=[np.nan_to_num(y - lo), np.nan_to_num(hi - y)],
                           fmt='-' + mk, color=col, capsize=3, label=ISO[tag])
            a.axhline(0, color='k', lw=.7)
            a.set_ylabel('ΔRMSE vs baseline (‰)\n%s blocks' % ('random' if subset == 'all' else 'Mar-May'))
            a.legend(fontsize=7)
        for a in ax[:, j]:
            a.axvline(BASELINE[p], color='0.6', ls=':')
        ax[-1, j].set_xlabel(p + (' (fraction of windows)' if p == 'coupling' else ''))
        ax[0, j].set_title('vary %s (others at baseline)' % p)
    fig.tight_layout(); fig.savefig(R.path("E_sensitivity_oat.png"), dpi=200); plt.close(fig)


def plot_grid(grid, R):
    plt = _plt()
    for metric, cmap in (('n_final', 'viridis'), ('recall_pub', 'magma'), ('recall_new', 'magma')):
        vifs = SWEEP['vif']
        fig, ax = plt.subplots(1, len(vifs), figsize=(3.3 * len(vifs), 3.4), sharey=True)
        vmin, vmax = grid[metric].min(), grid[metric].max()
        for a, v in zip(np.atleast_1d(ax), vifs):
            s = grid[grid['vif'] == v].pivot(index='pareto', columns='coupling', values=metric)
            im = a.imshow(s.to_numpy(float), origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
            a.set_xticks(range(s.shape[1])); a.set_xticklabels(['%g' % c for c in s.columns], fontsize=7)
            a.set_yticks(range(s.shape[0])); a.set_yticklabels(['%g' % c for c in s.index], fontsize=7)
            for (r, c), val in np.ndenumerate(s.to_numpy(float)):
                a.text(c, r, ('%d' if metric == 'n_final' else '%.2f') % val, ha='center', va='center',
                       fontsize=6, color='w')
            a.set_title('VIF < %g' % v, fontsize=9); a.set_xlabel('coupling')
        np.atleast_1d(ax)[0].set_ylabel('Pareto')
        fig.colorbar(im, ax=ax, shrink=.8, label=metric)
        fig.savefig(R.path("E_supp_grid_%s.png" % metric), dpi=200, bbox_inches='tight'); plt.close(fig)


def plot_kernel(tab, store, R):
    plt = _plt()
    for (sname, tag), st in store.items():
        feats, meth = st['feats'], st['meth']
        ref = np.abs(meth['tree_interv']).mean(0)
        order = np.argsort(-ref)
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        show = ['tree_path', 'tree_interv'] + ['kernel_%d_r0' % n for n in KERNEL_NSAMPLES]
        w = 0.8 / len(show)
        for i, k in enumerate(show):
            ax[0].bar(np.arange(len(feats)) + i * w, np.abs(meth[k]).mean(0)[order], w, label=k)
        ax[0].set_xticks(np.arange(len(feats)) + 0.4); ax[0].set_xticklabels(np.array(feats)[order], rotation=90, fontsize=7)
        ax[0].set_ylabel('mean |SHAP| %s (‰)' % ISO[tag]); ax[0].legend(fontsize=7)
        s = tab[(tab['set'] == sname) & (tab['target'] == tag) & tab['method'].str.startswith('kernel')]
        ax[1].plot(s['nsamples'], s['spearman_rank_vs_interv'], 'o', color='#c0392b', label='rank Spearman')
        ax[1].plot(s['nsamples'], s['r_values_vs_interv'], 's', color='#2e86c1', label='r of SHAP values')
        ax[1].set_xscale('log'); ax[1].set_xlabel('KernelSHAP nsamples')
        ax[1].set_ylabel('agreement with interventional TreeSHAP'); ax[1].legend(fontsize=7)
        ax[1].set_title('%d repeats per nsamples' % KERNEL_REPEATS, fontsize=9)
        for n, col in ((KERNEL_NSAMPLES[0], '0.6'), (KERNEL_NSAMPLES[-1], '#c0392b')):
            ax[2].scatter(meth['tree_interv'].ravel(), meth['kernel_%d_r0' % n].ravel(), s=3, alpha=.4,
                          color=col, label='nsamples %d' % n)
        lim = np.abs(meth['tree_interv']).max()
        ax[2].plot([-lim, lim], [-lim, lim], 'k--', lw=1)
        ax[2].set_xlabel('interventional TreeSHAP'); ax[2].set_ylabel('KernelSHAP'); ax[2].legend(fontsize=7)
        fig.suptitle('%s, %s: %d Mar-May rows, %d background rows (%s months)'
                     % (sname, ISO[tag], len(st['X']), KERNEL_BG, KERNEL_BG_FROM))
        fig.tight_layout(); fig.savefig(R.path("F_tree_vs_kernel_%s_%s.png" % (sname, tag)), dpi=200)
        plt.close(fig)


def plot_boot(bt, imp, grp, brk, sname, cor, R, bt_doy=None):
    plt = _plt()
    feats = bt['feats']
    Xm = cor.iloc[bt['mam_idx']]
    for tag in ('18O', 'dD'):
        # importance with CI + rank CI
        s = imp[(imp['set'] == sname) & (imp['target'] == tag)].sort_values('imp_full')
        fig, ax = plt.subplots(1, 2, figsize=(12, 0.32 * len(s) + 2))
        y = np.arange(len(s))
        ax[0].errorbar(s['imp_mean'], y, xerr=[s['imp_mean'] - s['imp_lo'], s['imp_hi'] - s['imp_mean']],
                       fmt='o', color=SET_COL.get(sname, 'k'), capsize=2)
        ax[0].plot(s['imp_full'], y, 'kx', label='full-data model')
        ax[0].set_yticks(y); ax[0].set_yticklabels(s['feature'], fontsize=7)
        ax[0].set_xlabel('mean |SHAP| %s (‰), Mar-May' % ISO[tag]); ax[0].legend(fontsize=7)
        ax[1].errorbar(s['rank_median'], y, xerr=[s['rank_median'] - s['rank_lo'], s['rank_hi'] - s['rank_median']],
                       fmt='s', color=SET_COL.get(sname, 'k'), capsize=2)
        ax[1].set_yticks(y); ax[1].set_yticklabels(s['feature'], fontsize=7); ax[1].invert_xaxis()
        ax[1].set_xlabel('rank (median, 95 % interval)')
        if sname == 'candidates':
            for yy, fq in zip(y, s['freq_top%d' % N_TOP]):
                ax[1].text(1.0, yy, ' top-%d in %.0f %%' % (N_TOP, 100 * fq), fontsize=6, va='center',
                           transform=ax[1].get_yaxis_transform())
        fig.suptitle('%s: %d block-bootstrap refits (%d-day chunks)' % (sname, len(bt['res']) - 1, MAIN_BLOCK_DAYS))
        fig.tight_layout(); fig.savefig(R.path("G_importance_ci_%s_%s.png" % (sname, tag)), dpi=200); plt.close(fig)

        # dependence bands
        dep_f = bt['dep_f']
        fig, ax = plt.subplots(1, len(dep_f), figsize=(4.3 * len(dep_f), 3.8))
        for a, f in zip(np.atleast_1d(ax), dep_f):
            x, lab = to_units(f, Xm[f].to_numpy())
            e = bt['edges'][f]
            mid = 0.5 * (e[:-1] + e[1:])
            M = np.array([r[tag]['dep'][f] for r in bt['res'][1:]])
            a.scatter(x, bt['res'][0][tag]['sv'][:, feats.index(f)], s=3, alpha=.2, color='0.5', rasterized=True)
            a.fill_between(mid, np.nanpercentile(M, 2.5, 0), np.nanpercentile(M, 97.5, 0),
                           color=SET_COL.get(sname, 'k'), alpha=.3, label='95 % band')
            a.plot(mid, np.nanmedian(M, 0), '-', color=SET_COL.get(sname, 'k'), label='bootstrap median')
            if bt_doy is not None and f in bt_doy['dep_f']:
                M2 = np.array([r[tag]['dep'][f] for r in bt_doy['res'][1:]])
                a.plot(mid, np.nanmedian(M2, 0), '--', color='k', label='+ day-of-year inputs')
            b = brk[(brk['set'] == sname) & (brk['target'] == tag) & (brk['feature'] == f)]
            if len(b):
                a.axvspan(b['break_lo'].iloc[0], b['break_hi'].iloc[0], color='#f1c40f', alpha=.25,
                          label='break 95 %% CI (%.1f-%.1f)' % (b['break_lo'].iloc[0], b['break_hi'].iloc[0]))
            a.axhline(0, color='k', lw=.6); a.set_xlabel(lab); a.set_ylabel('SHAP %s (‰)' % ISO[tag])
            a.legend(fontsize=6)
        fig.suptitle('%s: Mar-May SHAP dependence with bootstrap bands' % sname)
        fig.tight_layout(); fig.savefig(R.path("G_dependence_bands_%s_%s.png" % (sname, tag)), dpi=200)
        plt.close(fig)

        # group SHAP
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, kind in zip(ax, ('var', 'lev')):
            g = grp[(grp['set'] == sname) & (grp['target'] == tag) & (grp['grouping'] == kind)].sort_values('full')
            yy = np.arange(len(g))
            a.errorbar(g['mean'], yy, xerr=[g['mean'] - g['lo'], g['hi'] - g['mean']], fmt='o',
                       color=SET_COL.get(sname, 'k'), capsize=2)
            a.set_yticks(yy); a.set_yticklabels(g['group'], fontsize=8)
            a.set_xlabel('mean |summed SHAP| %s (‰)' % ISO[tag])
            a.set_title('by %s' % ('variable' if kind == 'var' else 'level'), fontsize=9)
        fig.tight_layout(); fig.savefig(R.path("G_group_shap_%s_%s.png" % (sname, tag)), dpi=200); plt.close(fig)

    # breakpoint distributions
    for f in BREAK_FEATURES:
        if f not in feats:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for a, tag in zip(ax, ('18O', 'dD')):
            v = [r[tag]['brk'][f][0] for r in bt['res'][1:]]
            a.hist(v, bins=25, color=SET_COL.get(sname, 'k'), alpha=.6, label='bootstrap')
            if bt_doy is not None:
                a.hist([r[tag]['brk'][f][0] for r in bt_doy['res'][1:]], bins=25, histtype='step',
                       color='k', label='+ day-of-year inputs')
            a.axvline(bt['res'][0][tag]['brk'][f][0], color='k', lw=1.5, label='full data')
            a.set_xlabel('%s break (%s)' % (f, 'ppbv' if f.startswith('o3') else 'units'))
            a.set_title(ISO[tag]); a.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(R.path("G_breakpoint_%s_%s.png" % (f, sname)), dpi=200); plt.close(fig)


def plot_beeswarm(bt, cor, sname, R):
    try:
        import shap
    except ImportError:
        return
    plt = _plt()
    Xm = cor.iloc[bt['mam_idx']][bt['feats']]
    for tag in ('18O', 'dD'):
        plt.figure()
        shap.summary_plot(bt['res'][0][tag]['sv'], Xm, show=False, max_display=len(bt['feats']))
        plt.title('%s, %s, Mar-May (full-data model)' % (sname, ISO[tag]))
        plt.savefig(R.path("G_beeswarm_%s_%s.png" % (sname, tag)), dpi=200, bbox_inches='tight')
        plt.close('all')


# =============================================================================
#                                  DRIVER
# =============================================================================
def main(selftest=False, stages="ABCDEFGH"):
    global OUTDIR, N_MAIN_RANDOM, N_MAIN_MAM, CURVE_SEEDS, CURVE_MAM, N_ABL_BLOCKS, N_ABL_MAM
    global B_BOOT, B_DOY, KERNEL_ROWS, KERNEL_NSAMPLES, KERNEL_REPEATS, N_BOOT_CI, BG_CHECK
    global SWEEP, CURVE_LENGTHS, H_B, H_BG
    t_all = time.time()
    stages = stages.upper()
    if selftest:
        here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        OUTDIR = os.path.join(here, "selftest_v4")
        LGB_PARAMS['n_estimators'] = 30
        N_MAIN_RANDOM, N_MAIN_MAM, N_ABL_BLOCKS, N_ABL_MAM = 12, 6, 8, 4
        CURVE_LENGTHS = [1, 2, 7]
        CURVE_SEEDS, CURVE_MAM = {1: 6, 2: 6, 7: 4}, 3
        B_BOOT, B_DOY, N_BOOT_CI = 6, 4, 200
        KERNEL_ROWS, KERNEL_NSAMPLES, KERNEL_REPEATS = 20, [100, 300], 2
        BG_CHECK = [("mam", 50), ("all", 100)]
        SWEEP = dict(pareto=[0.6, 0.7, 0.8], coupling=[0.3, 0.4, 0.5], vif=[10, 50])
        H_B, H_BG = 6, 50
        tables = synthetic_tables()
    else:
        tables = load_tables()
    R = Run(OUTDIR)
    unc = tables['uncorrected']
    cor = add_time_features(tables['corrected'])
    sel_df = unc if SELECTION_TABLE == 'uncorrected' else tables['corrected']
    R.log("[data] uncorrected %d rows from %s | corrected %d rows from %s"
          % (len(unc), unc['time'].min(), len(cor), cor['time'].min()))

    # ---- A ------------------------------------------------------------------
    R.log("\n[A] selection on the %s table, VIF %s, dropped %s, baseline %s"
          % (SELECTION_TABLE, VIF_MODE, DROP_VARS, BASELINE))
    sel = Selection(sel_df)
    base = sel.run(**BASELINE)
    rep = check_reproduction(sel, base, R)
    R.log("   %d coupled -> %d after VIF -> %d candidates"
          % (len(base['aa3']), len(base['after_vif']), len(base['candidates'])))

    # ---- B ------------------------------------------------------------------
    R.log("\n[B] predictor sets (rule: dart on all months, %s, TreeSHAP on Mar-May, "
          "top %d without %s)" % (TAG[RANK_TARGET], N_TOP, MANUAL_DROP))
    rank = shap_rank(cor, base['candidates'])
    new19 = top_n(rank)
    core = [f for f in PUBLISHED_19 if f in new19]
    sets = dict(published19=list(PUBLISHED_19), core15=core, new19=new19,
                candidates=list(base['candidates']))
    R.log("   new19  = %s" % new19)
    R.log("   core   = %d of the published 19: %s" % (len(core), core))
    R.log("   new in new19: %s | published but not in new19: %s"
          % ([f for f in new19 if f not in PUBLISHED_19], [f for f in PUBLISHED_19 if f not in new19]))
    if len(core) != 15:
        R.log("   NOTE: core set has %d variables, not 15" % len(core))
    chk = {'dD (Mar-May)': shap_rank(cor, base['candidates'], target='Corr_dD'),
           'd18O (all months)': shap_rank(cor, base['candidates'], months=None)}
    comb = (rank / rank.sum()).add(chk['dD (Mar-May)'] / chk['dD (Mar-May)'].sum(), fill_value=0)
    chk['combined d18O+dD (Mar-May)'] = comb.sort_values(ascending=False)
    for k, r in chk.items():
        t = top_n(r)
        R.log("   check, ranking by %-26s: %2d/%d of new19 | %2d/19 of published"
              % (k, len(set(t) & set(new19)), len(new19), len(set(t) & set(PUBLISHED_19))))
    pd.DataFrame(dict(d18O_MAM=rank, **{k: v for k, v in chk.items()})).to_csv(R.path("B_shap_ranking_candidates.csv"))
    with open(R.path("B_predictor_sets.json"), "w") as fh:
        json.dump(dict(sets=sets, reproduction=rep), fh, indent=1)
    mamc = cor[cor['Month'].isin(SHAP_MONTHS)]
    if 'o3_900' in cor:
        R.log("   Mar-May corr(o3_900, day of year) = %.2f"
              % np.corrcoef(mamc['o3_900'], mamc['time'].dt.day_of_year)[0, 1])

    # ---- C ------------------------------------------------------------------
    acf, ef = decorrelation(cor)
    acf.to_csv(R.path("C_acf.csv"))
    L18 = int(np.ceil(ef['anom_18O'] / 24))
    R.log("\n[C] anomaly e-folding time: d18O %d h (%.1f d), dD %d h (%.1f d) -> %d d; "
          "main block length used: %d d"
          % (ef['anom_18O'], ef['anom_18O'] / 24, ef['anom_dD'], ef['anom_dD'] / 24, L18, MAIN_BLOCK_DAYS))
    if L18 != MAIN_BLOCK_DAYS:
        R.log("   NOTE: e-folding block (%d d) differs from MAIN_BLOCK_DAYS" % L18)
    plot_acf(acf, ef, R)
    blocks = make_blocks(cor['time'], MAIN_BLOCK_DAYS, N_MAIN_RANDOM, N_MAIN_MAM)

    if 'C' in stages:
        R.log("   supplementary block-length curve: %s" % CURVE_LENGTHS)
        cblocks = []
        for L in CURVE_LENGTHS:
            cblocks += make_blocks(cor['time'], L, CURVE_SEEDS.get(L, 60), CURVE_MAM)
        cspecs = {s: dict(feats=sets[s], kind='dart', model_types=['single']) for s in CURVE_SETS}
        cpred = R.cached("C_curve_blocks", dict(b=[b['bid'] for b in cblocks],
                                                s={k: v['feats'] for k, v in cspecs.items()},
                                                p=LGB_PARAMS, x=EXCLUDE_TEST_MONTHS),
                         lambda: run_blocks(cor, cblocks, cspecs, R, "block-length curve"))
        cs = []
        for L, d in cpred.groupby('days'):
            s, _ = summarise(d)
            cs.append(s.assign(days=L))
        cs = pd.concat(cs, ignore_index=True)
        cs.to_csv(R.path("C_supp_blocklength_summary.csv"), index=False)
        plot_curve(cs, ef, R)

    # ---- D ------------------------------------------------------------------
    if 'D' in stages:
        R.log("\n[D] main performance, %d-day blocks: %d random + %d Mar-May; test months "
              "excluded %s" % (MAIN_BLOCK_DAYS, N_MAIN_RANDOM, N_MAIN_MAM, EXCLUDE_TEST_MONTHS))
        specs = {s: dict(feats=sets[s], kind='dart', model_types=MODEL_TYPES)
                 for s in ('published19', 'core15', 'new19')}
        if GBDT_HOUR_ROW:
            fh_ = new19 + HOUR_FEATURES
            tuned = R.cached("D_gbdt_tuning", dict(f=fh_, g=GBDT_GRID, b=GBDT_BASE),
                             lambda: {tg: tune_gbdt(cor, fh_, tg) for tg in TARGETS})
            R.log("   gbdt + hour, tuned once on blocked folds of all data: %s" % tuned)
            specs['new19_gbdt_hour'] = dict(feats=fh_, kind='gbdt', model_types=['single'], params=tuned)
        pred = R.cached("D_main_blocks", dict(b=[b['bid'] for b in blocks],
                                              s={k: v['feats'] for k, v in specs.items()},
                                              p=LGB_PARAMS, mt=MODEL_TYPES, x=EXCLUDE_TEST_MONTHS,
                                              g=GBDT_HOUR_ROW),
                        lambda: run_blocks(cor, blocks, specs, R, "main"))
        pred.to_pickle(R.path("D_heldout_predictions.pkl"))
        summ, diff = summarise(pred, ref_set='published19')
        summ.to_csv(R.path("D_main_summary.csv"), index=False)
        diff.to_csv(R.path("D_main_paired_vs_published19.csv"), index=False)
        _, diff2 = summarise(pred, ref_set='new19')
        diff2.to_csv(R.path("D_main_paired_vs_new19.csv"), index=False)
        cols = ['subset', 'target', 'set', 'model', 'n_blocks', 'RMSE', 'RMSE_lo', 'RMSE_hi',
                'clim_RMSE', 'R2', 'skill', 'skill_lo', 'skill_hi', 'beats_clim_pct']
        R.log(summ[cols].round(3).to_string(index=False))
        R.log("\n   paired dRMSE vs published19 (negative = better):")
        R.log(diff.round(3).to_string(index=False))
        if 'multi' in MODEL_TYPES:
            # positional comparison (rows are written in the same order for both;
            # a merge on time would pair duplicate time stamps wrongly)
            ms = set(pred.loc[pred['model'] == 'multi', 'set'].astype(str))
            a = pred[(pred['model'] == 'single') & pred['set'].astype(str).isin(ms)]
            b = pred[pred['model'] == 'multi']
            R.log("   single vs MultiOutputRegressor: max |pred difference| = %.2e over %d predictions"
                  % (np.max(np.abs(a['pred'].to_numpy() - b['pred'].to_numpy())), len(b)))
        plot_main_perf(summ, R)
        for s in specs:
            plot_pred_obs(pred, s, 'single', R)

    # ---- E ------------------------------------------------------------------
    if 'E' in stages:
        R.log("\n[E] threshold sensitivity (one at a time, full chain), %d random + %d Mar-May "
              "%d-day blocks" % (N_ABL_BLOCKS, N_ABL_MAM, MAIN_BLOCK_DAYS))
        ab = [b for b in blocks if b['mode'] == 'random'][:N_ABL_BLOCKS] + \
             [b for b in blocks if b['mode'] == 'mam'][:N_ABL_MAM]
        oat, grid = sensitivity(sel, cor, sets, ab, R)
        plot_oat(oat, R)
        if grid is not None:
            plot_grid(grid, R)

    # ---- F ------------------------------------------------------------------
    if 'F' in stages:
        R.log("\n[F] TreeSHAP vs KernelSHAP, Mar-May, %d rows, %d background rows (%s)"
              % (KERNEL_ROWS, KERNEL_BG, KERNEL_BG_FROM))
        tab, store = R.cached("F_kernel", dict(s={k: sets[k] for k in KERNEL_SETS}, t=KERNEL_TARGETS,
                                                r=KERNEL_ROWS, b=KERNEL_BG, f=KERNEL_BG_FROM,
                                                n=KERNEL_NSAMPLES, k=KERNEL_REPEATS, c=BG_CHECK, p=LGB_PARAMS),
                              lambda: tree_vs_kernel(cor, sets, R))
        tab.to_csv(R.path("F_tree_vs_kernel.csv"), index=False)
        R.log(tab[['set', 'target', 'method', 'spearman_rank_vs_interv', 'top10_overlap',
                   'r_values_vs_interv', 'rel_rmse_vs_interv']].round(3).to_string(index=False))
        R.log("   (bgcheck_* rows: Spearman / top-10 overlap vs path-dependent TreeSHAP, all Mar-May rows)")
        plot_kernel(tab, store, R)

    # ---- G ------------------------------------------------------------------
    if 'G' in stages:
        R.log("\n[G] SHAP uncertainty: %d-day block bootstrap, %d refits per set"
              % (MAIN_BLOCK_DAYS, B_BOOT))
        I, Gp, Bk = [], [], []
        bts = {}
        for s in UNC_SETS:
            bts[s] = R.cached("G_boot_" + s, dict(f=sets[s], B=B_BOOT, L=MAIN_BLOCK_DAYS, p=LGB_PARAMS,
                                                  d=DEP_FEATURES, n=N_DEP_BINS, k=BREAK_FEATURES),
                              lambda s=s: shap_bootstrap(cor, sets[s], B_BOOT, R, s))
            a, b, c = summarise_boot(bts[s], s)
            I.append(a); Gp.append(b); Bk.append(c)
        bt_doy = None
        if B_DOY:
            fd = sets[UNC_MAIN_SET] + DOY_FEATURES
            bt_doy = R.cached("G_boot_doy", dict(f=fd, B=B_DOY, L=MAIN_BLOCK_DAYS, p=LGB_PARAMS,
                                                 d=DEP_FEATURES, n=N_DEP_BINS, k=BREAK_FEATURES),
                              lambda: shap_bootstrap(cor, fd, B_DOY, R, UNC_MAIN_SET + "+doy"))
            a, b, c = summarise_boot(bt_doy, UNC_MAIN_SET + '+doy')
            I.append(a); Gp.append(b); Bk.append(c)
        I, Gp, Bk = (pd.concat(x, ignore_index=True) for x in (I, Gp, Bk))
        I.to_csv(R.path("G_importance_ci.csv"), index=False)
        Gp.to_csv(R.path("G_group_shap_ci.csv"), index=False)
        Bk.to_csv(R.path("G_breakpoints.csv"), index=False)
        R.log("   breakpoints (hinge fit on Mar-May SHAP):")
        R.log(Bk.round(2).to_string(index=False))
        if 'candidates' in UNC_SETS:
            c = I[(I['set'] == 'candidates') & (I['target'] == '18O')].sort_values(
                'freq_top%d' % N_TOP, ascending=False)
            R.log("   top-%d frequency over refits (d18O, all post-VIF candidates):" % N_TOP)
            R.log(c[['feature', 'rank_full', 'rank_lo', 'rank_hi', 'freq_top%d' % N_TOP]]
                  .round(2).to_string(index=False))
        if bt_doy is not None:
            d = I[(I['set'] == UNC_MAIN_SET + '+doy')]
            R.log("   with day-of-year inputs: doy ranks %s"
                  % d[d['feature'].isin(DOY_FEATURES)][['target', 'feature', 'rank_full']].values.tolist())
            for f in BREAK_FEATURES:
                for tag in ('18O', 'dD'):
                    a = I[(I['set'] == UNC_MAIN_SET) & (I['target'] == tag) & (I['feature'] == f)]
                    b = d[(d['target'] == tag) & (d['feature'] == f)]
                    if len(a) and len(b):
                        R.log("   %s %s: mean|SHAP| %.3f [%.3f-%.3f] -> with doy %.3f [%.3f-%.3f]"
                              % (f, tag, a['imp_mean'].iloc[0], a['imp_lo'].iloc[0], a['imp_hi'].iloc[0],
                                 b['imp_mean'].iloc[0], b['imp_lo'].iloc[0], b['imp_hi'].iloc[0]))
        for s in UNC_SETS:
            plot_boot(bts[s], I, Gp, Bk, s, cor, R, bt_doy if s == UNC_MAIN_SET else None)
            if s != 'candidates':
                plot_beeswarm(bts[s], cor, s, R)

    # ---- H ------------------------------------------------------------------
    if 'H' in stages:
        stage_h(cor, sets, R)

    R.log("\n[done] %.1f min. Outputs in %s" % ((time.time() - t_all) / 60, OUTDIR))
    R.save_report()
    return R


if __name__ == "__main__":
    if "ipykernel" not in sys.modules:
        import matplotlib
        matplotlib.use("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stages", default="ABCDEFGH")
    args, _ = ap.parse_known_args()
    main(selftest=args.selftest, stages=args.stages)
