#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=============================================================================
 Mt. Abu vapour isotopes -- OZONE vs VPD / METEOROLOGY CONFOUNDING CHECK
 (revision: reviewer 1 point 3, reviewer 2 point 7)
 Standalone: needs numpy, pandas, scipy, matplotlib
             (+ xarray and openpyxl only if the table cache is missing)
=============================================================================

 Question: does the isotope-ozone relation survive once the meteorology that
 co-varies with ozone (VPD, temperature, humidity, season) is held fixed?

 Mar-May 2023, three time resolutions:
   hourly  | daily means (>= 12 h) | daytime 09-17 LST means (>= 5 h)
 Isotopes: d18O, dD, d-excess.  Ozone: o3_900 (main) and o3_850 (check), ppbv.

 1. Plain Pearson + Spearman correlation matrices.
 2. Stepwise partial correlation  r(isotope, ozone | controls):
      none -> VPD -> VPD+T -> VPD+T+RH+q -> + station H2O + BLH + LHF
      -> + day of year ; and day of year alone.
    Also r(isotope, VPD | ozone), the reverse check.
 3. Same on daily data after removing the seasonal cycle
    (anomaly from a 15-day running mean) and on day-to-day differences.
 4. Significance: effective sample size from the lag-1 autocorrelation of
    the two residual series (Bretherton et al., 1999, J. Climate 12, 1990),
      n_eff = n (1 - r1x r1y) / (1 + r1x r1y),  t-test with n_eff - 2 - k dof,
    plus a moving-block bootstrap 95 % CI (2-day blocks hourly, 5-day daily).
 5. 50 ppbv threshold: isotope residual (controls removed, ozone NOT used)
    above vs below 50 ppbv, with block-bootstrap CI; and r(isotope, ozone)
    inside low / mid / high VPD terciles (stratification).

 The hourly table is the same "corrected" (ERA5 shifted to local time) table
 the ML scripts use: read from their cache if present, else rebuilt from the
 raw ERA5 / CRDS files exactly as in abu_ml_comprehensive_v4.py.

 Run:   python abu_ozone_confounding.py              (real data)
        python abu_ozone_confounding.py --selftest   (synthetic data)
 Output: BASE_DIR/ozone_confounding/   (CSV tables, 2 figures, summary.txt)
=============================================================================
"""

import os
import sys
import pickle
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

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
TABLES_CACHE = os.path.join(BASE_DIR, "ml_blocked_v3", "tables_cache.pkl")
DIR_900      = os.path.join(BASE_DIR, "900_950hPa")
MET_CSV      = os.path.join(BASE_DIR, "Press_2023_", "Met_abu_.csv")
XLSX_CRDS    = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
OUTDIR       = os.path.join(BASE_DIR, "ozone_confounding")

MONTHS        = [3, 4, 5]                # Mar-May
DAYTIME       = (9, 17)                  # LST hours, inclusive
MIN_H_DAY     = 12                       # hours needed for a daily mean
MIN_H_DAYTIME = 5                        # hours needed for a daytime mean
EXCLUDE_RAIN  = False                    # True: drop hours with RAIN > 0
THRESHOLD     = 50.0                     # ppbv
ANOM_WINDOW   = "15D"                    # running mean removed for anomalies
N_BOOT        = 1000
BLOCK_DAYS    = {"hourly": 2, "daily": 5, "daytime": 5}
SEED          = 0

O3_TO_PPBV = 1e9 * 28.9647 / 47.9982     # kg/kg -> ppbv (= 0.6035e9)

ISOTOPES = {"d18O": "Corr_18O", "dD": "Corr_dD", "dxs": "D-excess"}
OZONE    = ["o3_900", "o3_850"]          # first one is the main series

# readable names of the variables used (built in prepare())
LABEL = {"d18O": "δ18O", "dD": "δD", "dxs": "d-excess",
         "o3_900": "O3 900 hPa", "o3_850": "O3 850 hPa",
         "vpd": "VPD 850", "vpd_900": "VPD 900", "t": "T 850", "rh": "RH 850",
         "q": "q 850", "h2o": "station H2O", "blh": "BLH", "lhf": "LHF", "doy": "day of year"}

# stepwise control sets (VPD, T, RH, q all at 850 hPa: the ERA5 level nearest
# the station, ~190 m below it; 900 hPa is ~690 m below)
STEPS = [
    ("none",              []),
    ("VPD",               ["vpd"]),
    ("VPD+T",             ["vpd", "t"]),
    ("VPD+T+RH+q",        ["vpd", "t", "rh", "q"]),
    ("+H2O+BLH+LHF",      ["vpd", "t", "rh", "q", "h2o", "blh", "lhf"]),
    ("+DOY (all)",        ["vpd", "t", "rh", "q", "h2o", "blh", "lhf", "doy"]),
    ("DOY only",          ["doy"]),
]
FULL = dict(STEPS)["+H2O+BLH+LHF"]       # controls for the threshold test
MATRIX_VARS = ["d18O", "dD", "dxs", "o3_900", "o3_850", "vpd", "vpd_900",
               "t", "rh", "q", "h2o", "blh", "lhf", "doy"]


# =============================================================================
#                                   DATA
# =============================================================================
COLS_ = ['blh', 'cape', 'e', 'skt', 'slhf', 'sshf', 'ttr', 'tp', 'd_300', 'd_500',
         'd_700', 'd_850', 'd_900', 'o3_300', 'o3_500', 'o3_700', 'o3_850', 'o3_900',
         'pv_300', 'pv_500', 'pv_700', 'pv_850', 'pv_900', 'r_300', 'r_500', 'r_700',
         'r_850', 'r_900', 'ciwc_300', 'ciwc_500', 'ciwc_700', 'ciwc_850', 'ciwc_900',
         'clwc_300', 'clwc_500', 'clwc_700', 'clwc_850', 'clwc_900', 'q_300', 'q_500',
         'q_700', 'q_850', 'q_900', 'crwc_300', 'crwc_500', 'crwc_700', 'crwc_850',
         'crwc_900', 'cswc_300', 'cswc_500', 'cswc_700', 'cswc_850', 'cswc_900',
         't_300', 't_500', 't_700', 't_850', 't_900', 'u_300', 'u_500', 'u_700',
         'u_850', 'o3_1000', 'u_900', 'v_300', 'v_500', 'v_700', 'v_850', 'v_900',
         'w_300', 'w_500', 'w_700', 'w_850', 'w_900', 'vo_300', 'vo_500', 'vo_700',
         'vo_850', 'vo_900', 'PPM.1', 'Corr_18O', 'Corr_dD', 'D-excess', 'RAIN', 'time']
CRDS_COLS = ['PPM', '18O', 'dD', 'PPM.1', 'Corr_18O', 'Corr_dD', 'D-excess', 'RAIN']


def build_merged():
    """ERA5 (900 hPa NetCDF + Met csv) + hourly CRDS, merged on UTC time
    (identical to abu_ml_comprehensive_v4.build_merged)."""
    import xarray as xr
    print("[data] cache not found, reading raw files ...")
    df_press, n = None, 0
    for f in sorted(os.listdir(DIR_900)):
        p = os.path.join(DIR_900, f)
        if not os.path.isfile(p):
            continue
        try:
            ds = xr.open_dataset(p)
        except Exception:
            continue
        if 'pressure_level' not in ds.variables or not np.all(ds['pressure_level'].values == 900):
            ds.close(); continue
        a = ds.mean(dim=['latitude', 'longitude']).to_dataframe().reset_index()
        a = a.drop(columns=['pressure_level'])
        df_press = a if n == 0 else df_press.merge(a, on='valid_time', how='inner')
        n += 1
        ds.close()
    if n == 0:
        raise RuntimeError("No 900-hPa NetCDF files in " + DIR_900)
    df_press = df_press[['valid_time', 'o3', 'r', 'clwc', 'crwc', 't', 'v', 'vo',
                         'd', 'pv', 'ciwc', 'q', 'cswc', 'u', 'w']]
    df_press.columns = df_press.columns + '_900'
    df_press = df_press.rename(columns={'valid_time_900': 'time'})
    met_cols = ['time'] + [c for c in COLS_ if not c.endswith('_900')
                           and c not in CRDS_COLS + ['time']]
    met = pd.read_csv(MET_CSV)[met_cols]
    met['time'] = pd.to_datetime(met['time'])
    met = met.merge(df_press, on='time', how='inner').dropna().drop_duplicates()
    crds = pd.read_excel(XLSX_CRDS)
    crds['RAIN'] = crds['RAIN'].fillna(0)
    crds = crds.dropna()
    h = crds.resample('h', on='Date').mean(numeric_only=True)
    h['time'] = h.index
    h = h.reset_index(drop=True)[['time'] + CRDS_COLS]
    out = met.merge(h, on='time', how='inner').dropna().reset_index(drop=True)
    out['time'] = pd.to_datetime(out['time'])
    return out


def utc_to_lst(df):
    """ERA5 columns +5 h so they line up with the CRDS (local) time stamps."""
    lst = [c for c in CRDS_COLS if c in df.columns]
    utc = [c for c in df.columns if c not in lst + ['time']]
    a = df[['time'] + utc].copy()
    a['time'] = a['time'] + pd.to_timedelta(5, unit='h')
    return pd.merge(a, df[['time'] + lst], on='time', how='outer').sort_values('time') \
             .reset_index(drop=True)


def finish(df):
    df = df.dropna()[COLS_].reset_index(drop=True)
    df = df[df['PPM.1'] > 5000].reset_index(drop=True)
    df['Month'] = df['time'].dt.month
    return df


def load_corrected():
    if os.path.exists(TABLES_CACHE):
        print("[data] loading cache", TABLES_CACHE)
        with open(TABLES_CACHE, "rb") as fh:
            return pickle.load(fh)['corrected']
    return finish(utc_to_lst(build_merged()))


def synthetic():
    """Fake Mar-May hourly table in which ozone has NO direct effect: ozone and
    the isotopes share a seasonal trend and a VPD/humidity signal only."""
    rng = np.random.default_rng(1)
    t = pd.date_range("2023-03-01", "2023-05-31 23:00", freq="h")
    t = t[rng.random(len(t)) > 0.2]
    n = len(t)
    doy = t.dayofyear.values.astype(float)
    hr = t.hour.values

    def ar(phi, s):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal(scale=s)
        return x
    season = (doy - doy.mean()) / doy.std()
    dry = ar(0.98, 0.2)                                   # synoptic dryness
    T = 295 + 3 * season + 2 * dry + 2 * np.sin(2 * np.pi * (hr - 9) / 24) + rng.normal(0, .5, n)
    rh = np.clip(40 - 8 * dry - 5 * season + 10 * ar(0.95, 0.3), 5, 98)
    o3 = (55 - 8 * season + 3 * dry + ar(0.97, 0.5)) / O3_TO_PPBV
    h2o = 12000 + 1500 * season - 1200 * dry + 300 * ar(0.9, 1)
    d18 = -14 + 1.2 * season - 0.8 * dry + ar(0.95, 0.4) + rng.normal(0, .5, n)
    dD = 8 * d18 + 12 + rng.normal(0, 3, n)
    df = pd.DataFrame({'time': t, 'Month': t.month, 'Corr_18O': d18, 'Corr_dD': dD,
                       'D-excess': dD - 8 * d18, 'o3_900': o3,
                       'o3_850': o3 * 1.05 + rng.normal(0, 1, n) / O3_TO_PPBV,
                       't_850': T, 'r_850': rh, 'q_850': h2o * 0.62e-6,
                       't_900': T + 4, 'r_900': rh * 0.9, 'PPM.1': h2o,
                       'blh': 800 + 200 * dry + rng.normal(0, 100, n),
                       'slhf': -2e5 * (1 + 0.3 * season) + rng.normal(0, 3e4, n),
                       'RAIN': (rng.random(n) > 0.98).astype(float)})
    return df


def vpd_kpa(t_k, rh):
    tc = t_k - 273.15
    es = 0.6108 * np.exp(17.27 * tc / (tc + 237.3))
    return es * (1 - np.clip(rh, 0, 100) / 100)


def prepare(df):
    """Mar-May hourly frame with readable column names and units."""
    d = df[df['time'].dt.month.isin(MONTHS)].copy()
    if EXCLUDE_RAIN and 'RAIN' in d:
        d = d[d['RAIN'] <= 0]
    h = pd.DataFrame({'time': pd.to_datetime(d['time']).values})
    for k, c in ISOTOPES.items():
        h[k] = d[c].values
    for o in OZONE:
        h[o] = d[o].values * O3_TO_PPBV
    h['vpd'] = vpd_kpa(d['t_850'].values, d['r_850'].values)
    h['vpd_900'] = vpd_kpa(d['t_900'].values, d['r_900'].values)
    h['t'] = d['t_850'].values - 273.15
    h['rh'] = d['r_850'].values
    h['q'] = d['q_850'].values * 1e3                    # g/kg
    h['h2o'] = d['PPM.1'].values                        # station CRDS, ppmv
    h['blh'] = d['blh'].values
    h['lhf'] = -d['slhf'].values / 3600.0               # W m-2, positive = upward (ET)
    h['doy'] = h['time'].dt.dayofyear.astype(float)
    return h.sort_values('time').reset_index(drop=True)


def aggregate(h):
    """daily and daytime means, plus daily anomalies and first differences."""
    var = [c for c in h.columns if c != 'time']
    g = h.assign(date=h['time'].dt.floor('D'))
    out = {}
    for name, sub, nmin in [("daily", g, MIN_H_DAY),
                            ("daytime", g[g['time'].dt.hour.between(*DAYTIME)], MIN_H_DAYTIME)]:
        m = sub.groupby('date')[var].mean()
        m = m[sub.groupby('date').size() >= nmin]
        m['doy'] = m.index.dayofyear.astype(float)
        out[name] = m.reset_index().rename(columns={'date': 'time'})
    d = out['daily'].set_index('time')
    anom = d - d.rolling(ANOM_WINDOW, center=True, min_periods=5).mean()
    anom['doy'] = d['doy']
    out['daily_anom'] = anom.dropna().reset_index()
    diff = d.diff()
    diff = diff[d.index.to_series().diff() == pd.Timedelta('1D')]
    diff['doy'] = d.loc[diff.index, 'doy']
    out['daily_diff'] = diff.dropna().reset_index()
    return out


# =============================================================================
#                                STATISTICS
# =============================================================================
def resid(y, Z):
    if Z.shape[1] == 0:
        return y - y.mean()
    Z = np.column_stack([np.ones(len(y)), (Z - Z.mean(0)) / Z.std(0).clip(1e-12)])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def lag1(x, t, step):
    """lag-1 autocorrelation using only pairs exactly one step apart."""
    t = pd.to_datetime(pd.Series(t)).reset_index(drop=True)
    ok = (t.diff() == step).to_numpy()[1:]
    if ok.sum() < 5:
        return 0.0
    a, b = x[:-1][ok], x[1:][ok]
    return float(np.corrcoef(a, b)[0, 1])


def pcorr(d, x, y, ctrl, step):
    """partial r, n, k, lag-1 autocorrelations, n_eff, p (n_eff-based)."""
    cols = [x, y] + list(ctrl)
    s = d[['time'] + cols].dropna()
    n, k = len(s), len(ctrl)
    Z = s[list(ctrl)].to_numpy(float) if k else np.empty((n, 0))
    rx = resid(s[x].to_numpy(float), Z)
    ry = resid(s[y].to_numpy(float), Z)
    r = float(np.corrcoef(rx, ry)[0, 1])
    a1, b1 = lag1(rx, s['time'], step), lag1(ry, s['time'], step)
    rho = max(a1 * b1, 0.0)
    neff = min(n, n * (1 - rho) / (1 + rho))
    dof = max(neff - 2 - k, 1.0)
    tt = r * np.sqrt(dof / max(1 - r * r, 1e-12))
    p = float(2 * stats.t.sf(abs(tt), dof))
    # rank (Spearman-type) partial correlation, for robustness to outliers
    sr = s[cols].rank()
    Zr = sr[list(ctrl)].to_numpy(float) if k else np.empty((n, 0))
    r_rank = float(np.corrcoef(resid(sr[x].to_numpy(float), Zr),
                               resid(sr[y].to_numpy(float), Zr))[0, 1])
    return dict(r=r, r_rank=r_rank, n=n, k=k, lag1_x=a1, lag1_y=b1, n_eff=neff, p_neff=p)


def blocks(t, days):
    t = pd.to_datetime(pd.Series(t)).reset_index(drop=True)
    b = ((t - t.min()).dt.total_seconds() // (days * 86400)).astype(int).to_numpy()
    return [np.where(b == u)[0] for u in np.unique(b)]


def boot(d, fn, days, rng):
    """moving-block bootstrap (calendar blocks) 95 % CI of fn(frame)."""
    d = d.reset_index(drop=True)
    B = blocks(d['time'], days)
    v = []
    for _ in range(N_BOOT):
        idx = np.concatenate([B[i] for i in rng.integers(0, len(B), len(B))])
        try:
            v.append(fn(d.iloc[idx]))
        except Exception:
            pass
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 50 else (np.nan, np.nan)


def r_only(d, x, y, ctrl):
    s = d[[x, y] + list(ctrl)].dropna()
    Z = s[list(ctrl)].to_numpy(float) if ctrl else np.empty((len(s), 0))
    return np.corrcoef(resid(s[x].to_numpy(float), Z), resid(s[y].to_numpy(float), Z))[0, 1]


STEP = {"hourly": pd.Timedelta('1h')}
def step_of(res):
    return STEP.get(res, pd.Timedelta('1D'))


def bdays(res):
    return BLOCK_DAYS.get(res, BLOCK_DAYS['daily'])


# =============================================================================
#                                 ANALYSES
# =============================================================================
def correlation_matrices(data, outdir):
    for res in ["hourly", "daily", "daytime"]:
        d = data[res][MATRIX_VARS]
        d.corr('pearson').round(3).to_csv(os.path.join(outdir, f"1_corr_pearson_{res}.csv"))
        d.corr('spearman').round(3).to_csv(os.path.join(outdir, f"1_corr_spearman_{res}.csv"))


def stepwise(data, rng):
    rows = []
    for res, d in data.items():
        for o3 in OZONE:
            for iso in ISOTOPES:
                for name, ctrl in STEPS:
                    if res in ("daily_anom", "daily_diff") and "doy" in ctrl and len(ctrl) == 1:
                        continue                         # season already removed
                    r = pcorr(d, o3, iso, ctrl, step_of(res))
                    lo, hi = boot(d, lambda s: r_only(s, o3, iso, ctrl), bdays(res), rng)
                    rows.append(dict(data=res, ozone=o3, isotope=iso, controls=name,
                                     **r, ci_lo=lo, ci_hi=hi))
        print(f"   stepwise: {res} done")
    return pd.DataFrame(rows)


def reverse(data, rng):
    """r(isotope, VPD | ...): is the signal carried by VPD rather than ozone?"""
    rows = []
    sets = [("none", []), ("O3", ["o3_900"]), ("O3+DOY", ["o3_900", "doy"])]
    for res in ["hourly", "daily", "daytime", "daily_anom"]:
        d = data[res]
        for iso in ISOTOPES:
            for name, ctrl in sets:
                r = pcorr(d, "vpd", iso, ctrl, step_of(res))
                lo, hi = boot(d, lambda s: r_only(s, "vpd", iso, ctrl), bdays(res), rng)
                rows.append(dict(data=res, isotope=iso, x="vpd", controls=name, **r,
                                 ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def threshold_test(data, rng):
    """mean isotope residual above minus below THRESHOLD ppbv.
    'raw' = isotope itself; 'controlled' = residual after FULL controls;
    'controlled+doy' = also after day of year. Ozone is not a regressor."""
    rows = []
    o3 = OZONE[0]
    for res in ["hourly", "daily", "daytime"]:
        d = data[res]
        for iso in ISOTOPES:
            for name, ctrl in [("raw", []), ("controlled", FULL), ("controlled+doy", FULL + ["doy"])]:
                def diff(s):
                    s = s[[o3, iso] + ctrl].dropna()
                    Z = s[ctrl].to_numpy(float) if ctrl else np.empty((len(s), 0))
                    e = resid(s[iso].to_numpy(float), Z)
                    hi = s[o3].to_numpy() > THRESHOLD
                    return e[hi].mean() - e[~hi].mean()
                dd = d.dropna(subset=[o3, iso] + ctrl)
                lo, hi = boot(dd, diff, bdays(res), rng)
                above = int((dd[o3] > THRESHOLD).sum())
                rows.append(dict(data=res, isotope=iso, version=name, diff_above_minus_below=diff(dd),
                                 ci_lo=lo, ci_hi=hi, n_above=above, n_below=len(dd) - above))
    return pd.DataFrame(rows)


def stratified(data):
    """r(isotope, ozone) inside VPD terciles (no other control)."""
    rows = []
    o3 = OZONE[0]
    for res in ["hourly", "daily", "daytime"]:
        d = data[res].dropna(subset=['vpd', o3]).copy()
        d['vpd_tercile'] = pd.qcut(d['vpd'], 3, labels=["low", "mid", "high"])
        for ter, s in d.groupby('vpd_tercile', observed=True):
            s = s.sort_values('time')
            for iso in ISOTOPES:
                r = pcorr(s, o3, iso, [], step_of(res))
                rows.append(dict(data=res, vpd_tercile=ter, vpd_range=f"{s['vpd'].min():.2f}-{s['vpd'].max():.2f} kPa",
                                 isotope=iso, r=r['r'], n=r['n'], n_eff=r['n_eff'], p_neff=r['p_neff']))
    return pd.DataFrame(rows)


# =============================================================================
#                                  FIGURES
# =============================================================================
def fig_stepwise(sw, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res_list = ["hourly", "daily", "daytime", "daily_anom", "daily_diff"]
    titles = {"hourly": "hourly", "daily": "daily mean", "daytime": "daytime (09-17) mean",
              "daily_anom": "daily, seasonal cycle removed", "daily_diff": "daily, day-to-day change"}
    names = [n for n, _ in STEPS]
    fig, ax = plt.subplots(len(res_list), len(ISOTOPES), figsize=(13, 2.6 * len(res_list)),
                           sharey=True, sharex=True)
    for i, res in enumerate(res_list):
        for j, iso in enumerate(ISOTOPES):
            a = ax[i, j]
            a.axhline(0, color="0.5", lw=0.8)
            for m, (o3, mk, col) in enumerate([(OZONE[0], "o", "#1f5fa8"), (OZONE[1], "s", "#d9822b")]):
                s = sw[(sw.data == res) & (sw.isotope == iso) & (sw.ozone == o3)].set_index('controls')
                s = s.reindex(names)
                x = np.arange(len(names)) + (m - 0.5) * 0.25
                a.errorbar(x, s['r'], yerr=[s['r'] - s['ci_lo'], s['ci_hi'] - s['r']], fmt=mk,
                           color=col, ms=5, capsize=2, lw=1, label=LABEL[o3])
                sig = s['p_neff'] < 0.05
                a.plot(x[sig.values], s['r'][sig.values], mk, ms=9, mfc="none", mec="k", mew=0.8)
            if i == 0:
                a.set_title(LABEL[iso])
            if j == 0:
                a.set_ylabel(f"{titles[res]}\npartial r")
            a.set_xticks(range(len(names)))
            a.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
            a.grid(axis="y", alpha=0.3)
    ax[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("r(isotope, ozone | controls), Mar-May 2023. Bars: 95 % block-bootstrap CI; "
                 "black ring: p < 0.05 with effective sample size", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_stepwise_partial_r.png"), dpi=200)
    plt.close(fig)


def fig_matrix(data, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = data["daily"][MATRIX_VARS].corr()
    fig, a = plt.subplots(figsize=(8, 7))
    im = a.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    lab = [LABEL[v] for v in MATRIX_VARS]
    a.set_xticks(range(len(lab))); a.set_xticklabels(lab, rotation=60, ha="right", fontsize=8)
    a.set_yticks(range(len(lab))); a.set_yticklabels(lab, fontsize=8)
    for i in range(len(lab)):
        for j in range(len(lab)):
            a.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                   color="w" if abs(c.values[i, j]) > 0.6 else "k")
    fig.colorbar(im, ax=a, shrink=0.8, label="Pearson r")
    a.set_title("Daily means, Mar-May 2023")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_correlation_matrix_daily.png"), dpi=200)
    plt.close(fig)


# =============================================================================
#                                  SUMMARY
# =============================================================================
def verdict(row):
    ci_ok = np.isfinite(row['ci_lo']) and (row['ci_lo'] > 0 or row['ci_hi'] < 0)
    return "significant" if (row['p_neff'] < 0.05 and ci_ok) else "not significant"


def summary(data, sw, rv, th, st, outdir):
    L = []
    w = L.append
    w("OZONE-ISOTOPE CONFOUNDING CHECK, Mar-May 2023")
    w("=" * 70)
    for res in ["hourly", "daily", "daytime"]:
        w(f"{res:8s}: n = {len(data[res])}")
    w(f"daily_anom: n = {len(data['daily_anom'])} | daily_diff: n = {len(data['daily_diff'])}")
    w(f"rain hours excluded: {EXCLUDE_RAIN}")
    w("")
    w("What ozone moves with (Pearson r, daily means):")
    c = data["daily"][MATRIX_VARS].corr()[OZONE[0]].drop(OZONE[0])
    w("   " + ", ".join(f"{LABEL[k]} {v:+.2f}" for k, v in c.items()))
    w("")
    w("Partial r(isotope, %s): no controls -> all met controls -> + day of year" % OZONE[0])
    w("(p from effective sample size; 'significant' = p < 0.05 AND bootstrap CI excludes 0)")
    for res in ["hourly", "daily", "daytime", "daily_anom", "daily_diff"]:
        w(f"  [{res}]")
        for iso in ISOTOPES:
            s = sw[(sw.data == res) & (sw.isotope == iso) & (sw.ozone == OZONE[0])].set_index('controls')
            parts = []
            for name in ["none", "VPD", "+H2O+BLH+LHF", "+DOY (all)"]:
                r = s.loc[name]
                parts.append(f"{name}: {r['r']:+.2f} [{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] "
                             f"p={r['p_neff']:.3f} n_eff={r['n_eff']:.0f} ({verdict(r)})")
            w(f"    {LABEL[iso]:9s} " + "\n              ".join(parts))
    w("")
    w("Same, %s (check):" % OZONE[1])
    for res in ["hourly", "daily", "daytime"]:
        for iso in ISOTOPES:
            s = sw[(sw.data == res) & (sw.isotope == iso) & (sw.ozone == OZONE[1])].set_index('controls')
            a, b = s.loc["none"], s.loc["+DOY (all)"]
            w(f"  [{res:7s}] {LABEL[iso]:9s} none {a['r']:+.2f} ({verdict(a)}) -> all {b['r']:+.2f} ({verdict(b)})")
    w("")
    w("Reverse check, r(isotope, VPD | ...):")
    for _, r in rv.iterrows():
        w(f"  [{r['data']:10s}] {LABEL[r['isotope']]:9s} | {r['controls']:7s} r={r['r']:+.2f} "
          f"[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] p={r['p_neff']:.3f} ({verdict(r)})")
    w("")
    w(f"Threshold test: mean isotope (or residual) with {OZONE[0]} > {THRESHOLD:g} ppbv minus <= {THRESHOLD:g}")
    for _, r in th.iterrows():
        ex = "CI excludes 0" if (r['ci_lo'] > 0 or r['ci_hi'] < 0) else "CI includes 0"
        w(f"  [{r['data']:7s}] {LABEL[r['isotope']]:9s} {r['version']:15s} {r['diff_above_minus_below']:+.2f} "
          f"[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] n>{THRESHOLD:g}: {r['n_above']}, n<=: {r['n_below']} ({ex})")
    w("")
    w("Stratified by VPD tercile, r(isotope, %s):" % OZONE[0])
    for _, r in st.iterrows():
        w(f"  [{r['data']:7s}] VPD {r['vpd_tercile']:4s} ({r['vpd_range']}) {LABEL[r['isotope']]:9s} "
          f"r={r['r']:+.2f} n={r['n']} n_eff={r['n_eff']:.0f} p={r['p_neff']:.3f}")
    txt = "\n".join(L)
    with open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(txt)


# =============================================================================
def main():
    global OUTDIR, N_BOOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="run on synthetic data")
    ap.add_argument("--nboot", type=int, default=N_BOOT)
    a, _ = ap.parse_known_args()             # ignores Jupyter's own "-f kernel.json"
    N_BOOT = a.nboot
    if a.selftest:
        OUTDIR = os.path.join(os.getcwd(), "ozone_confounding_selftest")
        raw = synthetic()
    else:
        raw = load_corrected()
    os.makedirs(OUTDIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    h = prepare(raw)
    data = {"hourly": h, **aggregate(h)}
    print("[data] Mar-May: %d hours, %d days, %d daytime means"
          % (len(h), len(data['daily']), len(data['daytime'])))
    for k, d in data.items():
        d.to_csv(os.path.join(OUTDIR, f"0_data_{k}.csv"), index=False)

    correlation_matrices(data, OUTDIR)
    sw = stepwise(data, rng)
    sw.round(4).to_csv(os.path.join(OUTDIR, "2_stepwise_partial_correlation.csv"), index=False)
    rv = reverse(data, rng)
    rv.round(4).to_csv(os.path.join(OUTDIR, "3_reverse_isotope_vs_vpd.csv"), index=False)
    th = threshold_test(data, rng)
    th.round(4).to_csv(os.path.join(OUTDIR, "4_threshold_50ppbv.csv"), index=False)
    st = stratified(data)
    st.round(4).to_csv(os.path.join(OUTDIR, "5_stratified_vpd_terciles.csv"), index=False)
    fig_stepwise(sw, OUTDIR)
    fig_matrix(data, OUTDIR)
    summary(data, sw, rv, th, st, OUTDIR)
    print("\n[done] outputs in", OUTDIR)


if __name__ == "__main__":
    main()
