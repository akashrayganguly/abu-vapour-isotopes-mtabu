#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=============================================================================
 Figure 2 (delta18O vs conditional instability | d-excess vs 850-hPa wind)
 -- standalone, with the potential-temperature fix
=============================================================================

 THE FIX
 -------
 The original-submission Figure 2 (aug-2026 figure script, which copies
 abu_vap_900hPa-utccorr.ipynb cell 155 verbatim) computes dry potential
 temperature as

     theta = T / (1000/p)**0.286        # == T * (p/1000)**0.286   (WRONG)

 Poisson's equation is

     theta = T * (1000/p)**0.286        # (CORRECT)

 The buggy value equals the true one times (p/1000)**0.572, so

     instab_old = 0.911*theta_e(850) - 0.673*theta_e(500)
                = 0.911*[theta_e(850) - theta_e(500)] + 0.238*theta_e(500)

 i.e. the old curve mixes the real instability with a term that follows the
 seasonal warming of the mid-troposphere, and its absolute values are
 inflated by tens of K.

 WHAT THIS SCRIPT DOES
 ---------------------
   1. Builds df_data exactly as the aug-2026 figure script does
      (build_df_data copied verbatim; same paths, same filters, UTC->LST).
   2. Computes instability both ways (old and corrected).
   3. Writes, to OUTDIR:
        Figure2_instab_wind_dexcess_CORRECTED.(jpg|eps|pdf)
            -- same layout/styling as the manuscript Figure 2, corrected theta
        Figure2_instab_wind_dexcess_OLD.(jpg|eps|pdf)
            -- the original-submission version, for side-by-side checking
        FigS_instab_old_vs_corrected.(jpg|pdf)
            -- daily old vs corrected instability, per month
        instab_old_vs_corrected_stats.csv
            -- per month: mean/range of both, r(old, corrected), and
               r(daily delta18O, instability) for both versions
   Panels d-f (d-excess vs 850-hPa wind) do not depend on theta and are
   unchanged.

 Only matplotlib/pandas/numpy/xarray/openpyxl are needed (no lightgbm/shap).

 Run:   python fig2_instability_corrected.py
=============================================================================
"""

import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
#                                  CONFIG
# =============================================================================

# ---- paths (same as the aug-2026 figure script) ----------------------------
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
DIR_900    = os.path.join(BASE_DIR, "900_950hPa")   # ERA5 pressure-level .nc
DIR_PRESS  = os.path.join(BASE_DIR, "Press_2023_")  # holds Met_abu_.csv
XLSX_CRDS  = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
MET_CSV    = os.path.join(DIR_PRESS, "Met_abu_.csv")

OUTDIR     = os.path.join(BASE_DIR, "manuscript_figures", "instab_corrected")

# ---- output ----------------------------------------------------------------
DPI          = 600
WRITE_JPEG   = True
WRITE_EPS    = True
WRITE_PDF    = True
PAD_INCHES   = 0.1

EXPECTED_X_ROWS = 6912     # rows in the original run (sanity message only)

# ---- physics constants (as in the original code) ---------------------------
KAPPA = 0.286              # R_d / c_p
LV    = 2.5e6              # J kg-1
CP    = 1004.0             # J kg-1 K-1
LOW_LEVEL, MID_LEVEL = 850, 500   # instability = theta_e(850) - theta_e(500)



# =============================================================================
#                              PLOT STYLE
# =============================================================================

def apply_style():
    """
    Global rcParams in force when the original-submission figures were made.

    font.weight='bold' is not cosmetic guesswork: the tick labels in the
    stored cell-155 / cell-150 outputs are visibly the same weight as the
    explicitly-bold panel letters, which only happens with a global bold.
    """
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.weight":       "bold",
        "axes.labelweight":  "bold",
        "axes.titleweight":  "bold",
        "axes.grid":         False,
        "figure.facecolor":  "white",
        "savefig.facecolor": "white",
        "pdf.fonttype":      42,     # embed TrueType -> editable in Illustrator
        "ps.fonttype":       42,
    })


def save_fig(fig, name):
    """Write one figure as 600-dpi JPEG + vector EPS (+ optional PDF)."""
    os.makedirs(OUTDIR, exist_ok=True)
    written = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if WRITE_JPEG:
            p = os.path.join(OUTDIR, name + ".jpg")
            fig.savefig(p, dpi=DPI, format="jpeg",
                        bbox_inches="tight", pad_inches=PAD_INCHES)
            written.append(p)
        if WRITE_EPS:
            p = os.path.join(OUTDIR, name + ".eps")
            fig.savefig(p, dpi=DPI, format="eps",
                        bbox_inches="tight", pad_inches=PAD_INCHES)
            written.append(p)
        if WRITE_PDF:
            p = os.path.join(OUTDIR, name + ".pdf")
            fig.savefig(p, dpi=DPI, format="pdf",
                        bbox_inches="tight", pad_inches=PAD_INCHES)
            written.append(p)
    for p in written:
        print("   saved:", p)


# =============================================================================
#                    STAGE 1 -- BUILD df_data  (utccorr pipeline)
# =============================================================================

def build_df_data():
    """
    Verbatim reproduction of the abu_vap_900hPa-utccorr.ipynb data pipeline
    (cells 2, 4, 5, 7, 9, 12, 13), with paths parameterised.

    Returns df_data: hourly frame, Local Solar Time, 900-hPa fields merged,
    PPM.1 > 5000 filtered, with a 'Month' column.
    """
    print("[1/6] building df_data ...")

    # ---- 900-hPa pressure-level fields (orig. cell 2) ----------------------
    files = sorted(os.listdir(DIR_900))
    df_press = pd.DataFrame()
    cntr_ = 0
    for f in files:
        path = os.path.join(DIR_900, f)
        if not os.path.isfile(path):
            continue
        try:
            temp1_ = xr.open_dataset(path)
        except Exception:
            continue                                # skip desktop.ini etc.
        if 'pressure_level' not in temp1_.coords and \
           'pressure_level' not in temp1_.variables:
            temp1_.close()
            continue
        if not np.all(temp1_['pressure_level'].values == 900):
            temp1_.close()
            continue                                # 950-hPa files skipped

        avg_press = temp1_.mean(dim=['latitude', 'longitude'])
        avg_press = avg_press.to_dataframe()
        avg_press.reset_index(inplace=True)
        avg_press.drop(columns=['pressure_level'], inplace=True)

        if cntr_ == 0:
            df_press = avg_press
        else:
            df_press = df_press.merge(avg_press, on='valid_time', how='inner')
            df_press.drop_duplicates()
        cntr_ += 1
        temp1_.close()

    if cntr_ == 0:
        raise RuntimeError("No 900-hPa NetCDF files found in " + DIR_900)

    df_press = df_press[['valid_time', 'o3', 'r', 'clwc', 'crwc', 't',
                         'v', 'vo', 'd', 'pv', 'ciwc', 'q', 'cswc', 'u', 'w']]
    df_press.columns = df_press.columns + '_900'
    df_press.rename(columns={'valid_time_900': 'time'}, inplace=True)

    # ---- Met_abu_.csv (orig. cells 4, 5) -----------------------------------
    df_met = pd.read_csv(MET_CSV)
    df_met = df_met[['time', 'blh', 'cape', 'e', 'skt', 'slhf', 'sshf', 'ttr',
                     'tp', 'd_300', 'd_500', 'd_700', 'd_850', 'o3_300', 'o3_500',
                     'o3_700', 'o3_850', 'pv_300', 'pv_500', 'pv_700', 'pv_850',
                     'r_300', 'r_500', 'r_700', 'r_850', 'ciwc_300',
                     'ciwc_500', 'ciwc_700', 'ciwc_850', 'clwc_300', 'clwc_500',
                     'clwc_700', 'clwc_850', 'q_300', 'q_500', 'q_700', 'q_850',
                     'crwc_300', 'crwc_500', 'crwc_700', 'crwc_850',
                     'cswc_300', 'cswc_500', 'cswc_700', 'cswc_850', 't_300',
                     't_500', 't_700', 't_850', 'u_300', 'u_500', 'u_700', 'u_850',
                     'v_300', 'v_500', 'v_700', 'v_850', 'w_300',
                     'w_500', 'w_700', 'w_850', 'vo_300', 'vo_500', 'vo_700',
                     'vo_850', 'o3_1000']]
    df_met['time'] = pd.to_datetime(df_met['time'])
    df_met = df_met.merge(df_press, on='time', how='inner')
    df_met = df_met.dropna()
    df_met.drop_duplicates(inplace=True)

    # ---- CRDS vapour isotopes, hourly (orig. cell 7) -----------------------
    df_crds = pd.read_excel(XLSX_CRDS)
    df_crds['RAIN'] = df_crds['RAIN'].fillna(0)
    df_crds = df_crds.dropna()
    df_crds_hrly = df_crds.resample('h', on='Date').mean(numeric_only=True)
    df_crds_hrly['time'] = df_crds_hrly.index
    df_crds_hrly.reset_index(inplace=True, drop=True)
    df_crds_hrly = df_crds_hrly[['time', 'PPM', '18O', 'dD', 'PPM.1',
                                 'Corr_18O', 'Corr_dD', 'D-excess', 'RAIN']]

    df_data = df_met.merge(df_crds_hrly, on='time', how='inner')
    df_data = df_data.dropna()
    df_data.reset_index(inplace=True, drop=True)

    # ---- UTC -> Local Solar Time, +5 h for ~72.78E (orig. cell 9) ----------
    df_data['time'] = pd.to_datetime(df_data['time'])
    time_shift = pd.to_timedelta(5, unit='h')

    lst_columns = ['PPM', '18O', 'dD', 'PPM.1',
                   'Corr_18O', 'Corr_dD', 'D-excess', 'RAIN']
    utc_columns = [c for c in df_data.columns if c not in lst_columns + ['time']]

    df_utc_shifted = df_data[['time'] + utc_columns].copy()
    df_utc_shifted['time'] = df_utc_shifted['time'] + time_shift
    df_lst = df_data[['time'] + lst_columns].copy()

    df_aligned = pd.merge(df_utc_shifted, df_lst, on='time', how='outer')
    df_aligned = df_aligned.sort_values('time').reset_index(drop=True)
    df_data = df_aligned.copy()

    # ---- drop NaNs, order, filter, Month (orig. cells 12, 13) --------------
    df_data.dropna(inplace=True)

    cols_ = ['blh', 'cape', 'e', 'skt', 'slhf', 'sshf', 'ttr',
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

    df_data = df_data[cols_]
    df_data.reset_index(inplace=True, drop=True)
    df_data = df_data[df_data['PPM.1'] > 5000]
    df_data.reset_index(inplace=True, drop=True)
    df_data['Month'] = df_data['time'].dt.month

    print("       df_data:", df_data.shape[0], "rows,",
          df_data['time'].min(), "->", df_data['time'].max())
    if df_data.shape[0] != EXPECTED_X_ROWS:
        print("       NOTE: original run had %d rows; this run has %d. "
              "Figures will differ slightly." % (EXPECTED_X_ROWS, df_data.shape[0]))
    return df_data


# =============================================================================
#                 STAGE 2 -- CONDITIONAL INSTABILITY (old and fixed)
# =============================================================================

def theta_e(df, level, corrected=True):
    """
    Equivalent potential temperature at one pressure level (K), same
    formulation as the original code:
        theta   = T * (1000/p)**kappa          (corrected)
        theta   = T / (1000/p)**kappa          (old, original submission)
        theta_e = theta * exp(Lv * r / (cp * T)),  r = q / (1 - q)
    """
    T = df['t_%d' % level]
    q = df['q_%d' % level]
    r = q / (1 - q)
    factor = (1000.0 / level) ** KAPPA
    theta = T * factor if corrected else T / factor
    return theta * np.exp((LV * r) / (T * CP))


def add_instability(df):
    """Adds instab_old (original submission) and instab_new (corrected) columns."""
    df = df.copy()
    df['theta_e_850_old'] = theta_e(df, LOW_LEVEL, corrected=False)
    df['theta_e_500_old'] = theta_e(df, MID_LEVEL, corrected=False)
    df['theta_e_850_new'] = theta_e(df, LOW_LEVEL, corrected=True)
    df['theta_e_500_new'] = theta_e(df, MID_LEVEL, corrected=True)
    df['instab_old'] = df['theta_e_850_old'] - df['theta_e_500_old']
    df['instab_new'] = df['theta_e_850_new'] - df['theta_e_500_new']
    return df


# =============================================================================
#            STAGE 3 -- FIGURE 2 (manuscript layout, choose instab column)
# =============================================================================

def figure2(df_data, instab_col, out_name):
    """
    Manuscript Figure 2 (utccorr cell 155 layout, 3 rows x 2 cols, a-f),
    with the left-hand instability taken from `instab_col`.
    """
    print("   Figure 2 using", instab_col, "->", out_name)
    apply_style()

    df = df_data.copy()
    df['time'] = pd.to_datetime(df['time'])
    df['Month'] = df['time'].dt.month
    df['Day'] = df['time'].dt.day
    df['instab'] = df[instab_col]
    df['wind_850'] = np.sqrt(df['u_850'] ** 2 + df['v_850'] ** 2)

    fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=False, sharey=False)
    months = [3, 4, 5]
    panel_labels = ['a)', 'b)', 'c)', 'd)', 'e)', 'f)']

    for row, month in enumerate(months):
        df_month = df[df['Month'] == month].copy()

        # ---------------- LEFT: delta18O vs conditional instability --------
        ax_left = axes[row, 0]
        stats_A = df_month.groupby('Day').agg(
            O_mean=('Corr_18O', 'mean'), O_std=('Corr_18O', 'std'),
            I_mean=('instab', 'mean'),   I_std=('instab', 'std')
        ).reset_index()

        days = stats_A['Day'].values
        o_mean, o_std = stats_A['O_mean'].values, stats_A['O_std'].values
        i_mean, i_std = stats_A['I_mean'].values, stats_A['I_std'].values

        ax_left.errorbar(days, o_mean, yerr=o_std, fmt='o', color='red',
                         elinewidth=2, capsize=3, capthick=2.5)
        ax_left.scatter(days, o_mean, color='red', s=20, edgecolors='black')
        ax_left.patch.set_edgecolor('black')
        ax_left.patch.set_linewidth(3)
        ax_left.tick_params(axis='y', pad=5, length=7, color='black',
                            width=3, labelsize=16)
        ax_left.tick_params(axis='x', pad=5, length=7, color='black',
                            width=3, labelsize=16)

        ax_left_twin = ax_left.twinx()
        ax_left_twin.errorbar(days, i_mean, yerr=i_std, fmt='o', color='blue',
                              elinewidth=2, capsize=3, capthick=2.5)
        ax_left_twin.scatter(days, i_mean, color='blue', s=20, edgecolors='black')
        ax_left_twin.tick_params(axis='y', pad=5, length=7, color='black',
                                 width=3, labelsize=16)

        if row == 1:
            ax_left.set_ylabel(r'$\delta^{18}$O (‰)', fontsize=18,
                               fontweight='bold', color='red')
            ax_left_twin.set_ylabel('Conditional Instability (K)', fontsize=18,
                                    fontweight='bold', color='blue')
        else:
            ax_left.set_ylabel('')
            ax_left_twin.set_ylabel('')

        if row == 2:
            ax_left.set_xlabel('Day of Month', fontsize=20, fontweight='bold')
        else:
            ax_left.set_xticklabels([])

        ax_left.text(-0.12, 1.02, panel_labels[row], transform=ax_left.transAxes,
                     fontsize=18, fontweight='bold')

        # ---------------- RIGHT: d-excess vs 850-hPa wind (unchanged) ------
        ax_right = axes[row, 1]
        stats_B = df_month.groupby('Day').agg(
            D_mean=('D-excess', 'mean'),  D_std=('D-excess', 'std'),
            W_mean=('wind_850', 'mean'),  W_std=('wind_850', 'std')
        ).reset_index()

        d_mean, d_std = stats_B['D_mean'].values, stats_B['D_std'].values
        w_mean, w_std = stats_B['W_mean'].values, stats_B['W_std'].values

        ax_right.errorbar(days, d_mean, yerr=d_std, fmt='o', color='red',
                          elinewidth=2, capsize=3, capthick=2.5)
        ax_right.scatter(days, d_mean, color='red', s=20, edgecolors='black')
        ax_right.patch.set_edgecolor('black')
        ax_right.patch.set_linewidth(3)
        ax_right.tick_params(axis='y', pad=5, length=7, color='black',
                             width=3, labelsize=16)
        ax_right.tick_params(axis='x', pad=5, length=7, color='black',
                             width=3, labelsize=16)

        ax_right_twin = ax_right.twinx()
        ax_right_twin.errorbar(days, w_mean, yerr=w_std, fmt='o', color='blue',
                               elinewidth=2, capsize=3, capthick=2.5)
        ax_right_twin.scatter(days, w_mean, color='blue', s=20, edgecolors='black')
        ax_right_twin.tick_params(axis='y', pad=5, length=7, color='black',
                                  width=3, labelsize=16)

        if row == 1:
            ax_right.set_ylabel('D-excess (‰)', fontsize=18,
                                fontweight='bold', color='red')
            ax_right_twin.set_ylabel('Wind Speed (m/s)', fontsize=18,
                                     fontweight='bold', color='blue')
        else:
            ax_right.set_ylabel('')
            ax_right_twin.set_ylabel('')

        if row == 2:
            ax_right.set_xlabel('Day of Month', fontsize=20, fontweight='bold')
        else:
            ax_right.set_xticklabels([])

        ax_right.text(-0.12, 1.02, panel_labels[row + 3],
                      transform=ax_right.transAxes,
                      fontsize=18, fontweight='bold')

    plt.subplots_adjust(wspace=0.35, hspace=0.25)
    save_fig(fig, out_name)
    plt.close(fig)


# =============================================================================
#               STAGE 4 -- OLD vs CORRECTED: comparison figure + stats
# =============================================================================

def compare_old_new(df_data):
    print("   comparison figure + stats ...")
    apply_style()
    df = df_data.copy()
    df['time'] = pd.to_datetime(df['time'])
    df['Day'] = df['time'].dt.day

    rows = []
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 10))
    for ax, month, name in zip(axes, [3, 4, 5], ['March', 'April', 'May']):
        dm = df[df['Month'] == month]
        daily = dm.groupby('Day').agg(O=('Corr_18O', 'mean'),
                                      old=('instab_old', 'mean'),
                                      new=('instab_new', 'mean')).reset_index()

        ax.plot(daily['Day'], daily['old'], 'o-', color='grey', ms=5,
                label='Original submission (theta divided)')
        ax.set_ylabel('Old instab. (K)', fontsize=14, color='grey')
        tw = ax.twinx()
        tw.plot(daily['Day'], daily['new'], 'o-', color='blue', ms=5,
                label='Corrected (theta multiplied)')
        tw.set_ylabel('Corrected instab. (K)', fontsize=14, color='blue')
        ax.patch.set_edgecolor('black')
        ax.patch.set_linewidth(3)

        r_old_new = daily['old'].corr(daily['new'])
        r_O_old   = daily['O'].corr(daily['old'])
        r_O_new   = daily['O'].corr(daily['new'])
        ax.set_title('%s   r(old, corr.) = %.2f   r(δ18O, old) = %.2f   '
                     'r(δ18O, corr.) = %.2f'
                     % (name, r_old_new, r_O_old, r_O_new), fontsize=13)

        rows.append(dict(
            month=name, n_days=len(daily), n_hours=len(dm),
            old_mean_K=dm['instab_old'].mean(),
            old_min_K=dm['instab_old'].min(), old_max_K=dm['instab_old'].max(),
            new_mean_K=dm['instab_new'].mean(),
            new_min_K=dm['instab_new'].min(), new_max_K=dm['instab_new'].max(),
            pct_hours_new_positive=100 * (dm['instab_new'] > 0).mean(),
            r_daily_old_vs_new=r_old_new,
            r_daily_d18O_vs_old=r_O_old,
            r_daily_d18O_vs_new=r_O_new,
            r_hourly_d18O_vs_old=dm['Corr_18O'].corr(dm['instab_old']),
            r_hourly_d18O_vs_new=dm['Corr_18O'].corr(dm['instab_new']),
        ))
        if month == 3:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = tw.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=10, loc='upper left')

    axes[-1].set_xlabel('Day of Month', fontsize=16)
    plt.tight_layout()
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ('jpg', 'pdf'):
        fig.savefig(os.path.join(OUTDIR, 'FigS_instab_old_vs_corrected.' + ext),
                    dpi=300, bbox_inches='tight')
    plt.close(fig)

    # whole-period row (March-May only; df_data spans more months)
    df = df[df['Month'].isin([3, 4, 5])]
    daily_all = df.groupby(df['time'].dt.date).agg(
        O=('Corr_18O', 'mean'), old=('instab_old', 'mean'),
        new=('instab_new', 'mean'))
    rows.append(dict(
        month='Mar-May', n_days=len(daily_all), n_hours=len(df),
        old_mean_K=df['instab_old'].mean(),
        old_min_K=df['instab_old'].min(), old_max_K=df['instab_old'].max(),
        new_mean_K=df['instab_new'].mean(),
        new_min_K=df['instab_new'].min(), new_max_K=df['instab_new'].max(),
        pct_hours_new_positive=100 * (df['instab_new'] > 0).mean(),
        r_daily_old_vs_new=daily_all['old'].corr(daily_all['new']),
        r_daily_d18O_vs_old=daily_all['O'].corr(daily_all['old']),
        r_daily_d18O_vs_new=daily_all['O'].corr(daily_all['new']),
        r_hourly_d18O_vs_old=df['Corr_18O'].corr(df['instab_old']),
        r_hourly_d18O_vs_new=df['Corr_18O'].corr(df['instab_new']),
    ))

    stats = pd.DataFrame(rows)
    p = os.path.join(OUTDIR, 'instab_old_vs_corrected_stats.csv')
    stats.to_csv(p, index=False, float_format='%.3f')
    pd.set_option('display.width', 200)
    print(stats.round(2).to_string(index=False))
    print("   saved:", p)


# =============================================================================
#                                  MAIN
# =============================================================================

def main():
    for p in (BASE_DIR, DIR_900, MET_CSV, XLSX_CRDS):
        print(("  OK      " if os.path.exists(p) else "  MISSING "), p)

    df_data = build_df_data()
    df_data = add_instability(df_data)

    # sanity: the buggy theta must equal true theta * (p/1000)**(2*kappa)
    chk = (df_data['theta_e_500_old'] /
           df_data['theta_e_500_new']).median()
    print("   check: theta_e_500 old/new = %.4f (expected %.4f)"
          % (chk, (MID_LEVEL / 1000.0) ** (2 * KAPPA)))

    figure2(df_data, 'instab_new', 'Figure2_instab_wind_dexcess_CORRECTED')
    figure2(df_data, 'instab_old', 'Figure2_instab_wind_dexcess_OLD')
    compare_old_new(df_data)
    print("\nDone. Output in:", OUTDIR)


if __name__ == "__main__":
    main()
