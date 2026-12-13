"""
regen_altitude_instab_figures.py
Regenerates every figure/table from the altitude-vs-terrain (R2-8) and the
instability-correction work, grouped by destination.

  MAIN   Fig. 4  d18O vs conditional instability | d-excess vs 850-hPa wind
                 (corrected potential temperature)            [from raw data]
  SI     Fig. S26 old vs corrected instability: daily series per month
                 + daily old-vs-corrected scatter (combo)     [from raw data]
  SI     Table S6 ERA5 pressure levels vs real and model terrain  [GEE CSVs]
  REPLY  Fig. R(R2-8) terrain combo: (a) DEM map with the 900/850-hPa height
                 contours, both boxes, ERA5 grid points, station;
                 (b) hypsometric curve with level heights      [GEE CSV + DEM]

Run: python regen_altitude_instab_figures.py (or %run in Jupyter). Paths come
from the repository data/ folder; put DEM_zoom.tif there for map panel a. Default SAVE = False: plots are only shown.
SAVE = True writes 600-dpi JPG + PDF (+ EPS for the main figure) and the
table CSVs into  BASE_DIR/revision_altitude_instab_figures/<destination>/.

Needs: numpy, pandas, xarray, openpyxl, matplotlib (rasterio only for map
panel a; it is skipped with a message if rasterio or the DEM is missing).
Runtime: ~1 min (data loading); no model fitting.
"""
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

try:
    from IPython.display import display
except ImportError:                       # plain python
    display = print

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
SAVE      = True                                     # False = only show the figures
SHOW      = True

DIR_900   = os.path.join(BASE_DIR, "900_950hPa")     # ERA5 900-hPa .nc
DIR_PRESS = os.path.join(BASE_DIR, "Press_2023_")    # holds Met_abu_.csv
XLSX_CRDS = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
MET_CSV   = os.path.join(DIR_PRESS, "Met_abu_.csv")
GEE_DIR   = BASE_DIR                                 # the 3 GEE CSVs
DEM_TIF   = os.path.join(BASE_DIR, "DEM_zoom.tif")       # optional

OUTDIR    = os.path.join(BASE_DIR, "revision_altitude_instab_figures")
DPI       = 600
EXPECTED_X_ROWS = 6912

# physics (as in the original code, with the corrected theta)
KAPPA, LV, CP = 0.286, 2.5e6, 1004.0

# terrain / ERA5 reference values
STATION = dict(name="Gurushikhar", lat=24.65, lon=72.77, elev=1722)
# !! single-time placeholders (2023-04-15 06 UTC); replace with Mar-May mean
LEVELS = {"1000 hPa": 101, "900 hPa": 1032, "850 hPa": 1531, "825 hPa": 1788}
ERA5_NATIVE = [(24.75, 72.50, 279), (24.75, 72.75, 358), (24.75, 73.00, 447),
               (24.50, 72.50, 299), (24.50, 72.75, 379), (24.50, 73.00, 441)]
ERA5_USED_POINTS = [(24.52, 72.65), (24.52, 72.90), (24.77, 72.65), (24.77, 72.90)]
BOX_A = (72.65, 24.52, 72.90, 24.77)        # lon0, lat0, lon1, lat1
BOX_B = (72.525, 24.395, 73.025, 24.895)
BOX_LABEL = {"A_0.25deg_between_ERA5_points": "0.25° box (analysis domain)",
             "B_0.5deg_ERA5_cell_footprint": "0.5° ERA5 cell footprint"}
BOX_COLOR = {"A_0.25deg_between_ERA5_points": "#1f4e79",
             "B_0.5deg_ERA5_cell_footprint": "#c55a11"}


# =============================================================================
#                               HELPERS
# =============================================================================
def apply_style():
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.weight": "bold",
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.grid": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def finish(fig, dest, name, eps=False):
    if SAVE:
        d = os.path.join(OUTDIR, dest)
        os.makedirs(d, exist_ok=True)
        exts = ["jpg", "pdf"] + (["eps"] if eps else [])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ext in exts:
                p = os.path.join(d, name + "." + ext)
                fig.savefig(p, dpi=DPI, bbox_inches="tight", pad_inches=0.1)
                print("   saved:", p)
    if SHOW:
        plt.show()
    else:
        plt.close(fig)


def header(txt):
    print("\n" + "=" * 25 + " " + txt + " " + "=" * 25)


# =============================================================================
#          DATA: df_data exactly as the manuscript figure pipeline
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


def theta_e(df, level, corrected=True):
    """theta_e at one level; corrected=False reproduces the original-submission error."""
    T, q = df["t_%d" % level], df["q_%d" % level]
    r = q / (1 - q)
    f = (1000.0 / level) ** KAPPA
    theta = T * f if corrected else T / f
    return theta * np.exp(LV * r / (T * CP))


def add_instability(df):
    df = df.copy()
    df["instab_new"] = theta_e(df, 850, True) - theta_e(df, 500, True)
    df["instab_old"] = theta_e(df, 850, False) - theta_e(df, 500, False)
    df["time"] = pd.to_datetime(df["time"])
    df["Month"] = df["time"].dt.month
    df["Day"] = df["time"].dt.day
    df["wind_850"] = np.sqrt(df["u_850"] ** 2 + df["v_850"] ** 2)
    return df


# =============================================================================
#            MAIN Fig. 4 (manuscript layout, corrected instability)
# =============================================================================
def fig_main4(df):
    apply_style()
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    labels = ["a)", "b)", "c)", "d)", "e)", "f)"]
    for row, month in enumerate([3, 4, 5]):
        dm = df[df["Month"] == month]
        A = dm.groupby("Day").agg(O_mean=("Corr_18O", "mean"), O_std=("Corr_18O", "std"),
                                  I_mean=("instab_new", "mean"), I_std=("instab_new", "std")).reset_index()
        B = dm.groupby("Day").agg(D_mean=("D-excess", "mean"), D_std=("D-excess", "std"),
                                  W_mean=("wind_850", "mean"), W_std=("wind_850", "std")).reset_index()
        for col, (stats, y, ys, x2, x2s, ylab, y2lab) in enumerate([
                (A, "O_mean", "O_std", "I_mean", "I_std", r"$\delta^{18}$O (‰)", "Conditional Instability (K)"),
                (B, "D_mean", "D_std", "W_mean", "W_std", "D-excess (‰)", "Wind Speed (m/s)")]):
            ax = axes[row, col]
            days = stats["Day"].values
            ax.errorbar(days, stats[y], yerr=stats[ys], fmt="o", color="red",
                        elinewidth=2, capsize=3, capthick=2.5)
            ax.scatter(days, stats[y], color="red", s=20, edgecolors="black")
            ax.patch.set_edgecolor("black"); ax.patch.set_linewidth(3)
            ax.tick_params(axis="both", pad=5, length=7, color="black", width=3, labelsize=16)
            tw = ax.twinx()
            tw.errorbar(days, stats[x2], yerr=stats[x2s], fmt="o", color="blue",
                        elinewidth=2, capsize=3, capthick=2.5)
            tw.scatter(days, stats[x2], color="blue", s=20, edgecolors="black")
            tw.tick_params(axis="y", pad=5, length=7, color="black", width=3, labelsize=16)
            if row == 1:
                ax.set_ylabel(ylab, fontsize=18, color="red")
                tw.set_ylabel(y2lab, fontsize=18, color="blue")
            if row == 2:
                ax.set_xlabel("Day of Month", fontsize=20)
            else:
                ax.set_xticklabels([])
            ax.text(-0.12, 1.02, labels[row + 3 * col], transform=ax.transAxes,
                    fontsize=18, fontweight="bold")
    plt.subplots_adjust(wspace=0.35, hspace=0.25)
    return fig


# =============================================================================
#     SI Fig. S26 combo: daily old vs corrected per month + scatter
# =============================================================================
def fig_S26(df):
    apply_style()
    mam = df[df["Month"].isin([3, 4, 5])]
    daily = (mam.groupby([mam["time"].dt.date])
             .agg(Month=("Month", "first"), Day=("Day", "first"),
                  O=("Corr_18O", "mean"), old=("instab_old", "mean"),
                  new=("instab_new", "mean")).reset_index(drop=True))

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.2, 1], wspace=0.42, hspace=0.3)
    mcol = {3: "#1b9e77", 4: "#d95f02", 5: "#7570b3"}
    rows = []
    for i, (m, name) in enumerate(zip([3, 4, 5], ["March", "April", "May"])):
        d = daily[daily["Month"] == m]
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(d["Day"], d["old"], "o-", color="0.45", ms=5, lw=1.5, label="Original submission (θ divided)")
        ax.set_ylabel("Original submission (K)", fontsize=12, color="0.35")
        tw = ax.twinx()
        tw.plot(d["Day"], d["new"], "o-", color="blue", ms=5, lw=1.5, label="Corrected (θ multiplied)")
        tw.axhline(0, color="blue", ls=":", lw=1)
        tw.set_ylabel("Corrected (K)", fontsize=12, color="blue")
        r_on = d["old"].corr(d["new"]); r_o = d["O"].corr(d["old"]); r_n = d["O"].corr(d["new"])
        ax.set_title("%s)  %s   r(orig. sub., corr.) = %.2f   r(δ¹⁸O, orig. sub.) = %.2f   r(δ¹⁸O, corr.) = %.2f"
                     % ("abc"[i], name, r_on, r_o, r_n), fontsize=11, loc="left")
        for a in (ax,):
            a.patch.set_edgecolor("black"); a.patch.set_linewidth(2)
        if i == 2:
            ax.set_xlabel("Day of Month", fontsize=13)
        if i == 0:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = tw.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left", frameon=False)
        hm = mam[mam["Month"] == m]
        rows.append(dict(month=name, n_days=len(d), n_hours=len(hm),
                         orig_mean_K=hm["instab_old"].mean(), corr_mean_K=hm["instab_new"].mean(),
                         corr_min_K=hm["instab_new"].min(), corr_max_K=hm["instab_new"].max(),
                         pct_hours_stable=100 * (hm["instab_new"] < 0).mean(),
                         r_daily_orig_corr=r_on, r_daily_d18O_orig=r_o, r_daily_d18O_corr=r_n))

    ax = fig.add_subplot(gs[:, 1])
    for m, name in zip([3, 4, 5], ["March", "April", "May"]):
        d = daily[daily["Month"] == m]
        ax.scatter(d["old"], d["new"], s=40, color=mcol[m], edgecolors="black", lw=0.5, label=name)
    ax.axhline(0, color="0.5", ls=":", lw=1)
    ax.set_xlabel("Original submission: daily instability (K)", fontsize=12)
    ax.set_ylabel("Corrected daily instability (K)", fontsize=12)
    ax.set_title("d)  Mar–May, r = %.3f" % daily["old"].corr(daily["new"]), fontsize=11, loc="left")
    ax.legend(fontsize=10, frameon=False)
    ax.patch.set_edgecolor("black"); ax.patch.set_linewidth(2)

    hm = mam
    rows.append(dict(month="Mar-May", n_days=len(daily), n_hours=len(hm),
                     orig_mean_K=hm["instab_old"].mean(), corr_mean_K=hm["instab_new"].mean(),
                     corr_min_K=hm["instab_new"].min(), corr_max_K=hm["instab_new"].max(),
                     pct_hours_stable=100 * (hm["instab_new"] < 0).mean(),
                     r_daily_orig_corr=daily["old"].corr(daily["new"]),
                     r_daily_d18O_orig=daily["O"].corr(daily["old"]),
                     r_daily_d18O_corr=daily["O"].corr(daily["new"])))
    return fig, pd.DataFrame(rows)


# =============================================================================
#                       SI Table S6 (from the GEE CSVs)
# =============================================================================
def table_S6():
    lv = pd.read_csv(os.path.join(GEE_DIR, "levels_vs_terrain.csv"))
    cop = lv[lv["dem"] == "COP-GLO30"].set_index(["box", "level"])
    srtm = lv[lv["dem"] == "SRTM-1s"].set_index(["box", "level"])
    t = pd.DataFrame({
        "Height (m a.s.l.)": cop["level_height_m"],
        "Terrain above level, COP-GLO30 (%)": cop["pct_real_terrain_above_level"].round(1),
        "Terrain above level, SRTM (%)": srtm["pct_real_terrain_above_level"].round(1),
        "ERA5 terrain above level (%)": cop["pct_ERA5_terrain_above_level"],
        "Level minus ERA5 ground (m)": cop["level_minus_ERA5_ground_m"],
        "Level minus station (m)": cop["level_minus_station_m"],
    }).reset_index()
    t["box"] = t["box"].map(BOX_LABEL).fillna(t["box"])
    order = {k: i for i, k in enumerate(LEVELS)}
    t = t.sort_values(["box", "level"], key=lambda s: s.map(order) if s.name == "level" else s)
    st_path = os.path.join(GEE_DIR, "box_terrain_stats.csv")
    st = None
    if os.path.exists(st_path):
        st = pd.read_csv(st_path)
        st = st[["box", "dem", "elev_min", "elev_p10", "elev_p50", "elev_mean", "elev_p90", "elev_max"]].round(0)
        st["box"] = st["box"].map(BOX_LABEL).fillna(st["box"])
    return t, st


# =============================================================================
#     REPLY figure (R2-8): (a) DEM map with level contours, (b) hypsometry
# =============================================================================
def _read_dem():
    try:
        import rasterio
    except ImportError:
        print("   rasterio not installed -> map panel skipped")
        return None
    if not os.path.exists(DEM_TIF):
        print("   DEM not found -> map panel skipped:", DEM_TIF)
        return None
    with rasterio.open(DEM_TIF) as src:
        z = src.read(1).astype(float)
        b = src.bounds
    z[z < -100] = np.nan
    return z, (b.left, b.right, b.bottom, b.top)


def fig_reply_terrain():
    apply_style()
    hyp = pd.read_csv(os.path.join(GEE_DIR, "box_hypsometry.csv"))
    dem = _read_dem()
    if dem is not None:
        fig, (axm, axh) = plt.subplots(1, 2, figsize=(15, 6.5),
                                       gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.35))
    else:
        fig, axh = plt.subplots(figsize=(7.5, 6.5)); axm = None

    # ---- (a) map -------------------------------------------------------------
    if axm is not None:
        z, ext = dem
        x0, x1 = BOX_B[0] - 0.05, BOX_B[2] + 0.05
        y0, y1 = BOX_B[1] - 0.05, BOX_B[3] + 0.05
        im = axm.imshow(z, extent=ext, origin="upper", cmap="terrain", vmin=150, vmax=1800)
        lon = np.linspace(ext[0], ext[1], z.shape[1]); lat = np.linspace(ext[3], ext[2], z.shape[0])
        cs = axm.contour(lon, lat, z, levels=[LEVELS["900 hPa"], LEVELS["850 hPa"]],
                         colors=["black", "red"], linewidths=[0.9, 1.2])
        for (lo0, la0, lo1, la1), c, ls in [(BOX_A, BOX_COLOR["A_0.25deg_between_ERA5_points"], "-"),
                                            (BOX_B, BOX_COLOR["B_0.5deg_ERA5_cell_footprint"], "--")]:
            axm.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False,
                                    ec=c, lw=2, ls=ls))
        axm.scatter([p[1] for p in ERA5_NATIVE], [p[0] for p in ERA5_NATIVE], marker="s",
                    s=45, fc="white", ec="black", zorder=5, label="ERA5 native grid points")
        for la, lo, h in ERA5_NATIVE:
            axm.text(lo + 0.01, la + 0.01, "%d m" % h, fontsize=8, zorder=6)
        axm.scatter([p[1] for p in ERA5_USED_POINTS], [p[0] for p in ERA5_USED_POINTS],
                    marker="x", s=45, c="black", zorder=5, label="ERA5 points averaged")
        axm.plot(STATION["lon"], STATION["lat"], marker="*", ms=14, mfc="#d7191c",
                 mec="black", ls="none", zorder=7, label=STATION["name"])
        axm.plot([], [], color="black", lw=0.9, label="900 hPa height (~%d m)" % LEVELS["900 hPa"])
        axm.plot([], [], color="red", lw=1.2, label="850 hPa height (~%d m)" % LEVELS["850 hPa"])
        axm.set_xlim(x0, x1); axm.set_ylim(y0, y1)
        axm.set_xlabel("Longitude (°E)", fontsize=12); axm.set_ylabel("Latitude (°N)", fontsize=12)
        axm.legend(fontsize=8, loc="lower left", framealpha=0.85)
        cb = fig.colorbar(im, ax=axm, shrink=0.85, pad=0.02)
        cb.set_label("Elevation (m a.s.l.)", fontsize=11)
        axm.set_title("a)  Terrain (Copernicus GLO-30)", fontsize=12, loc="left")

    # ---- (b) hypsometry -----------------------------------------------------
    for box, g in hyp.groupby("box"):
        g = g.sort_values("height_m")
        axh.plot(g["pct_area_above"], g["height_m"], lw=2.4,
                 color=BOX_COLOR.get(box, "k"), label=BOX_LABEL.get(box, box))
    lo = min(p[2] for p in ERA5_NATIVE); hi = max(p[2] for p in ERA5_NATIVE)
    axh.axhspan(lo, hi, color="0.8", alpha=0.6, label="ERA5 model terrain (%d–%d m)" % (lo, hi))
    for name, zl in LEVELS.items():
        axh.axhline(zl, color="0.3", ls="--", lw=1)
        axh.text(99, zl + 15, "%s (~%d m)" % (name, zl), ha="right", va="bottom", fontsize=9)
    axh.axhline(STATION["elev"], color="#d7191c", lw=1.6)
    axh.text(99, STATION["elev"] - 20, "%s (%d m)" % (STATION["name"], STATION["elev"]),
             ha="right", va="top", fontsize=9, color="#d7191c")
    axh.set_xlim(0, 100); axh.set_ylim(0, 1900)
    axh.set_xlabel("Area above height (% of box)", fontsize=12)
    axh.set_ylabel("Height (m a.s.l.)", fontsize=12)
    axh.legend(fontsize=9, loc="center right", frameon=False)
    axh.set_title(("b)  " if axm is not None else "") + "Hypsometry of the ERA5 analysis boxes",
                  fontsize=12, loc="left")
    for a in [axh] + ([axm] if axm is not None else []):
        for s in a.spines.values():
            s.set_linewidth(1.5)
    return fig


# =============================================================================
#                                  RUN
# =============================================================================
def main():
    print("SAVE =", SAVE, "| output folder:", OUTDIR)
    for p in (DIR_900, MET_CSV, XLSX_CRDS):
        print(("  OK      " if os.path.exists(p) else "  MISSING "), p)
    missing = []

    df = add_instability(build_df_data())

    header("MAIN TEXT")
    print("Fig. 4: d18O vs conditional instability (corrected θ) | d-excess vs 850-hPa wind")
    finish(fig_main4(df), "1_main", "Fig4_instab_wind_dexcess_corrected", eps=True)

    header("SUPPLEMENT")
    print("Fig. S26: original vs corrected instability (daily, per month) + scatter")
    fig, stats = fig_S26(df)
    finish(fig, "2_SI", "FigS26_instab_original_vs_corrected")
    display(stats.round(3))
    if SAVE:
        stats.to_csv(os.path.join(OUTDIR, "2_SI", "FigS26_stats.csv"), index=False)

    if os.path.exists(os.path.join(GEE_DIR, "levels_vs_terrain.csv")):
        print("\nTable S6: ERA5 pressure levels vs real and model terrain")
        t, st = table_S6()
        display(t)
        if st is not None:
            print("Terrain statistics per box (m a.s.l.):"); display(st)
        if SAVE:
            d = os.path.join(OUTDIR, "2_SI"); os.makedirs(d, exist_ok=True)
            t.to_csv(os.path.join(d, "TableS6_levels_vs_terrain.csv"), index=False)
            if st is not None:
                st.to_csv(os.path.join(d, "TableS6b_box_terrain_stats.csv"), index=False)
    else:
        missing.append(os.path.join(GEE_DIR, "levels_vs_terrain.csv"))

    header("REVIEWER REPLY ONLY")
    if os.path.exists(os.path.join(GEE_DIR, "box_hypsometry.csv")):
        print("Fig. R (R2-8): terrain map with level contours + hypsometry")
        finish(fig_reply_terrain(), "3_reply", "FigR_R2-8_terrain_levels")
    else:
        missing.append(os.path.join(GEE_DIR, "box_hypsometry.csv"))

    print("\nNOTE: level heights are single-time placeholders; replace LEVELS with "
          "the Mar-May 2023 mean geopotential height before final use.")
    if missing:
        print("\nMissing files:"); [print("  ", m) for m in missing]


main()
