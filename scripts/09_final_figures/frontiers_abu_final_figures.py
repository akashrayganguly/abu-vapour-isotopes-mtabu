# =============================================================================
#  frontiers_abu_final_figures_SAVE.py
#  Mt Abu water-vapour isotopes, Frontiers revision: ALL final figures in one cell.
#
#  Same code as frontiers_abu_rev_v2.ipynb (ML, HYSPLIT, Section 3.1, source
#  budget, ozone, mixing / TES), merged into one standalone script.
#  Run: python frontiers_abu_final_figures.py (or %run in Jupyter). Inputs and
#  outputs are in the repository data/ folder.
#
#  SAVE = True (default): every figure is shown AND written to a new folder
#      <BASE_DIR>/final_figures_revision_<YYYYMMDD>/
#          1_main/    main-text figures
#          2_SI/      supplementary figures
#          3_reply/   figures for the reply to reviewers only
#          tables/    numbers behind the HYSPLIT panels
#          figure_manifest.csv   (file name, folder, what it shows, source block)
#      as PNG + JPG (600 dpi) + PDF. Add "eps" or "tif" to FORMATS if needed.
#  SAVE = False: figures are only shown.
#
#  Wording: every legend, label, title or tick that says "published" is
#  rewritten to "Original submission" before the figure is shown or saved.
#
#  Not included: the ERA5 level-height download (cell 6 of the notebook). It
#  draws no figure and needs cdsapi; run 03_altitude_instability/era5_level_heights_MAM2023.py for the numbers.
#
#  Each block runs on its own: if one block's input files are missing, it is
#  skipped with a message and the rest still run.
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

SAVE     = True                                    # False = only show the figures
DPI      = 600
FORMATS  = ("png", "jpg", "pdf")                   # add "eps" / "tif" if a journal asks

import os, sys, re, glob, shutil, traceback, datetime
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

if "ipykernel" not in sys.modules:                 # run as a plain script: no windows
    mpl.use("Agg")

OUT_ROOT = os.path.join(BASE_DIR, "final_figures_revision_%s" % datetime.date.today().strftime("%Y%m%d"))
TABLE_DIR = os.path.join(OUT_ROOT, "tables")

# ---- destination folders (the blocks below use different names for the same thing)
_DEST = {"1_main": "1_main", "main": "1_main",
         "2_supplement": "2_SI", "2_SI": "2_SI", "SI": "2_SI",
         "3_reply": "3_reply", "reply": "3_reply"}

# ---- descriptive file names: old name in the block -> (new file name, what it shows)
_NAMES = {
    # ML (block 1)
    "Fig5_18O":          ("ML_Fig5_SHAP_summary_and_skill_d18O", "SHAP beeswarm, MAE/RMSE vs climatology, observed vs predicted (d18O)"),
    "Fig6_18O":          ("ML_Fig6_SHAP_dependence_O3_T300_PV700_Q700_d18O", "Interventional SHAP for O3 900, T 300, PV 700, Q 700 with bootstrap band (d18O)"),
    "S_Fig5_dD":         ("ML_SHAP_summary_and_skill_dD", "Fig 5 equivalent for dD"),
    "S_Fig6_dD":         ("ML_SHAP_dependence_O3_T300_PV700_Q700_dD", "Fig 6 equivalent for dD"),
    "O3_SHAP_18O_dD":    ("ML_O3_900hPa_SHAP_d18O_and_dD", "O3 900 hPa SHAP dependence, d18O and dD side by side"),
    "S_validation":      ("ML_validation_isotope_memory_and_skill", "Isotope autocorrelation (e-folding) and held-out RMSE of the three predictor sets vs climatology"),
    "S_threshold_grid":  ("ML_threshold_grid_175_settings", "dRMSE for all 175 Pareto / coupling / VIF threshold combinations"),
    "R_grid_similarity": ("ML_threshold_grid_overlap_vs_skill", "dRMSE vs overlap of each selected set with the revised 19"),
    "R_tree_vs_kernel":  ("ML_TreeSHAP_vs_KernelSHAP", "TreeSHAP vs KernelSHAP agreement for the original-submission predictor set"),
    # HYSPLIT (block 2)
    "SI1_MarMay_clusters_and_k":  ("HYSPLIT_MarMay_clusters_and_k_selection", "Mar-May trajectory clusters with ocean/land shares and the objective choice of k"),
    "SI2_monthly_clusters":       ("HYSPLIT_monthly_clusters", "March, April, May trajectory clusters"),
    "SI3_daily_ocean_land":       ("HYSPLIT_daily_ocean_land_shares", "Daily marine vs terrestrial contribution to q at Abu"),
    "SI4_23-28Mar_split":         ("HYSPLIT_23-25Mar_vs_26-28Mar", "23-25 Mar vs 26-28 Mar trajectories"),
    "SI5_24-28Apr":               ("HYSPLIT_24-28Apr", "24-28 Apr trajectories"),
    "SI6_May_before_after_15":    ("HYSPLIT_May_before_vs_after_15May", "1-15 May vs 16-31 May trajectories"),
    "SI7_method_moisture_budget": ("HYSPLIT_method_example_moisture_budget", "Method illustration: one parcel's moisture budget"),
    "R1_monthly_k_criteria":      ("HYSPLIT_monthly_k_criteria", "k-selection criteria for the monthly clusters"),
    "R2_subperiods":              ("HYSPLIT_other_subperiods", "Trajectories for the other periods discussed in the text"),
    "R3_boundary_layer_check":    ("HYSPLIT_boundary_layer_check", "Attribution with uptake restricted to the boundary layer"),
    # Section 3.1 (block 3)
    "M1_episodes_and_tests": ("Sec31_episodes_and_hypothesis_tests", "Daily series with the Section 3.1 episodes and the hypothesis x episode test matrix"),
    "M2_regime_shifts":      ("Sec31_regime_shifts_between_segments", "Step changes between adjacent segments (season SD)"),
    "S1_instability_d18O":   ("Sec31_instability_vs_d18O", "Instability vs d18O: partial r by month, temperature vs moisture term, dry vs moist days"),
    "S2_wind_dexcess":       ("Sec31_wind_vs_dexcess", "Wind vs d-excess: daily by month, hourly in segments, 48-h path length"),
    "S3_rain":               ("Sec31_rain_spells", "Composite around rain spells and rain-day categories"),
    "R1_linearity_check":    ("Sec31_linearity_check_Pearson_vs_Spearman", "Partial residual plots by month, Pearson vs Spearman"),
    # source budget (block 4)
    "Fig_source_budget":     ("Sources_ocean_evaporation_transpiration_shares", "Monthly ocean / evaporated / transpired shares (a) and transpired share vs steady-state departure (b)"),
    # ozone (block 5)
    "FigS_vpd_ozone_partial_correlation":    ("Ozone_VPD_scatter_and_stepwise_partial_r", "Isotopes vs VPD 850 hPa and stepwise partial r(isotope, O3 900)"),
    "FigR_ozone_covariates_and_ML_controls": ("Ozone_covariates_and_ML_controls", "What O3 900 co-varies with, and ML O3 SHAP with met. controls"),
    # mixing / TES (block 6)
    "S_mix1_partitioning":      ("Mixing_dual_isotope_partitioning_and_T_shares", "Dual-isotope diagram per month and monthly transpiration shares"),
    "S_mix2_robustness":        ("Mixing_sensitivity_forest_and_MC_tornado", "Sensitivity forest (Mar-May) and Monte Carlo tornado"),
    "S_mix3_advected_deltaA":   ("Mixing_advected_vapour_deltaA_TROPESS_vs_CRDS", "TROPESS vs CRDS at Abu and all delta_A candidates by month"),
    "S_tes_AIRS_May_2021_2024": ("TES_AIRS_May_2021_2024_dD_H2O_O3_825hPa", "Revised TES figure: AIRS-only dD, H2O, O3 at ~825 hPa, May 2021-24"),
    "R_cg_why_not_craig_gordon": ("Mixing_why_not_Craig_Gordon", "Why Craig-Gordon is not used: geometry, d18O vs d2H disagreement, end-member d-excess"),
}
_MIX_DEST = {"S_mix1_partitioning": "2_SI", "S_mix2_robustness": "2_SI", "S_mix3_advected_deltaA": "2_SI",
             "S_tes_AIRS_May_2021_2024": "2_SI", "R_cg_why_not_craig_gordon": "3_reply"}

MANIFEST = []
_BLOCK = [""]

# ---- "published" -> "Original submission" in every text of a figure
_PUB = re.compile(r"\bpublished\b", re.I)


def orig_text(s):
    if not isinstance(s, str) or not _PUB.search(s):
        return s
    s = re.sub(r"\bpublished\s*\n?\s*19\b", "Original submission (19)", s, flags=re.I)
    return _PUB.sub(lambda m: "Original submission" if m.group(0)[0].isupper() else "original submission", s)


def sanitize(fig):
    """Rewrite 'published' in titles, labels, legends, annotations and fixed tick labels."""
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if s and _PUB.search(s):
            t.set_text(orig_text(s))
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            for get, put in ((axis.get_major_formatter, axis.set_major_formatter),
                             (axis.get_minor_formatter, axis.set_minor_formatter)):
                fmt = get()
                if isinstance(fmt, mpl.ticker.FixedFormatter):
                    fmt.seq = [orig_text(s) for s in fmt.seq]
                elif isinstance(fmt, mpl.ticker.FuncFormatter) and not getattr(fmt, "_orig_wrapped", False):
                    f0 = fmt.func                       # fixed tick labels (set_xticklabels) in matplotlib >= 3.5
                    new = mpl.ticker.FuncFormatter(lambda x, pos=None, f0=f0: orig_text(f0(x, pos)))
                    new._orig_wrapped = True
                    put(new)
                elif type(fmt).__name__ == "StrCategoryFormatter" and not getattr(fmt, "_orig_wrapped", False):
                    f1 = fmt                            # categorical axes, e.g. bar(["a", "b"], ...)
                    new = mpl.ticker.FuncFormatter(lambda x, pos=None, f1=f1: orig_text(f1(x, pos)))
                    new._orig_wrapped = True
                    put(new)


def save_figure(fig, dest, name):
    """Called by every block instead of its own save function."""
    sanitize(fig)
    sub = _DEST.get(dest, dest)
    new, what = _NAMES.get(name, (name, ""))
    if SAVE:
        d = os.path.join(OUT_ROOT, sub)
        os.makedirs(d, exist_ok=True)
        for ext in FORMATS:
            kw = {} if ext == "pdf" else {"dpi": DPI}
            fig.savefig(os.path.join(d, "%s.%s" % (new, ext)), bbox_inches="tight", pad_inches=0.1,
                        facecolor="white", **kw)
        print("   saved  %s/%s.{%s}" % (sub, new, ",".join(FORMATS)))
    MANIFEST.append(dict(folder=sub, file=new, shows=what, block=_BLOCK[0], old_name=name))


def copy_image(path, dest, name):
    """For figures that exist only as image files (source budget): copy them."""
    sub = _DEST.get(dest, dest)
    new, what = _NAMES.get(name, (name, ""))
    if SAVE:
        d = os.path.join(OUT_ROOT, sub)
        os.makedirs(d, exist_ok=True)
        stem = os.path.splitext(path)[0]
        for ext in (".png", ".jpg", ".pdf", ".eps", ".tif"):
            if os.path.exists(stem + ext):
                shutil.copy2(stem + ext, os.path.join(d, new + ext))
        print("   copied %s/%s (from %s)" % (sub, new, os.path.basename(path)))
    MANIFEST.append(dict(folder=sub, file=new, shows=what, block=_BLOCK[0], old_name=name))


def run_block(label, fn):
    _BLOCK[0] = label
    print("\n" + "#" * 90 + "\n#  " + label + "\n" + "#" * 90)
    try:
        fn()
    except Exception as e:
        print("!! %s stopped: %s: %s" % (label, type(e).__name__, e))
        traceback.print_exc(limit=2)
        plt.close("all")


# ========================================================================================
#  BLOCK 1  ML / SHAP figures (notebook cell 1)
# ========================================================================================
def block_ml():
    """
    abu_ml_final_figures.py - final ML / SHAP / sensitivity figures for the
    revision, redrawn from files already on disk. Nothing is retrained.
    
        MAIN TEXT
          Fig5_18O        SHAP beeswarm + MAE/RMSE vs climatology + obs vs pred
          Fig6_18O        interventional SHAP, 4 panels, one bootstrap band
        SUPPLEMENT
          S_Fig5_dD       Fig 5 for dD
          S_Fig6_dD       Fig 6 for dD
          O3_SHAP_18O_dD  o3_900 SHAP for d18O and dD side by side (O3_COMBO_DEST)
          S_validation    (a) isotope memory (ACF, e-folding ~2 d)
                          (b, c) RMSE of original-submission 19 / core15 / new19 vs climatology,
                          held-out 2-day blocks, all months
          S_threshold_grid  dRMSE of all 175 threshold combinations, d18O (top)
                          and dD (bottom), all months
        REVIEWER REPLY ONLY
          R_grid_similarity  dRMSE vs overlap of each selected set with new19
          R_tree_vs_kernel   redrawn from cache/F_kernel_*.pkl (labels say 'Original submission')
          ozone breakpoint   numbers only (printed, for the Fig 6 caption / reply)
    
    Numbers that go into captions (Mar-May skill, Mar-May grid counts, ozone
    breakpoint CI) are printed under each figure.
    
    Inputs (all written by earlier runs):
      ml_blocked_v3/tables_cache.pkl
      ml_comprehensive_v4/  B_predictor_sets.json, D_heldout_predictions.pkl,
                            D_main_summary.csv, C_acf.csv, H_breakpoints.csv,
                            cache/H_interv_new19_*.pkl, F_tree_vs_kernel_published19_18O.png
      ml_comprehensive_v4/grid_v7/grid_results.csv
      (the Fig 5/6 drawing code is included at the end of this file)
    
    SAVE = False only shows the figures. SAVE = True also writes them to
    BASE_DIR/final_figures_ml/{1_main,2_supplement,3_reply}/ as JPG (600 dpi),
    PDF and EPS.
    """
    import os
    import sys
    import glob
    import shutil
    
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    
    # =============================================================================
    #                                  CONFIG
    # =============================================================================
    O3_COMBO_DEST = "2_supplement"     # folder for the ozone d18O + dD figure
    _CACHE = {}
    
    V4   = os.path.join(BASE_DIR, "ml_comprehensive_v4")
    GRID = os.path.join(V4, "grid_v7", "grid_results.csv")
    SETS = [("published19", "Original\nsubmission\n(19)"), ("core15", "Core\n15"), ("new19", "New\n19")]
    SET_COL = {"published19": "0.55", "core15": "#1E88E5", "new19": "#c0392b"}
    ISO = {"18O": r"$\delta^{18}$O", "dD": r"$\delta$D"}
    
    
    # =============================================================================
    #                                  HELPERS
    # =============================================================================
    def style():
        plt.rcdefaults()
        mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "bold",
                             "axes.labelweight": "bold", "axes.titleweight": "bold",
                             "figure.facecolor": "white", "savefig.facecolor": "white",
                             "pdf.fonttype": 42, "ps.fonttype": 42})
    
    
    def frame(ax, size=11):
        for s in ax.spines.values():
            s.set_linewidth(2)
        ax.tick_params(axis='both', length=6, width=2, labelsize=size, pad=4)
    
    
    def letter(ax, L, x=-0.14, y=1.03, size=15):
        ax.text(x, y, L + ')', transform=ax.transAxes, fontsize=size, fontweight='bold')
    
    
    def save(fig, sub, name):
        save_figure(fig, sub, name)          # central saver (top of file)
    
    
    def head(s):
        print("\n" + "=" * 8 + " " + s + " " + "=" * (70 - len(s)))
    
    
    def load_fig56():
        """The Fig 5/6 code (copied below from fig5_fig6_current_run.py) in its
        own namespace, so nothing outside this file is needed and no names clash."""
        import types
        m = types.ModuleType("fig56_embedded")
        import textwrap
        exec(compile(textwrap.dedent(FIG56_SRC), "fig5_fig6_embedded", "exec"), m.__dict__)
        m.F_BASE_DIR = BASE_DIR
        m.V4_DIR = V4
        m.TABLES = os.path.join(BASE_DIR, "ml_blocked_v3", "tables_cache.pkl")
        m.SAVE = False                      # this script does the saving
        return m
    
    
    # =============================================================================
    #                       MAIN + SI: Figs 5 and 6 (both isotopes)
    # =============================================================================
    def figs_5_6():
        m = load_fig56()
        cor, feats, pred, X_mam, sv, H = m.load_all()
        _CACHE.update(m=m, feats=feats, X_mam=X_mam, sv=sv, H=H)
        if H is None:
            print("   NOTE: no stage H cache, Fig 6 has no bootstrap band (run v6 --stages H)")
        for tag, sub, pre in (("18O", "1_main", ""), ("dD", "2_supplement", "S_")):
            head("%sFig 5 (%s)" % (pre, tag))
            f5 = m.figure5(tag, feats, pred, X_mam, sv)
            save(f5, sub, "%sFig5_%s" % (pre, tag))
            plt.show()
            head("%sFig 6 (%s)" % (pre, tag))
            f6 = m.figure6(tag, feats, X_mam, sv, H)
            save(f6, sub, "%sFig6_%s" % (pre, tag))
            plt.show()
        bp = os.path.join(V4, "H_breakpoints.csv")
        if os.path.exists(bp):
            b = pd.read_csv(bp)
            head("ozone breakpoint for the Fig 6 caption / reviewer reply (H_breakpoints.csv)")
            cols = [c for c in ('target', 'feature', 'break_full', 'break_lo', 'break_hi') if c in b]
            print(b[cols].round(1).to_string(index=False))
    
    
    
    # =============================================================================
    #                  ozone: d18O and dD side by side (Fig 6 style)
    # =============================================================================
    def o3_combo():
        head("O3_SHAP_18O_dD: o3_900 SHAP, d18O and dD side by side")
        if 'm' not in _CACHE:
            m = load_fig56()
            cor, feats, pred, X_mam, sv, H = m.load_all()
            _CACHE.update(m=m, feats=feats, X_mam=X_mam, sv=sv, H=H)
        m, feats, X_mam, sv, H = (_CACHE[k] for k in ('m', 'feats', 'X_mam', 'sv', 'H'))
        f = 'o3_900'
        if f not in feats:
            print("   o3_900 is not in the predictor set; skipped")
            return
        m.apply_style()
        x = m.x_values(f, X_mam[f].to_numpy(float))
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for a, tag, L in zip(axes, ('18O', 'dD'), 'ab'):
            if H is not None:
                mid, lo, hi = m.band(H, tag, f, feats, x)
                a.fill_between(mid, lo, hi, color=m.BAND_COLOR, alpha=m.BAND_ALPHA, lw=0, zorder=1,
                               label='95 %% bootstrap range (%d refits)' % (len(H['res']) - 1))
            a.scatter(x, sv[tag][:, feats.index(f)], s=16, color='red', zorder=2, linewidths=0)
            a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            a.set_xlabel('O₃ at 900 hPa (ppbv)', fontsize=16, fontweight='bold')
            a.set_ylabel('Impact on %s (‰)' % m.F_TARGETS[tag][1], fontsize=16, fontweight='bold')
            m.frame(a, labelsize=14, pad=8)
            a.text(-0.12, 1.02, L + ')', transform=a.transAxes, fontsize=18, fontweight='bold')
        if H is not None:
            axes[0].legend(fontsize=11, loc='upper right', frameon=False)
        plt.tight_layout(w_pad=3)
        save(fig, O3_COMBO_DEST, "O3_SHAP_18O_dD")
        plt.show()
    
    # =============================================================================
    #                SI: validation (memory + skill vs climatology)
    # =============================================================================
    def s_validation():
        head("S_validation: isotope memory + skill vs climatology (all months)")
        style()
        acf = pd.read_csv(os.path.join(V4, "C_acf.csv"), index_col=0)
        summ = pd.read_csv(os.path.join(V4, "D_main_summary.csv"))
        fig = plt.figure(figsize=(15, 4.8))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.38)
    
        a = fig.add_subplot(gs[0])
        lag = acf.index.to_numpy() / 24
        for tag, col in (("18O", "#c0392b"), ("dD", "#1E88E5")):
            y = acf['anom_' + tag].to_numpy()
            below = np.flatnonzero(y < 1 / np.e)
            ef = lag[below[0]] if len(below) else np.nan
            a.plot(lag, y, color=col, lw=2, label='%s anomaly, e-folding %.1f d' % (ISO[tag], ef))
            a.plot(lag, acf['raw_' + tag], color=col, lw=1, ls='--')
            a.axvline(ef, color=col, lw=1, ls=':')
        a.axhline(1 / np.e, color='0.4', lw=1, ls=':')
        a.set_xlim(0, min(10, lag.max()))
        a.set_xlabel('Lag (days)', fontsize=12)
        a.set_ylabel('Autocorrelation', fontsize=12)
        a.legend(fontsize=9, frameon=False, title='solid: anomaly, dashed: raw', title_fontsize=8)
        frame(a)
        letter(a, 'a')
    
        s = summ[(summ['subset'] == 'all') & (summ['model'] == 'single')]
        for k, (tag, L) in enumerate((("18O", 'b'), ("dD", 'c'))):
            a = fig.add_subplot(gs[k + 1])
            t = s[s['target'] == tag].set_index('set')
            for i, (sid, lab) in enumerate(SETS):
                if sid not in t.index:
                    continue
                r = t.loc[sid]
                a.errorbar(i, r['RMSE'], yerr=[[r['RMSE'] - r['RMSE_lo']], [r['RMSE_hi'] - r['RMSE']]],
                           fmt='o', ms=9, color=SET_COL[sid], capsize=5, elinewidth=2, capthick=2)
                a.text(i, r['RMSE_hi'], '\nskill %.2f' % r['skill'], ha='center', va='bottom', fontsize=9)
            a.axhline(t['clim_RMSE'].iloc[0], color='k', ls='--', lw=1.5, label='hour × month climatology')
            a.set_xticks(range(len(SETS)))
            a.set_xticklabels([l for _, l in SETS], fontsize=10)
            a.set_xlim(-0.5, len(SETS) - 0.5)
            lo = min(t['RMSE_lo'].min(), t['clim_RMSE'].iloc[0])
            hi = max(t['RMSE_hi'].max(), t['clim_RMSE'].iloc[0])
            a.set_ylim(lo - 0.15 * (hi - lo), hi + 0.3 * (hi - lo))
            a.set_ylabel('RMSE %s (‰)' % ISO[tag], fontsize=12)
            a.legend(fontsize=9, loc='lower right', frameon=False)
            frame(a)
            letter(a, L)
        save(fig, "2_supplement", "S_validation")
        plt.show()
    
        print("   numbers for the caption / SI table (single model, held-out 2-day blocks):")
        cols = ['subset', 'target', 'set', 'n_blocks', 'RMSE', 'RMSE_lo', 'RMSE_hi',
                'clim_RMSE', 'R2', 'skill', 'skill_lo', 'skill_hi']
        t = summ[(summ['model'] == 'single') & summ['set'].isin([x for x, _ in SETS])][cols]
        print(t.round(3).to_string(index=False))
        print("   (Mar-May rows: report them in the caption or an SI table even though "
              "the plot shows all months only)")
    
    
    # =============================================================================
    #                SI: threshold grid (d18O and dD, all months)
    # =============================================================================
    def _heat_row(fig, axes, g, tag, subset, label_rows):
        k = "%s_%s" % (tag, subset)
        P = sorted(g['pareto'].unique())
        C = sorted(g['coupling'].unique())
        V = sorted(g['vif'].unique())
        b = g[g['is_baseline'].astype(bool)].iloc[0]
        v = g['dRMSE_' + k].dropna().abs()
        lim = max(float(np.nanpercentile(v, 95)) if len(v) else 0.1, 1e-3)
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        for j, (a, vf) in enumerate(zip(axes, V)):
            s = g[np.isclose(g['vif'], vf)]
            piv = lambda c: s.pivot(index='pareto', columns='coupling', values=c).reindex(index=P, columns=C)
            Z, Nf, Cl = piv('dRMSE_' + k), piv('n_final'), piv('cls_' + k)
            im = a.imshow(Z.to_numpy(float), origin='lower', aspect='auto', cmap='RdBu_r', norm=norm)
            for (r, c), val in np.ndenumerate(Z.to_numpy(float)):
                n, cl = Nf.iloc[r, c], Cl.iloc[r, c]
                if not np.isfinite(n):
                    continue
                mark = {'better': '▼', 'worse': '▲'}.get(cl, '')
                dark = np.isfinite(val) and abs(val) > 0.6 * lim
                a.text(c, r, '%d%s' % (n, mark), ha='center', va='center', fontsize=8,
                       color='w' if dark else 'k', fontweight='bold')
            if np.isclose(vf, b['vif']):
                a.add_patch(Rectangle((C.index(b['coupling']) - .5, P.index(b['pareto']) - .5), 1, 1,
                                      fill=False, lw=3, ec='k'))
            a.set_xticks(range(len(C)))
            a.set_xticklabels(['%g' % c for c in C], fontsize=9)
            a.set_yticks(range(len(P)))
            a.set_yticklabels(['%g' % p for p in P], fontsize=9)
            a.set_title('VIF < %g' % vf, fontsize=11)
            if label_rows:
                a.set_xlabel('Coupling', fontsize=11)
            for sp in a.spines.values():
                sp.set_linewidth(1.5)
        axes[0].set_ylabel('%s\nPareto' % ISO[tag], fontsize=12)
        cb = fig.colorbar(im, ax=list(axes), shrink=0.9, pad=0.015, extend='both')
        cb.set_label('ΔRMSE %s (‰)' % ISO[tag], fontsize=10)
    
    
    def s_threshold_grid():
        head("S_threshold_grid: all 175 combinations (all months)")
        style()
        g = pd.read_csv(GRID)
        nv = g['vif'].nunique()
        fig, axes = plt.subplots(2, nv, figsize=(3.0 * nv + 1.5, 7.6), sharey=True)
        _heat_row(fig, axes[0], g, '18O', 'all', False)
        _heat_row(fig, axes[1], g, 'dD', 'all', True)
        letter(axes[0, 0], 'a', x=-0.45)
        letter(axes[1, 0], 'b', x=-0.45)
        save(fig, "2_supplement", "S_threshold_grid")
        plt.show()
    
        print("   caption: ΔRMSE vs the chosen setting (box; Pareto 0.7, coupling 0.4, VIF 50); "
              "number = variables kept; ▲/▼ = 95 % paired block-bootstrap CI above/below 0; "
              "150 random 2-day blocks, all months.")
        rows = []
        for subset in ('all', 'MAM'):
            for tag in ('18O', 'dD'):
                c = g['cls_%s_%s' % (tag, subset)]
                rows.append(dict(subset=subset, target=tag, n=len(g),
                                 better=int((c == 'better').sum()), same=int((c == 'same').sum()),
                                 worse=int((c == 'worse').sum()), no_vars=int(c.isna().sum()),
                                 best=round(float(g['dRMSE_%s_%s' % (tag, subset)].min()), 3),
                                 worst=round(float(g['dRMSE_%s_%s' % (tag, subset)].max()), 3)))
        print("   counts (use the Mar-May row in the caption or text):")
        print(pd.DataFrame(rows).to_string(index=False))
    
    
    # =============================================================================
    #                          REPLY: similarity + Tree vs Kernel
    # =============================================================================
    def r_grid_similarity():
        head("R_grid_similarity (reviewer reply)")
        style()
        g = pd.read_csv(GRID)
        s = g.dropna(subset=['set_id']).drop_duplicates('set_id')
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for a, tag, L in zip(axes, ('18O', 'dD'), 'ab'):
            k = tag + '_all'
            t = s.dropna(subset=['dRMSE_' + k])
            a.axhline(0, color='k', lw=1)
            a.errorbar(t['jaccard_new'], t['dRMSE_' + k],
                       yerr=[t['dRMSE_' + k] - t['dRMSE_lo_' + k], t['dRMSE_hi_' + k] - t['dRMSE_' + k]],
                       fmt='none', ecolor='0.6', lw=1, zorder=1)
            sc = a.scatter(t['jaccard_new'], t['dRMSE_' + k], c=t['n_final'], cmap='viridis',
                           s=55, edgecolors='k', zorder=2)
            a.set_xlabel('Overlap with New 19 (Jaccard)', fontsize=12)
            a.set_ylabel('ΔRMSE %s vs chosen (‰)' % ISO[tag], fontsize=12)
            a.set_xlim(-0.03, 1.03)
            frame(a)
            letter(a, L)
        cb = fig.colorbar(sc, ax=list(axes), pad=0.02)
        cb.set_label('Variables kept', fontsize=11)
        save(fig, "3_reply", "R_grid_similarity")
        plt.show()
    
    
    def r_tree_vs_kernel():
        """Redrawn from ml_comprehensive_v4/cache/F_kernel_*.pkl (same panels as
        plot_kernel in abu_ml_comprehensive_v4.py) so that no label says
        'published'. Falls back to the old PNG if the cache is missing."""
        head("R_tree_vs_kernel (reviewer reply)")
        set_name = {"published19": "Original submission (19 predictors)", "new19": "New 19",
                    "core15": "Core 15"}
        files = sorted(glob.glob(os.path.join(V4, "cache", "F_kernel_*.pkl")), key=os.path.getmtime)
        if not files:
            p = os.path.join(V4, "F_tree_vs_kernel_published19_18O.png")
            if not os.path.exists(p):
                print("   missing:", p)
                return
            print("   NOTE: no F_kernel cache; showing the old PNG. Its title still reads 'published19' "
                  "(text inside an image cannot be changed). Re-run v4 stage F to redraw it.")
            img = plt.imread(p)
            h, w = img.shape[:2]
            fig, ax = plt.subplots(figsize=(16, 16 * h / w))
            ax.imshow(img)
            ax.axis('off')
            save(fig, "3_reply", "R_tree_vs_kernel")
            plt.show()
            return
        tab, store = pd.read_pickle(files[-1])
        key = ("published19", "18O") if ("published19", "18O") in store else next(iter(store))
        sname, tag = key
        st = store[key]
        feats, meth = st['feats'], st['meth']
        nsamp = sorted({int(k.split('_')[1]) for k in meth if k.startswith('kernel_')})
        n_rep = len({k for k in meth if k.startswith('kernel_%d_' % nsamp[0])})
        style()
        ref = np.abs(meth['tree_interv']).mean(0)
        order = np.argsort(-ref)
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        show = ['tree_path', 'tree_interv'] + ['kernel_%d_r0' % n for n in nsamp]
        lab = {'tree_path': 'TreeSHAP, path-dependent', 'tree_interv': 'TreeSHAP, interventional'}
        w = 0.8 / len(show)
        for i, k in enumerate(show):
            ax[0].bar(np.arange(len(feats)) + i * w, np.abs(meth[k]).mean(0)[order], w,
                      label=lab.get(k, 'KernelSHAP, %s samples' % k.split('_')[1]))
        ax[0].set_xticks(np.arange(len(feats)) + 0.4)
        ax[0].set_xticklabels(np.array(feats)[order], rotation=90, fontsize=7)
        ax[0].set_ylabel('mean |SHAP| %s (‰)' % ISO[tag]); ax[0].legend(fontsize=7)
        s = tab[(tab['set'] == sname) & (tab['target'] == tag) & tab['method'].str.startswith('kernel')]
        ax[1].plot(s['nsamples'], s['spearman_rank_vs_interv'], 'o', color='#c0392b', label='rank Spearman')
        ax[1].plot(s['nsamples'], s['r_values_vs_interv'], 's', color='#2e86c1', label='r of SHAP values')
        ax[1].set_xscale('log'); ax[1].set_xlabel('KernelSHAP nsamples')
        ax[1].set_ylabel('agreement with interventional TreeSHAP'); ax[1].legend(fontsize=7)
        ax[1].set_title('%d repeats per nsamples' % n_rep, fontsize=9)
        for n, col in ((nsamp[0], '0.6'), (nsamp[-1], '#c0392b')):
            ax[2].scatter(meth['tree_interv'].ravel(), meth['kernel_%d_r0' % n].ravel(), s=3, alpha=.4,
                          color=col, label='nsamples %d' % n)
        lim = np.abs(meth['tree_interv']).max()
        ax[2].plot([-lim, lim], [-lim, lim], 'k--', lw=1)
        ax[2].set_xlabel('interventional TreeSHAP'); ax[2].set_ylabel('KernelSHAP'); ax[2].legend(fontsize=7)
        for a, L in zip(ax, 'abc'):
            frame(a, 9)
            letter(a, L, x=-0.12)
        # 50 background rows from all months = KERNEL_BG / KERNEL_BG_FROM in abu_ml_comprehensive_v4.py
        fig.suptitle('%s, %s: %d Mar-May rows, 50 background rows (all months)'
                     % (set_name.get(sname, sname), ISO[tag], len(st['X'])))
        fig.tight_layout()
        save(fig, "3_reply", "R_tree_vs_kernel")
        plt.show()
    
    
    # =============================================================================
    #        Fig 5/6 drawing code (fig5_fig6_current_run.py, unchanged)
    # =============================================================================
    FIG56_SRC = r'''
    #!/usr/bin/env python
    # -*- coding: utf-8 -*-
    """
    =============================================================================
     Manuscript Figures 5 and 6, same style, for the CURRENT run   (standalone)
    =============================================================================
     Style: copied from the plots notebook (cells 125 / 150 of utccorr: global
     bold DejaVu Sans, black 2-pt frames, panel letters, same sizes and colours).
    
     Content (current run):
       predictors : new19 (ml_comprehensive_v4/B_predictor_sets.json)
       model      : dart, original-submission hyperparameters, trained on all data
       SHAP       : interventional TreeSHAP on Mar-May hours, fixed 200-hour
                    Mar-May background  (= v6 stage H, the Fig 6 SHAP type)
       Fig 5 a    : SHAP summary (beeswarm), Mar-May
       Fig 5 b    : MAE / RMSE of held-out 2-day blocks vs the hour x month
                    climatology (v4 stage D, new19, single model)
       Fig 5 c    : observed vs predicted, held-out 2-day blocks (each hour
                    averaged over the blocks that held it out); pooled R2
       Fig 6 a-d  : SHAP scatter for o3_900, t_300, pv_700, q_700 + ONE grey
                    band = 95 % bootstrap range (v6 stage H, 50 refits)
     Both isotopes: d18O (main text) and dD (supplement).
    
     Needs, from earlier runs (nothing is refitted if they exist):
       ml_blocked_v3/tables_cache.pkl
       ml_comprehensive_v4/B_predictor_sets.json
       ml_comprehensive_v4/D_heldout_predictions.pkl
       ml_comprehensive_v4/cache/H_interv_new19_*.pkl   (v6 stage H)
     If the stage H cache is missing, SHAP is computed here once (about a
     minute) and Fig 6 is drawn WITHOUT the band (run v6 --stages H first).
    
     Nothing is written unless SAVE = True.
    =============================================================================
    """
    import os
    import sys
    import glob
    import json
    import pickle
    import warnings
    
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    from matplotlib.gridspec import GridSpec
    
    warnings.filterwarnings("ignore")
    
    # =============================================================================
    #                                  CONFIG
    # =============================================================================
    F_BASE_DIR = "."                                       # replaced by the caller (block_ml)
    V4_DIR   = os.path.join(F_BASE_DIR, "ml_comprehensive_v4")
    TABLES   = os.path.join(F_BASE_DIR, "ml_blocked_v3", "tables_cache.pkl")
    F_OUTDIR   = os.path.join(F_BASE_DIR, "manuscript_figures_revision")
    
    SAVE     = False          # <-- True writes 600-dpi JPEG + EPS + PDF
    DPI      = 600
    SHOW     = True
    
    SET_NAME = "new19"
    MAM      = [3, 4, 5]
    FIG6_FEATURES = ["o3_900", "t_300", "pv_700", "q_700"]
    N_BINS   = 15             # bins for the bootstrap band (as stage H)
    BAND_COLOR, BAND_ALPHA = "0.81", 1.0   # opaque light grey (EPS has no transparency)
    
    # model + SHAP fallback (only used if the stage H cache is missing)
    F_LGB_PARAMS = dict(objective="regression", boosting_type="dart", metric="mse",
                      n_estimators=300, max_depth=7, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=0,
                      reg_alpha=0.05, reg_lambda=0.04, verbose=-1)
    SEED, BG_N, BG_SEED = 42, 200, 3
    
    F_O3_TO_PPBV = 1e9 * 0.6035
    F_TARGETS = {"18O": ("Corr_18O", r"$\delta^{18}$O"), "dD": ("Corr_dD", r"$\delta$D")}
    
    
    # =============================================================================
    #                                  STYLE
    # =============================================================================
    def apply_style():
        plt.rcdefaults()
        mpl.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "bold",
                             "axes.labelweight": "bold", "axes.titleweight": "bold",
                             "axes.grid": False, "figure.facecolor": "white",
                             "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42})
    
    
    def frame(ax, labelsize=10, pad=4):
        ax.patch.set_edgecolor('black')
        ax.patch.set_linewidth(2)
        for s in ax.spines.values():
            s.set_linewidth(2)
        ax.tick_params(axis='both', pad=pad, length=6, color='black', width=2, labelsize=labelsize)
    
    
    def save(fig, name):
        if not SAVE:
            return
        os.makedirs(F_OUTDIR, exist_ok=True)
        for ext in ("jpg", "eps", "pdf"):
            p = os.path.join(F_OUTDIR, "%s.%s" % (name, ext))
            fig.savefig(p, dpi=DPI, bbox_inches="tight", pad_inches=0.1)
            print("   saved:", p)
    
    
    # =============================================================================
    #                                  DATA
    # =============================================================================
    def load_all():
        with open(TABLES, "rb") as fh:
            cor = pickle.load(fh)['corrected'].reset_index(drop=True)
        cor['Month'] = cor['time'].dt.month
        with open(os.path.join(V4_DIR, "B_predictor_sets.json")) as fh:
            feats = json.load(fh)['sets'][SET_NAME]
        pred = pd.read_pickle(os.path.join(V4_DIR, "D_heldout_predictions.pkl"))
        pred = pred[(pred['set'].astype(str) == SET_NAME) & (pred['model'].astype(str) == 'single')
                    & (pred['mode'].astype(str) == 'random')]
        mam_idx = np.flatnonzero(cor['Month'].isin(MAM).to_numpy())
        H = None
        files = sorted(glob.glob(os.path.join(V4_DIR, "cache", "H_interv_%s_*.pkl" % SET_NAME)),
                       key=os.path.getmtime)
        if files:
            with open(files[-1], "rb") as fh:
                H = pickle.load(fh)
            print("[shap] stage H cache:", os.path.basename(files[-1]),
                  "(%d refits)" % (len(H['res']) - 1))
            assert list(H['feats']) == list(feats), "stage H was run on a different set"
            mam_idx = H['mam_idx']
            sv = {t: H['res'][0][t].astype(float) for t in F_TARGETS}
        else:
            print("[shap] no stage H cache -> computing SHAP once, Fig 6 without band")
            sv = fallback_shap(cor, feats, mam_idx)
        X_mam = cor.iloc[mam_idx][feats]
        return cor, feats, pred, X_mam, sv, H
    
    
    def fallback_shap(cor, feats, mam_idx):
        import lightgbm as lgb
        import shap
        bg_idx = np.sort(np.random.default_rng(BG_SEED).choice(mam_idx, min(BG_N, len(mam_idx)),
                                                               replace=False))
        out = {}
        for t, (col, _) in F_TARGETS.items():
            m = lgb.LGBMRegressor(**F_LGB_PARAMS, random_state=SEED).fit(cor[feats], cor[col])
            e = shap.TreeExplainer(m, data=cor.iloc[bg_idx][feats], feature_perturbation="interventional")
            out[t] = np.asarray(e.shap_values(cor.iloc[mam_idx][feats], check_additivity=False), float)
        return out
    
    
    def x_values(f, x):
        if f.startswith('o3_'):
            return x * F_O3_TO_PPBV
        if f.startswith('pv_'):
            return x * 1e6
        return x
    
    
    def band(H, tag, f, feats, x):
        """95 % bootstrap range of the binned median curve (as stage H)."""
        j = feats.index(f)
        e = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
        b = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
        med = np.array([[np.median(r[tag][b == i, j]) if (b == i).any() else np.nan
                         for i in range(len(e) - 1)] for r in H['res'][1:]])
        return 0.5 * (e[:-1] + e[1:]), np.nanpercentile(med, 2.5, 0), np.nanpercentile(med, 97.5, 0)
    
    
    # =============================================================================
    #                                  FIGURE 5
    # =============================================================================
    def figure5(tag, feats, pred, X_mam, sv):
        import shap
        apply_style()
        lab = F_TARGETS[tag][1]
        d = pred[pred['target'].astype(str) == tag]
        e, ec = d['pred'] - d['obs'], d['clim'] - d['obs']
        mae, rmse = np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2))
        mae_c, rmse_c = np.mean(np.abs(ec)), np.sqrt(np.mean(ec ** 2))
        r2 = 1 - np.sum(e ** 2) / np.sum((d['obs'] - d['obs'].mean()) ** 2)
        hourly = d.groupby('time')[['obs', 'pred']].mean()
        print("[fig5 %s] held-out 2-day blocks: MAE %.2f (clim %.2f), RMSE %.2f (clim %.2f), "
              "R2 %.2f, skill %.2f, %d blocks, %d distinct hours"
              % (tag, mae, mae_c, rmse, rmse_c, r2, 1 - rmse / rmse_c, d['bid'].nunique(), len(hourly)))
    
        fig = plt.figure(figsize=(15, 9))
        gs = GridSpec(2, 2, width_ratios=[1.8, 1], height_ratios=[1, 1], wspace=0.35, hspace=0.45)
        ax_a = fig.add_subplot(gs[:, 0])
        plt.sca(ax_a)
        shap.summary_plot(sv[tag], X_mam, show=False)          # same call as the paper
        ax_a.set_ylabel('Input Features', fontsize=14, fontweight='bold')
        ax_a.set_xlabel('Impact on ' + lab + ' (‰)', fontsize=14, fontweight='bold')
        ax_a.tick_params(axis='both', pad=4, length=6, color='black', width=2, labelsize=11)
        ax_a.patch.set_edgecolor('black'); ax_a.patch.set_linewidth(2)
        ax_a.text(-0.12, 1.02, 'a)', transform=ax_a.transAxes, fontsize=15, fontweight='bold')
        cb = fig.axes[-1]
        cb.tick_params(labelsize=10); cb.set_ylabel('Feature Value', fontsize=12)
    
        ax_b = fig.add_subplot(gs[0, 1])
        ax_b.bar(['MAE_Model', 'MAE_Clim', 'RMSE_Model', 'RMSE_Clim'], [mae, mae_c, rmse, rmse_c],
                 color=['blue', 'grey', 'blue', 'grey'])
        ax_b.set_ylabel('Model Performance (‰)', fontsize=13, fontweight='bold')
        frame(ax_b)
        ax_b.tick_params(axis='x', rotation=35)
        ax_b.text(-0.20, 1.02, 'b)', transform=ax_b.transAxes, fontsize=15, fontweight='bold')
    
        ax_c = fig.add_subplot(gs[1, 1])
        ax_c.scatter(hourly['obs'], hourly['pred'], s=40, edgecolors='black')
        lo, hi = np.nanmin(hourly.values), np.nanmax(hourly.values)
        ax_c.plot([lo, hi], [lo, hi], 'k--', lw=1.2)
        ax_c.set_ylabel('Predicted ' + lab + ' (‰)', fontsize=13, fontweight='bold')
        ax_c.set_xlabel('Observed ' + lab + ' (‰)', fontsize=13, fontweight='bold')
        frame(ax_c)
        ax_c.text(0.05, 0.90, 'R² = %.2f' % r2, fontsize=11, fontweight='bold', transform=ax_c.transAxes)
        ax_c.text(-0.20, 1.02, 'c)', transform=ax_c.transAxes, fontsize=15, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        save(fig, "Figure5_shap_summary_performance_%s" % tag)
        return fig
    
    
    # =============================================================================
    #                                  FIGURE 6
    # =============================================================================
    def figure6(tag, feats, X_mam, sv, H):
        apply_style()
        lab = F_TARGETS[tag][1]
        meta = {"o3_900": ('red', 'O₃ at 900 hPa (ppbv)'), "t_300": ('#1E88E5', 'T at 300 hPa (K)'),
                "pv_700": ('green', 'PV at 700 hPa (PVU)'), "q_700": ('green', 'Q at 700 hPa (kg/kg)')}
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        for ax, f, L in zip(axes.ravel(), FIG6_FEATURES, 'abcd'):
            if f not in feats:
                ax.set_visible(False); continue
            x = x_values(f, X_mam[f].to_numpy(float))
            col, xl = meta[f]
            if H is not None:
                mid, lo, hi = band(H, tag, f, feats, x)
                ax.fill_between(mid, lo, hi, color=BAND_COLOR, alpha=BAND_ALPHA, lw=0, zorder=1,
                                label='95 %% bootstrap range (%d refits)' % (len(H['res']) - 1))
            ax.scatter(x, sv[tag][:, feats.index(f)], s=16, color=col, zorder=2, linewidths=0)
            if f == 'o3_900':
                ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            if f == 't_300':
                ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
            ax.set_xlabel(xl, fontsize=16, fontweight='bold')
            ax.set_ylabel('Impact on ' + lab + ' (‰)', fontsize=16, fontweight='bold')
            frame(ax, labelsize=14, pad=8)
            ax.text(-0.12, 1.02, L + ')', transform=ax.transAxes, fontsize=18, fontweight='bold')
        if H is not None:
            axes.ravel()[0].legend(fontsize=11, loc='upper right', frameon=False)
        plt.tight_layout(w_pad=3, h_pad=3)
        save(fig, "Figure6_shap_scatter_4panel_%s" % tag)
        return fig
    
    
    def fig_main():
        cor, feats, pred, X_mam, sv, H = load_all()
        print("[data] %s: %s" % (SET_NAME, feats))
        figs = []
        for tag in ("18O", "dD"):
            figs.append(figure5(tag, feats, pred, X_mam, sv))
            figs.append(figure6(tag, feats, X_mam, sv, H))
        if SHOW:
            plt.show()
        else:
            plt.close('all')
        return figs
    
    
    '''
    
    
    # =============================================================================
    def run_all():
        print("[ML figures] SAVE = %s%s" % (SAVE, (" -> " + OUT_ROOT) if SAVE else " (show only)"))
        for fn in (figs_5_6, o3_combo, s_validation, s_threshold_grid, r_grid_similarity, r_tree_vs_kernel):
            try:
                fn()
            except FileNotFoundError as e:
                print("   skipped %s: %s" % (fn.__name__, e))
    
    
    run_all()


# ========================================================================================
#  BLOCK 2  HYSPLIT figures (notebook cell 2)
# ========================================================================================
def block_hysplit():
    # =============================================================================
    # abu_hysplit_final_figures.py
    # Final HYSPLIT figures for the Mt Abu revision: Supplement + reviewer reply.
    #
    # Reads the tdump files (data/traj/traj), computes q, attributes moisture
    # (ocean vs land), clusters, and draws every figure.
    #
    #   SAVE = False (default) -> figures are only shown
    #   SAVE = True            -> also written (PNG 300 dpi + PDF) to
    #                             <BASE_DIR>/HYSPLIT_figures_revision/{SI,reply}/
    #                             together with an Excel file of the numbers shown.
    #
    # Runtime: ~1-3 min (k-means with 1000 initialisations for each k and period).
    # Needs: numpy pandas matplotlib cartopy scikit-learn openpyxl
    #        (optional, recommended: pip install global-land-mask)
    # =============================================================================
    
    TRAJ_DIR = BASE_DIR.rstrip("/\\") + "/traj/traj"            # folder with the tdump* files
    FOOTER   = True                                            # settings text under each figure
    
    import os
    os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
    import glob, textwrap, warnings
    from collections import Counter
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec
    import matplotlib.patheffects as pe
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    warnings.filterwarnings("ignore", category=UserWarning)
    
    
    # ----------------------------- settings -------------------------------------
    SITE_NAME, SITE_LAT, SITE_LON = "Gurushikhar, Mt Abu", 24.65, 72.77
    MET_LABEL = "GDAS1 (1°×1°, 3-hourly)"
    YEAR, N_HOURS = 2023, 120
    PERIODS = {
        "Mar–May":   ("2023-03-01", "2023-05-31"),
        "March":     ("2023-03-01", "2023-03-31"),
        "April":     ("2023-04-01", "2023-04-30"),
        "May":       ("2023-05-01", "2023-05-31"),
        "8–10 Mar":  ("2023-03-08", "2023-03-10"),
        "11–18 Mar": ("2023-03-11", "2023-03-18"),
        "19–20 Mar": ("2023-03-19", "2023-03-20"),
        "23–25 Mar": ("2023-03-23", "2023-03-25"),
        "26–28 Mar": ("2023-03-26", "2023-03-28"),
        "1–10 Apr":  ("2023-04-01", "2023-04-10"),
        "11–17 Apr": ("2023-04-11", "2023-04-17"),
        "24–28 Apr": ("2023-04-24", "2023-04-28"),
        "8–10 May":  ("2023-05-08", "2023-05-10"),
        "1–15 May":  ("2023-05-01", "2023-05-15"),
        "16–31 May": ("2023-05-16", "2023-05-31"),
    }
    RAIN_DAYS = {3: [5, 6, 7, 8, 9, 19, 20, 23, 25, 30, 31], 4: [1, 29], 5: [1, 3, 4, 27, 29, 31]}
    BUDGET_DAY = "2023-04-15"            # example parcel for the method figure (27% ocean, close to the seasonal 26%)
    
    CLUSTER_STEP_H, PCA_VAR = 12, 0.95
    K_MIN, K_MAX, K_PREF_MAX = 2, 5, 4
    MIN_N_CLUSTER   = 10                 # periods with fewer trajectories are shown individually
    MIN_CLUSTER_SIZE = 3                 # a k is rejected if any cluster has fewer members
    KMEANS_KW = dict(init="k-means++", n_init=1000, max_iter=1000, random_state=0)
    N_BOOT, MIN_N_BOOT = 2000, 5
    
    PC = ccrs.PlateCarree()
    Q_CMAP = mpl.colormaps["RdYlBu"]
    LAND_FC, OCEAN_FC, COAST_C = "#dcdcdc", "#ffffff", "0.35"
    CL_COLORS = ["#7b2cbf", "#1b998b", "#ff7f11", "#2d3047", "#e84855"]
    TRAJ_COLORS = mpl.colormaps["tab10"]
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold", "figure.dpi": 100, "savefig.dpi": 300})
    
    # ----------------------------- read tdumps ----------------------------------
    BASE_COLS = ["traj", "grid", "yr", "mon", "day", "hr", "minute", "fhour", "age", "lat", "lon", "h_agl"]
    RENAME = {"PRESSURE": "P", "THETA": "theta", "AIR_TEMP": "T", "RAINFALL": "rain", "MIXDEPTH": "mixdepth",
              "RELHUMID": "RH", "SPCHUMID": "q_file", "TERR_MSL": "terr", "SUN_FLUX": "sun"}
    
    def specific_humidity(P, T, RH):                       # g/kg, Bolton (1980)
        Tc = np.asarray(T, float) - 273.15
        e = np.clip(np.asarray(RH, float), 0, None) / 100 * 6.112 * np.exp(17.67 * Tc / (Tc + 243.5))
        return 1000 * 0.622 * e / (np.asarray(P, float) - 0.378 * e)
    
    def read_tdump(path):
        L = open(path).read().splitlines(); i = 0
        ng = int(L[i].split()[0]); i += 1 + ng
        h = L[i].split(); nt = int(h[0]); vmotion = h[2] if len(h) > 2 else ""; i += 1
        starts = [L[i + k].split() for k in range(nt)]; i += nt
        p = L[i].split(); nv = int(p[0]); names = p[1:1 + nv]; i += 1
        cols = BASE_COLS + [RENAME.get(v, v.lower()) for v in names]
        rows = [l.split() for l in L[i:] if l.strip()]
        if any(len(r) != len(cols) for r in rows):
            raise ValueError("unexpected column count")
        d = pd.DataFrame(np.array(rows, float), columns=cols)
        for c in ["traj", "yr", "mon", "day", "hr", "minute"]: d[c] = d[c].astype(int)
        d["time"] = pd.to_datetime(dict(year=np.where(d.yr < 50, 2000 + d.yr, 1900 + d.yr), month=d.mon,
                                        day=d.day, hour=d.hr, minute=d.minute))
        return [(g, dict(vmotion=vmotion, start_h=float(starts[t - 1][6]))) for t, g in d.groupby("traj")]
    
    try:
        from global_land_mask import globe
        def is_land(lat, lon):
            return globe.is_land(np.clip(np.asarray(lat, float), -89.99, 89.99), ((np.asarray(lon, float) + 180) % 360) - 180)
        MASK_SOURCE = "GLOBE 1-km land mask"
    except ImportError:
        import cartopy.io.shapereader as shpreader
        from shapely.ops import unary_union
        from shapely import contains_xy, prepare as _prep
        _LAND = unary_union(list(shpreader.Reader(shpreader.natural_earth("10m", "physical", "land")).geometries())); _prep(_LAND)
        def is_land(lat, lon): return contains_xy(_LAND, np.asarray(lon, float), np.asarray(lat, float))
        MASK_SOURCE = "Natural Earth 10-m land mask"
    
    TRAJ, meta = {}, []
    for f in sorted(glob.glob(os.path.join(TRAJ_DIR, "tdump*"))):
        if not os.path.isfile(f) or f.lower().endswith((".xlsx", ".csv", ".png", ".pdf")): continue
        try:
            parsed = read_tdump(f)
        except Exception as e:
            print("skipped", os.path.basename(f), e); continue
        for g, hd in parsed:
            g = g.sort_values("age").reset_index(drop=True)
            if len(g) != N_HOURS + 1 or g.age.min() != -N_HOURS:
                print("incomplete, skipped:", os.path.basename(f)); continue
            g["q"] = g["q_file"] if "q_file" in g else specific_humidity(g.P, g["T"], g.RH)
            g["h_msl"] = g.h_agl + (g.terr if "terr" in g else 0.0)
            g["cat"] = np.where(is_land(g.lat, g.lon), "land", "ocean")
            mla = 0.5 * (g.lat.values[1:] + g.lat.values[:-1]); mlo = 0.5 * (g.lon.values[1:] + g.lon.values[:-1])
            g["cat_step"] = np.r_[[""], np.where(is_land(mla, mlo), "land", "ocean")]
            arr = g.time.iloc[-1]; tid = f"{arr:%Y%m%d_%H}"
            while tid in TRAJ: tid += "b"
            TRAJ[tid] = g
            meta.append(dict(tid=tid, arrival=arr, date=arr.normalize(), month=arr.month, q_arr=g.q.iloc[-1],
                             rain_day=arr.day in RAIN_DAYS.get(arr.month, []), **hd))
    C = pd.DataFrame(meta).sort_values("arrival").reset_index(drop=True)
    print(f"{len(C)} complete trajectories, {C.date.min():%d %b} – {C.date.max():%d %b %Y}; land mask: {MASK_SOURCE}")
    
    # ----------------------------- attribution ----------------------------------
    CATS = ["ocean", "land", "above_bl"]
    
    def attribute(g, bl_factor=None, series=False):
        q = g.q.values; comp = dict.fromkeys(CATS, 0.0); comp[g.cat.iloc[0]] = q[0]
        h = g.h_agl.values; md = g.mixdepth.values if "mixdepth" in g else np.full(len(q), np.inf)
        S = [[comp[c] for c in CATS]]
        for t in range(1, len(q)):
            tot = sum(comp.values()); dq = q[t] - q[t - 1]
            if dq < 0:
                s = q[t] / tot if tot > 0 else 0.0
                for c in comp: comp[c] *= s
            else:
                c = g.cat_step.iloc[t]
                if bl_factor and 0.5 * (h[t] + h[t - 1]) > bl_factor * 0.5 * (md[t] + md[t - 1]): c = "above_bl"
                comp[c] += q[t] - tot
            S.append([comp[c] for c in CATS])
        out = {f"q_{c}": comp[c] for c in CATS}; out["q_arr"] = q[-1]
        return (out, pd.DataFrame(S, columns=CATS, index=g.age.values)) if series else out
    
    def attribute_all(**kw):
        return pd.DataFrame([{"tid": r.tid, "date": r.date, **attribute(TRAJ[r.tid], **kw)} for r in C.itertuples()])
    
    ATT = attribute_all()
    
    def sel(period):
        a, b = map(pd.Timestamp, PERIODS[period]); return C[(C.date >= a) & (C.date <= b)]
    
    def shares(att, srcs=("ocean", "land")):
        """q-weighted (amount-weighted) % per source + bootstrap 95% CI (day range if n < MIN_N_BOOT)."""
        d = att.groupby("date")[[f"q_{s}" for s in CATS] + ["q_arr"]].mean(); n = len(d)
        out = {"n": n, "q_mean": d.q_arr.mean()}
        idx = np.random.default_rng(0).integers(0, n, (N_BOOT, n)) if n >= MIN_N_BOOT else None
        for s in srcs:
            qs, qa = d[f"q_{s}"].values, d.q_arr.values; f = qs / qa
            out[s] = 100 * qs.sum() / qa.sum(); out[s + "_simple"] = 100 * f.mean()
            if idx is not None:
                b = 100 * qs[idx].sum(1) / qa[idx].sum(1)
                out[s + "_lo"], out[s + "_hi"] = np.percentile(b, [2.5, 97.5]); out["unc"] = "95% CI"
            else:
                out[s + "_lo"], out[s + "_hi"] = 100 * f.min(), 100 * f.max(); out["unc"] = "day range"
        return out
    
    # ----------------------------- clustering -----------------------------------
    def features(tids):
        hrs = np.arange(0, N_HOURS + 1, CLUSTER_STEP_H)
        return np.array([np.ravel([[TRAJ[t].set_index("age").at[-h, v] for v in ("lat", "lon", "h_msl")] for h in hrs])
                         for t in tids])
    
    def reduce(X):
        Xs = StandardScaler().fit_transform(X)
        if len(X) <= X.shape[1]: return Xs, f"no PCA (n ≤ {X.shape[1]} features)"
        p = PCA().fit(Xs); cum = np.cumsum(p.explained_variance_ratio_); n = int(np.searchsorted(cum, PCA_VAR) + 1)
        return p.transform(Xs)[:, :n], f"PCA, {n} PCs"
    
    def choose_k(Z):
        ks = [k for k in range(K_MIN, min(K_MAX, len(Z) // 3) + 1)]
        fits = {k: KMeans(n_clusters=k, **KMEANS_KW).fit(Z) for k in ks}
        ks = [k for k in ks if np.bincount(fits[k].labels_).min() >= MIN_CLUSTER_SIZE]   # no tiny clusters
        if not ks: return None, None, None
        tab = pd.DataFrame({"k": ks, "SSE": [fits[k].inertia_ for k in ks],
                            "silhouette": [silhouette_score(Z, fits[k].labels_) for k in ks],
                            "Calinski–Harabasz": [calinski_harabasz_score(Z, fits[k].labels_) for k in ks],
                            "Davies–Bouldin": [davies_bouldin_score(Z, fits[k].labels_) for k in ks]}).set_index("k")
        if len(ks) == 1:
            return ks[0], tab, fits[ks[0]].labels_
        sse = [((Z - Z.mean(0)) ** 2).sum()] + list(tab.SSE); kk = [1] + ks
        x = (np.array(kk) - 1) / (kk[-1] - 1); y = (sse[0] - np.array(sse)) / (sse[0] - sse[-1])
        knee = max(kk[int(np.argmax(y - x))], ks[0])
        votes = [tab.silhouette.idxmax(), tab["Calinski–Harabasz"].idxmax(), tab["Davies–Bouldin"].idxmin(), knee]
        cnt = Counter(votes); top = max(cnt.values()); k = min(v for v, c in cnt.items() if c == top)
        if k > K_PREF_MAX and cnt[k] < 3:
            k = tab.loc[[v for v in ks if v <= K_PREF_MAX], "silhouette"].idxmax()
        tab["votes"] = [", ".join(n for n, v in zip(["silhouette", "CH", "DB", "knee"], votes) if v == kk_) for kk_ in ks]
        return int(k), tab, fits[int(k)].labels_
    
    CLUST = {}
    def cluster_period(period):
        if period in CLUST: return CLUST[period]
        s = sel(period); res = dict(period=period, sel=s, k=None)
        if len(s) >= MIN_N_CLUSTER:
            Z, how = reduce(features(s.tid.tolist())); k, tab, lab = choose_k(Z)
            if k is not None:
                order = pd.Series(lab).value_counts().index
                lab = np.array([list(order).index(l) + 1 for l in lab])
                res.update(k=k, tab=tab, how=how, labels=lab, sil=silhouette_score(Z, lab))
        CLUST[period] = res; return res
    
    # ----------------------------- drawing --------------------------------------
    Q_NORM = Normalize(0, np.ceil(np.nanpercentile(pd.concat([TRAJ[t].q for t in C.tid]), 99)))
    SM = mpl.cm.ScalarMappable(norm=Q_NORM, cmap=Q_CMAP)
    
    def extent_of(periods, pad=2.0):
        a = pd.concat([TRAJ[t] for p in periods for t in sel(p).tid])
        return [a.lon.min() - pad, max(a.lon.max(), SITE_LON) + pad, a.lat.min() - pad, max(a.lat.max(), SITE_LAT) + pad + 1]
    
    def base_map(ax, ext, left=True, bottom=True):
        ax.set_extent(ext, crs=PC)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=OCEAN_FC, zorder=0)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND_FC, zorder=0)
        ax.coastlines("50m", lw=0.6, color=COAST_C, zorder=1)
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.5", alpha=0.6, ls="--")
        gl.top_labels = gl.right_labels = False; gl.left_labels = left; gl.bottom_labels = bottom
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        ax.plot(SITE_LON, SITE_LAT, marker="*", ms=14, mfc="gold", mec="k", mew=0.8, transform=PC, zorder=9)
    
    def qline(ax, g, lw=2.0, z=4, edge=0.8):
        ax.plot(g.lon, g.lat, color="0.15", lw=lw + edge, transform=PC, zorder=z - 0.1, solid_capstyle="round")
        pts = np.column_stack([g.lon, g.lat]).reshape(-1, 1, 2)
        lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=Q_CMAP, norm=Q_NORM, lw=lw,
                            transform=PC, zorder=z, capstyle="round")
        lc.set_array(0.5 * (g.q.values[:-1] + g.q.values[1:])); ax.add_collection(lc)
    
    def fmt_share(s):
        return f"Ocean {s['ocean']:.0f}% [{s['ocean_lo']:.0f}–{s['ocean_hi']:.0f}], Land {s['land']:.0f}% [{s['land_lo']:.0f}–{s['land_hi']:.0f}]"
    
    ROWS = []      # numbers behind every panel (saved to Excel)
    
    def draw_period(ax, period, letter="", ext=None, fs=7.5, left=True, bottom=True):
        r = cluster_period(period); s = r["sel"]; att = ATT[ATT.tid.isin(s.tid)]; tot = shares(att)
        base_map(ax, ext or extent_of([period]), left, bottom)
        a, b = map(pd.Timestamp, PERIODS[period])
        dates = a.strftime("%d %b") if a == b else f"{a:%d %b}–{b:%d %b}"
        ax.set_title(f"{letter} {period} {YEAR} (n = {len(s)})\n{fmt_share(tot)} ({tot['unc']}, q-weighted)",
                     fontsize=fs + 1, loc="left")
        ROWS.append({"panel": period, "type": "all", "n": len(s), **{k: v for k, v in tot.items()}})
        if r["k"]:
            cl = s[["tid", "q_arr"]].assign(cluster=r["labels"])
            for c in range(1, r["k"] + 1):
                for t in cl[cl.cluster == c].tid:
                    g = TRAJ[t]; ax.plot(g.lon, g.lat, color=CL_COLORS[c - 1], lw=0.5, alpha=0.35, transform=PC, zorder=2)
            for c in range(1, r["k"] + 1):
                mem = cl[cl.cluster == c]; col = CL_COLORS[c - 1]
                m = pd.concat([TRAJ[t][["age", "lat", "lon", "q"]] for t in mem.tid]).groupby("age").mean()
                qline(ax, m, lw=4, z=5, edge=2)
                d24 = m[m.index % 24 == 0]
                ax.scatter(d24.lon, d24.lat, s=16, c="w", edgecolors="k", lw=0.7, transform=PC, zorder=6)
                cs = shares(att[att.tid.isin(mem.tid)])
                pn, pq = 100 * len(mem) / len(cl), 100 * mem.q_arr.sum() / cl.q_arr.sum()
                pm = f"±{(cs['ocean_hi'] - cs['ocean_lo']) / 2:.0f}" if cs["unc"] == "95% CI" else ""
                o = m.loc[-N_HOURS]
                ax.text(o.lon, o.lat + 0.5, f"C{c}: n = {len(mem)} ({pn:.0f}%)\nq to Abu {pq:.0f}%\n"
                        f"Ocean {cs['ocean']:.0f}{pm}% | Land {cs['land']:.0f}{pm}%", transform=PC, fontsize=fs,
                        fontweight="bold", color=col, ha="center", va="bottom", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1.1, alpha=0.92))
                ROWS.append({"panel": period, "type": f"C{c}", "n": len(mem), "% trajectories": pn,
                             "% q to Abu": pq, **cs})
            return f"k = {r['k']} (majority vote of silhouette, Calinski–Harabasz, Davies–Bouldin, elbow knee over k = 2–5; " \
                   f"clusters ≥ {MIN_CLUSTER_SIZE} members; {r['how']}; mean silhouette {r['sil']:.2f})"
        lines = []
        for j, t in enumerate(s.tid):
            g = TRAJ[t]; rr = att[att.tid == t].iloc[0]; fo = 100 * rr.q_ocean / rr.q_arr; col = TRAJ_COLORS(j % 10)
            qline(ax, g, lw=2, z=5 + 0.01 * j, edge=0.9)
            d24 = g[g.age % 24 == 0]; ax.scatter(d24.lon, d24.lat, s=7, c="k", transform=PC, zorder=7)
            ax.text(g.lon.iloc[0], g.lat.iloc[0], str(j + 1), transform=PC, fontsize=7, fontweight="bold", color="w",
                    ha="center", va="center", zorder=10, bbox=dict(boxstyle="circle,pad=0.2", fc=col, ec="k", lw=0.6))
            lines.append(f"{j + 1}: {rr.date:%d %b}  q {rr.q_arr:.1f}  O {fo:.0f}% / L {100 - fo:.0f}%")
            ROWS.append({"panel": period, "type": f"{rr.date:%d %b}", "n": 1, "ocean": fo, "land": 100 - fo, "q_mean": rr.q_arr})
        ax.text(0.01, 0.01, "\n".join(lines), transform=ax.transAxes, fontsize=fs - 0.5, va="bottom", ha="left",
                family="monospace", zorder=11, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.4", alpha=0.9))
        return f"not clustered (n < {MIN_N_CLUSTER} or no k with clusters ≥ {MIN_CLUSTER_SIZE}); numbered circles = trajectory origin (−120 h)"
    
    def settings_text(extra=""):
        return (f"HYSPLIT {N_HOURS}-h back trajectories ({MET_LABEL}, {C.vmotion.iloc[0].lower()} vertical motion), one per day "
                f"arriving {C.arrival.dt.hour.iloc[0]:02d} UTC at {C.start_h.iloc[0]:.0f} m MSL at {SITE_NAME}; endpoints every 1 h. "
                f"Each hourly increase in q is credited to the surface below (ocean/land, {MASK_SOURCE}); decreases remove "
                f"moisture proportionally from all sources. Shares weighted by q at Abu; brackets = bootstrap 95% CI over days "
                f"(day range if n < {MIN_N_BOOT}). Dots every 24 h. " + extra)
    
    def finish(fig, name, dest, extra="", cbar_axes=None, footer_y=0.0):
        if cbar_axes is not None:
            cb = fig.colorbar(SM, cax=fig.add_axes(cbar_axes), orientation="horizontal", extend="max")
            cb.set_label("Specific humidity, q (g kg$^{-1}$)")
        if FOOTER:
            fig.text(0.01, footer_y, "\n".join(textwrap.wrap(settings_text(extra), 190)), fontsize=6.5, color="0.25", va="top")
        print(f"[{dest}] {name}")
        save_figure(fig, dest, name)                           # central saver (top of file)
        plt.show()
    
    def map_row(periods, name, dest, letters="abcdef", ncols=None, width=16, row_h=6.2):
        n = len(periods); ncols = ncols or n; nrows = int(np.ceil(n / ncols))
        fig = plt.figure(figsize=(width, row_h * nrows + 1.2))
        ext = extent_of(periods)
        gs = GridSpec(nrows, ncols, figure=fig, left=0.04, right=0.99, top=0.95, bottom=0.12 / nrows + 0.06, wspace=0.05, hspace=0.18)
        crit = []
        for i, p in enumerate(periods):
            ax = fig.add_subplot(gs[i // ncols, i % ncols], projection=PC)
            crit.append(f"({letters[i]}) " + draw_period(ax, p, f"({letters[i]})", ext, left=i % ncols == 0,
                                                         bottom=i // ncols == nrows - 1))
        uniq = list(dict.fromkeys(c.split(") ", 1)[1] for c in crit))
        ctext = uniq[0] if len(uniq) == 1 else "; ".join(crit)
        finish(fig, name, dest, "Clustering: " + ctext + ".", cbar_axes=[0.35, 0.075, 0.30, 0.015], footer_y=-0.02)
    
    # ----------------------------- figures --------------------------------------
    # SI-1  Mar–May clusters + objective k selection  (redrawn Fig. S5)
    def fig_si1():
        r = cluster_period("Mar–May")
        fig = plt.figure(figsize=(16, 8.5))
        ax = fig.add_axes([0.02, 0.14, 0.6, 0.8], projection=PC); ax.set_anchor("E")
        crit = draw_period(ax, "Mar–May", "(a)", fs=8)
        if r["k"]:
            tab = r["tab"]
            for i, col in enumerate(["SSE", "silhouette", "Calinski–Harabasz", "Davies–Bouldin"]):
                a2 = fig.add_axes([0.67 + 0.17 * (i % 2), 0.58 - 0.38 * (i // 2), 0.13, 0.30])
                a2.plot(tab.index, tab[col], "o-", color="#2d3047"); a2.axvline(r["k"], color="#e84855", ls="--", lw=1)
                a2.set_title(f"({'bcde'[i]}) {col} ({['knee', 'max', 'max', 'min'][i]})", fontsize=9, loc="left")
                a2.set_xticks(tab.index); a2.set_xlabel("k"); a2.grid(alpha=0.3)
        finish(fig, "SI1_MarMay_clusters_and_k", "SI", "Clustering: " + crit + ". (b–e) criteria; dashed = selected k.",
               cbar_axes=[0.25, 0.08, 0.35, 0.018], footer_y=0.0)
    
    # SI-2  monthly clusters
    def fig_si2(): map_row(["March", "April", "May"], "SI2_monthly_clusters", "SI", width=18)
    
    # SI-3  daily ocean / land (Table S3 visual)
    def fig_si3():
        d = ATT.merge(C[["tid", "rain_day"]], on="tid").sort_values("date")
        d["ocean %"] = 100 * d.q_ocean / d.q_arr; d["land %"] = 100 - d["ocean %"]
        fig, ax = plt.subplots(figsize=(15, 4.3))
        ax.bar(d.date, d["ocean %"], width=0.85, color="#2c7bb6", label="Ocean")
        ax.bar(d.date, d["land %"], width=0.85, bottom=d["ocean %"], color="#d7a26a", label="Land")
        sub = [p for p in PERIODS if p not in ("Mar–May", "March", "April", "May", "1–15 May")]
        for j, p in enumerate(sub):
            a, b = map(pd.Timestamp, PERIODS[p])
            ax.axvspan(a - pd.Timedelta(hours=12), b + pd.Timedelta(hours=12), color="k", alpha=0.06)
            ax.text(a + (b - a) / 2, 102 + 5 * (j % 2), p, ha="center", fontsize=7)
        ax.scatter(d.date[d.rain_day], np.full(d.rain_day.sum(), -4), marker="^", color="#1a9641", s=16,
                   label="rain day", clip_on=False, zorder=5)
        ax.tick_params(axis="x", pad=10); ax.set_ylim(0, 100); ax.set_ylabel("contribution to q at Abu (%)")
        a2 = ax.twinx(); a2.plot(d.date, d.q_arr, color="k", lw=1.3, marker="o", ms=2.5, label="q at Abu")
        a2.set_ylabel("q at Abu (g kg$^{-1}$)")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.06, 1), fontsize=8)
        s = shares(ATT)
        ax.set_title(f"Daily marine vs terrestrial contribution to vapour at {SITE_NAME}, Mar–May {YEAR}  |  {fmt_share(s)}",
                     fontsize=10, pad=22)
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b")); ax.margins(x=0.005)
        finish(fig, "SI3_daily_ocean_land", "SI", "Shaded: periods discussed in the text.", footer_y=-0.04)
    
    # SI-4  23–28 Mar split (redrawn Fig. S8)
    def fig_si4(): map_row(["23–25 Mar", "26–28 Mar"], "SI4_23-28Mar_split", "SI", width=15)
    
    # SI-5  24–28 Apr (redrawn Fig. S13)
    def fig_si5(): map_row(["24–28 Apr"], "SI5_24-28Apr", "SI", width=9, row_h=7.5)
    
    # SI-6  before / after 15 May
    def fig_si6(): map_row(["1–15 May", "16–31 May"], "SI6_May_before_after_15", "SI", width=16)
    
    # SI-7  method illustration: one parcel's moisture budget
    def fig_si7():
        t = C[C.date == pd.Timestamp(BUDGET_DAY)].tid.iloc[0]; g = TRAJ[t]
        res, S = attribute(g, series=True)
        fig = plt.figure(figsize=(15, 5.2))
        ax = fig.add_axes([0.02, 0.12, 0.38, 0.8], projection=PC)
        base_map(ax, [g.lon.min() - 2, max(g.lon.max(), SITE_LON) + 2, g.lat.min() - 2, max(g.lat.max(), SITE_LAT) + 2])
        for t in range(1, len(g)):
            col = "#2c7bb6" if g.cat_step.iloc[t] == "ocean" else "#a6611a"
            ax.plot(g.lon.iloc[t - 1:t + 1], g.lat.iloc[t - 1:t + 1], color=col, lw=3, transform=PC, zorder=5,
                    solid_capstyle="round")
        d24 = g[g.age % 24 == 0]
        ax.scatter(d24.lon, d24.lat, s=14, c="k", transform=PC, zorder=6)
        for _, r in d24.iterrows():
            if r.age: ax.text(r.lon, r.lat + 0.5, f"{int(r.age)} h", fontsize=7, ha="center", transform=PC,
                              path_effects=[pe.withStroke(linewidth=2, foreground="w")], zorder=7)
        ax.plot([], [], color="#2c7bb6", lw=3, label="step over ocean"); ax.plot([], [], color="#a6611a", lw=3, label="step over land")
        ax.legend(loc="lower left", fontsize=7); ax.set_title(f"(a) Trajectory arriving {pd.Timestamp(BUDGET_DAY):%d %b %Y}", fontsize=9, loc="left")
        b = fig.add_axes([0.47, 0.16, 0.5, 0.72])
        b.stackplot(S.index, S.ocean, S.land, colors=["#2c7bb6", "#d7a26a"], labels=["from ocean", "from land"], alpha=0.9)
        b.plot(g.age, g.q, "k", lw=1.2, label="q along trajectory")
        b.set_xlim(-N_HOURS, 0); b.grid(alpha=0.3); b.set_xlabel("hours before arrival"); b.set_ylabel("q (g kg$^{-1}$)")
        b.legend(fontsize=8, loc="upper left")
        b.set_title(f"(b) Moisture budget: at arrival Ocean {100 * res['q_ocean'] / res['q_arr']:.0f}%, "
                    f"Land {100 * res['q_land'] / res['q_arr']:.0f}% of q = {res['q_arr']:.1f} g kg$^{{-1}}$", fontsize=9, loc="left")
        finish(fig, "SI7_method_moisture_budget", "SI", footer_y=0.0)
    
    # R-1  k criteria for the monthly runs
    def fig_r1():
        ms = [m for m in ["March", "April", "May"] if cluster_period(m)["k"]]
        if not ms: print("no clustered months"); return
        fig, axs = plt.subplots(len(ms), 4, figsize=(14, 2.6 * len(ms)), squeeze=False)
        for i, m in enumerate(ms):
            r = cluster_period(m); tab = r["tab"]
            for j, col in enumerate(["SSE", "silhouette", "Calinski–Harabasz", "Davies–Bouldin"]):
                ax = axs[i, j]; ax.plot(tab.index, tab[col], "o-", color="#2d3047")
                ax.axvline(r["k"], color="#e84855", ls="--", lw=1); ax.set_xticks(tab.index); ax.grid(alpha=0.3)
                ax.set_title(f"{m}: {col}", fontsize=9, loc="left")
                if i == len(ms) - 1: ax.set_xlabel("k")
        fig.suptitle("Objective choice of k for the monthly clusters (dashed = selected k)", fontweight="bold")
        plt.tight_layout(); finish(fig, "R1_monthly_k_criteria", "reply", footer_y=-0.01)
    
    # R-2  other periods discussed in the text
    def fig_r2():
        map_row(["8–10 Mar", "11–18 Mar", "19–20 Mar", "1–10 Apr", "11–17 Apr", "8–10 May"],
                "R2_subperiods", "reply", ncols=3, width=18, row_h=5.6)
    
    # R-3  boundary-layer check
    def fig_r3():
        rows = []
        for f in (1.0, 1.5):
            a = attribute_all(bl_factor=f)
            for p in ["Mar–May", "March", "April", "May"]:
                s = shares(a[a.tid.isin(sel(p).tid)], srcs=("ocean", "land", "above_bl"))
                att_ = s["ocean"] + s["land"]
                rows.append({"factor": f, "period": p, "in-BL ocean": s["ocean"], "in-BL land": s["land"],
                             "above BL": s["above_bl"], "land share of BL-attributable": 100 * s["land"] / att_})
        t = pd.DataFrame(rows); ROWS.extend({"panel": "BL check", **r} for r in rows)
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
        for ax, f in zip(axs, (1.0, 1.5)):
            d = t[t.factor == f].set_index("period")
            ax.bar(d.index, d["in-BL ocean"], color="#2c7bb6", label="in-BL ocean")
            ax.bar(d.index, d["in-BL land"], bottom=d["in-BL ocean"], color="#d7a26a", label="in-BL land")
            ax.bar(d.index, d["above BL"], bottom=d["in-BL ocean"] + d["in-BL land"], color="#bdbdbd", label="above BL")
            for i, (p, r) in enumerate(d.iterrows()):
                ax.text(i, r["in-BL ocean"] + r["in-BL land"] + 1.5, f"land {r['land share of BL-attributable']:.0f}%\nof attributable",
                        ha="center", fontsize=7.5)
            ax.set_title(f"uptake counted only if h ≤ {f} × mixing depth", fontsize=10); ax.grid(axis="y", alpha=0.3)
        axs[0].set_ylabel("% of q at Abu (q-weighted)"); axs[1].legend(fontsize=8, loc="upper right")
        fig.suptitle("Boundary-layer-constrained attribution (reply to R2-2)", fontweight="bold")
        plt.tight_layout(); finish(fig, "R3_boundary_layer_check", "reply", footer_y=-0.02)
    
    for fn in (fig_si1, fig_si2, fig_si3, fig_si4, fig_si5, fig_si6, fig_si7, fig_r1, fig_r2, fig_r3):
        fn()
    
    if SAVE:
        os.makedirs(TABLE_DIR, exist_ok=True)
        with pd.ExcelWriter(os.path.join(TABLE_DIR, "HYSPLIT_figure_numbers.xlsx")) as xw:
            pd.DataFrame(ROWS).drop_duplicates(subset=None).to_excel(xw, sheet_name="panel_numbers", index=False)
            for p, r in CLUST.items():
                if r.get("k"): r["tab"].to_excel(xw, sheet_name=("k_" + p.replace("–", "-").replace(" ", "_"))[:31])
        print("   saved tables/HYSPLIT_figure_numbers.xlsx")


# ========================================================================================
#  BLOCK 3  Section 3.1 figures (notebook cell 3)
# ========================================================================================
def block_section31():
    """
    section31_figures_regen.py - redraw the Section 3.1 / R1-14 figures for the revision, grouped by destination.
    
    Nothing is recomputed: every panel is drawn from the three workbooks that section31_all_in_one.py wrote
    (section31_mechanism_tests.xlsx, linearity_check/linearity_check.xlsx, followup/followup_tests.xlsx).
    Runs in a few seconds.
    
    SAVE = False (default): figures are only shown.
    SAVE = True: PNG (300 dpi) + PDF go to BASE_DIR/figures_section31_revision/{1_main, 2_SI, 3_reply}.
    
    Plan
      MAIN   M1  episodes: (a) daily series with the Section 3.1 episodes, (b) hypothesis x episode test matrix
             M2  regime shifts between adjacent segments (step change in season SD)
      SI     S1  instability vs d18O: partial r by month; temperature vs moisture term; dry vs humid days
             S2  wind vs d-excess: daily partial r by month; hourly inside segments; 48-h path length vs d-excess
             S3  rain: composite around rain spells; before / during / after rain categories
      REPLY  R1  linearity check: partial residuals by month (Pearson vs Spearman)
      Dropped: delta-q diagram (end-member dependent), rain-onset composite T3 (S3 replaces it),
               dominance analysis T4 (seasonal artefact).
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    
    
    SRC  = os.path.join(BASE_DIR, "section31_mechanisms")
    WB   = os.path.join(SRC, "section31_mechanism_tests.xlsx")
    WB_L = os.path.join(SRC, "linearity_check", "linearity_check.xlsx")
    WB_F = os.path.join(SRC, "followup", "followup_tests.xlsx")
    
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 8, "figure.dpi": 110,
                         "savefig.dpi": 300, "legend.frameon": False})
    BLUE, ORANGE, AQUA, GOLD = "#257de0", "#f47230", "#00b894", "#d9a300"
    C_MONTH = {3: BLUE, 4: ORANGE, 5: AQUA}
    MONTHS = {3: "March", 4: "April", 5: "May"}
    GREY, INK = "#9c9c9c", "#333333"
    LABEL = {"d18O": "δ¹⁸O", "dD": "δD", "dxs": "d-excess", "q_crds": "H₂O (CRDS)", "ppm": "H₂O (ppmv)",
             "wind850": "wind 850 hPa", "r_850": "RH 850 hPa", "instab_new": "instability",
             "w_500": "ω 500 hPa", "w_850": "ω 850 hPa", "ET_Wm2": "ET", "f_ocean": "ocean share",
             "descent24_m": "descent, last 24 h", "mix_resid": "excess over mixing", "pv_700": "PV 700 hPa",
             "cape": "CAPE", "q_marine": "marine moisture"}
    
    missing = [p for p in (WB, WB_L, WB_F) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Run section31_all_in_one.py first. Not found:\n  " + "\n  ".join(missing))
    
    
    def rd(path, sheet):
        return pd.read_excel(path, sheet_name=sheet)
    
    
    def out(fig, dest, name):
        save_figure(fig, dest, name)                    # central saver (top of file)
        plt.show()
    
    
    def panel_letter(ax, s):
        ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    
    
    def ci_dots(ax, y, r, lo, hi, color, label=None, size=5):
        xerr = np.vstack([np.clip(r - lo, 0, None), np.clip(hi - r, 0, None)])
        ax.errorbar(r, y, xerr=xerr, fmt="o", color=color, ms=size, lw=1.3, capsize=0, label=label)
    
    
    # ---- shared inputs ----------------------------------------------------------------------------------
    DAY  = rd(WB, "daily_all_hours");      DAY["date"] = pd.to_datetime(DAY["date"])
    DAYW = rd(WB, "daily_arrival_window"); DAYW["date"] = pd.to_datetime(DAYW["date"])
    for c in ("f_ocean", "descent24_m"):
        if c not in DAY and c in DAYW:
            DAY = DAY.merge(DAYW[["date", c]], on="date", how="left")
    HYP  = rd(WB, "hypotheses_a_priori")
    VER  = rd(WB, "T2_verdicts")
    SEG  = rd(WB_F, "segments")
    for c in ("start", "end"):
        SEG[c] = pd.to_datetime(SEG[c])
    
    # episodes (id, label) in workbook order, dates parsed from the label is unreliable -> fixed list as in script
    EPIS = [("E01", "7 Mar hail", "2023-03-07", "2023-03-07"), ("E02", "8-10 Mar", "2023-03-08", "2023-03-10"),
            ("E03", "11-18 Mar", "2023-03-11", "2023-03-18"), ("E04", "19-20 Mar", "2023-03-19", "2023-03-20"),
            ("E05", "23-25 Mar", "2023-03-23", "2023-03-25"), ("E06", "26-28 Mar", "2023-03-26", "2023-03-28"),
            ("E07", "1-10 Apr", "2023-04-01", "2023-04-10"), ("E08", "6-7 Apr", "2023-04-06", "2023-04-07"),
            ("E09", "11-17 Apr", "2023-04-11", "2023-04-17"), ("E10", "24-28 Apr", "2023-04-24", "2023-04-28"),
            ("E11", "3-7 May", "2023-05-03", "2023-05-07"), ("E12", "8-15 May", "2023-05-08", "2023-05-15"),
            ("E13", "16-31 May", "2023-05-16", "2023-05-31")]
    
    # =====================================================================================================
    # M1  episodes: daily series + test matrix
    # =====================================================================================================
    print("\n" + "=" * 30 + " MAIN TEXT " + "=" * 30)
    print("M1: Section 3.1 episodes and the hypothesis tests (answers R1-14 directly)")
    hum = "ppm" if "ppm" in DAY and DAY["ppm"].notna().any() else "q_crds"
    pan = [("d18O", "δ¹⁸O (‰)"), ("dxs", "d-excess (‰)"),
           (hum, "H₂O (10³ ppmv)" if hum == "ppm" else "H₂O, q (g/kg)"),
           ("f_ocean", "ocean share (%)"), ("wind850", "wind 850 hPa (m/s)")]
    pan = [p for p in pan if p[0] in DAY and DAY[p[0]].notna().any()]
    
    hk = list(HYP["hypothesis"])
    hname = dict(zip(HYP["hypothesis"], HYP["name"]))
    eps = [e[0] for e in EPIS]
    
    fig = plt.figure(figsize=(7.5, 1.0 * len(pan) + 3.9))
    gs = fig.add_gridspec(len(pan) + 2, 1, height_ratios=[1] * len(pan) + [0.35, 3.3], hspace=0.25)
    axs = [fig.add_subplot(gs[i, 0]) for i in range(len(pan))]
    for ax in axs[1:]:
        ax.sharex(axs[0])
    rain = DAY[DAY.get("rain_day", 0) == 1]
    for i, (ax, (v, lab)) in enumerate(zip(axs, pan)):
        for k, e in enumerate(EPIS):
            ax.axvspan(pd.Timestamp(e[2]) - pd.Timedelta(hours=12), pd.Timestamp(e[3]) + pd.Timedelta(hours=12),
                       color="#ececec" if k % 2 else "#dddddd", lw=0, zorder=0)
        sc = 100 if v == "f_ocean" else (1e-3 if v == "ppm" else 1)
        dd = DAY[["date", v]].dropna()
        seg_id = (dd.date.diff().dt.days > 2).cumsum()          # no line across data gaps (e.g. 17-25 Apr)
        for _, part in dd.groupby(seg_id):
            ax.plot(part.date, part[v] * sc, color=INK, lw=1.0, marker="o", ms=2, zorder=2)
        ax.scatter(rain.date, rain[v] * sc, s=12, color=BLUE, zorder=3,
                   label="rain day" if i == 0 else None)
        ax.set_ylabel(lab, fontsize=7)
        ax.yaxis.set_label_coords(-0.07, 0.5)
        if i < len(pan) - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    for k, e in enumerate(EPIS):                      # episode ids in two staggered rows, so they never collide
        mid = pd.Timestamp(e[2]) + (pd.Timestamp(e[3]) - pd.Timestamp(e[2])) / 2
        axs[0].text(mid, 1.04 + 0.16 * (k % 2), e[0], transform=axs[0].get_xaxis_transform(),
                    ha="center", fontsize=6, color=INK)
    axs[0].legend(loc="lower left", fontsize=6.5, handletextpad=0.2)
    panel_letter(axs[0], "a")
    
    VCOL = {"consistent": BLUE, "consistent but confounded": "#9dc8f7", "weak/indeterminate": "#e6e6e6",
            "driver absent": "#ffffff", "inconsistent": ORANGE, "not testable": "#cfcfcf"}
    SYM = {"consistent": "+", "consistent but confounded": "(+)", "inconsistent": "×",
           "weak/indeterminate": "~", "driver absent": "", "not testable": "n/a"}
    ax = fig.add_subplot(gs[-1, 0])
    for i, h in enumerate(hk):
        for j, eid in enumerate(eps):
            r = VER[(VER.hypothesis == h) & (VER.episode == eid)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=VCOL.get(r.verdict, "white"), edgecolor="white", lw=2))
            if bool(r["claimed in text"]):
                ax.add_patch(plt.Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fill=False, edgecolor=INK, lw=1.3))
            ax.text(j + 0.5, i + 0.5, SYM.get(r.verdict, ""), ha="center", va="center", fontsize=7.5,
                    color="white" if r.verdict in ("consistent", "inconsistent") else INK)
    ax.set_xlim(0, len(eps)); ax.set_ylim(len(hk), 0)
    ax.set_xticks(np.arange(len(eps)) + 0.5)
    ax.set_xticklabels([f"{e[0]}\n{e[1]}" for e in EPIS], fontsize=6, rotation=90)
    ax.set_yticks(np.arange(len(hk)) + 0.5)
    ax.set_yticklabels([f"{h}  {hname[h]}" for h in hk], fontsize=6.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    handles = [mpl.patches.Patch(facecolor=c, edgecolor=GREY, label=k) for k, c in VCOL.items()]
    handles.append(mpl.patches.Patch(facecolor="white", edgecolor=INK, lw=1.3, label="claimed in Section 3.1"))
    ax.legend(handles=handles, fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    panel_letter(ax, "b")
    out(fig, "1_main", "M1_episodes_and_tests")
    
    # =====================================================================================================
    # M2  regime shifts between adjacent segments
    # =====================================================================================================
    print("M2: step changes between hand-picked segments (regime shifts, not trends)")
    F1 = rd(WB_F, "F1_segment_steps")
    pairs = list(dict.fromkeys(F1.pair))
    fv = [v for v in ["d18O", "dxs", "q_crds", "r_850", "wind850", "instab_new", "w_500", "f_ocean", "descent24_m"]
          if v in set(F1.variable)]
    GEO = rd(WB_F, "F5_geometry_daily") if "F5_geometry_daily" in pd.ExcelFile(WB_F).sheet_names else None
    if GEO is not None:
        GEO["date"] = pd.to_datetime(GEO["date"])
    seg_reason = dict(zip(SEG.id, SEG["physical reason"]))
    
    fig, axs = plt.subplots(1, len(pairs), figsize=(1.45 * len(pairs) + 1.0, 0.3 * len(fv) + 1.6), sharey=True)
    for ax, p in zip(np.atleast_1d(axs), pairs):
        s = F1[F1.pair == p].set_index("variable").reindex(fv)
        y = np.arange(len(fv))
        col = [BLUE if c == True else GREY for c in s["CI excludes 0"]]
        ax.barh(y, s["B - A in season SD"], color=col, height=0.62)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL.get(v, v) for v in fv], fontsize=7)
        a, b = [t.strip() for t in p.split("->")]
        sub = ""
        if GEO is not None and b in set(SEG.id):
            sb = SEG[SEG.id == b].iloc[0]
            g = GEO[(GEO.date >= sb.start) & (GEO.date <= sb.end)]
            if len(g) and g.path_km_120h.notna().any():
                sub = f"\n{b}: {g.path_km_120h.mean():.0f} km / 5 d"
        ax.set_title(f"{a} → {b}{sub}", fontsize=6.8)
        ax.set_xlabel("shift (season SD)", fontsize=6.5)
        ax.tick_params(axis="x", labelsize=6.5)
    np.atleast_1d(axs)[0].invert_yaxis()
    fig.text(0.5, -0.04, "Blue: hourly 95 % CI (day resampling) excludes 0. Grey: CI includes 0, or HYSPLIT daily value "
             "(no CI). Path length: mean 120-h trajectory length in the later segment.", ha="center", fontsize=6.5,
             color=INK)
    fig.tight_layout()
    out(fig, "1_main", "M2_regime_shifts")
    
    # =====================================================================================================
    # S1  instability vs d18O
    # =====================================================================================================
    print("\n" + "=" * 30 + " SUPPLEMENT " + "=" * 30)
    print("S1: instability vs δ18O (March via temperature term, May via moisture term, April cancels)")
    T6 = rd(WB, "T6_d18O_instab_partial")
    F4A = rd(WB_F, "F4a_instab_moisture")
    F4B = rd(WB_F, "F4b_instab_decomposition")
    subs = ["Mar-May", "March", "April", "May"]
    
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    ax = axs[0]
    t = T6[T6.x == "instab_new"]
    csets = list(dict.fromkeys(t.controls))
    cc = dict(zip(csets, [BLUE, ORANGE, AQUA, GOLD]))
    for i, s in enumerate(subs):
        for k, c in enumerate(csets):
            r = t[(t.subset == s) & (t.controls == c)]
            if len(r):
                r = r.iloc[0]
                ci_dots(ax, i + 0.22 * (k - 1), r.r, r.lo, r.hi, cc[c], c if i == 0 else None)
    ax.set_yticks(range(len(subs))); ax.set_yticklabels(subs); ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.7); ax.set_xlabel("partial r, δ¹⁸O vs instability")
    ax.legend(title="controls", fontsize=6.5, title_fontsize=6.5, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=3)
    ax.set_title("Daily partial correlation by month")
    panel_letter(ax, "a")
    
    ax = axs[1]
    xs = [("instab_new", "θe difference (total)", INK), ("instab_temp_term", "temperature term", ORANGE),
          ("instab_moist_term", "moisture term", BLUE)]
    for i, s in enumerate(["March", "April", "May"]):
        for k, (x, lab, c) in enumerate(xs):
            r = F4B[(F4B.subset == s) & (F4B.x == x)]
            if len(r):
                r = r.iloc[0]
                ci_dots(ax, i + 0.22 * (k - 1), r["Pearson r"], r["P lo"], r["P hi"], c, lab if i == 0 else None)
    ax.set_yticks(range(3)); ax.set_yticklabels(["March", "April", "May"]); ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.7); ax.set_xlabel("r with daily δ¹⁸O")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2)
    ax.set_title("Which part of the instability carries it")
    panel_letter(ax, "b")
    
    ax = axs[2]
    flags = [("rain_recent", "recent rain"), ("q850_high", "q 850 hPa high")]
    for i, (f, lab) in enumerate(flags):
        for k, (sub, c, ll) in enumerate([("dry", ORANGE, "dry / low-q days"), ("moist", BLUE, "moist / high-q days")]):
            r = F4A[(F4A["moisture flag"] == f) & (F4A.subset == sub)]
            if len(r):
                r = r.iloc[0]
                ci_dots(ax, i + 0.2 * (k - 0.5), r.r, r.lo, r.hi, c, ll if i == 0 else None)
    ax.set_yticks(range(len(flags))); ax.set_yticklabels([l for _, l in flags]); ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.7); ax.set_xlabel("r, δ¹⁸O vs instability")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, -0.3))
    ax.set_title("Split by moisture")
    panel_letter(ax, "c")
    fig.tight_layout()
    out(fig, "2_SI", "S1_instability_d18O")
    
    # =====================================================================================================
    # S2  wind vs d-excess
    # =====================================================================================================
    print("S2: wind vs d-excess (daily by month, hourly inside segments, transport path length)")
    T5 = rd(WB, "T5_dxs_wind_partial")
    F2 = rd(WB_F, "F2_wind_dxs_hourly")
    F5 = rd(WB_F, "F5_traj_geometry")
    
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax = axs[0]
    csets = list(dict.fromkeys(T5.controls))
    cc = dict(zip(csets, [BLUE, ORANGE, AQUA, GOLD]))
    for i, s in enumerate(subs):
        for k, c in enumerate(csets):
            r = T5[(T5.subset == s) & (T5.controls == c)]
            if len(r):
                r = r.iloc[0]
                ci_dots(ax, i + 0.18 * (k - 1.5), r.r, r.lo, r.hi, cc[c], c if i == 0 else None, size=4)
    ax.set_yticks(range(len(subs))); ax.set_yticklabels(subs); ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.7); ax.set_xlabel("partial r, d-excess vs wind 850 hPa")
    ax.legend(title="controls", fontsize=6, title_fontsize=6.5, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2)
    ax.set_title("Daily, by month")
    panel_letter(ax, "a")
    
    ax = axs[1]
    segs = list(dict.fromkeys(F2.segment))
    for i, s in enumerate(segs):
        for k, (c, col) in enumerate([("none", GREY), ("RH850 + q", BLUE)]):
            r = F2[(F2.segment == s) & (F2.controls == c)]
            if len(r):
                r = r.iloc[0]
                ci_dots(ax, i + 0.2 * (k - 0.5), r["Pearson r"], r["P lo"], r["P hi"], col,
                        ("no controls" if c == "none" else "controls RH850 + q") if i == 0 else None, size=4)
    ax.set_yticks(range(len(segs))); ax.set_yticklabels(segs, fontsize=7); ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.7); ax.set_xlabel("partial r, hourly, diurnal cycle removed")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, -0.3))
    ax.set_title("Hourly, inside each segment")
    panel_letter(ax, "b")
    
    ax = axs[2]
    GEOd = GEO.merge(DAYW[["date", "dxs", "month"]], on="date", how="inner") if GEO is not None else pd.DataFrame()
    if len(GEOd):
        GEOd = GEOd.dropna(subset=["path_km_48h", "dxs"])
        GEOd = GEOd.sort_values("date")
        # anomaly blocks: calendar month, split where the record has a gap > 3 days (April: before / after 17-25 Apr),
        # so the late-April d-excess offset after the gap is not read as a transport signal
        GEOd["blk"] = GEOd.month.astype(str) + "_" + (GEOd.date.diff().dt.days > 3).cumsum().astype(str)
        for c in ("path_km_48h", "dxs"):
            GEOd[c + "_a"] = GEOd[c] - GEOd.groupby("blk")[c].transform("mean")
        for m, col in C_MONTH.items():
            g = GEOd[GEOd.month == m]
            ax.scatter(g.path_km_48h_a, g.dxs_a, s=16, color=col, edgecolor="white", lw=0.5, label=MONTHS[m])
        xx = GEOd.path_km_48h_a.values; yy = GEOd.dxs_a.values
        b1, b0 = np.polyfit(xx, yy, 1)
        xl = np.array([xx.min(), xx.max()])
        ax.plot(xl, b0 + b1 * xl, color=INK, lw=1)
        rr = np.corrcoef(xx, yy)[0, 1]
        rng_ = np.random.default_rng(42); n_ = len(xx); L = 5; bsr = []
        for _ in range(2000):                                   # moving-block bootstrap, 5-day blocks
            st = rng_.integers(0, n_ - L + 1, int(np.ceil(n_ / L)))
            ix = np.concatenate([np.arange(s0, s0 + L) for s0 in st])[:n_]
            bsr.append(np.corrcoef(xx[ix], yy[ix])[0, 1])
        lo_, hi_ = np.nanpercentile(bsr, [2.5, 97.5])
        ax.set_title(f"Transport: r = {rr:+.2f} ({lo_:+.2f} to {hi_:+.2f}), n = {n_} days")
        print(f"   S2c: r(48-h path, d-excess) = {rr:+.2f} ({lo_:+.2f} to {hi_:+.2f}), n = {n_}")
        ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
        ax.set_xlabel("48-h trajectory path length (km, anomaly)")
        ax.set_ylabel("d-excess (‰, anomaly)")
        ax.legend(fontsize=6.5, loc="upper right", handletextpad=0.1)
    panel_letter(ax, "c")
    fig.tight_layout()
    out(fig, "2_SI", "S2_wind_dexcess")
    
    # =====================================================================================================
    # S3  rain
    # =====================================================================================================
    print("S3: rain spells (composite) and rain-day categories")
    F3 = rd(WB_F, "F3a_epoch_long")
    F3B = rd(WB_F, "F3b_rain_categories")
    vv = [(v, l) for v, l in [("d18O", "δ¹⁸O (‰)"), ("dxs", "d-excess (‰)"), ("ET_Wm2", "ET (W m⁻²)"),
                              ("q_crds", "H₂O, q (g/kg)")] if v in set(F3["var"])]
    fig = plt.figure(figsize=(9.5, 5.2))
    gs = fig.add_gridspec(2, len(vv), height_ratios=[1, 0.9], hspace=0.55, wspace=0.35)
    rng = np.random.default_rng(42)
    for j, (v, lab) in enumerate(vv):
        ax = fig.add_subplot(gs[0, j])
        P = F3[F3["var"] == v].pivot_table(index="spell start", columns="lag day", values="anom")
        P = P.dropna(how="all")
        for _, row in P.iterrows():
            ax.plot(P.columns, row.values, color=GREY, lw=0.6, alpha=0.6)
        bs = np.array([P.iloc[rng.integers(0, len(P), len(P))].mean().values for _ in range(1000)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        ax.fill_between(P.columns, lo, hi, color="#9dc8f7", lw=0)
        ax.plot(P.columns, P.mean(), color=BLUE, lw=2)
        ax.axvline(0, color=INK, lw=0.6); ax.axhline(0, color=INK, lw=0.6)
        ax.set_title(f"{lab}  (n = {len(P)} spells)", fontsize=7.5)
        ax.set_xlabel("days from first rain day", fontsize=7)
        if j == 0:
            ax.set_ylabel("change from days −3 to −1", fontsize=7)
            panel_letter(ax, "a")
    cats = ["day before rain", "rain day 1", "rain day 2+", "day after rain", "2nd day after rain"]
    for j, (v, lab) in enumerate([("d18O", "δ¹⁸O"), ("dxs", "d-excess")]):
        ax = fig.add_subplot(gs[1, 2 * j: 2 * j + 2])
        for k, (suffix, col, ll) in enumerate([("", BLUE, "month fixed effects"),
                                               (" | with ocean share", ORANGE, "+ ocean share")]):
            for i, c in enumerate(cats):
                r = F3B[(F3B.variable == v) & (F3B.category == c + suffix)]
                if len(r):
                    r = r.iloc[0]
                    ci_dots(ax, i + 0.18 * (k - 0.5), r["minus other dry"], r["95% lo"], r["95% hi"], col,
                            ll if i == 0 else None, size=4)
        n = {c: F3B[(F3B.variable == v) & (F3B.category == c)]["n days"] for c in cats}
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels([f"{c} (n {int(n[c].iloc[0])})" if len(n[c]) else c for c in cats] if j == 0 else [],
                           fontsize=7)
        ax.invert_yaxis(); ax.axvline(0, color=GREY, lw=0.7)
        ax.set_xlabel(f"{lab} minus other dry days (‰)", fontsize=7)
        if j == 0:
            panel_letter(ax, "b")
            ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.subplots_adjust(top=0.92)
    out(fig, "2_SI", "S3_rain")
    
    # =====================================================================================================
    # R1  linearity check (reviewer reply only)
    # =====================================================================================================
    print("\n" + "=" * 30 + " REVIEWER REPLY ONLY " + "=" * 30)
    print("R1: linearity: partial residuals by month, Pearson vs Spearman (reply to 'correlation assumes linearity')")
    LIN = rd(WB_L, "pearson_vs_spearman")
    
    
    def resid(y, C):
        X = np.column_stack([np.ones(len(y)), C])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ b
    
    
    SETS = [("wind850", "dxs", ["r_850", "q_crds"], DAYW, "wind 850 hPa | RH850, q", "d-excess | RH850, q", "RH850 + q"),
            ("instab_new", "d18O", ["f_ocean", "q_crds"], DAY, "instability | ocean, q", "δ¹⁸O | ocean, q", "ocean + q")]
    fig, axs = plt.subplots(2, 3, figsize=(8.5, 5.2))
    for i, (x, y, ctrl, d, xl, yl, cname) in enumerate(SETS):
        for j, m in enumerate(MONTHS):
            ax = axs[i, j]
            dd = d[d.month == m][[x, y] + ctrl].dropna()
            if len(dd) < 6:
                ax.set_visible(False)
                continue
            rx, ry = resid(dd[x].values, dd[ctrl].values), resid(dd[y].values, dd[ctrl].values)
            ax.scatter(rx, ry, s=16, color=C_MONTH[m], edgecolor="white", lw=0.5)
            q = np.quantile(rx, np.linspace(0, 1, 6))          # 5 equal-count bins: median of each, shape only
            bx, by = [], []
            for a, b in zip(q[:-1], q[1:]):
                s = (rx >= a) & (rx <= b)
                if s.sum() >= 2:
                    bx.append(np.median(rx[s])); by.append(np.median(ry[s]))
            ax.plot(bx, by, color=INK, lw=1.2, marker="s", ms=3)
            r = LIN[(LIN.x == x) & (LIN.subset == MONTHS[m]) & (LIN.controls == cname)]
            if len(r):
                ax.set_title(f"{MONTHS[m]}: Pearson {r['Pearson r'].iloc[0]:+.2f}, Spearman {r['Spearman r'].iloc[0]:+.2f}",
                             fontsize=7.5)
            ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
            ax.set_xlabel(xl, fontsize=7)
            ax.set_ylabel(yl if j == 0 else "", fontsize=7)
    fig.text(0.5, -0.02, f"Black: median of five equal-count bins (shape only). Same conclusion from Pearson and "
             f"Spearman in {int(LIN['same conclusion'].sum())} of {len(LIN)} tests.", ha="center", fontsize=7)
    fig.tight_layout()
    out(fig, "3_reply", "R1_linearity_check")
    
    print("\nDropped (not redrawn): delta-q diagram T1, rain-onset composite T3, dominance T4, old T2/T5_T6 layouts.")


# ========================================================================================
#  BLOCK 4  Source budget / transpiration figure (notebook cell 4)
# ========================================================================================
def block_sources():
    """
    Source-budget figures, grouped by where they go. Nothing is recomputed; it only
    opens the saved PNG files written by abu_source_budget_mc.py.
    
    SAVE = True copies the shown files into REVIEW_DIR, one sub-folder per destination.
    """
    import os
    import shutil
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    
    WIDTH      = 16                                      # inches per figure
    
    SB = os.path.join(BASE_DIR, "source_budget_revision")   # OUT_DIR of abu_source_budget_mc.py
    
    # (destination, file, what it answers)
    FIGS = [
        ("1_main", os.path.join(SB, "Fig_source_budget.png"),
         "Panel a: monthly ocean / evaporated / transpired shares with 95 % intervals "
         "(R1-5, R1-7, R2-1, R2-10). Main text or SI; the numbers also go in a table.\n"
         "Panel b: transpired share vs departure from isotopic steady state (R1-6, R2-3). "
         "SI or reviewer reply; can be split from panel a if the main text keeps only a."),
    ]
    
    TITLES = {"1_main": "MAIN TEXT (panel a) / SI or REPLY (panel b)", "2_SI": "SUPPLEMENT", "3_reply": "REVIEWER REPLY ONLY"}
    
    
    def show(path, label):
        img = mpimg.imread(path)
        h, w = img.shape[:2]
        fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * h / w))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(label + "\n" + path, fontsize=10, loc="left")
        plt.show()
    
    
    def main():
        missing, last = [], None
        for dest, path, label in FIGS:
            if dest != last:
                print("\n" + "=" * 30 + " " + TITLES[dest] + " " + "=" * 30)
                last = dest
            if not os.path.exists(path):
                missing.append(path)
                print("   missing:", path)
                continue
            show(path, label)
            copy_image(path, dest, os.path.splitext(os.path.basename(path))[0])   # central copier
        print("\nNo other source-budget figures: the steady-state bound, robustness rows and "
              "variance attribution are tables in source_budget_results.xlsx.")
        if missing:
            print("\nMissing (run abu_source_budget_mc.py first, ~1–2 min):")
            for m in missing:
                print("  ", m)
    
    
    main()


# ========================================================================================
#  BLOCK 5  Ozone / VPD figures (notebook cell 5)
# ========================================================================================
def block_ozone():
    #!/usr/bin/env python
    # -*- coding: utf-8 -*-
    """
    =============================================================================
     Mt. Abu - OZONE / VPD CONFOUNDING: final figures (revision, R1-3 and R2-7)
     numpy, pandas, matplotlib only.
    =============================================================================
    
     Nothing is recomputed: the figures are drawn from tables already written by
       ozone_confounding/0_data_daily.csv                 (abu_ozone_confounding.py)
       ozone_confounding/2_stepwise_partial_correlation.csv
       ozone_confounding/1_corr_pearson_daily.csv, 1_corr_pearson_hourly.csv
       ml_checks_v5/3_ozone_confounders.png               (abu_ml_revision_checks_v5.py)
    
     SUPPLEMENT
       Fig S_vpd  (a-c) daily isotopes vs VPD 850 hPa, coloured by day of year,
                        with r, effective-sample-size p, and partial r | T, q, DOY
                  (d-f) partial r(isotope, O3 900 hPa) as controls are added,
                        for hourly, daily, daytime, deseasonalised and differenced
                        data, with 95 % block-bootstrap CIs
                  -> VPD is not related to the isotopes, and holding VPD fixed
                     does not remove the ozone-dD association; T/q/season do.
    
     REVIEWER REPLY ONLY
       Fig R_o3   (a)   correlation of O3 900 hPa with each candidate confounder,
                        daily and hourly (ozone is NOT high when T/VPD are high;
                        it follows humidity and season)
                  (b)   ML v5 figure: o3_900 SHAP dependence and importance with
                        met. controls (incl. VPD) and + day of year
                  -> answers "ozone co-varies with high T, low RH, high VPD"
    
     Left out on purpose: the full 5x3 stepwise grid and O3 850 hPa (numbers in
     the CSVs, quoted in text), the ozone-vs-isotope scatter (Fig 6 / the ML O3
     SHAP figure covers ozone), the full correlation matrix, and the daytime /
     hourly scatter variants. The ML block's O3 SHAP d18O + dD figure is not
     duplicated here.
    
     SAVE = False only shows the figures. SAVE = True also writes them to
     BASE_DIR/final_figures_ozone/{2_supplement,3_reply}/ as JPG (600 dpi), PDF, EPS.
    =============================================================================
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    
    # =============================================================================
    #                                  CONFIG
    # =============================================================================
    MAKE_REPLY_FIG = False        # True = also draw the reply-only figure (numbers are quoted in the reply text)
    
    OZ  = os.path.join(BASE_DIR, "ozone_confounding")
    V5  = os.path.join(BASE_DIR, "ml_checks_v5")
    
    ISO = [("d18O", r"$\delta^{18}$O"), ("dD", r"$\delta^{2}$H"), ("dxs", "d-excess")]
    STEPS = ["none", "VPD", "VPD+T", "VPD+T+RH+q", "+H2O+BLH+LHF", "+DOY (all)"]
    STEP_LAB = ["none", "VPD", "+T", "+RH, q", "+H$_2$O,\nBLH, LHF", "+DOY"]
    DATASETS = [("hourly", "hourly", "#1f5fa8", "o"),
                ("daily", "daily mean", "#c0392b", "s"),
                ("daytime", "daytime (09–17) mean", "#e08a1e", "D"),
                ("daily_anom", "daily, seasonal cycle removed", "#2e8b57", "^"),
                ("daily_diff", "daily, day-to-day change", "0.45", "v")]
    CONF = [("vpd", "VPD"), ("t", "T"), ("rh", "RH"), ("q", "q"), ("h2o", "station\nH$_2$O"),
            ("blh", "BLH"), ("lhf", "LHF"), ("doy", "day of\nyear")]
    
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "font.family": "DejaVu Sans"})
    MISSING = []
    
    
    # =============================================================================
    #                                  HELPERS
    # =============================================================================
    def need(path):
        if not os.path.exists(path):
            MISSING.append(path)
            print("   missing:", path)
            return False
        return True
    
    
    def resid(y, Z):
        if Z.shape[1] == 0:
            return y - y.mean()
        Z = np.column_stack([np.ones(len(y)), (Z - Z.mean(0)) / Z.std(0)])
        return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    
    
    def lag1(x, t, step):
        ok = (t.diff() == step).to_numpy()[1:]
        return float(np.corrcoef(x[:-1][ok], x[1:][ok])[0, 1]) if ok.sum() >= 5 else 0.0
    
    
    def t_sf(t, dof):
        """two-sided p for Student t without scipy (regularised incomplete beta)."""
        from math import lgamma, exp, log
        x = dof / (dof + t * t)
        a, b = dof / 2.0, 0.5
        # continued fraction (Numerical Recipes betacf)
        def betacf(a, b, x):
            qab, qap, qam = a + b, a + 1, a - 1
            c, d = 1.0, 1 - qab * x / qap
            d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            h = d
            for m in range(1, 300):
                m2 = 2 * m
                aa = m * (b - m) * x / ((qam + m2) * (a + m2))
                d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
                c = 1 + aa / c if abs(c) > 1e-30 else 1e30
                h *= d * c
                aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
                d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
                c = 1 + aa / c if abs(c) > 1e-30 else 1e30
                de = d * c
                h *= de
                if abs(de - 1) < 3e-12:
                    break
            return h
        if x <= 0:
            return 0.0
        bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1 - x))
        if x < (a + 1) / (a + b + 2):
            return bt * betacf(a, b, x) / a
        return 1 - bt * betacf(b, a, 1 - x) / b
    
    
    def corr(d, x, y, ctrl, step):
        s = d[["time", x, y] + ctrl].dropna().reset_index(drop=True)
        Z = s[ctrl].to_numpy(float) if ctrl else np.empty((len(s), 0))
        rx, ry = resid(s[x].to_numpy(float), Z), resid(s[y].to_numpy(float), Z)
        r = float(np.corrcoef(rx, ry)[0, 1])
        rho = max(lag1(rx, s["time"], step) * lag1(ry, s["time"], step), 0.0)
        neff = min(len(s), len(s) * (1 - rho) / (1 + rho))
        dof = max(neff - 2 - len(ctrl), 1.0)
        p = t_sf(abs(r) * np.sqrt(dof / max(1 - r * r, 1e-12)), dof)
        return r, p, neff
    
    
    def fmt_p(p):
        return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
    
    
    def finish(fig, dest, name):
        save_figure(fig, dest, name)                      # central saver (top of file)
        plt.show()
        plt.close(fig)
    
    
    # =============================================================================
    #                 SUPPLEMENT: VPD scatter + stepwise partial r
    # =============================================================================
    def fig_supp_vpd():
        p_d, p_s = os.path.join(OZ, "0_data_daily.csv"), os.path.join(OZ, "2_stepwise_partial_correlation.csv")
        if not (need(p_d) and need(p_s)):
            return
        d = pd.read_csv(p_d, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
        sw = pd.read_csv(p_s)
        sw = sw[sw["ozone"] == "o3_900"]
    
        fig, ax = plt.subplots(2, 3, figsize=(12, 7.6), layout="constrained",
                               gridspec_kw=dict(height_ratios=[1, 1.05]))
        # --- a-c: isotopes vs VPD (daily) ---
        for j, (iso, lab) in enumerate(ISO):
            a = ax[0, j]
            sc = a.scatter(d["vpd"], d[iso], c=d["doy"], cmap="viridis", s=24, edgecolor="none")
            s = d[["vpd", iso]].dropna()
            b = np.polyfit(s["vpd"], s[iso], 1)
            xx = np.linspace(s["vpd"].min(), s["vpd"].max(), 50)
            r0, p0, n0 = corr(d, "vpd", iso, [], pd.Timedelta("1D"))
            r1, p1, _ = corr(d, "vpd", iso, ["t", "q", "doy"], pd.Timedelta("1D"))
            a.plot(xx, np.polyval(b, xx), color="k", lw=1.1, ls="-" if p0 < 0.05 else "--")
            a.text(0.03, 0.97, f"r = {r0:+.2f} ({fmt_p(p0)}, n$_{{eff}}$ ≈ {n0:.0f})\n"
                               f"partial r | T, q, DOY = {r1:+.2f} ({fmt_p(p1)})",
                   transform=a.transAxes, va="top", fontsize=7.5,
                   bbox=dict(fc="white", ec="0.8", pad=2))
            a.set_xlabel("VPD at 850 hPa (kPa)")
            a.set_ylabel(lab + " (‰)")
            a.grid(alpha=0.25)
            a.set_title("abc"[j], loc="left", fontweight="bold")
        cb = fig.colorbar(sc, ax=ax[0, :], shrink=0.85, pad=0.01)
        cb.set_label("day of year (2023)")
    
        # --- d-f: stepwise partial r(isotope, O3 900) ---
        x0 = np.arange(len(STEPS))
        off = np.linspace(-0.3, 0.3, len(DATASETS))
        for j, (iso, lab) in enumerate(ISO):
            a = ax[1, j]
            a.axhline(0, color="0.5", lw=0.8)
            for k, (ds, dl, col, mk) in enumerate(DATASETS):
                s = sw[(sw["data"] == ds) & (sw["isotope"] == iso)].set_index("controls").reindex(STEPS)
                ok = s["r"].notna().to_numpy()
                x = (x0 + off[k])[ok]
                s = s[ok]
                sig = ((s["p_neff"] < 0.05) & ((s["ci_lo"] > 0) | (s["ci_hi"] < 0))).to_numpy()
                a.errorbar(x, s["r"], yerr=[s["r"] - s["ci_lo"], s["ci_hi"] - s["r"]], fmt="none",
                           ecolor=col, elinewidth=0.9, capsize=1.5)
                a.scatter(x[~sig], s["r"][~sig], marker=mk, s=22, facecolor="white", edgecolor=col,
                          linewidth=1, zorder=3, label=dl if j == 0 else None)
                a.scatter(x[sig], s["r"][sig], marker=mk, s=22, color=col, zorder=3)
            a.set_xticks(x0)
            a.set_xticklabels(STEP_LAB, fontsize=7.5)
            a.set_xlabel("controls added (cumulative)")
            a.set_ylim(-0.85, 0.75)
            a.grid(axis="y", alpha=0.25)
            a.set_ylabel(f"partial r ({lab}, O$_3$ 900 hPa)")
            a.set_title("def"[j], loc="left", fontweight="bold")
        h = ax[1, 0].get_legend_handles_labels()
        fig.legend(*h, loc="outside lower center", ncol=5, frameon=False,
                   title="filled = significant (p < 0.05 with effective sample size and 95 % CI excluding 0); "
                         "open = not significant", title_fontsize=7.5)
        finish(fig, "2_supplement", "FigS_vpd_ozone_partial_correlation")
    
    
    # =============================================================================
    #              REPLY: what ozone co-varies with + ML v5 controls figure
    # =============================================================================
    def fig_reply_o3():
        p_cd = os.path.join(OZ, "1_corr_pearson_daily.csv")
        p_ch = os.path.join(OZ, "1_corr_pearson_hourly.csv")
        p_v5 = os.path.join(V5, "3_ozone_confounders.png")
        has_c = need(p_cd) and need(p_ch)
        has_v5 = need(p_v5)
        if not (has_c or has_v5):
            return
        fig = plt.figure(figsize=(13, 7.8 if (has_c and has_v5) else 4), layout="constrained")
        gs = fig.add_gridspec(2 if (has_c and has_v5) else 1, 1,
                              height_ratios=[1, 1.35] if (has_c and has_v5) else [1])
        row = 0
        if has_c:
            a = fig.add_subplot(gs[row]); row += 1
            cd = pd.read_csv(p_cd, index_col=0)["o3_900"]
            ch = pd.read_csv(p_ch, index_col=0)["o3_900"]
            x = np.arange(len(CONF))
            a.bar(x - 0.19, [cd[k] for k, _ in CONF], 0.38, color="#c0392b", label="daily means (n = 69)")
            a.bar(x + 0.19, [ch[k] for k, _ in CONF], 0.38, color="#1f5fa8", label="hourly (n = 1650)")
            for xi, (k, _) in zip(x, CONF):
                a.text(xi - 0.19, cd[k] + (0.03 if cd[k] >= 0 else -0.03), f"{cd[k]:+.2f}",
                       ha="center", va="bottom" if cd[k] >= 0 else "top", fontsize=7)
            a.axhline(0, color="k", lw=0.8)
            a.set_xticks(x)
            a.set_xticklabels([l for _, l in CONF])
            a.set_ylim(-0.8, 0.5)
            a.set_ylabel("r with O$_3$ at 900 hPa")
            a.set_title("a   What ozone co-varies with, Mar–May 2023 (VPD, T, RH, q at 850 hPa)",
                        loc="left", fontweight="bold")
            a.legend(loc="lower left", frameon=False)
            a.grid(axis="y", alpha=0.25)
        if has_v5:
            a = fig.add_subplot(gs[row])
            a.imshow(mpimg.imread(p_v5))
            a.axis("off")
            a.set_title("b   ML model: o3_900 SHAP dependence and importance (Mar–May; 50 block-bootstrap refits) "
                        "for new19, + met. controls (T, RH, VPD 850, skt, fluxes, BLH), and + day of year",
                        loc="left", fontweight="bold")
        finish(fig, "3_reply", "FigR_ozone_covariates_and_ML_controls")
    
    
    # =============================================================================
    def main():
        print("[ozone figures] SAVE = %s%s" % (SAVE, (" -> " + OUT_ROOT) if SAVE else " (show only)"))
        print("\n=== SUPPLEMENT ===")
        fig_supp_vpd()
        if MAKE_REPLY_FIG:
            print("\n=== REVIEWER REPLY ONLY ===")
            fig_reply_o3()
        if MISSING:
            print("\nMissing inputs (%d):" % len(MISSING))
            for m in MISSING:
                print("   ", m)
    
    
    main()


# ========================================================================================
#  BLOCK 6  Mixing model / Craig-Gordon / TES figures (notebook cell 7)
# ========================================================================================
def block_mixing():
    # Mt Abu revision: mixing model / δ_A / Craig–Gordon / TES figures, redrawn from saved outputs.
    # Nothing is re-run; inputs:
    #   - mixing_model_results.xlsx   (output of abu_mixing_cg_mc_v2.py, found anywhere under BASE_DIR)
    #   - tropess_hdo_subset.npz + tropess_o3_subset.npz (only for the TES figure, found anywhere under BASE_DIR)
    #
    # Figures
    #   SUPPLEMENT
    #     S_mix1  Partitioning: dual-isotope diagram per month (end-members, δ_A, δ_ET, mixing geometry) + monthly T shares
    #     S_mix2  Robustness: sensitivity forest (slope-1 settings, Mar–May) + Monte Carlo tornado
    #     S_mix3  Advected vapour δ_A: TROPESS vs CRDS at Abu (bias) + all δ_A candidates by month
    #     S_tes   Revised TES figure: AIRS-only δD, H2O, O3 at ~825 hPa, May 2021–24, 2° box, ±1 SE, n
    #   REVIEWER REPLY ONLY
    #     R_cg    Why Craig–Gordon is not used: geometry (Mar), δ18O vs δ2H disagreement, end-member d-excess
    #   Dropped (superseded): Fig_deltaA_regression, Fig_posteriors, separate forest/tornado, TES original-vs-revised check
    
    import os, glob, ast
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    
    PUB_REC  = {3: 38.0, 4: 30.0, 5: 41.0}                         # original submission: T % of recycled
    PUB_TOT  = {3: 29.0, 4: 24.0, 5: 32.0}                         # original submission: T % of total
    MN       = {3: "Mar", 4: "Apr", 5: "May"}
    ORIG     = "Original submission"                               # wording used for the first-submission values in all figures
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 10.5})
    
    
    def find(name):
        hits = sorted(glob.glob(os.path.join(BASE_DIR, "**", name), recursive=True), key=os.path.getmtime)
        return hits[-1] if hits else None                         # newest copy
    
    
    def finish(fig, name):
        save_figure(fig, _MIX_DEST.get(name, "2_SI"), name)       # central saver (top of file)
        plt.show()
    
    
    def letter(ax, s):
        ax.text(0.015, 0.985, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")
    
    
    # ------------------------------------------------------------------ load the model output
    XLSX = find("mixing_model_results.xlsx")
    if XLSX is None:
        raise FileNotFoundError(f"mixing_model_results.xlsx not found under {BASE_DIR}. Run abu_mixing_cg_mc_v2.py first.")
    print("Using", XLSX)
    X     = pd.ExcelFile(XLSX)
    SENS  = X.parse("sensitivity_all")
    DIAG  = X.parse("endmember_dexcess_check")
    TROT  = X.parse("delta_A_TROPESS")
    OBS   = X.parse("SI_monthly_daytime_vapour").assign(mo=[3, 4, 5])
    TORN  = X.parse("tornado_spearman")
    REG   = X.parse("delta_A_regression").set_index(X.parse("delta_A_regression").columns[0]).iloc[:, 0]
    CLO   = X.parse("delta_A_closure", index_col=0) if "delta_A_closure" in X.sheet_names else None
    AHM   = X.parse("delta_A_ahmedabad").iloc[0]
    MAIN  = SENS.case[SENS.case.str.startswith("2.")].iloc[0]
    CG_CASE = SENS.case[SENS.case.str.startswith("3.")].iloc[0]
    if "TROPESS" not in MAIN:
        print("! The Excel's main case is not the TROPESS δ_A run – re-run abu_mixing_cg_mc_v2.py with the .npz in place.")
    
    
    def srow(case, period):
        r = SENS[(SENS.case == case) & (SENS.period == period)].iloc[0]
        return r
    
    
    def diag(case_start, mo):
        return DIAG[DIAG.case.str.startswith(case_start) & (DIAG.month == MN[mo])].iloc[0]
    
    
    def tro(region, mo):
        return TROT[(TROT.region == region) & (TROT.month == mo)].iloc[0]
    
    
    def tro_dA(region, mo):
        """δ_A as used in the MC (mean): δD = CRDS + sat difference; d-excess = midpoint of Abu monthly and 10 ‰."""
        t = tro(region, mo)
        dx = (t.crds_dxs + 10.0) / 2
        return (t.dA_D - dx) / 8.0, t.dA_D
    
    
    def kin_intersect(E, T, P, k=1.0):
        m = (T[1] - E[1]) / (T[0] - E[0]); c = E[1] - m * E[0]
        x = ((P[1] - k * P[0]) - c) / (m - k)
        return x, m * x + c
    
    
    # ======================================================================= S_mix1: partitioning
    fig = plt.figure(figsize=(13, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.18)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
    xx = np.linspace(-20, 0, 10)
    for ax, mo, L in zip(axes, (3, 4, 5), "abc"):
        d = diag("S1", mo)
        E, T, ET = (d.E_d18O, d.E_dD), (d.T_d18O, d.T_dD), (d.ET_d18O, d.ET_dD)
        P = (OBS.set_index("mo").loc[mo, "d18O"], OBS.set_index("mo").loc[mo, "dD"])
        A = tro_dA("region", mo)
        ax.plot(xx, 8 * xx + 10, color="0.6", ls="--", lw=1, label="GMWL")
        ax.plot([E[0], T[0]], [E[1], T[1]], color="0.35", lw=1.2, label="E–T mixing line")
        xs = kin_intersect(E, T, ET)
        ax.plot([ET[0], xs[0]], [ET[1], xs[1]], color="tab:green", lw=1, ls=":", label="kinetic line (slope 0.88–1)")
        ax.annotate("", xy=ET, xytext=P, arrowprops=dict(arrowstyle="->", color="0.5", lw=1))
        for pt, c, m, lab in [(T, "tab:blue", "o", "T: source water"), (E, "orange", "o", "E: equilibrium vapour"),
                              (A, "tab:purple", "D", "δ_A: advected (TROPESS, anchored)"),
                              (P, "k", "*", "observed daytime mean"), (ET, "tab:green", "o", "δ_ET: advection removed")]:
            ax.scatter(*pt, s=170 if m == "*" else 75, color=c, marker=m, ec="k", zorder=5, label=lab)
        ax.scatter(*xs, s=30, color="tab:green", ec="k", zorder=6)
        r = srow(MAIN, MN[mo])
        ax.set_title(f"{MN[mo]}: T = {r['T % of recycled median']:.0f} % of recycled "
                     f"[{r['T % of recycled 2.5%']:.0f}–{r['T % of recycled 97.5%']:.0f}]")
        ax.set_xlim(-17, -2); ax.set_ylim(-120, -20)
        ax.set_xlabel("δ¹⁸O (‰)"); ax.set_ylabel("δ²H (‰)"); letter(ax, L)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.11)
    ax = fig.add_subplot(gs[1, 1])
    w = 0.36; xm = np.arange(4)
    for k, (key, col, pub) in enumerate([("T % of recycled", "tab:blue", PUB_REC), ("T % of total", "tab:red", PUB_TOT)]):
        rows = [srow(MAIN, p) for p in ("Mar", "Apr", "May", "Mar–May")]
        med = np.array([r[f"{key} median"] for r in rows])
        lo = med - np.array([r[f"{key} 2.5%"] for r in rows]); hi = np.array([r[f"{key} 97.5%"] for r in rows]) - med
        ax.bar(xm + (k - 0.5) * w, med, w, color=col, alpha=0.75, yerr=[lo, hi], capsize=3, label=key.replace("T % of", "% of"))
        pubv = list(pub.values()) + [36.5 if key.endswith("recycled") else 28.3]
        ax.scatter(xm + (k - 0.5) * w, pubv, marker="_", s=250, color="k", zorder=5, label=ORIG if k == 0 else None)
    ax.set_xticks(xm); ax.set_xticklabels(["Mar", "Apr", "May", "Mar–May"])
    ax.set_ylabel("transpiration share (%)"); ax.set_ylim(0, 70); ax.legend(fontsize=8, loc="upper right", ncol=3)
    ax.set_title("Transpiration share, median and 95 % interval (Monte Carlo)"); letter(ax, "d")
    finish(fig, "S_mix1_partitioning")
    
    # ======================================================================= S_mix2: robustness
    mam = SENS[SENS.period == "Mar–May"].copy()
    mam = mam[~mam.case.str.startswith("CG") & ~mam.case.str.startswith("3.")]
    mam = mam[(mam["% draws with f_T outside 0–1"] < 1) & ~mam.case.str.contains("older than 24 h")]   # unstable settings left out
    
    
    def group(c):
        if c.startswith("2."): return "MAIN"
        if c.startswith("1."): return "no advection"
        if "δ_A" in c: return "δ_A"
        if "Kinetic" in c: return "kinetic slope"
        if "f_A" in c or "Advected" in c: return "advected fraction"
        if "source" in c or "Root" in c or "T at" in c or "T =" in c: return "end-members / met"
        return "data selection"
    
    
    GCOL = {"MAIN": "k", "no advection": "0.5", "δ_A": "tab:purple", "kinetic slope": "tab:green",
            "advected fraction": "tab:orange", "end-members / met": "tab:blue", "data selection": "tab:brown"}
    mam["g"] = mam.case.map(group)
    order = ["MAIN", "δ_A", "kinetic slope", "advected fraction", "end-members / met", "data selection", "no advection"]
    mam["o"] = mam.g.map({g: i for i, g in enumerate(order)})
    mam = mam.sort_values(["o", "T % of recycled median"], ascending=[True, False]).reset_index(drop=True)
    short = lambda c: (c.replace("2. MAIN: S1 + advected correction (δ_A TROPESS, regional)", "MAIN: slope-1 + advection, δ_A TROPESS")
                        .replace("1. S1 published method, full months, no advection", "no advection correction")
                        .replace("1. S1 Original-submission method, full months, no advection", "no advection correction")
                        .replace("(original submission)", f"({ORIG})")
                        .replace(" (supplement)", "").replace("(published)", f"({ORIG})")
                        .replace("(Published)", f"({ORIG})"))
    fig = plt.figure(figsize=(13, 0.27 * len(mam) + 1.8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.75, 1], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    yy = np.arange(len(mam))[::-1]
    mr = srow(MAIN, "Mar–May")
    ax.axvspan(mr["T % of recycled 2.5%"], mr["T % of recycled 97.5%"], color="0.9", zorder=0)
    ax.axvline(36.5, color="k", ls=":", lw=1)
    for i, r in mam.iterrows():
        ax.errorbar(r["T % of recycled median"], yy[i], xerr=[[r["T % of recycled median"] - r["T % of recycled 2.5%"]],
                    [r["T % of recycled 97.5%"] - r["T % of recycled median"]]], fmt="o", ms=4, capsize=2, color=GCOL[r.g])
    ax.set_yticks(yy); ax.set_yticklabels([short(c) for c in mam.case], fontsize=7.5)
    for t, g in zip(ax.get_yticklabels(), mam.g):
        t.set_color(GCOL[g])
    ax.set_xlabel("transpiration, % of recycled vapour (Mar–May)")
    ax.set_title("Sensitivity: median and 95 % interval; shading = MAIN 95 %; dotted = " + ORIG + " (36.5 %)", fontsize=9)
    letter(ax, "a")
    ax = fig.add_subplot(gs[1])
    tt = TORN.copy(); tt["absr"] = tt.rho.abs()
    imp = tt.groupby("input").agg(rho=("rho", "mean"), absr=("absr", "mean")).sort_values("absr")
    imp = imp[imp.absr > 0.02]
    ax.barh(imp.index, imp.rho, color=np.where(imp.rho > 0, "tab:red", "tab:blue"))
    ax.axvline(0, color="k", lw=0.6); ax.set_xlim(-1, 1); ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Spearman ρ with T share (mean of Mar–May)")
    ax.set_title("Monte Carlo: which inputs drive the uncertainty", fontsize=9); letter(ax, "b")
    finish(fig, "S_mix2_robustness")
    
    # ======================================================================= S_mix3: advected vapour δ_A
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(wspace=0.25))
    ax = axs[0]; xm = np.arange(3)
    regions = [("Abu (2°)", "k"), ("region", "tab:purple"), ("NW land", "tab:brown"),
               ("NE Arabian Sea", "tab:blue"), ("Arabia/Iran", "tab:orange")]
    for j, (rg, c) in enumerate(regions):
        v = [tro(rg, m) for m in (3, 4, 5)]
        ax.errorbar(xm + (j - 2) * 0.09, [t.sat_dD for t in v], yerr=[t.sat_dD_se_days for t in v], fmt="o", color=c,
                    capsize=2, label=f"AIRS: {'regional 18–30°N, 60–73°E (MAIN)' if rg == 'region' else rg}")
    ax.plot(xm, [tro("Abu (2°)", m).crds_dD for m in (3, 4, 5)], "k*-", ms=13, lw=1, label="CRDS at Abu (in situ)")
    for m_, xi in zip((3, 4, 5), xm):
        t = tro("Abu (2°)", m_)
        ax.annotate("", xy=(xi - 0.18, t.sat_dD), xytext=(xi - 0.18, t.crds_dD),
                    arrowprops=dict(arrowstyle="<->", color="0.5", lw=0.8))
        ax.text(xi - 0.21, (t.crds_dD + t.sat_dD) / 2, f"{t.sat_bias_at_abu:+.0f} ‰\nDOF {t.mean_dof:.1f}",
                fontsize=7.5, color="0.3", ha="right", va="center")
    ax.set_xticks(xm); ax.set_xticklabels(["Mar", "Apr", "May"]); ax.set_ylabel("δ²H of vapour (‰)")
    ax.set_xlim(-0.6, 2.4)
    ax.set_title("Satellite δ²H at ~825 hPa (site altitude) vs in-situ CRDS", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    letter(ax, "a")
    ax = axs[1]
    cands = []
    for rg, c in regions[1:]:
        cands.append((f"TROPESS {rg if rg != 'region' else 'regional (MAIN)'}", c, [tro_dA(rg, m)[1] for m in (3, 4, 5)], "D"))
    cands.append(("Abu vapour itself (no contrast)", "0.5", [tro("Abu (2°)", m).crds_dD for m in (3, 4, 5)], "s"))
    cands.append(("dry-day regression on HYSPLIT f", "tab:green", [float(REG["dAD"])] * 3, "^"))
    if CLO is not None:
        cands.append(("marine closure equation", "tab:cyan", list(CLO["dAD"].values), "v"))
    cands.append(("Ahmedabad surface vapour", "tab:red", [AHM.dD] * 3, "P"))
    cands.append(("Ahmedabad lifted to 2 km", "tab:pink", [AHM.dD + 8 * (-1.5 * 1.948)] * 3, "X"))
    for j, (lab, c, v, mk) in enumerate(cands):
        ax.plot(xm + (j - len(cands) / 2) * 0.06, v, mk, color=c, ms=7, mec="k", mew=0.5, label=lab)
    ax.plot(xm, [tro("Abu (2°)", m).crds_dD for m in (3, 4, 5)], "k*", ms=13, zorder=0)
    ax.set_xticks(xm); ax.set_xticklabels(["Mar", "Apr", "May"]); ax.set_ylabel("δ²H of advected vapour δ_A (‰)")
    ax.set_title("δ_A candidates (★ = Abu vapour). Heavier than ★ lowers T; lighter raises it", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False); letter(ax, "b")
    finish(fig, "S_mix3_advected_deltaA")
    
    # ======================================================================= S_tes: revised TES figure
    fh, fo = find("tropess_hdo_subset.npz"), find("tropess_o3_subset.npz")
    if fh and fo:
        H, O = np.load(fh), np.load(fo)
        box, years, R = (23.65, 25.65, 71.77, 73.77), [2021, 2022, 2023, 2024], 3.1152e-4
    
        def at825(d, var):
            p = d["pressure"]; i = np.nanargmin(np.abs(p - 825), axis=1); r = np.arange(len(p))
            v = d[var][r, i].astype(float); v[np.abs(p[r, i] - 825) > 30] = np.nan
            return v
    
        def may(d, v, yr, scale=1.0):
            m = ((d["lat"] > box[0]) & (d["lat"] < box[1]) & (d["lon"] > box[2]) & (d["lon"] < box[3])
                 & np.char.startswith(d["date"], f"{yr}-05") & np.isfinite(v))
            vals = np.array([np.nanmean(v[m & (d["date"] == day)]) for day in np.unique(d["date"][m])]) * scale
            n = len(vals)
            return np.nanmean(vals), (np.nanstd(vals, ddof=1) / np.sqrt(n) if n > 1 else np.nan), int(m.sum())
    
        xr_, q_, o3_ = at825(H, "x"), at825(H, "x_h2o"), at825(O, "x")
        res = {k: [] for k in ("dD", "H2O", "O3")}; nn = {"dD": [], "O3": []}
        for yr in years:
            m, se, n = may(H, (xr_ / R - 1) * 1000, yr); res["dD"].append((m, se)); nn["dD"].append(n)
            res["H2O"].append(may(H, q_ * 1000, yr)[:2])
            m, se, n = may(O, o3_, yr, 1e9); res["O3"].append((m, se)); nn["O3"].append(n)
        fig, ax = plt.subplots(3, 1, sharex=True, figsize=(6, 6.4))
        for i, (k, lab, mk, col) in enumerate([("dD", r"$\delta$D (‰)", "o", "green"),
                                               ("H2O", "H$_2$O (mmol mol$^{-1}$)", "^", "blue"),
                                               ("O3", "Ozone (ppbv)", "o", "red")]):
            y = [a for a, _ in res[k]]; e = [b for _, b in res[k]]
            ax[i].errorbar(years, y, yerr=e, fmt="none", ecolor="black", elinewidth=1, capsize=3, zorder=1)
            ax[i].scatter(years, y, marker=mk, color=col, s=80, edgecolors="black", linewidth=0.8, zorder=2)
            if k in nn:
                for x_, y_, n_ in zip(years, y, nn[k]):
                    ax[i].annotate(f"n={n_}", (x_, y_), xytext=(8, -4), textcoords="offset points", fontsize=8)
            ax[i].set_ylabel(lab, fontsize=11, fontweight="bold"); ax[i].grid(True, linestyle="--", alpha=0.3)
            ax[i].text(0.94, 0.86, "abc"[i], fontsize=13, fontweight="bold", transform=ax[i].transAxes)
        ax[-1].set_xlabel("Year (May)", fontsize=12, fontweight="bold"); ax[-1].set_xticks(years)
        plt.tight_layout(pad=0.8, h_pad=0.5)
        finish(fig, "S_tes_AIRS_May_2021_2024")
    else:
        print("! TES figure skipped: tropess_hdo_subset.npz and tropess_o3_subset.npz not found under", BASE_DIR)
    
    # ======================================================================= R_cg: reviewer reply – why not Craig–Gordon
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.3))
    ax = axs[0]; mo = 3
    s1, cg = diag("S1", mo), diag("CG", mo)
    xx = np.linspace(-45, 0, 10)
    ax.plot(xx, 8 * xx + 10, color="0.6", ls="--", lw=1, label="GMWL")
    for d_, c, lab in ((s1, "orange", "equilibrium E (slope-1, MAIN)"), (cg, "tab:red", "Craig–Gordon E")):
        ax.plot([d_.E_d18O, d_.T_d18O], [d_.E_dD, d_.T_dD], color=c, lw=1.2)
        ax.scatter(d_.E_d18O, d_.E_dD, s=80, color=c, ec="k", zorder=5, label=f"{lab}: d = {d_.E_dxs:+.0f} ‰")
    ax.scatter(s1.T_d18O, s1.T_dD, s=80, color="tab:blue", ec="k", zorder=5, label=f"T: d = {s1.T_dxs:+.0f} ‰")
    ax.scatter(s1.ET_d18O, s1.ET_dD, s=80, color="tab:green", ec="k", zorder=5, label=f"δ_ET: d = {s1.ET_dxs:+.0f} ‰")
    ax.set_xlim(-45, 0); ax.set_ylim(-160, 0); ax.set_xlabel("δ¹⁸O (‰)"); ax.set_ylabel("δ²H (‰)")
    ax.set_title("March: the CG evaporate lies far off the line through T and δ_ET", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right"); letter(ax, "a")
    ax = axs[1]; xm = np.arange(3); w = 0.26
    cgr = [diag("CG", m) for m in (3, 4, 5)]
    ax.bar(xm - w, [100 * r.f_from_d18O for r in cgr], w, color="tab:red", alpha=0.55, label="CG, from δ¹⁸O only")
    ax.bar(xm, [100 * r.f_from_d2H for r in cgr], w, color="tab:red", alpha=0.95, label="CG, from δ²H only")
    ax.bar(xm + w, [srow(MAIN, MN[m])["T % of recycled median"] for m in (3, 4, 5)], w, color="orange",
           label="slope-1 (MAIN)")
    ax.scatter(xm + w, list(PUB_REC.values()), marker="_", s=200, color="k", zorder=5, label=ORIG)
    ax.set_xticks(xm); ax.set_xticklabels(["Mar", "Apr", "May"]); ax.set_ylabel("T, % of recycled vapour"); ax.set_ylim(0, 100)
    ax.set_title("CG: δ¹⁸O and δ²H give different answers", fontsize=9); ax.legend(fontsize=7.5, loc="upper right"); letter(ax, "b")
    ax = axs[2]
    ax.plot(xm, [r.E_dxs for r in cgr], "o-", color="tab:red", label="E, Craig–Gordon")
    ax.plot(xm, [diag("S1", m).E_dxs for m in (3, 4, 5)], "o-", color="orange", label="E, equilibrium")
    ax.plot(xm, [diag("S1", m).T_dxs for m in (3, 4, 5)], "o-", color="tab:blue", label="T, source water")
    ax.plot(xm, [diag("S1", m).ET_dxs for m in (3, 4, 5)], "o-", color="tab:green", label="δ_ET (needed)")
    ax.axhline(0, color="k", lw=0.6); ax.set_yscale("symlog", linthresh=20)
    ax.set_xticks(xm); ax.set_xticklabels(["Mar", "Apr", "May"]); ax.set_ylabel("d-excess (‰)")
    ax.set_title("A mix of E and T cannot reach the negative d-excess of δ_ET\nwhen E has d ≈ +150 ‰", fontsize=9)
    ax.legend(fontsize=7.5); letter(ax, "c")
    finish(fig, "R_cg_why_not_craig_gordon")
    
    print(f"\nCG (supplement row) Mar–May: {srow(CG_CASE, 'Mar–May')['T % of recycled median']:.0f} % of recycled; "
          f"MAIN: {srow(MAIN, 'Mar–May')['T % of recycled median']:.0f} % – make the manuscript text match these numbers.")


# ==========================================================================================
#  RUN (same order as the notebook)
# ==========================================================================================
print("SAVE = %s%s" % (SAVE, ("  ->  " + OUT_ROOT) if SAVE else "  (figures are only shown)"))
for _label, _fn in (("1 ML / SHAP", block_ml), ("2 HYSPLIT", block_hysplit),
                    ("3 Section 3.1", block_section31), ("4 Source budget", block_sources),
                    ("5 Ozone / VPD", block_ozone), ("6 Mixing / CG / TES", block_mixing)):
    run_block(_label, _fn)

_man = pd.DataFrame(MANIFEST, columns=["folder", "file", "shows", "block", "old_name"])
print("\n" + "=" * 90)
print("%d figures%s" % (len(_man), (" written to " + OUT_ROOT) if SAVE else " shown (nothing written)"))
if len(_man):
    print(_man.sort_values(["folder", "block"])[["folder", "file"]].to_string(index=False))
if SAVE and len(_man):
    os.makedirs(OUT_ROOT, exist_ok=True)
    _man.sort_values(["folder", "block"]).to_csv(os.path.join(OUT_ROOT, "figure_manifest.csv"), index=False)
    print("manifest: figure_manifest.csv")
