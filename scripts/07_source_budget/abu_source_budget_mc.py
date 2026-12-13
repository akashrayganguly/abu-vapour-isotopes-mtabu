# %% [markdown]
# # Mt Abu (Gurushikhar), Mar–May 2023: ocean-advected vs recycled vs transpired vapour, with uncertainty
#
# One self-contained script: run `python abu_source_budget_mc.py` (or %run in Jupyter).
# Output goes to data/source_budget_revision/. Needs numpy, pandas, matplotlib (openpyxl for the Excel file).
#
# What it does
#   1. Combines the HYSPLIT v2 ocean share (f_A, q-weighted, bootstrap CI) with the slope-1 isotope
#      mixing model (advected-vapour correction, TROPESS-anchored δ_A) in ONE Monte Carlo, so the two are
#      propagated jointly (f_A enters the isotope correction AND the final scaling in the same draw).
#   2. Tests a NON-STEADY-STATE transpiration term (sensitivity row; main = steady state) (reviewers R1-6 / R2-3): the daytime flux-weighted δ of
#      transpiration is allowed to differ from source water by the leaf-water "isostorage" build-up
#      (Farquhar & Cernusak 2005). Also reports a bounding table for fixed offsets of 0 to −4 ‰.
#   3. Adds MODEL-CHOICE uncertainty: δ_A box (4 options), f_A definition (q-weighted / simple mean) and
#      kinetic slope (0.88–1.0) are drawn per Monte Carlo draw. Craig–Gordon is NOT mixed in: it cannot
#      reproduce the observed negative d-excess (see abu_mixing_cg_mc_v2.py, Craig-Gordon test), so it stays a supplement row.
#   4. Reports, per month and Mar–May: ocean-advected, land-recycled, transpired and evaporated shares of
#      total vapour, and the transpired share of the recycled vapour, as median [2.5–97.5 %].
#   5. Variance attribution: how much the 95 % interval narrows when each input group is frozen.
#
# Inputs are hard-coded below with their provenance (all from the runs of the scripts in this repository):
#   * vapour daytime means, % extrapolated ppm, n hours : mixing_model_results.xlsx, sheet SI_monthly_daytime_vapour (06_mixing_model/abu_mixing_cg_mc_v2.py)
#   * lake-level T (ERA5 900/850 hPa interpolated to 1200 m) : same file, sheet lake_met
#   * f_A (ocean share, q-weighted, σ = CI width/3.92), q at Abu, n days : sheet f_A_main / Abu_HYSPLIT_ocean_land_v2.xlsx
#   * f_A simple means : Abu_HYSPLIT_ocean_land_v2.xlsx, periods_(i)_simple
#   * TROPESS (box − Abu) δD at ~825 hPa with SE, and all-hours CRDS anchor : sheet delta_A_TROPESS (TROPESS run of abu_mixing_cg_mc_v2.py)
#   * groundwater and Nakki lake means : manuscript Fig. S10
# If you re-run the mixing script and these change, edit the INPUTS block only.

# %% ------------------------------------------------------------------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
OUT_DIR = os.path.join(BASE_DIR, "source_budget_revision")
os.makedirs(OUT_DIR, exist_ok=True)

N_MC = 20000
SEED = 7
MONTHS = {3: "Mar", 4: "Apr", 5: "May"}

# ---------------- INPUTS (provenance above) ----------------
OBS = pd.DataFrame({            # daytime (06–18 h) monthly means, full calendar months
    "d18O":   [-9.154, -9.475, -11.073],
    "dD":     [-84.251, -81.744, -74.713],
    "n_hours": [366, 272, 361],
    "pct_extrap": [18.4, 14.1, 20.0],
}, index=[3, 4, 5])
ALLH = pd.DataFrame({           # all-hours monthly means (anchor for δ_A)
    "d18O": [-9.313, -9.590, -11.149], "dD": [-85.846, -83.047, -75.258], "dxs": [-11.344, -6.329, 13.936]}, index=[3, 4, 5])
T_LAKE = pd.Series([293.07, 296.44, 298.17], index=[3, 4, 5])           # K
FA_Q = pd.DataFrame({"f": [0.290, 0.231, 0.256], "sd": [0.0446, 0.0426, 0.0352],
                     "q_abu": [5.056, 5.286, 7.902], "n_days": [30, 30, 31]}, index=[3, 4, 5])
FA_SIMPLE = pd.Series([0.264, 0.197, 0.226], index=[3, 4, 5])           # simple means of daily fractions
FA_SIMPLE_SD = FA_Q["sd"]                                               # same σ assumed

# TROPESS AIRS L2, ~825 hPa: (box − Abu 2°) δD difference and its SE from daily means, per month (Mar, Apr, May)
# Source: mixing_model_results.xlsx, sheet delta_A_TROPESS (TROPESS run of abu_mixing_cg_mc_v2.py)
TRO = {   # box: ([diff Mar, Apr, May], [SE Mar, Apr, May])
    "Upwind sector (main)": ([-5.241, -11.421, 0.435], [6.037, 7.645, 7.654]),
    "W/NW land":            ([-4.080, -4.560, -3.647], [6.353, 8.293, 7.895]),
    "Arabia/Iran land":     ([-8.190, -23.785, -11.002], [6.362, 7.569, 7.975]),
}
TRO_BIAS_SD_D = 10.0       # 1σ ‰ δD for a retrieval bias that is not uniform between Abu and the box
DXS_ALT = 10.0             # δ18O_A uses d-excess ~ U(Abu monthly d-excess, 10)

GW = (-5.20, -35.30)       # groundwater, 3 hand pumps pooled, March 2023
LAKE = (-3.62, -28.75)     # Nakki lake, early June 2023
SRC_SD_18O, SRC_SD_D_RES = 0.5, 2.0
APR_W = (0.25, 0.75)       # April source = w·GW + (1−w)·lake
ROOTZONE = (0.0, 0.0)      # MAIN: no root-zone enrichment (original-submission framing)
ROOTZONE_SUPP = (0.0, 2.0) # supplement / response letter: root-zone (soil) enrichment Δ18O ‰ ~ U, along slope 5
ROOTZONE_SLOPE = 5.0

CRDS_PREC = (0.05, 0.5)    # Padhya et al. (random)
CRDS_SYS = (0.25, 1.0)     # systematic bound, ×(1 + extrapolated share)
T_ERR_K = 1.5
KIN_SLOPE = (0.88, 1.0)    # Merlivat (1978) CkD/Ck18 = 0.88 … 1.0 as in the original submission

# ---- Non-steady-state (NSS) transpiration: daytime isostorage build-up (Farquhar & Cernusak 2005) ----
# δT_day − δsource = −Δ(W·ΔL)/T_day : leaf water stored per ground area × change in its enrichment over the
# daytime window, divided by daytime transpiration. Ranges are ASSUMPTIONS for a dry-season semi-evergreen /
# deciduous hill forest; state them as such in the SI.
NSS = dict(LAI=(1.0, 3.0),              # m² leaf / m² ground, pre-monsoon
           W_leaf=(5.0, 15.0),          # mol H2O per m² leaf
           dDL18=(-1.0, 8.0),           # dusk − dawn bulk leaf-water δ18O enrichment, ‰
           T_day_mm=(1.0, 3.0),         # daytime transpiration, mm (= kg m⁻²)
           slope_DL=(2.5, 4.0))         # δD/δ18O slope of leaf-water enrichment

ORIG_SUB = {"T % of recycled": {3: 38, 4: 30, 5: 41, "Mar–May": 36.5},
             "T % of total": {3: 29, 4: 24, 5: 32, "Mar–May": 28.3}}

# %% ------------------------------------------------------------------------------------------------
def alpha_lv(T, iso):
    """Horita & Wesolowski (1994) liquid/vapour α (>1); T in K."""
    T = np.asarray(T, float)
    if iso == "18O":
        l = -7.685 + 6.7123e3 / T - 1.6664e6 / T**2 + 0.35041e9 / T**3
    else:
        l = 1158.8 * T**3 / 1e9 - 1620.1 * T**2 / 1e6 + 794.84 * T / 1e3 - 161.04 + 2.9992e9 / T**3
    return np.exp(l / 1000.0)

def eq_vapour(dL, T, iso):
    return (dL + 1000.0) / alpha_lv(T, iso) - 1000.0

def slope1_fT(E18, ED, T18, TD, P18, PD, k):
    """Kinetic line of slope k through P meets the equilibrium-vapour line E–T; f_T = (x* − xE)/(xT − xE)."""
    m = (TD - ED) / (T18 - E18)
    c = ED - m * E18
    xs = ((PD - k * P18) - c) / (m - k)
    return (xs - E18) / (T18 - E18)

def nss_offset(rng, n):
    u = lambda a: rng.uniform(*NSS[a], n)
    W = u("LAI") * u("W_leaf")                       # mol m⁻² ground
    Tday = u("T_day_mm") * 1000 / 18.015             # mol m⁻² ground
    d18 = -W * u("dDL18") / Tday
    return d18, u("slope_DL") * d18

# %% ------------------------------------------------------------------------------------------------
GROUPS = ["vapour (CRDS)", "source water", "temperature (ε)",
          "f_A (HYSPLIT)", "δ_A (TROPESS)", "model choice"]

def run(n=N_MC, seed=SEED, freeze=(), nss="off", nss_fixed=0.0, model_choice=True, dA_box=None, rootzone=None):
    """One joint Monte Carlo. freeze = groups held at central values. nss: 'draw' | 'off' | 'fixed'."""
    rng = np.random.default_rng(seed)
    z = lambda: rng.standard_normal(n)
    fz = lambda g: g in freeze
    # shared draws
    sys18, sysD = (np.zeros(n), np.zeros(n)) if fz("vapour (CRDS)") else (CRDS_SYS[0] * z(), CRDS_SYS[1] * z())
    gw18d, gwDr, lk18d, lkDr = (SRC_SD_18O * z(), SRC_SD_D_RES * z(), SRC_SD_18O * z(), SRC_SD_D_RES * z())
    aprw = rng.uniform(*APR_W, n)
    if fz("source water"):
        gw18d = gwDr = lk18d = lkDr = np.zeros(n); aprw = np.full(n, 0.5)
    RZ = rootzone or ROOTZONE
    rz = np.full(n, np.mean(RZ)) if fz("root-zone enrichment") else rng.uniform(*RZ, n)
    if nss == "off":
        n18 = nD = np.zeros(n)
    elif nss == "fixed":
        n18 = np.full(n, nss_fixed); nD = 3.25 * n18
    else:
        n18, nD = nss_offset(rng, n)
        if fz("non-steady-state T"):
            n18, nD = np.full(n, np.median(n18)), np.full(n, np.median(nD))
    bias = np.zeros(n) if fz("δ_A (TROPESS)") else TRO_BIAS_SD_D * z()
    udx = np.full(n, 0.5) if fz("δ_A (TROPESS)") else rng.uniform(0, 1, n)
    # model choice (per draw)
    boxes = list(TRO) + ["δ_A = Abu vapour"]
    if dA_box is not None:
        box_i = np.full(n, boxes.index(dA_box))
    elif model_choice and not fz("model choice"):
        box_i = rng.integers(0, len(boxes), n)
    else:
        box_i = np.zeros(n, int)
    fa_simple = (rng.uniform(0, 1, n) < 0.5) if (model_choice and not fz("model choice")) else np.zeros(n, bool)
    kslope = np.full(n, 1.0) if not (model_choice and not fz("model choice")) else rng.uniform(*KIN_SLOPE, n)

    gw18, gwD = GW[0] + gw18d, GW[1] + 8 * gw18d + gwDr
    lk18, lkD = LAKE[0] + lk18d, LAKE[1] + 8 * lk18d + lkDr
    out = {}
    for m in MONTHS:
        o = OBS.loc[m]
        infl = 1 + o.pct_extrap / 100
        e_r18 = 0 if fz("vapour (CRDS)") else CRDS_PREC[0] / np.sqrt(o.n_hours) * z()
        e_rD = 0 if fz("vapour (CRDS)") else CRDS_PREC[1] / np.sqrt(o.n_hours) * z()
        P18 = o.d18O + e_r18 + sys18 * infl
        PD = o.dD + e_rD + sysD * infl
        s18, sD = {3: (gw18, gwD), 5: (lk18, lkD),
                   4: (aprw * gw18 + (1 - aprw) * lk18, aprw * gwD + (1 - aprw) * lkD)}[m]
        T18 = s18 + rz + n18
        TD = sD + ROOTZONE_SLOPE * rz + nD
        # f_A
        fa_c = np.where(fa_simple, FA_SIMPLE[m], FA_Q.loc[m, "f"])
        fA = fa_c if fz("f_A (HYSPLIT)") else np.clip(fa_c + FA_Q.loc[m, "sd"] * z(), 0.0, 0.9)
        # δ_A: CRDS all-hours + satellite (box − Abu) ± SE ± non-uniform bias; 'Abu vapour' option: difference 0
        a = ALLH.loc[m]
        diffs = np.array([TRO[b][0][m - 3] for b in boxes[:-1]] + [0.0])
        ses = np.array([TRO[b][1][m - 3] for b in boxes[:-1]] + [0.0])
        e_se = 0 if fz("δ_A (TROPESS)") else z()
        dAD = a.dD + diffs[box_i] + ses[box_i] * e_se + bias
        lo, hi = sorted((a.dxs, DXS_ALT))
        dA18 = (dAD - (lo + (hi - lo) * udx)) / 8.0
        ET18 = (P18 - fA * dA18) / (1 - fA)
        ETD = (PD - fA * dAD) / (1 - fA)
        Ta = T_LAKE[m] + (0 if fz("temperature (ε)") else T_ERR_K * z())
        E18, ED = eq_vapour(s18, Ta, "18O"), eq_vapour(sD, Ta, "D")
        fT = slope1_fT(E18, ED, T18, TD, ET18, ETD, kslope)
        out[m] = dict(fA=fA, fT_rec=fT, n18=n18)
    # amount-weighted Mar–May
    w = FA_Q.q_abu * FA_Q.n_days
    num_T = sum(w[m] * (1 - out[m]["fA"]) * out[m]["fT_rec"] for m in MONTHS)
    den_R = sum(w[m] * (1 - out[m]["fA"]) for m in MONTHS)
    out["MAM"] = dict(fA=sum(w[m] * out[m]["fA"] for m in MONTHS) / w.sum(), fT_rec=num_T / den_R, n18=n18)
    for k, r in out.items():
        r["ocean"] = r["fA"]
        r["recycled"] = 1 - r["fA"]
        r["transpired"] = r["fT_rec"] * (1 - r["fA"])
        r["evaporated"] = (1 - r["fT_rec"]) * (1 - r["fA"])
    return out

def q(x):
    x = 100 * np.asarray(x)
    return np.nanmedian(x), np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)

def table(res, label):
    rows = []
    for k in [3, 4, 5, "MAM"]:
        r = res[k]
        name = "Mar–May" if k == "MAM" else MONTHS[k]
        row = {"case": label, "period": name}
        for key, lab in [("ocean", "Ocean-advected % of total"), ("recycled", "Land-recycled % of total"),
                         ("transpired", "Transpired % of total"), ("evaporated", "Evaporated % of total"),
                         ("fT_rec", "Transpired % of recycled")]:
            md, lo, hi = q(r[key])
            row[f"{lab} median"], row[f"{lab} 2.5%"], row[f"{lab} 97.5%"] = md, lo, hi
        row["% draws f_T outside 0–1"] = 100 * np.mean((r["fT_rec"] < 0) | (r["fT_rec"] > 1))
        rows.append(row)
    return rows

def fmt(df, lab):
    return df.apply(lambda r: f"{r[lab + ' median']:.0f} [{r[lab + ' 2.5%']:.0f}–{r[lab + ' 97.5%']:.0f}]", axis=1)

# %% ------------------------------------------------------------------------------------------------
# A. Main result + reference cases
CASES = [
    ("MAIN: joint MC, steady-state transpiration, model choice mixed", dict()),
    ("With non-steady-state term drawn (sensitivity)", dict(nss="draw")),
    ("SUPPLEMENT: root-zone enrichment 0–2 ‰ added", dict(rootzone=ROOTZONE_SUPP)),
    ("Main without model-choice mixing (upwind-sector δ_A, q-weighted f_A, slope 1)", dict(model_choice=False)),
] + [(f"δ_A box fixed: {b}", dict(dA_box=b)) for b in ["W/NW land", "Arabia/Iran land", "δ_A = Abu vapour"]]
rows = []
RES = {}
for lab, kw in CASES:
    RES[lab] = run(**kw)
    rows += table(RES[lab], lab)
SUMMARY = pd.DataFrame(rows)
MAIN = SUMMARY[SUMMARY.case == CASES[0][0]].set_index("period")

print("\n=== MAIN (median [95 % interval], % of TOTAL vapour unless stated) ===")
show = pd.DataFrame({
    "Ocean-advected": fmt(MAIN, "Ocean-advected % of total"),
    "Land-recycled": fmt(MAIN, "Land-recycled % of total"),
    "  of which transpired": fmt(MAIN, "Transpired % of total"),
    "  of which evaporated": fmt(MAIN, "Evaporated % of total"),
    "Transpired % of recycled": fmt(MAIN, "Transpired % of recycled"),
})
show["Original submission T % recycled / total"] = [f"{ORIG_SUB['T % of recycled'][k]} / {ORIG_SUB['T % of total'][k]}"
                                          for k in [3, 4, 5, "Mar–May"]]
print(show.to_string())
print("\nMar–May, other cases (T % of recycled | T % of total):")
for lab, _ in CASES[1:]:
    r = SUMMARY[(SUMMARY.case == lab) & (SUMMARY.period == "Mar–May")].iloc[0]
    print(f"  {lab:80s} {r['Transpired % of recycled median']:5.1f} [{r['Transpired % of recycled 2.5%']:.0f}–"
          f"{r['Transpired % of recycled 97.5%']:.0f}] | {r['Transpired % of total median']:5.1f} "
          f"[{r['Transpired % of total 2.5%']:.0f}–{r['Transpired % of total 97.5%']:.0f}]")

n18 = RES[CASES[1][0]]["MAM"]["n18"]
print("\nNon-steady-state offset drawn for daytime transpiration, δ18O ‰ (median [2.5–97.5 %]): "
      f"{np.median(n18):.2f} [{np.percentile(n18, 2.5):.2f}, {np.percentile(n18, 97.5):.2f}]")

# %% ------------------------------------------------------------------------------------------------
# B. Steady-state bounding table: fixed NSS offsets (δ18O; δD = 3.25×), everything else drawn
BOUND = []
for off in [1.0, 0.0, -1.0, -2.0, -3.0, -4.0]:
    r = run(nss="fixed", nss_fixed=off)
    for k in [3, 4, 5, "MAM"]:
        a, b = q(r[k]["fT_rec"]), q(r[k]["transpired"])
        BOUND.append({"Δ18O_T − source (‰)": off, "period": "Mar–May" if k == "MAM" else MONTHS[k],
                      "T % of recycled": f"{a[0]:.1f} [{a[1]:.0f}–{a[2]:.0f}]",
                      "T % of total": f"{b[0]:.1f} [{b[1]:.0f}–{b[2]:.0f}]", "T_rec_median": a[0]})
BOUND = pd.DataFrame(BOUND)
print("\n=== Steady-state bound (Mar–May): transpired vapour offset from source water ===")
mb = BOUND[BOUND.period == "Mar–May"]
print(mb[["Δ18O_T − source (‰)", "T % of recycled", "T % of total"]].to_string(index=False))
slope = np.polyfit(mb["Δ18O_T − source (‰)"], mb["T_rec_median"], 1)[0]
print(f"Sensitivity: about {slope:.1f} percentage points of T/recycled per ‰ of δ18O offset.")

# %% ------------------------------------------------------------------------------------------------
# C. Variance attribution: shrinkage of the 95 % interval of Mar–May transpired % of total when a group is frozen
base = RES[CASES[0][0]]["MAM"]["transpired"]
w0 = np.subtract(*np.percentile(100 * base, [97.5, 2.5]))
ATTR = []
for g in GROUPS:
    r = run(freeze=(g,))["MAM"]["transpired"]
    w1 = np.subtract(*np.percentile(100 * r, [97.5, 2.5]))
    ATTR.append({"input group frozen": g, "95 % width (pp)": w1, "width reduction (pp)": w0 - w1,
                 "share of variance removed (%)": 100 * (1 - np.var(r) / np.var(base))})
ATTR = pd.DataFrame(ATTR).sort_values("share of variance removed (%)", ascending=False)
print(f"\n=== What drives the uncertainty (Mar–May transpired % of total; full 95 % width {w0:.1f} pp) ===")
print(ATTR.round(1).to_string(index=False))

# %% ------------------------------------------------------------------------------------------------
# D. Figure: stacked shares with 95 % intervals
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
per = ["Mar", "Apr", "May", "Mar–May"]
oc = MAIN.loc[per, "Ocean-advected % of total median"].values
tr = MAIN.loc[per, "Transpired % of total median"].values
ev = 100 - oc - tr
x = np.arange(len(per))
ax[0].bar(x, tr, color="#2e7d32", label="Transpired")
ax[0].bar(x, ev, bottom=tr, color="#a1887f", label="Evaporated (land)")
ax[0].bar(x, oc, bottom=tr + ev, color="#1565c0", label="Ocean-advected")
ax[0].errorbar(x, tr, yerr=[tr - MAIN.loc[per, "Transpired % of total 2.5%"],
                            MAIN.loc[per, "Transpired % of total 97.5%"] - tr], fmt="none", ecolor="k", capsize=4)
ax[0].errorbar(x, tr + ev, yerr=[MAIN.loc[per, "Ocean-advected % of total median"] - MAIN.loc[per, "Ocean-advected % of total 2.5%"],
                                 MAIN.loc[per, "Ocean-advected % of total 97.5%"] - MAIN.loc[per, "Ocean-advected % of total median"]],
               fmt="none", ecolor="k", capsize=4)
ax[0].set_xticks(x, per); ax[0].set_ylabel("% of vapour at Mt Abu"); ax[0].set_ylim(0, 100)
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, frameon=False); ax[0].set_title("a  Source shares (median, 95 % interval)", loc="left")
ax[1].plot(mb["Δ18O_T − source (‰)"], mb["T_rec_median"], "o-k")
lohi = np.array([[float(s.split("[")[1].split("–")[0]), float(s.split("–")[1].rstrip("]"))] for s in mb["T % of recycled"]])
ax[1].fill_between(mb["Δ18O_T − source (‰)"], lohi[:, 0], lohi[:, 1], color="0.85")
ax[1].axvline(0, color="0.5", ls=":")
ax[1].set_xlabel("δ18O of daytime transpiration − source water (‰)"); ax[1].set_ylabel("Transpired % of recycled (Mar–May)")
ax[1].set_title("b  Relaxing isotopic steady state", loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "Fig_source_budget.png"), dpi=300)
plt.show()

# %% ------------------------------------------------------------------------------------------------
# E. Save
ASSUMP = pd.DataFrame([
    ("Monte Carlo", f"N = {N_MC}, seed {SEED}; f_A drawn once per month and used in BOTH the isotope correction and the scaling"),
    ("f_A", "HYSPLIT v2 ocean share, q-weighted, normal σ = CI width/3.92, clipped 0–0.9; model choice: q-weighted or simple mean (50/50)"),
    ("δ_A", "δD = CRDS all-hours monthly mean + TROPESS (box − Abu 2°) ± SE ± 10 ‰; box drawn among upwind sector, W/NW land, Arabia/Iran, 'equal to Abu vapour'; d-excess U(Abu month, 10)"),
    ("Evaporation end-member", "vapour in equilibrium with source water at ERA5 lake-level T ± 1.5 K (Horita & Wesolowski 1994)"),
    ("Kinetic line", "slope U(0.88, 1.0) under model choice (Merlivat 1978); 1.0 otherwise"),
    ("Transpiration end-member", "source water (GW Mar, lake May, April mix w~U(0.25,0.75)) ± 0.5 ‰, + non-steady-state offset; root-zone U(0,2) ‰ along slope 5 only in the supplement row"),
    ("Non-steady-state offset", f"−LAI·W_leaf·Δ(ΔL)/T_day; ranges {NSS}"),
    ("CRDS", "random 0.05/0.5 ‰ /√n (Padhya et al.); systematic 0.25/1.0 ‰ per draw × (1 + extrapolated share)"),
    ("Craig–Gordon", "not used: cannot reproduce observed negative d-excess (see abu_mixing_cg_mc_v2.py); supplement only"),
    ("Mar–May aggregate", "weights q_Abu × n_days; transpired % of recycled weighted by recycled amount"),
], columns=["item", "value"])
xl = os.path.join(OUT_DIR, "source_budget_results.xlsx")
with pd.ExcelWriter(xl) as w:
    SUMMARY.to_excel(w, sheet_name="summary_all_cases", index=False)
    show.to_excel(w, sheet_name="MAIN_formatted")
    BOUND.drop(columns="T_rec_median").to_excel(w, sheet_name="steady_state_bound", index=False)
    ATTR.to_excel(w, sheet_name="variance_attribution", index=False)
    ASSUMP.to_excel(w, sheet_name="assumptions", index=False)
print("\nSaved:", xl, "and Fig_source_budget.png in", OUT_DIR)
