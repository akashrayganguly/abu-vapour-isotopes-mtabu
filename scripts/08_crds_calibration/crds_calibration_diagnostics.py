# -*- coding: utf-8 -*-
"""
CRDS calibration and data-completeness diagnostics for the Mt Abu (Gurushikhar)
vapour isotope paper, Mar-May 2023. Answers R1-8 and R2-12 (data side).

Input: data/Vapor_ABU_2023.xlsx (15-min file with columns
Date, PPM, 18O, dD, PPM.1, Corr_18O, Corr_dD, D-excess, RAIN).
Outputs (written to data/crds_calibration/):
  CRDS_calibration_diagnostics.xlsx  - all tables for the SI / response letter
  Fig_CRDS_calibration_diagnostics.png
"""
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
DATA_PATH = _os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(BASE_DIR, "crds_calibration")
os.makedirs(OUT_DIR, exist_ok=True)
START, END = "2023-03-01", "2023-06-01"          # study window (END exclusive)
DAY_H = (6, 18)                                    # daytime hours used in the paper
CAL_PPM = (10000, 30000)                           # humidity range spanned by standards
MIN_PPM = 5000                                     # analysis cut-off used in the notebook

# Laboratory standards (Padhya et al., Table 1)
STD = pd.DataFrame({"std": ["IWIN-4", "IWIN-1", "IWIN-2"],
                    "d18O": [-2.21, -6.54, -11.01],
                    "dD": [-17.25, -39.75, -73.96]})

# Humidity-binned calibration (Padhya et al., Table S1):
# lo, hi, slope18, icpt18, slopeD, icptD
TABLE_S1 = [(5000, 8000, 1.12, 0.37, 1.11, 5.96), (8000, 10000, 1.11, 0.97, 1.09, 3.86),
            (10000, 13000, 1.14, 1.00, 1.08, 1.77), (13000, 17000, 1.06, 2.26, 1.09, -2.55),
            (17000, 20000, 1.05, 2.91, 1.06, -5.65), (20000, 23000, 1.05, 3.92, 1.04, -7.59),
            (23000, 25000, 1.04, 4.78, 1.03, -8.82), (25000, 28000, 1.04, 5.55, 1.02, -10.01),
            (28000, 30000, 1.04, 6.46, 1.02, -11.15), (30000, 32000, 1.03, 6.82, 1.02, -12.04),
            (32000, 35000, 1.01, 7.57, 1.02, -12.94)]

# ---------------------------------------------------------------- load
raw = pd.read_excel(DATA_PATH)
raw["Date"] = pd.to_datetime(raw["Date"])
raw = raw.sort_values("Date")
d = raw[(raw.Date >= START) & (raw.Date < END)].dropna(subset=["Corr_18O", "Corr_dD", "PPM.1"]).copy()
d["ppm"] = d["PPM.1"]
d["month"] = d.Date.dt.month_name().str[:3]
d["day"] = d.Date.dt.hour.between(DAY_H[0], DAY_H[1])
d["in_cal_ppm"] = d.ppm.between(*CAL_PPM)

# ---------------------------------------------------------------- 1. completeness
hours = pd.date_range(START, END, freq="h", inclusive="left")
h = d.set_index("Date")[["Corr_18O", "Corr_dD", "ppm"]].resample("h").mean().reindex(hours)
h_ok = h[h.ppm > MIN_PPM]
comp = []
for m, g in h.groupby(h.index.month):
    ok = g[g.ppm > MIN_PPM]
    dg = g[(g.index.hour >= DAY_H[0]) & (g.index.hour <= DAY_H[1])]
    dok = dg[dg.ppm > MIN_PPM]
    comp.append({"month": pd.Timestamp(2023, m, 1).strftime("%b"),
                 "hours_in_month": len(g), "valid_hours": len(ok),
                 "pct_valid_all": round(100 * len(ok) / len(g), 1),
                 "daytime_hours": len(dg), "valid_daytime_hours": len(dok),
                 "pct_valid_daytime": round(100 * len(dok) / len(dg), 1),
                 "days_with_any_data": ok.index.normalize().nunique()})
comp = pd.DataFrame(comp)

# gaps longer than 45 min between valid 15-min records
g = d.Date.diff()
gaps = pd.DataFrame({"gap_start": (d.Date - g)[g > pd.Timedelta("45min")],
                     "gap_end": d.Date[g > pd.Timedelta("45min")],
                     "hours": (g[g > pd.Timedelta("45min")].dt.total_seconds() / 3600).round(1)})
gaps["cause (fill from lab log)"] = ""

# ---------------------------------------------------------------- 2. humidity range
edges = [0, 5000, 10000, 30000, 35000, 40000, np.inf]
lab = ["<5k", "5-10k (below standards)", "10-30k (bracketed)", "30-35k (above standards)",
       "35-40k (no Table S1 bin)", ">40k"]
d["ppm_class"] = pd.cut(d.ppm, edges, labels=lab, right=False)
ppm_tab = (d.groupby(["month", "ppm_class"], observed=False).size().unstack(fill_value=0))
ppm_tab = ppm_tab.loc[["Mar", "Apr", "May"]]
ppm_pct = (100 * ppm_tab.div(ppm_tab.sum(axis=1), axis=0)).round(1)
ppm_pct.loc["Mar-May"] = (100 * ppm_tab.sum() / ppm_tab.values.sum()).round(1)

# ---------------------------------------------------------------- 3. isotopic range vs standards
dd = d[d.ppm > MIN_PPM]
iso = pd.DataFrame({
    "quantity": ["d18O min", "d18O max", "dD min", "dD max",
                 "% d18O below most depleted std (-11.01)", "% d18O above most enriched std (-2.21)",
                 "% dD below most depleted std (-73.96)", "% dD above most enriched std (-17.25)",
                 "hourly d18O min", "hourly d18O max", "hourly dD min", "hourly dD max"],
    "value": [dd.Corr_18O.min(), dd.Corr_18O.max(), dd.Corr_dD.min(), dd.Corr_dD.max(),
              100 * (dd.Corr_18O < STD.d18O.min()).mean(), 100 * (dd.Corr_18O > STD.d18O.max()).mean(),
              100 * (dd.Corr_dD < STD.dD.min()).mean(), 100 * (dd.Corr_dD > STD.dD.max()).mean(),
              h_ok.Corr_18O.min(), h_ok.Corr_18O.max(), h_ok.Corr_dD.min(), h_ok.Corr_dD.max()]})
iso["value"] = iso.value.round(2)

# ---------------------------------------------------------------- 4. was Table S1 applied?
d["p18"], d["pD"] = np.nan, np.nan
for lo, hi, a, b, c, e in TABLE_S1:
    k = (d.ppm >= lo) & (d.ppm < hi)
    d.loc[k, "p18"] = a * d.loc[k, "18O"] + b
    d.loc[k, "pD"] = c * d.loc[k, "dD"] + e
r18, rD = d.Corr_18O - d.p18, d.Corr_dD - d.pD
repro = pd.DataFrame({
    "check": ["records compared", "median diff d18O", "SD diff d18O", "% |diff d18O| > 0.05",
              "median diff dD", "SD diff dD", "% |diff dD| > 0.5",
              "records > 35k ppm (no Table S1 bin)"],
    "value": [r18.notna().sum(), r18.median(), r18.std(), 100 * (r18.abs() > 0.05).mean(),
              rD.median(), rD.std(), 100 * (rD.abs() > 0.5).mean(), (d.ppm >= 35000).sum()]})
repro["value"] = repro.value.astype(float).round(3)

# size of the applied correction, weekly
d["corr18"] = d.Corr_18O - d["18O"]
d["corrD"] = d.Corr_dD - d["dD"]
weekly = d.set_index("Date")[["corr18", "corrD", "ppm"]].resample("W").mean().round(2)

# ---------------------------------------------------------------- 5. sensitivity of monthly means
def means(x, tag):
    x = x.copy()
    x["dxs"] = x.Corr_dD - 8 * x.Corr_18O
    out = x.groupby("month")[["Corr_18O", "Corr_dD", "dxs"]].mean().loc[["Mar", "Apr", "May"]]
    out.loc["Mar-May"] = x[["Corr_18O", "Corr_dD", "dxs"]].mean()
    out.columns = [f"{c}_{tag}" for c in out.columns]
    return out

base = dd
sens = pd.concat([
    means(base, "all"),
    means(base[base.in_cal_ppm], "10to30k_only"),
    means(base[base.day], "day_all"),
    means(base[base.day & base.in_cal_ppm], "day_10to30k_only"),
], axis=1).round(2)
for t in ["", "day_"]:
    a, b = ("all", "10to30k_only") if t == "" else ("day_all", "day_10to30k_only")
    for v in ["Corr_18O", "Corr_dD", "dxs"]:
        sens[f"diff_{v}_{t}excl_extrap"] = (sens[f"{v}_{b}"] - sens[f"{v}_{a}"]).round(2)

# ---------------------------------------------------------------- write
xl = os.path.join(OUT_DIR, "CRDS_calibration_diagnostics.xlsx")
with pd.ExcelWriter(xl) as w:
    comp.to_excel(w, sheet_name="1_completeness", index=False)
    gaps.to_excel(w, sheet_name="1b_gaps", index=False)
    ppm_tab.to_excel(w, sheet_name="2_ppm_counts")
    ppm_pct.to_excel(w, sheet_name="2b_ppm_percent")
    iso.to_excel(w, sheet_name="3_isotope_range", index=False)
    STD.to_excel(w, sheet_name="3b_standards", index=False)
    repro.to_excel(w, sheet_name="4_tableS1_check", index=False)
    weekly.to_excel(w, sheet_name="4b_weekly_correction")
    sens.to_excel(w, sheet_name="5_sensitivity_means")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].hist(d.ppm, bins=80, color="0.5")
for v in CAL_PPM:
    ax[0].axvline(v, color="k", ls="--", lw=1)
ax[0].set_xlabel("Cavity H$_2$O (ppmv)"); ax[0].set_ylabel("15-min records")
ax[0].set_title("a) Humidity vs calibrated range")
ax[1].scatter(dd.Corr_18O, dd.Corr_dD, s=2, c="0.6", label="Vapour, Mar-May 2023")
ax[1].scatter(STD.d18O, STD.dD, s=60, c="k", marker="s", label="IWIN standards")
ax[1].set_xlabel("δ$^{18}$O (‰)"); ax[1].set_ylabel("δ$^{2}$H (‰)"); ax[1].legend(frameon=False)
ax[1].set_title("b) Isotopic range vs standards")
ax[2].scatter(d.ppm, d.corr18, s=2, c="0.6")
ax[2].set_xlabel("Cavity H$_2$O (ppmv)"); ax[2].set_ylabel("Applied correction, δ$^{18}$O (‰)")
ax[2].set_title("c) Applied correction vs humidity")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "Fig_CRDS_calibration_diagnostics.png"), dpi=300)

print(comp.to_string(index=False)); print(ppm_pct.to_string()); print(iso.to_string(index=False))
print(repro.to_string(index=False)); print(sens.filter(like="diff").to_string())
print("Saved:", xl)
