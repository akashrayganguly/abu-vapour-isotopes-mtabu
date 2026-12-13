# Supplementary TES figure: May δD, H2O and O3 at ~825 hPa over Mt Abu, 2021–2024, with error bars.
# Revised version: ONE product for all years (TROPESS AIRS-Aqua L2 Standard HDO and O3, MUSES R1p11),
# 2°x2° box centred on Mt Abu, level nearest 825 hPa (within ±30 hPa) chosen by pressure,
# daily means -> May mean, error bars = ±1 SE of daily means.
# Set USE_ORIGINAL_2021 = True and BOX to the 1° box to reproduce the original submitted figure instead.
# Needs: tropess_hdo_subset.npz and tropess_o3_subset.npz (from extract_tropess_hdo_subset.py).
import os
import numpy as np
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
DATA_DIR = _os.path.join(BASE_DIR, "tropess")            # folder holding the two .npz files
OUT_PNG  = os.path.join(DATA_DIR, "TES_supplementary_errorbars.png")
BOX      = (23.65, 25.65, 71.77, 73.77)                     # 2°x2° centred on Gurushikhar (original: 23.75, 24.75, 72.50, 73.50)
R_STD    = 3.1152e-4                                        # 2 x VSMOW D/H (original code used 3.11e-4)
P_TARGET, P_TOL = 825.0, 30.0                              # hPa
USE_ORIGINAL_2021 = False
YEARS    = [2021, 2022, 2023, 2024]
ORIGINAL_2021 = {"dD": -95.112694, "H2O": 0.021600, "O3": 47.879627}   # cell 55 values, kept unchanged

H = np.load(os.path.join(DATA_DIR, "tropess_hdo_subset.npz"))
O = np.load(os.path.join(DATA_DIR, "tropess_o3_subset.npz"))

def level_values(d, var):
    """Value of var at the level nearest P_TARGET for each retrieval (NaN if no level within P_TOL)."""
    p = d["pressure"]; i = np.nanargmin(np.abs(p - P_TARGET), axis=1); r = np.arange(len(p))
    v = d[var][r, i].astype(float); v[np.abs(p[r, i] - P_TARGET) > P_TOL] = np.nan
    return v

def may_daily(d, var, year, scale=1.0):
    """Daily means of var at ~825 hPa inside BOX for May of `year`."""
    m = ((d["lat"] > BOX[0]) & (d["lat"] < BOX[1]) & (d["lon"] > BOX[2]) & (d["lon"] < BOX[3])
         & np.char.startswith(d["date"], f"{year}-05"))
    v = level_values(d, var)
    m &= np.isfinite(v)
    days = np.unique(d["date"][m])
    vals = np.array([np.nanmean(v[m & (d["date"] == day)]) for day in days]) * scale
    return vals[np.isfinite(vals)], int(m.sum())

def may_dof(d, year):
    m = ((d["lat"] > BOX[0]) & (d["lat"] < BOX[1]) & (d["lon"] > BOX[2]) & (d["lon"] < BOX[3])
         & np.char.startswith(d["date"], f"{year}-05"))
    return float(np.nanmean(d["signal_dof"][m])) if m.any() else np.nan

def stats(vals):
    n = len(vals)
    return (np.nanmean(vals) if n else np.nan,
            np.nanstd(vals, ddof=1) / np.sqrt(n) if n > 1 else np.nan, n)

rows = []
for yr in YEARS:
    ratio, n_hdo = may_daily(H, "x", yr)             # HDO/H2O ratio at ~825 hPa
    h2o, _       = may_daily(H, "x_h2o", yr)          # H2O mixing ratio
    o3, n_o3     = may_daily(O, "x", yr, 1e9)         # O3 (ppbv) at ~825 hPa
    dD = (ratio / R_STD - 1) * 1000
    r = dict(year=yr)
    for k, v in [("dD", dD), ("H2O", h2o), ("O3", o3)]:
        r[k], r[k + "_se"], r[k + "_ndays"] = stats(v)
    r["n_hdo_retrievals"], r["n_o3_retrievals"] = n_hdo, n_o3
    r["dof_hdo"], r["dof_o3"] = may_dof(H, yr), may_dof(O, yr)
    if yr == 2021 and USE_ORIGINAL_2021:               # original submitted 2021 values, no error bar
        r["AIRS_only_dD"], r["AIRS_only_O3"] = r["dD"], r["O3"]
        for k in ["dD", "H2O", "O3"]:
            r[k], r[k + "_se"] = ORIGINAL_2021[k], np.nan
    rows.append(r)

print(f"{'year':>5} {'dD':>8} {'±SE':>6} {'days':>5} {'H2O':>9} {'±SE':>8} {'O3':>7} {'±SE':>5} {'days':>5} {'n_O3':>5}")
for r in rows:
    print(f"{r['year']:>5} {r['dD']:8.2f} {r['dD_se']:6.2f} {r['dD_ndays']:5d} {r['H2O']:9.6f} {r['H2O_se']:8.6f} "
          f"{r['O3']:7.2f} {r['O3_se']:5.2f} {r['O3_ndays']:5d} {r['n_o3_retrievals']:5d}")
print("mean DOF per year  HDO:", [round(r["dof_hdo"], 2) for r in rows], " O3:", [round(r["dof_o3"], 2) for r in rows])

# ---- plot (same layout and style as the original cell 56) ----
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(6, 6))
ylab = [r"$\delta$D (‰)", "Vapor mixing ratio", "Ozone (ppbv)"]
keys, markers, colors = ["dD", "H2O", "O3"], ["o", "^", "o"], ["green", "blue", "red"]
for i, k in enumerate(keys):
    y  = np.array([r[k] for r in rows]); se = np.array([r[k + "_se"] for r in rows])
    ax[i].errorbar(YEARS, y, yerr=se, fmt="none", ecolor="black", elinewidth=1, capsize=3, zorder=1)
    ax[i].scatter(YEARS, y, marker=markers[i], color=colors[i], s=80, edgecolors="black", linewidth=0.8, zorder=2)
    if k in ("dD", "O3"):
        nkey = "n_hdo_retrievals" if k == "dD" else "n_o3_retrievals"
        for x_, y_, r in zip(YEARS, y, rows):
            ax[i].annotate(f"n={r[nkey]}", (x_, y_), xytext=(8, -4), textcoords="offset points", fontsize=8)
    ax[i].set_ylabel(ylab[i], fontsize=12, fontweight="bold")
    ax[i].tick_params(axis="both", which="major", labelsize=11, length=4, width=1, pad=3)
    ax[i].text(0.94, 0.86, "abc"[i], fontsize=13, fontweight="bold", transform=ax[i].transAxes,
               bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax[i].grid(True, linestyle="--", alpha=0.3)
ax[-1].set_xlabel("Year", fontsize=13, fontweight="bold")
ax[-1].set_xticks(YEARS)
plt.tight_layout(pad=0.8, h_pad=0.5)
plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
plt.show()
print("saved", OUT_PNG)
