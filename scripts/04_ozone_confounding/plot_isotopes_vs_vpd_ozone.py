#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supplementary scatter figure: isotopes vs VPD (top row) and vs ozone
(bottom row), Mar-May 2023, coloured by day of year.

Reads the 0_data_*.csv files written by abu_ozone_confounding.py (no
re-analysis). Each panel shows Pearson r, its p value from the effective
sample size (Bretherton et al. 1999, lag-1 autocorrelation), and the partial
r after controlling for T 850 + q 850 + day of year.

Run:  python plot_isotopes_vs_vpd_ozone.py            (daily means)
      python plot_isotopes_vs_vpd_ozone.py daytime    (09-17 LST means)
      python plot_isotopes_vs_vpd_ozone.py hourly
Output: fig_isotopes_vs_vpd_ozone_<data>.png/.pdf in the same folder.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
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
DATA_DIR = _os.path.join(BASE_DIR, "ozone_confounding")   # written by abu_ozone_confounding.py
DATA     = "daily"            # daily | daytime | hourly (in Jupyter: edit here)
CONTROLS = ["t", "q", "doy"]          # for the partial r shown in each panel
ISO = [("d18O", "δ¹⁸O (‰)"), ("dD", "δ²H (‰)"), ("dxs", "d-excess (‰)")]
XV = [("vpd", "VPD at 850 hPa (kPa)"), ("o3_900", "O₃ at 900 hPa (ppbv)")]


def resid(y, Z):
    if Z.shape[1] == 0:
        return y - y.mean()
    Z = np.column_stack([np.ones(len(y)), (Z - Z.mean(0)) / Z.std(0)])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def lag1(x, t, step):
    ok = (t.diff() == step).to_numpy()[1:]
    return float(np.corrcoef(x[:-1][ok], x[1:][ok])[0, 1]) if ok.sum() >= 5 else 0.0


def corr(d, x, y, ctrl, step):
    s = d[["time", x, y] + ctrl].dropna().reset_index(drop=True)
    Z = s[ctrl].to_numpy(float) if ctrl else np.empty((len(s), 0))
    rx, ry = resid(s[x].to_numpy(float), Z), resid(s[y].to_numpy(float), Z)
    r = float(np.corrcoef(rx, ry)[0, 1])
    rho = max(lag1(rx, s["time"], step) * lag1(ry, s["time"], step), 0.0)
    neff = min(len(s), len(s) * (1 - rho) / (1 + rho))
    dof = max(neff - 2 - len(ctrl), 1.0)
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / max(1 - r * r, 1e-12)), dof)
    return r, p, neff


def fmt_p(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2f}"


def main():
    args = [a for a in sys.argv[1:] if a in ("daily", "daytime", "hourly")]
    data = args[0] if args else DATA        # Jupyter's own "-f kernel.json" is ignored
    path = os.path.join(DATA_DIR, f"0_data_{data}.csv")
    if not os.path.exists(path):                       # e.g. run inside Jupyter
        path = os.path.join(os.getcwd(), f"0_data_{data}.csv")
    d = pd.read_csv(path, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    step = pd.Timedelta("1h") if data == "hourly" else pd.Timedelta("1D")
    title = {"daily": "daily means", "daytime": "daytime (09–17 LST) means",
             "hourly": "hourly values"}.get(data, data)

    fig, ax = plt.subplots(2, 3, figsize=(13, 8), sharex="row", layout="constrained")
    for i, (xv, xl) in enumerate(XV):
        for j, (yv, yl) in enumerate(ISO):
            a = ax[i, j]
            sc = a.scatter(d[xv], d[yv], c=d["doy"], cmap="viridis", s=14 if data == "hourly" else 28,
                           alpha=0.5 if data == "hourly" else 0.85, edgecolor="none")
            s = d[[xv, yv]].dropna()
            b = np.polyfit(s[xv], s[yv], 1)
            xx = np.linspace(s[xv].min(), s[xv].max(), 50)
            r0, p0, n0 = corr(d, xv, yv, [], step)
            r1, p1, _ = corr(d, xv, yv, CONTROLS, step)
            a.plot(xx, np.polyval(b, xx), color="k", lw=1.2, ls="-" if p0 < 0.05 else "--")
            if xv.startswith("o3"):
                a.axvline(50, color="0.5", lw=0.8, ls=":")
            a.text(0.03, 0.97, f"r = {r0:+.2f} ({fmt_p(p0)}, n_eff≈{n0:.0f})\n"
                               f"partial r | T, q, DOY = {r1:+.2f} ({fmt_p(p1)})",
                   transform=a.transAxes, va="top", fontsize=8,
                   bbox=dict(fc="white", ec="0.8", alpha=0.85, pad=2))
            a.set_xlabel(xl)
            a.set_ylabel(yl)
            a.grid(alpha=0.25)
            a.text(-0.02, 1.03, "abcdef"[i * 3 + j], transform=a.transAxes, fontweight="bold")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6)
    cb.set_label("day of year (2023)")
    fig.suptitle(f"Isotopes vs VPD and ozone, Mar–May 2023, {title}. Solid line: p < 0.05 "
                 "(effective sample size); dashed: not significant", fontsize=10)
    out = os.path.join(os.path.dirname(path), f"fig_isotopes_vs_vpd_ozone_{data}")
    fig.savefig(out + ".png", dpi=250, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print("saved", out + ".png / .pdf")


if __name__ == "__main__":
    main()
