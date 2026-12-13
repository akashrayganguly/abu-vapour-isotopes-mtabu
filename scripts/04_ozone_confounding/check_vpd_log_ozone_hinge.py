#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shape check: does a log-VPD form, or a threshold (hinge) form for ozone,
reveal a relation that the linear tests miss?  Mar-May 2023.

  ln(VPD)        : r(isotope, ln VPD) with no controls and | ozone + day of year
  hinge(O3 > 50) : max(o3_900 - 50, 0), i.e. ozone excess above 50 ppbv;
                   r(isotope, hinge) with no controls, | T + q + DOY,
                   | linear o3_900 (does the bend add anything?), | o3_900 + T + q + DOY

p values use the effective sample size from the lag-1 autocorrelation of the
residuals (Bretherton et al. 1999), as in abu_ozone_confounding.py.
Reads the 0_data_daily/daytime/hourly.csv files that script wrote.

Run:  python check_vpd_log_ozone_hinge.py
Output: 6_shape_check_logvpd_hinge.csv in DATA_DIR, and printed table.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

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
THRESHOLD = 50.0
ISOS = ["d18O", "dD", "dxs"]
TESTS = [("vpd",   []),
         ("lnvpd", []),
         ("lnvpd", ["o3_900", "doy"]),
         ("hinge", []),
         ("hinge", ["t", "q", "doy"]),
         ("hinge", ["o3_900"]),
         ("hinge", ["o3_900", "t", "q", "doy"])]


def resid(y, Z):
    if Z.shape[1] == 0:
        return y - y.mean()
    Z = np.column_stack([np.ones(len(y)), (Z - Z.mean(0)) / Z.std(0)])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def lag1(x, t, step):
    ok = (t.diff() == step).to_numpy()[1:]
    return float(np.corrcoef(x[:-1][ok], x[1:][ok])[0, 1]) if ok.sum() >= 5 else 0.0


def pcorr(d, x, y, ctrl, step):
    s = d[["time", x, y] + ctrl].dropna().reset_index(drop=True)
    Z = s[ctrl].to_numpy(float) if ctrl else np.empty((len(s), 0))
    rx, ry = resid(s[x].to_numpy(float), Z), resid(s[y].to_numpy(float), Z)
    r = float(np.corrcoef(rx, ry)[0, 1])
    rho = max(lag1(rx, s["time"], step) * lag1(ry, s["time"], step), 0.0)
    neff = min(len(s), len(s) * (1 - rho) / (1 + rho))
    dof = max(neff - 2 - len(ctrl), 1.0)
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / max(1 - r * r, 1e-12)), dof)
    return r, p, neff, len(s)


def main():
    rows = []
    for res in ["hourly", "daily", "daytime"]:
        path = os.path.join(DATA_DIR, f"0_data_{res}.csv")
        if not os.path.exists(path):
            print("missing", path); continue
        d = pd.read_csv(path, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
        d["lnvpd"] = np.log(d["vpd"].clip(lower=0.01))
        d["hinge"] = (d["o3_900"] - THRESHOLD).clip(lower=0)
        step = pd.Timedelta("1h") if res == "hourly" else pd.Timedelta("1D")
        n_above = int((d["o3_900"] > THRESHOLD).sum())
        for iso in ISOS:
            for x, ctrl in TESTS:
                r, p, neff, n = pcorr(d, x, iso, ctrl, step)
                rows.append(dict(data=res, isotope=iso, x=x, controls="+".join(ctrl) or "none",
                                 r=r, p_neff=p, n_eff=neff, n=n, n_above_threshold=n_above))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(os.path.join(DATA_DIR, "6_shape_check_logvpd_hinge.csv"), index=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
