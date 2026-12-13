# Extracts the TROPESS subsets used by the mixing model and the TES supplementary figure.
# Needs only numpy + netCDF4. Writes two files to data/tropess/:
#   tropess_hdo_subset.npz : AIRS L2 HDO, Mar-May 2023 (wide upwind box, for delta_A)
#                            + May 2021-2024 (for the TES supplementary figure)
#   tropess_o3_subset.npz  : AIRS L2 O3, Mar-May 2023 + May 2021-2024 (Abu region)
import os, re, glob
import numpy as np
from netCDF4 import Dataset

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
HDO_SRC = os.path.join(BASE_DIR, "tropess_raw", "HDO")   # TROPESS AIRS-Aqua L2 HDO files (*_HDO_*.nc)
O3_SRC  = os.path.join(BASE_DIR, "tropess_raw", "O3")    # TROPESS AIRS-Aqua L2 O3 files (*_O3_*.nc)
OUT_DIR = os.path.join(BASE_DIR, "tropess")
os.makedirs(OUT_DIR, exist_ok=True)
MONTHS  = ("202303", "202304", "202305", "202105", "202205", "202405")
BOX_HDO = dict(lat=(5.0, 35.0), lon=(40.0, 80.0))    # Arabian Sea + NW India + Arabia/Iran (all HYSPLIT paths)
BOX_O3  = dict(lat=(20.0, 29.0), lon=(68.0, 78.0))   # Abu region, wide enough to test box size

# variable name -> (group or None); missing ones are skipped
VARS = {"year_fraction": None, "pressure": None, "altitude": None, "x": None, "x_h2o": None,
        "xa": "observation_ops", "averaging_kernel": "observation_ops", "signal_dof": "observation_ops",
        "observation_error": "observation_ops", "observation_error_h2o": "observation_ops",
        "land_flag": "geophysical", "day_night_flag": "geophysical", "surface_temperature": "geophysical",
        "average_cloud_eod": "geophysical", "cloud_top_pressure": "geophysical"}

def extract(src, tag, box, out):
    files = sorted(f for f in glob.glob(os.path.join(src, f"*_{tag}_*.nc"))
                   if re.search(r"_(\d{8})_", os.path.basename(f)).group(1)[:6] in MONTHS)
    print(tag, len(files), "files")
    keep = {"date": [], "lat": [], "lon": []}
    for i, f in enumerate(files):
        with Dataset(f) as d:
            ff = lambda a: np.ma.filled(np.ma.asarray(a[:]).astype("f8"), np.nan)   # ints -> float, mask -> NaN
            lat, lon = ff(d["latitude"]), ff(d["longitude"])
            m = (lat >= box["lat"][0]) & (lat <= box["lat"][1]) & (lon >= box["lon"][0]) & (lon <= box["lon"][1])
            if not m.any():
                continue
            keep["date"] += [d.RangeBeginningDate] * int(m.sum())
            keep["lat"].append(lat[m]); keep["lon"].append(lon[m])
            for v, grp in VARS.items():
                if grp and grp not in d.groups:
                    continue
                src_ = d.groups[grp] if grp else d
                if v not in src_.variables:
                    continue
                a = ff(src_[v])[m]
                if v == "observation_error":
                    a = np.diagonal(a, axis1=1, axis2=2)          # keep the diagonal only
                keep.setdefault(v, []).append(a)
        if i % 20 == 0:
            print(" ", i, os.path.basename(f), int(m.sum()))
    cat = {k: (np.array(v, dtype="U10") if k == "date" else np.concatenate(v)) for k, v in keep.items()}
    np.savez_compressed(out, **cat, info=np.array(
        f"TROPESS AIRS-Aqua L2 {tag} Forward Stream subset; box {box}; months {MONTHS}; "
        "HDO: x = bias-corrected HDO/H2O ratio, dD = (x/3.1152e-4 - 1)*1000; observation_error = diagonal"))
    print(tag, "targets:", len(cat["lat"]), "->", out, round(os.path.getsize(out) / 1e6, 1), "MB")

extract(HDO_SRC, "HDO", BOX_HDO, os.path.join(OUT_DIR, "tropess_hdo_subset.npz"))
extract(O3_SRC,  "O3",  BOX_O3,  os.path.join(OUT_DIR, "tropess_o3_subset.npz"))
