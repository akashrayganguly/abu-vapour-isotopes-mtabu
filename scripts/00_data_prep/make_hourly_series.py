"""
Hourly means of the CRDS isotope record (data/Vapor_ABU_2023.xlsx -> data/Vapor_ABU_2023_hourly.csv).

Same aggregation as the analysis scripts (abu_ml_comprehensive_v6.build_merged):
missing rain flags set to 0, incomplete 15-min rows dropped, then hourly means
labelled by the start of the hour (local time, IST). No humidity cut is applied
here; the analyses keep hours with PPM.1 > 5000 ppmv.
"""
import os
import pandas as pd

# --- paths -----------------------------------------------------------------
# Inputs are read from, and outputs written to, the repository's data/ folder.
# To use another folder, set the environment variable ABU_DATA_DIR.
def _abu_data_dir():
    if os.environ.get("ABU_DATA_DIR"):
        return os.environ["ABU_DATA_DIR"]
    d = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    for _ in range(6):
        if os.path.isfile(os.path.join(d, ".abu_repo_root")):
            return os.path.join(d, "data")
        d = os.path.dirname(d)
    raise FileNotFoundError("Repository root not found: set ABU_DATA_DIR to the data folder.")
BASE_DIR = _abu_data_dir()

crds = pd.read_excel(os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx"))
crds["RAIN"] = crds["RAIN"].fillna(0)
crds = crds.dropna()
h = crds.resample("h", on="Date").agg(["mean", "count"])
out = h.xs("mean", axis=1, level=1).copy()
out.insert(0, "n_15min", h[("Corr_18O", "count")])
out = out[out["n_15min"] > 0]
out.index.name = "time_IST"
path = os.path.join(BASE_DIR, "Vapor_ABU_2023_hourly.csv")
out.round(4).to_csv(path)
print("wrote", path, len(out), "hours")
