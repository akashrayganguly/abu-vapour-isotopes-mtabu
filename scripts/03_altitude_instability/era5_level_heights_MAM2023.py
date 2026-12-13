"""
era5_level_heights_MAM2023.py
Downloads ERA5 geopotential at 1000/900/850/825 hPa for March-May 2023 over the
analysis box (the same 4 ERA5 points used in the analysis) and prints the mean +/- SD
geopotential height of each level, for LEVELS in
regen_altitude_instab_figures.py and the GEE script.

Needs a CDS account with ~/.cdsapirc set up (see data/README.md)
and: pip install cdsapi xarray netCDF4
Download: 4 levels x 4 times/day x 92 days, tiny area -> a few MB.
"""
import os
import cdsapi
import xarray as xr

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
OUT_NC   = os.path.join(BASE_DIR, "era5_z_levels_MAM2023.nc")
HOURLY   = False      # True = all 24 h (bigger, slower); False = 00/06/12/18 UTC

if not os.path.exists(OUT_NC):
    cdsapi.Client().retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": ["reanalysis"],
            "variable": ["geopotential"],
            "pressure_level": ["825", "850", "900", "1000"],
            "year": ["2023"],
            "month": ["03", "04", "05"],
            "day": ["%02d" % d for d in range(1, 32)],
            "time": (["%02d:00" % h for h in range(24)] if HOURLY
                     else ["00:00", "06:00", "12:00", "18:00"]),
            "area": [24.77, 72.65, 24.52, 72.90],    # N, W, S, E (the 4 analysis points)
            "grid": [0.25, 0.25],
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        OUT_NC,
    )

ds = xr.open_dataset(OUT_NC)
tdim = "valid_time" if "valid_time" in ds.dims else "time"
ldim = "pressure_level" if "pressure_level" in ds.dims else "level"
h = ds["z"] / 9.80665                                   # m a.s.l.
box = h.mean(dim=["latitude", "longitude"])             # 4-point mean, as in the notebooks

print("Grid points used:", ds.latitude.values, ds.longitude.values)
print("\nGeopotential height, March-May 2023 (m a.s.l.), 4-point mean")
print("%-9s %8s %6s %8s %8s" % ("level", "mean", "SD", "min", "max"))
LEVELS = {}
for p in sorted(box[ldim].values, reverse=True):
    s = box.sel({ldim: p})
    print("%-9s %8.0f %6.0f %8.0f %8.0f" % ("%d hPa" % p, s.mean(), s.std(), s.min(), s.max()))
    LEVELS["%d hPa" % p] = int(round(float(s.mean())))
for m, name in zip([3, 4, 5], ["Mar", "Apr", "May"]):
    sm = box.sel({tdim: box[tdim].dt.month == m}).mean(tdim)
    print(name, {"%d hPa" % p: int(round(float(sm.sel({ldim: p})))) for p in sm[ldim].values})

print("\nValues for LEVELS in regen_altitude_instab_figures.py:")
print("LEVELS =", dict(sorted(LEVELS.items(), key=lambda kv: -int(kv[0].split()[0]))))
print("\nValues for the GEE script:")
print("var LEVELS = [" + ", ".join("{name: '%s', z: %d}" % (k, v) for k, v in
      sorted(LEVELS.items(), key=lambda kv: -int(kv[0].split()[0]))) + "];")
