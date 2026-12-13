"""
Download the ERA5 inputs that are not stored in the repository.

Needs a Copernicus Climate Data Store account and the cdsapi package with a
~/.cdsapirc file (https://cds.climate.copernicus.eu/how-to-api).

    python data/download/download_era5.py p900    # ERA5 900 hPa, 2023, 2x2 points around Mt Abu -> data/900_950hPa/
    python data/download/download_era5.py sst     # ERA5 single levels (sst, t2m, d2m, u10, v10), 6-hourly 2023 -> data/sst_abu.nc
    python data/download/download_era5.py met     # optional: raw ERA5 files behind data/Press_2023_/Met_abu_.csv

The Mt Abu box (N 24.77, W 72.65, S 24.52, E 72.90) is the 2 x 2 ERA5 grid used
throughout the analysis; values are averaged over the four points.
The level-height download (geopotential, Mar-May 2023) is done by
scripts/03_altitude_instability/era5_level_heights_MAM2023.py.
"""
import os
import sys
import cdsapi

DATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABU_AREA = [24.77, 72.65, 24.52, 72.90]          # N, W, S, E
SST_AREA = [32.0, 35.0, -5.0, 80.0]              # Arabian Sea and surroundings (as sst_abu.nc)
DAYS = ["%02d" % d for d in range(1, 32)]
HOURS = ["%02d:00" % h for h in range(24)]
MONTHS = ["%02d" % m for m in range(1, 13)]

PL_VARS = ["ozone_mass_mixing_ratio", "relative_humidity", "specific_cloud_liquid_water_content",
           "specific_rain_water_content", "temperature", "v_component_of_wind", "vorticity",
           "divergence", "potential_vorticity", "specific_cloud_ice_water_content",
           "specific_humidity", "specific_snow_water_content", "u_component_of_wind",
           "vertical_velocity"]
SL_MET_VARS = ["boundary_layer_height", "convective_available_potential_energy", "evaporation",
               "skin_temperature", "surface_latent_heat_flux", "surface_sensible_heat_flux",
               "top_net_thermal_radiation", "total_precipitation"]


def get(c, dataset, req, target):
    if os.path.exists(target):
        print("exists:", target)
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    req = dict(product_type=["reanalysis"], data_format="netcdf", download_format="unarchived", **req)
    print("requesting", target)
    c.retrieve(dataset, req, target)


def p900(c):
    for m in MONTHS:
        get(c, "reanalysis-era5-pressure-levels",
            dict(variable=PL_VARS, pressure_level=["900"], year=["2023"], month=[m], day=DAYS,
                 time=HOURS, area=ABU_AREA),
            os.path.join(DATA, "900_950hPa", "era5_900hPa_2023%s.nc" % m))


def sst(c):
    get(c, "reanalysis-era5-single-levels",
        dict(variable=["sea_surface_temperature", "2m_temperature", "2m_dewpoint_temperature",
                       "10m_u_component_of_wind", "10m_v_component_of_wind"],
             year=["2023"], month=MONTHS, day=DAYS, time=["00:00", "06:00", "12:00", "18:00"],
             area=SST_AREA),
        os.path.join(DATA, "sst_abu.nc"))


def met(c):
    for m in MONTHS:
        get(c, "reanalysis-era5-pressure-levels",
            dict(variable=PL_VARS, pressure_level=["300", "500", "700", "850", "1000"], year=["2023"],
                 month=[m], day=DAYS, time=HOURS, area=ABU_AREA),
            os.path.join(DATA, "era5_raw", "Press_2023_", "era5_pl_2023%s.nc" % m))
    get(c, "reanalysis-era5-single-levels",
        dict(variable=SL_MET_VARS, year=["2023"], month=MONTHS, day=DAYS, time=HOURS, area=ABU_AREA),
        os.path.join(DATA, "era5_raw", "Single_2023_", "era5_sl_2023.nc"))


if __name__ == "__main__":
    what = sys.argv[1:] or ["p900", "sst"]
    client = cdsapi.Client()
    for w in what:
        {"p900": p900, "sst": sst, "met": met}[w](client)
