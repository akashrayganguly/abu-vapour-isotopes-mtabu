# Data

All scripts read their inputs from this folder and write their outputs into sub-folders of it. The layout below is what the scripts expect. Files marked **in repo** are tracked by git. The others are too large for GitHub (100 MB per-file limit; files over 50 MB trigger warnings) or are third-party products: they are in the archive deposit (see the manuscript's Data Availability statement) or can be downloaded with the instructions here. `SHA256SUMS.txt` lists checksums so a downloaded copy can be verified.

| Path in `data/` | Size | Status | What it is | Used by |
|---|---|---|---|---|
| `Vapor_ABU_2023.xlsx` | 2.8 MB | **in repo** | CRDS (Picarro L2140-i) vapour isotope record at Gurushikhar, Mt Abu (24.65° N, 72.77° E, 1722 m a.s.l.), 15-min, 14 Jul 2022 – 29 Dec 2023, local time (IST). Columns: `Date`, `PPM` (H₂O, ppmv, raw), `18O`, `dD` (raw, ‰), `PPM.1` (H₂O used for the humidity cut), `Corr_18O`, `Corr_dD` (calibrated, ‰ VSMOW), `D-excess`, `RAIN` (rain flag) | all steps |
| `Vapor_ABU_2023_hourly.csv` | 0.6 MB | **in repo** | Hourly means of the record above (with the number of 15-min values per hour), written by `scripts/00_data_prep/make_hourly_series.py` | reference |
| `Press_2023_/Met_abu_.csv` | 6.8 MB | **in repo** | ERA5 hourly, 2023, mean of the 4 grid points N 24.77 / S 24.52 / W 72.65 / E 72.90, UTC. Single levels (blh, cape, e, skt, slhf, sshf, ttr, tp) and pressure levels 300/500/700/850/1000 hPa (d, o3, pv, r, ciwc, clwc, q, crwc, cswc, t, u, v, w, vo). Built from the raw ERA5 files in `ABU_vapor_2023.ipynb` (cells reading `Single_2023_` and `Press_2023_`) | steps 1, 3–6 |
| `900_950hPa/*.nc` | small (2 × 2 points) | **in repo** if copied in, otherwise download | ERA5 hourly 900 hPa, same 4 points and variables as above, 2023 | steps 1, 3, 4, 6 |
| `traj/traj/tdump*` | ~20 kB per trajectory | **in repo** if copied in | HYSPLIT 120-h backward trajectories, GDAS1 (1°, 3-hourly), one per day 1 Mar – 31 May 2023 (91 trajectories), arriving 12 UTC at 24.66° N, 72.78° E, 2000 m (Section 2.2.5); hourly endpoints with pressure, θ, T, rainfall, mixing depth, RH, terrain height, solar flux | steps 2, 5, 6, figures |
| `levels_vs_terrain.csv`, `box_terrain_stats.csv`, `box_hypsometry.csv` | < 10 kB | **in repo** | Google Earth Engine exports (Copernicus GLO-30 DEM and ERA5 orography) from `scripts/03_altitude_instability/gee_terrain_vs_pressure_levels.js` | step 3, figures |
| `dmc_dmpt.csv` | 74 kB | not tracked until redistribution is confirmed | Surface vapour and rain isotope data for Ahmedabad, Hyderabad and Roorkee (third-party compilation; only Ahmedabad, March–May, is used as a bound on the advected vapour δ_A) | step 6 |
| `sst_abu.nc` | 319 MB | **archive deposit** or download | ERA5 single levels, 6-hourly 2023, 5° S–32° N, 35–80° E: sst, t2m, d2m, u10, v10 | step 6 |
| `tropess_hdo_MarMay2023_subset.npz` | 76 MB | **archive deposit** or rebuild | TROPESS AIRS-Aqua L2 HDO (TRPSDL2HDOAIRSFS, MUSES R1p11), Mar–May 2023, 5–35° N, 40–80° E | steps 5 (optional), 6 |
| `tropess/tropess_hdo_subset.npz`, `tropess/tropess_o3_subset.npz` | 141 MB (HDO) | **archive deposit** or rebuild | HDO and O₃ subsets for Mar–May 2023 and May 2021–2024, written by `extract_tropess_hdo_subset.py` | step 6 (either HDO file works), TES figure (Fig. S19) |
| `DEM_zoom.tif` | – | optional | DEM of the Mt Abu area for the map panel of the terrain figure; the panel is skipped without it | step 3 |

Raw files used only by the original-submission notebooks (not needed for the revision steps): the raw ERA5 files behind `Met_abu_.csv` (`Single_2023_/`, `Press_2023_/*.nc`; download with `download/download_era5.py met`), IMD gridded rainfall (`Rain_imd/Rain`, from the India Meteorological Department, https://www.imdpune.gov.in), and the Gurushikhar rain-gauge file `Gurushikar_rain_23.xlsx`.

## Getting the inputs that are not in the repository

### ERA5 (Copernicus Climate Change Service)

Hersbach et al. (2020), ERA5 hourly data on single levels / on pressure levels, Copernicus Climate Change Service Climate Data Store, doi:10.24381/cds.adbb2d47 and doi:10.24381/cds.bd0915c6. Needs a free CDS account and `~/.cdsapirc`.

```bat
python data\download\download_era5.py p900     :: data\900_950hPa\era5_900hPa_2023MM.nc
python data\download\download_era5.py sst      :: data\sst_abu.nc
```

The level-height check (geopotential at 1000/900/850/825 hPa, Mar–May 2023) is downloaded by `scripts/03_altitude_instability/era5_level_heights_MAM2023.py`.

### HYSPLIT trajectories

NOAA ARL HYSPLIT (Stein et al., 2015) with GDAS1 meteorology (https://www.ready.noaa.gov/archives.php). Settings: backward, 120 h, model vertical velocity, start 24.66° N 72.78° E, 2000 m (as in Section 2.2.5 of the manuscript), 12 UTC each day from 1 March to 31 May 2023, hourly output, with the optional meteorological output (pressure, θ, air temperature, rainfall, mixing depth, RH, terrain height, solar flux) switched on. Put the `tdump*` files in `traj/traj/`.

### TROPESS (NASA GES DISC)

TROPESS AIRS-Aqua L2 deuterated water vapour, forward stream, standard product V1 (short name TRPSDL2HDOAIRSFS), and the matching TROPESS AIRS-Aqua L2 ozone product, from https://disc.gsfc.nasa.gov (Earthdata login). Download the daily files for March–May 2023 and May 2021, 2022 and 2024 into `tropess_raw/HDO/` and `tropess_raw/O3/`, then run

```bat
python scripts\06_mixing_model\extract_tropess_hdo_subset.py
```

### Copernicus DEM

Copernicus GLO-30 DEM, accessed in Google Earth Engine (`COPERNICUS/DEM/GLO30`) by `gee_terrain_vs_pressure_levels.js`; its CSV exports are included.

## Outputs written here by the scripts (not tracked)

`ml_blocked_v3/`, `ml_comprehensive_v4/`, `ml_checks_v5/`, `traj/traj_analysis_v2/`, `manuscript_figures/`, `ozone_confounding/`, `section31_mechanisms/`, `mixing_model_revision/`, `source_budget_revision/`, `crds_calibration/`, `final_figures_revision_<date>/`, `final_figures_missing/`.
