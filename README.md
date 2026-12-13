# Water vapour isotopes at Mt Abu (Gurushikhar), March–May 2023: analysis code and data

This repository holds the data and code behind the revised manuscript on near-surface water vapour isotopes (δ¹⁸O, δ²H, d-excess) measured at Gurushikhar, Mt Abu, India, submitted to *Frontiers in Water*. With it, the analysis can be rerun from the isotope record and the public reanalysis and satellite products, and every figure and table of the revised manuscript and supplement can be redrawn.

## Repository layout

```
.
├── README.md                  this file
├── LICENSE                    MIT licence (code)
├── DATA_LICENSE.md            CC BY 4.0 (isotope data and derived tables)
├── requirements.txt           pip dependencies
├── environment.yml            conda environment (recommended on Windows; cartopy)
├── run_all.py                 runs every analysis step in order
├── .abu_repo_root             marker file the scripts use to find data/
├── data/                      inputs, and the working folder all scripts write to
│   ├── README.md              what each input is, where it comes from, size, how to get it
│   ├── SHA256SUMS.txt         checksums of the data files
│   └── download/              download script for the ERA5 inputs
├── scripts/
│   ├── 00_data_prep/          hourly means of the isotope record
│   ├── 01_ml_shap/            LightGBM + SHAP: predictor selection, blocked validation, threshold grid, SHAP uncertainty
│   ├── 02_hysplit_sources/    HYSPLIT ocean/land moisture attribution and clustering
│   ├── 03_altitude_instability/  corrected conditional instability; ERA5 levels vs terrain
│   ├── 04_ozone_confounding/  ozone–VPD partial correlations
│   ├── 05_section31_mechanisms/  episode-by-episode hypothesis tests (Section 3.1)
│   ├── 06_mixing_model/       isotope mixing model, Craig–Gordon test, TROPESS δ_A, Monte Carlo
│   ├── 07_source_budget/      combined ocean / evaporation / transpiration budget
│   ├── 08_crds_calibration/   CRDS calibration and data-completeness diagnostics
│   └── 09_final_figures/      redraws and saves every final figure
├── notebooks/original_submission/  the two notebooks of the original submission (archived; image outputs removed)
└── results_reference/         reference outputs from the authors' runs, for checking a rerun
```

## Quick start

```bat
conda env create -f environment.yml
conda activate abu-isotopes
python run_all.py --list        :: shows which steps have all their inputs
python run_all.py               :: runs every step that is ready
```

Each script also runs on its own, e.g. `python scripts\08_crds_calibration\crds_calibration_diagnostics.py`, or with `%run` in Jupyter. All paths are relative: the scripts locate `data/` through the `.abu_repo_root` marker. To keep data elsewhere, set the environment variable `ABU_DATA_DIR` (Windows: `set ABU_DATA_DIR=D:\abu_data`).

`data/` is both the input folder and the working folder. Every step writes its outputs into a sub-folder of `data/` (e.g. `data/ml_comprehensive_v4/`, `data/traj/traj_analysis_v2/`, `data/mixing_model_revision/`). Later steps read those outputs, so the order in `run_all.py` matters. The outputs are not tracked by git.

The inputs in the repository are enough to run the calibration diagnostics and the source budget. The other steps also need the larger public inputs described in [data/README.md](data/README.md) (ERA5, HYSPLIT trajectories, TROPESS). These are either in the archive deposit cited in the Data Availability statement or can be downloaded with the scripts provided.

## Order of the analysis and what each step produces

| Step | Script(s) | Main inputs | Writes to `data/` | Approx. run time |
|---|---|---|---|---|
| 0 Hourly series | `00_data_prep/make_hourly_series.py` | Vapor_ABU_2023.xlsx | `Vapor_ABU_2023_hourly.csv` (included) | seconds |
| 1 ML / SHAP | `01_ml_shap/abu_ml_comprehensive_v6.py` (stages A–H), then `abu_ml_threshold_grid_v7.py`, `abu_ml_revision_checks_v5.py` | Vapor_ABU_2023.xlsx, Met_abu_.csv, ERA5 900 hPa | `ml_blocked_v3/tables_cache.pkl`, `ml_comprehensive_v4/` (incl. `grid_v7/`), `ml_checks_v5/` | long (bootstrap and block refits); every stage is cached and resumes |
| 2 HYSPLIT | `02_hysplit_sources/Abu_HYSPLIT_ocean_land_v2.py` | `traj/traj/tdump*` | `traj/traj_analysis_v2/` (Abu_HYSPLIT_ocean_land_v2.xlsx, figures) | minutes |
| 3 Altitude / instability | `03_altitude_instability/fig2_instability_corrected.py`, `regen_altitude_instab_figures.py`; `era5_level_heights_MAM2023.py` (CDS download) and `gee_terrain_vs_pressure_levels.js` (Google Earth Engine) produce the level heights and terrain CSVs, which are included | Vapor, Met, ERA5 900 hPa, GEE CSVs | `manuscript_figures/instab_corrected/`, altitude tables | minutes |
| 4 Ozone | `04_ozone_confounding/abu_ozone_confounding.py`, `check_vpd_log_ozone_hinge.py` (`plot_isotopes_vs_vpd_ozone.py` optional) | tables from step 1 | `ozone_confounding/` | minutes |
| 5 Section 3.1 | `05_section31_mechanisms/section31_all_in_one.py` | Vapor, Met, tdumps, HYSPLIT xlsx (step 2), TROPESS (optional) | `section31_mechanisms/` | minutes |
| 6 Mixing model | `06_mixing_model/abu_mixing_cg_mc_v2.py` (`extract_tropess_hdo_subset.py` builds the TROPESS subset from the raw L2 files) | Vapor, Met, ERA5 900 hPa, sst_abu.nc, dmc_dmpt.csv, TROPESS subset, HYSPLIT xlsx | `mixing_model_revision/` | minutes |
| 7 Source budget | `07_source_budget/abu_source_budget_mc.py` | values from steps 2 and 6, written into its INPUTS block with their provenance | `source_budget_revision/` | < 1 min |
| 8 Calibration | `08_crds_calibration/crds_calibration_diagnostics.py` | Vapor_ABU_2023.xlsx | `crds_calibration/` | < 1 min |
| 9 Figures | `09_final_figures/frontiers_abu_final_figures.py`, `save_missing_figures.py` | outputs of steps 1–8 | `final_figures_revision_<date>/{1_main,2_SI,3_reply}/`, `figure_manifest.csv`, `final_figures_missing/` | minutes |

The figure script (step 9) only redraws from saved outputs. Each of its blocks is skipped with a message if its inputs are missing, so it can be run after any subset of steps.

## Figures and tables

File names are those written by `09_final_figures/frontiers_abu_final_figures.py` (folders `1_main`, `2_SI`, `3_reply`) unless another script is named. Figure numbers follow the revised manuscript.

### Main text

| Figure | Output file | Made by |
|---|---|---|
| Fig. 1–3 | unchanged from the original submission | `notebooks/original_submission/` (see below) |
| Fig. 4 | `Figure2_instab_wind_dexcess_CORRECTED` → `Fig4_instab_wind_dexcess_CORRECTED.png` | `03_altitude_instability/fig2_instability_corrected.py`; copied by `save_missing_figures.py` |
| Fig. 5 | `Sec31_episodes_and_hypothesis_tests` | step 5 → figure block 3 |
| Fig. 6 | `ML_Fig5_SHAP_summary_and_skill_d18O` | step 1 → figure block 1 |
| Fig. 7 | `ML_Fig6_SHAP_dependence_O3_T300_PV700_Q700_d18O` | step 1 (stage H) → figure block 1 |

### Supplement

| Figure | Output file | Made by |
|---|---|---|
| S5 | `HYSPLIT_MarMay_clusters_and_k_selection` | step 2 → figure block 2 |
| S8 | `HYSPLIT_23-25Mar_vs_26-28Mar` | step 2 → figure block 2 |
| S10 | `Mixing_dual_isotope_partitioning_and_T_shares` | step 6 → figure block 6 |
| S13 | `HYSPLIT_24-28Apr` | step 2 → figure block 2 |
| S19 | `TES_AIRS_May_2021_2024_dD_H2O_O3_825hPa` | TROPESS subsets → figure block 6 (`06_mixing_model/plot_TES_supplementary.py` draws a variant) |
| S20 | `ML_threshold_grid_175_settings` | step 1 (`abu_ml_threshold_grid_v7.py`) → block 1 |
| S21 | `ML_validation_isotope_memory_and_skill` | step 1 → block 1 |
| S22 | `Sec31_regime_shifts_between_segments` | step 5 → block 3 |
| S23 | `Sec31_rain_spells` | step 5 → block 3 |
| S24 | `Ozone_VPD_scatter_and_stepwise_partial_r` | step 4 → block 5 |
| S25 | `crds_calibration/Fig_CRDS_calibration_diagnostics.png` | step 8 |
| S26 | `FigS26_instab_Original_submission_vs_corrected.png` | `fig2_instability_corrected.py`; copied by `save_missing_figures.py` |
| S27 | `Sources_ocean_evaporation_transpiration_shares` | step 7 → block 4 |
| S28 | `ML_SHAP_summary_and_skill_dD` | step 1 → block 1 |
| S29 | `ML_SHAP_dependence_O3_T300_PV700_Q700_dD` | step 1 → block 1 |
| S30 | `ML_O3_900hPa_SHAP_d18O_and_dD` | step 1 → block 1 |
| S31 | `Sec31_instability_vs_d18O` | step 5 → block 3 |
| S32 | `Sec31_wind_vs_dexcess` | step 5 → block 3 |
| S33 | `HYSPLIT_monthly_clusters` | step 2 → block 2 |
| S34 | `HYSPLIT_daily_ocean_land_shares` | step 2 → block 2 |
| S35 | `HYSPLIT_May_before_vs_after_15May` | step 2 → block 2 |
| S36 | `HYSPLIT_method_example_moisture_budget` | step 2 → block 2 |
| S37 | `Mixing_sensitivity_forest_and_MC_tornado` | step 6 → block 6 |
| S38 | `Mixing_advected_vapour_deltaA_TROPESS_vs_CRDS` | step 6 → block 6 |
| S39 | `FigS_hypsometry_ERA5_levels.png` (in `final_figures_missing/2_SI/`) | `data/box_hypsometry.csv` (GEE) → `save_missing_figures.py` |
| other S figures | unchanged from the original submission | `notebooks/original_submission/` |

### Figures for the reply to the reviewers only (`3_reply/`)

`ML_threshold_grid_overlap_vs_skill`, `ML_TreeSHAP_vs_KernelSHAP`, `HYSPLIT_monthly_k_criteria`, `HYSPLIT_other_subperiods`, `HYSPLIT_boundary_layer_check`, `Sec31_linearity_check_Pearson_vs_Spearman`, `Mixing_why_not_Craig_Gordon`, `Ozone_covariates_and_ML_controls` (set `MAKE_REPLY_FIG = True` in block 5), and `Fig4_instab_wind_dexcess_Original_submission.png` (`save_missing_figures.py`).

### Tables

| Table | Content | Source (in `data/` after a run) |
|---|---|---|
| Predictor list (revised 19) | LightGBM predictors | `ml_comprehensive_v4/B_predictor_sets.json` (step 1, stage B) |
| S3 | daily HYSPLIT marine / land shares | `traj/traj_analysis_v2/Abu_HYSPLIT_ocean_land_v2.xlsx`, sheet `Table_S3_daily` (reference copy in `results_reference/hysplit/`) |
| S4, S5 | CRDS standards, data completeness and calibration checks | `crds_calibration/CRDS_calibration_diagnostics.xlsx` (reference copy in `results_reference/calibration/`) |
| S6 | ERA5 pressure levels vs terrain | `data/levels_vs_terrain.csv`, `data/box_terrain_stats.csv` (GEE exports), tabulated by `regen_altitude_instab_figures.py` |
| S7 | HYSPLIT shares by period, with bootstrap CI and method range | `Abu_HYSPLIT_ocean_land_v2.xlsx`, sheet `periods_consolidated`; boundary-layer variant in `boundary_layer_attribution.xlsx` |
| S8 | threshold grid, March–May counts | `ml_comprehensive_v4/grid_v7/grid_summary.csv` |
| S9 | blocked-validation skill vs climatology | `ml_comprehensive_v4/D_main_summary.csv` |
| S10, S11 | mixing-model sensitivity and Monte Carlo settings | `mixing_model_revision/mixing_model_results.xlsx` |
| S12 | hypothesis tests per episode | `section31_mechanisms/section31_mechanism_tests.xlsx` |
| S13 | linearity check (Pearson vs Spearman) | `section31_mechanisms/linearity_check/linearity_check.xlsx` |
| S14 | ozone partial correlations | `ozone_confounding/2_stepwise_partial_correlation.csv` |

Check the table numbers against the final supplement before citing them.

## Original-submission notebooks

`notebooks/original_submission/` holds the two notebooks used for the original submission. They are kept for provenance: they read ERA5 and CRDS files from the authors' local folders (absolute Windows paths), and their image outputs were removed and long text outputs truncated to keep the files small. They produce the figures that were not changed in the revision (Figs. 1–3 and the unchanged supplementary figures). Stage A of `abu_ml_comprehensive_v6.py` reproduces the original predictor selection from the same inputs and checks it against the notebook's saved outputs.

Figures saved by the notebooks (file names as in the code):

- `ABU_vapor_2023.ipynb`: `LMVL_1.jpeg`, `recyclinglmvlabu.svg`, `iso_abu.jpeg` / `iso_abu_padded.jpeg`, `hierclusteredcorrabu.jpeg`, `abucorrrough.jpeg`, `abucouplings.jpeg`, `Isoabu.jpeg`, `LMVLABU.jpeg`, `O31000combo.jpeg`, `Maywinddexcess.svg`, `winddexcesspremoncombo.jpeg`, `Condtnlinstbiso.jpeg`, `combo_iso_65_35.jpeg`, `combo_plot_winddexcesscond_equal.jpeg`, `combo_3panel.jpeg`, `combo_shap_equalpanels.jpeg`, and the monthly/daily/hourly panels.
- `abu_vap_900hPa_utccorr.ipynb`: `oxygenabuperformance.jpeg`, `18O_shap_HARSH.jpeg`, `Tshap.jpeg`, `pvshap.jpeg`, `q.jpeg`, `shap_scatter_4panel.jpeg`, `combined_instab_wind_dexcess.png`.

The notebooks also read IMD gridded rainfall and the station rain-gauge file (`Gurushikar_rain_23.xlsx`); see `data/README.md`.

## Notes on the code

- In variable names and comments, "published" (e.g. `published19`, "published hyperparameters") means the *original submission*. The manuscript had not been published; the figures label this set "Original submission".
- The output folder of the ML step is called `ml_comprehensive_v4` because `abu_ml_comprehensive_v6.py` extends v4 with stage H and reuses its cache; `abu_ml_revision_checks_v5.py` imports v6 for the shared functions.
- Times: ERA5 and HYSPLIT are in UTC and the CRDS record in local time (IST, UTC + 5:30). The scripts state which table (uncorrected or time-corrected) each analysis uses.
- Random seeds are fixed in every script. Bootstrap and Monte Carlo results can differ in the last digit between library versions.
- Each analysis script has a `--selftest` mode or synthetic-data path where noted in its header; these runs check that the code works and do not reproduce the paper's numbers.

## Tested with

Python 3.11 (original analysis) and Python 3.13 (revision check runs); numpy, pandas, scikit-learn, LightGBM 4, shap, statsmodels, scipy, xarray, netCDF4, matplotlib, cartopy, global-land-mask. See `requirements.txt` and `environment.yml`.

## Licence

Code: MIT (see `LICENSE`). Data in `data/` produced by the authors (CRDS isotope series, derived tables): CC BY 4.0 (see `DATA_LICENSE.md`). Third-party data (ERA5, HYSPLIT/GDAS, TROPESS, Copernicus DEM) remain under their providers' terms and are cited in `data/README.md`.

## Citation

If you use the code or data, please cite the article (reference to be added on acceptance) and the archived release of this repository.
