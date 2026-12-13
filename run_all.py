"""
Run the full revision analysis in order.

    python run_all.py                 # every step whose inputs are present
    python run_all.py ml hysplit      # only some steps
    python run_all.py --list          # show the steps and their inputs

Each step is an ordinary script under scripts/; it can also be run on its own.
Inputs and outputs live in data/ (see data/README.md). A step whose required
inputs are missing is skipped with a message.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ABU_DATA_DIR", os.path.join(ROOT, "data"))
S = lambda *p: os.path.join(ROOT, "scripts", *p)
D = lambda *p: os.path.join(DATA, *p)


def has_files(folder, prefix="", suffix=""):
    return os.path.isdir(folder) and any(f.startswith(prefix) and f.endswith(suffix) and f != "README.txt"
                                         for f in os.listdir(folder))


def has_glob(name):
    for dp, _, fs in os.walk(DATA):
        if any(f.startswith(name) for f in fs):
            return True
    return False


CORE = [D("Vapor_ABU_2023.xlsx"), D("Press_2023_", "Met_abu_.csv")]

# (name, [scripts], required checks, description)
STEPS = [
    ("hourly", [S("00_data_prep", "make_hourly_series.py")], lambda: os.path.exists(D("Vapor_ABU_2023.xlsx")),
     "Hourly means of the CRDS isotope record"),
    ("ml", [S("01_ml_shap", "abu_ml_comprehensive_v6.py"),
            S("01_ml_shap", "abu_ml_threshold_grid_v7.py"),
            S("01_ml_shap", "abu_ml_revision_checks_v5.py")],
     lambda: all(map(os.path.exists, CORE)) and has_files(D("900_950hPa"), suffix=".nc"),
     "LightGBM/SHAP: selection, blocked validation, threshold grid, SHAP uncertainty (Figs. 6-7, S20, S21, S28-S30)"),
    ("hysplit", [S("02_hysplit_sources", "Abu_HYSPLIT_ocean_land_v2.py")],
     lambda: has_files(D("traj", "traj"), "tdump"),
     "HYSPLIT ocean/land moisture attribution (Fig. S5, S8, S13, S33-S36; Tables S3, S7)"),
    ("altitude", [S("03_altitude_instability", "fig2_instability_corrected.py"),
                  S("03_altitude_instability", "regen_altitude_instab_figures.py")],
     lambda: all(map(os.path.exists, CORE)) and has_files(D("900_950hPa"), suffix=".nc"),
     "Corrected conditional instability (Fig. 4, S26), terrain vs pressure levels (Table S6, Fig. S39)"),
    ("ozone", [S("04_ozone_confounding", "abu_ozone_confounding.py"),
               S("04_ozone_confounding", "check_vpd_log_ozone_hinge.py")],
     lambda: os.path.exists(D("ml_blocked_v3", "tables_cache.pkl")) or
             (all(map(os.path.exists, CORE)) and has_files(D("900_950hPa"), suffix=".nc")),
     "Ozone-VPD confounding: partial correlations (Fig. S24, Table S14)"),
    ("section31", [S("05_section31_mechanisms", "section31_all_in_one.py")],
     lambda: all(map(os.path.exists, CORE)) and has_files(D("traj", "traj"), "tdump"),
     "Section 3.1 episode and hypothesis tests (Fig. 5, S22, S23, S31, S32; Table S12)"),
    ("mixing", [S("06_mixing_model", "abu_mixing_cg_mc_v2.py")],
     lambda: all(map(os.path.exists, CORE + [D("sst_abu.nc"), D("dmc_dmpt.csv")]))
             and has_glob("tropess_hdo") and has_glob("Abu_HYSPLIT_ocean_land_v2"),
     "Isotope mixing model, Craig-Gordon test, Monte Carlo (Fig. S10, S37, S38; Tables S10, S11)"),
    ("sources", [S("07_source_budget", "abu_source_budget_mc.py")], lambda: True,
     "Ocean / evaporation / transpiration budget (Fig. S27)"),
    ("calibration", [S("08_crds_calibration", "crds_calibration_diagnostics.py")],
     lambda: os.path.exists(D("Vapor_ABU_2023.xlsx")),
     "CRDS calibration and completeness diagnostics (Fig. S25)"),
    ("figures", [S("09_final_figures", "frontiers_abu_final_figures.py"),
                 S("09_final_figures", "save_missing_figures.py")], lambda: True,
     "Redraw and save all final figures from the step outputs"),
]


def main(argv):
    if "--list" in argv:
        for n, scr, ok, desc in STEPS:
            print("%-12s %-8s %s" % (n, "ready" if ok() else "missing", desc))
        return 0
    wanted = [a for a in argv if not a.startswith("-")] or [s[0] for s in STEPS]
    env = dict(os.environ, ABU_DATA_DIR=DATA, MPLBACKEND=os.environ.get("MPLBACKEND", "Agg"))
    failed = []
    for n, scripts, ok, desc in STEPS:
        if n not in wanted:
            continue
        if not ok():
            print("\n[skip] %s: inputs missing (see data/README.md)" % n)
            continue
        for s in scripts:
            print("\n[run] %s: %s" % (n, os.path.relpath(s, ROOT)))
            r = subprocess.run([sys.executable, s], cwd=os.path.dirname(s), env=env)
            if r.returncode:
                failed.append(os.path.relpath(s, ROOT))
    print("\nFailed:" if failed else "\nAll requested steps finished.", *failed, sep="\n  ")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
