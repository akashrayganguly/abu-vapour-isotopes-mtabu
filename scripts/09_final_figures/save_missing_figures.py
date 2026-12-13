"""
save_missing_figures.py - save the figures that the main save script did not write.

Copies the JPGs that fig2_instability_corrected.py already made, and draws the
hypsometry figure from the GEE CSV. Output goes into the same folder layout as
final_figures_revision_<date> (1_main / 2_SI / 3_reply), as PNG.

Run:  python save_missing_figures.py     (or %run in Jupyter)
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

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
GEE_DIR  = BASE_DIR                                           # <-- where the GEE CSVs are
INSTAB   = os.path.join(BASE_DIR, "manuscript_figures", "instab_corrected")
OUT_DIR  = os.path.join(BASE_DIR, "final_figures_missing")

STATION_M   = 1722
ERA5_OROG_M = {"min": 279, "mean": 367, "max": 447}
LEVELS = {"1000 hPa": 101, "900 hPa": 1032, "850 hPa": 1531, "825 hPa": 1788}  # single-time placeholders

# (destination, source JPG, output name)
COPIES = [
    ("1_main",  "Figure2_instab_wind_dexcess_CORRECTED.jpg", "Fig4_instab_wind_dexcess_CORRECTED.png"),
    ("2_SI",    "FigS_instab_old_vs_corrected.jpg",          "FigS26_instab_Original_submission_vs_corrected.png"),
    ("3_reply", "Figure2_instab_wind_dexcess_OLD.jpg",       "Fig4_instab_wind_dexcess_Original_submission.png"),
]


def copy_as_png(dest, src_name, out_name):
    src = os.path.join(INSTAB, src_name)
    if not os.path.exists(src):
        print("  MISSING:", src)
        return False
    d = os.path.join(OUT_DIR, dest)
    os.makedirs(d, exist_ok=True)
    Image.open(src).convert("RGB").save(os.path.join(d, out_name), "PNG", optimize=True)
    print("  saved:", os.path.join(dest, out_name))
    return True


def save_hypsometry():
    path = os.path.join(GEE_DIR, "box_hypsometry.csv")
    if not os.path.exists(path):
        print("  MISSING:", path)
        return False
    df = pd.read_csv(path)
    names  = {"A_0.25deg_between_ERA5_points": "0.25° box (manuscript)",
              "B_0.5deg_ERA5_cell_footprint": "0.5° ERA5 cell footprint"}
    colors = {"A_0.25deg_between_ERA5_points": "#1f4e79",
              "B_0.5deg_ERA5_cell_footprint": "#c55a11"}
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for box, g in df.groupby("box"):
        g = g.sort_values("height_m")
        ax.plot(g["pct_area_above"], g["height_m"], lw=2.2,
                color=colors.get(box, "k"), label=names.get(box, box))
    ax.axhspan(ERA5_OROG_M["min"], ERA5_OROG_M["max"], color="0.8", alpha=0.6,
               label="ERA5 model terrain (%d–%d m)" % (ERA5_OROG_M["min"], ERA5_OROG_M["max"]))
    for name, z in LEVELS.items():
        ax.axhline(z, color="0.3", ls="--", lw=1)
        ax.text(101, z, " %s (~%d m)" % (name, z), va="center", fontsize=9)
    ax.axhline(STATION_M, color="#d7191c", lw=1.5)
    ax.text(101, STATION_M, " Gurushikhar (%d m)" % STATION_M, va="center", fontsize=9, color="#d7191c")
    ax.set_xlim(0, 100); ax.set_ylim(0, 1900)
    ax.set_xlabel("% of box area above height", fontsize=11, fontweight="bold")
    ax.set_ylabel("Height (m a.s.l.)", fontsize=11, fontweight="bold")
    ax.legend(loc="center right", fontsize=9, frameon=False)
    for s in ax.spines.values():
        s.set_linewidth(1.2)
    fig.tight_layout()
    d = os.path.join(OUT_DIR, "2_SI")
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "FigS_hypsometry_ERA5_levels.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("  saved: 2_SI/FigS_hypsometry_ERA5_levels.png")
    return True


def main():
    print("Writing into", OUT_DIR)
    ok = [copy_as_png(*c) for c in COPIES] + [save_hypsometry()]
    print("\nDone: %d of %d saved." % (sum(ok), len(ok)))
    if not all(ok):
        print("Missing inputs: run fig2_instability_corrected.py (or the GEE export) first.")
    print("NOTE: level heights in the hypsometry figure are single-time placeholders.")


main()
