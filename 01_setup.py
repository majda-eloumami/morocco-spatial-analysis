# =============================================================================
# Morocco Spatial Analysis — Script 01: Setup & Data Loading
# Author: Majda El Oumami
# Description: Environment detection, package installation, data loading,
#              spatial weights construction, array preparation, and VIF check
#              (both statsmodels and spreg). All shared objects are defined
#              here and inherited by downstream scripts via exec().
#
# INPUT FILES:
#   - data/processed/FINAL_MOROCCO_2024.geojson
#
# OBJECTS EXPORTED TO DOWNSTREAM SCRIPTS:
#   - df            : GeoDataFrame (1,499 communes)
#   - y, y_frac, X  : NumPy arrays for modelling
#   - w, w_queen    : Spatial weights (KNN k=5, Queen contiguity)
#   - coords        : Projected centroid coordinates (EPSG:26191)
#   - OUTCOME, REGRESSORS, LABELS, DS_NAME : shared configuration
#   - sig_stars()   : significance stars helper function
#   - all imports   : numpy, pandas, geopandas, statsmodels, spreg, esda…
# =============================================================================

# =============================================================================
# SECTION 0 — Environment Detection & Path Setup
# =============================================================================

import os
import sys

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    PROCESSED_DIR = "/content/"
    FIGURES_DIR   = "/content/"
    OUTPUTS_DIR   = "/content/"
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    RAW_DIR       = os.path.join(BASE_DIR, "data", "raw")
    PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
    FIGURES_DIR   = os.path.join(BASE_DIR, "figures")
    OUTPUTS_DIR   = os.path.join(BASE_DIR, "outputs")

    for d in [PROCESSED_DIR, FIGURES_DIR, OUTPUTS_DIR]:
        os.makedirs(d, exist_ok=True)

print(f"Environment : {'Google Colab' if IN_COLAB else 'Local'}")
print(f"Processed   : {PROCESSED_DIR}")
print(f"Figures     : {FIGURES_DIR}")
print(f"Outputs     : {OUTPUTS_DIR}")

# =============================================================================
# SECTION 1 — Package Installation (Colab only)
# =============================================================================

if IN_COLAB:
    import subprocess
    for pkg in ["geopandas", "libpysal", "spreg", "esda",
                "statsmodels", "openpyxl", "seaborn"]:
        subprocess.run(["pip", "install", pkg, "-q"], capture_output=True)

# =============================================================================
# SECTION 2 — Imports
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.genmod.families import Binomial
from scipy import stats as scipy_stats
from matplotlib.patches import Patch
from numpy.linalg import matrix_rank
from libpysal.weights import KNN, Queen, Kernel
from esda.moran import Moran, Moran_Local
import spreg
from spreg import OLS

print("✓ All packages loaded")

# =============================================================================
# SECTION 3 — Project Configuration
# =============================================================================

OUTCOME    = "activity_gap"
REGRESSORS = [
    "illiteracy",
    "secondary_edu",
    "higher_edu",
    "unemployment",
    "urban",
    "household_size",
    "working_age_pop",
    "married_pct",
]
DS_NAME = "HCP_2024_Communes"

LABELS = {
    "activity_gap"   : "Activity Gap (pp)",
    "illiteracy"     : "Illiteracy Rate (%)",
    "secondary_edu"  : "Secondary Education (%)",
    "higher_edu"     : "Higher Education (%)",
    "unemployment"   : "Unemployment Rate (%)",
    "urban"          : "Urban (1) / Rural (0)",
    "household_size" : "Household Size",
    "working_age_pop": "Working-Age Pop. Share (%)",
    "married_pct"    : "Married Pop. Share (%)",
}

def sig_stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

# =============================================================================
# SECTION 4 — Load Data
# =============================================================================

print("\n=== Loading Data ===")

geojson_path = os.path.join(RAW_DIR, "FINAL_MOROCCO_2024.geojson")
df = gpd.read_file(geojson_path)

print(f"✓ GeoJSON loaded : {len(df):,} communes, {df.shape[1]} columns")
print(f"  CRS            : {df.crs}")
print(f"  Columns        : {list(df.columns)}")

missing_cols = [c for c in [OUTCOME] + REGRESSORS if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing columns: {missing_cols}")
print("✓ All required variables confirmed present")

# =============================================================================
# SECTION 5 — Missing Value & Boundary Check
# =============================================================================

print("\n=== Missing Value Check ===")
miss = df[[OUTCOME] + REGRESSORS].isnull().sum()
print(miss)
print(f"Complete cases: {df[[OUTCOME] + REGRESSORS].dropna().shape[0]} / {len(df)}")

print("\n=== Boundary Observations (0% and 100%) ===")
boundary_df = df[df[OUTCOME].isin([0, 100])]
print(f"  0%   : {(df[OUTCOME] == 0).sum()} communes")
print(f"  100% : {(df[OUTCOME] == 100).sum()} communes")
print(f"  Total: {len(boundary_df)} communes")
if len(boundary_df) > 0:
    print(boundary_df[["commune_name_fr", OUTCOME]]
          .sort_values(OUTCOME).to_string(index=False))

# =============================================================================
# SECTION 6 — Fractional Outcome
# =============================================================================

df["y_frac"] = np.clip(df[OUTCOME] / 100, 1e-6, 1 - 1e-6)
print(f"\n✓ y_frac defined — range: [{df['y_frac'].min():.6f}, {df['y_frac'].max():.6f}]")

# =============================================================================
# SECTION 7 — Array Preparation
# =============================================================================

y      = df[OUTCOME].values.reshape(-1, 1)
y_frac = df["y_frac"].values.reshape(-1, 1)
X      = df[REGRESSORS].values

print(f"\nArray shapes:")
print(f"  y       : {y.shape}")
print(f"  y_frac  : {y_frac.shape}")
print(f"  X       : {X.shape}")

# =============================================================================
# SECTION 8 — Spatial Weights
# =============================================================================

print("\n=== Spatial Weights ===")

gdf_proj = df.to_crs("EPSG:26191")
coords   = np.column_stack([
    gdf_proj.geometry.centroid.x,
    gdf_proj.geometry.centroid.y
])

# PRIMARY: KNN k=5
w = KNN(coords, k=5)
w.transform = "r"
print(f"KNN k=5 (primary)   : {w.n:,} units, "
      f"{w.mean_neighbors:.2f} mean neighbours, "
      f"{len(w.islands)} islands")

# ROBUSTNESS: Queen contiguity
w_queen = Queen.from_dataframe(gdf_proj, use_index=False)
w_queen.transform = "r"
print(f"Queen (robustness)  : {w_queen.n:,} units, "
      f"{w_queen.mean_neighbors:.2f} mean neighbours, "
      f"{len(w_queen.islands)} islands")

# =============================================================================
# SECTION 9 — VIF Check (statsmodels)
# =============================================================================

print("\n=== Variance Inflation Factors (statsmodels) ===")

X_vif = sm.add_constant(df[REGRESSORS]).values
vif_df = pd.DataFrame({
    "Variable": REGRESSORS,
    "VIF"     : [variance_inflation_factor(X_vif, i + 1)
                 for i in range(len(REGRESSORS))]
}).sort_values("VIF", ascending=False)
print(vif_df.to_string(index=False))

# =============================================================================
# SECTION 10 — VIF Check (spreg — via OLS summary)
# =============================================================================

print("\n=== Variance Inflation Factors (spreg OLS) ===")

ols_for_vif = OLS(
    y_frac, X,
    w       = w,
    vif     = True,
    name_y  = "activity_gap_frac",
    name_x  = REGRESSORS,
    name_w  = "KNN_k5",
    name_ds = DS_NAME,
)
print(ols_for_vif.summary)

# =============================================================================
# SECTION 11 — Design Matrix Rank
# =============================================================================

Xc = np.column_stack([np.ones(len(X)), X])
print(f"\nDesign matrix rank: {matrix_rank(Xc)} (expected {Xc.shape[1]})")

# =============================================================================
# SECTION 12 — Summary
# =============================================================================

print("\n" + "=" * 60)
print("SCRIPT 01 COMPLETE")
print("=" * 60)
print(f"  Communes          : {len(df):,}")
print(f"  Outcome           : {OUTCOME}")
print(f"  Regressors        : {REGRESSORS}")
print(f"  Primary weights   : KNN k=5 ({w.n:,} units, {len(w.islands)} islands)")
print(f"  Robustness weights: Queen ({w_queen.n:,} units, "
      f"{len(w_queen.islands)} islands)")
print(f"  Activity gap mean : {df[OUTCOME].mean():.2f} pp")
print("\nAll objects ready. Run scripts in order: 01 → 02 → 03 → 04")
