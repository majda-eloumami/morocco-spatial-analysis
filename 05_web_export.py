import os
import json

# ============================================================
# LOAD EXISTING PIPELINE
# ============================================================

_here = os.path.dirname(os.path.abspath(__file__))

exec(
    open(
        os.path.join(_here, "04_results.py"),
        encoding="utf-8"
    ).read()
)

# ============================================================
# WEB OUTPUT DIRECTORY
# ============================================================

WEB_DIR = os.path.join(BASE_DIR, "web_data")
os.makedirs(WEB_DIR, exist_ok=True)

print("\n" + "=" * 60)
print("WEB EXPORT")
print("=" * 60)


# ============================================================
# 1. SIMPLIFIED GEOJSON
# ============================================================

print("\n[1/4] Exporting simplified GeoJSON...")

df_web = df[
    [
        "commune_name_fr",
        "activity_gap",
        "illiteracy",
        "secondary_edu",
        "higher_edu",
        "unemployment",
        "urban",
        "household_size",
        "working_age_pop",
        "married_pct",
        "geometry"
    ]
].copy()

# Simplify geometry for browser performance
df_web["geometry"] = df_web.geometry.simplify(
    0.001,
    preserve_topology=True
)

geojson_path = os.path.join(
    WEB_DIR,
    "communes_simplified.geojson"
)

df_web.to_file(
    geojson_path,
    driver="GeoJSON"
)

print(f"✓ {geojson_path}")


# ============================================================
# 2. SLX EFFECTS
# ============================================================

print("\n[2/4] Exporting SLX effects...")

plain_labels = {
    "illiteracy": "Illiteracy rate",
    "secondary_edu": "Secondary education",
    "higher_edu": "Higher education",
    "unemployment": "Unemployment rate",
    "urban": "Urban commune",
    "household_size": "Household size",
    "working_age_pop": "Working-age population share",
    "married_pct": "Married population share",
}

effects = results_store["SLX"]["effects"].copy()

effects["variable_label"] = [
    plain_labels[v]
    for v in REGRESSORS
]

effects_path = os.path.join(
    WEB_DIR,
    "slx_effects.json"
)

effects.to_json(
    effects_path,
    orient="records"
)

print(f"✓ {effects_path}")


# ============================================================
# 3. LISA CLUSTERS
# ============================================================

print("\n[3/4] Exporting LISA clusters...")

from esda.moran import Moran_Local

lisa = Moran_Local(
    y_frac.flatten(),
    w,
    permutations=999,
    seed=42
)

# 1 = HH
# 2 = LH
# 3 = LL
# 4 = HL

df["lisa_cluster"] = lisa.q

# Significant at 5%
df["lisa_sig"] = lisa.p_sim < 0.05

lisa_path = os.path.join(
    WEB_DIR,
    "lisa_clusters.json"
)

df[
    [
        "commune_name_fr",
        "lisa_cluster",
        "lisa_sig"
    ]
].to_json(
    lisa_path,
    orient="records"
)

print(f"✓ {lisa_path}")


# ============================================================
# 4. MODEL COMPARISON
# ============================================================

print("\n[4/4] Exporting model comparison...")

comparison_path = os.path.join(
    WEB_DIR,
    "model_comparison.json"
)

comparison.to_json(
    comparison_path,
    orient="records"
)

print(f"✓ {comparison_path}")


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 60)
print("WEB EXPORT COMPLETE")
print("=" * 60)

print(f"\nFiles created in:")
print(WEB_DIR)

for filename in os.listdir(WEB_DIR):
    print(f"  ✓ {filename}")