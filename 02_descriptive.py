# =============================================================================
# Morocco Spatial Analysis — Script 02: Descriptive Analysis & LISA
# Author: Majda El Oumami
# Description: Summary statistics, urban/rural comparison, correlation
#              analysis, global Moran's I, LISA (Local Moran's I), and
#              all exploratory visualizations including the LISA cluster map.
#
# REQUIRES: 01_setup.py (called automatically below)
#
# INPUT FILES:
#   - data/processed/FINAL_MOROCCO_2024.geojson  (via Script 01)
#
# OUTPUT FILES:
#   - outputs/DESCRIPTIVE_STATISTICS.xlsx
#       sheets: Descriptive_Stats, Urban_vs_Rural, Correlation_Matrix,
#               Morans_I, LISA_Results
#   - outputs/morans_i_results.csv
#   - figures/01_outcome_distribution.png
#   - figures/02_urban_rural_classification.png
#   - figures/03_distribution_by_urban_rural.png
#   - figures/04_scatter_regressors.png
#   - figures/05_correlation_heatmap.png
#   - figures/06_moran_scatterplots.png
#   - figures/07_regional_boxplots.png
#   - figures/08_choropleth_maps.png
#   - figures/09_lisa_cluster_map.png
# =============================================================================

# Run setup (loads df, arrays, weights, config, imports)
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_here, "01_setup.py")).read())

from scipy import stats

# =============================================================================
# SECTION 1 — Descriptive Statistics
# =============================================================================

print("\n=== Descriptive Statistics ===")

desc = df[[OUTCOME] + REGRESSORS].describe().T
desc.index = [LABELS.get(v, v) for v in desc.index]
print(desc.round(3))

# =============================================================================
# SECTION 2 — Urban vs Rural Comparison
# =============================================================================

print("\n=== Urban vs Rural Comparison ===")

comp_results = []
for var in [OUTCOME] + REGRESSORS:
    if var == "urban":
        continue
    u = df[df["urban"] == 1][var].dropna()
    r = df[df["urban"] == 0][var].dropna()
    t, p = stats.ttest_ind(u, r)
    comp_results.append({
        "Variable"  : LABELS.get(var, var),
        "Urban Mean": round(u.mean(), 2),
        "Rural Mean": round(r.mean(), 2),
        "Difference": round(u.mean() - r.mean(), 2),
        "T-stat"    : round(t, 3),
        "P-value"   : round(p, 6),
        "Sig"       : sig_stars(p),
    })

comp_df = pd.DataFrame(comp_results)
print(comp_df.to_string(index=False))

# =============================================================================
# SECTION 3 — Correlation Matrix
# =============================================================================

print("\n=== Correlation Matrix ===")

corr_regressors    = [v for v in REGRESSORS if v != "urban"]
corr               = df[[OUTCOME] + corr_regressors].corr().round(3)
corr_with_outcome  = corr[OUTCOME].drop(OUTCOME).sort_values()

print(corr)
print(f"\nCorrelations with {OUTCOME} (sorted):")
print(corr_with_outcome)

# =============================================================================
# SECTION 4 — Global Moran's I
# =============================================================================

print("\n=== Global Moran's I (KNN k=5, primary weights) ===")

moran_vars    = [OUTCOME] + [v for v in REGRESSORS if v != "urban"]
moran_results = []

for var in moran_vars:
    series = df[var].fillna(df[var].median()).values
    mi     = Moran(series, w)
    moran_results.append({
        "Variable"  : LABELS.get(var, var),
        "Moran_I"   : round(mi.I, 4),
        "Expected_I": round(mi.EI, 4),
        "Z_score"   : round(mi.z_norm, 4),
        "P_value"   : round(mi.p_norm, 6),
        "Sig"       : sig_stars(mi.p_norm),
    })
    print(f"  {var:<20} I={mi.I:.4f}  z={mi.z_norm:.4f}  "
          f"p={mi.p_norm:.6f} {sig_stars(mi.p_norm)}")

moran_df = pd.DataFrame(moran_results)

print("\n=== Global Moran's I (Queen contiguity, robustness) ===")
for var in [OUTCOME]:
    series = df[var].fillna(df[var].median()).values
    mi_q   = Moran(series, w_queen)
    print(f"  {var:<20} I={mi_q.I:.4f}  z={mi_q.z_norm:.4f}  "
          f"p={mi_q.p_norm:.6f} {sig_stars(mi_q.p_norm)}")

# =============================================================================
# SECTION 5 — LISA (Local Moran's I)
# =============================================================================

print("\n=== LISA — Local Moran's I ===")

lisa = Moran_Local(df[OUTCOME].values, w, permutations=999, seed=42)

df["lisa_I"]       = lisa.Is
df["lisa_p"]       = lisa.p_sim
df["lisa_q"]       = lisa.q

quad_labels = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
df["lisa_cluster"] = "ns"
sig_mask = df["lisa_p"] < 0.05
df.loc[sig_mask, "lisa_cluster"] = df.loc[sig_mask, "lisa_q"].map(quad_labels)

print(df["lisa_cluster"].value_counts().to_string())
n_sig = sig_mask.sum()
print(f"\n{n_sig:,} / {len(df):,} communes ({100 * n_sig / len(df):.1f}%) "
      f"significant at p < 0.05")

# =============================================================================
# SECTION 6 — Save Tables
# =============================================================================

print("\n=== Saving Tables ===")

with pd.ExcelWriter(
    os.path.join(OUTPUTS_DIR, "DESCRIPTIVE_STATISTICS.xlsx"),
    engine="openpyxl"
) as writer:
    desc.round(3).to_excel(writer, sheet_name="Descriptive_Stats")
    comp_df.to_excel(writer, sheet_name="Urban_vs_Rural", index=False)
    corr.rename(index=LABELS, columns=LABELS).to_excel(
        writer, sheet_name="Correlation_Matrix"
    )
    moran_df.to_excel(writer, sheet_name="Morans_I", index=False)
    df[["lisa_I", "lisa_p", "lisa_q", "lisa_cluster"]].to_excel(
        writer, sheet_name="LISA_Results"
    )

moran_df.to_csv(
    os.path.join(OUTPUTS_DIR, "morans_i_results.csv"), index=False
)
print("✓ DESCRIPTIVE_STATISTICS.xlsx saved (5 sheets including LISA_Results)")
print("✓ morans_i_results.csv saved")

# =============================================================================
# SECTION 7 — Figure 1: Outcome Distribution
# =============================================================================

print("\n=== Figure 1: Outcome Distribution ===")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(df[OUTCOME].dropna(), bins=40,
             color="steelblue", edgecolor="white", alpha=0.85)
axes[0].axvline(df[OUTCOME].mean(), color="#c0392b", linestyle="--",
                linewidth=2, label=f"Mean: {df[OUTCOME].mean():.1f} pp")
axes[0].axvline(df[OUTCOME].median(), color="#27ae60", linestyle=":",
                linewidth=2, label=f"Median: {df[OUTCOME].median():.1f} pp")
axes[0].set_title("Activity Gap — Original Scale", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Activity Gap (pp)")
axes[0].set_ylabel("Number of Communes")
axes[0].legend(fontsize=9)
axes[0].grid(axis="y", alpha=0.3)

axes[1].hist(df["y_frac"].dropna(), bins=40,
             color="coral", edgecolor="white", alpha=0.85)
axes[1].axvline(df["y_frac"].mean(), color="#c0392b", linestyle="--",
                linewidth=2, label=f"Mean: {df['y_frac'].mean():.3f}")
axes[1].set_title("Activity Gap — Rescaled to Proportion\n(used in fractional models)",
                  fontsize=12, fontweight="bold")
axes[1].set_xlabel("Activity Gap (proportion)")
axes[1].set_ylabel("Number of Communes")
axes[1].legend(fontsize=9)
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle(f"Distribution of the Outcome Variable — {DS_NAME}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "01_outcome_distribution.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 1 saved")

# =============================================================================
# SECTION 8 — Figure 2: Urban/Rural Classification Map
# =============================================================================

print("\n=== Figure 2: Urban/Rural Classification ===")

fig, ax = plt.subplots(figsize=(10, 11))
df.plot(column="urban", cmap="Set2", edgecolor="black",
        linewidth=0.08, ax=ax)
legend_elements = [
    Patch(facecolor=plt.cm.Set2(0), edgecolor="black", label="Rural"),
    Patch(facecolor=plt.cm.Set2(1), edgecolor="black", label="Urban"),
]
ax.legend(handles=legend_elements, title="Classification")
ax.set_title("Urban/Rural Classification of Moroccan Communes",
             fontsize=13, fontweight="bold")
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "02_urban_rural_classification.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 2 saved")

# =============================================================================
# SECTION 9 — Figure 3: Variable Distributions by Urban/Rural
# =============================================================================

print("\n=== Figure 3: Variable Distributions by Urban/Rural ===")

plot_vars  = [OUTCOME, "illiteracy", "unemployment",
              "household_size", "married_pct", "working_age_pop"]
fig, axes  = plt.subplots(2, 3, figsize=(15, 9))
axes       = axes.flatten()
urban_data = df[df["urban"] == 1]
rural_data = df[df["urban"] == 0]
colors     = {"Rural": "#117a65", "Urban": "#2e86c1", "Overall": "#7f8c8d"}

for i, var in enumerate(plot_vars):
    ax = axes[i]
    for label, subset, color in [
        ("Rural",   rural_data, colors["Rural"]),
        ("Urban",   urban_data, colors["Urban"]),
        ("Overall", df,         colors["Overall"]),
    ]:
        vals = subset[var].dropna()
        ax.hist(vals, bins=30, alpha=0.45, color=color,
                edgecolor="white", density=True, label=label)
        ax.axvline(vals.mean(), color=color, linestyle="--",
                   linewidth=1.5, alpha=0.9)
    ax.set_title(LABELS.get(var, var), fontsize=11, fontweight="bold")
    ax.set_ylabel("Density")
    ax.grid(axis="y", alpha=0.3)
    if i == 0:
        ax.legend(fontsize=9)

plt.suptitle("Distribution of Key Variables by Urban/Rural Classification",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "03_distribution_by_urban_rural.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 3 saved")

# =============================================================================
# SECTION 10 — Figure 4: Scatter Plots — Regressors vs Outcome
# =============================================================================

print("\n=== Figure 4: Scatter Plots — Regressors vs Outcome ===")

cont_regressors = [v for v in REGRESSORS if v != "urban"]
n_plots = len(cont_regressors)
ncols   = 4
nrows   = (n_plots + ncols - 1) // ncols
palette = ["#2e86c1", "#c0392b", "#117a65", "#884ea0",
           "#d4ac0d", "#1a5276", "#cb4335"]

fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 4))
axes      = axes.flatten()

for i, var in enumerate(cont_regressors):
    ax    = axes[i]
    color = palette[i % len(palette)]
    clean = df[[var, OUTCOME]].dropna()

    for is_urb, marker, ms in [(0, "o", 12), (1, "s", 18)]:
        sub = clean[df.loc[clean.index, "urban"] == is_urb]
        ax.scatter(sub[var], sub[OUTCOME], alpha=0.25, s=ms,
                   color=color, marker=marker)

    m, b  = np.polyfit(clean[var], clean[OUTCOME], 1)
    xline = np.linspace(clean[var].min(), clean[var].max(), 200)
    ax.plot(xline, m * xline + b, color="black", linewidth=1.8, zorder=5)

    r, p = stats.pearsonr(clean[var], clean[OUTCOME])
    ax.set_title(f"{LABELS.get(var, var)}\nr = {r:.3f} {sig_stars(p)}",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel(LABELS.get(var, var), fontsize=9)
    ax.set_ylabel("Activity Gap (pp)", fontsize=9)
    ax.grid(alpha=0.25)

for j in range(n_plots, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Activity Gap vs Regressors (○ Rural  ■ Urban)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "04_scatter_regressors.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 4 saved")

# =============================================================================
# SECTION 11 — Figure 5: Correlation Heatmap
# =============================================================================

print("\n=== Figure 5: Correlation Heatmap ===")

corr_vars = [v for v in REGRESSORS if v != "urban"]
corr_plot = df[[OUTCOME] + corr_vars].corr()
corr_plot.index   = [LABELS.get(v, v) for v in corr_plot.index]
corr_plot.columns = [LABELS.get(v, v) for v in corr_plot.columns]

fig, ax = plt.subplots(figsize=(11, 9))
mask    = np.zeros_like(corr_plot, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True

sns.heatmap(
    corr_plot, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, square=True, ax=ax, mask=mask,
    cbar_kws={"shrink": 0.75}, linewidths=0.4,
    annot_kws={"size": 8}
)
ax.set_title("Correlation Matrix — Outcome and Regressors",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "05_correlation_heatmap.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 5 saved")

# =============================================================================
# SECTION 12 — Figure 6: Moran Scatterplots
# =============================================================================

print("\n=== Figure 6: Moran Scatterplots ===")

moran_plot_vars = [OUTCOME, "illiteracy", "unemployment"]
fig, axes = plt.subplots(1, len(moran_plot_vars), figsize=(15, 5))

for ax, var in zip(axes, moran_plot_vars):
    series = df[var].fillna(df[var].median()).values
    mi     = Moran(series, w)

    z  = (series - series.mean()) / series.std()
    wz = np.array([
        np.mean([z[j] for j in w.neighbors[i]])
        for i in range(len(z))
    ])

    ax.scatter(z, wz, alpha=0.25, s=10, color="steelblue")
    m_line, b_line = np.polyfit(z, wz, 1)
    xline = np.linspace(z.min(), z.max(), 200)
    ax.plot(xline, m_line * xline + b_line, color="#c0392b",
            linewidth=2, zorder=5)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_title(
        f"{LABELS.get(var, var)}\nMoran's I = {mi.I:.3f} "
        f"(p = {mi.p_norm:.3f}) {sig_stars(mi.p_norm)}",
        fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("Standardised Value", fontsize=9)
    ax.set_ylabel("Spatial Lag", fontsize=9)
    ax.grid(alpha=0.25)

plt.suptitle("Moran Scatterplots — KNN k=5 Weights (Primary Specification)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "06_moran_scatterplots.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 6 saved")

# =============================================================================
# SECTION 13 — Figure 7: Regional Boxplots
# =============================================================================

print("\n=== Figure 7: Regional Boxplots ===")

if "region_code" in df.columns:
    box_vars  = [OUTCOME, "illiteracy", "unemployment"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, var in zip(axes, box_vars):
        regions  = sorted(df["region_code"].dropna().unique())
        box_data = [df[df["region_code"] == r][var].dropna().values
                    for r in regions]
        bp = ax.boxplot(box_data, labels=[str(int(r)) for r in regions],
                        patch_artist=True, widths=0.55,
                        medianprops={"color": "#c0392b", "linewidth": 2})
        for patch in bp["boxes"]:
            patch.set_facecolor("steelblue")
            patch.set_alpha(0.6)
        ax.set_title(LABELS.get(var, var), fontsize=11, fontweight="bold")
        ax.set_xlabel("Region Code")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)

    plt.suptitle("Distribution of Gender Gap Variables by Administrative Region",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "07_regional_boxplots.png"),
                dpi=200, bbox_inches="tight")
    plt.close()
    print("✓ Figure 7 saved")
else:
    print("⚠ region_code not found — Figure 7 skipped")

# =============================================================================
# SECTION 14 — Figure 8: Choropleth Maps
# =============================================================================

print("\n=== Figure 8: Choropleth Maps ===")

map_specs = [
    (OUTCOME,        "Activity Gap (pp)",      "RdYlGn_r"),
    ("illiteracy",   "Illiteracy Rate (%)",     "YlOrBr"),
    ("unemployment", "Unemployment Rate (%)",   "YlOrRd"),
    ("married_pct",  "Married Pop. Share (%)",  "PuBu"),
]

fig, axes = plt.subplots(2, 2, figsize=(18, 16))

for ax, (col, title, cmap) in zip(axes.flatten(), map_specs):
    df.plot(
        column=col, cmap=cmap, edgecolor="black", linewidth=0.06,
        legend=True, ax=ax,
        missing_kwds={"color": "lightgrey", "label": "No data"},
        legend_kwds={"shrink": 0.65, "label": title}
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axis("off")

plt.suptitle(f"Spatial Distribution of Key Variables — {DS_NAME}",
             fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "08_choropleth_maps.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 8 saved")

# =============================================================================
# SECTION 15 — Figure 9: LISA Cluster Map
# =============================================================================

print("\n=== Figure 9: LISA Cluster Map ===")

LISA_COLORS = {
    "HH": "#d7191c",   # red        — high gap, high-gap neighbours
    "LL": "#2c7bb6",   # blue       — low gap,  low-gap neighbours
    "LH": "#abd9e9",   # light blue — spatial outlier (low surrounded by high)
    "HL": "#fdae61",   # orange     — spatial outlier (high surrounded by low)
    "ns": "#d9d9d9",   # grey       — not significant
}

LEGEND_LABELS = {
    "HH": "HH — Hotspot (high gap, high-gap neighbours)",
    "LL": "LL — Coldspot (low gap, low-gap neighbours)",
    "LH": "LH — Outlier (low gap, high-gap neighbours)",
    "HL": "HL — Outlier (high gap, low-gap neighbours)",
    "ns": "Not significant (p ≥ 0.05)",
}

PLOT_ORDER = ["HH", "LL", "LH", "HL", "ns"]

fig, ax = plt.subplots(figsize=(11, 12))

for cluster in PLOT_ORDER:
    subset = df[df["lisa_cluster"] == cluster]
    if subset.empty:
        continue
    subset.plot(
        ax=ax,
        color=LISA_COLORS[cluster],
        edgecolor="black",
        linewidth=0.07,
        label=LEGEND_LABELS[cluster],
    )

ax.legend(
    title="LISA Cluster (p < 0.05)",
    fontsize=9,
    title_fontsize=10,
    loc="lower left",
    framealpha=0.9,
)
ax.set_title(
    "LISA Cluster Map — Gender Activity Rate Gap\n"
    r"(Local Moran's $I$, KNN $k=5$, 999 permutations, $p < 0.05$)",
    fontsize=12,
    fontweight="bold",
)
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "09_lisa_cluster_map.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print("✓ Figure 9 saved")

# =============================================================================
# SECTION 16 — Summary
# =============================================================================

print("\n" + "=" * 60)
print("SCRIPT 02 COMPLETE")
print("=" * 60)
print(f"  Communes          : {len(df):,}")
print(f"  Outcome           : {OUTCOME}")
print(f"  Primary weights   : KNN k=5 ({w.n:,} units, {len(w.islands)} islands)")
print(f"  Robustness weights: Queen ({w_queen.n:,} units, "
      f"{len(w_queen.islands)} islands)")
print(f"  Activity gap mean : {df[OUTCOME].mean():.2f} pp")
print(f"  Global Moran's I  : {moran_results[0]['Moran_I']} "
      f"{moran_results[0]['Sig']}")
print(f"  LISA significant  : {n_sig:,} / {len(df):,} communes "
      f"({100 * n_sig / len(df):.1f}%)")
print(f"\n  Figures saved : figures/01 through figures/09")
print(f"  Tables saved  : outputs/DESCRIPTIVE_STATISTICS.xlsx, "
      f"outputs/morans_i_results.csv")
