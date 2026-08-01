# =============================================================================
# Morocco Spatial Analysis — Script 04: Results & Exports
# Author: Majda El Oumami
# Description: Builds all model comparison tables, coefficient tables,
#              direct/indirect effects comparison, LM test summary, and
#              exports everything to outputs/ as CSV and Excel files.
#
# REQUIRES: 03_models.py (called automatically below — runs full pipeline)
#
# INPUT FILES:
#   - data/processed/FINAL_MOROCCO_2024.geojson  (via Script 01)
#
# OUTPUT FILES:
#   - outputs/model_comparison.csv
#   - outputs/direct_effects_comparison.csv
#   - outputs/indirect_effects_comparison.csv
#   - outputs/lm_test_summary.csv
#   - outputs/coefs_OLS.csv
#   - outputs/coefs_FracLogit.csv
#   - outputs/coefs_SLX.csv
#   - outputs/coefs_FracLogit_SLX.csv
#   - outputs/ALL_RESULTS.xlsx
#       sheets: Model_Comparison, Direct_Effects, Indirect_Effects,
#               LM_Tests, Coefs_OLS, Coefs_FracLogit,
#               Coefs_SLX, Coefs_FracLogit_SLX
# =============================================================================

import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_here, "03_models.py")).read())

# =============================================================================
# SECTION 1 — Model Comparison Table
# =============================================================================

print("\n" + "=" * 80)
print("MODEL COMPARISON TABLE")
print("=" * 80)

comparison = pd.DataFrame({
    "Model": ["OLS", "Fractional Logit", "SLX", "Fractional Logit SLX"],
    "N": [
        results_store["OLS"]["n_obs"],
        results_store["FracLogit"]["n_obs"],
        results_store["SLX"]["n_obs"],
        results_store["FracLogit_SLX"]["n_obs"],
    ],
    "R2_or_PseudoR2": [
        round(results_store["OLS"]["r2"], 4),
        round(results_store["FracLogit"]["pseudo_r2"], 4),
        round(results_store["SLX"]["r2"], 4),
        round(results_store["FracLogit_SLX"]["pseudo_r2"], 4),
    ],
    "Adj_R2_or_NA": [
        round(results_store["OLS"]["adj_r2"], 4),
        "—",
        round(results_store["SLX"]["adj_r2"], 4),
        "—",
    ],
    "AIC": [
        round(results_store["OLS"]["aic"], 3),
        round(results_store["FracLogit"]["llf"] * -2 + 2 * 9, 3),
        round(results_store["SLX"]["aic"], 3),
        round(results_store["FracLogit_SLX"]["aic"], 3),
    ],
    "LLF": [
        round(results_store["OLS"]["llf"], 3),
        round(results_store["FracLogit"]["llf"], 3),
        round(results_store["SLX"]["llf"], 3),
        round(results_store["FracLogit_SLX"]["llf"], 3),
    ],
    "Moran_I_resid": [
        round(results_store["OLS"]["moran_I"], 4),
        round(results_store["FracLogit"]["moran_I"], 4),
        round(results_store["SLX"]["moran_I"], 4),
        round(results_store["FracLogit_SLX"]["moran_I"], 4),
    ],
    "Moran_p": [
        round(results_store["OLS"]["moran_p"], 6),
        round(results_store["FracLogit"]["moran_p"], 6),
        round(results_store["SLX"]["moran_p"], 6),
        round(results_store["FracLogit_SLX"]["moran_p"], 6),
    ],
    "BP_p": [
        round(results_store["OLS"]["bp_p"], 6),
        round(results_store["FracLogit"]["bp_p"], 6),
        round(results_store["SLX"]["bp_p"], 6),
        round(results_store["FracLogit_SLX"]["bp_p"], 6),
    ],
    "SE_type": [
        "HAC (KP bandwidth)", "HC1", "HAC (KP bandwidth)", "HC1",
    ],
    "Spatial_lags_X": ["No", "No", "Yes", "Yes"],
})

print(comparison.to_string(index=False))

# =============================================================================
# SECTION 2 — Direct Effects Comparison
# =============================================================================

print("\n" + "=" * 80)
print("DIRECT EFFECTS COMPARISON (all four models)")
print("=" * 80)

ols_betas = results_store["OLS"]["model"].betas.flatten()
ols_se    = np.sqrt(np.diag(results_store["OLS"]["model"].vm))
ols_z     = ols_betas / ols_se
ols_p     = 2 * (1 - scipy_stats.norm.cdf(np.abs(ols_z)))

coef_comparison = pd.DataFrame({
    "Variable"           : REGRESSORS,
    "OLS_coef"           : np.round(ols_betas[1:], 4),
    "OLS_sig"            : [sig_stars(p) for p in ols_p[1:]],
    "FracLogit_APE"      : np.round(results_store["FracLogit"]["ape"]["dy/dx"].values, 4),
    "FracLogit_sig"      : [sig_stars(p) for p in results_store["FracLogit"]["ape"]["Pr(>|z|)"].values],
    "SLX_direct"         : np.round(results_store["SLX"]["effects"]["Direct"].values, 4),
    "SLX_direct_sig"     : results_store["SLX"]["effects"]["Direct_sig"].values,
    "FracSLX_direct"     : np.round(results_store["FracLogit_SLX"]["effects"]["Direct_APE"].values, 4),
    "FracSLX_direct_sig" : [sig_stars(p) for p in results_store["FracLogit_SLX"]["effects"]["Direct_p"].values],
})

print(coef_comparison.to_string(index=False))

# =============================================================================
# SECTION 3 — Indirect Effects Comparison
# =============================================================================

print("\n" + "=" * 80)
print("INDIRECT EFFECTS COMPARISON (SLX vs Fractional Logit SLX)")
print("=" * 80)

indirect_comparison = pd.DataFrame({
    "Variable"             : REGRESSORS,
    "SLX_indirect"         : np.round(results_store["SLX"]["effects"]["Indirect (WX)"].values, 4),
    "SLX_indirect_sig"     : results_store["SLX"]["effects"]["Indirect_sig"].values,
    "FracSLX_indirect"     : np.round(results_store["FracLogit_SLX"]["effects"]["Indirect_APE"].values, 4),
    "FracSLX_indirect_sig" : results_store["FracLogit_SLX"]["effects"]["Indirect_sig"].values,
})

print(indirect_comparison.to_string(index=False))

# =============================================================================
# SECTION 4 — LM Test Summary
# =============================================================================

print("\n" + "=" * 80)
print("LM TEST SUMMARY")
print("=" * 80)

lm_summary = pd.DataFrame({
    "Model"      : ["OLS", "SLX"],
    "Conclusion" : [
        results_store["OLS"]["lm_conclusion"],
        results_store["SLX"]["lm_conclusion"],
    ],
})

print(lm_summary.to_string(index=False))

# =============================================================================
# SECTION 5 — Full Coefficient Tables
# =============================================================================

ols_coef_df = pd.DataFrame({
    "Variable"   : ["const"] + REGRESSORS,
    "Coefficient": np.round(ols_betas, 6),
    "Std_Error"  : np.round(ols_se, 6),
    "z_stat"     : np.round(ols_z, 4),
    "p_value"    : np.round(ols_p, 6),
    "sig"        : [sig_stars(p) for p in ols_p],
})

frac_coef_df = pd.DataFrame({
    "Variable"   : results_store["FracLogit"]["model"].model.exog_names,
    "Coefficient": np.round(results_store["FracLogit"]["params"].values, 6),
    "Std_Error"  : np.round(results_store["FracLogit"]["bse"].values, 6),
    "p_value"    : np.round(results_store["FracLogit"]["pvalues"].values, 6),
    "sig"        : [sig_stars(p) for p in results_store["FracLogit"]["pvalues"].values],
})

# =============================================================================
# SECTION 6 — Export CSV
# =============================================================================

print("\n=== Saving CSV Outputs ===")

comparison.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)
coef_comparison.to_csv(os.path.join(OUTPUTS_DIR, "direct_effects_comparison.csv"), index=False)
indirect_comparison.to_csv(os.path.join(OUTPUTS_DIR, "indirect_effects_comparison.csv"), index=False)
lm_summary.to_csv(os.path.join(OUTPUTS_DIR, "lm_test_summary.csv"), index=False)
ols_coef_df.to_csv(os.path.join(OUTPUTS_DIR, "coefs_OLS.csv"), index=False)
frac_coef_df.to_csv(os.path.join(OUTPUTS_DIR, "coefs_FracLogit.csv"), index=False)
results_store["SLX"]["effects"].to_csv(os.path.join(OUTPUTS_DIR, "coefs_SLX.csv"), index=False)
results_store["FracLogit_SLX"]["effects"].to_csv(os.path.join(OUTPUTS_DIR, "coefs_FracLogit_SLX.csv"), index=False)

print("✓ model_comparison.csv")
print("✓ direct_effects_comparison.csv")
print("✓ indirect_effects_comparison.csv")
print("✓ lm_test_summary.csv")
print("✓ coefs_OLS.csv")
print("✓ coefs_FracLogit.csv")
print("✓ coefs_SLX.csv")
print("✓ coefs_FracLogit_SLX.csv")

# =============================================================================
# SECTION 7 — Export ALL_RESULTS.xlsx
# =============================================================================

print("\n=== Saving ALL_RESULTS.xlsx ===")

with pd.ExcelWriter(
    os.path.join(OUTPUTS_DIR, "ALL_RESULTS.xlsx"), engine="openpyxl"
) as writer:
    comparison.to_excel(writer, sheet_name="Model_Comparison", index=False)
    coef_comparison.to_excel(writer, sheet_name="Direct_Effects", index=False)
    indirect_comparison.to_excel(writer, sheet_name="Indirect_Effects", index=False)
    lm_summary.to_excel(writer, sheet_name="LM_Tests", index=False)
    ols_coef_df.to_excel(writer, sheet_name="Coefs_OLS", index=False)
    frac_coef_df.to_excel(writer, sheet_name="Coefs_FracLogit", index=False)
    results_store["SLX"]["effects"].to_excel(writer, sheet_name="Coefs_SLX", index=False)
    results_store["FracLogit_SLX"]["effects"].to_excel(writer, sheet_name="Coefs_FracLogit_SLX", index=False)

print("✓ ALL_RESULTS.xlsx saved (8 sheets)")

# =============================================================================
# SECTION 8 — Final Summary
# =============================================================================

print("\n" + "=" * 60)
print("SCRIPT 04 COMPLETE — FULL PIPELINE FINISHED")
print("=" * 60)
print(f"\n  Models estimated  : {list(results_store.keys())}")
print(f"  Communes          : {results_store['OLS']['n_obs']:,}")
print(f"  Outcome           : {OUTCOME}")
print(f"  Spatial weights   : KNN k=5 (primary), Queen (robustness)")
print(f"\n  outputs/")
print(f"    ALL_RESULTS.xlsx                  (8 sheets)")
print(f"    DESCRIPTIVE_STATISTICS.xlsx       (5 sheets, from Script 02)")
print(f"    morans_i_results.csv              (from Script 02)")
print(f"    model_comparison.csv")
print(f"    direct_effects_comparison.csv")
print(f"    indirect_effects_comparison.csv")
print(f"    lm_test_summary.csv")
print(f"    coefs_OLS.csv")
print(f"    coefs_FracLogit.csv")
print(f"    coefs_SLX.csv")
print(f"    coefs_FracLogit_SLX.csv")
print(f"\n  figures/")
print(f"    01_outcome_distribution.png")
print(f"    02_urban_rural_classification.png")
print(f"    03_distribution_by_urban_rural.png")
print(f"    04_scatter_regressors.png")
print(f"    05_correlation_heatmap.png")
print(f"    06_moran_scatterplots.png")
print(f"    07_regional_boxplots.png")
print(f"    08_choropleth_maps.png")
print(f"    09_lisa_cluster_map.png")
