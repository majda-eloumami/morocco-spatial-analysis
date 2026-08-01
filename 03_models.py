# =============================================================================
# Morocco Spatial Analysis — Script 03: Econometric Models
# Author: Majda El Oumami
# Description: Estimates four nested models for the gender activity gap:
#              (1) OLS Baseline with HAC standard errors
#              (2) Fractional Logit
#              (3) SLX — Spatial Lag of X (OLS + WX)
#              (4) Fractional Logit SLX
#              Each block runs full diagnostics: RESET, heteroskedasticity,
#              Moran's I on residuals, and LM specification tests.
#              All results stored in results_store{} for Script 04.
#
# REQUIRES: 01_setup.py (called automatically below)
#
# INPUT FILES:
#   - data/processed/FINAL_MOROCCO_2024.geojson  (via Script 01)
#
# OUTPUT:
#   - results_store{}  passed to Script 04
# =============================================================================

# Run setup if executing standalone
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_here, "01_setup.py")).read())

results_store = {}

# =============================================================================
# SECTION 1 — OLS Baseline
# =============================================================================

print("\n" + "=" * 60)
print("BLOCK 1: OLS BASELINE")
print("=" * 60)

# Spatial HAC kernel (Kelejian-Prucha bandwidth)
KP_BW    = int(np.floor(len(df) ** 0.25))
w_kernel = Kernel(coords, k=KP_BW, function="triangular", fixed=False)
print(f"KP bandwidth: {KP_BW}")

# 1A. OLS for diagnostics — classical SE (required for LM tests)
ols_diag = OLS(
    y_frac, X,
    w         = w,
    spat_diag = True,
    moran     = True,
    name_y    = "activity_gap_frac",
    name_x    = REGRESSORS,
    name_w    = "KNN_k5",
    name_ds   = DS_NAME,
)

# 1B. OLS for reporting — HAC robust SE
ols_model = OLS(
    y_frac, X,
    w         = w,
    robust    = "hac",
    gwk       = w_kernel,
    name_y    = "activity_gap_frac",
    name_x    = REGRESSORS,
    name_w    = "KNN_k5",
    name_ds   = DS_NAME,
)

print("\nOLS BASELINE (HAC robust SE)")
print(ols_model.summary)

# RESET test
ols_sm     = sm.OLS(y_frac.flatten(), sm.add_constant(df[REGRESSORS])).fit()
reset_test = linear_reset(ols_sm, power=2, use_f=True)

print("\n--- RAMSEY RESET TEST ---")
print(f"F-statistic : {reset_test.fvalue:.4f}")
print(f"P-value     : {reset_test.pvalue:.6f}  {sig_stars(reset_test.pvalue)}")
print("Conclusion  :",
      "Functional form misspecification detected."
      if reset_test.pvalue < 0.05
      else "No strong evidence of misspecification.")

# Heteroskedasticity tests
X_sm   = sm.add_constant(df[REGRESSORS])
bp_ols = het_breuschpagan(ols_diag.u.flatten(), X_sm)
wh_ols = het_white(ols_diag.u.flatten(), X_sm)

print("\n--- HETEROSKEDASTICITY TESTS (OLS) ---")
print(f"Breusch-Pagan : stat={bp_ols[0]:.4f}  p={bp_ols[1]:.6f}  {sig_stars(bp_ols[1])}")
print(f"White         : stat={wh_ols[0]:.4f}  p={wh_ols[1]:.6f}  {sig_stars(wh_ols[1])}")

# Moran's I on residuals
moran_ols = Moran(ols_diag.u.flatten(), w, permutations=999)

print("\n--- MORAN'S I ON OLS RESIDUALS (KNN k=5) ---")
print(f"Moran's I  : {moran_ols.I:.6f}")
print(f"z-score    : {moran_ols.z_norm:.4f}")
print(f"p-norm     : {moran_ols.p_norm:.6f}  {sig_stars(moran_ols.p_norm)}")
print(f"p-sim      : {moran_ols.p_sim:.6f}   {sig_stars(moran_ols.p_sim)}")
print("Conclusion :",
      "Spatial dependence detected. Spatial model required."
      if moran_ols.p_norm < 0.05
      else "No significant spatial dependence.")

# LM specification tests — classical SE required
lm = spreg.LMtests(ols_diag, w)

print("\n--- LM SPECIFICATION TESTS (OLS, KNN k=5) ---")
print(f"{'Test':<25} {'Statistic':>12} {'p-value':>12}")
print("-" * 55)
print(f"{'LM-Error':<25} {lm.lme[0]:>12.4f}  {lm.lme[1]:>12.6f}  {sig_stars(lm.lme[1])}")
print(f"{'LM-Lag':<25} {lm.lml[0]:>12.4f}  {lm.lml[1]:>12.6f}  {sig_stars(lm.lml[1])}")
print(f"{'Robust LM-Error':<25} {lm.rlme[0]:>12.4f}  {lm.rlme[1]:>12.6f}  {sig_stars(lm.rlme[1])}")
print(f"{'Robust LM-Lag':<25} {lm.rlml[0]:>12.4f}  {lm.rlml[1]:>12.6f}  {sig_stars(lm.rlml[1])}")
print(f"{'LM-SARAR':<25} {lm.sarma[0]:>12.4f}  {lm.sarma[1]:>12.6f}  {sig_stars(lm.sarma[1])}")

if lm.rlme[1] < 0.05 and lm.rlml[1] >= 0.05:
    lm_conclusion = "Prefer SEM"
elif lm.rlml[1] < 0.05 and lm.rlme[1] >= 0.05:
    lm_conclusion = "Prefer SAR"
elif lm.rlml[1] < 0.05 and lm.rlme[1] < 0.05:
    lm_conclusion = "Consider SDM or SARAR"
else:
    lm_conclusion = "No strong spatial dependence"

print(f"\nFlorax conclusion: {lm_conclusion}")

results_store["OLS"] = {
    "model"        : ols_model,
    "n_obs"        : int(ols_model.n),
    "r2"           : ols_model.r2,
    "adj_r2"       : ols_model.ar2,
    "llf"          : ols_model.logll,
    "aic"          : ols_model.aic,
    "reset_f"      : reset_test.fvalue,
    "reset_p"      : reset_test.pvalue,
    "bp_stat"      : bp_ols[0],
    "bp_p"         : bp_ols[1],
    "white_stat"   : wh_ols[0],
    "white_p"      : wh_ols[1],
    "moran_I"      : moran_ols.I,
    "moran_p"      : moran_ols.p_norm,
    "lm_conclusion": lm_conclusion,
}

print(f"\n✓ OLS stored: N={results_store['OLS']['n_obs']}  "
      f"R²={results_store['OLS']['r2']:.4f}  "
      f"Adj-R²={results_store['OLS']['adj_r2']:.4f}  "
      f"Moran I={results_store['OLS']['moran_I']:.4f}")

# =============================================================================
# SECTION 2 — Fractional Logit
# =============================================================================

print("\n" + "=" * 60)
print("BLOCK 2: FRACTIONAL LOGIT")
print("=" * 60)

X_sm = sm.add_constant(df[REGRESSORS])

print(f"y_frac range : [{df['y_frac'].min():.6f}, {df['y_frac'].max():.6f}]")
print(f"N obs        : {len(df['y_frac'])}")

frac_model = sm.GLM(
    df["y_frac"],
    X_sm,
    family=sm.families.Binomial(link=sm.families.links.Logit())
).fit(cov_type="HC1")

print(frac_model.summary())

pseudo_r2  = 1 - (frac_model.llf / frac_model.llnull)
dispersion = frac_model.pearson_chi2 / frac_model.df_resid

print(f"\nMcFadden pseudo R²  : {pseudo_r2:.6f}")
print(f"Dispersion          : {dispersion:.4f}  "
      f"({'Overdispersion' if dispersion > 1.5 else 'Underdispersion' if dispersion < 0.5 else 'Acceptable'})")

# Average Partial Effects
mfx       = frac_model.get_margeff(at="overall", method="dydx")
mfx_frame = mfx.summary_frame()
print("\nAverage Partial Effects:")
print(mfx_frame.round(6))

# Link test
y_hat  = frac_model.fittedvalues
X_link = sm.add_constant(pd.DataFrame({
    "y_hat"    : y_hat,
    "y_hat_sq" : y_hat ** 2
}))
link_model = sm.GLM(
    df["y_frac"], X_link,
    family=sm.families.Binomial(link=sm.families.links.Logit())
).fit()
link_p = link_model.pvalues["y_hat_sq"]

print(f"\n--- LINK TEST ---")
print(f"p-value (y_hat²) : {link_p:.6f}  {sig_stars(link_p)}")
print("Conclusion       :",
      "Link function misspecification detected."
      if link_p < 0.05
      else "No evidence of link function misspecification.")

# Generalised RESET
lin_pred = frac_model.predict(linear=True)
X_reset  = sm.add_constant(
    pd.DataFrame(df[REGRESSORS].values, columns=REGRESSORS).assign(
        lin_pred_sq=lin_pred ** 2,
        lin_pred_cu=lin_pred ** 3
    )
)
reset_glm  = sm.GLM(
    df["y_frac"], X_reset,
    family=sm.families.Binomial(link=sm.families.links.Logit())
).fit()
reset_p_sq = reset_glm.pvalues["lin_pred_sq"]
reset_p_cu = reset_glm.pvalues["lin_pred_cu"]

print(f"\n--- GENERALISED RESET (Fractional Logit) ---")
print(f"p-value (squared) : {reset_p_sq:.6f}  {sig_stars(reset_p_sq)}")
print(f"p-value (cubic)   : {reset_p_cu:.6f}  {sig_stars(reset_p_cu)}")
print("Conclusion        :",
      "Functional form misspecification detected."
      if (reset_p_sq < 0.05 or reset_p_cu < 0.05)
      else "No evidence of misspecification.")

# Moran's I on residuals
moran_frac = Moran(frac_model.resid_response, w, permutations=999)

print(f"\n--- MORAN'S I ON FRACTIONAL LOGIT RESIDUALS ---")
print(f"Moran's I : {moran_frac.I:.6f}")
print(f"z-score   : {moran_frac.z_norm:.4f}")
print(f"p-norm    : {moran_frac.p_norm:.6f}  {sig_stars(moran_frac.p_norm)}")
print(f"p-sim     : {moran_frac.p_sim:.6f}   {sig_stars(moran_frac.p_sim)}")
print("Conclusion:",
      "Spatial dependence remains. Spatial model required."
      if moran_frac.p_norm < 0.05
      else "No significant spatial dependence.")

# Heteroskedasticity
X_sm_het = sm.add_constant(df[REGRESSORS])
bp_frac  = het_breuschpagan(frac_model.resid_response, X_sm_het)
wh_frac  = het_white(frac_model.resid_response, X_sm_het)

print(f"\n--- HETEROSKEDASTICITY TESTS (Fractional Logit) ---")
print(f"Breusch-Pagan : stat={bp_frac[0]:.4f}  p={bp_frac[1]:.6f}  {sig_stars(bp_frac[1])}")
print(f"White         : stat={wh_frac[0]:.4f}  p={wh_frac[1]:.6f}  {sig_stars(wh_frac[1])}")

results_store["FracLogit"] = {
    "model"     : frac_model,
    "params"    : frac_model.params,
    "bse"       : frac_model.bse,
    "pvalues"   : frac_model.pvalues,
    "n_obs"     : int(frac_model.nobs),
    "llf"       : frac_model.llf,
    "llnull"    : frac_model.llnull,
    "pseudo_r2" : pseudo_r2,
    "dispersion": dispersion,
    "ape"       : mfx_frame,
    "link_p"    : link_p,
    "reset_p_sq": reset_p_sq,
    "reset_p_cu": reset_p_cu,
    "moran_I"   : moran_frac.I,
    "moran_p"   : moran_frac.p_norm,
    "bp_p"      : bp_frac[1],
    "white_p"   : wh_frac[1],
}

print(f"\n✓ FracLogit stored: N={results_store['FracLogit']['n_obs']}  "
      f"McFadden R²={results_store['FracLogit']['pseudo_r2']:.4f}  "
      f"Moran I={results_store['FracLogit']['moran_I']:.4f}")

# =============================================================================
# SECTION 3 — SLX Model
# =============================================================================

print("\n" + "=" * 60)
print("BLOCK 3: SLX MODEL")
print("=" * 60)

# 3A. SLX for diagnostics — classical SE
slx_diag = OLS(
    y_frac, X,
    w         = w,
    slx_lags  = 1,
    spat_diag = True,
    moran     = True,
    name_y    = "activity_gap_frac",
    name_x    = REGRESSORS,
    name_w    = "KNN_k5",
    name_ds   = DS_NAME,
)

# 3B. SLX for reporting — HAC SE
slx_model = OLS(
    y_frac, X,
    w         = w,
    slx_lags  = 1,
    robust    = "hac",
    gwk       = w_kernel,
    name_y    = "activity_gap_frac",
    name_x    = REGRESSORS,
    name_w    = "KNN_k5",
    name_ds   = DS_NAME,
)

print("\nSLX MODEL (HAC robust SE)")
print(slx_model.summary)

# RESET
W_dense  = w.full()[0]
WX       = W_dense @ X
X_slx_sm = sm.add_constant(np.hstack([X, WX]))
slx_sm   = sm.OLS(y_frac.flatten(), X_slx_sm).fit()
reset_slx = linear_reset(slx_sm, power=2, use_f=True)

print(f"\n--- RAMSEY RESET TEST (SLX) ---")
print(f"F-statistic : {reset_slx.fvalue:.4f}")
print(f"P-value     : {reset_slx.pvalue:.6f}  {sig_stars(reset_slx.pvalue)}")
print("Conclusion  :",
      "Functional form misspecification detected."
      if reset_slx.pvalue < 0.05
      else "No strong evidence of misspecification.")

# Heteroskedasticity
bp_slx = het_breuschpagan(slx_diag.u.flatten(), X_slx_sm)
wh_slx = het_white(slx_diag.u.flatten(), X_slx_sm)

print(f"\n--- HETEROSKEDASTICITY TESTS (SLX) ---")
print(f"Breusch-Pagan : stat={bp_slx[0]:.4f}  p={bp_slx[1]:.6f}  {sig_stars(bp_slx[1])}")
print(f"White         : stat={wh_slx[0]:.4f}  p={wh_slx[1]:.6f}  {sig_stars(wh_slx[1])}")

# Moran's I on residuals
moran_slx = Moran(slx_diag.u.flatten(), w, permutations=999)

print(f"\n--- MORAN'S I ON SLX RESIDUALS (KNN k=5) ---")
print(f"Moran's I  : {moran_slx.I:.6f}")
print(f"z-score    : {moran_slx.z_norm:.4f}")
print(f"p-norm     : {moran_slx.p_norm:.6f}  {sig_stars(moran_slx.p_norm)}")
print(f"p-sim      : {moran_slx.p_sim:.6f}   {sig_stars(moran_slx.p_sim)}")
print("Conclusion :",
      "Spatial dependence remains. Consider SDM."
      if moran_slx.p_norm < 0.05
      else "No significant spatial dependence. SLX is sufficient.")

# LM tests on SLX residuals
lm_slx = spreg.LMtests(slx_diag, w)

print(f"\n--- LM SPECIFICATION TESTS (SLX, KNN k=5) ---")
print(f"{'Test':<25} {'Statistic':>12} {'p-value':>12}")
print("-" * 55)
print(f"{'LM-Error':<25} {lm_slx.lme[0]:>12.4f}  {lm_slx.lme[1]:>12.6f}  {sig_stars(lm_slx.lme[1])}")
print(f"{'LM-Lag':<25} {lm_slx.lml[0]:>12.4f}  {lm_slx.lml[1]:>12.6f}  {sig_stars(lm_slx.lml[1])}")
print(f"{'Robust LM-Error':<25} {lm_slx.rlme[0]:>12.4f}  {lm_slx.rlme[1]:>12.6f}  {sig_stars(lm_slx.rlme[1])}")
print(f"{'Robust LM-Lag':<25} {lm_slx.rlml[0]:>12.4f}  {lm_slx.rlml[1]:>12.6f}  {sig_stars(lm_slx.rlml[1])}")
print(f"{'LM-SARAR':<25} {lm_slx.sarma[0]:>12.4f}  {lm_slx.sarma[1]:>12.6f}  {sig_stars(lm_slx.sarma[1])}")

if lm_slx.rlme[1] >= 0.05 and lm_slx.rlml[1] >= 0.05:
    lm_slx_conclusion = "SLX is sufficient — no residual spatial dependence"
elif lm_slx.rlme[1] < 0.05 and lm_slx.rlml[1] >= 0.05:
    lm_slx_conclusion = "Residual SEM structure — consider spatial HAC"
elif lm_slx.rlml[1] < 0.05 and lm_slx.rlme[1] >= 0.05:
    lm_slx_conclusion = "Residual SAR structure — consider SDM"
else:
    lm_slx_conclusion = "Residual spatial dependence — consider SDM or SARAR"

print(f"\nConclusion: {lm_slx_conclusion}")

# Direct and indirect effects
betas = slx_model.betas.flatten()
se    = np.sqrt(np.diag(slx_model.vm))
z     = betas / se
pval  = 2 * (1 - scipy_stats.norm.cdf(np.abs(z)))
k     = len(REGRESSORS)

direct_coef   = betas[1:k+1]
indirect_coef = betas[k+1:]
direct_p      = pval[1:k+1]
indirect_p    = pval[k+1:]

slx_effects = pd.DataFrame({
    "Variable"      : REGRESSORS,
    "Direct"        : direct_coef.round(4),
    "Direct_sig"    : [sig_stars(p) for p in direct_p],
    "Indirect (WX)" : indirect_coef.round(4),
    "Indirect_sig"  : [sig_stars(p) for p in indirect_p],
    "Total"         : (direct_coef + indirect_coef).round(4),
})

print("\n--- SLX DIRECT AND INDIRECT EFFECTS ---")
print(slx_effects.to_string(index=False))
print("\nNote: In SLX, direct = own-commune effect,")
print("      indirect = neighbouring communes' X effect on local gap.")
print("      No circular feedback — effects are exact, not simulated.")

results_store["SLX"] = {
    "model"        : slx_model,
    "n_obs"        : int(slx_model.n),
    "r2"           : slx_model.r2,
    "adj_r2"       : slx_model.ar2,
    "llf"          : slx_model.logll,
    "aic"          : slx_model.aic,
    "reset_p"      : reset_slx.pvalue,
    "bp_p"         : bp_slx[1],
    "white_p"      : wh_slx[1],
    "moran_I"      : moran_slx.I,
    "moran_p"      : moran_slx.p_norm,
    "lm_conclusion": lm_slx_conclusion,
    "effects"      : slx_effects,
}

print(f"\n✓ SLX stored: N={results_store['SLX']['n_obs']}  "
      f"R²={results_store['SLX']['r2']:.4f}  "
      f"Adj-R²={results_store['SLX']['adj_r2']:.4f}  "
      f"Moran I={results_store['SLX']['moran_I']:.4f}")

# =============================================================================
# SECTION 4 — Fractional Logit SLX
# =============================================================================

print("\n" + "=" * 60)
print("BLOCK 4: FRACTIONAL LOGIT SLX")
print("=" * 60)

# Build spatial lags manually (spreg has no fractional logit function)
WX_names = [f"W_{v}" for v in REGRESSORS]
X_slx_df = pd.DataFrame(np.hstack([X, WX]), columns=REGRESSORS + WX_names)
X_slx    = sm.add_constant(X_slx_df)

# Warm start from raw SLX betas (as specified by professor)
start_params = slx_model.betas.flatten()

frac_slx = GLM(
    y_frac.flatten(),
    X_slx,
    family=Binomial()
).fit(
    cov_type     = "HC1",
    start_params = start_params,
    maxiter      = 200,
    tol          = 1e-4,
)

print(frac_slx.summary())
print(f"Converged     : {frac_slx.converged}")
print(f"Log-likelihood: {frac_slx.llf:.4f}")
print(f"McFadden R²   : {1 - (frac_slx.llf / frac_slx.llnull):.6f}")

# Average Partial Effects
mfx    = frac_slx.get_margeff(at="overall", method="dydx")
mfx_df = mfx.summary_frame()

direct_effects   = mfx_df.loc[REGRESSORS].copy()
indirect_effects = mfx_df.loc[WX_names].copy()

effects_df = pd.DataFrame({
    "Variable"     : REGRESSORS,
    "Direct_APE"   : np.round(direct_effects["dy/dx"].values, 4),
    "Direct_p"     : np.round(direct_effects["Pr(>|z|)"].values, 4),
    "Direct_sig"   : [sig_stars(p) for p in direct_effects["Pr(>|z|)"].values],
    "Indirect_APE" : np.round(indirect_effects["dy/dx"].values, 4),
    "Indirect_p"   : np.round(indirect_effects["Pr(>|z|)"].values, 4),
    "Indirect_sig" : [sig_stars(p) for p in indirect_effects["Pr(>|z|)"].values],
    "Total_APE"    : np.round(
        direct_effects["dy/dx"].values + indirect_effects["dy/dx"].values, 4
    ),
})

print("\n--- AVERAGE PARTIAL EFFECTS (Fractional Logit SLX) ---")
print(effects_df.to_string(index=False))

# Moran's I on residuals
resid_fslx = frac_slx.resid_response
moran_fslx = Moran(resid_fslx, w, permutations=999)

print(f"\n--- MORAN'S I ON FRACTIONAL LOGIT SLX RESIDUALS ---")
print(f"Moran's I : {moran_fslx.I:.6f}")
print(f"z-score   : {moran_fslx.z_norm:.4f}")
print(f"p-value   : {moran_fslx.p_norm:.6f}  {sig_stars(moran_fslx.p_norm)}")
print("Conclusion:",
      "Residual spatial dependence remains."
      if moran_fslx.p_norm < 0.05
      else "No significant residual spatial dependence.")

# Heteroskedasticity
bp_fslx = het_breuschpagan(resid_fslx, X_slx)
wh_fslx = het_white(resid_fslx, X_slx)

print(f"\n--- HETEROSKEDASTICITY TESTS (Fractional Logit SLX) ---")
print(f"Breusch-Pagan : stat={bp_fslx[0]:.4f}  p={bp_fslx[1]:.6f}  {sig_stars(bp_fslx[1])}")
print(f"White         : stat={wh_fslx[0]:.4f}  p={wh_fslx[1]:.6f}  {sig_stars(wh_fslx[1])}")

results_store["FracLogit_SLX"] = {
    "model"     : frac_slx,
    "llf"       : frac_slx.llf,
    "llnull"    : frac_slx.llnull,
    "n_obs"     : int(frac_slx.nobs),
    "pseudo_r2" : 1 - (frac_slx.llf / frac_slx.llnull),
    "aic"       : frac_slx.aic,
    "moran_I"   : moran_fslx.I,
    "moran_p"   : moran_fslx.p_norm,
    "bp_stat"   : bp_fslx[0],
    "bp_p"      : bp_fslx[1],
    "white_stat": wh_fslx[0],
    "white_p"   : wh_fslx[1],
    "effects"   : effects_df,
}

print(f"\n✓ FracLogit_SLX stored: N={results_store['FracLogit_SLX']['n_obs']}  "
      f"Pseudo-R²={results_store['FracLogit_SLX']['pseudo_r2']:.4f}  "
      f"AIC={results_store['FracLogit_SLX']['aic']:.2f}  "
      f"Moran I={results_store['FracLogit_SLX']['moran_I']:.4f}")

# =============================================================================
# SECTION 5 — Summary
# =============================================================================

print("\n" + "=" * 60)
print("SCRIPT 03 COMPLETE — ALL MODELS ESTIMATED")
print("=" * 60)
for name, store in results_store.items():
    r2 = store.get("r2") or store.get("pseudo_r2")
    print(f"  {name:<20} N={store['n_obs']}  "
          f"R²/PseudoR²={r2:.4f}  "
          f"Moran I={store['moran_I']:.4f}")
print("\nProceed to Script 04 for comparison tables and exports.")
