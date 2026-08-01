# 🗺️ Spatial Determinants of the Gender Activity Gap in Morocco

> **Does geography explain why women participate less in the labour market — and do your neighbours' characteristics matter as much as your own?**

---

## 📸 Preview

| LISA Cluster Map | Choropleth Maps | Moran Scatterplots |
|:---:|:---:|:---:|
| ![LISA](figures/09_lisa_cluster_map.png) | ![Choropleth](figures/08_choropleth_maps.png) | ![Moran](figures/06_moran_scatterplots.png) |

---

## 🎯 Objective

Morocco's gender activity gap — the difference between male and female labour force participation rates — varies dramatically across its 1,499 communes, from near-zero in some urban centres to over 80 percentage points in rural areas. This project asks:

- Which local characteristics (education, household structure, urbanisation) predict the size of the gap?
- Does spatial clustering matter — do high-gap communes cluster together geographically?
- Do the **educational and demographic profiles of neighbouring communes** affect a commune's own gender gap?
- Where are the spatial **hotspots and coldspots** of the gender gap (LISA analysis)?

The analysis moves from OLS through fractional regression and spatially-augmented models, using commune-level census microdata from Morocco's 2024 HCP release.

---

## 📦 Dataset

| Item | Detail |
|---|---|
| **Source** | Haut-Commissariat au Plan (HCP), Morocco — Recensement Général de la Population et de l'Habitat 2024 |
| **Unit of observation** | Commune (municipality) |
| **Coverage** | 1,499 Moroccan communes (full national coverage) |
| **Format** | GeoJSON (polygon geometries + socioeconomic attributes) |
| **Constructed in** | [`morocco-data-pipeline`](https://github.com/majda-eloumami/morocco-data-pipeline) |

### Variables

| Variable | Description | Type |
|---|---|---|
| `activity_gap` | Male minus female activity rate (percentage points) | Outcome |
| `illiteracy` | Share of population aged 10+ who are illiterate (%) | Regressor |
| `secondary_edu` | Share of population with secondary education (%) | Regressor |
| `higher_edu` | Share of population with higher education (%) | Regressor |
| `unemployment` | Commune unemployment rate (%) | Regressor |
| `urban` | Urban = 1, Rural = 0 | Regressor |
| `household_size` | Average number of persons per household | Regressor |
| `working_age_pop` | Share of population aged 15–64 (%) | Regressor |
| `married_pct` | Share of married population (%) | Regressor |

---

## ⚙️ Methodology

The pipeline follows four numbered scripts that run in order:

### Script 01 — Setup & Data Loading
- Detects environment (Colab vs local) and sets all relative paths
- Loads `FINAL_MOROCCO_2024.geojson` produced by `morocco-data-pipeline`
- Validates variables, checks for missing values and boundary observations
- Constructs **KNN k=5** spatial weights (primary) and **Queen contiguity** (robustness)
- VIF check via both statsmodels and spreg

### Script 02 — Descriptive Analysis & LISA
- Descriptive statistics (mean, SD, min/max per variable)
- Urban vs rural comparison with t-tests
- Pearson correlation matrix
- **Global Moran's I** for all continuous variables (KNN k=5 + Queen robustness)
- **Local Moran's I (LISA)** — cluster classification: HH, LL, LH, HL (999 permutations)
- 9 publication-quality figures including the LISA cluster map

### Script 03 — Econometric Models

Four models estimated in sequence, each with full diagnostics:

| # | Model | SE type | Captures |
|---|---|---|---|
| 1 | **OLS Baseline** | HAC (Kelejian-Prucha) | Linear benchmark |
| 2 | **Fractional Logit** | HC1 | Bounded outcome [0, 1] |
| 3 | **SLX** | HAC (Kelejian-Prucha) | Neighbour X spillovers |
| 4 | **Fractional Logit SLX** | HC1 | Bounded outcome + spillovers |

Each model reports:
- RESET / generalised RESET test (functional form)
- Breusch-Pagan and White heteroskedasticity tests
- Moran's I on residuals (spatial dependence check)
- LM Error / LM Lag / Robust LM tests (Florax decision rule)
- **Direct and indirect (spillover) effects** for SLX specifications

> **Model selection:** Robust LM tests on OLS residuals point to SDM/SARAR territory. However, adding spatial lags of X (SLX) eliminates residual spatial dependence entirely (robust LM-Error p = 0.24, robust LM-Lag p = 0.92), making SLX the preferred parsimonious specification. The **Fractional Logit SLX** is the preferred final model.

### Script 04 — Results & Exports
- Model comparison table (R², AIC, LLF, Moran I, diagnostics)
- Direct effects comparison across all four models
- Indirect effects comparison (SLX vs Fractional Logit SLX)
- Full coefficient tables per model
- Exports to CSV and a single `ALL_RESULTS.xlsx` workbook (8 sheets)

---

## 📊 Key Results

### Model Fit

| Model | R² / Pseudo-R² | AIC | Moran I (resid) |
|---|---|---|---|
| OLS | 0.4858 | −4104.4 | 0.244 *** |
| Fractional Logit | 0.0163 | 1350.9 | 0.248 *** |
| SLX | 0.4974 | −4122.7 | 0.246 *** |
| **Fractional Logit SLX** | **0.0167** | **1366.4** | **0.249 ***  ** |

### Direct Effects — Preferred Model (Fractional Logit SLX)

| Variable | Direct APE | Sig | Indirect APE | Sig |
|---|---|---|---|---|
| Illiteracy rate | −0.0016 | *** | +0.0008 | |
| Secondary education | −0.0098 | *** | +0.0009 | |
| Higher education | −0.0061 | *** | −0.0022 | * |
| Unemployment | +0.0004 | ** | +0.0002 | |
| Household size | +0.0185 | *** | +0.0030 | |
| Working-age pop. share | +0.0076 | *** | +0.0047 | *** |
| Married pop. share | +0.0054 | *** | −0.0002 | |
| Urban | −0.0054 | | +0.0232 | * |

### LISA Clusters (p < 0.05, KNN k=5, 999 permutations)

| Cluster | Interpretation |
|---|---|
| 🔴 **HH** | Hotspot — high gap surrounded by high-gap communes |
| 🔵 **LL** | Coldspot — low gap surrounded by low-gap communes |
| 🟦 **LH** | Outlier — low gap surrounded by high-gap communes |
| 🟠 **HL** | Outlier — high gap surrounded by low-gap communes |

---

## 📁 Folder Structure

```
morocco-spatial-analysis/
├── scripts/
│   ├── 01_setup.py              ← Environment, data load, weights, VIF
│   ├── 02_descriptive.py        ← Stats, Moran's I, LISA, 9 figures
│   ├── 03_models.py             ← OLS, Fractional Logit, SLX, FracLogit SLX
│   └── 04_results.py            ← Comparison tables, CSV + Excel exports
├── data/
│   ├── raw/                     ← Original source files (gitignored)
│   └── processed/
│       └── FINAL_MOROCCO_2024.geojson   ← Input (from morocco-data-pipeline)
├── figures/
│   ├── 01_outcome_distribution.png
│   ├── 02_urban_rural_classification.png
│   ├── 03_distribution_by_urban_rural.png
│   ├── 04_scatter_regressors.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_moran_scatterplots.png
│   ├── 07_regional_boxplots.png
│   ├── 08_choropleth_maps.png
│   └── 09_lisa_cluster_map.png
├── outputs/
│   ├── ALL_RESULTS.xlsx
│   ├── DESCRIPTIVE_STATISTICS.xlsx
│   ├── morans_i_results.csv
│   ├── model_comparison.csv
│   ├── direct_effects_comparison.csv
│   ├── indirect_effects_comparison.csv
│   ├── lm_test_summary.csv
│   ├── coefs_OLS.csv
│   ├── coefs_FracLogit.csv
│   ├── coefs_SLX.csv
│   └── coefs_FracLogit_SLX.csv
├── README.md
└── .gitignore
```

---

## ▶️ How to Reproduce

### 1. Clone the repository

```bash
git clone https://github.com/majda-eloumami/morocco-spatial-analysis.git
cd morocco-spatial-analysis
```

### 2. Install dependencies

```bash
pip install geopandas libpysal spreg esda statsmodels openpyxl seaborn
```

### 3. Add the input data

Place `FINAL_MOROCCO_2024.geojson` in `data/processed/`.
This file is produced by the [`morocco-data-pipeline`](https://github.com/majda-eloumami/morocco-data-pipeline) repository.

### 4. Run the scripts in order

```bash
python scripts/01_setup.py
python scripts/02_descriptive.py
python scripts/03_models.py
python scripts/04_results.py
```

All figures are saved to `figures/` and all tables to `outputs/` automatically.

> Each script calls the previous one internally, so running `python scripts/04_results.py` alone executes the full pipeline end-to-end.

---

## 🛠️ Tools & Packages

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| GeoPandas | Spatial data handling and choropleth mapping |
| PySAL / libpysal | Spatial weights (KNN, Queen, Kernel) |
| spreg | Spatial OLS, SLX, LM specification tests |
| ESDA | Global and Local Moran's I (LISA) |
| statsmodels | GLM, Fractional Logit, HAC/HC1 tests |
| NumPy / pandas | Data manipulation and array operations |
| Matplotlib / seaborn | All visualizations |
| openpyxl | Excel export |

---

## 🔭 Future Work

- **LISA sensitivity analysis** — compare cluster maps under Queen and KNN k=8 weights
- **GWR** — Geographically Weighted Regression to map spatial non-stationarity in education effects
- **Panel extension** — add the 2014 census to track how the gap evolved over a decade
- **Spatial Fractional Probit** — extend to a fully spatial fractional model with endogenous spatial lag of *y*
- **Power BI dashboard** — interactive commune-level explorer

---

## 👩‍💻 Author

**Majda El Oumami**
Applied Econometrics | Spatial Analysis | Financial Risk Modelling
[github.com/majda-eloumami](https://github.com/majda-eloumami)

*Part of a portfolio of reproducible econometrics projects covering time series, spatial analysis, microeconometrics, and financial risk modelling.*
