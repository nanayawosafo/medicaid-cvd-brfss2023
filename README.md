# Coverage and the Heart: Medicaid Expansion, Access to Care, and CVD (BRFSS 2023)

Reproducible analysis for a capstone project by Nana Yaw A. Osafo (Howard University).
It compares U.S. adults in Medicaid expansion and non-expansion states on access to care,
preventive care, and self-reported cardiovascular disease, using survey-weighted statistics,
machine learning (logistic regression, random forest, XGBoost, SHAP), and spatial analysis
(Moran's I, LISA).

## Data
- **BRFSS 2023** (CDC): download *2023 BRFSS Data (SAS Transport Format)*, `LLCP2023XPT.zip`, from
  https://www.cdc.gov/brfss/annual_data/annual_2023.html. The raw file is not stored in this repo.
- **Medicaid expansion status** (KFF), as of Jan 1, 2023, is coded in `src/brfss_core.py`
  (12 non-expansion states: AL, FL, GA, KS, MS, NC, SC, SD, TN, TX, WI, WY).
- State boundaries are downloaded automatically by `04_spatial.py`.
- Note: Kentucky and Pennsylvania are not in the 2023 BRFSS release.

## Setup
```bash
git clone https://github.com/nanasafo/medicaid-cvd-brfss2023.git
cd medicaid-cvd-brfss2023
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python run_all.py path/to/LLCP2023XPT.zip            # full pipeline (~30 min on one core)
python run_all.py path/to/LLCP2023XPT.zip --skip-ml  # without the ML step (~5 min)
```
All outputs are written to `work/`. Steps can also be run one at a time from inside `work/`,
e.g. `cd work && python ../src/02_analysis.py`.

| Step | Script | Output (in `work/`) |
|---|---|---|
| 1 | `01_subset.py` | `brfss2023_subset.parquet` (425,106 adults, 23 variables) |
| 2 | `02_analysis.py` (runs `brfss_core.py`) | `results_overall.csv`, `results_subgroups.csv`, `results_models.csv` |
| 3 | `03_sensitivity.py` | `results_sensitivity.csv` (+ South region; excluding SD & NC) |
| 4 | `04_spatial.py` | `states_results.geojson`, `lisa.csv`, Moran's I (printed) |
| 5 | `05_figures.py` | `figA.png`, `figB.png`, `figC.png` |
| 6 | `06_ml_models.py cvd_any costbar` | `ml_performance.csv`, ROC/calibration plots, SHAP plots |
| 7 | `07_check_with_samplics.py` | Independent check of prevalences (differences should be ~0) |
| 8 | `08_table1.py` | `table1.csv` |
| 9 | `09_report_tables.py` | `tables.json` (report tables) |
| 10 | `10_dashboard.py` | `dashboard.png` |

## Methods in brief
Survey design: weights `_LLCPWT`, strata `_STSTR`, PSUs `_PSU`; Taylor-linearized variance;
single-PSU strata centered on the grand mean (like R `survey.lonely.psu = "adjust"`).
Prevalences are age-standardized to the pooled 2023 adult population. Prevalences and CIs
were verified against samplics 0.6.0 (agreement to three decimals).

## Key results
| Measure (age-adjusted) | Expansion | Non-expansion |
|---|---|---|
| Uninsured | 6.9% | 12.4% |
| Skipped doctor due to cost | 10.3% | 14.5% |
| Heart attack, CHD, or stroke | 8.4% | 9.6% |

The CVD difference disappears after adjusting for Southern region (OR 0.99, 95% CI 0.94-1.05);
access-to-care differences remain. Results are associations from cross-sectional data, not causal effects.
