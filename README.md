# Next-day extreme-heat prediction for the Washington, DC area

**Dun Xie · DSAN 5550: Data Science & Climate Change · Georgetown University · Fall 2026**

Can simple, cheap, interpretable machine-learning models (logistic regression, random forest)
predict whether **tomorrow** will be an extreme-heat day at Washington Reagan National Airport
better than the two standard forecasting baselines, a **seasonal climatology** and a
**persistence rule** ("today hot → tomorrow hot")?

📄 **Paper:** [`paper/Dun_Xie_DSAN5550_final_paper.pdf`](paper/Dun_Xie_DSAN5550_final_paper.pdf) ·
🖼️ **Poster:** [`poster/Dun_Xie_DSAN5550_poster_24x36.pdf`](poster/Dun_Xie_DSAN5550_poster_24x36.pdf)

## 1. Problem and why it matters

Hot extremes have become more frequent and intense across most land regions since 1950
(IPCC AR6 WGI, Ch. 11), and heat is a major weather-related health hazard. City heat-response
actions (cooling centers, outreach to vulnerable residents, outdoor-work changes) need **a day of
warning**. Operational warnings rely on expensive numerical weather prediction. This project
measures how much skill is available from **cheap, local, auditable** models trained only on one
station's own history, and whether they beat the baselines forecasters actually use. Persistence is
hard to beat because heat waves last several days, but by construction it can never predict the
**first** hot day of a spell. That is where we look for added value.

This is a climate-**adaptation** case study. It does not attribute events to climate change or
project future climates.

## 2. Quick start (reproduce everything)

Requires **Python ≥ 3.10** and internet access on the first run (the pipeline downloads the
12 MB NOAA file itself).

```bash
git clone https://github.com/dx64-maker/dc-extreme-heat.git
cd dc-extreme-heat
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python run_pipeline.py              # download -> clean -> features -> models -> outputs/ (~40 s)
python poster/make_poster_figures.py   # optional: regenerate poster/paper figures
```

Everything is deterministic (`RANDOM_STATE = 5550` in `src/config.py`). A correct run prints
`extreme-heat threshold ... 35.6 C = 96.1 F` and these **test metrics**, which should match
`outputs/metrics_test.csv` in this repo:

```
              model    AP  Brier  precision  recall    F1  TP  FP  FN
  seasonal_baseline 0.064  0.036      0.084   0.448 0.141  13 142  16
        persistence 0.286  0.037      0.517   0.517 0.517  15  14  14
logistic_regression 0.481  0.027      0.396   0.655 0.494  19  29  10
      random_forest 0.535  0.025      0.455   0.517 0.484  15  18  14
```

(Verified by a fresh clone into a clean virtual environment. The baselines and the logistic
regression reproduce exactly; the random forest's tuned decision threshold can move in the third
decimal across scikit-learn versions, which shifts its F1 by about 0.01 and one false alarm
(the committed 0.484 / 18 FP becomes 0.476 / 19 FP under scikit-learn 1.9). Every conclusion
below is unaffected. Each run appends one row per stage to `outputs/emissions.csv`, by design,
so the carbon ledger counts every run.)

## 3. Results at a glance (test set 2021–2025: 765 days, 29 extreme, event rate 0.038)

| Predictor | AP [95% CI] | Brier ↓ | F1 [95% CI] | Onset events caught |
|---|---|---|---|---|
| Seasonal baseline | 0.06 [0.03, 0.13] | 0.036 | 0.14 [0.04, 0.25] | 5 / 14 (but 136 false alarms) |
| Persistence rule | 0.29 [0.09, 0.47] | 0.037 | **0.52** [0.26, 0.68] | **0 / 14** (by construction) |
| Logistic regression | 0.48 [0.21, 0.69] | 0.027 | 0.49 [0.29, 0.62] | 5 / 14 (15 false alarms) |
| Random forest | **0.54** [0.23, 0.75] | **0.025** | 0.48 [0.22, 0.66] | 5 / 14 (10 false alarms) |

Intervals are 95% weekly-block bootstrap intervals (whole weeks resampled, 2,000 replicates).

**Positive findings**
* Both ML models **rank risky days far better** than climatology and persistence (AP 0.54 / 0.48
  vs 0.29 / 0.06). The random forest beats persistence on AP in 98% of paired bootstrap replicates.
* After Platt calibration, both ML models give the **best-calibrated probabilities** (lowest Brier score).
* They are the **only predictors that anticipate heat-spell onsets** with usable precision.
* Drivers are physically sensible: yesterday's max and min temperature, the past week's peak
  temperature and rainfall (`outputs/rf_permutation_importance.csv`, `outputs/logreg_coefficients.csv`).

**Negative / mixed findings (stated plainly)**
* As a **single yes/no alert rule**, neither ML model beats persistence on F1 (0.48–0.49 vs 0.52;
  the paired F1 difference interval straddles 0).
* Before calibration, the class-weighted models had **worse** Brier scores than the baselines
  (0.10 / 0.08). That was fixed with Platt scaling, documented in `outputs/calibration_brier.csv`.
* Only 29 test events, **17 of them in 2024**, so intervals are wide and results lean on one summer.
* Clear misses are abrupt onsets after mild days (e.g. 2023-09-03: 29.4 °C → 36.1 °C), which a single
  station's history cannot see (`outputs/case_examples.csv`).

**Carbon cost:** the tracked compute in one full run takes ~7 s and ~0.04 Wh, about **0.015 g CO₂e**
(CodeCarbon, offline mode, US grid average; `outputs/carbon_summary.csv`).

## 4. Evaluation design and metrics

* **Chronological split by target year:** train 1990–2015, validation 2016–2020, test 2021–2025.
  No random splitting, because consecutive days are dependent and future information must not leak.
* The extreme-heat threshold, imputation medians and scaler are learned on **training data only**.
  Hyperparameters, calibration and decision thresholds are chosen on **validation** data, then
  frozen. The test set is evaluated once.
* **Average precision (AP)** is the primary ranking metric for this rare event (compare against
  the event rate, 0.038).
* **Precision, recall, F1 and confusion matrices** at each model's frozen validation-F1 threshold.
* **Brier score and reliability plot** for probability quality.
* **Onset subset:** days whose previous day was not extreme, where persistence must fail.
* **Year-by-year scores** to check stability, and **weekly-block bootstrap** 95% intervals.

---

## 5. Where each component is (data → method → output)

| Component | File | What it does | Writes |
|---|---|---|---|
| **DATA: acquisition** | `src/data_download.py` | Downloads the raw GHCN-Daily record for station USW00013743 from NOAA NCEI (skipped if `data/raw/USW00013743.csv` already exists) | `data/raw/USW00013743.csv`, `data/raw/DOWNLOAD_LOG.txt` |
| **DATA: refinement** | `src/data_clean.py` | Keeps TMAX/TMIN/PRCP for 1990–2025; removes duplicate dates; sets values that failed NOAA QC to missing; converts tenths → °C / mm; physical-range check; builds a complete daily calendar | `data/processed/daily_clean.csv`, `outputs/cleaning_log.txt` |
| **DATA: features & split** | `src/features.py` | Extreme threshold = P95 of **training-period** May–Sep TMAX; label = next day exceeds it; 1–3-day lags, trailing 7-day summaries (all ending at T-1), seasonal features; chronological split by target year | `data/processed/model_table.csv` |
| **METHOD** | `src/models.py` | Seasonal (monthly-frequency) baseline, persistence rule, logistic regression (standardized), random forest. Median imputation + missingness indicators fit on training data inside each pipeline. Small grid tuned on validation AP; **Platt calibration** fit on validation (fixes probabilities inflated by class weighting); decision threshold = best validation F1, then frozen | – |
| **OUTPUT** | `src/evaluate.py` | Test-set AP, Brier, precision/recall/F1, confusion matrices, onset-day subset, year-by-year scores, PR curve, reliability plot, LR coefficients, RF permutation importance, example hits/misses, **95% weekly-block bootstrap intervals** | `outputs/*` (listed below) |
| **Carbon cost** | `src/carbon.py` | CodeCarbon tracker around each stage (preprocessing, tuning, final training, batch inference); appends, so all runs accumulate; cumulative ledger summarised per stage | `outputs/emissions.csv`, `outputs/runtime_log.csv`, `outputs/carbon_summary.csv` |
| **Poster** | `poster/make_poster_figures.py`, `poster/poster.html` | Print-quality figures from `outputs/` (no retraining) and the 36×24 in poster, rendered to PDF | `poster/Dun_Xie_DSAN5550_poster_24x36.pdf` |
| **Paper** | `paper/main.tex`, `paper/references.bib`, `paper/neurips_2026.sty` | Final paper (NeurIPS 2026 style, `preprint` option) | `paper/Dun_Xie_DSAN5550_final_paper.pdf` |
| **Orchestration** | `run_pipeline.py` | Runs the steps above in order, labelled `# DATA / # METHOD / # OUTPUT` | `outputs/run_summary.json` |
| Settings | `src/config.py` | Station, dates, percentile, split years, paths | – |
| Data docs | `docs/data_dictionary.md` | Every raw and derived column | – |

Each module can also be run on its own, e.g. `python -m src.data_clean`.

## 6. Data

* **Source:** NOAA NCEI GHCN-Daily, station **USW00013743, Washington Reagan National
  Airport, Arlington, VA** (38.847 N, 77.035 W). The station is in Virginia; results apply
  to this station as a case study of the DC area.
* **Period:** 1990-01-01 to 2025-12-31 (the raw file runs from 1936, and the extra years are ignored).
* **Split (by target-day year):** train 1990–2015 · validation 2016–2020 · test 2021–2025.
* The raw file is kept unmodified in `data/raw/`; all cleaning decisions are counted in
  `outputs/cleaning_log.txt`.
* The raw CSV itself is **not** versioned here (12 MB). `python -m src.data_download` fetches
  it from NOAA NCEI into `data/raw/`; `run_pipeline.py` does this automatically on first run.
  The exact source URL, station and download timestamp are recorded in `data/raw/DOWNLOAD_LOG.txt`.

## 7. Outputs (`outputs/`)

| File | Content |
|---|---|
| `metrics_test.csv`, `metrics_val.csv` | AP, Brier, precision, recall, F1, TP/FP/FN/TN, event rate per model |
| `confusion_matrices_test.txt` | confusion matrices for all four predictors |
| `metrics_onset_test.csv` | metrics on days whose previous day was *not* extreme (onset events) |
| `yearly_test.csv`, `fig_yearly_ap.png` | per-year scores and event counts |
| `fig_pr_curve.png` | precision–recall curves (persistence shown as a point) |
| `fig_reliability.png`, `calibration_brier.csv` | reliability plot and Brier score before/after Platt calibration |
| `bootstrap_ci_test.csv` | 95% weekly-block bootstrap intervals (AP, F1, Brier) and paired differences vs. baselines |
| `fig_data_overview.png` | extreme days per year 1990–2025 by split |
| `logreg_coefficients.csv`, `rf_permutation_importance.csv`, `fig_importance.png` | interpretability |
| `case_examples.csv` | strongest hits, missed events and false alarms with recent weather |
| `predictions_test.csv` | per-day probabilities and decisions |
| `tuning_log.csv` | every grid setting and its validation AP |
| `emissions.csv`, `runtime_log.csv`, `carbon_summary.csv` | CodeCarbon energy (kWh) and CO2e per stage, per run and cumulative |
| `run_summary.json` | threshold, row/event counts, chosen hyperparameters and thresholds |

## 8. Rebuilding the poster

```bash
python run_pipeline.py                    # outputs/
python poster/make_poster_figures.py      # poster/figures/*.png
# render poster/poster.html to PDF at 36x24 in, e.g. headless Chrome:
google-chrome --headless --no-pdf-header-footer --print-to-pdf=poster/Dun_Xie_DSAN5550_poster_24x36.pdf poster/poster.html
```

## 9. Building the paper

```bash
cd paper && latexmk -pdf main.tex      # or upload main.tex, references.bib, neurips_2026.sty and figures/ to Overleaf
```

## 10. Limitations
* Retrospective experiment: it assumes day T-1's observations are available when the forecast
  for day T is made. Operational use would need to check real data latency.
* No humidity or numerical-weather-prediction inputs; few extreme events per year.
* The threshold is a research definition, not an NWS heat-advisory criterion.
* CodeCarbon estimates (offline mode, US grid average) cover tracked computation only, not
  the hardware's embodied footprint.
* Single station (in Virginia, on the Potomac); results may not transfer across the city.
* The fixed 1990–2015 threshold comes from a cooler climate than the test years.

## References (selected)
* Menne et al. (2012), *An overview of the Global Historical Climatology Network-Daily database*, J. Atmos. Oceanic Technol. 29:897–910. Data: NOAA NCEI GHCN-Daily, doi:10.7289/V5D21VHZ.
* Seneviratne et al. (2021), *Weather and climate extreme events in a changing climate*, IPCC AR6 WGI Ch. 11.
* Pedregosa et al. (2011), *Scikit-learn: Machine learning in Python*, JMLR 12:2825–2830.
* Platt (1999), *Probabilistic outputs for support vector machines*, Advances in Large Margin Classifiers.
* CodeCarbon, https://docs.codecarbon.io. Full reference list: `paper/references.bib`.
