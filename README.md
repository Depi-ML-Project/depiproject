# Financial Market Risk & Opportunity Analyzer

An automated pipeline that collects S&P 500 stock prices, analyzes them (EDA), compares three ML models for next-day direction, and shows everything in an interactive Streamlit dashboard.

> Academic project. Model outputs are historical statistics, **not investment advice**.

Full report: `PROJECT_REPORT.pdf`

## Project structure

```
app.py                      Streamlit interface and saved model predictions
source/                     Scripts that run tasks (paths are set in source/paths.py)
  auto_update.py            The application's automatic refresh
  collect_data.py           Manual collection and raw-data export
  build_features.py         Separate optional 14-input experiment (step 1)
  train_models.py           Separate optional 14-input experiment (step 2)
  xgboost_utils.py          Shared XGBoost inputs, time checks and saved reports
  check_project.py          Read-only checks of data and models
  paths.py                  Folder layout in one place
notebooks/                  Step-by-step experiments, charts and observations
  Market_EDA.ipynb
  Logistic_Regression_Student.ipynb
  RandomForest_test.ipynb
  XGBoost_Test.ipynb

1_data_pipeline/data/       market.db, raw/, processed/features.csv, demo/
2_eda/eda_outputs/          EDA tables and findings.md
3_machine_learning/         models/ (3 saved models) and reports/ (metrics, figures, LR report PDF)
4_dashboard/                SETUP_WINDOWS.bat, RUN_APP.bat, presentation script
```

## How to run (Windows)

Run every command from the project folder (the folder that contains `app.py`).

**Option A: conda**

```bat
conda activate env_name
cd /d "PATH\TO\Market_Project_Auto_Update"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Option B: no conda.** Double-click `4_dashboard\SETUP_WINDOWS.bat` once, then `4_dashboard\RUN_APP.bat`.

Open the `localhost` link that appears and keep the terminal open.

## Other commands (optional)

| Task | Command |
|---|---|
| Check data and models (read-only) | `python source\check_project.py` |
| Update prices manually | `python -m source.auto_update` |
| Collect / extend raw data (needs internet) | `python source\collect_data.py` |
| Optional 14-input experiment | `python source\build_features.py` then `python source\train_models.py` |
| Notebooks | Open in VS Code or Jupyter, select the project environment as the kernel, then **Run All** |

## What happens when the dashboard opens

- It finds the latest completed NYSE session and downloads adjusted daily prices from Yahoo Finance for the project's 100 symbols.
- It updates `1_data_pipeline/data/market.db` and `raw/prices_raw.csv`, recomputes indicators, and saves a dashboard snapshot in `1_data_pipeline/data/live/`.
- `features.csv`, the demo file and the trained models are **never** changed by the app.
- If the internet or Yahoo fails, the last saved data is shown.

## Data snapshot shipped in this folder

| File | Rows | Symbols | Dates |
|---|---|---|---|
| `market.db` / `prices_raw.csv` | 295,153 | 100 | 2015-01-02 to 2026-12-04 |
| `features.csv` (cleaned, used for EDA and training) | 289,548 | 100 incl. ^GSPC | 2015-03-16 to 2026-11-24 |
| `prices_demo.parquet` | 51,648 | 30 | 2020-01-02 to 2026-11-24 |

After the dashboard or `collect_data.py` runs, `market.db` and `prices_raw.csv` contain newer days. That is expected.

## Main results (saved, same 43,659 stock test rows)

| Model | Accuracy | ROC AUC |
|---|---|---|
| Always "up" baseline | 51.32% | 0.500 |
| Logistic Regression | 51.34% | 0.511 |
| Random Forest | 51.25% | 0.507 |
| XGBoost | 51.26% | 0.510 |

No model clearly beats the simple baseline. Daily direction is very hard to predict.
