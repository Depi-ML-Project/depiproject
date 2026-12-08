"""Project folder layout in one place. Paths are relative to the project root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 1. Data pipeline
DATA = Path("1_data_pipeline/data")
DB = DATA / "market.db"
RAW = DATA / "raw/prices_raw.csv"
FEATURES = DATA / "processed/features.csv"
FEATURES_REBUILT = DATA / "processed/features_rebuilt.csv"
DEMO = DATA / "demo/prices_demo.parquet"
LIVE = DATA / "live"

# 2. EDA
EDA_OUTPUTS = Path("2_eda/eda_outputs")
DEMO_EDA_OUTPUTS = Path("2_eda/demo_outputs")

# 3. Machine learning
MODELS = Path("3_machine_learning/models")
ML_REPORTS = Path("3_machine_learning/reports")
COMMON_COMPARISON = ML_REPORTS / "common_test_comparison.csv"
