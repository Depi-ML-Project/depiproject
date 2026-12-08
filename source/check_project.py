"""Read-only checks. Run from any folder; no downloads or training."""
from pathlib import Path
import json
import sqlite3
import pandas as pd
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from source.paths import DB, RAW, FEATURES, DEMO, MODELS, COMMON_COMPARISON


def main():
    required = [DB, RAW, FEATURES, DEMO, MODELS / "logistic_regression.joblib",
                MODELS / "random_forest.joblib", MODELS / "xgboost.joblib", COMMON_COMPARISON]
    for name in required:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
    full = pd.read_csv(ROOT / FEATURES, parse_dates=["date"])
    demo = pd.read_parquet(ROOT / DEMO)
    assert not full.duplicated(["symbol", "date"]).any(), "Duplicate stock/date in features"
    assert not demo.duplicated(["symbol", "date"]).any(), "Duplicate stock/date in demo"
    # Compare with the original date representation, without changing either input.
    f = full.copy()
    f["date"] = f["date"].dt.strftime("%Y-%m-%d")
    d = demo.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    match = d.merge(f, on=["symbol", "date"], how="left", suffixes=("_demo", "_full"),
                    indicator=True, validate="one_to_one")
    assert match["_merge"].eq("both").all(), "Demo keys missing in full data"
    for col in d.select_dtypes("number").columns:
        assert np.allclose(match[col + "_demo"], match[col + "_full"], equal_nan=True), col
    for col in ["company", "sector"]:
        assert match[col + "_demo"].fillna("").eq(match[col + "_full"].fillna("")).all(), col
    conn = sqlite3.connect((ROOT / DB).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        db_info = conn.execute("SELECT COUNT(*), MIN(date), MAX(date) FROM prices").fetchone()
        database = pd.read_sql("SELECT p.*, c.company, c.sector FROM prices p LEFT JOIN companies c ON p.symbol=c.symbol ORDER BY p.symbol,p.date", conn)
    finally:
        conn.close()
    raw = pd.read_csv(ROOT / RAW)
    for col in ["company", "sector"]:
        raw[col] = raw[col].fillna("")
        database[col] = database[col].fillna("")
    pd.testing.assert_frame_equal(raw, database, check_dtype=False, check_exact=False,
                                  rtol=1e-12, atol=1e-12)
    info = {"database_rows": db_info[0], "database_start": db_info[1], "database_end": db_info[2],
            "features_rows": len(full), "features_symbols": full.symbol.nunique(),
            "features_start": str(full.date.min().date()), "features_end": str(full.date.max().date()),
            "demo_rows": len(demo), "demo_symbols": demo.symbol.nunique(),
            "demo_is_subset": True, "raw_matches_database": True}
    print(json.dumps(info, indent=2))
    print("Checks passed. Raw and cleaned data have different snapshot dates; see README.md.")
    return info


if __name__ == "__main__":
    main()
