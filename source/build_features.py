"""Optional new 14-input dataset. Does not overwrite the supplied features.csv.
This preparation differs from the earlier notebook experiment.
"""
import sqlite3
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from source.paths import DB, FEATURES_REBUILT

DB_PATH = ROOT / DB
OUT_PATH = ROOT / FEATURES_REBUILT

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    return rsi.mask((loss == 0) & (gain == 0), 50)

def build_full_dataset() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        prices = pd.read_sql_query(
            """
            SELECT p.symbol, c.company, c.sector, p.date,
                   p.open, p.high, p.low, p.close, p.volume
            FROM prices p
            LEFT JOIN companies c ON p.symbol = c.symbol
            ORDER BY p.symbol, p.date
            """,
            conn,
        )

    prices["sector"] = prices["sector"].fillna("Benchmark")
    prices["date"] = pd.to_datetime(prices["date"])

    # 1. Data Cleaning: enforce positive prices/volumes & valid OHLC bounds
    prices = prices[prices[["open", "high", "low", "close"]].gt(0).all(axis=1) &
                    ((prices["volume"] > 0) | prices["symbol"].eq("^GSPC"))].copy()
    prices["high"] = prices[["high", "open", "close"]].max(axis=1)
    prices["low"] = prices[["low", "open", "close"]].min(axis=1)
    prices = prices.drop_duplicates(subset=["symbol", "date"]).sort_values(["symbol", "date"])

    # 2. Per-Symbol Technical & Return Features
    grp = prices.groupby("symbol", group_keys=False)
    prices["return"] = grp["close"].pct_change(fill_method=None)
    prices["log_return"] = np.log(prices["close"] / grp["close"].shift(1))
    prices["return_5d"] = grp["close"].pct_change(5, fill_method=None)
    prices["return_20d"] = grp["close"].pct_change(20, fill_method=None)
    prices["volatility_20"] = grp["return"].transform(lambda s: s.rolling(20).std())
    prices["ma_20"] = grp["close"].transform(lambda s: s.rolling(20).mean())
    prices["ma_50"] = grp["close"].transform(lambda s: s.rolling(50).mean())
    prices["rsi_14"] = grp["close"].transform(lambda s: compute_rsi(s, 14))
    prices["volume_change"] = grp["volume"].pct_change()
    prices["volume_z20"] = grp["volume"].transform(
        lambda s: (s - s.rolling(20).mean()) / s.rolling(20).std().replace(0, np.nan)
    )
    prices["intraday_range"] = (prices["high"] - prices["low"]) / prices["close"]

    # 3. Cross-sectional and benchmark-relative features (experimental inputs)
    bench = prices[prices["symbol"] == "^GSPC"][["date", "return", "return_5d"]].rename(
        columns={"return": "mkt_return", "return_5d": "mkt_return_5d"}
    )
    prices = prices.merge(bench, on="date", how="left")
    prices["excess_return_1d"] = prices["return"] - prices["mkt_return"]
    prices["excess_return_5d"] = prices["return_5d"] - prices["mkt_return_5d"]

    sector_daily = (
        prices[prices["symbol"] != "^GSPC"]
        .groupby(["date", "sector"])["return"]
        .transform("mean")
    )
    prices["sector_excess_return"] = prices["return"] - sector_daily

    prices["close_vs_ma20"] = prices["close"] / prices["ma_20"] - 1
    prices["close_vs_ma50"] = prices["close"] / prices["ma_50"] - 1
    prices["ma20_vs_ma50"] = prices["ma_20"] / prices["ma_50"] - 1

    # 4. Target Definition: Next-day positive return (strictly verified, no unverified trailing rows)
    # Recreate groups after merge, which changes row indexes.
    prices = prices.sort_values(["symbol", "date"]).reset_index(drop=True)
    grp = prices.groupby("symbol", group_keys=False)
    prices["next_close"] = grp["close"].shift(-1)
    prices["next_date"] = grp["date"].shift(-1)
    sessions = pd.Series(sorted(prices["date"].unique()))
    expected_next = dict(zip(sessions, sessions.shift(-1)))
    prices["label_valid"] = prices["next_date"].eq(prices["date"].map(expected_next))
    prices["next_return"] = (prices["next_close"] - prices["close"]) / prices["close"]
    prices["target"] = (prices["next_return"] > 0).astype(int)

    clean_df = prices.dropna(subset=["ma_50", "volatility_20", "rsi_14", "volume_change", "next_close"]).copy()
    clean_df = clean_df[clean_df["label_valid"]].copy()
    clean_df = clean_df.drop(columns=["next_close", "next_return", "label_valid"])
    clean_df = clean_df.replace([np.inf, -np.inf], np.nan)
    clean_df["date"] = clean_df["date"].dt.strftime("%Y-%m-%d")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"Saved clean full dataset: {len(clean_df):,} rows across {clean_df['symbol'].nunique()} symbols -> {OUT_PATH}")

if __name__ == "__main__":
    build_full_dataset()