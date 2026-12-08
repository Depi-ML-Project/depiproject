"""
Automated data collection: S&P 500 company list (web scraping)
+ historical prices (yfinance API) -> SQLite + CSV.
Safe to re-run: it keeps the saved stock sample and only downloads new days.

Install:  pip install yfinance pandas requests beautifulsoup4
Run from project root: python source/collect_data.py
"""
from pathlib import Path
import sqlite3
import sys

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from source.paths import DB, RAW

DB_PATH = PROJECT_ROOT / DB
RAW_PATH = PROJECT_ROOT / RAW
START_DATE = "2015-01-01"
STOCKS_PER_SECTOR = 9          # ~99 stocks total
INDEX_SYMBOL = "^GSPC"         # S&P 500 index
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def scrape_sp500():
    """Scrape companies + sectors from Wikipedia with Beautiful Soup."""
    r = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0 (student project)"}, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    rows = []
    for tr in table.find_all("tr")[1:]:
        td = [c.get_text(strip=True) for c in tr.find_all("td")]
        if len(td) >= 4:
            rows.append({
                "symbol": td[0].replace(".", "-"),  # BRK.B -> BRK-B (Yahoo format)
                "company": td[1],
                "sector": td[2],
                "sub_industry": td[3],
            })
    return pd.DataFrame(rows)


def last_date(conn, symbol):
    cur = conn.execute("SELECT MAX(date) FROM prices WHERE symbol = ?", (symbol,))
    return cur.fetchone()[0]


def download_prices(symbol, start):
    df = yf.download(symbol, start=start, progress=False, auto_adjust=True)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["symbol"] = symbol
    return df[["symbol", "date", "open", "high", "low", "close", "volume"]]


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            symbol TEXT, date TEXT, open REAL, high REAL, low REAL,
            close REAL, volume REAL, PRIMARY KEY (symbol, date)
        )
    """)

    # 1) Scrape company list. Keep saved company rows, so stocks that later leave
    #    the S&P 500 list keep their name and sector.
    companies = scrape_sp500()
    companies = companies[companies["symbol"] != "GOOG"]  # same company as GOOGL
    has_companies = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='companies'").fetchone()[0]
    if has_companies:
        saved = pd.read_sql("SELECT symbol FROM companies", conn)["symbol"]
        new_rows = companies[~companies["symbol"].isin(saved)]
        new_rows.to_sql("companies", conn, if_exists="append", index=False)
    else:
        companies.to_sql("companies", conn, if_exists="replace", index=False)

    # 2) Keep the saved stock sample. Sample only when the database is empty,
    #    because the Wikipedia list changes over time.
    saved_symbols = [row[0] for row in conn.execute("SELECT DISTINCT symbol FROM prices ORDER BY symbol")]
    if saved_symbols:
        symbols = saved_symbols
    else:
        sample = companies.groupby("sector").sample(n=STOCKS_PER_SECTOR, random_state=42)
        symbols = sample["symbol"].tolist() + [INDEX_SYMBOL]
    print(f"Scraped {len(companies)} companies, tracking {len(symbols)} symbols")

    # 3) Download only new data for each symbol
    today = pd.Timestamp.today().normalize()
    for sym in symbols:
        last = last_date(conn, sym)
        start = START_DATE if last is None else (pd.to_datetime(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if pd.Timestamp(start) > today:
            print(f"  {sym}: up to date")
            continue
        try:
            df = download_prices(sym, start)
        except Exception as e:
            print(f"  {sym}: failed ({e})")
            continue
        if df.empty:
            print(f"  {sym}: up to date")
            continue
        df.to_sql("prices", conn, if_exists="append", index=False)
        print(f"  {sym}: +{len(df)} rows")

    # 4) Export a flat CSV (prices + sector info)
    out = pd.read_sql(
        "SELECT p.*, c.company, c.sector FROM prices p LEFT JOIN companies c ON p.symbol = c.symbol "
        "ORDER BY p.symbol, p.date",
        conn,
    )
    out.to_csv(RAW_PATH, index=False)
    print(f"Saved {RAW_PATH} ({len(out)} rows)")
    conn.close()


if __name__ == "__main__":
    main()
