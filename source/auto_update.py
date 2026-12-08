"""Daily dashboard refresh.

Updates the price database and raw CSV in 1_data_pipeline/data, and publishes a dashboard
snapshot in 1_data_pipeline/data/live. features.csv, the demo file and the trained models
are never overwritten.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import os
import sqlite3
import uuid
import shutil
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from filelock import FileLock, Timeout
import yfinance as yf

from source.paths import DB, RAW, FEATURES, DEMO, LIVE

ROOT = Path(__file__).resolve().parents[1]
PRICE_COLS = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume']
FEATURE_COLS = ['return', 'volatility_20', 'rsi_14', 'volume_change',
                'close_vs_ma20', 'close_vs_ma50', 'ma20_vs_ma50']


def latest_completed_session(now=None):
    now = pd.Timestamp(now if now is not None else datetime.now(timezone.utc))
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    schedule = mcal.get_calendar('NYSE').schedule(
        start_date=(now - pd.Timedelta(days=20)).date(), end_date=now.date())
    # Allow the provider time to finalize daily bars, including on early-close days.
    finished = schedule[schedule.market_close + pd.Timedelta(minutes=20) <= now]
    if finished.empty:
        raise RuntimeError('No completed market session was found.')
    return finished.index[-1].date().isoformat()


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return {}


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def get_dataset_path(root, demo=False):
    root = Path(root)
    pointer = _read_json(root / LIVE / 'current.json')
    snapshot = root / LIVE / 'snapshots' / pointer.get('snapshot', '__missing__')
    name = 'prices_demo.parquet' if demo else 'features.csv'
    if (snapshot / name).is_file():
        return snapshot / name
    return root / (DEMO if demo else FEATURES)


def build_dashboard_features(raw):
    """Use only observations through each row, and keep final rows for live inference."""
    d = raw.copy()
    d['date'] = pd.to_datetime(d['date'])
    d = d.sort_values(['symbol', 'date']).drop_duplicates(['symbol', 'date'], keep='last')
    good = d[['open', 'high', 'low', 'close']].gt(0).all(axis=1)
    good &= d['high'].ge(d[['open', 'close', 'low']].max(axis=1) - 1e-6)
    good &= d['low'].le(d[['open', 'close', 'high']].min(axis=1) + 1e-6)
    good &= d['volume'].ge(0)
    d = d[good].reset_index(drop=True)
    g = d.groupby('symbol', sort=False)
    d['return'] = g.close.pct_change(fill_method=None)
    d['ma_20'] = g.close.transform(lambda s: s.rolling(20).mean())
    d['ma_50'] = g.close.transform(lambda s: s.rolling(50).mean())
    d['volatility_20'] = d.groupby('symbol')['return'].transform(lambda s: s.rolling(20).std())
    def rsi(s):
        delta = s.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        value = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
        return value.mask((loss == 0) & (gain > 0), 100).mask((loss == 0) & (gain == 0), 50)
    d['rsi_14'] = g.close.transform(rsi)
    # A zero-volume session does not establish a valid volume-change denominator.
    vol = d.volume.where(d.volume > 0)
    d['volume_change'] = vol.groupby(d.symbol).pct_change(fill_method=None)
    d['close_vs_ma20'] = d.close / d.ma_20 - 1
    d['close_vs_ma50'] = d.close / d.ma_50 - 1
    d['ma20_vs_ma50'] = d.ma_20 / d.ma_50 - 1
    next_close = g.close.shift(-1)
    d['target'] = (next_close > d.close).astype('Int64').where(next_close.notna())
    # Keep benchmark rows even though benchmark volume may be zero.
    ready = d.ma_50.notna() & d.volatility_20.notna() & d.rsi_14.notna()
    d = d[ready].replace([np.inf, -np.inf], np.nan).copy()
    d['date'] = d.date.dt.strftime('%Y-%m-%d')
    return d


def _download(symbols, start, end):
    # Fail early when the provider is unavailable, before requesting the full universe.
    probe_start = (pd.Timestamp(end) - pd.Timedelta(days=10)).date().isoformat()
    probe = yf.download('^GSPC', start=probe_start, end=end, auto_adjust=True,
                        interval='1d', progress=False, threads=False, timeout=8)
    if probe is None or probe.empty:
        raise RuntimeError('The price provider is currently unavailable. Try Update data now later.')
    return yf.download(symbols, start=start, end=end, auto_adjust=True, interval='1d',
                       group_by='ticker', progress=False, threads=4, timeout=15)


def refresh_data(root=ROOT, force=False, now=None, downloader=None):
    root = Path(root); live = root / LIVE; live.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp(now if now is not None else datetime.now(timezone.utc))
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    def work():
        previous = _read_json(live / 'update_status.json')
        expected = latest_completed_session(now)
        attempted = pd.to_datetime(previous.get('checked_at'), utc=True, errors='coerce')
        # Successful snapshots last for the session; failures retry after ten minutes.
        snapshot_exists = get_dataset_path(root) != root / FEATURES
        if not force and previous.get('expected_session') == expected and snapshot_exists:
            if previous.get('status') == 'updated' and not previous.get('failed_symbols'):
                return previous
        if not force and pd.notna(attempted) and now-attempted < pd.Timedelta(minutes=10):
            return previous
        status = {'checked_at': now.isoformat(), 'expected_session': expected, 'status': 'failed'}
        stage = None
        try:
            with sqlite3.connect((root / DB).resolve().as_uri() + '?mode=ro', uri=True) as conn:
                old = pd.read_sql('SELECT * FROM prices ORDER BY symbol,date', conn)
                companies = pd.read_sql('SELECT symbol,company,sector FROM companies', conn)
            symbols = sorted(old.symbol.unique())  # Keep the project's existing universe.
            # Re-fetch adjusted history to avoid mixing differently split/dividend-adjusted prices.
            start = min(str(old.date.min())[:10], '2015-01-01')
            end = (pd.Timestamp(expected) + pd.Timedelta(days=1)).date().isoformat()
            batch = (downloader or _download)(symbols, start, end)
            if batch is None or batch.empty:
                raise RuntimeError('The price provider returned no data. Check the connection or try again later.')
            replacements = [];failed=[]
            for symbol in symbols:
                try:
                    if isinstance(batch.columns, pd.MultiIndex):
                        frame = batch[symbol].copy()
                    elif len(symbols) == 1:
                        frame = batch.copy()
                    else:
                        raise ValueError('Unexpected response format')
                    frame.columns = [str(x).lower() for x in frame.columns]
                    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
                    frame['date'] = frame.index.strftime('%Y-%m-%d');frame['symbol'] = symbol
                    frame = frame.dropna(subset=['open','high','low','close','volume'])
                    frame = frame[frame['date'].le(expected)][PRICE_COLS]
                    prior = old[old.symbol.eq(symbol)]
                    # Never replace a long stored history with a short/truncated provider response.
                    if len(frame) < max(60, int(len(prior)*0.95)):
                        raise ValueError('Incomplete history')
                    if not frame['date'].max() >= expected:
                        raise ValueError('Latest completed session unavailable')
                    replacements.append(frame)
                except (KeyError, ValueError, TypeError):
                    failed.append(symbol)
            if not replacements:
                raise RuntimeError('No symbol returned a complete updated history. The saved dataset is still available.')
            fresh = pd.concat(replacements, ignore_index=True)
            replaced = set(fresh.symbol)
            combined = pd.concat([old[~old.symbol.isin(replaced)],fresh],ignore_index=True)
            combined = combined.drop_duplicates(['symbol','date'],keep='last').sort_values(['symbol','date'])
            raw = combined.merge(companies.drop_duplicates('symbol'),on='symbol',how='left')
            features = build_dashboard_features(raw)
            if features.empty:
                raise RuntimeError('Not enough usable data to calculate the indicators.')
            original_demo = pd.read_parquet(root / DEMO,columns=['symbol'])
            demo = features[features.symbol.isin(original_demo.symbol.unique()) & features.date.ge('2020-01-01')]
            if demo.empty:
                raise RuntimeError('The updated demo subset is empty.')
            name = now.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
            stage = live / 'snapshots' / name;stage.mkdir(parents=True)
            features.to_csv(stage/'features.csv',index=False);demo.to_parquet(stage/'prices_demo.parquet',index=False)
            raw.to_csv(stage/'prices_raw.csv',index=False)
            status.update(status='updated',last_data_date=str(features.date.max()),
                          updated_symbols=len(replaced),failed_symbols=failed,
                          snapshot=name,feature_method='rolling means/std; Wilder-style RSI14; fractional volume change')
            _write_json(stage/'metadata.json',status)
            # Transactional upsert; do not delete retained histories for unavailable symbols.
            with sqlite3.connect(root/DB) as conn:
                for symbol in replaced:
                    conn.execute('DELETE FROM prices WHERE symbol=?',(symbol,))
                conn.executemany('INSERT INTO prices (symbol,date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)',
                                 fresh[PRICE_COLS].itertuples(index=False,name=None))
            raw_tmp = (root/RAW).with_name(RAW.name + '.tmp');raw_tmp.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(stage/'prices_raw.csv',raw_tmp);os.replace(raw_tmp,root/RAW)
            _write_json(live/'current.json',{'snapshot':name})
            _write_json(live/'update_status.json',status)
            # Keep current + previous successful generation, not an ever-growing daily archive.
            for folder in sorted((live/'snapshots').iterdir(),reverse=True)[2:]:
                if folder.is_dir():shutil.rmtree(folder,ignore_errors=True)
            return status
        except Exception as exc:
            status['message']=str(exc)
            if stage is not None and _read_json(live/'current.json').get('snapshot') != stage.name:
                shutil.rmtree(stage,ignore_errors=True)
            _write_json(live/'update_status.json',status)
            return status
    try:
        with FileLock(str(live/'refresh.lock'),timeout=1):
            return work()
    except Timeout:
        return {'status':'busy','message':'Another session is updating data. Showing the last saved dataset.'}
    except Exception as exc:
        return {'status':'failed','message':str(exc)}


if __name__ == '__main__':
    print(json.dumps(refresh_data(force=True),indent=2))
