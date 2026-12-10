'''市場資訊：期交所選擇權每日 Delta 值 + 各履約價未平倉量 (流動性資訊)、DB 的 P/C Ratio

- Delta：{DATA_PATH}/option-delta/YYYY/YYYYMM/YYYY-MM-DD-delta.csv (當天最新一版)
         以及 YYYY-MM-DD-delta-HHMM.csv (每次公布各存一版；一天公布兩次：盤前、收盤後)
- 未平倉：{DATA_PATH}/option-liquidity/YYYY/YYYYMM/YYYY-MM-DD-liquidity.csv
- P/C Ratio 與每日買賣權未平倉合計：DB put_call_ratio
Delta 與未平倉的日期分開選；未平倉／P/C 選某一天時，前端把 Delta 跳到該天最新一版
'''
import re
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd

from .payoff import DATE_RE, PROJECT, UNDERLYING, _data_path, _published

KINDS = {'delta': ('option-delta', 'delta', 'crawl_option_delta'),
         'oi': ('option-liquidity', 'liquidity', 'crawl_option_liquidity')}
VERSION_RE = re.compile(r'^(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2})$')

_lock = threading.Lock()
_tables: dict = {}


def _file(kind: str, date: str) -> Path:
    folder, suffix, _ = KINDS[kind]
    year, month, _ = date.split('-')
    return _data_path() / folder / year / f'{year}{month}' / f'{date}-{suffix}.csv'


def _hhmm(published: str) -> str:
    stamp = pd.to_datetime(published, errors='coerce')
    return stamp.strftime('%H:%M') if pd.notna(stamp) else ''


def _delta_versions() -> list:
    '''所有 Delta 版本 (新到舊)：[{version: 'YYYY-MM-DD HH:MM', date, time, published, path}]'''
    root = _data_path() / 'option-delta'
    found: dict = {}
    for path in root.glob('*/*/*-delta*.csv') if root.exists() else []:
        date = path.name[:10]
        if not DATE_RE.match(date):
            continue
        m = re.match(r'^\d{4}-\d{2}-\d{2}-delta-(\d{2})(\d{2})\.csv$', path.name)
        if m:
            time = f'{m[1]}:{m[2]}'
        elif path.name == f'{date}-delta.csv':
            time = _hhmm(_published(path)) or '--:--'
        else:
            continue
        key = f'{date} {time}'
        # 同一版優先用 -HHMM 存檔 (最新一版檔案之後可能被覆蓋)
        if m or key not in found:
            found[key] = {'version': key, 'date': date, 'time': time, 'published': _published(path), 'path': path}
    return sorted(found.values(), key=lambda v: v['version'], reverse=True)


def _pcr_rows() -> list:
    '''DB put_call_ratio 全部：[[日期, 買權未平倉, 賣權未平倉, P/C Ratio]] (舊到新)'''
    from trader.utils.database import db
    from trader.utils.database.tables import PutCallRatioList as T
    if not getattr(db, 'HAS_DB', True):
        return []
    session = db.get_session()
    try:
        rows = session.query(T.Date, T.CallOpenInterest, T.PutOpenInterest, T.PutCallRatio).order_by(T.Date).all()
    finally:
        session.close()
    out: dict = {}
    for d, c, p, r in rows:
        out[str(d)[:10]] = [str(d)[:10], float(c or 0), float(p or 0), float(r) if r is not None else None]
    return list(out.values())


def dates() -> dict:
    '''Delta 版本清單 + 未平倉／P/C 日期清單 (都新到舊)'''
    delta = [{k: v for k, v in d.items() if k != 'path'} for d in _delta_versions()]
    oi: dict = {}
    folder, suffix, _ = KINDS['oi']
    root = _data_path() / folder
    for path in root.glob(f'*/*/*-{suffix}.csv') if root.exists() else []:
        date = path.name[:10]
        if DATE_RE.match(date):
            oi[date] = {'date': date, 'oi': _published(path) or '—', 'pcr': None}
    try:
        for d, _, _, r in _pcr_rows()[-400:]:
            oi.setdefault(d, {'date': d, 'oi': None, 'pcr': None})['pcr'] = r
    except Exception:
        pass
    return {'delta': delta, 'oi': sorted(oi.values(), key=lambda d: d['date'], reverse=True)}


def _read(path: Path):
    if not path or not path.exists():
        return None, ''
    df = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    df = df[df['商品'].str.strip() == UNDERLYING].copy()
    df['code'] = df['到期月份(週別)'].str.strip()
    df['K'] = pd.to_numeric(df['履約價格'], errors='coerce')
    df['call'] = df['買賣權'].str.contains('買')
    return df.dropna(subset=['K']), _published(path)


def _delta_path(version: str):
    if not version:
        return None
    m = VERSION_RE.match(version)
    if not m:
        raise ValueError('Delta 版本格式須為 YYYY-MM-DD HH:MM')
    return next((v['path'] for v in _delta_versions() if v['version'] == version), None)


def options(delta: str = '', oi: str = '') -> dict:
    '''某一版 Delta 與某日未平倉量合併 (臺指選擇權各到期)：
    {delta, oi, delta_published, oi_published, expiries:[{code, expiry, rows:[[K, 買權OI, 買權Δ, 賣權Δ, 賣權OI]], call_oi, put_oi}]}'''
    if oi and not DATE_RE.match(str(oi)):
        raise ValueError('未平倉日期格式須為 YYYY-MM-DD')
    delta_path = _delta_path(delta)
    oi_path = _file('oi', oi) if oi else None
    stamps = tuple(p.stat().st_mtime if p and p.exists() else 0 for p in (delta_path, oi_path))
    if not any(stamps):
        raise ValueError('尚未下載所選日期的選擇權資料')
    key = (delta, oi)
    with _lock:
        cached = _tables.get(key)
        if cached and cached[0] == stamps:
            return cached[1]

    delta_df, delta_pub = _read(delta_path)
    oi_df, oi_pub = _read(oi_path)
    expiry_of: dict = {}
    values: dict = {}   # (code, K) -> [callOI, callΔ, putΔ, putOI]
    if delta_df is not None:
        delta_df['v'] = pd.to_numeric(delta_df['Delta值'], errors='coerce')
        for code, exp in delta_df.groupby('code')['契約到期日'].first().items():
            exp = str(exp).strip()
            expiry_of[code] = f'{exp[:4]}-{exp[4:6]}-{exp[6:8]}' if len(exp) == 8 else ''
        for code, k, call, v in delta_df[['code', 'K', 'call', 'v']].itertuples(index=False):
            if pd.notna(v):
                values.setdefault((code, float(k)), [None, None, None, None])[1 if call else 2] = float(v)
    if oi_df is not None:
        oi_df['v'] = pd.to_numeric(oi_df['未沖銷部位(A)'], errors='coerce')
        for code, k, call, v in oi_df[['code', 'K', 'call', 'v']].itertuples(index=False):
            if pd.notna(v):
                values.setdefault((code, float(k)), [None, None, None, None])[0 if call else 3] = int(v)

    expiries = []
    for code in sorted({c for c, _ in values}):
        rows = sorted([[k, *v] for (c, k), v in values.items() if c == code])
        expiries.append({'code': code, 'expiry': expiry_of.get(code, ''), 'rows': rows,
                         'call_oi': sum(r[1] or 0 for r in rows), 'put_oi': sum(r[4] or 0 for r in rows)})
    expiries.sort(key=lambda e: (e['expiry'] or e['code'][:6] + '-99', e['code']))
    result = {'delta': delta, 'oi': oi,
              'date': max(delta[:10], oi or ''),
              'delta_published': delta_pub if delta_df is not None else None,
              'oi_published': oi_pub if oi_df is not None else None, 'expiries': expiries}
    with _lock:
        _tables[key] = (stamps, result)
    return result


def download(kind: str) -> dict:
    '''立即下載今天的 Delta 值或未平倉量 (與排程相同的 run.py 任務)'''
    if kind not in KINDS:
        raise ValueError('kind 須為 delta 或 oi')
    command = [sys.executable, str(PROJECT / 'run.py'), '-TASK', KINDS[kind][2]]
    try:
        subprocess.run(command, cwd=str(PROJECT), capture_output=True, timeout=120,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.TimeoutExpired:
        raise ValueError('下載逾時，請稍後再試')
    return dates()


def pcr_history() -> dict:
    '''P/C Ratio 與每日買賣權未平倉量：{rows:[[日期, 買權未平倉, 賣權未平倉, P/C Ratio]]} (舊到新)'''
    try:
        return {'rows': _pcr_rows()}
    except Exception as error:
        return {'rows': [], 'error': repr(error)}


def put_call_ratio() -> dict:
    '''DB put_call_ratio 最新一筆的買賣權未平倉量比率，附前一筆做漲跌 (網站開啟時讀一次，每次都查 DB)'''
    value = {'ratio': None}
    try:
        from trader.utils.database import db
        from trader.utils.database.tables import PutCallRatioList as T
        if getattr(db, 'HAS_DB', True):
            session = db.get_session()
            try:
                rows = session.query(T.Date, T.PutCallRatio).order_by(T.Date.desc()).limit(2).all()
            finally:
                session.close()
            if rows:
                value = {'ratio': float(rows[0][1]), 'date': str(rows[0][0])[:10],
                         'prev': float(rows[1][1]) if len(rows) > 1 else None}
    except Exception as error:
        value = {'ratio': None, 'error': repr(error)}
    return value
