"""Rolling evaluation windows: slices of one continuous run, or independent restarts."""
import math

import numpy as np
import pandas as pd

MAX_WINDOWS = 400


def rolling_windows(start, end, length_months, step_months):
    """Full windows [left, right) inside [start, end]; the last partial window is dropped."""
    for value, label in ((length_months, '窗長'), (step_months, '移動間隔')):
        if type(value) is not int or not 1 <= value <= 120:
            raise ValueError(f'{label}須是 1–120 的整數月數')
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()+pd.Timedelta(days=1)
    windows, left = [], start
    while True:
        right = left+pd.DateOffset(months=length_months)
        if right > end:
            break
        windows.append((left, right))
        if len(windows) > MAX_WINDOWS:
            raise ValueError(f'最多 {MAX_WINDOWS} 窗，請縮短期間或加大移動間隔')
        left = left+pd.DateOffset(months=step_months)
    if not windows:
        raise ValueError('期間不足一個完整窗長')
    return windows


def _closed_trades(records, left, right):
    if records is None or records.empty or 'close_Time' not in records:
        return records.iloc[0:0] if records is not None else pd.DataFrame()
    closed = pd.to_datetime(records.close_Time, errors='coerce')
    closed = closed.dt.tz_convert('Asia/Taipei').dt.tz_localize(None) if closed.dt.tz is not None else closed
    return records.loc[(closed >= left) & (closed < right)]


def slice_continuous(record, windows):
    """Mode A: one continuous run, measured inside each window (positions carry over)."""
    from equity import window_metrics
    from result_statistics import record_equity
    equity = record_equity(record)
    if not equity or equity.get('curve') is None:
        raise ValueError('這筆紀錄沒有權益曲線；請重新回測後再做滾動評估。')
    curve = equity['curve'].assign(time=lambda frame: pd.to_datetime(frame.time))
    capital = float(equity['costs']['capital'])
    first, last = curve.time.min(), curve.time.max()
    rows = []
    for index, (left, right) in enumerate(windows, 1):
        if right <= first or left > last:
            continue
        metrics = window_metrics(curve, left, right, capital)
        if metrics is None:
            continue
        trades = _closed_trades(record.get('Records'), left, right)
        profit = pd.to_numeric(trades.get('profit', pd.Series(dtype=float)), errors='coerce')
        held = curve.loc[curve.time < left].qty
        rows.append({'窗': index, '起日': left.date().isoformat(), '迄日': (right-pd.Timedelta(days=1)).date().isoformat(),
                     '淨損益': round(metrics['profit']), '權益MDD': round(metrics['mdd']),
                     'MDD%': round(metrics['mdd_pct'], 2) if metrics['mdd_pct'] is not None else None,
                     '平倉筆數': int(len(trades)), '勝率%': round(100*float((profit > 0).mean()), 1) if len(profit) else None,
                     '平倉點數': round(float(profit.sum())) if len(profit) else 0,
                     '期初持倉口數': float(held.iloc[-1]) if len(held) else 0.,
                     '資料涵蓋': bool(left+pd.Timedelta(days=7) >= first and right-pd.Timedelta(days=7) <= last)})
    return pd.DataFrame(rows)


def window_statistics(rows, profit='淨損益', mdd='權益MDD'):
    """Distribution-level summary; overlapping windows are not independent samples."""
    if rows is None or rows.empty:
        return {}
    values = pd.to_numeric(rows[profit], errors='coerce').dropna()
    drawdowns = pd.to_numeric(rows[mdd], errors='coerce').dropna()
    if values.empty:
        return {}
    return {'窗數': int(len(values)), '獲利窗比例%': round(100*float((values > 0).mean()), 1),
            '中位數': round(float(values.median())), 'P10': round(float(values.quantile(.1))),
            '最差窗': round(float(values.min())), '最佳窗': round(float(values.max())),
            '最差窗MDD': round(float(drawdowns.min())) if len(drawdowns) else None,
            'MDD中位數': round(float(drawdowns.median())) if len(drawdowns) else None}


def run_restarts(engine, mode, config, costs, windows, report, run_strategy):
    """Mode B: each window starts flat and is closed at its end (runs in the worker)."""
    from runner import attach_equity, run_period
    rows = []
    for index, (left, right) in enumerate(windows, 1):
        report(stage='滾動回測', current=index-1, total=len(windows))
        period = (left.date().isoformat(), (right-pd.Timedelta(days=1)).date().isoformat())
        row = {'窗': index, '起日': period[0], '迄日': period[1]}
        try:
            with run_period(engine, mode, period) as bounds:
                results = run_strategy(engine, config, mode)
        except ValueError as error:
            rows.append({**row, '略過原因': str(error)})
            continue
        detail = attach_equity(results, engine, mode, config, costs, bounds) or {}
        summary = results.get('Summary') or {}
        records = results.get('Records')
        ended = int((records.close_reason.astype(str) == '回測結束').sum()) if records is not None and 'close_reason' in records else 0
        rows.append({**row, '淨損益': summary.get('NetProfit'), '權益MDD': summary.get('EquityMDD'),
                     'MDD%': summary.get('EquityMDDPct'), '平倉筆數': summary.get('TotalTrade', 0),
                     '勝率%': summary.get('WinRate'), '平倉點數': summary.get('TotalProfit', 0),
                     '窗末強制平倉筆數': ended, '成本': summary.get('TradingCost'),
                     '資金': (detail.get('costs') or {}).get('capital')})
        del results
    report(stage='滾動回測', current=len(windows), total=len(windows))
    return [{key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()} for row in rows]


def finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None
