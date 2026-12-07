"""Composite score of one backtest record, on fixed anchors (never min-max over history).

Dimensions are chosen to be weakly correlated: profit per unit of drawdown, the
drawdown itself, stability across rolling windows, the lower tail of windows,
dependence on a few large trades, sample size and cost sensitivity.  A dimension
without data is N/A and the composite is re-weighted over the available ones.
"""
import math

import numpy as np
import pandas as pd

DIMENSIONS = (
    # key, label, default weight, anchors (score 0, score 100), unit, description
    ('calmar', '年化淨利／MDD', 25, (0., 3.), '倍', '扣成本年化淨利除以權益 MDD 絕對值，0 倍得 0 分，3 倍以上得 100 分。'),
    ('drawdown', '權益 MDD', 20, (-50., 0.), '% 資金', '權益 MDD 佔初始資金的比例，-50% 以下得 0 分，0% 得 100 分。'),
    ('stability', '獲利窗比例', 20, (50., 100.), '%', '3 個月窗、每月移動的連續切片中淨損益為正的比例，50% 得 0 分，100% 得 100 分。'),
    ('tail', '窗損益 P10', 10, (-10., 5.), '% 資金', '滾動窗淨損益的第 10 百分位佔資金比例，-10% 以下得 0 分，+5% 以上得 100 分。'),
    ('concentration', '去除前 5 大後的獲利', 10, (0., .7), '比例', '扣掉獲利最大的 5 個進場後，剩餘點數佔總點數的比例；0 以下得 0 分，0.7 以上得 100 分。'),
    ('sample', '進場次數', 5, (math.log(30), math.log(300)), '次', '獨立進場時點數（對數尺度），30 次得 0 分，300 次以上得 100 分。'),
    ('cost', '成本佔毛利', 10, (50., 0.), '%', '交易成本佔扣成本前損益的比例，50% 以上得 0 分，0% 得 100 分。'),
)
KEYS = tuple(item[0] for item in DIMENSIONS)
DEFAULT_WEIGHTS = {item[0]: item[2] for item in DIMENSIONS}


def _linear(value, low, high):
    if value is None or not math.isfinite(value):
        return None
    return float(np.clip(100*(value-low)/(high-low), 0, 100))


def _number(value):
    try:
        value = float(str(value).replace(',', ''))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def raw_values(summary, equity, records, rolling=None):
    """Measured inputs of every dimension (None when unavailable)."""
    summary = summary or {}
    values = dict.fromkeys(KEYS)
    net, mdd = _number(summary.get('NetProfit')), _number(summary.get('EquityMDD'))
    capital = _number(((equity or {}).get('costs') or {}).get('capital'))
    if equity and net is not None and mdd is not None:
        years = (pd.Timestamp(equity['stop'])-pd.Timestamp(equity['start'])).total_seconds()/(365.25*86400)
        if years > 0:
            values['calmar'] = (net/years)/abs(mdd) if mdd < 0 else (3. if net > 0 else 0.)
    values['drawdown'] = _number(summary.get('EquityMDDPct'))
    if rolling is not None and not rolling.empty and '淨損益' in rolling:
        profits = pd.to_numeric(rolling['淨損益'], errors='coerce').dropna()
        if len(profits) >= 4:
            values['stability'] = 100*float((profits > 0).mean())
            if capital:
                values['tail'] = 100*float(profits.quantile(.1))/capital
    if records is not None and not records.empty and 'profit' in records:
        profit = pd.to_numeric(records['profit'], errors='coerce')
        entries = (records.assign(_profit=profit).groupby('open_Time')._profit.sum()
                   if 'open_Time' in records else profit)
        total = float(entries.sum())
        if total > 0 and len(entries) > 5:
            values['concentration'] = float(entries.sort_values(ascending=False).iloc[5:].sum())/total
        elif total <= 0:
            values['concentration'] = 0.
        values['sample'] = math.log(max(1, len(entries)))
    cost = _number(summary.get('TradingCost'))
    if cost is not None and net is not None:
        gross = net+cost
        values['cost'] = 100*cost/gross if gross > 0 else 100.
    return values


def score(values, weights=None):
    """Per-dimension scores, the weighted composite and the weight coverage (%)."""
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    rows, total, covered, value = [], sum(max(0., weights[key]) for key in KEYS), 0., 0.
    for key, label, _, anchors, unit, description in DIMENSIONS:
        measured = values.get(key)
        points = _linear(measured, *anchors)
        weight = max(0., float(weights[key]))
        if points is not None and weight > 0:
            covered += weight
            value += points*weight
        shown = math.exp(measured) if key == 'sample' and measured is not None else measured
        rows.append({'key': key, '項目': label, '原始值': shown, '單位': unit, '分數': points,
                     '權重%': 100*weight/total if total else 0., '說明': description})
    composite = value/covered if covered else None
    return composite, 100*covered/total if total else 0., rows


def window_scores(rows, capital, weights=None):
    """Score each rolling window on the dimensions a single window supports."""
    if rows is None or rows.empty:
        return pd.Series(dtype=float)
    results = []
    for _, row in rows.iterrows():
        net, mdd = _number(row.get('淨損益')), _number(row.get('權益MDD'))
        values = dict.fromkeys(KEYS)
        if net is not None and mdd is not None:
            months = max(1., (pd.Timestamp(row['迄日'])-pd.Timestamp(row['起日'])).days/30.44)
            values['calmar'] = (net*12/months)/abs(mdd) if mdd < 0 else (3. if net > 0 else 0.)
        values['drawdown'] = _number(row.get('MDD%'))
        composite, _, _ = score(values, weights)
        results.append(composite)
    return pd.Series(results, index=rows.index, dtype=float)
