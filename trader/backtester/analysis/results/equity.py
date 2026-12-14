"""Bar-by-bar marked equity: net of costs, with worst-case intrabar unrealized loss.

The engine records one row per closed entry lot (FIFO).  Rebuilding the book from
those rows gives the open quantity and cost basis at every primary bar, so the
equity curve includes unrealized P&L while a position is held, instead of the
closed-trade-only, lot-count-blind ``Records.drawdown``.
"""
import math

import numpy as np
import pandas as pd

DEFAULT_COSTS = dict(point_value=0., fee=0., tax_pct=.002, slippage=0., capital=0.)
COST_LABELS = dict(point_value='每點金額', fee='單邊每口手續費', tax_pct='交易稅率（%）',
                   slippage='單邊滑價（點）', capital='初始資金')


def local_times(values):
    times = pd.DatetimeIndex(pd.to_datetime(values, errors='coerce'))
    return times.tz_convert('Asia/Taipei').tz_localize(None) if times.tz is not None else times


def normalize_costs(values):
    """Validated cost settings; 0 point value / capital mean "derive from the strategy"."""
    costs = dict(DEFAULT_COSTS)
    for key in DEFAULT_COSTS:
        value = (values or {}).get(key, costs[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{COST_LABELS[key]}必須是大於或等於 0 的數字')
        costs[key] = float(value)
    if costs['tax_pct'] > 5:
        raise ValueError('交易稅率（%）不可超過 5')
    return costs


def resolve_costs(costs, config=None, peak_qty=0):
    """Fill automatic values from StrategyConfig (multipler / margin x peak lots)."""
    costs = normalize_costs(costs)
    resolved = dict(costs)
    multiplier = getattr(config, 'multipler', None)
    if not resolved['point_value']:
        resolved['point_value'] = float(multiplier) if isinstance(multiplier, (int, float)) and multiplier > 0 else 1.
    margin = getattr(config, 'margin', None)
    if not resolved['capital']:
        lots = max(1, int(peak_qty or 0))
        resolved['capital'] = float(margin)*lots if isinstance(margin, (int, float)) and margin > 0 else 1_000_000.
    resolved['auto_point_value'] = not costs['point_value']
    resolved['auto_capital'] = not costs['capital']
    return resolved


def peak_quantity(metadata):
    events = (metadata or {}).get('events') or []
    held, peak = {}, 0
    for _, name, delta in events:
        held[name] = held.get(name, 0)+delta
        peak = max(peak, sum(held.values()))
    return peak


def _ledger(records, costs, sign):
    """Per-timestamp cumulative book: signed qty, signed basis, realized gross, costs."""
    trades = records.copy()
    for field in ('qty', 'entry_price', 'exit_price', 'profit'):
        trades[field] = pd.to_numeric(trades[field], errors='coerce')
    trades = trades.dropna(subset=['qty', 'entry_price', 'exit_price', 'profit'])
    point, fee, tax, slip = costs['point_value'], costs['fee'], costs['tax_pct']/100, costs['slippage']
    qty, entry, exit_ = trades.qty.to_numpy(float), trades.entry_price.to_numpy(float), trades.exit_price.to_numpy(float)
    opened = qty*(fee + point*(slip + np.abs(entry)*tax))
    closed = qty*(fee + point*(slip + np.abs(exit_)*tax))
    signed = sign*qty
    ledger = pd.concat([
        pd.DataFrame(dict(time=local_times(trades.open_Time), qty=signed, basis=signed*entry, gross=0., cost=opened,
                          lots=qty)),
        pd.DataFrame(dict(time=local_times(trades.close_Time), qty=-signed, basis=-signed*entry,
                          gross=point*trades.profit.to_numpy(float), cost=closed, lots=qty)),
    ]).dropna(subset=['time'])
    return ledger.groupby('time').sum().sort_index().cumsum()


def _bars_for(bars, name):
    columns = {str(c).lower(): c for c in bars}
    frame = bars
    if name is not None and 'name' in columns:
        frame = bars.loc[bars[columns['name']].astype(str) == str(name)]
    out = pd.DataFrame({'time': local_times(frame[columns['time']]),
                        'close': pd.to_numeric(frame[columns['close']], errors='coerce').to_numpy(float),
                        'low': pd.to_numeric(frame[columns.get('low', columns['close'])], errors='coerce').to_numpy(float),
                        'high': pd.to_numeric(frame[columns.get('high', columns['close'])], errors='coerce').to_numpy(float)})
    return out.dropna(subset=['time', 'close']).sort_values('time', kind='stable').reset_index(drop=True)


def _product_curve(bars, records, costs, sign):
    """Equity components (excluding capital) on this product's own bar times."""
    marks = bars
    book = ['qty', 'basis', 'gross', 'cost', 'lots']
    values = np.zeros((len(marks), len(book)))
    if not records.empty:
        ledger = _ledger(records, costs, sign)
        index = ledger.index.searchsorted(marks.time.to_numpy(), side='right')
        values = np.vstack([np.zeros(len(book)), ledger[book].to_numpy(float)])[index]
    qty, basis, gross, cost = values[:, 0], values[:, 1], values[:, 2], values[:, 3]
    point = costs['point_value']
    held = ~np.isclose(qty, 0.)
    unrealized = np.where(held, point*(marks.close.to_numpy()*qty - basis), 0.)
    adverse = np.where(qty > 0, marks.low.to_numpy(), marks.high.to_numpy())
    worst = np.where(held, point*(np.nan_to_num(adverse, nan=0.)*qty - basis), 0.)
    worst = np.where(np.isnan(adverse) & held, unrealized, worst)
    return pd.DataFrame({'time': marks.time.to_numpy(), 'realized': gross-cost, 'cost': cost, 'unrealized': unrealized,
                         'worst': worst, 'qty': qty})


def equity_curve(records, bars, costs, *, side=1, start=None, stop=None):
    """Combine products on a common timeline, forward-filling each product's book."""
    if bars is None or len(bars) == 0:
        return pd.DataFrame(columns=['time', 'equity', 'worst', 'realized', 'cost', 'qty'])
    columns = {str(c).lower(): c for c in bars}
    names = ([None] if 'name' not in columns or 'name' not in records
             else sorted(set(records['name'].astype(str))) or [None])
    parts = []
    for name in names:
        product = _bars_for(bars, name)
        if start is not None:
            product = product.loc[product.time >= pd.Timestamp(start)]
        if stop is not None:
            product = product.loc[product.time <= pd.Timestamp(stop)]
        subset = records if name is None else records.loc[records['name'].astype(str) == name]
        parts.append(_product_curve(product.reset_index(drop=True), subset, costs, side))
    if len(parts) == 1:
        curve = parts[0]
    else:
        timeline = pd.DatetimeIndex(sorted(set().union(*(set(part.time) for part in parts))))
        curve = sum(part.set_index('time').reindex(timeline).ffill().fillna(0.) for part in parts)
        curve = curve.rename_axis('time').reset_index()
    capital = costs['capital']
    curve['equity'] = capital + curve.realized + curve.unrealized
    curve['worst'] = capital + curve.realized + curve.worst
    return curve[['time', 'equity', 'worst', 'realized', 'cost', 'qty']]


def drawdown_profile(curve, capital):
    """Peaks at bar closes, troughs at the adverse bar extreme; returns per-bar drawdown."""
    peak = np.maximum.accumulate(np.r_[capital, curve.equity.to_numpy()])[1:]
    drawdown = curve.worst.to_numpy() - peak
    # Fixed lot sizes do not compound, so % is relative to the capital, not to the equity peak.
    return peak, drawdown, 100*drawdown/capital if capital > 0 else np.full(len(drawdown), np.nan)


def episode_lows(drawdown_pct, peak):
    """Minimum drawdown % of every peak-to-recovery episode (an open final episode counts)."""
    if len(drawdown_pct) == 0:
        return []
    below = np.nan_to_num(drawdown_pct) < 0
    groups = np.cumsum(~below)
    frame = pd.DataFrame({'group': groups[below], 'value': drawdown_pct[below]})
    return [round(float(value), 4) for value in frame.groupby('group').value.min()]


def hourly(curve, drawdown=None):
    """Compact curve for later slicing: close/high/low equity per hour.

    ``drawdown`` (per bar, from drawdown_profile) is kept as each hour's deepest value, so any
    coarser period can show the exact bar-level MDD: the order of an hour's high and low is
    unknown, so it cannot be rebuilt from the hourly high/low alone.
    """
    columns = ['time', 'close', 'high', 'low', 'qty'] + (['drawdown'] if drawdown is not None else [])
    if curve.empty:
        return pd.DataFrame(columns=columns)
    frame = curve.set_index('time')
    hours = frame.index.floor('h')
    grouped = frame.groupby(hours)
    result = pd.DataFrame({'close': grouped.equity.last(), 'high': grouped.equity.max(),
                           'low': grouped.worst.min(), 'qty': grouped.qty.last()})
    if drawdown is not None:
        result['drawdown'] = pd.Series(np.asarray(drawdown, float), index=frame.index).groupby(hours).min()
    return result.rename_axis('time').reset_index().astype({column: 'float32' for column in columns if column != 'time'})


def evaluate(records, bars, costs, *, side=1, period=None):
    """Summary keys plus a compact hourly curve for the stored record."""
    capital = costs['capital']
    start, stop = (period or (None, None))
    curve = equity_curve(records, bars, costs, side=side, start=start, stop=stop)
    if curve.empty:
        return {}, None
    peak, drawdown, drawdown_pct = drawdown_profile(curve, capital)
    trough = int(np.argmin(drawdown))
    peak_at = int(np.argmax(curve.equity.to_numpy()[:trough+1])) if trough else 0
    recovered = np.flatnonzero(curve.equity.to_numpy()[trough:] >= peak[trough])
    net = float(curve.realized.iloc[-1])
    summary = {
        'NetProfit': round(net),
        'TradingCost': round(float(curve.cost.iloc[-1])),
        'EquityMDD': round(float(drawdown[trough])),
        'EquityMDDPct': round(float(drawdown_pct[trough]), 2) if np.isfinite(drawdown_pct[trough]) else None,
        'NetToMDD': round(net/abs(float(drawdown[trough])), 2) if drawdown[trough] < 0 else None,
    }
    detail = {
        'costs': {key: costs[key] for key in ('point_value', 'fee', 'tax_pct', 'slippage', 'capital',
                                              'auto_point_value', 'auto_capital') if key in costs},
        'side': side,
        'start': curve.time.iloc[0].isoformat(), 'stop': curve.time.iloc[-1].isoformat(),
        'mdd_peak': curve.time.iloc[peak_at].isoformat(), 'mdd_trough': curve.time.iloc[trough].isoformat(),
        'mdd_recovered': curve.time.iloc[trough+recovered[0]].isoformat() if len(recovered) else None,
        'episode_lows': episode_lows(drawdown_pct, peak),
        'curve': hourly(curve, drawdown),
    }
    return summary, detail


def window_metrics(curve, start, stop, capital):
    """Slice a stored hourly curve: profit and MDD inside [start, stop)."""
    before = curve.loc[curve.time < start]
    part = curve.loc[(curve.time >= start) & (curve.time < stop)]
    if part.empty:
        return None
    opening = float(before.close.iloc[-1]) if not before.empty else float(capital)
    # Peaks from earlier hours only: the order of an hour's own high and low is unknown.
    peaks = np.maximum.accumulate(np.r_[opening, part.high.to_numpy(float)])
    drawdown = part.low.to_numpy(float) - peaks[:-1]
    worst = float(min(0., drawdown.min()))
    profit = float(part.close.iloc[-1]) - opening
    return {'profit': profit, 'mdd': worst, 'mdd_pct': 100*worst/capital if capital > 0 else None,
            'opening': opening}


def mode_side(records, config=None):
    mode = getattr(config, 'mode', None)
    if mode is None and 'trade_type' in records and len(records):
        mode = str(records.trade_type.iloc[0])
    return -1 if str(mode).lower() == 'short' else 1
