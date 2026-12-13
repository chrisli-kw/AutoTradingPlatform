'''總覽的資料整理 (不載入 Streamlit)'''
import numpy as np
import pandas as pd

from result_statistics import equity_comparable, record_equity


def closed_times(records):
    return pd.to_datetime(records['close_Time'], errors='coerce') if 'close_Time' in records else pd.Series(dtype='datetime64[ns]')


def cumulative(records):
    if records is None or records.empty or 'profit' not in records:
        return None
    frame = pd.DataFrame({'time': closed_times(records), 'profit': pd.to_numeric(records['profit'], errors='coerce')})
    frame = frame.dropna().sort_values('time')
    if frame.empty:
        return None
    frame['total'] = frame.profit.cumsum()
    return frame


def equity_frame(item):
    equity = record_equity(item)
    curve = equity.get('curve') if equity else None
    if curve is None or len(curve) == 0:
        return None, None
    capital = float(equity['costs']['capital'])
    frame = pd.DataFrame({'time': pd.to_datetime(curve.time), 'net': curve.close.astype(float) - capital,
                          'high': curve.high.astype(float), 'low': curve.low.astype(float)})
    peak = frame.high.cummax().clip(lower=capital)
    frame['drawdown'] = frame.low - peak
    return frame, equity


PERIODS = ('trade', 'D', 'W', 'M')
PERIOD_NAMES = {'trade': '逐筆', 'D': '日', 'W': '週', 'M': '月'}


def _period_last(series, period):
    """Last value of each calendar period, stamped at the period's last timestamp."""
    series = series.dropna()
    series = series[~series.index.duplicated(keep='last')]
    if period == 'trade' or series.empty:
        return series
    groups = series.index.to_period(period)
    stamps = pd.Series(series.index, index=series.index).groupby(groups).last()
    return pd.Series(series.groupby(groups).last().to_numpy(), index=pd.DatetimeIndex(stamps.to_numpy()))


def period_equity(item, period):
    """Equity drawdown at the chosen period.

    trade：逐根（每小時）權益，高點到 K 棒低點；日／週／月：只看每期收盤權益，回撤＝期末權益 − 先前期末高點。
    """
    frame, equity = equity_frame(item)
    if frame is None or frame.empty:
        return None, equity
    capital = float(equity['costs']['capital'])
    frame = frame.dropna(subset=['time']).sort_values('time', kind='stable')
    if period != 'trade':
        close = _period_last(frame.set_index('time').net + capital, period)
        peak = np.maximum(close.cummax(), capital)
        frame = pd.DataFrame({'time': close.index, 'net': close.to_numpy() - capital,
                              'drawdown': (close - peak).to_numpy()})
    else:
        frame = frame.drop_duplicates('time', keep='last')
    frame = frame.reset_index(drop=True)
    frame['pct'] = 100*frame.drawdown/capital if capital > 0 else np.nan
    return frame, equity


def period_metrics(item, period):
    """權益 MDD／MDD 事件改用所選週期計算；逐筆維持回測時逐根 K 棒的結果 (None)。"""
    if period == 'trade':
        return None
    frame, equity = period_equity(item, period)
    if frame is None or frame.empty:
        return None
    low = int(frame.drawdown.to_numpy().argmin())
    drawdown, pct = float(frame.drawdown.iloc[low]), float(frame.pct.iloc[low])
    below = np.nan_to_num(frame.pct.to_numpy()) < 0
    groups = np.cumsum(~below)
    lows = (pd.Series(frame.pct.to_numpy()[below]).groupby(groups[below]).min() if below.any() else pd.Series(dtype=float))
    net = (item.get('Summary') or {}).get('NetProfit')
    try:
        net = float(net)
    except (TypeError, ValueError):
        net = None
    summary = {'EquityMDD': round(drawdown), 'EquityMDDPct': round(pct, 2) if np.isfinite(pct) else None}
    if net is not None:
        summary['NetToMDD'] = round(net/abs(drawdown), 2) if drawdown < 0 else None
    return summary, {'episode_lows': [round(float(v), 4) for v in lows],
                     'mdd_trough': pd.Timestamp(frame.time.iloc[low]).isoformat()}


def period_curves(item, period):
    """累積損益（已平倉點數）與回撤：依平倉時間，逐筆或每期期末；回撤以資金 % 表示 (沒有資金資料時為點數)。"""
    records = item.get('Records')
    if not isinstance(records, pd.DataFrame) or records.empty or 'profit' not in records:
        return None
    equity = record_equity(item)
    costs = (equity or {}).get('costs') or {}
    capital, point = float(costs.get('capital') or 0), float(costs.get('point_value') or 0)
    scale = 100*point/capital if capital > 0 and point > 0 else None
    times = closed_times(records)
    if times.isna().all() and 'open_Time' in records:
        times = pd.to_datetime(records['open_Time'], errors='coerce')
    frame = pd.DataFrame({'time': times, 'profit': pd.to_numeric(records['profit'], errors='coerce'),
                          'side': records['trade_type'].astype(str) if 'trade_type' in records else 'All'})
    frame = frame.dropna().sort_values('time', kind='stable')
    sides = {}
    for side, group in frame.groupby('side', sort=True):
        balance = _period_last(pd.Series(group.profit.cumsum().to_numpy(), index=pd.DatetimeIndex(group.time)), period)
        drawdown = balance - balance.cummax().clip(lower=0)
        sides[side] = {'time': balance.index, 'balance': balance.to_numpy(),
                       'drawdown': (drawdown*scale if scale else drawdown).to_numpy()}
    curve, _ = period_equity(item, period)
    return {'unit': 'pct' if scale else 'points', 'sides': sides, 'equity': curve}


def equity_caption(data):
    equity = record_equity(data)
    if not equity:
        return '此紀錄沒有權益曲線（較舊的回測）；重新回測即可取得扣成本淨值與權益 MDD。'
    costs = equity['costs']
    stamp = lambda value: pd.Timestamp(value).strftime('%Y-%m-%d') if value else '—'  # noqa: E731
    parts = [f"期間 {stamp(equity.get('start'))} ～ {stamp(equity.get('stop'))}",
             f"每點 {costs['point_value']:,.0f}{'（multipler）' if costs.get('auto_point_value') else ''}",
             f"手續費 {costs['fee']:,.0f}/口", f"稅 {costs['tax_pct']:.4f}%", f"滑價 {costs['slippage']:,.1f} 點",
             f"資金 {costs['capital']:,.0f}{'（保證金×最大口數）' if costs.get('auto_capital') else ''}",
             f"MDD {stamp(equity.get('mdd_peak'))} → {stamp(equity.get('mdd_trough'))}"
             + (f"，{stamp(equity['mdd_recovered'])} 回復" if equity.get('mdd_recovered') else '，尚未回復')]
    baseline = data.get('_benchmark')
    if baseline is not None and not equity_comparable(equity, record_equity(baseline)):
        parts.append('Benchmark 的成本、資金或期間不同，未疊圖也不比較淨損益與權益 MDD')
    holdout = (data.get('metadata') or {}).get('holdout') or {}
    if holdout.get('run'):
        parts.insert(0, f"🔒 保留期回測（{holdout.get('boundary')} 起）")
    elif holdout.get('boundary'):
        parts.insert(0, f"樣本內（保留期 {holdout['boundary']} 起未納入）")
    return ' · '.join(parts)


def yearly_summary(records):
    if records.empty or 'profit' not in records:
        return pd.DataFrame()
    profit = pd.to_numeric(records['profit'], errors='coerce')
    frame = pd.DataFrame({'年度': closed_times(records).dt.year, 'profit': profit}).dropna()
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby('年度').profit
    table = pd.DataFrame({'損益': grouped.sum().round(0), '筆數': grouped.size(),
                          '勝率%': (grouped.apply(lambda values: (values > 0).mean()) * 100).round(1)}).reset_index()
    table = table.sort_values('年度', ascending=False)
    table['年度'] = table['年度'].astype(int).astype(str)
    return table


def condition_ranking(records, column='open_reason', count=3):
    if records.empty or column not in records or 'profit' not in records:
        return pd.DataFrame(), pd.DataFrame()
    frame = pd.DataFrame({'條件': records[column].astype(str).str.strip(),
                          'profit': pd.to_numeric(records['profit'], errors='coerce')}).dropna()
    frame = frame.loc[frame['條件'].ne('') & frame['條件'].ne('nan')]
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    grouped = frame.groupby('條件').profit
    table = pd.DataFrame({'損益': grouped.sum().round(0), '筆數': grouped.size()}).reset_index()
    ordered = table.sort_values('損益', ascending=False)
    best = ordered.head(count)
    worst = ordered.loc[~ordered['條件'].isin(best['條件'])].tail(count).sort_values('損益')
    return best, worst


# ------------------------------------------------------------------ 績效圖表 (與 performance_panels.py 相同的計算)
DURATION_STATISTICS = {'中位數': 'median', '平均數': 'mean', '最小值': 'min', '最大值': 'max'}


def histogram(values, bins=50, size=None):
    '''等寬分組：回傳 [[左界, 右界, 筆數], ...]'''
    import math
    values = pd.to_numeric(pd.Series(values), errors='coerce').dropna()
    if values.empty:
        return []
    low, high = float(values.min()), float(values.max())
    if size is None:
        size = (high - low) / bins if high > low else 1.0
    start = math.floor(low / size) * size
    count = max(1, int(math.floor((high - start) / size)) + 1)
    index = ((values - start) // size).clip(0, count - 1).astype(int)
    counts = index.value_counts().reindex(range(count), fill_value=0)
    return [[round(start + i * size, 6), round(start + (i + 1) * size, 6), int(n)] for i, n in counts.items()]


def duration_histograms(records, minutes):
    import math
    valid = minutes.notna()
    if not valid.any():
        return None
    profit = pd.to_numeric(records['profit'], errors='coerce')
    groups = {'all': minutes[valid], 'profit': minutes[valid & profit.gt(0)], 'loss': minutes[valid & profit.lt(0)]}
    smallest, largest = float(minutes[valid].min()), float(minutes[valid].max())
    size = max(1, math.ceil((largest - smallest) / 40))
    return {key: histogram(group, size=size) if not group.empty else [] for key, group in groups.items()}


def duration_by_reason(records, minutes, statistic='中位數', add=False, loss=False):
    if 'open_reason' not in records or statistic not in DURATION_STATISTICS:
        return []
    valid = minutes.notna()
    reasons = records['open_reason'].astype('string').str.strip()
    profit = pd.to_numeric(records['profit'], errors='coerce')
    matches = valid & reasons.str.startswith('加碼' if add else '建倉', na=False)
    matches &= profit.lt(0) if loss else profit.gt(0)
    if not matches.any():
        return []
    grouped = minutes[matches].groupby(reasons[matches]).agg(DURATION_STATISTICS[statistic])
    summary = grouped.rename('minutes').reset_index()
    summary['condition'] = summary.open_reason.astype(str).str.extract(r'c(\d+)\s*$', expand=False).astype('Int64')
    summary = summary.sort_values(['condition', 'open_reason'])
    return [[str(r.open_reason), round(float(r.minutes), 2)] for r in summary.itertuples()]


def daily_prices(bars):
    '''日 K (只取 OHLC 欄，不複製特徵欄)'''
    from data import normalize_bars
    if bars is None or bars.empty:
        return pd.DataFrame()
    columns = [column for column in bars if str(column).lower() in ('time', 'open', 'high', 'low', 'close')]
    prices = normalize_bars(bars[columns])
    if not {'open', 'high', 'low', 'close'}.issubset(prices):
        return pd.DataFrame()
    return prices.set_index('Time').resample('D').agg(
        {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()


def daily_catalog(scales):
    scale = next(iter(scales), None)
    bars = scales.get(scale)
    if bars is None:
        return {'names': [], 'prices': {None: pd.DataFrame()}}
    names = bars.name.dropna().unique().tolist() if 'name' in bars else []
    columns = [column for column in bars if str(column).lower() in ('time', 'open', 'high', 'low', 'close')]
    minimal = bars[columns]
    prices = ({str(name): daily_prices(minimal.loc[bars.name == name]) for name in names}
              if len(names) > 1 else {None: daily_prices(minimal)})
    return {'names': [str(n) for n in names] if len(names) > 1 else [], 'prices': prices}
