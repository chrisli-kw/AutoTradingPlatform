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
    """每小時權益與回撤。

    回撤一律用全站統一的權益 MDD 定義 (equity.drawdown_profile)：逐根 K 棒，高點取先前收盤權益最高值 (不低於資金)，
    低點取當根最不利價格的權益。新紀錄存有每小時最深回撤 (精確)；舊紀錄只有小時高低點，以同小時高點近似 (attrs['exact']=False)。
    """
    equity = record_equity(item)
    curve = equity.get('curve') if equity else None
    if curve is None or len(curve) == 0:
        return None, None
    capital = float(equity['costs']['capital'])
    frame = pd.DataFrame({'time': pd.to_datetime(curve.time), 'net': curve.close.astype(float) - capital,
                          'high': curve.high.astype(float), 'low': curve.low.astype(float)})
    exact = 'drawdown' in curve
    if exact:
        frame['drawdown'] = curve['drawdown'].astype(float).to_numpy()
    else:
        frame['drawdown'] = frame.low - frame.high.cummax().clip(lower=capital)
    frame.attrs['exact'] = exact
    return frame, equity


PERIODS = ('trade', 'H', 'D', 'W', 'M')
PERIOD_NAMES = {'trade': '逐筆', 'H': '時', 'D': '日', 'W': '週', 'M': '月'}
FREQUENCIES = {'H': 'h', 'D': 'D', 'W': 'W', 'M': 'M'}


def _by_period(frame, period, how):
    """Aggregate a time-indexed frame per calendar period, stamped at each period's last timestamp."""
    frame = frame[~frame.index.duplicated(keep='last')]
    if period == 'trade' or frame.empty:
        return frame
    groups = frame.index.to_period(FREQUENCIES[period])
    stamps = pd.Series(frame.index, index=frame.index).groupby(groups).last()
    out = frame.groupby(groups).agg(how)
    out.index = pd.DatetimeIndex(stamps.to_numpy())
    return out


def _period_bars(close, worst, floor, period):
    """把每小時權益合併成週期 K 棒後套用權益 MDD 規則：高點取之前各期收盤權益的最高值 (不低於 floor)，低點取當期最不利的權益。

    只用「之前各期」的收盤當高點：同一期內高低點的先後無法得知，不把當期之後才出現的高點算進來。
    回傳 (期末值, 回撤, 高點)，皆以各期最後時間標記。
    """
    frame = _by_period(pd.DataFrame({'close': close, 'worst': worst}), period, {'close': 'last', 'worst': 'min'})
    peak = np.maximum(frame.close.cummax().shift(1).fillna(floor).to_numpy(), floor)
    drawdown = np.minimum(frame.worst.to_numpy() - peak, 0.)
    return frame.close, pd.Series(drawdown, index=frame.index), pd.Series(peak, index=frame.index)


def period_equity(item, period):
    """權益與回撤曲線 (全站統一的權益 MDD 規則)。

    逐筆：逐根 K 棒的官方值 (每小時取最深一點；舊紀錄為小時近似)，最低點即回測時的權益 MDD。
    時／日／週／月：把 K 棒合併成該週期的權益 K 棒再套用同一規則，週期越長、期間內的高點不計，回撤通常越淺。
    """
    frame, equity = equity_frame(item)
    if frame is None or frame.empty:
        return None, equity
    capital = float(equity['costs']['capital'])
    exact = frame.attrs.get('exact', False)
    frame = frame.dropna(subset=['time']).sort_values('time', kind='stable').drop_duplicates('time', keep='last')
    frame = frame.set_index('time')
    if period == 'trade':
        out = pd.DataFrame({'net': frame.net, 'drawdown': frame.drawdown, 'peak': np.nan})
    else:
        close, drawdown, peak = _period_bars(frame.net + capital, frame.low, capital, period)
        out = pd.DataFrame({'net': close - capital, 'drawdown': drawdown, 'peak': peak})
        exact = True  # 週期 K 棒只需要每小時的收盤與最低權益，舊紀錄也是精確值
    out = out.rename_axis('time').reset_index()
    out['pct'] = 100*out.drawdown/capital if capital > 0 else np.nan
    out.attrs['exact'] = exact
    return out, equity


def period_metrics(item, period):
    """績效列的權益 MDD／MDD 事件改用所選週期的權益 K 棒計算；逐筆用回測時逐根 K 棒的官方值 (None)。"""
    if period == 'trade':
        return None
    frame, equity = period_equity(item, period)
    if frame is None or frame.empty:
        return None
    from equity import episode_lows
    low = int(frame.drawdown.to_numpy().argmin())
    drawdown, pct = float(frame.drawdown.iloc[low]), float(frame.pct.iloc[low])
    net = (item.get('Summary') or {}).get('NetProfit')
    try:
        net = float(net)
    except (TypeError, ValueError):
        net = None
    summary = {'EquityMDD': round(drawdown), 'EquityMDDPct': round(pct, 2) if np.isfinite(pct) else None}
    if net is not None:
        summary['NetToMDD'] = round(net/abs(drawdown), 2) if drawdown < 0 else None
    return summary, {'episode_lows': episode_lows(frame.pct.to_numpy(), frame.peak.to_numpy()),
                     'mdd_trough': pd.Timestamp(frame.time.iloc[low]).isoformat()}


def _realized(records, costs):
    """已實現損益 (扣成本，金額)：進場時扣進場成本、出場時加損益並扣出場成本，與權益曲線的 realized 相同。"""
    from equity import _ledger
    ledger = _ledger(records, costs, 1)
    return pd.Series((ledger.gross - ledger.cost).to_numpy(float), index=pd.DatetimeIndex(ledger.index))


def period_curves(item, period):
    """累積損益與回撤 (各方向)：權益 (含未實現) 與已實現兩種版本，回撤都用權益 MDD 的算法 (高點不低於 0、% 以資金為分母)。

    沒有權益資料的舊紀錄：已實現改用平倉點數 (未扣成本)，回撤以點數表示。
    """
    records = item.get('Records')
    if not isinstance(records, pd.DataFrame) or records.empty or 'profit' not in records:
        return None
    equity = record_equity(item)
    costs = (equity or {}).get('costs') or {}
    capital, point = float(costs.get('capital') or 0), float(costs.get('point_value') or 0)
    net_costs = equity is not None and point > 0 and {'qty', 'entry_price', 'exit_price', 'open_Time', 'close_Time'}.issubset(records)
    sides_of = records['trade_type'].astype(str) if 'trade_type' in records else pd.Series('All', index=records.index)
    sides = {}
    for side in sorted(sides_of.unique()):
        group = records.loc[sides_of == side]
        if net_costs:
            balance = _realized(group, costs)
        else:
            times = closed_times(group)
            if times.isna().all() and 'open_Time' in group:
                times = pd.to_datetime(group['open_Time'], errors='coerce')
            frame = pd.DataFrame({'time': times, 'profit': pd.to_numeric(group['profit'], errors='coerce')})
            frame = frame.dropna().sort_values('time', kind='stable')
            balance = pd.Series(frame.profit.cumsum().to_numpy(), index=pd.DatetimeIndex(frame.time))
        balance = balance[~balance.index.duplicated(keep='last')]
        if period == 'trade':  # 逐筆：每次進出場事件一點
            drawdown = balance - balance.cummax().clip(lower=0)
        else:  # 週期：與權益相同的規則，高點取之前各期期末的最高值 (不低於 0)，低點取當期最低
            balance, drawdown, _ = _period_bars(balance, balance, 0., period)
        if net_costs and capital > 0:
            drawdown = 100*drawdown/capital
        sides[side] = {'time': balance.index, 'balance': balance.to_numpy(), 'drawdown': drawdown.to_numpy()}
    curve, _ = period_equity(item, period)
    return {'unit': 'pct' if net_costs and capital > 0 else 'points', 'balance_unit': 'money' if net_costs else 'points',
            'sides': sides, 'equity': curve, 'exact': bool(curve is not None and curve.attrs.get('exact'))}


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
