"""Standalone record statistics; no strategy/workspace or backtest execution imports."""
import pandas as pd
from decimal import Decimal, InvalidOperation


def is_highest_profit(summary, history):
    """Highlight a maximum within the supplied history scope; ignore missing values."""
    def number(value):
        try:
            value = Decimal(str(value).replace(',', ''))
            return value if value.is_finite() else None
        except (InvalidOperation, ValueError, TypeError):
            return None
    current = number(summary.get('TotalProfit'))
    profits = [number(item.get('Summary', {}).get('TotalProfit')) for item in history or []]
    profits = [value for value in profits if value is not None]
    return current is not None and bool(profits) and current >= max(profits)


def summary_changes(summary, records=None, previous=None, loss_threshold_pct=1.5, drawdown_threshold_pct=-10.):
    """Numeric direction at displayed precision; unavailable baselines stay neutral."""
    keys = ['TotalProfit', 'WinRate', 'ProfitRatio', 'TotalTrade', 'LossBelowThreshold', 'DrawdownEpisodes']
    current = {**summary, **risk_counts(records, loss_threshold_pct, drawdown_threshold_pct)}
    baseline = ({**previous.get('Summary', {}),
                 **risk_counts(previous.get('Records'), loss_threshold_pct, drawdown_threshold_pct)} if previous else {})
    changes = dict.fromkeys(keys, 0)
    for key in keys:
        precision = Decimal('.01') if key in ('WinRate', 'ProfitRatio') else Decimal('1')
        try:
            now = Decimal(str(current.get(key)).replace(',', ''))
            before = Decimal(str(baseline.get(key)).replace(',', ''))
            if now.is_finite() and before.is_finite():
                now, before = now.quantize(precision), before.quantize(precision)
                changes[key] = int(now > before)-int(now < before)
        except (InvalidOperation, ValueError, TypeError):
            pass
    return changes


def risk_counts(records, loss_threshold_pct=1.5, drawdown_threshold_pct=-10.):
    """Match the workspace's price-ratio loss count and peak-to-recovery episode count."""
    if records is None:
        return {'LossBelowThreshold': None, 'DrawdownEpisodes': None}
    if records.empty:
        return {'LossBelowThreshold': 0, 'DrawdownEpisodes': 0}
    losses = episodes = None
    if {'exit_price', 'entry_price'}.issubset(records):
        entry = pd.to_numeric(records.entry_price, errors='coerce')
        exit_price = pd.to_numeric(records.exit_price, errors='coerce')
        losses = int((exit_price / entry < 1-loss_threshold_pct/100).sum())
    if {'drawdown', 'close_Time'}.issubset(records):
        ordered = records.sort_values('close_Time', kind='stable')
        drawdown = pd.to_numeric(ordered.drawdown, errors='coerce')
        # Recoveries (>= 0) separate episodes; repeated breaches before the
        # next recovery count only once, including an unrecovered final episode.
        groups = drawdown.ge(0).cumsum()
        episodes = int(groups[drawdown.lt(drawdown_threshold_pct)].nunique())
    return {'LossBelowThreshold': losses, 'DrawdownEpisodes': episodes}


def prepare_records(records):
    frame = records.copy()
    if 'trade_type' not in frame:
        frame['trade_type'] = 'All'
    for column in ['open_Time', 'close_Time']:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors='coerce')
    return frame

def period_statistics(records, scale):
    frame = prepare_records(records)
    if frame.empty or not {'close_Time', 'profit'}.issubset(frame):
        return pd.DataFrame()
    frame['year'] = frame.close_Time.dt.year
    keys = ['trade_type', 'year']
    if scale == 'month':
        frame['month'] = frame.close_Time.dt.month
        keys.append('month')
    elif scale != 'year':
        raise ValueError('scale must be year or month')
    # Aggregate using the full key: months in different years must not share means.
    group = frame.groupby(keys, dropna=False).profit
    result = group.agg(profit='sum', total_trades='count',
                       mean_profits=lambda x: x[x > 0].mean(),
                       mean_losses=lambda x: x[x <= 0].mean(),
                       win_rate=lambda x: 100*(x > 0).mean()).reset_index()
    result[['mean_profits', 'mean_losses']] = result[['mean_profits', 'mean_losses']].fillna(0)
    result['profit_ratio'] = result.mean_profits / result.mean_losses.abs()
    return result.round({'profit': 2, 'win_rate': 1, 'profit_ratio': 2})

def reason_statistics(records, column):
    if records.empty or column not in records or 'profit' not in records:
        return pd.DataFrame()
    frame = records[[column, 'profit']].copy()
    frame[column] = frame[column].fillna('未提供').astype(str)
    result = frame.groupby(column).profit.agg(
        count='count', wins=lambda x: int((x > 0).sum()),
        loss=lambda x: int((x <= 0).sum()), profit='sum', avg_profit='mean').reset_index()
    result['win_rate'] = (100*result.wins/result['count']).round(1)
    result['avg_profit'] = result.avg_profit.round()
    result['reason_type'] = result[column].str.split(' - ', n=1).str[0]
    result['condition'] = result[column].str.extract(r'c(\d+)\s*$', expand=False).astype('Int64')
    result.loc[result[column].str.contains('回測結束', regex=False), 'condition'] = -1
    return result.sort_values(['reason_type', 'count'], ascending=[True, column == 'open_reason']).reset_index(drop=True)

def daily_performance(records):
    frame = prepare_records(records)
    if frame.empty or not {'profit', 'open_Time', 'entry_price', 'qty'}.issubset(frame):
        return pd.DataFrame()
    # Preserve plot_training_validation's entry-date attribution and additive return.
    frame['date'] = (pd.to_datetime(frame['date']) if 'date' in frame else frame.open_Time).dt.normalize()
    denominator = frame.entry_price * frame.qty
    frame['return_pct'] = 100*frame.profit/denominator.where(denominator != 0)
    daily = frame.groupby(['trade_type', 'date'], as_index=False).agg(
        profit=('profit', 'sum'), return_pct=('return_pct', lambda x: x.sum(min_count=1)))
    daily['balance'] = daily.groupby('trade_type').profit.cumsum()
    daily['cumulative_return'] = daily.groupby('trade_type').return_pct.cumsum()
    peak = daily.groupby('trade_type').cumulative_return.cummax().clip(lower=0)
    daily['drawdown'] = daily.cumulative_return - peak
    return daily
