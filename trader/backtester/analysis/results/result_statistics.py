"""Standalone record statistics; no strategy/workspace or backtest execution imports."""
import numpy as np
import pandas as pd
from decimal import Decimal, InvalidOperation

SUMMARY_KEYS = ('TotalProfit', 'NetProfit', 'WinRate', 'ProfitRatio', 'TotalTrade', 'EquityMDD', 'LossBelowThreshold', 'DrawdownEpisodes')


def record_baseline(history):
    """Use the designated Benchmark; fall back to a legacy marked/newest maximum."""
    history = list(history or [])
    designated = next((item for item in history if item.get('new_record') is True), None)
    if designated is not None:
        return designated
    best, maxima = None, []
    for item in history or []:
        value = _profit_number(item.get('Summary', {}).get('TotalProfit'))
        if value is None:
            continue
        if best is None or value > best:
            best, maxima = value, [item]
        elif value == best:
            maxima.append(item)
    return next((item for item in maxima if item.get('marked')), maxima[0] if maxima else None)


def comparison_baseline(history, created_at=None):
    """A current record compares to its predecessor; other runs compare to it."""
    history = list(history or [])
    selected = next((item for item in history if created_at is not None and item.get('created_at') == created_at), None)
    if selected is not None:
        history = [item for item in history if item.get('mode', 'short') == selected.get('mode', 'short')]
    record = record_baseline(history)
    if record is None or created_at is None or record.get('created_at') != created_at:
        return record
    previous = record.get('previous_record')
    if (isinstance(previous, dict) and previous.get('mode', 'short') == record.get('mode', 'short')
            and _profit_number(previous.get('Summary', {}).get('TotalProfit')) is not None):
        # The replaced Benchmark itself, while retained, carries its full equity detail.
        retained = next((item for item in history if item.get('created_at') == previous.get('created_at')), None)
        return retained if retained is not None else previous
    # Older snapshots have no lineage. Infer the previous maximum using only
    # retained runs older than this record, never the immediately preceding run.
    index = next(index for index, item in enumerate(history) if item is record)
    return record_baseline(history[index+1:])


def _profit_number(value):
    try:
        value = Decimal(str(value).replace(',', ''))
        return value if value.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def is_highest_profit(summary, history):
    """Highlight a maximum within the supplied history scope; ignore missing values."""
    current = _profit_number(summary.get('TotalProfit'))
    profits = [_profit_number(item.get('Summary', {}).get('TotalProfit')) for item in history or []]
    profits = [value for value in profits if value is not None]
    return current is not None and bool(profits) and current >= max(profits)


def meets_benchmark(summary, benchmark):
    """Compare a new result to the current designation, regardless of its source."""
    current = _profit_number(summary.get('TotalProfit'))
    previous = _profit_number(benchmark.get('Summary', {}).get('TotalProfit')) if benchmark else None
    return current is not None and (previous is None or current >= previous)


def record_equity(item):
    """Stored equity detail of a history item (None for runs before equity metrics)."""
    metadata = (item or {}).get('metadata') if isinstance(item, dict) else None
    equity = metadata.get('equity') if isinstance(metadata, dict) else None
    return equity if isinstance(equity, dict) else None


COST_KEYS = ('point_value', 'fee', 'tax_pct', 'slippage', 'capital')


def equity_comparable(current, baseline):
    """Net/equity metrics compare only under the same costs, capital and period."""
    if not current or not baseline:
        return False
    same_costs = all(current['costs'].get(key) == baseline['costs'].get(key) for key in COST_KEYS)
    return same_costs and (current.get('start'), current.get('stop')) == (baseline.get('start'), baseline.get('stop'))


def summary_deltas(summary, records=None, previous=None, loss_threshold_pct=1.5, drawdown_threshold_pct=-10., *, current_risk=None, equity=None):
    """Differences at displayed precision, including risk counts at current thresholds."""
    if current_risk is None:
        current_risk = risk_counts(records, loss_threshold_pct, drawdown_threshold_pct, equity=equity)
    current = {**summary, **current_risk}
    baseline = dict(previous.get('Summary', {})) if previous else {}
    if previous and previous.get('Records') is not None:
        baseline.update(risk_counts(previous['Records'], loss_threshold_pct, drawdown_threshold_pct, equity=record_equity(previous)))
    differences = dict.fromkeys(SUMMARY_KEYS)
    if equity is not None and not equity_comparable(equity, record_equity(previous)):
        # 回撤事件也以權益 MDD 定義計算：比較基準沒有可比的權益曲線時不比較
        for key in ('NetProfit', 'EquityMDD', 'DrawdownEpisodes'):
            baseline.pop(key, None)
    for key in SUMMARY_KEYS:
        precision = Decimal('.01') if key in ('WinRate', 'ProfitRatio') else Decimal('1')
        try:
            now = Decimal(str(current.get(key)).replace(',', ''))
            before = Decimal(str(baseline.get(key)).replace(',', ''))
            if now.is_finite() and before.is_finite():
                now, before = now.quantize(precision), before.quantize(precision)
                differences[key] = now-before
        except (InvalidOperation, ValueError, TypeError):
            pass
    return differences


def summary_changes(summary, records=None, previous=None, loss_threshold_pct=1.5, drawdown_threshold_pct=-10., *, current_risk=None, equity=None):
    """Numeric direction at displayed precision; unavailable baselines stay neutral."""
    deltas = summary_deltas(summary, records, previous, loss_threshold_pct, drawdown_threshold_pct, current_risk=current_risk, equity=equity)
    return {key: (int(value > 0)-int(value < 0) if value is not None else 0) for key, value in deltas.items()}


def risk_counts(records, loss_threshold_pct=1.5, drawdown_threshold_pct=-10., *, equity=None):
    """Price-ratio loss count and peak-to-recovery drawdown episode count.

    With a stored equity curve the episodes come from the marked, net-of-cost
    equity drawdown (%); older runs fall back to the additive Records.drawdown.
    """
    lows = (equity or {}).get('episode_lows') if isinstance(equity, dict) else None
    if lows is not None and records is not None:
        counts = risk_counts(records, loss_threshold_pct, drawdown_threshold_pct)
        counts['DrawdownEpisodes'] = int(sum(1 for value in lows if value < drawdown_threshold_pct))
        return counts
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

def holding_minutes(records):
    """Use the engine's elapsed minutes, with a timestamp fallback for older snapshots."""
    if 'duration' in records:
        duration = records['duration']
        if pd.api.types.is_timedelta64_dtype(duration):
            duration = duration.dt.total_seconds() / 60
        else:
            duration = pd.to_numeric(duration, errors='coerce').astype(float)
    else:
        duration = pd.Series(np.nan, index=records.index, dtype=float)
    duration = duration.where(np.isfinite(duration) & duration.ge(0))
    if duration.isna().any() and {'open_Time', 'close_Time'}.issubset(records):
        opened = pd.to_datetime(records['open_Time'], errors='coerce', utc=True, format='mixed')
        closed = pd.to_datetime(records['close_Time'], errors='coerce', utc=True, format='mixed')
        elapsed = (closed-opened).dt.total_seconds() / 60
        duration = duration.fillna(elapsed.where(elapsed.ge(0)))
    return duration


def reason_statistics(records, column):
    if records.empty or column not in records or 'profit' not in records:
        return pd.DataFrame()
    frame = records[[column, 'profit']].copy()
    frame[column] = frame[column].fillna('未提供').astype(str)
    groups = frame.groupby(column)
    result = groups.profit.agg(
        count='count', wins=lambda x: int((x > 0).sum()),
        loss=lambda x: int((x <= 0).sum()), profit='sum', avg_profit='mean').reset_index()
    result['win_rate'] = (100*result.wins/result['count']).round(1)
    result['avg_profit'] = result.avg_profit.round()
    if column == 'open_reason':
        frame['duration'] = holding_minutes(records)
        result.insert(result.columns.get_loc('avg_profit')+1, 'median_duration',
                      result[column].map(groups['duration'].median()))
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
