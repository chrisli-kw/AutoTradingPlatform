"""Align recorded trades to the feature bars that were available at each event."""
import ast

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from exposure import local_times
from research import finite


MARKET_COLUMNS = {'time', 'ttime', 'date', 'name', 'period',
                  'open', 'high', 'low', 'close', 'volume', 'amount', 'yclose',
                  'topen', 'thigh', 'tlow', 'tclose', 'tvolume', 'tamount'}


def feature_columns(frame):
    return [column for column in frame if str(column).strip().casefold() not in MARKET_COLUMNS
            and pd.api.types.is_numeric_dtype(frame[column])]


def declared_features(source):
    """Recover literal declarations from a saved version without running it."""
    if not source:
        return []
    try:
        config = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.ClassDef) and node.name == 'StrategyConfig')
    except (SyntaxError, StopIteration):
        return []
    names = []
    for node in config.body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, 'target', None)]
        if not any(isinstance(target, ast.Name) and target.id == 'Features' for target in targets):
            continue
        if not isinstance(node.value, (ast.List, ast.Tuple)):
            return []
        if not isinstance(node, ast.AugAssign):
            names.clear()
        names.extend(value.value for value in node.value.elts
                     if isinstance(value, ast.Constant) and isinstance(value.value, str))
    return list(dict.fromkeys(names))


class FeatureBars:
    """Index each instrument independently. A bar's Time can precede its availability."""
    def __init__(self, frame):
        if 'Time' not in frame:
            raise ValueError('KBar 缺少 Time 欄位。')
        times = local_times(frame['Time'])
        valid = np.flatnonzero(times.notna())
        order = valid if times.is_monotonic_increasing else valid[np.argsort(times[valid].asi8, kind='stable')]
        self.times = times[order]
        self.frame = frame if len(order) == len(frame) and times.is_monotonic_increasing else frame.iloc[order]
        self.exact = 'tTime' in self.frame
        available = local_times(self.frame['tTime']) if self.exact else self.times
        positions = np.flatnonzero(available.notna() & (available >= self.times))
        complete = positions if available.is_monotonic_increasing else positions[np.argsort(available[positions].asi8, kind='stable')]
        self.available = available[complete]
        self.complete = complete

    def indices(self, timestamps, lag=0):
        events = local_times(timestamps)
        if self.available.empty:
            return np.full(len(events), -1, dtype=int)
        index = self.available.searchsorted(events, side='right' if self.exact else 'left')-1-lag
        valid = events.notna() & (events <= self.available[-1]) & (index >= 0)
        result = np.full(len(events), -1, dtype=int)
        result[valid] = self.complete[index[valid]]
        return result

    def snapshots(self, trades, fields, event, lag=0):
        indices = self.indices(trades[event], lag)
        valid = indices >= 0
        if event == 'close_Time' and 'open_Time' in trades:
            opened = self.indices(trades.open_Time)
            valid &= (opened >= 0) & (indices >= opened)
        result = self.frame.iloc[indices[valid]][fields].reset_index(drop=True)
        result.index = trades.index[valid]
        return result.replace([np.inf, -np.inf], np.nan)

    def aligned(self, trades, field, event, bars, *, include_before=False):
        opened = self.indices(trades.open_Time)
        closed = self.indices(trades.close_Time)
        valid = (opened >= 0) & (closed >= opened)
        opened, closed = opened[valid], closed[valid]
        if event == 'holding':
            offsets = np.arange(101)
            positions = opened[:, None]+(closed-opened)[:, None]*offsets//100
            inside = True
        else:
            offsets = (np.arange(-bars if include_before else 0, bars+1) if event == 'open_Time'
                       else np.arange(-bars, 1))
            anchor = opened if event == 'open_Time' else closed
            positions = anchor[:, None]+offsets
            if include_before or event == 'close_Time':
                before = offsets <= 0
                events = trades.loc[valid, event]
                positions[:, before] = np.column_stack([self.indices(events, -offset) for offset in offsets[before]])
            lower = 0 if include_before and event == 'open_Time' else opened[:, None]
            inside = (positions >= lower) & (positions <= closed[:, None])
        values = finite(self.frame[field]).to_numpy(dtype=float, na_value=np.nan)
        if not len(values) or not len(opened):
            return pd.DataFrame(columns=['offset', 'count', 'q25', 'median', 'q75'])
        samples = pd.DataFrame(np.where(inside, values[positions.clip(0, len(values)-1)], np.nan))
        quantiles = samples.quantile([.25, .5, .75]).T
        return pd.DataFrame(dict(offset=offsets, count=samples.count(), q25=quantiles[.25],
                                 median=quantiles[.5], q75=quantiles[.75]))

    def lag_correlations(self, trades, fields, event, target, count):
        """Correlate matched pairs per lag, with lag zero at the available event bar."""
        lags = np.arange(0 if event == 'open_Time' else 1, count+1)
        target = finite(target.reindex(trades.index)).to_numpy(dtype=float, na_value=np.nan)
        valid_target = np.isfinite(target)
        if len(np.unique(target[valid_target])) < 2 or valid_target.sum() < 3:
            return {}
        sample = trades.loc[valid_target]
        positions = np.column_stack([self.indices(sample[event], lag) for lag in lags])
        present = positions >= 0
        if event == 'close_Time':
            if 'open_Time' not in sample:
                return {}
            opened = self.indices(sample.open_Time)
            present &= (opened[:, None] >= 0) & (positions >= opened[:, None])
        if not present.any():
            return {}
        outcome = target[valid_target, None]
        profiles = {}
        for field in fields:
            values = finite(self.frame[field].iloc[np.maximum(positions, 0).ravel()]).to_numpy(
                dtype=float, na_value=np.nan).reshape(positions.shape)
            complete = present & np.isfinite(values)
            n = complete.sum(axis=0)
            x = rankdata(np.where(complete, values, np.nan), axis=0, nan_policy='omit')
            y = rankdata(np.where(complete, outcome, np.nan), axis=0, nan_policy='omit')
            center = (n+1)/2
            x, y = x-center, y-center
            denominator = np.sqrt(np.nansum(x*x, axis=0)*np.nansum(y*y, axis=0))
            rho = np.divide(np.nansum(x*y, axis=0), denominator, out=np.full(len(lags), np.nan),
                            where=(n >= 3) & (denominator > 0)).clip(-1, 1)
            profiles[field] = pd.DataFrame({'lag': lags, 'ρ': rho, 'count': n})
        return profiles


def strongest_lag(profile):
    usable = profile.dropna(subset=['ρ'])
    if usable.empty:
        return None
    return usable.assign(strength=usable['ρ'].abs().round(12)).sort_values(
        ['strength', 'count', 'lag'], ascending=[False, False, True]).iloc[0]


def best_lag_columns(profiles, heading):
    rows = []
    for field, profile in profiles.items():
        best = strongest_lag(profile)
        if best is not None:
            rows.append({'特徵': field, heading: int(best.lag), '最佳棒 ρ': best['ρ'], '最佳棒有效交易': int(best['count'])})
    result = pd.DataFrame(rows, columns=['特徵', heading, '最佳棒 ρ', '最佳棒有效交易'])
    return result.astype({heading: 'Int64', '最佳棒有效交易': 'Int64'})


def trade_target(trades, target, reason=None):
    if target == 'exit':
        if 'close_reason' not in trades:
            return pd.Series(np.nan, index=trades.index)
        outcome = trades.close_reason
        return outcome.eq(reason).where(outcome.notna()).astype(float)
    if 'profit' not in trades:
        return pd.Series(np.nan, index=trades.index)
    profit = finite(trades.profit)
    if target == 'win':
        return profit.gt(0).where(profit.ne(0) & profit.notna()).astype(float)
    if 'qty' not in trades:
        return pd.Series(np.nan, index=trades.index)
    quantity = finite(trades.qty)
    target_value = profit.div(quantity.where(quantity.gt(0)))
    if target == 'return':
        if 'entry_price' not in trades:
            return pd.Series(np.nan, index=trades.index)
        price = finite(trades.entry_price)
        target_value = 100*target_value.div(price.where(price.gt(0)))
    return finite(target_value)


def rank_features(snapshots, target, binary=False):
    if not len(snapshots.columns):
        return pd.DataFrame()
    target = target.reindex(snapshots.index)
    rows = []
    for field in snapshots:
        values = finite(snapshots[field])
        valid = values.notna() & target.notna()
        x, y = values[valid], target[valid]
        coefficient = (x.corr(y, method='spearman') if len(x) >= 3
                       and x.nunique() > 1 and y.nunique() > 1 else np.nan)
        row = {'特徵': field, 'Spearman ρ': coefficient, '|ρ|': abs(coefficient), '有效交易': len(x)}
        if binary:
            positive, negative = x[y.eq(1)], x[y.eq(0)]
            first, second = positive.median(), negative.median()
            row.update({'目標組筆數': int(y.eq(1).sum()), '對照組筆數': int(y.eq(0).sum()),
                        '目標組中位數': first, '對照組中位數': second, '中位數差': first-second})
        rows.append(row)
    return pd.DataFrame(rows)
