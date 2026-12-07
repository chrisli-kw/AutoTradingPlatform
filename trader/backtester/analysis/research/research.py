"""Offline field and strategy diagnostics. Never execute a strategy or modify bars."""
import numpy as np
import pandas as pd


def local_times(values):
    """Engine naive timestamps are Taipei local time; normalize aware exports."""
    times = pd.to_datetime(values, errors='coerce')
    if getattr(times.dt, 'tz', None) is not None:
        times = times.dt.tz_convert('Asia/Taipei').dt.tz_localize(None)
    return times


def research_frame(frame, fields, preserve=()):
    mapping = {str(c).lower(): c for c in frame}
    requested = {mapping.get(str(c).lower(), c) if c not in frame else c: c for c in fields}
    columns = list(dict.fromkeys([mapping.get('time', 'Time'), *requested,
                                 *[mapping[k] for k in ('close', 'ttime') if k in mapping]]))
    result = frame[[c for c in columns if c in frame]].copy()
    result = result.rename(columns={**requested, **{mapping[k]: k if k == 'close' else 'tTime'
                                    for k in ('close', 'ttime') if k in mapping}})
    if 'Time' not in result:
        if 'time' in mapping:
            result = result.rename(columns={mapping['time']: 'Time'})
        elif isinstance(frame.index, pd.DatetimeIndex):
            result['Time'] = frame.index
        else:
            raise ValueError('KBar 缺少時間欄位')
    result['Time'] = local_times(result.Time)
    if 'tTime' in result:
        result['tTime'] = local_times(result.tTime)
    for column in result:
        if column not in ('Time', 'tTime', *preserve):
            result[column] = pd.to_numeric(result[column], errors='coerce')
    return result.dropna(subset=['Time']).sort_values('Time', kind='stable').reset_index(drop=True)


def finite(values):
    return pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)


def interval_mask(bars, records):
    """Union of inclusive trade intervals, without filling gaps between trades."""
    change = np.zeros(len(bars)+1, dtype=np.int64)
    if not {'open_Time', 'close_Time'}.issubset(records):
        return change[:-1].astype(bool)
    opened, closed = local_times(records.open_Time), local_times(records.close_Time)
    valid = opened.notna() & closed.notna() & closed.ge(opened)
    left = bars.Time.searchsorted(opened[valid], side='left')
    right = bars.Time.searchsorted(closed[valid], side='right')
    np.add.at(change, left, 1)
    np.add.at(change, right, -1)
    return change.cumsum()[:-1] > 0


def entry_samples(bars, records, field):
    """Use tTime availability; without it, use strictly previous bar (conservative)."""
    if bars.empty or records.empty or 'open_Time' not in records:
        return pd.DataFrame()
    trades = records.copy()
    trades['open_Time'] = local_times(trades.open_Time)
    trades['trade_id'] = np.arange(len(trades))
    trades = trades.dropna(subset=['open_Time']).sort_values('open_Time', kind='stable')
    signal = bars[['Time', field]].copy()
    signal['bar_id'] = bars.index
    signal['available'] = bars.tTime if 'tTime' in bars else bars.Time
    signal = signal.dropna(subset=['available'])
    signal = signal.loc[signal.available.ge(signal.Time)].sort_values('available', kind='stable')
    if signal.empty:
        return pd.DataFrame()
    result = pd.merge_asof(trades, signal.rename(columns={field: 'indicator', 'Time': 'signal_Time'}),
                           left_on='open_Time', right_on='available',
                           direction='backward', allow_exact_matches='tTime' in bars,
                           suffixes=('', '_bar'))
    result = result.loc[result.bar_id.notna() & result.open_Time.le(signal.available.max())].copy()
    if 'tTime' not in bars:
        # The last bar has no known end time; do not assume it was complete.
        result = result.loc[result.bar_id.lt(len(bars)-1)]
    result['indicator'] = finite(result.indicator)
    return result


def selection_mask(bars, records, field, start, end, scope='all', selected=None):
    mask = bars.Time.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()
    if scope == 'trades':
        mask &= interval_mask(bars, selected if selected is not None else pd.DataFrame())
    elif scope == 'entry':
        entries = entry_samples(bars, records, field)
        if not entries.empty:
            entries = entries.loc[entries.open_Time.between(pd.Timestamp(start), pd.Timestamp(end))]
        ids = entries.bar_id.dropna().astype(int).unique() if not entries.empty else []
        mask &= bars.index.isin(ids)
    return mask


def describe(values):
    raw = pd.to_numeric(values, errors='coerce')
    clean = finite(raw).dropna()
    quality = {'總筆數': len(raw), '有效': len(clean), '缺失': int(raw.isna().sum()),
               '非有限': int(np.isinf(raw.to_numpy(dtype=float, na_value=np.nan)).sum())}
    return clean.describe(percentiles=[.05, .25, .5, .75, .95]).rename('值').to_frame(), quality


def density(values, bins=30, multiplier=1., max_sample=5000):
    clean = np.sort(finite(values).dropna().to_numpy(dtype=float))
    counts, edges = np.histogram(clean, bins=bins, density=True) if len(clean) else ([], [])
    if len(clean) < 2 or clean[-1] == clean[0]:
        return {'counts': counts, 'edges': edges, 'x': [], 'y': [], 'sample': len(clean), 'bandwidth': None}
    bandwidth = float(np.std(clean, ddof=1)*len(clean)**(-.2)*multiplier)
    sampled = clean[np.linspace(0, len(clean)-1, min(len(clean), max_sample), dtype=int)]
    x = np.linspace(clean[0]-bandwidth*2, clean[-1]+bandwidth*2, 240)
    y = np.concatenate([np.exp(-.5*((part[:, None]-sampled)/bandwidth)**2).mean(axis=1)
                        /(bandwidth*np.sqrt(2*np.pi)) for part in np.array_split(x, 8)])
    return {'counts': counts, 'edges': edges, 'x': x, 'y': y,
            'sample': len(sampled), 'bandwidth': bandwidth}


def forward_samples(bars, field, horizon, mask, end, side=1, cost_bps=0.):
    if 'close' not in bars:
        raise ValueError('資料缺少 close，無法計算後續報酬')
    close = finite(bars.close)
    target = bars.Time.shift(-int(horizon))
    available = bars.tTime if 'tTime' in bars else bars.Time
    target_available = available.shift(-int(horizon))
    returns = side*(close.shift(-int(horizon))/close.where(close > 0)-1)*100
    result = pd.DataFrame({'Time': bars.Time, 'feature': finite(bars[field]),
                           'available': available, 'target_Time': target_available,
                           'gross_pct': returns, 'net_pct': returns-cost_bps/100})
    valid = mask & target.notna() & target_available.le(pd.Timestamp(end)) & result.available.notna()
    valid &= result.available.ge(result.Time) & result.target_Time.gt(result.available)
    return result.loc[valid].replace([np.inf, -np.inf], np.nan).dropna()


def quantile_report(samples, bins=5):
    if samples.empty:
        return pd.DataFrame()
    frame = samples.copy()
    if frame.feature.nunique() < 2:
        frame['分組'] = '全部（常數欄位）'
    else:
        frame['分組'] = pd.qcut(frame.feature, bins, duplicates='drop').astype(str)
    return frame.groupby('分組', sort=False, observed=True).agg(
        樣本數=('net_pct', 'count'), 指標最小=('feature', 'min'), 指標最大=('feature', 'max'),
        平均淨報酬_pct=('net_pct', 'mean'), 中位淨報酬_pct=('net_pct', 'median'),
        勝率_pct=('net_pct', lambda v: 100*v.gt(0).mean())).reset_index()


def conditional_returns(bars, field, mask, conditions, match, horizons, end, side=1, cost_bps=0., *, matches=None, forward=None):
    """Filter signal rows, never the timeline used to count forward bars."""
    from filters import apply_filters
    if matches is None:
        selected = apply_filters(bars, conditions, match) if conditions else bars
        matches = bars.index.isin(selected.index)
    matches = np.asarray(mask, dtype=bool) & matches
    rows, details = [], []
    if forward is None:
        work = bars.assign(_condition_signal_=1.)
        def forward(horizon):
            return forward_samples(work, '_condition_signal_', horizon, mask, end, side, cost_bps)
    for horizon in horizons:
        samples = forward(horizon).assign(feature=lambda result: bars.loc[result.index, field])
        hit = samples.loc[samples.index.isin(bars.index[matches])]
        for label, group in [('母體基準', samples), ('符合組合條件', hit)]:
            values = group.net_pct
            rows.append({'後續棒數': int(horizon), '樣本': label, '樣本數': len(group),
                         '平均淨報酬_pct': values.mean(), '中位淨報酬_pct': values.median(),
                         '勝率_pct': 100*values.gt(0).mean() if len(group) else np.nan,
                         'P05_pct': values.quantile(.05), 'P25_pct': values.quantile(.25),
                         'P75_pct': values.quantile(.75), 'P95_pct': values.quantile(.95)})
        part = hit.copy()
        part.insert(0, '後續棒數', int(horizon))
        details.append(part)
    return pd.DataFrame(rows), pd.concat(details, ignore_index=True) if details else pd.DataFrame(), matches


def period_labels(times, period):
    if period == 'session':
        minute = times.dt.hour*60+times.dt.minute
        return '時段', np.where(minute.between(8*60+45, 13*60+45), '08:45–13:45', '其餘時段')
    return '期間', times.dt.to_period('Y' if period == 'year' else 'M').astype(str)


def time_stability(bars, field, mask, period='month'):
    frame = bars.loc[mask, ['Time', field]].copy()
    frame[field] = finite(frame[field])
    key, labels = period_labels(frame.Time, period)
    frame[key] = labels
    return frame.groupby(key)[field].agg(樣本數='count', 平均='mean', 標準差='std',
        Q1=lambda v: v.quantile(.25), 中位數='median', Q3=lambda v: v.quantile(.75),
        P05=lambda v: v.quantile(.05), P95=lambda v: v.quantile(.95)).reset_index()


def lag_relationship(bars, field, other, mask, lags):
    rows = []
    for lag in lags:
        pair = pd.DataFrame({'x': finite(bars[field]).shift(int(lag)), 'y': finite(bars[other])}).loc[mask].dropna()
        rows.append({'落後棒數': lag, '樣本數': len(pair), 'Spearman': pair.x.corr(pair.y, method='spearman')
                     if len(pair) >= 3 and pair.x.nunique() > 1 and pair.y.nunique() > 1 else np.nan})
    return pd.DataFrame(rows)


def excursions(bars, records):
    """Fully contained bars only; incomplete entry/exit bars never invent excursions."""
    if not {'high', 'low'}.issubset(bars) or not {'open_Time', 'close_Time', 'entry_price'}.issubset(records):
        raise ValueError('MAE／MFE 需要 high、low 與交易的進出場時間、進場價')
    if 'tTime' in bars:
        available = bars.tTime
    else:
        available = bars.Time.shift(-1)
    rows = []
    trades = records.copy()
    trades['open_Time'], trades['close_Time'] = local_times(trades.open_Time), local_times(trades.close_Time)
    trades['entry_price'] = pd.to_numeric(trades.entry_price, errors='coerce')
    for i, trade in trades.iterrows():
        opening, closing = trade.open_Time, trade.close_Time
        price = pd.to_numeric(trade.entry_price, errors='coerce')
        if pd.isna(opening) or pd.isna(closing) or closing < opening or pd.isna(price) or not np.isfinite(price) or price <= 0:
            continue
        left, right = bars.Time.searchsorted(opening), bars.Time.searchsorted(closing, side='right')
        part = bars.iloc[left:right]
        part = part.loc[available.iloc[left:right].le(closing) & available.iloc[left:right].ge(part.Time)]
        high, low = finite(part.high).max(), finite(part.low).min()
        short = str(trade.get('trade_type', 'long')).lower() == 'short'
        mfe = max(0., (1-low/price if short else high/price-1)*100) if pd.notna(low if short else high) else np.nan
        mae = min(0., (1-high/price if short else low/price-1)*100) if pd.notna(high if short else low) else np.nan
        rows.append({'交易編號': trade.get('交易編號', i), 'open_Time': opening, 'close_Time': closing,
                     '持倉分鐘': (closing-opening).total_seconds()/60, '完整K棒數': len(part),
                     'MFE_pct': mfe, 'MAE_pct': mae, 'profit': trade.get('profit', np.nan),
                     **{key: trade[key] for key in ('name', 'trade_type', '_research_match') if key in trade}})
    return pd.DataFrame(rows)


def matched_excursions(report, minimum):
    if report.empty or '_research_match' not in report or not report['_research_match'].any():
        return pd.DataFrame()
    complete = report.dropna(subset=['MAE_pct', 'MFE_pct'])
    lengths = pd.cut(complete['持倉分鐘'], [-1, 30, 120, 480, 1440, np.inf])
    keys = [complete[column] for column in ('name', 'trade_type') if column in complete]
    rows = []
    for group, part in complete.groupby([*keys, lengths], observed=True, dropna=False):
        hit, base = (part.loc[part['_research_match'].eq(value)] for value in (True, False))
        if hit.empty or len(base) < minimum:
            continue
        rows.append({'配對群': ' / '.join(map(str, group if isinstance(group, tuple) else (group,))),
                     '條件筆數': len(hit), '基準筆數': len(base),
                     '條件 MAE 中位數': hit.MAE_pct.median(), '基準 MAE 中位數': base.MAE_pct.median(),
                     '條件 MFE 中位數': hit.MFE_pct.median(), '基準 MFE 中位數': base.MFE_pct.median(),
                     'MAE 中位數改善': hit.MAE_pct.median()-base.MAE_pct.median(),
                     'MAE 下尾改善': hit.MAE_pct.quantile(.25)-base.MAE_pct.quantile(.25),
                     'MFE 中位數差': hit.MFE_pct.median()-base.MFE_pct.median()})
    return pd.DataFrame(rows)


def walk_forward(samples, folds=4, bins=5, cost_bps=0.):
    """Expanding chronological train windows; purge overlapping forward labels.

    Select one quantile bin using training mean only, then freeze its boundaries.
    This diagnoses a single-field rule, not the original strategy or a portfolio.
    """
    samples = samples.sort_values('Time', kind='stable').reset_index(drop=True)
    samples['net_pct'] = samples.gross_pct-cost_bps/100
    if len(samples) < max(30, folds*6):
        return pd.DataFrame(), pd.DataFrame()
    first = len(samples)//2
    boundaries = np.linspace(first, len(samples), folds+1, dtype=int)
    rows, observations = [], []
    for fold, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:]), 1):
        test = samples.iloc[a:b].copy()
        # Conservative split at the first test signal's Time, not its later availability.
        cutoff = test.Time.iloc[0]
        train = samples.iloc[:a].loc[lambda f: f.target_Time.lt(cutoff)]
        if len(train) < 10 or train.feature.nunique() < 2:
            continue
        interior = np.unique(np.quantile(train.feature, np.linspace(0, 1, bins+1)[1:-1]))
        edges = np.r_[-np.inf, interior, np.inf]
        train_bins = pd.cut(train.feature, edges, labels=False)
        means = train.groupby(train_bins).net_pct.mean()
        best = int(means.idxmax())
        chosen = pd.cut(test.feature, edges, labels=False).eq(best)
        selected = test.loc[chosen].copy()
        selected['fold'] = fold
        observations.append(selected)
        rows.append({'輪次': fold, '訓練截止': train.Time.max(), '訓練最晚目標': train.target_Time.max(), '測試起始': test.Time.min(),
                     '測試結束': test.Time.max(), '訓練筆數': len(train), '測試筆數': len(test),
                     '規則下界_不含': edges[best], '規則上界_含': edges[best+1],
                     '訓練選中樣本': int(train_bins.eq(best).sum()), '觸發筆數': len(selected),
                     '訓練淨報酬_pct': means.loc[best], '測試淨報酬_pct': selected.net_pct.mean(),
                     '測試基準_pct': test.net_pct.mean(),
                     '測試勝率_pct': 100*selected.net_pct.gt(0).mean() if len(selected) else np.nan})
    selected = pd.concat(observations, ignore_index=True) if observations else pd.DataFrame()
    costs = sorted(set([0., float(cost_bps), max(1., float(cost_bps)*2)]))
    sensitivity = pd.DataFrame([{'來回成本_bps': cost,
        '樣本數': len(selected), '平均淨報酬_pct': (selected.gross_pct-cost/100).mean() if len(selected) else np.nan,
        '勝率_pct': 100*(selected.gross_pct-cost/100).gt(0).mean() if len(selected) else np.nan} for cost in costs])
    return pd.DataFrame(rows), sensitivity
