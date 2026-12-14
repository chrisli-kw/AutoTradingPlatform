"""Position episodes (flat -> flat), their P&L decomposition and excursions.

The engine stores one row per closed entry lot (FIFO).  A strategy that adds to a
position and exits in parts produces many rows for what is one decision path, so
"why did this trade lose" is answered per episode: how far the market went for
and against the whole book, how much of the best point was given back, and which
entries (base vs. raises) and costs made up the result.
"""
import numpy as np
import pandas as pd

from equity import local_times
from trade_features import MARKET_COLUMNS


def _side(records):
    if 'trade_type' in records and len(records):
        return -1 if str(records.trade_type.iloc[0]).lower() == 'short' else 1
    return 1


def assign_episodes(records):
    """Episode number per record row, built from the book's quantity path per product."""
    frame = records.copy()
    frame['_open'] = local_times(frame.open_Time)
    frame['_close'] = local_times(frame.close_Time)
    frame['_qty'] = pd.to_numeric(frame.qty, errors='coerce').fillna(0.)
    names = frame['name'].astype(str) if 'name' in frame else pd.Series('', index=frame.index)
    episode = pd.Series(-1, index=frame.index, dtype=int)
    bounds = []
    for name, rows in frame.groupby(names, sort=False):
        events = pd.concat([pd.DataFrame({'time': rows._open, 'delta': rows._qty, 'order': 1}),
                            pd.DataFrame({'time': rows._close, 'delta': -rows._qty, 'order': 0})])
        # Exits at a timestamp settle before entries at the same timestamp.
        events = events.groupby(['time', 'order'], as_index=False).delta.sum().sort_values(['time', 'order'])
        held = events.delta.cumsum().round(9).to_numpy()
        before = np.r_[0., held[:-1]]
        starts = events.time.to_numpy()[(before <= 0) & (held > 0)]
        stops = events.time.to_numpy()[(before > 0) & (held <= 0)]
        if len(stops) < len(starts):
            stops = np.r_[stops, rows._close.max().to_datetime64()]
        index = np.searchsorted(starts, rows._open.to_numpy(), side='right') - 1
        offset = len(bounds)
        episode.loc[rows.index] = offset + index
        bounds.extend((name, start, stop) for start, stop in zip(starts, stops))
    return episode, pd.DataFrame(bounds, columns=['name', 'start', 'stop'])


def _bars(frame, name=None):
    columns = {str(c).lower(): c for c in frame}
    if name is not None and 'name' in columns:
        frame = frame.loc[frame[columns['name']].astype(str) == str(name)]
    out = pd.DataFrame({'time': local_times(frame[columns['time']]),
                        'high': pd.to_numeric(frame[columns['high']], errors='coerce').to_numpy(float),
                        'low': pd.to_numeric(frame[columns['low']], errors='coerce').to_numpy(float),
                        'close': pd.to_numeric(frame[columns['close']], errors='coerce').to_numpy(float)})
    return out.dropna().sort_values('time', kind='stable').reset_index(drop=True)


def _path(rows, bars, side, point, costs):
    """Per-bar book P&L (money) while the episode is open, realized included."""
    fee, tax, slip = costs.get('fee', 0.), costs.get('tax_pct', 0.)/100, costs.get('slippage', 0.)
    qty = rows._qty.to_numpy(float)
    entry = pd.to_numeric(rows.entry_price, errors='coerce').to_numpy(float)
    exit_ = pd.to_numeric(rows.exit_price, errors='coerce').to_numpy(float)
    gross = point*pd.to_numeric(rows.profit, errors='coerce').to_numpy(float)
    open_cost = qty*(fee+point*(slip+np.abs(entry)*tax))
    close_cost = qty*(fee+point*(slip+np.abs(exit_)*tax))
    signed = side*qty
    ledger = pd.concat([
        pd.DataFrame({'time': rows._open.to_numpy(), 'qty': signed, 'basis': signed*entry, 'realized': -open_cost}),
        pd.DataFrame({'time': rows._close.to_numpy(), 'qty': -signed, 'basis': -signed*entry, 'realized': gross-close_cost}),
    ]).groupby('time').sum().sort_index().cumsum()
    start, stop = ledger.index[0], ledger.index[-1]
    window = bars.iloc[bars.time.searchsorted(start):bars.time.searchsorted(stop, side='right')]
    state = np.vstack([np.zeros(3), ledger[['qty', 'basis', 'realized']].to_numpy()])[
        ledger.index.searchsorted(window.time.to_numpy(), side='right')]
    q, basis, realized = state[:, 0], state[:, 1], state[:, 2]
    favorable = np.where(q > 0, window.high, window.low)
    adverse = np.where(q > 0, window.low, window.high)
    path = pd.DataFrame({'time': window.time.to_numpy(), 'qty': q, 'price': window.close.to_numpy(),
                         'close': realized+point*(window.close.to_numpy()*q-basis),
                         'best': realized+point*(favorable*q-basis), 'worst': realized+point*(adverse*q-basis)})
    final = float(ledger.realized.iloc[-1])
    return path, final, float((open_cost+close_cost).sum())


def build_episodes(records, bars, costs, *, paths=False):
    """One row per episode; optionally the per-bar paths keyed by episode number."""
    if records is None or records.empty:
        return pd.DataFrame(), {}
    ids, bounds = assign_episodes(records)
    frame = records.assign(_episode=ids.to_numpy(), _open=local_times(records.open_Time),
                           _close=local_times(records.close_Time),
                           _qty=pd.to_numeric(records.qty, errors='coerce').fillna(0.))
    side, point = _side(records), float(costs.get('point_value') or 1.)
    product_bars, rows, stored = {}, [], {}
    reasons = frame.open_reason.astype(str) if 'open_reason' in frame else pd.Series('', index=frame.index)
    for number, group in frame.groupby('_episode', sort=True):
        name = str(group['name'].iloc[0]) if 'name' in group else None
        if name not in product_bars:
            product_bars[name] = _bars(bars, name)
        path, final, cost = _path(group, product_bars[name], side, point, costs)
        opened = group._open.min()
        held = path.loc[path.time < group._close.max()]
        best = held.best.max() if len(held) else final
        reach = held.close.max() if len(held) else final
        worst = held.worst.min() if len(held) else final
        series = product_bars[name]
        high = series.iloc[series.time.searchsorted(opened):series.time.searchsorted(group._close.max(), side='right')]
        top, bottom = (high.high.max(), high.low.min()) if len(high) else (np.nan, np.nan)
        first = group.loc[group._open == opened].iloc[0]
        p0 = float(first.entry_price)
        weights = group._qty
        exit_avg = float(np.average(pd.to_numeric(group.exit_price, errors='coerce'), weights=weights))
        span = top-bottom
        if side > 0:
            entry_eff, exit_eff = (top-p0)/span if span > 0 else np.nan, (exit_avg-bottom)/span if span > 0 else np.nan
        else:
            entry_eff, exit_eff = (p0-bottom)/span if span > 0 else np.nan, (top-exit_avg)/span if span > 0 else np.nan
        kinds = reasons.loc[group.index].str.split(' - ', n=1).str[0]
        gross = point*pd.to_numeric(group.profit, errors='coerce')
        entries = group.drop_duplicates(['_open'])
        condition = str(first.get('open_reason', ''))
        exits = group.close_reason.astype(str) if 'close_reason' in group else pd.Series(dtype=str)
        best_at = held.time.iloc[int(np.argmax(held.best.to_numpy()))] if len(held) else opened
        worst_at = held.time.iloc[int(np.argmin(held.worst.to_numpy()))] if len(held) else opened
        rows.append({
            '持倉': number+1, 'name': name, '開始': opened, '結束': group._close.max(),
            '持倉分鐘': (group._close.max()-opened).total_seconds()/60,
            '進場條件': condition.split(' - ', 1)[-1] if ' - ' in condition else condition,
            '加碼次數': int((kinds.loc[entries.index] == '加碼').sum()),
            '最大口數': float(path.qty.abs().max()) if len(path) else float(group._qty.sum()),
            '淨損益': round(final), '成本': round(cost),
            '基礎倉損益': round(float(gross[kinds != '加碼'].sum())), '加碼損益': round(float(gross[kinds == '加碼'].sum())),
            'MFE': round(float(max(best, final))), '可達MFE': round(float(max(reach, final))), 'MAE': round(float(min(worst, final))),
            '回吐': round(float(max(reach, final)-final)),
            '到MFE分鐘': (best_at-opened).total_seconds()/60, '到MAE分鐘': (worst_at-opened).total_seconds()/60,
            '進場效率': round(float(entry_eff), 3) if np.isfinite(entry_eff) else None,
            '出場效率': round(float(exit_eff), 3) if np.isfinite(exit_eff) else None,
            '曾獲利卻虧損': bool(reach > 0 and final < 0),
            '出場條件': ', '.join(dict.fromkeys(exit_label(value) for value in exits)),
            '紀錄筆數': int(len(group)),
        })
        if paths:
            stored[number+1] = path
    return pd.DataFrame(rows), stored


def exit_label(reason):
    """「停損 - c8」→「停損 c8」：停利與停損各自編號、編號會重複，類型要留著才不會合併"""
    reason = str(reason)
    return ' '.join(reason.split(' - ', 1)) if ' - ' in reason else reason


def exit_kind(reason):
    """出場類型：「停損 - c8」→「停損」；沒有前綴就用整個原因"""
    return str(reason).split(' - ', 1)[0]


def exit_legs(records, bars, costs, ids, horizon=20):
    """One row per exit event (episode, exit time, exit reason) with what happened before and after it.

    Before: the best bar close since the earliest entry of the lots closed here (reachable, the
    strategy decides at bar open) and how much of it was given back at the exit price.
    After: the next ``horizon`` bars from the exit bar on, by close: how far price kept going the
    trade's way (exited early) and against it (exit was right).  Moves are price points x lots,
    times ``point_value``; the exit P&L also subtracts this leg's costs.
    """
    if records is None or records.empty:
        return pd.DataFrame()
    fee, tax, slip = costs.get('fee', 0.), costs.get('tax_pct', 0.)/100, costs.get('slippage', 0.)
    point = float(costs.get('point_value') or 1.)
    side = _side(records)
    frame = records.assign(_episode=ids.reindex(records.index).to_numpy(), _open=local_times(records.open_Time),
                           _close=local_times(records.close_Time),
                           _qty=pd.to_numeric(records.qty, errors='coerce').fillna(0.),
                           _entry=pd.to_numeric(records.entry_price, errors='coerce'),
                           _exit=pd.to_numeric(records.exit_price, errors='coerce'),
                           _profit=pd.to_numeric(records.profit, errors='coerce').fillna(0.),
                           _reason=(records.close_reason.map(exit_label) if 'close_reason' in records else ''),
                           _kind=(records.close_reason.map(exit_kind) if 'close_reason' in records else ''))
    frame['_cost'] = frame._qty*(2*fee+point*(2*slip+(frame._entry.abs()+frame._exit.abs())*tax))
    names = frame['name'].astype(str) if 'name' in frame else pd.Series('', index=frame.index)
    product_bars, rows = {}, []
    for (number, name, closed, reason), group in frame.groupby(['_episode', names, '_close', '_reason'], sort=True):
        if name not in product_bars:
            product_bars[name] = _bars(bars, name if 'name' in frame else None)
        series = product_bars[name]
        times, close = series.time.to_numpy(), series.close.to_numpy()
        qty = float(group._qty.sum())
        if qty <= 0:
            continue
        exit_price = float(np.average(group._exit, weights=group._qty))
        entry_price = float(np.average(group._entry, weights=group._qty))
        opened = group._open.min()
        start, stop = times.searchsorted(opened.to_datetime64()), times.searchsorted(closed.to_datetime64())
        before = close[start:stop]
        peak = float(side*np.max(side*before)) if len(before) else exit_price
        peak = peak if side*(peak-exit_price) > 0 else exit_price
        after = close[stop:stop+int(horizon)]
        run_for = float(max(0., np.max(side*(after-exit_price)))) if len(after) else np.nan
        run_against = float(max(0., np.max(-side*(after-exit_price)))) if len(after) else np.nan
        drift = float(side*(after[-1]-exit_price)) if len(after) else np.nan
        gain = side*(peak-entry_price)
        giveback = side*(peak-exit_price)
        rows.append({
            '持倉': int(number)+1, '出場時間': closed, '出場類型': str(group._kind.iloc[0]), '出場條件': reason, '口數': qty,
            '進場均價': round(entry_price, 2), '出場均價': round(exit_price, 2),
            '出場損益': round(float(point*group._profit.sum()-group._cost.sum())),
            '出場前最佳價': round(peak, 2),
            '回吐': round(point*giveback*qty), '回吐/口': round(point*giveback, 1),
            '回吐比例%': round(100*giveback/gain, 1) if gain > 0 else None,
            '出場後順向/口': None if np.isnan(run_for) else round(point*run_for, 1),
            '出場後逆向/口': None if np.isnan(run_against) else round(point*run_against, 1),
            '出場後淨變化/口': None if np.isnan(drift) else round(point*drift, 1),
            '出場後K棒數': int(len(after)),
            '_opened': opened, '_side': side, '_name': name, '_rows': list(group.index),
        })
    return pd.DataFrame(rows)


def classify_exits(legs, point=1., early_pct=0.2, late_pct=50.):
    """太早 / 太晚 / 吐回後續行 / 適時 per exit leg.

    太早: after the exit, price kept going the trade's way by at least ``early_pct``% of the exit
    price (per lot, by close within the horizon) and further than it went against it.
    太晚: at the exit, at least ``late_pct``% of the reachable gain since entry was given back.
    Both at once: 吐回後續行 (gave back, got shaken out, then the move resumed).
    """
    if legs.empty:
        return pd.Series(dtype=str)
    threshold = legs['出場均價'].abs()*early_pct/100*point
    forward = legs['出場後順向/口'].fillna(0.)
    early = (forward >= threshold) & (forward > legs['出場後逆向/口'].fillna(0.))
    late = legs['回吐比例%'].fillna(0.) >= late_pct
    out = pd.Series('適時', index=legs.index)
    out[early & ~late] = '太早'
    out[late & ~early] = '太晚'
    out[late & early] = '吐回後續行'
    return out


def exit_summary(legs):
    """Exit legs grouped by exit reason; per-lot medians so legs of different size compare."""
    if legs.empty:
        return pd.DataFrame()
    groups = legs.groupby(['出場類型', '出場條件'])
    share = lambda name: groups['出場時機'].apply(lambda v: round(100*(v == name).mean(), 1))  # noqa: E731
    table = pd.DataFrame({
        '出場次數': groups.size(), '口數': groups['口數'].sum(),
        '勝率%': groups['出場損益'].apply(lambda v: round(100*(v > 0).mean(), 1)),
        '出場損益': groups['出場損益'].sum(),
        '回吐/口中位數': groups['回吐/口'].median().round(1),
        '回吐比例%中位數': groups['回吐比例%'].median().round(1),
        '出場後順向/口中位數': groups['出場後順向/口'].median().round(1),
        '出場後逆向/口中位數': groups['出場後逆向/口'].median().round(1),
        '出場後淨變化/口中位數': groups['出場後淨變化/口'].median().round(1),
        '太早%': share('太早'), '太晚%': share('太晚'), '吐回後續行%': share('吐回後續行'), '適時%': share('適時'),
    }).reset_index()
    return table.sort_values('出場損益')


def _opening_kind(records):
    reasons = records.open_reason.astype(str) if 'open_reason' in records else pd.Series('', index=records.index)
    return reasons.str.split(' - ', n=1).str[0], reasons.map(lambda r: r.split(' - ', 1)[-1] if ' - ' in r else r)


def add_legs(records, bars, costs, ids):
    """One row per add (加碼): the lots opened by one add order, from the add to their exits.

    Before: lots still held at the add, their average price and the open gain per lot.
    After: per lot from the add bar to the last exit of these lots: MAE by bar low (short: high),
    reachable MFE by close, giveback = reachable MFE - realized.  P&L is price points x lots x
    ``point_value`` minus these lots' costs.  Without this add = the episode's net minus this
    add's P&L (the other lots' fills unchanged: an approximation, the strategy sizes its exits
    from the position, so its real fills would differ).
    """
    if records is None or records.empty:
        return pd.DataFrame()
    fee, tax, slip = costs.get('fee', 0.), costs.get('tax_pct', 0.)/100, costs.get('slippage', 0.)
    point = float(costs.get('point_value') or 1.)
    side = _side(records)
    kinds, labels = _opening_kind(records)
    frame = records.assign(_episode=ids.reindex(records.index).to_numpy(), _open=local_times(records.open_Time),
                           _close=local_times(records.close_Time), _kind=kinds.to_numpy(), _label=labels.to_numpy(),
                           _qty=pd.to_numeric(records.qty, errors='coerce').fillna(0.),
                           _entry=pd.to_numeric(records.entry_price, errors='coerce'),
                           _exit=pd.to_numeric(records.exit_price, errors='coerce'),
                           _profit=pd.to_numeric(records.profit, errors='coerce').fillna(0.),
                           _reason=(records.close_reason.map(exit_label) if 'close_reason' in records else ''))
    frame['_cost'] = frame._qty*(2*fee+point*(2*slip+(frame._entry.abs()+frame._exit.abs())*tax))
    frame['_net'] = point*frame._profit-frame._cost
    names = frame['name'].astype(str) if 'name' in frame else pd.Series('', index=frame.index)
    product_bars, rows = {}, []
    for (number, name), episode in frame.groupby(['_episode', names], sort=True):
        adds = episode.loc[episode._kind == '加碼']
        if adds.empty:
            continue
        if name not in product_bars:
            product_bars[name] = _bars(bars, name if 'name' in frame else None)
        series = product_bars[name]
        times, close = series.time.to_numpy(), series.close.to_numpy()
        adverse = (series.low if side > 0 else series.high).to_numpy()
        total = float(episode._net.sum())
        for nth, ((opened, label), group) in enumerate(adds.groupby(['_open', '_label'], sort=True), start=1):
            qty = float(group._qty.sum())
            if qty <= 0:
                continue
            price = float(np.average(group._entry, weights=group._qty))
            held = episode.loc[(episode._open < opened) & (episode._close > opened)]
            held_qty = float(held._qty.sum())
            average = float(np.average(held._entry, weights=held._qty)) if held_qty > 0 else np.nan
            last = group._close.max()
            start, stop = times.searchsorted(opened.to_datetime64()), times.searchsorted(last.to_datetime64())
            mae = float(min(0., np.min(side*(adverse[start:stop]-price)))) if stop > start else 0.
            mfe = float(max(0., np.max(side*(close[start:stop]-price)))) if stop > start else 0.
            exit_avg = float(np.average(group._exit, weights=group._qty))
            realized = side*(exit_avg-price)
            net = float(group._net.sum())
            without = total-net
            effect = '由盈轉虧' if total <= 0 < without else '由虧轉盈' if without <= 0 < total else '—'
            rows.append({
                '持倉': int(number)+1, '加碼時間': opened, '加碼條件': label, '第幾次加碼': nth, '口數': qty,
                '加碼價': round(price, 2), '加碼前口數': held_qty,
                '加碼前均價': None if np.isnan(average) else round(average, 2),
                '加碼前浮盈/口': None if np.isnan(average) else round(point*side*(price-average), 1),
                '加碼損益': round(net), '每口損益': round(net/qty, 1),
                '加碼後MAE/口': round(point*mae, 1), '加碼後可達MFE/口': round(point*max(mfe, realized), 1),
                '回吐/口': round(point*(max(mfe, realized)-realized), 1),
                '持到出場分鐘': (last-opened).total_seconds()/60,
                '持倉淨損益': round(total), '拿掉後持倉淨損益': round(without), '對持倉的影響': effect,
                '出場條件': ', '.join(dict.fromkeys(group._reason.astype(str))),
                '_opened': episode._open.min(), '_close': last, '_side': side, '_name': name, '_rows': list(group.index),
            })
    return pd.DataFrame(rows)


def add_summary(legs, by='加碼條件'):
    """Add legs grouped by add condition (or by the n-th add of the position); per-lot medians."""
    if legs.empty:
        return pd.DataFrame()
    groups = legs.groupby(by)
    rate = lambda name: groups['對持倉的影響'].apply(lambda v: round(100*(v == name).mean(), 1))  # noqa: E731
    table = pd.DataFrame({
        '加碼次數': groups.size(), '口數': groups['口數'].sum(),
        '勝率%': groups['加碼損益'].apply(lambda v: round(100*(v > 0).mean(), 1)),
        '加碼損益': groups['加碼損益'].sum(),
        '每口損益中位數': groups['每口損益'].median().round(1),
        '加碼前浮盈/口中位數': groups['加碼前浮盈/口'].median().round(1),
        '加碼後MAE/口中位數': groups['加碼後MAE/口'].median().round(1),
        '加碼後可達MFE/口中位數': groups['加碼後可達MFE/口'].median().round(1),
        '回吐/口中位數': groups['回吐/口'].median().round(1),
        '由盈轉虧%': rate('由盈轉虧'), '由虧轉盈%': rate('由虧轉盈'),
    }).reset_index()
    return table.sort_values('加碼損益' if by == '加碼條件' else by)


def condition_summary(episodes):
    if episodes.empty:
        return pd.DataFrame()
    groups = episodes.groupby('進場條件')
    table = pd.DataFrame({
        '持倉數': groups.size(), '勝率%': (groups['淨損益'].apply(lambda values: (values > 0).mean())*100).round(1),
        '淨損益': groups['淨損益'].sum(), 'MFE中位數': groups['可達MFE'].median().round(),
        'MAE中位數': groups['MAE'].median().round(), '回吐中位數': groups['回吐'].median().round(),
        '出場效率中位數': groups['出場效率'].median().round(3),
        '曾獲利卻虧損%': (groups['曾獲利卻虧損'].mean()*100).round(1),
        '加碼損益': groups['加碼損益'].sum(), '成本': groups['成本'].sum()}).reset_index()
    return table.sort_values('淨損益')


def entry_snapshot(bars, times, names=None):
    """Feature row of the decision bar: the last bar available (tTime) at each fill time."""
    columns = {str(c).lower(): c for c in bars}
    when = local_times(times)
    keys = pd.Series(names if names is not None else [None]*len(when)).astype(object)
    result = [None]*len(when)
    groups = ([(None, bars)] if 'name' not in columns or names is None
              else list(bars.groupby(bars[columns['name']].astype(str), sort=False)))
    for name, subset in groups:
        available = local_times(subset[columns['ttime' if 'ttime' in columns else 'time']])
        order = np.argsort(available.asi8, kind='stable')
        stamps = available.asi8[order]
        wanted = np.flatnonzero((keys == name).to_numpy() if name is not None else np.ones(len(when), bool))
        positions = np.searchsorted(stamps, when[wanted].asi8, side='right') - 1
        for index, position in zip(wanted, positions):
            result[index] = subset.iloc[order[position]] if position >= 0 else pd.Series(dtype=float)
    return pd.DataFrame([row if row is not None else pd.Series(dtype=float) for row in result]).reset_index(drop=True)


def peer_differences(snapshot, peers, outcome, fields, limit=10):
    """Where this episode's entry features sit relative to winners and losers of its condition.

    Only a lead for a hypothesis: with few peers and many features, extreme
    percentiles happen by chance.
    """
    rows = []
    winners, losers = peers.loc[outcome > 0], peers.loc[outcome <= 0]
    for field in fields:
        value = pd.to_numeric(pd.Series([snapshot.get(field)]), errors='coerce').iloc[0]
        won = pd.to_numeric(winners.get(field), errors='coerce').dropna() if field in winners else pd.Series(dtype=float)
        lost = pd.to_numeric(losers.get(field), errors='coerce').dropna() if field in losers else pd.Series(dtype=float)
        if pd.isna(value) or len(won) < 5 or len(lost) < 5:
            continue
        spread = pd.concat([won, lost]).std()
        separation = (won.median()-lost.median())/spread if spread and np.isfinite(spread) and spread > 0 else 0.
        rank = float((won < value).mean()*100)
        rows.append({'特徵': field, '本筆': value, '獲利組中位數': won.median(), '獲利組P10': won.quantile(.1),
                     '獲利組P90': won.quantile(.9), '虧損組中位數': lost.median(), '本筆在獲利組百分位': round(rank, 1),
                     '組間差異': round(float(separation), 3),
                     '偏離獲利組': bool(value < won.quantile(.1) or value > won.quantile(.9))})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table['排序'] = table['組間差異'].abs()*(1+table['偏離獲利組'].astype(int))
    return table.sort_values('排序', ascending=False).drop(columns='排序').head(limit)


def group_differences(snapshots, labels, target, base='適時', fields=(), limit=15):
    """Features of the exit bar: ``target`` exits vs ``base`` exits, ranked by separation.

    Separation = (target median - base median) / pooled std; overlap = share of target
    values inside the base group's P10-P90.  A lead for a hypothesis, not a rule.
    """
    rows = []
    wanted, normal = snapshots.loc[(labels == target).to_numpy()], snapshots.loc[(labels == base).to_numpy()]
    for field in fields:
        a = pd.to_numeric(wanted.get(field), errors='coerce').dropna() if field in wanted else pd.Series(dtype=float)
        b = pd.to_numeric(normal.get(field), errors='coerce').dropna() if field in normal else pd.Series(dtype=float)
        if len(a) < 5 or len(b) < 5:
            continue
        spread = pd.concat([a, b]).std()
        separation = (a.median()-b.median())/spread if spread and np.isfinite(spread) and spread > 0 else 0.
        low, high = b.quantile(.1), b.quantile(.9)
        rows.append({'特徵': field, f'{target}中位數': round(float(a.median()), 3), f'{base}中位數': round(float(b.median()), 3),
                     f'{base}P10': round(float(low), 3), f'{base}P90': round(float(high), 3), '組間差異': round(float(separation), 3),
                     f'{target}落在{base}P10～P90%': round(float(((a >= low) & (a <= high)).mean()*100), 1),
                     f'{target}筆數': len(a), f'{base}筆數': len(b)})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.reindex(table['組間差異'].abs().sort_values(ascending=False).index).head(limit)


def feature_fields(frame, declared=()):
    fields = [field for field in declared if field in frame and str(field).strip().casefold() not in MARKET_COLUMNS]
    if fields:
        return [field for field in fields if pd.api.types.is_numeric_dtype(frame[field])]
    return [column for column in frame if str(column).strip().casefold() not in MARKET_COLUMNS
            and pd.api.types.is_numeric_dtype(frame[column])]
