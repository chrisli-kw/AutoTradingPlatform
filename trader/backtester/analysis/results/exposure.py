"""TAIFEX index futures sessions, position changes and marked equity."""
import numpy as np
import pandas as pd


def local_times(values):
    times = pd.DatetimeIndex(pd.to_datetime(values, errors='coerce'))
    return times.tz_convert('Asia/Taipei').tz_localize(None) if times.tz is not None else times


def label_sessions(values, trading_days):
    """Use the next observed day session for the entire preceding night."""
    times = local_times(values)
    dates = times.normalize()
    offsets = times - dates
    day = (offsets >= pd.Timedelta(hours=8, minutes=45)) & (offsets <= pd.Timedelta(hours=13, minutes=45))
    evening = offsets >= pd.Timedelta(hours=15)
    morning = offsets <= pd.Timedelta(hours=5)
    night = evening | morning
    anchors = dates - pd.to_timedelta(morning.astype(int), unit='D')
    calendar = pd.DatetimeIndex(trading_days).dropna().unique().sort_values()
    targets = calendar.searchsorted(anchors, side='right')
    result = np.full(len(times), np.datetime64('NaT'), dtype='datetime64[ns]')
    result[day] = dates[day]
    matched = night & (targets < len(calendar))
    result[matched] = calendar[targets[matched]]
    return pd.DataFrame({'date': result, 'session': np.select([day, night], ['日盤', '夜盤'], default='盤外')})


def session_prices(bars):
    """Retain only first/last timestamps and the closing mark per session/product."""
    columns = {str(c).lower(): c for c in bars}
    if not {'time', 'close'}.issubset(columns):
        return pd.DataFrame()
    times = local_times(bars[columns['time']])
    first = label_sessions(times, ())
    days = first.loc[first.session.eq('日盤'), 'date'].dropna().unique()
    labels = label_sessions(times, days)
    frame = labels.assign(time=times, mark=pd.to_numeric(bars[columns['close']], errors='coerce').to_numpy())
    frame['name'] = (bars[columns['name']].astype(str).to_numpy() if 'name' in columns else '')
    frame = frame.dropna(subset=['date']).sort_values('time', kind='stable')
    data = frame.groupby(['name', 'date', 'session'], sort=False).agg(
        start=('time', 'first'), stop=('time', 'last'), mark=('mark', 'last')).reset_index()
    data.attrs['unassigned_night_bars'] = int((labels.session.eq('夜盤') & labels.date.isna()).sum())
    return data


def quantity_events(records, metadata, name):
    raw = metadata.get('events')
    if raw is not None:
        rows = [(when, qty) for when, symbol, qty in raw if symbol == name]
    else:
        rows = []
        for row in records.itertuples():
            rows.extend([(row.open_Time, row.qty), (row.close_Time, -row.qty)])
    events = pd.DataFrame(rows, columns=['time', 'delta'])
    events['time'] = local_times(events.time)
    events = events.dropna().sort_values('time', kind='stable')
    if raw is None:
        # Legacy records cannot establish ordering of fills within a timestamp.
        events = events.groupby('time', as_index=False).delta.sum()
    events['quantity'] = events.delta.cumsum()
    return events


def daily_exposure(sessions, records, metadata, name):
    sessions = sessions.loc[sessions.name.eq(name)].sort_values('stop').copy()
    if sessions.empty:
        return sessions, sessions
    events = quantity_events(records, metadata, name)
    values = np.r_[0, events.quantity.to_numpy()]
    time = pd.DatetimeIndex(events.time)
    left = time.searchsorted(sessions.start, side='left')
    right = time.searchsorted(sessions.stop, side='right')
    sessions['end_qty'] = values[right]
    sessions['peak_qty'] = [values[a:b+1].max() for a, b in zip(left, right)]
    sessions['min_qty'] = [values[a:b+1].min() for a, b in zip(left, right)]
    opened = np.r_[0, events.delta.clip(lower=0).cumsum().to_numpy(dtype=float)]
    closed = np.r_[0, (-events.delta.clip(upper=0)).cumsum().to_numpy(dtype=float)]
    sessions['entries_qty'] = opened[right] - opened[left]
    sessions['exits_qty'] = closed[right] - closed[left]
    daily = sessions.groupby('date', as_index=False).agg(
        start=('start', 'first'), stop=('stop', 'last'), mark=('mark', 'last'),
        end_qty=('end_qty', 'last'), peak_qty=('peak_qty', 'max'), min_qty=('min_qty', 'min'),
        entries_qty=('entries_qty', 'sum'), exits_qty=('exits_qty', 'sum'))
    return daily, sessions


def equity_at_marks(marks, records, *, point_value, fee, tax_rate, slippage, capital):
    """Price profit follows the engine; charges accrue at each recorded side."""
    timeline = pd.DataFrame({'time': local_times(marks.stop), 'mark': marks.mark.to_numpy()})
    if timeline.empty:
        return timeline
    book_fields = ['gross', 'net_realized', 'cost', 'signed_qty', 'signed_basis']
    if records.empty:
        timeline[book_fields] = 0.
    else:
        trades = records.copy()
        for field in ('qty', 'entry_price', 'exit_price', 'profit'):
            trades[field] = pd.to_numeric(trades[field], errors='coerce')
        trades = trades.dropna(subset=['qty', 'entry_price', 'exit_price', 'profit'])
        quantity = trades.qty.to_numpy()
        entry = trades.entry_price.to_numpy()
        exit_ = trades.exit_price.to_numpy()
        raw = trades.profit.to_numpy()
        theoretical = (exit_-entry)*quantity
        inferred = np.sign(raw*theoretical)
        observed = inferred[inferred != 0]
        # Use the recorded engine convention, including for break-even lots.
        sign = np.where(inferred != 0, inferred, np.median(observed) if len(observed) else 1)
        opened = quantity * (fee + point_value*(slippage + np.abs(entry)*tax_rate))
        closed = quantity * (fee + point_value*(slippage + np.abs(exit_)*tax_rate))
        signed = sign*quantity
        ledger = pd.concat([
            pd.DataFrame(dict(time=local_times(trades.open_Time), gross=0., net_realized=-opened, cost=opened,
                              signed_qty=signed, signed_basis=signed*entry)),
            pd.DataFrame(dict(time=local_times(trades.close_Time), gross=point_value*raw, net_realized=point_value*raw-closed, cost=closed,
                              signed_qty=-signed, signed_basis=-signed*entry))
        ]).dropna(subset=['time']).groupby('time', as_index=True).sum().cumsum()
        counts = ledger.index.searchsorted(timeline.time, side='right')
        timeline[book_fields] = np.vstack([np.zeros(len(book_fields)), ledger[book_fields].to_numpy()])[counts]
    timeline['unrealized'] = np.where(timeline.signed_qty.eq(0), 0.,
                                      point_value*(timeline.mark*timeline.signed_qty-timeline.signed_basis))
    timeline['equity'] = capital + timeline.net_realized + timeline.unrealized
    timeline['drawdown'] = timeline.equity - timeline.equity.cummax().clip(lower=capital)
    # 與權益 MDD 相同以資金為分母 (固定口數不複利)，不再以權益高點為分母
    timeline['drawdown_pct'] = 100 * timeline.drawdown / capital if capital > 0 else np.nan
    return timeline
