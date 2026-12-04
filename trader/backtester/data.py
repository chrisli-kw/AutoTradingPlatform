"""Local backtest snapshots and chart helpers; no trading-service imports."""
import os
import pickle
import tempfile
import time
import uuid
from datetime import datetime, timezone
from functools import wraps
from inspect import signature
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from result_statistics import is_highest_profit, record_baseline, meets_benchmark

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT = ROOT / 'runtime' / 'backtester' / 'latest.pkl'


def serialized_snapshot_write(operation):
    parameters = signature(operation)

    @wraps(operation)
    def write(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        path = Path(bound.arguments['path']).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        # The sidecar stays in place so competing processes always lock the same file.
        with path.with_name(path.name+'.lock').open('a+b') as lock:
            lock.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            return operation(*args, **kwargs)
    return write


def _atomic_pickle(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = handle.name
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                # A Windows reader may briefly hold the previous snapshot open.
                if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 7:
                    raise
                time.sleep(.05 * (attempt+1))
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def snapshot_history(new_result, history, history_limit):
    """Project the next retained history for both preview and disk commit."""
    current = dict(new_result)
    mode = current['mode']
    created_at = current['created_at']
    counts = {'short': 0, 'long': 0}
    retained = []
    for item in [current, *history]:
        item_mode = item.get('mode', 'short')
        if item_mode in counts and counts[item_mode] < history_limit:
            retained.append(dict(item))
            counts[item_mode] += 1
    # Compare before retention so pruning cannot silently lower the benchmark.
    previous = record_baseline([item for item in history if item.get('mode', 'short') == mode])
    if meets_benchmark(current['Summary'], previous):
        candidate = retained[0]
        if previous is not None:
            comparison = {key: previous[key] for key in ('created_at', 'mode', 'Summary') if key in previous}
            comparison['Summary'] = dict(previous.get('Summary', {}))
            records = previous.get('Records')
            if isinstance(records, pd.DataFrame):
                columns = [key for key in ('entry_price', 'exit_price', 'drawdown', 'close_Time') if key in records]
                comparison['Records'] = records[columns].copy()
            candidate['previous_record'] = comparison
        for item in retained:
            if item.get('mode', 'short') == mode:
                item['marked'] = item is candidate
                item['new_record'] = item is candidate
        candidate.update(marked_at=created_at, benchmark_at=created_at, benchmark_source='auto')
    return retained


def snapshot_history_entries(previous):
    if not previous:
        return []
    history = previous.get('history', [{
        'created_at': previous['created_at'], 'mode': previous['mode'],
        'Summary': previous['Summary'], 'metadata': previous.get('metadata', {}),
    }])
    history = [dict(item) for item in history]
    for item in history:
        if item['created_at'] == previous['created_at']:
            item.setdefault('Records', previous['Records'])
            if previous.get('bars_file'):
                item.setdefault('bars_file', previous['bars_file'])
            elif previous.get('version') == 1:
                for key in ('KBars_long', 'KBars_short'):
                    item.setdefault(key, previous.get(key, {}))
    return history


def snapshot_identity(path):
    path = Path(path).resolve()
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino


def project_snapshot(current, previous, history_limit):
    current = {key: current[key] for key in ('created_at', 'mode', 'Summary', 'Records', 'metadata', 'bars_file')}
    history = snapshot_history(current, snapshot_history_entries(previous), history_limit)
    payload = {**current, 'version': 2, 'history': history, 'history_limit': history_limit,
               'history_storage': 'per_mode', 'history_mark_scope': 'per_mode', 'marked': bool(history[0].get('marked'))}
    if history[0].get('marked_at'):
        payload['marked_at'] = history[0]['marked_at']
    return payload


@serialized_snapshot_write
def save_snapshot(backtester, results, path=DEFAULT_SNAPSHOT, mode='short', metadata=None, bars_key=None, history_limit=5, *, created_at=None, receipt=None):
    """Persist only results and feature frames, never the strategy/account object."""
    if not isinstance(history_limit, int) or isinstance(history_limit, bool) or not 1 <= history_limit <= 100:
        raise ValueError('history_limit must be an integer between 1 and 100')
    if mode not in ('short', 'long'):
        raise ValueError('mode must be short or long')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Retain the requested history; large feature frames are shared by reference.
    before = snapshot_identity(path)
    previous = load_snapshot(path, include_bars=False) if before else {}
    metadata = dict(metadata or {})
    if isinstance(results.get('PositionMetadata'), dict):
        metadata['positions'] = results['PositionMetadata']
    bars_key = bars_key or uuid.uuid4().hex
    if not bars_key.isalnum():
        raise ValueError('Invalid bars cache key')
    bars_path = path.parent / (path.stem+'.kbars') / (bars_key+'.pkl')
    if not bars_path.is_file():
        _atomic_pickle({'KBars_long': backtester.KBars_long, 'KBars_short': backtester.KBars_short}, bars_path)
    current = {'created_at': created_at or datetime.now(timezone.utc).isoformat(), 'mode': mode,
               'Summary': dict(results['Summary']), 'Records': results['Records'], 'metadata': metadata,
               'bars_file': str(bars_path.relative_to(path.parent))}
    payload = project_snapshot(current, previous, history_limit)
    _atomic_pickle(payload, path)
    if receipt is not None:
        receipt.update(before=before, after=snapshot_identity(path))
    # Only prune feature files no longer referenced by any of the retained runs.
    retained = {item.get('bars_file') for item in payload['history']}
    old_references = {previous.get('bars_file'), *(item.get('bars_file') for item in snapshot_history_entries(previous))}
    for old_reference in old_references - retained - {None}:
        old_path = (path.parent / old_reference).resolve()
        if old_path.parent == bars_path.parent.resolve():
            try:
                old_path.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def history_for_mode(payload, mode=None, limit=None):
    if not payload:
        return []
    history = payload.get('history', [payload])
    if mode is not None:
        history = [item for item in history if item.get('mode', 'short') == mode]
    return history[:limit] if limit is not None else history


def history_cards_for_mode(payload, mode, limit=None):
    """Promote the marked maximum for display; keep stored history chronological."""
    history = history_for_mode(payload, mode, limit)
    record = next((item for item in history if item.get('new_record') is True), None)
    if record is None:
        record = next((item for item in history if item.get('marked') and
                       is_highest_profit(item.get('Summary', {}), history)), None)
    ordered = ([record]+[item for item in history if item is not record]) if record is not None else history
    return [{**item, 'display_new_record': item is record} for item in ordered]


@serialized_snapshot_write
def delete_history(path, created_at):
    """Remove one local result atomically; preserve bars referenced by other runs."""
    path = Path(path)
    payload = load_snapshot(path, include_bars=False)
    history = [dict(item) for item in history_for_mode(payload)]
    if not any(item['created_at'] == created_at for item in history):
        return False
    remaining = [item for item in history if item['created_at'] != created_at]
    _retain_history(path, payload, history, remaining)
    return True


@serialized_snapshot_write
def clear_history_except_best(path, mode, *, retained=None, bars_backup=None):
    """Prune one mode atomically, retaining its designated Benchmark."""
    if mode not in ('short', 'long'):
        raise ValueError('mode 必須是 short 或 long')
    path = Path(path)
    payload = load_snapshot(path, include_bars=False)
    history = snapshot_history_entries(payload)
    candidates = [item for item in history if item.get('mode', 'short') == mode]
    if retained is None:
        best = record_baseline(candidates)
    else:
        if retained.get('mode', 'short') != mode:
            raise ValueError('Benchmark 模式與清除範圍不符。')
        match = next((item for item in candidates if item['created_at'] == retained['created_at']), None)
        best = {**(match or {}), **retained}
        reference = best.get('bars_file')
        if reference:
            bars_path = path.parent/reference
            if not bars_path.is_file():
                if bars_backup is None:
                    raise ValueError('指定 Benchmark 的原始 KBar 已無法讀取，未清除紀錄。')
                os.replace(bars_backup, bars_path)
    if best is None:
        raise ValueError('找不到可比較的回測總損益，未清除任何紀錄。')
    best['marked'] = True
    best['new_record'] = True
    best.setdefault('marked_at', datetime.now(timezone.utc).isoformat())
    remaining = [item for item in history if item.get('mode', 'short') != mode]
    remaining.append(best)
    remaining.sort(key=lambda item: item['created_at'], reverse=True)
    payload['history_mark_scope'] = 'per_mode'
    _retain_history(path, payload, history, remaining)
    return {'removed': sum(item['created_at'] != best['created_at'] for item in candidates),
            'retained_id': best['created_at']}


def _retain_history(path, payload, history, remaining):
    """Save a coherent top-level result before removing unreferenced bar snapshots."""
    for item in history:
        if item['created_at'] == payload['created_at']:
            for key in ('Summary', 'Records', 'metadata', 'bars_file', 'KBars_long', 'KBars_short'):
                if key in payload:
                    item.setdefault(key, payload[key])
    old_references = {item.get('bars_file') for item in history} | {payload.get('bars_file')}
    if not any(item['created_at'] == payload['created_at'] for item in remaining):
        for key in ('Summary', 'Records', 'metadata', 'bars_file', 'KBars_long', 'KBars_short', 'records_available', 'marked', 'marked_at'):
            payload.pop(key, None)
        if remaining:
            newest = remaining[0]
            payload.update({key: value for key, value in newest.items() if key != 'history'})
            payload['records_available'] = isinstance(newest.get('Records'), pd.DataFrame)
            payload.setdefault('Records', pd.DataFrame())
            payload['version'] = 1 if 'KBars_long' in newest or 'KBars_short' in newest else 2
        else:
            payload.update(version=2, Summary={}, Records=pd.DataFrame(), records_available=False)
    payload['history'] = remaining
    top = next((item for item in remaining if item['created_at'] == payload['created_at']), None)
    if top is not None:
        payload['marked'] = bool(top.get('marked'))
        if 'marked_at' in top:
            payload['marked_at'] = top['marked_at']
    _atomic_pickle(payload, path)
    retained = {item.get('bars_file') for item in remaining} | {payload.get('bars_file')}
    cache_directory = (path.parent/(path.stem+'.kbars')).resolve()
    for reference in old_references-retained-{None}:
        candidate = (path.parent/reference).resolve()
        if candidate.parent == cache_directory and candidate.suffix == '.pkl':
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass  # A reader may still hold the file; the saved history is authoritative.
    return True


@serialized_snapshot_write
def set_history_record(path, created_at):
    """Designate one comparison record per mode, independent of the bookmark."""
    path = Path(path)
    payload = load_snapshot(path, include_bars=False)
    history = [dict(item) for item in history_for_mode(payload)]
    chosen = next((item for item in history if item['created_at'] == created_at), None)
    if chosen is None:
        return False
    scoped = [item for item in history if item.get('mode', 'short') == chosen.get('mode', 'short')]
    previous = record_baseline(scoped)
    if previous is not None and previous['created_at'] != created_at:
        comparison = {key: previous[key] for key in ('created_at', 'mode', 'Summary') if key in previous}
        comparison['Summary'] = dict(previous.get('Summary', {}))
        records = previous.get('Records')
        if isinstance(records, pd.DataFrame):
            comparison['Records'] = records[[key for key in ('entry_price', 'exit_price', 'drawdown', 'close_Time') if key in records]].copy()
        chosen['previous_record'] = comparison
    for item in scoped:
        item['new_record'] = item is chosen
        item['marked'] = item is chosen
    chosen['benchmark_at'] = datetime.now(timezone.utc).isoformat()
    chosen['benchmark_source'] = 'manual'
    payload['history'] = history
    payload['marked'] = any(item.get('marked') and item['created_at'] == payload['created_at'] for item in history)
    _atomic_pickle(payload, path)
    return True


@serialized_snapshot_write
def set_history_mark(path, created_at, marked):
    """Persist one bookmark per mode without changing result ordering."""
    if not isinstance(marked, bool):
        raise ValueError('marked 必須是布林值')
    path = Path(path)
    payload = load_snapshot(path, include_bars=False)
    history = [dict(item) for item in history_for_mode(payload)]
    chosen = next((item for item in history if item['created_at'] == created_at), None)
    if chosen is None:
        return False
    if not marked and not chosen.get('marked'):
        return True
    chosen['marked'] = marked
    if marked:
        chosen['marked_at'] = datetime.now(timezone.utc).isoformat()
        for item in history:
            if item is not chosen and item.get('mode', 'short') == chosen.get('mode', 'short'):
                item['marked'] = False
    payload['history'] = history
    payload['marked'] = any(item.get('marked') and item['created_at'] == payload['created_at'] for item in history)
    _atomic_pickle(payload, path)
    return True


def previous_latest_result(payload, result):
    """Compare only the latest selected result against its previous same-mode run."""
    if not result:
        return None
    history = history_for_mode(payload, result.get('mode', 'short'))
    if len(history) > 1 and history[0]['created_at'] == result['created_at']:
        return history[1]
    return None


def select_result(payload, created_at=None, mode=None):
    """Select one complete run without mixing its trades with another run's bars."""
    if mode is not None:
        history = history_for_mode(payload, mode)
        if not history:
            return None
        if created_at not in [item['created_at'] for item in history]:
            created_at = history[0]['created_at']
    if created_at is None or created_at == payload['created_at']:
        return {**payload, 'history_available': payload.get('records_available', True)}
    chosen = next((item for item in payload.get('history', []) if item['created_at'] == created_at), None)
    if chosen is None:
        return {**payload, 'history_available': True}
    selected = {key: value for key, value in payload.items()
                if key not in ('KBars_long', 'KBars_short', 'bars_file', 'Records', 'metadata', 'marked', 'marked_at')}
    selected.update(chosen)
    selected['history_available'] = isinstance(chosen.get('Records'), pd.DataFrame)
    selected.setdefault('Records', pd.DataFrame())
    return selected


def load_snapshot(path=DEFAULT_SNAPSHOT, include_bars=True):
    # Pickle is intentionally limited to trusted, locally generated snapshots.
    with Path(path).open('rb') as handle:
        payload = pickle.load(handle)
    if payload.get('version') not in (1, 2):
        raise ValueError('不支援的快照版本')
    if not isinstance(payload.get('Records'), pd.DataFrame):
        raise ValueError('Records 必須是 DataFrame')
    migrate_marks = payload.get('history_mark_scope') != 'per_mode'
    for mode in ('short', 'long'):
        history = history_for_mode(payload, mode)
        marked = [item for item in history if item.get('marked')]
        if len(marked) > 1:
            timed = [item for item in marked if item.get('marked_at')]
            keep = max(timed, key=lambda item: item['marked_at']) if timed else marked[0]
            for item in marked:
                item['marked'] = item is keep
        elif migrate_marks and not marked and history and is_highest_profit(history[0].get('Summary', {}), history):
            history[0]['marked'] = True
            history[0]['marked_at'] = history[0]['created_at']
        # Old persistent workers could move the automatic pin without updating
        # the separate Benchmark flag. Reconcile that legacy write on loading.
        designated = [item for item in history if item.get('new_record') is True]
        automatic = [item for item in history if item.get('marked') and
                     item.get('marked_at') == item.get('created_at')]
        if designated:
            chosen = max(designated, key=lambda item: item.get('benchmark_at', item['created_at']))
            if automatic:
                candidate = max(automatic, key=lambda item: item['created_at'])
                if (candidate['created_at'] > chosen.get('benchmark_at', chosen['created_at'])
                        and meets_benchmark(candidate.get('Summary', {}), chosen)):
                    previous = {key: chosen[key] for key in ('created_at', 'mode', 'Summary') if key in chosen}
                    records = chosen.get('Records')
                    if isinstance(records, pd.DataFrame):
                        previous['Records'] = records[[key for key in ('entry_price', 'exit_price', 'drawdown', 'close_Time') if key in records]].copy()
                    candidate.setdefault('previous_record', previous)
                    candidate['benchmark_source'] = 'auto'
                    chosen = candidate
            for item in history:
                item['new_record'] = item is chosen
    payload['history_mark_scope'] = 'per_mode'
    payload['marked'] = any(item.get('marked') and item['created_at'] == payload['created_at'] for item in history_for_mode(payload))
    if payload['version'] == 2 and include_bars and payload.get('bars_file'):
        with (Path(path).parent / payload['bars_file']).open('rb') as handle:
            payload.update(pickle.load(handle))
    return payload


def normalize_bars(frame):
    """Accept the engine's Time/Open/... schema and lowercase OHLCV exports."""
    frame = frame.copy()
    columns = {str(c).lower(): c for c in frame.columns}
    mapping = {columns[k]: k for k in ('open', 'high', 'low', 'close', 'volume') if k in columns}
    if 'time' in columns:
        mapping[columns['time']] = 'Time'
    frame = frame.rename(columns=mapping)
    if 'Time' not in frame and isinstance(frame.index, pd.DatetimeIndex):
        frame['Time'] = frame.index
    if 'Time' not in frame:
        raise ValueError('KBar 缺少 Time 欄位或 DatetimeIndex')
    frame['Time'] = pd.to_datetime(frame['Time'], errors='coerce')
    return frame.dropna(subset=['Time']).sort_values('Time', kind='stable').reset_index(drop=True)


def trade_records(trade):
    if trade is None:
        return []
    if isinstance(trade, pd.DataFrame):
        return trade.to_dict('records')
    return [dict(trade)]


def trade_window(frame, trade=None, context=100, start=None, end=None):
    """Slice actual bars, preserving exact intrabar execution timestamps."""
    trades = trade_records(trade)
    if trades:
        opening = min(pd.Timestamp(item['open_Time']) for item in trades)
        closing = max(pd.Timestamp(item['close_Time']) for item in trades)
        if frame.empty or opening > frame.Time.iloc[-1] or closing < frame.Time.iloc[0]:
            return frame.iloc[:0]
        left = frame.Time.searchsorted(opening, side='left')
        right = frame.Time.searchsorted(closing, side='right')
        return frame.iloc[max(0, left-context):min(len(frame), right+context)]
    if frame.Time.is_monotonic_increasing:
        left = frame.Time.searchsorted(pd.Timestamp(start), side='left') if start is not None else 0
        right = frame.Time.searchsorted(pd.Timestamp(end)+pd.Timedelta(days=1), side='left') if end is not None else len(frame)
        # A positional slice keeps the immutable source arrays shared. Boolean
        # indexing copied every feature before overview aggregation, even on cache hits.
        return frame.iloc[left:max(left, right)]
    mask = pd.Series(True, index=frame.index)
    if start is not None:
        mask &= frame.Time >= pd.Timestamp(start)
    if end is not None:
        mask &= frame.Time < pd.Timestamp(end) + pd.Timedelta(days=1)
    return frame.loc[mask]


def indicator_snapshot(frame, trade):
    """Show the signal bar used by tTime, plus the bar at execution (separately)."""
    rows = []
    for label, key in [('進場', 'open_Time'), ('出場', 'close_Time')]:
        when = pd.Timestamp(trade[key])
        if 'tTime' in frame:
            signals = frame.loc[pd.to_datetime(frame.tTime, errors='coerce') == when]
            if not signals.empty:
                rows.append(signals.iloc[-1].rename(label + '訊號列（tTime 對應）'))
        if frame.Time.is_monotonic_increasing:
            position = frame.Time.searchsorted(when, side='right')-1
            if position >= 0:
                rows.append(frame.iloc[position].rename(label + '時間所在列（Time ≤ 成交時間）'))
        else:
            historical = frame.loc[frame.Time <= when]
            if not historical.empty:
                rows.append(historical.iloc[-1].rename(label + '時間所在列（Time ≤ 成交時間）'))
    result = pd.DataFrame(rows)
    return result.rename(columns={c: str(c).lower() for c in result
                                  if str(c).lower() in ('open', 'high', 'low', 'close', 'volume')})


def format_candle_hover(figure):
    """Keep the unified date and OHLC values without the trace name."""
    for trace in figure.select_traces(selector=dict(type='candlestick')):
        trace.update(hoverinfo='x+y', xhoverformat='%Y %b %d')
        figure.layout['xaxis' + (trace.xaxis or 'x')[1:]].hoverformat = '%Y %b %d'
    return figure


def chart_rangebreaks(times):
    ordered = times.drop_duplicates().sort_values().reset_index(drop=True)
    intervals = ordered.diff().dropna()
    step = intervals.median()
    if pd.notna(step) and step > pd.Timedelta(0):
        return [dict(bounds=[(ordered.iloc[index-1]+step).isoformat(), ordered.iloc[index].isoformat()])
                for index in intervals[intervals > step*1.5].index]
    return []


def chart_trade_lines(trade):
    trades = trade_records(trade)
    colors = ['#2563eb', '#a855f7', '#059669', '#ea580c', '#db2777', '#0891b2']
    for index, item in enumerate(trades):
        trade_id = item.get('交易編號', index)
        color_index = int(trade_id) if str(trade_id).isdigit() else index
        for time_key, color in [('open_Time', '#06b6d4'), ('close_Time', '#f59e0b')]:
            when = pd.Timestamp(item[time_key]).isoformat()
            yield dict(type='line', x0=when, x1=when, y0=0, y1=1, yref='y domain',
                       line=dict(color=colors[color_index % len(colors)] if len(trades) > 1 else color, dash='dot'))


def build_chart(frame, indicators=(), trade=None, price_padding=None, compress_gaps=None, price_overlays=()):
    trades = trade_records(trade)
    indicators = [c for c in indicators if c in frame.columns]
    volume = 'volume' in frame
    count = 1 + len(indicators)
    titles = ['價格與成交量' if volume else '價格'] + list(indicators)
    figure = make_subplots(rows=count, cols=1, shared_xaxes=True,
                           specs=[[{'secondary_y': volume}]]+[[{}] for _ in indicators],
                           row_heights=[3]+[1]*(count-1),
                           vertical_spacing=min(.07, .35/count), subplot_titles=titles)
    if {'open', 'high', 'low', 'close'}.issubset(frame.columns):
        figure.add_trace(go.Candlestick(x=frame.Time, open=frame.open, high=frame.high,
                                       low=frame.low, close=frame.close, name='OHLC',
                                       yhoverformat=',.0f'), row=1, col=1)
    elif 'close' in frame:
        figure.add_trace(go.Scatter(x=frame.Time, y=frame.close, name='close'), row=1, col=1)
    if volume:
        figure.add_trace(go.Bar(x=frame.Time, y=frame.volume, name='volume', opacity=.22,
                               marker_color='#8b927f'), row=1, col=1, secondary_y=True)
        maximum_volume = pd.to_numeric(frame.volume, errors='coerce').max()
        maximum_volume = float(maximum_volume) if pd.notna(maximum_volume) and maximum_volume > 0 else 1.
        figure.update_yaxes(range=[0, maximum_volume*4], showgrid=False, showticklabels=False,
                            zeroline=False, fixedrange=True, row=1, col=1, secondary_y=True)
    for column, label, color in price_overlays:
        figure.add_trace(go.Scatter(x=frame.Time, y=frame[column], name=label, mode='lines',
                                   connectgaps=False, showlegend=True, line=dict(color=color, width=1.6)),
                         row=1, col=1)
    for row, column in enumerate(indicators, start=2):
        figure.add_trace(go.Scatter(x=frame.Time, y=frame[column], name=column,
                                   mode='lines', connectgaps=False), row=row, col=1)
    colors = ['#2563eb', '#a855f7', '#059669', '#ea580c', '#db2777', '#0891b2']
    for index, item in enumerate(trades):
        trade_id = item.get('交易編號', index)
        color_index = int(trade_id) if str(trade_id).isdigit() else index
        for label, time_key, price_key, symbol, color in [
            ('進場', 'open_Time', 'entry_price', 'triangle-up', '#06b6d4'),
            ('出場', 'close_Time', 'exit_price', 'triangle-down', '#f59e0b'),
        ]:
            when = pd.Timestamp(item[time_key])
            if len(trades) > 1:
                color = colors[color_index % len(colors)]
            marker_label = label if len(trades) == 1 else f'交易 {trade_id} {label}'
            figure.add_trace(go.Scatter(x=[when], y=[item[price_key]], mode='markers+text',
                                       name=marker_label, text=[marker_label], textposition='top center',
                                       customdata=[[str(trade_id), str(item.get('name', ''))]],
                                       hovertemplate='交易 %{customdata[0]} · %{customdata[1]}<br>%{x}<br>價格 %{y:,.0f}<extra>%{fullData.name}</extra>',
                                       marker=dict(symbol=symbol, color=color, size=14)), row=1, col=1)
    for shape in chart_trade_lines(trade):
        for row in range(1, count+1):
            figure.add_shape(shape, row=row, col=1)
    price_columns = [c for c in ['open', 'high', 'low', 'close'] if c in frame]
    price_columns.extend(column for column, _, _ in price_overlays)
    if price_columns:
        minimum = frame[price_columns].min().min()
        maximum = frame[price_columns].max().max()
        if trades:
            minimum = min(minimum, *(item[key] for item in trades for key in ['entry_price', 'exit_price']))
            maximum = max(maximum, *(item[key] for item in trades for key in ['entry_price', 'exit_price']))
        if pd.notna(minimum) and pd.notna(maximum):
            padding = (max(5., (maximum-minimum)*.08) if trades else 1000.) if price_padding is None else price_padding
            figure.update_yaxes(range=[float(minimum)-padding, float(maximum)+max(5., (maximum-minimum)*.05)],
                                autorange=False, tickformat=',.0f', hoverformat=',.0f', row=1, col=1, secondary_y=False)
    if compress_gaps is None:
        compress_gaps = bool(trades)
    if compress_gaps and len(frame) > 1:
        figure.update_xaxes(rangebreaks=chart_rangebreaks(frame.Time))
    figure.update_layout(height=600+170*(count-1), margin=dict(l=25, r=25, t=40, b=30),
                         hovermode='x unified', template='plotly_dark', showlegend=False)
    if price_overlays:
        for trace in figure.data:
            trace.showlegend = trace.showlegend is True
        figure.update_layout(showlegend=True, legend=dict(orientation='h', x=0, y=1, yanchor='bottom'))
    figure.update_xaxes(rangeslider_visible=False, showspikes=False, showticklabels=True, ticks='outside', automargin=True)
    return format_candle_hover(figure)
