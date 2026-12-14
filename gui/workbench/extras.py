'''② 策略編輯 & 測試的其餘功能 (與 Streamlit 版相同的計算，不載入 Streamlit)

- 持倉／權益圖
- 本次策略版本
- 執行紀錄與分段耗時
- 交易抽屜與統計的列動作
'''
import json
import math
import pickle
import threading
from collections import OrderedDict
from difflib import unified_diff
from pathlib import Path

import pandas as pd

from . import service  # noqa: F401  先讓回測平台的模組資料夾上 sys.path

import data as bt_data  # noqa: E402
from exposure import daily_exposure, equity_at_marks, label_sessions, session_prices  # noqa: E402
from parameter_grid import REASON_CLASS  # noqa: E402
from workspace import STRATEGY_CLASSES  # noqa: E402

EXPOSURE_HELP = (
    '台北時間 08:45–13:45 為日盤；15:00–翌日 05:00 的同一段夜盤歸入下一個有日盤資料的交易日。'
    '月概覽顯示各月最高持倉與平均時段末持倉；逐日明細略過 0 口圖示。'
    '舊紀錄以已平倉明細重建，同一時間戳使用淨變動。'
)
SCOPES = ('整日', '日盤', '夜盤')
SESSION_CACHE_VERSION = 1
COST_DEFAULTS = {'capital': 1_000_000., 'point_value': 1., 'fee': 0., 'tax': 0., 'slippage': 0.}

_lock = threading.RLock()
_sessions = OrderedDict()   # (identity, mode, scale) → 日夜盤收價 (很小，最多 8 份)
_bars = {'key': None, 'frame': None}   # 交易抽屜用的 K 棒 (只留一份)
_profiles = {}   # 快照 → 最後一次成功回測的 profile (Streamlit 版存在 session_state)


# ------------------------------------------------------------------ 共用
def _cell(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime('%Y-%m-%d %H:%M:%S')
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if isinstance(value, (int, str, bool)) else str(value)


def _seconds(values):
    '''台北時間 (無時區) 當作 UTC 秒數，與網站其他圖表相同'''
    times = pd.DatetimeIndex(pd.to_datetime(values, errors='coerce'))
    if times.tz is not None:
        times = times.tz_convert('Asia/Taipei').tz_localize(None)
    return [None if pd.isna(t) else int((t - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')) for t in times]


def _numbers(values, digits=4):
    out = []
    for v in pd.to_numeric(pd.Series(values), errors='coerce'):
        out.append(None if pd.isna(v) or not math.isfinite(float(v)) else round(float(v), digits))
    return out


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino


def _bars_path(bench, data):
    if not data.get('bars_file'):
        return None
    _, snapshot = bench.paths()
    return (Path(snapshot).parent / data['bars_file']).resolve()


def _read_payload(identity):
    from .research import cached_bars
    payload = cached_bars(identity[0])  # ① ③ 已載入同一份就直接用，不再另讀一份
    if payload is not None:
        return payload
    with open(identity[0], 'rb') as stream:
        return pickle.load(stream)


# ------------------------------------------------------------------ 日夜盤收價
def _session_cache_path(identity, mode, scale):
    bars = Path(identity[0])
    safe_scale = ''.join(ch if ch.isalnum() else '_' for ch in str(scale or 'default'))
    return bars.parent / 'sessions' / f'{bars.stem}.{mode}.{safe_scale}.pkl'


def _read_session_cache(identity, mode, scale):
    try:
        with open(_session_cache_path(identity, mode, scale), 'rb') as stream:
            cached = pickle.load(stream)
    except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError):
        return None
    if not isinstance(cached, dict) or cached.get('version') != SESSION_CACHE_VERSION or tuple(cached.get('identity', ())) != tuple(identity):
        return None
    return cached.get('sessions') if isinstance(cached.get('sessions'), pd.DataFrame) else None


def _write_session_cache(identity, mode, scale, sessions):
    target = _session_cache_path(identity, mode, scale)
    try:
        target.parent.mkdir(exist_ok=True)
        temporary = target.with_name(target.name + '.tmp')
        with open(temporary, 'wb') as stream:
            pickle.dump({'version': SESSION_CACHE_VERSION, 'identity': tuple(identity), 'sessions': sessions}, stream,
                        protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(target)
        # 歷史清理後已刪除的 K 棒世代，其快取一併刪除
        for stale in target.parent.glob('*.pkl'):
            if not (target.parent.parent / (stale.name.split('.', 1)[0] + '.pkl')).exists():
                stale.unlink(missing_ok=True)
    except OSError:
        pass


def sessions_from_scales(scales, scale):
    if not scales:
        return pd.DataFrame()
    return session_prices(scales[scale if scale in scales else next(iter(scales))])


def _slim(scales):
    '''交易抽屜只需要第一個週期的 OHLC 與商品名稱'''
    if not scales:
        return None
    frame = scales[next(iter(scales))]
    keep = [c for c in frame.columns if str(c).lower() in ('time', 'open', 'high', 'low', 'close', 'name')]
    frame = frame[keep].copy()
    if 'Time' not in frame or not pd.api.types.is_datetime64_any_dtype(frame.Time) or not frame.Time.is_monotonic_increasing:
        frame = bt_data.normalize_bars(frame)
    return frame


def _drawer_scales(payload, mode):
    return payload.get('KBars_' + mode) or next((payload[key] for key in ('KBars_short', 'KBars_long') if payload.get(key)), None)


def _load_bars(identity, mode, scale=None, sessions=False):
    '''讀一次 K 棒檔，同時備妥日夜盤收價 (寫入磁碟快取) 與抽屜用的精簡 K 棒；讀完即釋放'''
    payload = _read_payload(identity)
    try:
        result = None
        if sessions:
            result = sessions_from_scales(payload.get('KBars_' + mode, {}), scale)
            _write_session_cache(identity, mode, scale, result)
        _bars['key'], _bars['frame'] = None, None
        _bars['frame'] = _slim(_drawer_scales(payload, mode))
        _bars['key'] = (identity, mode)
        return result
    finally:
        del payload


def market_sessions(identity, mode, scale):
    key = (tuple(identity), mode, scale)
    with _lock:
        if key in _sessions:
            _sessions.move_to_end(key)
            return _sessions[key]
        sessions = _read_session_cache(identity, mode, scale)
        if sessions is None:
            sessions = _load_bars(identity, mode, scale, sessions=True)
        sessions.attrs['file_identity'] = tuple(identity)
        _sessions[key] = sessions
        while len(_sessions) > 8:
            _sessions.popitem(last=False)
        return sessions


def load_sessions(bench, data):
    scale = ((data.get('metadata') or {}).get('positions') or {}).get('primary_scale')
    path = _bars_path(bench, data)
    if path is not None:
        return market_sessions(file_identity(path), data['mode'], scale)
    return sessions_from_scales(data.get('KBars_' + data['mode'], {}), scale)


def product_records(data, name, market):
    records = data['Records']
    if 'name' in records and name:
        return records.loc[records.name.astype(str).eq(name)]
    if len(market.name.unique()) == 1:
        return records
    return records.iloc[:0]


# ------------------------------------------------------------------ 持倉與權益
FIELDS = {'open_Time', 'close_Time', 'qty'}
EQUITY_FIELDS = FIELDS | {'entry_price', 'exit_price', 'profit'}


def _costs(values):
    values = {**COST_DEFAULTS, **{k: v for k, v in (values or {}).items() if v is not None}}
    capital = max(1., float(values['capital']))
    return dict(point_value=max(.01, float(values['point_value'])), fee=max(0., float(values['fee'])),
                tax_rate=min(100., max(0., float(values['tax']))) / 100, slippage=max(0., float(values['slippage'])),
                capital=capital)


def _qty_rows(rows):
    return {'date': _seconds(rows.date), 'end_qty': _numbers(rows.end_qty), 'peak_qty': _numbers(rows.peak_qty),
            'min_qty': _numbers(rows.min_qty)}


def _exposure_frames(bench, data, name, scope, costs):
    '''回傳 (market, selected, daily, sessions, active, equity)；與 add_exposure_panels 相同的步驟'''
    market = load_sessions(bench, data)
    if market.empty:
        return market, None, None, None, None, None
    position = (data.get('metadata') or {}).get('positions') or {}
    selected = product_records(data, name, market)
    if not selected.empty and not FIELDS.issubset(selected):
        return market, selected, None, None, None, None
    market_key = market.attrs.get('file_identity')
    daily, sessions = bench._cached((data['created_at'], 'extras-daily-exposure', market_key, name),
                                    lambda: daily_exposure(market, selected, position, name))
    if daily.empty:
        return market, selected, daily, sessions, daily, None
    active = daily if scope == '整日' else sessions.loc[sessions.session.eq(scope)]
    equity = None
    incomplete = position.get('open_at_end', False)
    if not active.empty and not incomplete and (selected.empty or EQUITY_FIELDS.issubset(selected)):
        equity = bench._cached((data['created_at'], 'extras-equity', market_key, name, scope, tuple(costs.values())),
                               lambda: equity_at_marks(active, selected, **costs))
    return market, selected, daily, sessions, active, equity


def exposure(bench, mode, product='', scope='整日', costs=None, compare=False):
    data, baseline = bench.selected_result(mode)
    if data is None:
        return {'none': True}
    scope = scope if scope in SCOPES else '整日'
    costs = _costs(costs)
    out = {'none': False, 'messages': [], 'names': [], 'name': None, 'scope': scope, 'notes': EXPOSURE_HELP,
           'panels': False, 'rows': None, 'benchmark': None, 'totals': None, 'csv_help': '匯出逐日持倉資料。'}
    try:
        market = load_sessions(bench, data)
    except (OSError, ValueError, TypeError, pickle.UnpicklingError) as error:
        out['messages'].append(['warning', f'無法讀取持倉用 KBar：{error}'])
        return out
    if market.empty:
        out['messages'].append(['info', '此紀錄缺少可辨識日夜盤的 KBar，無法計算完整的逐日持倉與權益。'])
        return out
    names = [str(n) for n in market.name.unique()]
    name = product if product in names else names[0]
    position = (data.get('metadata') or {}).get('positions') or {}
    cap = (position.get('max_qty') or {}).get(name)
    notes = [EXPOSURE_HELP]
    if cap is None:
        notes.append('此紀錄未保存商品口數上限。')
    if market.attrs.get('unassigned_night_bars'):
        notes.append('資料尾端缺少下一個日盤，無法確定歸屬的夜盤未列入統計。')
    out.update(names=names, name=name, notes='\n\n'.join(notes), cap=cap)
    _, selected, daily, sessions, active, equity = _exposure_frames(bench, data, name, scope, costs)
    if daily is None:
        out['messages'].append(['warning', '此紀錄缺少進出場時間或成交口數。'])
        return out
    if not data.get('history_available', True) or daily.empty:
        return out
    if active.empty:
        out['messages'].append(['caption', '此商品在所選時段沒有 KBar。'])
    if position.get('open_at_end'):
        out['messages'].append(['warning', '回測結束仍有未平倉部位。持倉依實際事件顯示，此紀錄缺少完整配對資料，無法可靠估算權益。'])
    out['panels'] = True
    out['total_days'] = int(len(daily))
    out['totals'] = _session_totals(bench, data, market, selected, sessions, position, name, costs)
    out['rows'] = {**_qty_rows(active), 'entries_qty': _numbers(active.entries_qty), 'exits_qty': _numbers(active.exits_qty)}
    if equity is not None:
        out['rows'].update(mark=_numbers(equity.mark, 2), cost=_numbers(equity.cost, 2), unrealized=_numbers(equity.unrealized, 2),
                           equity=_numbers(equity.equity, 2), gross=_numbers(equity.equity + equity.cost, 2),
                           realized=_numbers(costs['capital'] + equity.net_realized, 2),
                           drawdown_pct=_numbers(equity.drawdown_pct, 4))
        out['csv_help'] = (f'逐日資料。所選時段最後一次估值的累計成本為 {equity.cost.iloc[-1]:,.2f}，'
                           f'依收盤估值的權益回撤最深為 {equity.drawdown_pct.min():,.2f}%（資金 %）。'
                           '此欄以每日收盤價計價、使用此頁設定的成本與時段，供檢查持倉用；正式的權益 MDD 以績效列為準（逐根 K 棒、含盤中最差價）。')
    if compare and baseline is not None:
        try:
            out['benchmark'] = _benchmark(bench, baseline, name, scope, costs)
        except (OSError, TypeError, ValueError, pickle.UnpicklingError):
            out['messages'].append(['caption', 'Benchmark 的 KBar 無法讀取，仍可查看目前紀錄。'])
    return out


def _session_totals(bench, data, market, selected, sessions, position, name, costs):
    totals = sessions.groupby('session').agg(
        場次=('date', 'size'), 進場口數=('entries_qty', 'sum'), 出場口數=('exits_qty', 'sum'),
        最高持倉=('peak_qty', 'max'), 平均收盤持倉=('end_qty', 'mean'))
    if not selected.empty and {'profit', 'close_Time'}.issubset(selected):
        exits = label_sessions(selected.close_Time, market.date.unique()).assign(profit=selected.profit.to_numpy())
        exits = exits.dropna(subset=['date']).groupby('session').profit
        totals['平倉損益（原始單位）'] = exits.sum()
        totals['獲利明細比例（%）'] = exits.apply(lambda values: 100 * values.gt(0).mean())
    if not position.get('open_at_end') and (selected.empty or EQUITY_FIELDS.issubset(selected)):
        market_key = market.attrs.get('file_identity')
        session_equity = bench._cached((data['created_at'], 'extras-session-equity', market_key, name, tuple(costs.values())),
                                       lambda: equity_at_marks(sessions, selected, **costs))
        changes = session_equity.equity.diff()
        changes.iloc[0] = session_equity.equity.iloc[0] - costs['capital']
        totals['權益變動（扣成本）'] = changes.groupby(sessions.session.to_numpy()).sum(min_count=1)
    frame = totals.reset_index(names='時段')
    return {'columns': [str(c) for c in frame.columns], 'rows': [[_cell(v) for v in row] for row in frame.itertuples(index=False)]}


def _benchmark(bench, baseline, name, scope, costs):
    market = load_sessions(bench, baseline)
    if market.empty or name not in market.name.unique():
        return None
    other = (baseline.get('metadata') or {}).get('positions') or {}
    records = product_records(baseline, name, market)
    if not records.empty and not FIELDS.issubset(records):
        return None
    market_key = market.attrs.get('file_identity')
    day, night = bench._cached((baseline['created_at'], 'extras-daily-exposure', market_key, name),
                               lambda: daily_exposure(market, records, other, name))
    reference = day if scope == '整日' else night.loc[night.session.eq(scope)]
    if reference.empty:
        return None
    out = {'rows': _qty_rows(reference), 'cap': (other.get('max_qty') or {}).get(name), 'equity': None}
    incomplete = other.get('open_at_end', False)
    if not incomplete and (records.empty or EQUITY_FIELDS.issubset(records)):
        result = bench._cached((baseline['created_at'], 'extras-equity', market_key, name, scope, tuple(costs.values())),
                               lambda: equity_at_marks(reference, records, **costs))
        out['equity'] = {'equity': _numbers(result.equity, 2), 'gross': _numbers(result.equity + result.cost, 2),
                         'realized': _numbers(costs['capital'] + result.net_realized, 2)}
    return out


def exposure_csv(bench, mode, product='', scope='整日', costs=None):
    data, _ = bench.selected_result(mode)
    if data is None:
        raise ValueError('尚無回測紀錄')
    costs = _costs(costs)
    market = load_sessions(bench, data)
    if market.empty:
        raise ValueError('此紀錄缺少可辨識日夜盤的 KBar')
    names = [str(n) for n in market.name.unique()]
    name = product if product in names else names[0]
    _, _, daily, _, active, equity = _exposure_frames(bench, data, name, scope if scope in SCOPES else '整日', costs)
    if daily is None or daily.empty:
        raise ValueError('此紀錄沒有持倉資料')
    rows = active[['date', 'end_qty', 'peak_qty', 'entries_qty', 'exits_qty']].copy()
    if equity is not None:
        rows = rows.assign(收價=equity.mark.to_numpy(), 累計成本=equity.cost.to_numpy(), 未實現損益=equity.unrealized.to_numpy(),
                           淨權益=equity.equity.to_numpy(), 權益回撤_pct=equity.drawdown_pct.to_numpy())
    return rows.to_csv(index=False).encode('utf-8-sig')


# ------------------------------------------------------------------ 本次策略版本
def strategy_version(bench, mode):
    data, baseline = bench.selected_result(mode)
    if data is None:
        return {'none': True}
    metadata = data.get('metadata') or {}
    version = metadata.get('strategy_version') or {}
    if not version:
        return {'none': False, 'available': False}
    positions = metadata.get('positions') or {}
    period = metadata.get('effective_period') or {}
    info = {'資料模式': data['mode'], '模擬週期': positions.get('primary_scale'), '初始化期間': period,
            '資料目錄': (metadata.get('engine_settings') or {}).get('data_path'),
            '策略參數': positions.get('parameters', {}), '商品口數上限': positions.get('max_qty', {})}
    reference = ((baseline or {}).get('metadata') or {}).get('strategy_version') or {}
    diff = None
    if reference.get('source'):
        diff = ''.join(unified_diff(reference['source'].splitlines(keepends=True),
                                    version['source'].splitlines(keepends=True),
                                    fromfile='Benchmark', tofile='目前紀錄'))
    classes = version.get('classes') or {}
    return {'none': False, 'available': True, 'run': data['created_at'], 'sha256': version['sha256'],
            'data_version': Path(data['bars_file']).stem if data.get('bars_file') else '未知',
            'info': json.loads(json.dumps(info, ensure_ascii=False, default=str)),
            'has_reference': bool(reference.get('source')), 'diff': diff,
            'filename': f"strategy-{version['sha256'][:12]}.py",
            'classes': {k: v for k, v in classes.items()} if set(classes) == set(STRATEGY_CLASSES) else None}


def strategy_source(bench, mode):
    data, _ = bench.selected_result(mode)
    version = ((data or {}).get('metadata') or {}).get('strategy_version') or {}
    if not version.get('source'):
        raise ValueError('這筆回測未保存策略來源')
    return version['source'], f"strategy-{version['sha256'][:12]}.py"


# ------------------------------------------------------------------ 執行紀錄與分段耗時
PROFILE_NAMES = {'workspace_setup': '工作區初始化', 'data_and_features': '載入資料／準備特徵',
                 'feature_cache_save': '本機特徵快取儲存',
                 'trade_loop': '策略逐棒模擬', 'result_processing': '結果整理與 Summary',
                 'simulation_and_summary': '策略模擬與 Summary', 'snapshot_save': '快照儲存',
                 'worker_total': '回測程序合計', 'request_total': '回測請求合計（含程序啟動）'}


def _last_run_path(snapshot):
    '''上次回測的執行紀錄與分段耗時存在快照旁邊 (例如 latest_last_run.json)，網站重開後仍可顯示'''
    snapshot = Path(snapshot)
    return snapshot.with_name(snapshot.stem + '_last_run.json')


_saved_runs = {}   # 快照 → 已寫入檔案的回測 id


def diagnostics(bench):
    _, snapshot = bench.paths()
    _, _, outcome = bench.queue.view(snapshot)
    key = str(snapshot)
    out = {'log': None, 'profile': None}
    if not outcome:
        try:
            saved = json.loads(_last_run_path(snapshot).read_text(encoding='utf-8'))
            return {**out, **{k: saved.get(k) for k in ('log', 'error', 'profile')}}
        except (OSError, ValueError):
            return out
    out['log'] = outcome.get('log') or ''
    out['error'] = outcome.get('error') or None  # 回測失敗：網頁把執行紀錄標成紅色並展開
    if outcome.get('profile'):
        _profiles[key] = outcome['profile']
    profile = _profiles.get(key)
    if profile:
        timings = dict(profile.get('timings') or {})
        if 'trade_loop' in timings:
            timings.pop('simulation_and_summary', None)
            timings = {k: timings[k] for k in PROFILE_NAMES if k in timings}
        metrics = profile.get('progress_metrics')
        out['profile'] = {'reused_features': bool(profile.get('reused_features')),
                          'timings': [[PROFILE_NAMES.get(k, k), round(float(v), 3)] for k, v in timings.items()],
                          'progress': ({'events': int(metrics['events']), 'report_seconds': float(metrics['report_seconds'])}
                                       if metrics else None)}
    if _saved_runs.get(key) != outcome.get('id'):
        try:
            path = _last_run_path(snapshot)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps({'id': outcome.get('id'), **out}, ensure_ascii=False), encoding='utf-8')
            temporary.replace(path)
            _saved_runs[key] = outcome.get('id')
        except OSError:
            pass
    return out


# ------------------------------------------------------------------ 統計：列動作與交易抽屜
def period_filter(year, month):
    if not year:
        return [], '全部年度'
    start = pd.Timestamp(year=year, month=month or 1, day=1)
    stop = start + (pd.DateOffset(months=1) if month else pd.DateOffset(years=1)) - pd.Timedelta(days=1)
    label = f'{year}/{month:02d}' if month else str(year)
    return [dict(field='close_Time', op='介於', value=str(start.date()), upper=str(stop.date()))], label


def statistics_meta(bench, mode, year=0, month=0):
    data, _ = bench.selected_result(mode)
    if data is None:
        return {'none': True}
    records = data.get('Records')
    dates, label = period_filter(year, month)
    return {'none': False, 'run': data['created_at'], 'mode': data['mode'],
            'has_trade_type': isinstance(records, pd.DataFrame) and 'trade_type' in records,
            'reason_kinds': list(REASON_CLASS), 'dates': dates, 'label': label}


def drawer_records(records, column, reason, year=0, month=0):
    frame = records.reset_index(drop=True)
    frame.insert(0, '交易編號', range(len(frame)))
    if column in frame and reason:
        frame = frame.loc[frame[column].astype(str) == reason]
    if year and 'close_Time' in frame:
        closed = pd.to_datetime(frame.close_Time, errors='coerce')
        mask = closed.dt.year == year
        if month:
            mask &= closed.dt.month == month
        frame = frame.loc[mask]
    return frame


def _format_summary(value):
    return service.fmt_value(value)


def _summary(frame):
    profit = pd.to_numeric(frame.get('profit', pd.Series(dtype=float)), errors='coerce')
    count = int(profit.notna().sum())
    rows = [('筆數', f'{len(frame):,}'), ('總損益', _format_summary(profit.sum()) if count else '—'),
            ('勝率', f'{(profit > 0).mean() * 100:.1f}%' if count else '—'),
            ('平均損益', _format_summary(round(profit.mean(), 1)) if count else '—')]
    if {'open_Time', 'close_Time'}.issubset(frame.columns) and len(frame):
        minutes = (pd.to_datetime(frame.close_Time, errors='coerce') - pd.to_datetime(frame.open_Time, errors='coerce')).dt.total_seconds() / 60
        if minutes.notna().any():
            rows.append(('持倉中位數', f'{minutes.median():,.0f} 分'))
    return rows


def _records(bench, mode):
    data, _ = bench.selected_result(mode)
    if data is None:
        raise ValueError('尚無回測紀錄')
    records = data.get('Records')
    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame()
    return data, records


def drawer(bench, mode, column, reason, year=0, month=0, limit=2000):
    data, records = _records(bench, mode)
    trades = drawer_records(records, column, reason, year, month)
    out = {'run': data['created_at'], 'mode': data['mode'], 'total': int(len(trades)), 'summary': _summary(trades),
           'rows': [], 'columns': [], 'cumulative': None, 'bars': bool(data.get('bars_file'))}
    if trades.empty:
        return out
    if 'profit' in trades and 'close_Time' in trades:
        ordered = trades.assign(_closed=pd.to_datetime(trades.close_Time, errors='coerce')).dropna(subset=['_closed']).sort_values('_closed')
        if not ordered.empty:
            out['cumulative'] = [[t, v] for t, v in zip(_seconds(ordered._closed),
                                                        _numbers(pd.to_numeric(ordered.profit, errors='coerce').cumsum(), 2))]
    columns = [c for c in ('交易編號', 'open_Time', 'close_Time', 'profit', 'trade_type') if c in trades]
    head = trades[columns].head(limit)
    out['columns'] = columns
    out['rows'] = [[_cell(v) for v in row] for row in head.itertuples(index=False)]
    return out


def drawer_csv(bench, mode, column, reason, year=0, month=0):
    _, records = _records(bench, mode)
    trades = drawer_records(records, column, reason, year, month)
    return trades.drop(columns='交易編號').to_csv(index=False).encode('utf-8-sig')


def _drawer_frame(bench, data):
    path = _bars_path(bench, data)
    if path is None:
        return None, '此紀錄沒有保存 KBar。'
    try:
        identity = file_identity(path)
    except FileNotFoundError:
        return None, '這批 KBar 仍在準備中。'
    key = (identity, data.get('mode', 'short'))
    with _lock:
        if _bars['key'] != key:
            _load_bars(identity, key[1])
        frame = _bars['frame']
    if frame is None:
        return None, '快照沒有 KBar 資料。'
    return frame, None


def drawer_trade(bench, mode, trade_id, column, reason, year=0, month=0):
    data, records = _records(bench, mode)
    trades = drawer_records(records, column, reason, year, month)
    picked = trades.loc[trades['交易編號'] == trade_id]
    if picked.empty:
        raise ValueError('找不到這筆交易')
    trade = picked.iloc[0].to_dict()
    out = {'id': int(trade_id), 'open': _cell(pd.Timestamp(trade['open_Time'])) if pd.notna(trade.get('open_Time')) else None,
           'close': _cell(pd.Timestamp(trade['close_Time'])) if pd.notna(trade.get('close_Time')) else None,
           'bars': None, 'marks': [], 'note': None}
    frame, note = _drawer_frame(bench, data)
    if frame is None:
        out['note'] = note
        return out
    window = bt_data.trade_window(frame, pd.DataFrame([trade]), context=120)
    if 'name' in window and 'name' in trade and pd.notna(trade.get('name')):
        window = window.loc[window.name == trade['name']]
    window = bt_data.normalize_bars(window) if not window.empty else window
    if window.empty or not {'open', 'high', 'low', 'close'}.issubset(window.columns):
        out['note'] = '找不到這筆交易期間的 KBar。'
        return out
    t = _seconds(window.Time)
    out['bars'] = [[a, float(o), float(h), float(lo), float(c)] for a, o, h, lo, c in
                   zip(t, window.open, window.high, window.low, window.close) if a is not None]
    for label, time_key, price_key in (('進場', 'open_Time', 'entry_price'), ('出場', 'close_Time', 'exit_price')):
        if time_key in trade and price_key in trade and pd.notna(trade[price_key]) and pd.notna(trade.get(time_key)):
            out['marks'].append({'label': label, 'time': _seconds([trade[time_key]])[0], 'price': float(trade[price_key])})
    return out


def _release_extras():
    with _lock:
        _sessions.clear()
        _bars['key'], _bars['frame'] = None, None


from .settings import register_cache_release  # noqa: E402
register_cache_release(_release_extras)
