'''③ 回測結果分析：交易明細、走勢與進出場、特徵關聯、持倉拆解、出場分析

交易明細、欄位篩選、K 棒走勢、特徵關聯與持倉拆解的計算，不載入 Streamlit。
K 棒檔 (約 1.3GB) 依檔案識別只讀一次並留在這個模組；換檔時先放掉舊的再讀新的，記憶體裡只有一份。
網頁只拿得到需要的部分：圖表視窗內的 K 棒 (超過上限就彙整)、所選指標與表格前幾列。
'''
import gc
import hashlib
import json
import math
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from . import service  # noqa: F401  把回測平台的模組資料夾放上 sys.path

from data import normalize_bars, trade_window, indicator_snapshot  # noqa: E402
from filters import apply_filters, field_kind, operators, NULL_OPS  # noqa: E402

NULLISH = (*NULL_OPS, '為空字串', '非空字串')
VIEWS = ('走勢與進出場', '特徵關聯', '持倉拆解', '出場分析', '加碼分析')
SMA_DEFAULTS = (120, 360, 7200)
SMA_COLORS = ('#d49338', '#4a91df', '#ad70dc')
SMA_FIELDS = tuple(f'__studio_price_sma_{slot}' for slot in range(1, 4))
TRADE_COLORS = ['#2563eb', '#a855f7', '#059669', '#ea580c', '#db2777', '#0891b2']
TARGETS = {'每口損益': 'profit', '交易報酬率（％）': 'return', '獲利／虧損': 'win', '指定出場條件': 'exit'}
PERIODS = ['近1個月', '近3個月', '近6個月', '近12個月', '全部期間']
CUSTOM = '自行輸入…'


# ------------------------------------------------------------------ 小工具
class Lru:
    def __init__(self, limit):
        self.limit, self.items, self.lock = limit, OrderedDict(), threading.Lock()

    def get(self, key, build):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = build()
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.limit:
                self.items.popitem(last=False)
        return value

    def clear(self):
        with self.lock:
            self.items.clear()


_cache = Lru(48)        # 與 K 棒無關的結果 (篩選、排名、持倉)
_windows = Lru(4)       # 圖表視窗 (含 K 棒，數量要少)
_frames = Lru(3)        # 套用 K 棒條件後的資料 (多數是原資料的切片)
_features = Lru(1)      # 特徵關聯的 FeatureBars 索引
_csv = Lru(1)           # 「產生完整區間 CSV」
_bars_lock = threading.Lock()
_bars = {'identity': None}   # 目前衍生快取對應的 K 棒檔；K 棒本身放在 ① research 的快取


def cell(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime('%Y-%m-%d %H:%M:%S')
    if isinstance(value, pd.Timedelta):
        return str(value)
    if hasattr(value, 'item'):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (int, str, bool)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def table(frame):
    '''DataFrame → {columns, rows}；日期時間與 Streamlit 版表格相同 (astype(str))，無限大顯示 ∞'''
    if frame is None or not isinstance(frame, pd.DataFrame):
        return {'columns': [], 'rows': []}
    frame = frame.copy()
    for column in frame:
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            frame[column] = frame[column].astype(str).replace('NaT', None)
        elif pd.api.types.is_float_dtype(frame[column]) and np.isinf(frame[column].to_numpy(dtype=float, na_value=np.nan)).any():
            frame[column] = frame[column].replace({float('inf'): '∞', float('-inf'): '−∞'})
    return {'columns': [str(c) for c in frame.columns],
            'rows': [[cell(v) for v in row] for row in frame.itertuples(index=False, name=None)]}


def values(series, digits=6):
    array = pd.to_numeric(pd.Series(series), errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    out = np.round(array, digits).astype(object)
    out[~np.isfinite(array)] = None
    return out.tolist()


def seconds(times):
    '''台北時間的 naive 時間直接當 UTC 秒 (與網站其他圖表相同)'''
    times = pd.DatetimeIndex(pd.to_datetime(pd.Series(times), errors='coerce'))
    if times.tz is not None:
        times = times.tz_convert('Asia/Taipei').tz_localize(None)
    stamps = (times - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
    return [None if pd.isna(v) else int(v) for v in stamps]


def pick(value, options, fallback=None):
    if value in options:
        return value
    if fallback in options:
        return fallback
    return options[0] if options else None


def number(value, default, low=None, high=None, kind=float):
    try:
        value = kind(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError
    except (TypeError, ValueError):
        value = default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return kind(value)


# ------------------------------------------------------------------ 回測紀錄
class Context:
    '''這次要顯示的回測結果 (工作區選取的紀錄，或策略驗證的一次試驗)'''

    def __init__(self, data, key, trial=None):
        self.data, self.key, self.trial = data, key, trial
        self.trial_missing = False
        self.mode = data.get('mode') or 'short'
        records = data.get('Records')
        records = records.reset_index(drop=True) if isinstance(records, pd.DataFrame) else pd.DataFrame()
        self.raw = records
        numbered = records.copy()
        numbered.insert(0, '交易編號', range(len(records)))
        self.records = numbered


_contexts = Lru(4)


def context(body):
    from .service import workbench
    trial = body.get('trial')
    if isinstance(trial, dict) and trial:
        data = None
        try:
            from .validation import trial_result
            data = trial_result(trial)
        except ImportError:
            data = None
        if data:
            key = ('trial', str(data.get('created_at')), str(trial.get('experiment')))
            return _contexts.get(key, lambda: Context(data, key, trial))
        # 試驗結果已不存在 (實驗重跑或換了配置)：改顯示原本選取的紀錄並提示
        ctx = context({**body, 'trial': None})
        if ctx is not None:
            ctx.trial_missing = True
        return ctx
    bench = workbench()
    mode = body.get('mode') if body.get('mode') in ('short', 'long') else bench.mode()
    data, _ = bench.selected_result(mode)
    if data is None:
        return None
    key = ('record', bench.snapshot_version(), data['created_at'], mode)
    return _contexts.get(key, lambda: Context(data, key))


def empty_message(body):
    from .service import workbench
    bench = workbench()
    mode = body.get('mode') if body.get('mode') in ('short', 'long') else bench.mode()
    header = bench.header()
    return f'{mode} 尚無回測紀錄，請切換模式或執行回測。' if header else '尚無回測快照。請在「策略編輯 & 測試」執行回測，或重新讀取已匯出的快照。'


def record(body):
    ctx = context(body)
    if ctx is None:
        return {'none': True, 'message': empty_message(body)}
    data = ctx.data
    frame = ctx.records
    kinds = {str(c): field_kind(frame[c]) for c in frame}
    trial_missing, ctx.trial_missing = ctx.trial_missing, False
    return {'none': False, 'created_at': data['created_at'], 'mode': ctx.mode, 'trial': bool(ctx.trial),
            'trial_label': str(data.get('_validation_trial') or '') if ctx.trial else '', 'trial_missing': trial_missing,
            'history_available': bool(data.get('history_available', True)), **table(frame), 'kinds': kinds,
            'selection': [] if ctx.trial else load_selection(ctx)}


# ------------------------------------------------------------------ 勾選的交易
def selection_scopes(ctx):
    '''與 Streamlit 版相同的偏好設定鍵 'trade-selection:'+sha256(工作區\0快照\0created_at)；① 欄位研究也讀這個'''
    from .service import workbench, bt_prefs
    workspace, snapshot = workbench().paths()
    raw = bt_prefs.load_source_paths().get('workspace_path') or str(workspace)
    tail = '\0'+str(Path(snapshot).resolve())+'\0'+str(ctx.data['created_at'])
    return ['trade-selection:'+hashlib.sha256((candidate+tail).encode()).hexdigest()
            for candidate in dict.fromkeys([str(raw), str(workspace)])]


def load_selection(ctx):
    from .service import bt_prefs
    total = len(ctx.records)
    for scope in selection_scopes(ctx):
        saved = bt_prefs.load_filter_preferences(scope).get('rows', [])
        if isinstance(saved, list) and saved:
            ids = list(dict.fromkeys(v for v in saved if type(v) is int and 0 <= v < total))
            if ids:
                return ids
    return []


def save_selection(body):
    '''寫回 {'rows': [交易編號…]}；策略驗證試驗不保存 (與 Streamlit 版相同)'''
    from .service import bt_prefs
    ctx = context({**body, 'trial': None})
    if ctx is None or str(ctx.data['created_at']) != str(body.get('created_at')):
        return {'saved': False}
    total = len(ctx.records)
    ids = list(dict.fromkeys(int(v) for v in body.get('ids') or []
                             if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= int(v) < total))
    scopes = selection_scopes(ctx)
    bt_prefs.save_filter_preferences(scopes[0], {'rows': ids})
    for scope in scopes[1:]:   # 另一種工作區寫法若留有舊的勾選，一併清掉以免 ① 讀到過期的
        if bt_prefs.load_filter_preferences(scope).get('rows'):
            bt_prefs.save_filter_preferences(scope, {'rows': ids})
    return {'saved': True, 'ids': ids}


# ------------------------------------------------------------------ 欄位條件篩選
def field_meta(frame):
    meta = {}
    for column in frame.columns:
        series = frame[column]
        kind = field_kind(series)
        entry = {'kind': kind, 'ops': list(operators(kind))}
        if kind == 'str' or isinstance(series.dtype, pd.CategoricalDtype):
            entry['categorical'] = True
            entry['categories'] = sorted({str(value) for value in series.dropna().unique()})[:200]
        meta[str(column)] = entry
    return meta


def builder(frame, model, meta_key=None):
    '''與 render_filters 相同的條件規則；回傳整理過的條件列 (給畫面) 與篩選結果'''
    model = model if isinstance(model, dict) else {}
    rows = [dict(row) for row in (model.get('rows') or [])[:20] if isinstance(row, dict)]
    match = model.get('match') if model.get('match') in ('AND', 'OR') else 'AND'
    if not rows:
        rows = [{'id': uuid.uuid4().hex}]
    meta = _cache.get(('meta', meta_key), lambda: field_meta(frame)) if meta_key else field_meta(frame)
    fields = [str(c) for c in frame.columns]
    shown, conditions, applied = [], [], []
    result = {'rows': shown, 'match': match, 'fields': fields, 'meta': meta, 'applied': applied,
              'conditions': conditions, 'caption': '', 'error': '', 'warning': '', 'active': False}
    for row in rows:
        row.setdefault('id', uuid.uuid4().hex)
        if not fields:
            result.update(frame=frame, token='all')
            return result
        field = row.get('field')
        if field not in meta:
            if field:
                result['warning'] = f'欄位 {field} 不存在於目前資料，請重新選擇。'
                shown.append({'id': row['id'], 'field': field, 'missing': True})
                result.update(frame=frame.iloc[:0], token='missing-field', error_row=row['id'], error_attr='field')
                return result
            field = fields[0]
        info = meta[field]
        kind, ops = info['kind'], info['ops']
        op = row.get('op') if row.get('op') in ops else ops[0]
        item = {'id': row['id'], 'field': field, 'op': op, 'kind': kind,
                'value': '' if row.get('value') is None else str(row.get('value')),
                'upper': '' if row.get('upper') is None else str(row.get('upper'))}
        condition = {'field': field, 'op': op}
        if op == '介於':
            condition.update(value=item['value'], upper=item['upper'])
        elif op not in NULLISH:
            categories = None
            if kind == 'bool':
                categories = ['true', 'false']
            elif info.get('categorical') and op in ('等於', '不等於'):
                categories = info.get('categories', [])
            if categories is not None:
                current = item['value']
                choices = list(dict.fromkeys(['', *categories, *([current] if current else []), CUSTOM]))
                default = row.get('choice', current)
                choice = default if default in choices else ''
                item.update(choices=choices, choice=choice)
                if choice != CUSTOM:
                    item['value'] = choice
                else:
                    item['custom'] = True
            condition['value'] = item['value']
        shown.append(item)
        value = str(condition.get('value', ''))
        if op not in NULLISH and (not (value if kind == 'str' else value.strip())
                                  or op == '介於' and not str(condition.get('upper', '')).strip()):
            continue
        conditions.append(condition)
        text = value if op != '介於' else f"{value} ~ {condition.get('upper', '')}"
        applied.append({'id': row['id'], 'text': ' '.join(part for part in (field, op, text[:40]) if part)})
    result['active'] = any(row.get('value') or row.get('choice') or row.get('op') in NULLISH for row in rows)
    if not conditions:
        result.update(frame=frame, token='all')
        return result
    token = hashlib.sha256(json.dumps([match, conditions], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    try:
        filtered = apply_filters(frame, conditions, match)
    except ValueError as error:
        result.update(frame=frame.iloc[:0], token=token, error=str(error), **error_target(frame, conditions, applied))
        return result
    result.update(frame=filtered, token=token,
                  caption=f'條件篩選：{len(filtered):,} / {len(frame):,} 筆 · {len(conditions)} 個條件 · {match}')
    return result


def error_target(frame, conditions, applied):
    '''找出出錯的條件列與欄位 (value 或 upper)，讓畫面跳到該欄位'''
    from filters import condition_mask
    for condition, item in zip(conditions, applied):
        try:
            condition_mask(frame[condition['field']], condition)
        except (TypeError, ValueError, KeyError) as error:
            attr = 'value'
            if condition.get('op') == '介於' and '下限不可大於上限' not in str(error):
                try:
                    condition_mask(frame[condition['field']], {**condition, 'op': '大於等於'})
                    attr = 'upper'
                except (TypeError, ValueError, KeyError):
                    pass
            return {'error_row': item['id'], 'error_attr': attr}
    return {}


def public(result):
    return {key: value for key, value in result.items() if key not in ('frame', 'conditions')}


def filtered_trades(ctx, profit, model):
    '''交易篩選 (全部／獲利／虧損) 再套用欄位條件；回傳 (結果, 條件規格)'''
    profit = profit if profit in ('全部', '獲利', '虧損') else '全部'
    model = model if isinstance(model, dict) else {}
    signature = json.dumps([profit, model.get('rows'), model.get('match')], ensure_ascii=False, sort_keys=True, default=str)

    def build():
        frame = ctx.records
        if profit != '全部' and 'profit' in frame:
            frame = frame.loc[frame.profit > 0] if profit == '獲利' else frame.loc[frame.profit < 0]
        return builder(frame, model, meta_key=ctx.key + ('trades', profit))
    return _cache.get(ctx.key + ('filtered', signature), build)


def trade_filter(body):
    ctx = context(body)
    if ctx is None:
        return {'none': True, 'message': empty_message(body)}
    result = filtered_trades(ctx, body.get('profit'), body.get('model'))
    return {**public(result), 'ids': result['frame']['交易編號'].astype(int).tolist(), 'total': len(ctx.records)}


def selected_trades(ctx, body, filtered=None):
    '''勾選的交易只算目前篩選結果內的 (與 Streamlit 版相同)'''
    ids = [int(v) for v in body.get('ids') or [] if isinstance(v, (int, float)) and not isinstance(v, bool)]
    frame = filtered if filtered is not None else ctx.records
    picked = frame.loc[frame['交易編號'].isin(ids)]
    return picked if not picked.empty else None


# ------------------------------------------------------------------ K 棒檔
def market(ctx):
    '''{KBars_short, KBars_long} 與檔案識別；策略驗證試驗的 K 棒在結果本身'''
    data = ctx.data
    inline = {key: data[key] for key in ('KBars_short', 'KBars_long') if data.get(key)}
    if inline:
        return inline, data.get('_bars_identity') or ctx.key
    if not data.get('bars_file'):
        return {}, None
    from .service import workbench
    from .research import research
    _, snapshot = workbench().paths()
    path = Path(snapshot).parent / data['bars_file']
    stat = path.stat()                                       # FileNotFoundError：還在寫入
    identity = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _bars_lock:
        if _bars['identity'] != identity:
            # 換檔：先放掉這裡衍生的快取 (可能是舊 K 棒的切片)，再由 ① 的載入器讀新的
            _bars['identity'] = None
            for cache in (_windows, _frames, _features, _csv):
                cache.clear()
            gc.collect()
    # 與 ① 欄位研究共用同一份 K 棒 (research._bars_payload 依 path+mtime+size 只讀一次)，記憶體裡只有一份
    identity, payload = research()._bars_payload(path)
    with _bars_lock:
        _bars['identity'] = identity
    return {key: payload[key] for key in ('KBars_short', 'KBars_long') if payload.get(key)}, identity


def price_smas(source, visible, periods):
    '''價格 SMA：用原始 K 棒計算，再取圖表視窗內的值'''
    close = next((column for column in source if str(column).lower() == 'close'), None)
    if close is None:
        return visible
    positions = source.index.get_indexer(visible.index)
    end = int(positions[-1])+1
    lookback = max((period for period in periods if period <= end), default=1)
    start = max(0, int(positions[0])-lookback+1)
    close = source[close].iloc[start:end]
    return visible.assign(**{
        field: close.rolling(period).mean().to_numpy()[positions-start] if period <= len(close) else float('nan')
        for field, period in zip(SMA_FIELDS, periods)})


def overview_bars(frame, indicators=(), limit=5000, sma_periods=(), sma_source=None):
    '''views.overview_bars：涵蓋整段期間，太多時才彙整 OHLCV'''
    columns = [c for c in frame if str(c).lower() in ['time', 'open', 'high', 'low', 'close', 'volume'] or c in indicators]
    frame = price_smas(sma_source, frame[columns], sma_periods) if sma_periods else frame[columns]
    frame = normalize_bars(frame)
    if len(frame) <= limit:
        return frame, None
    minutes = max(1, int((frame.Time.iloc[-1]-frame.Time.iloc[0]).total_seconds()/60/limit)+1)
    frequency = f'{minutes}min'
    aggregations = {c: {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}.get(c, 'last')
                    for c in frame if c != 'Time'}
    reduced = frame.set_index('Time').resample(frequency).agg(aggregations)
    price = next((c for c in ['close', 'open'] if c in reduced), None)
    reduced = reduced.dropna(subset=[price]) if price else reduced.dropna(how='all')
    return reduced.reset_index(), frequency


def chart_payload(frame, indicators=(), overlays=()):
    '''圖表資料：時間、OHLC、成交量、SMA、指標 (NaN → null)'''
    out = {'t': seconds(frame.Time)}
    for column in ('open', 'high', 'low', 'close'):
        if column in frame:
            out[column[0]] = values(frame[column], 4)
    if 'volume' in frame:
        out['v'] = values(frame.volume, 2)
    out['sma'] = [{'label': label, 'color': color, 'values': values(frame[field], 4)}
                  for field, label, color in overlays if field in frame]
    out['fields'] = {str(field): values(frame[field], 6) for field in indicators if field in frame}
    return out


def trade_marks(trades):
    rows = []
    if trades is None:
        return rows
    for index, item in enumerate(trades.to_dict('records')):
        identifier = item.get('交易編號', index)
        rows.append({'id': cell(identifier), 'name': cell(item.get('name')),
                     'open': seconds([item.get('open_Time')])[0], 'close': seconds([item.get('close_Time')])[0],
                     'open_text': cell(pd.Timestamp(item['open_Time'])) if pd.notna(item.get('open_Time')) else None,
                     'close_text': cell(pd.Timestamp(item['close_Time'])) if pd.notna(item.get('close_Time')) else None,
                     'entry': cell(item.get('entry_price')), 'exit': cell(item.get('exit_price')),
                     'color': TRADE_COLORS[(int(identifier) if str(identifier).isdigit() else index) % len(TRADE_COLORS)]})
    return rows


def _ranges(first_day, last_day, saved):
    saved = saved if isinstance(saved, dict) else {}
    period = saved.get('period') if saved.get('period') in PERIODS else '全部期間'

    def preset(period):
        if period == '全部期間':
            return first_day, last_day
        months = int(period.replace('近', '').replace('個月', ''))
        return max(first_day, (pd.Timestamp(last_day)-pd.DateOffset(months=months)).date()), last_day

    dates = preset(period)
    if saved.get('custom'):
        try:
            dates = tuple(max(first_day, min(last_day, pd.Timestamp(value).date())) for value in saved['dates'][:2])
            if len(dates) != 2:
                raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError):
            dates = preset(period)
    return period, dates


def kbar_state(body):
    '''render_kbars 到決定圖表視窗為止的流程；回傳給畫面的設定與內部用的資料'''
    ctx = context(body)
    if ctx is None:
        return {'info': empty_message(body)}, None
    try:
        bars, identity = market(ctx)
    except FileNotFoundError:
        return {'info': '交易明細已更新，這批原始 KBar 正在準備供查閱。'}, None
    out = {}
    sources = [key for key in ('KBars_short', 'KBars_long') if bars.get(key)]
    if not sources:
        return {'warning': '快照沒有 KBar 資料'}, None
    own = 'KBars_'+ctx.mode
    source = pick(body.get('source'), sources, own)
    filtered = filtered_trades(ctx, body.get('profit'), body.get('model'))['frame'] if body.get('model') is not None else None
    selected = selected_trades(ctx, body, filtered)
    out.update(sources=sources, source=source)
    if selected is not None and source != own:
        out['note'] = '目前檢視另一資料集；交易標記來自原回測，該資料集可能不包含成交期間。'
    scales = bars[source]
    scale_options = [str(s) for s in scales]
    scale = pick((body.get('scales') or {}).get(source), scale_options)
    out.update(scales=scale_options, scale=scale, scale_key=f'kbar_scale-{source}')
    frame = scales[scale]
    name = None
    products = body.get('products') or {}
    if 'name' in frame:
        names = _cache.get(('names', identity, source, scale), lambda: [str(n) for n in frame.name.dropna().unique()])
        if selected is not None and 'name' in selected:
            choices = [str(n) for n in selected['name'].dropna().unique()]
            key = f'kbar_trade_product-{source}-{scale}'
            name = pick(products.get(key), choices)
            selected = selected.loc[selected.name.astype(str) == str(name)]
            if len(names) != 1 or names[0] != name:
                frame = _frames.get(('product', identity, source, scale, name), lambda: frame.loc[frame.name.astype(str) == str(name)])
            out.update(products=choices, product=name, product_key=key,
                       product_caption=f'交易商品：{name} ｜ 疊加 {len(selected)} 筆交易')
        elif names:
            key = f'kbar_product-{source}-{scale}'
            name = pick(products.get(key), names)
            if len(names) > 1:
                frame = _frames.get(('product', identity, source, scale, name), lambda: frame.loc[frame.name.astype(str) == str(name)])
            out.update(products=names, product=name, product_key=key)
    if frame.empty:
        out.update(info='此資料集沒有對應商品資料。', focus='product')
        return out, None
    try:
        if ('Time' not in frame or not pd.api.types.is_datetime64_any_dtype(frame.Time)
                or not frame.Time.is_monotonic_increasing):
            frame = _frames.get(('normalized', identity, source, scale, name), lambda: normalize_bars(frame))
        schema = normalize_bars(frame.iloc[:0])
    except ValueError as error:
        out['error'] = str(error)
        return out, None
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.copy(deep=False)
        frame.index = pd.RangeIndex(len(frame))
    indicator_frame = frame
    context_key = f'{source}-{scale}-{name}'
    model = (body.get('kbar_models') or {}).get(context_key)
    signature = json.dumps([model.get('rows'), model.get('match')] if isinstance(model, dict) else None,
                           ensure_ascii=False, sort_keys=True, default=str)
    result = _frames.get(('filter', identity, context_key, signature),
                         lambda: builder(frame, model, meta_key=('kbar', identity, context_key)))
    out.update(context=context_key, filter=public(result))
    frame, filter_token = result['frame'], result['token']
    if frame.empty:
        out.update(info='目前條件沒有符合的 KBar，請調整或清除條件。', focus='kbar-filter')
        return out, None
    fields = [c for c in schema if c not in ['open', 'high', 'low', 'close', 'volume', 'Time', 'name']]
    numeric = [str(c) for c in fields if pd.api.types.is_numeric_dtype(schema[c])]
    chosen = list(dict.fromkeys(str(v) for v in body.get('indicators') or []))
    indicators = [value for value in chosen if value in numeric]
    out.update(numeric=numeric, indicators=indicators, unavailable=[v for v in chosen if v not in numeric],
               schema=[str(c) for c in schema.columns], has_volume='volume' in schema,
               price_label='價格與成交量' if 'volume' in schema else '價格')
    settings = body.get('chart') if isinstance(body.get('chart'), dict) else {}
    follow = bool(settings.get('follow', True)) if selected is not None else False
    trade = selected if follow else None
    out.update(follow_available=selected is not None, follow=follow)
    first_day, last_day = indicator_frame.Time.iloc[0].date(), indicator_frame.Time.iloc[-1].date()
    out.update(first_day=str(first_day), last_day=str(last_day))
    if trade is not None:
        context_bars = number(settings.get('context'), 100, 1, 10000, int)
        out['context_bars'] = context_bars
        visible = trade_window(frame, trade, context=context_bars)
    else:
        identity_key = hashlib.sha256(f'{source}\0{scale}\0{name}'.encode()).hexdigest()[:20]
        period, dates = _ranges(first_day, last_day, (settings.get('ranges') or {}).get(identity_key))
        out.update(range_key=identity_key, period=period, dates=[str(dates[0]), str(dates[1])])
        visible = trade_window(frame, start=dates[0], end=dates[1])
    if visible.empty:
        out.update(info='選取範圍沒有 KBar。', focus='context' if trade is not None else 'range')
        return out, None
    limit = number(settings.get('limit'), 5000, 100, 100000, int)
    default_padding = 1000.
    price_columns = {str(c).lower(): c for c in visible}
    if trade is not None and {'high', 'low'}.issubset(price_columns):
        default_padding = max(5., float(visible[price_columns['high']].max()-visible[price_columns['low']].min())*.08)
    padding = number(settings.get('padding'), default_padding, 0.) if settings.get('padding') is not None else default_padding
    periods = tuple(number((settings.get('sma') or [None]*3)[slot] if slot < len(settings.get('sma') or []) else None,
                           default, 1, None, int) for slot, default in enumerate(SMA_DEFAULTS))
    out.update(limit=limit, padding=padding, default_padding=default_padding, compress=bool(settings.get('compress', True)),
               sma=list(periods), visible_count=len(visible),
               start=str(visible.Time.iloc[0]), end=str(visible.Time.iloc[-1]))
    state = dict(ctx=ctx, identity=identity, source=source, scale=scale, name=name, frame=frame,
                 indicator_frame=indicator_frame, visible=visible, trade=trade, selected=selected,
                 indicators=indicators, limit=limit, periods=periods, filter_token=filter_token, schema=schema)
    return out, state


def kbars(body):
    out, state = kbar_state(body)
    if state is None:
        return out
    opened = set(body.get('opened') or [])
    selected, trade, visible = state['selected'], state['trade'], state['visible']
    indicators = state['indicators']
    active = [field for field in indicators if 'field:'+field in opened]
    periods = state['periods'] if 'price' in opened else ()
    out['trades'] = trade_marks(selected)
    if active or 'price' in opened:
        if trade is not None and len(visible) > state['limit']:
            out['warning'] = f'範圍有 {len(visible):,} 根 K 棒，請縮小日期／前後棒數或提高上限，避免省略成交與指標資料。'
            out['focus'] = 'context'
        else:
            selection = tuple(selected['交易編號'].tolist()) if selected is not None else ()
            key = (state['identity'], state['source'], state['scale'], state['name'], selection, state['filter_token'],
                   out['start'], out['end'], len(visible), state['limit'], tuple(active), periods)

            def build():
                sampled, frequency = overview_bars(visible, tuple(active), state['limit'], periods, state['indicator_frame'])
                overlays = [(field, f'SMA {period}', color) for field, period, color in zip(SMA_FIELDS, periods, SMA_COLORS)]
                payload = chart_payload(sampled, active, overlays)
                payload['frequency'] = frequency
                return payload
            chart = _windows.get(key, build)
            out['chart'] = chart
            if chart.get('frequency'):
                out['frequency_caption'] = f"所選區間共 {len(visible):,} 根 K 棒；概覽以 {chart['frequency']} 彙整，指標取區間末值。"
    if selected is not None:
        parts = []
        frame = state['indicator_frame']
        for index, item in selected.iterrows():
            part = indicator_snapshot(frame, item)
            part.insert(0, '交易編號', item.get('交易編號', index))
            if len(selected) > 1:
                part.index = [f"交易 {item.get('交易編號', index)} · {label}" for label in part.index]
            parts.append(part)
        comparison = pd.concat(parts) if parts else pd.DataFrame()
        columns = [c for c in ['交易編號', 'Time', 'tTime', 'open', 'close', *indicators] if c in comparison]
        shown = comparison[columns].rename_axis('列').reset_index() if not comparison.empty else pd.DataFrame()
        out['compare'] = table(shown)
        out['compare_links'] = [c for c in indicators if c in comparison]
    return out


def raw_preview(body):
    out, state = kbar_state(body)
    if state is None:
        return {'info': out.get('info') or out.get('warning') or out.get('error') or '沒有資料'}
    schema = out['schema']
    columns = [c for c in body.get('columns') or [] if c in schema] or schema
    preview = normalize_bars(state['visible'].head(1000))[columns]
    return {'table': table(preview), 'columns': columns}


def raw_csv(body):
    out, state = kbar_state(body)
    if state is None:
        raise ValueError(out.get('info') or out.get('warning') or out.get('error') or '沒有資料')
    schema = out['schema']
    columns = [c for c in body.get('columns') or [] if c in schema] or schema
    content = normalize_bars(state['visible'])[columns].to_csv(index=False).encode('utf-8-sig')
    token = uuid.uuid4().hex
    _csv.get(token, lambda: content)
    return {'token': token, 'rows': len(state['visible'])}


def csv_download(token):
    with _csv.lock:
        return _csv.items.get(token)


# ------------------------------------------------------------------ 特徵關聯
def focus_instrument(trades, name):
    return trades.loc[trades.name == name] if name is not None and 'name' in trades else trades


def exit_comparison(all_trades, cohort, reason, specification):
    if specification['match'] != 'AND' or 'close_reason' not in all_trades or 'open_reason' not in cohort:
        return cohort
    conditions = [item for item in specification['conditions'] if item.get('field') not in ('close_reason', 'profit')]
    reference = apply_filters(all_trades, conditions)
    fields = [key for key in ('open_reason', 'trade_type', 'name') if key in cohort and key in reference]
    match = pd.MultiIndex.from_frame(reference[fields]).isin(pd.MultiIndex.from_frame(cohort[fields]))
    comparison = reference.loc[match & reference.close_reason.ne(reason)]
    return pd.concat([cohort, comparison.loc[~comparison.index.isin(cohort.index)]])


def trade_percentiles(bars, selected, cohort, fields, event, lag):
    from research import finite
    if len(selected) != 1 or not fields or event not in selected or event not in cohort:
        return pd.DataFrame()
    sample = bars.snapshots(selected, fields, event, lag)
    if sample.empty:
        return pd.DataFrame()
    reference = bars.snapshots(cohort, fields, event, lag)
    rows = []
    for field in fields:
        value = sample.iloc[0][field]
        found = finite(reference[field]).dropna()
        if pd.notna(value) and len(found):
            percentile = 100*(found.lt(value).sum()+found.eq(value).sum()/2)/len(found)
            rows.append({'特徵': field, '所選交易特徵值': value, '篩選結果百分位（％）': percentile, '對照筆數': len(found)})
    return pd.DataFrame(rows)


def ranked_pair(frame, metric, limit, titles):
    pair = []
    for title, ascending in zip(titles, (False, True)):
        ordered = frame.sort_values([metric, '特徵'], ascending=[ascending, True], kind='stable').head(limit)
        pair.append({'title': f'{title} {len(ordered)} 個特徵', 'table': table(ordered), 'features': ordered['特徵'].tolist()})
    return pair


def profile_payload(profile):
    from trade_features import strongest_lag
    if profile is None:
        return None
    best = strongest_lag(profile)
    if best is None:
        return None
    return {'x': [int(-v) for v in profile.lag], 'y': values(profile['ρ'], 6), 'count': [int(v) for v in profile['count']],
            'best': {'x': -int(best.lag), 'y': float(best['ρ']), 'count': int(best['count'])}}


def box_stats(series):
    series = pd.Series(series).dropna().astype(float)
    q1, median, q3 = series.quantile([.25, .5, .75])
    iqr = q3-q1
    inside = series[(series >= q1-1.5*iqr) & (series <= q3+1.5*iqr)]
    outliers = series[(series < q1-1.5*iqr) | (series > q3+1.5*iqr)]
    if len(outliers) > 400:
        outliers = outliers.sample(400, random_state=0)
    return {'n': int(len(series)), 'q1': float(q1), 'median': float(median), 'q3': float(q3),
            'low': float(inside.min()), 'high': float(inside.max()), 'mean': float(series.mean()),
            'outliers': values(outliers, 6)}


def features(body):
    from trade_features import (FeatureBars, best_lag_columns, declared_features, feature_columns,
                                rank_features, trade_target)
    from research import finite
    from exposure import local_times
    ctx = context(body)
    if ctx is None:
        return {'info': empty_message(body)}
    data = ctx.data
    out = {}
    try:
        bars_all, identity = market(ctx)
    except FileNotFoundError:
        return {'info': '交易明細已更新，這批原始 KBar 正在準備供查閱。'}
    source = 'KBars_'+ctx.mode
    scales = bars_all.get(source) or {}
    out['source'] = source
    if not scales:
        out['info'] = '此回測快照缺少同一模式的 KBar，無法分析特徵。'
        return out
    metadata = data.get('metadata') or {}
    primary = (metadata.get('positions') or {}).get('primary_scale')
    options = [str(s) for s in scales]
    scale = pick((body.get('scales') or {}).get(source), options, primary if primary in scales else None)
    out.update(scales=options, scale=scale, scale_key=f'kbar_scale-{source}')
    raw = scales[scale]
    result = filtered_trades(ctx, body.get('profit'), body.get('model'))
    filtered = result['frame']
    specification = {'conditions': result['conditions'], 'match': result['match']}
    products = _cache.get(('names', identity, source, scale), lambda: [str(n) for n in raw.name.dropna().unique()]) if 'name' in raw else []
    if 'name' in filtered and not filtered.empty:
        in_trades = set(filtered.name.dropna().astype(str))
        products = [product for product in products if product in in_trades]
    key = f'kbar_product-{source}-{scale}'
    name = pick((body.get('products') or {}).get(key), products) if products else None
    out.update(products=products, product=name, product_key=key)
    if 'name' in raw and name is None:
        out['info'] = '目前資料沒有與篩選交易對應的商品。'
        return out
    filtered = focus_instrument(filtered, name)
    selected = selected_trades(ctx, body, result['frame'])
    selected = focus_instrument(selected, name) if selected is not None else filtered.iloc[:0]
    if filtered.empty:
        out.update(info='目前交易篩選條件沒有符合的紀錄。', focus='trades-filter')
        return out
    fields = _cache.get(('feature-columns', identity, source, scale), lambda: feature_columns(raw))
    if not fields:
        out['info'] = '這個 KBar 週期沒有可分析的數值特徵。'
        return out

    def index():
        frame = raw.loc[raw.name == name] if name is not None and 'name' in raw and not raw.name.eq(name).all() else raw
        return FeatureBars(frame)
    try:
        bars = _features.get((identity, source, scale, name), index)
    except ValueError as error:
        out['error'] = str(error)
        return out
    settings = body.get('feat') if isinstance(body.get('feat'), dict) else {}
    scope = pick(settings.get('scope'), ['全部篩選結果', '僅左側選取交易'])
    target_label = pick(settings.get('target'), list(TARGETS))
    target = TARGETS[target_label]
    timing = pick(settings.get('timing'), ['進場時已知', '出場前'])
    declared = declared_features((metadata.get('strategy_version') or {}).get('source'))
    declarations = [field for field in fields if field in declared]
    range_options = ['全部數值特徵', '策略 Features'] if declarations else ['全部數值特徵']
    field_scope = pick(settings.get('fields'), range_options)
    fields = declarations if field_scope == '策略 Features' else fields
    limit = number(settings.get('limit'), min(5, len(fields)), 1, len(fields), int)
    order = pick(settings.get('order'), ['|ρ|', 'Spearman ρ'])
    lag = number(settings.get('lag'), 1, 1, 500, int) if timing == '出場前' else 0
    event = 'close_Time' if lag else 'open_Time'
    search_bars = number(settings.get('bars'), 30, 1, 500, int)
    out['settings'] = dict(scope=scope, target=target_label, timing=timing, fields=field_scope, range_options=range_options,
                           limit=limit, limit_max=len(fields), order=order, lag=lag or number(settings.get('lag'), 1, 1, 500, int),
                           bars=search_bars, targets=list(TARGETS))
    cohort = filtered if scope == '全部篩選結果' else selected
    out['need_selection'] = scope == '僅左側選取交易' and selected.empty
    display_trades = selected if not selected.empty else cohort
    reason = None
    if target == 'exit' and 'close_reason' in cohort and not cohort.empty:
        raw_reasons = cohort.close_reason.dropna().unique().tolist()
        reasons = [str(r) for r in raw_reasons]
        if reasons:
            label = pick(settings.get('exit'), reasons)
            reason = raw_reasons[reasons.index(label)]
            out['settings'].update(reasons=reasons, exit=label)
            reference = focus_instrument(ctx.records, name)
            cohort = exit_comparison(reference, cohort, reason, specification)
            out['exit_caption'] = ('目標組為指定出場條件。對照組沿用同商品、方向、進場原因及左側其他 AND 篩選條件；'
                                   'OR 篩選時以目前母體內的其他出場作對照。')
    if not bars.exact:
        out['exact_caption'] = '此快照缺少 tTime，取樣採用嚴格早於該事件的 Time。'
    ranking, samples, outcome, profiles = pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), {}
    if event in cohort and not cohort.empty:
        signature = (identity, source, scale, name, tuple(cohort['交易編號']), tuple(fields), event, lag, target, reason)

        def compute():
            samples = bars.snapshots(cohort, fields, event, lag)
            outcome = trade_target(cohort, target, reason)
            ranking = rank_features(samples, outcome, binary=target in ('win', 'exit'))
            return samples, outcome, ranking
        samples, outcome, ranking = _cache.get(('rank',)+signature, compute)
        out['sample_caption'] = f'{len(samples):,}／{len(cohort):,} 筆交易已對齊特徵列。各欄的有效筆數另列於表中。'
        timestamps = cohort[[column for column in ('open_Time', 'close_Time') if column in cohort]]
        profiles = _cache.get(('lags',)+signature+(search_bars,),
                              lambda: bars.lag_correlations(timestamps, fields, event, outcome, search_bars))
        if not ranking.empty:
            label = '出場前最有效K棒數' if event == 'close_Time' else '進場前最有效K棒數'
            ranking = ranking.merge(best_lag_columns(profiles, label), on='特徵', how='left')
    percentiles = trade_percentiles(bars, display_trades, filtered, fields, event, lag)
    # chosen_features
    scored = ranking.dropna(subset=['Spearman ρ']) if not ranking.empty else pd.DataFrame()
    automatic = []
    if scored.empty:
        out['rank_info'] = '目前樣本不足以計算關聯排名，或可用特徵／分析目標的數值固定。'
    else:
        out['ranked'] = ranked_pair(scored, order, limit, ('最高', '最低'))
        automatic = out['ranked'][0]['features']
    if not ranking.empty:
        out['ranking'] = table(ranking)
    if not percentiles.empty:
        section = {'expanded': scored.empty}
        comparison = percentiles.merge(scored[['特徵', 'Spearman ρ', '|ρ|']], on='特徵') if not scored.empty else pd.DataFrame()
        if not comparison.empty:
            section['ranked'] = ranked_pair(comparison, order, limit, ('最高', '最低'))
        else:
            deviation = '距第 50 百分位（百分點）'
            comparison = percentiles.assign(**{deviation: percentiles['篩選結果百分位（％）'].sub(50).abs()})
            section['deviation'] = True
            section['ranked'] = ranked_pair(comparison, deviation, limit, ('最偏離', '最接近'))
            automatic = automatic or section['ranked'][0]['features']
        out['percentiles'] = section
    defaults = automatic or fields[:limit]
    custom = bool(settings.get('custom'))
    lines = defaults
    if custom:
        saved = settings.get('lines')
        lines = [item for item in saved if item in fields] if isinstance(saved, list) else defaults
    out.update(fields=fields, defaults=defaults, custom=custom, lines=lines)
    # show_paths
    out['paths'] = paths(bars, display_trades, lines, profiles, event, search_bars, settings, local_times)
    # comparison_distribution
    if not samples.empty and lines and target in ('win', 'exit'):
        field = pick(settings.get('dist'), lines)
        found = finite(samples[field])
        grouped = outcome.reindex(found.index)
        first, second = found[grouped.eq(1)].dropna(), found[grouped.eq(0)].dropna()
        labels = ('獲利', '虧損') if target == 'win' else (str(reason), '其他出場')
        distribution = {'field': field, 'options': lines}
        if first.empty or second.empty:
            distribution['info'] = '此特徵需要兩組都有有效資料才能比較分布。'
        else:
            distribution['groups'] = [{'label': f'{labels[0]}（{len(first):,} 筆）', 'color': 'accent', **box_stats(first)},
                                      {'label': f'{labels[1]}（{len(second):,} 筆）', 'color': 'muted', **box_stats(second)}]
        out['distribution'] = distribution
    return out


def paths(bars, trades, fields, profiles, ranking_event, count, settings, local_times):
    required = {'open_Time', 'close_Time'}
    if trades.empty or not fields or not required.issubset(trades):
        return None
    lag_options = [field for field in fields if field in profiles and profiles[field]['ρ'].notna().any()]

    def separate():
        if not lag_options:
            return None
        field = pick(settings.get('lagField'), lag_options)
        return {'field': field, 'options': lag_options, 'profile': profile_payload(profiles[field]),
                'axis': '相對進場 K 棒' if ranking_event == 'open_Time' else '相對出場 K 棒'}

    if len(trades) == 1:
        moments = local_times(pd.to_datetime([trades.iloc[0].open_Time, trades.iloc[0].close_Time], errors='coerce'))
        if moments.isna().any() or moments[1] < moments[0] or bars.times.empty:
            return {'single': True, 'info': '這筆交易缺少可用進出場時間。'}
        if moments[0] > bars.times[-1] or moments[1] < bars.times[0]:
            return {'single': True, 'info': '所選 KBar 無法涵蓋這筆交易。'}
        start = bars.times.searchsorted(moments[0], 'left')
        stop = bars.times.searchsorted(moments[1], 'right')
        frame, frequency = overview_bars(bars.frame.iloc[max(0, start-1):stop+1], fields)
        frame['Time'] = local_times(frame.Time)
        markers = trades.assign(open_Time=moments[:1], close_Time=moments[1:])
        prices = {'entry_price', 'exit_price'}.issubset(markers) and not markers[['entry_price', 'exit_price']].isna().any().any()
        return {'single': True, 'chart': chart_payload(frame, fields), 'fields': list(fields),
                'trades': trade_marks(markers) if prices else [],
                'lines': [] if prices else seconds(moments),
                'caption': f'此筆持倉較長，圖表以 {frequency} 彙整。' if frequency else '',
                'lag': separate()}
    anchors = {'以出場對齊': 'close_Time', '以進場對齊': 'open_Time', '依持倉進度對齊': 'holding'}
    default = '以進場對齊' if ranking_event == 'open_Time' else '以出場對齊'
    mode = pick(settings.get('align'), list(anchors), default)
    event = anchors[mode]
    full = event == 'holding'
    overlay = event == ranking_event
    include_before = event == 'open_Time' and overlay
    hint = '以 0% 代表進場、100% 代表出場。' if full else '第 0 棒為對齊點。負值是對齊點之前，正值是之後。'
    charts = []
    for field in fields:
        path = bars.aligned(trades, field, event, count, include_before=include_before)
        if path.empty or not path['count'].any():
            charts.append({'field': field, 'info': f'{field} 缺少可對齊的資料。'})
            continue
        charts.append({'field': field, 'x': [int(v) for v in path.offset], 'median': values(path['median']),
                       'q25': values(path.q25), 'q75': values(path.q75), 'count': [int(v) for v in path['count']],
                       'rho': profile_payload(profiles.get(field)) if overlay else None})
    return {'single': False, 'align': mode, 'aligns': list(anchors), 'x_label': '持倉進度（％）' if full else '相對 K 棒',
            'caption': f'共 {len(trades):,} 筆交易。線為中位數，色帶為第 25～75 百分位。{hint}',
            'charts': charts, 'lag': None if overlay else separate()}


# ------------------------------------------------------------------ 持倉拆解
def _costs(data):
    from result_statistics import record_equity
    equity = record_equity(data)
    if equity:
        return dict(equity['costs']), True
    from preferences import load_evaluation
    costs = dict(load_evaluation()['costs'])
    costs['point_value'] = costs['point_value'] or 1.
    return costs, False


def positions(body):
    from episodes import assign_episodes, build_episodes, condition_summary
    ctx = context(body)
    if ctx is None:
        return {'info': empty_message(body)}
    data, records = ctx.data, ctx.raw
    if records is None or records.empty:
        return {'caption_only': '這筆紀錄沒有交易。'}
    try:
        bars_all, identity = market(ctx)
    except FileNotFoundError:
        return {'info': '交易明細已更新，這批原始 KBar 正在準備供查閱。'}
    frames = bars_all.get('KBars_'+ctx.mode) or {}
    scale = ((data.get('metadata') or {}).get('positions') or {}).get('primary_scale')
    bars = frames.get(scale) if scale in frames else next(iter(frames.values()), None)
    if bars is None:
        return {'info': '這筆紀錄沒有可用的 KBar，無法計算持倉期間的 MFE／MAE。'}
    costs, stored = _costs(data)
    points = body.get('unit') == '點數'
    # 點數：直接用成交價與 K 棒 OHLC 的價差 × 口數計算 (每點價值 1、不扣手續費與交易稅這類金額成本，滑價本身是點數照扣)
    basis = dict(costs, point_value=1., fee=0., tax_pct=0.) if points else costs

    def key_of(values):
        return tuple(sorted((name, value) for name, value in values.items() if isinstance(value, (int, float))))
    cost_key, unit_key = key_of(costs), key_of(basis)
    episodes, ids = _cache.get(ctx.key + ('episodes', identity, cost_key),
                               lambda: (build_episodes(records, bars, costs)[0], assign_episodes(records)[0]))
    unit_episodes = episodes if not points else _cache.get(ctx.key + ('episodes', identity, unit_key),
                                                           lambda: build_episodes(records, bars, basis)[0])
    out = {'caption': '以「空手 → 建倉 → 加碼 → 分批出場 → 空手」為一筆持倉。損益含成本（'
           + (f"每點 {costs['point_value']:,.0f}，手續費 {costs.get('fee', 0):,.0f}/口，滑價 {costs.get('slippage', 0):,.1f} 點，交易稅 {costs.get('tax_pct', 0):g}%"
              if stored else '此紀錄未保存成本設定，沿用目前設定') + '）'
           + ('；目前以點數顯示：由成交價與 K 棒 OHLC 的價差 × 口數直接計算，不受每點價值影響，只扣滑價（點），'
              '手續費與交易稅是金額成本不計入' if points else '；目前以金額顯示')
           + '。MFE 用 K 棒高點，'
           '「可達 MFE」用收盤價計價：策略只在每根 K 棒開盤決策，拿不到盤中最高點。'}
    filtered = filtered_trades(ctx, body.get('profit'), body.get('model'))['frame']
    visible = set((ids.loc[filtered.index.intersection(ids.index)]+1).tolist())
    shown = episodes.loc[episodes['持倉'].isin(visible)] if not episodes.empty else episodes
    unit_shown = unit_episodes.loc[shown.index] if not shown.empty else shown
    out['unit'] = '點數' if points else '金額'
    out['conditions'] = table(condition_summary(unit_shown))
    out['count'] = len(shown)
    out['list'] = table(unit_shown.drop(columns=['name']).sort_values('開始', ascending=False)) if not shown.empty else table(pd.DataFrame())
    if shown.empty:
        return out
    out['scatter'] = {'id': [int(v) for v in unit_shown['持倉']], 'cond': [str(v) for v in unit_shown['進場條件']],
                      'mae': values(unit_shown['MAE'], 2), 'mfe': values(unit_shown['可達MFE'], 2),
                      'net': values(unit_shown['淨損益'], 2), 'giveback': values(unit_shown['回吐'], 2),
                      'to_mfe': values(unit_shown['到MFE分鐘'], 1), 'held': values(unit_shown['持倉分鐘'], 1)}
    numbers = [int(v) for v in shown.sort_values('開始', ascending=False)['持倉']]
    requested = body.get('position')
    selected = selected_trades(ctx, body, filtered)
    if selected is not None:
        linked = ids.loc[selected.index.intersection(ids.index)]
        if len(linked):
            requested = int(linked.iloc[0])+1
    number_ = requested if requested in numbers else numbers[0]
    out['position'] = number_
    original = shown.loc[shown['持倉'] == number_].iloc[0]
    episode = unit_shown.loc[original.name]

    def amount(value):
        return f'{value:,.0f}'
    rows = records.loc[ids == number_-1]

    def efficiency(name):
        return '—' if pd.isna(episode[name]) else f'{episode[name]:.2f}'
    out['metrics'] = [
        ('淨損益', amount(episode['淨損益']), '價差 × 口數，只扣滑價（點），不含手續費與交易稅。' if points else '扣成本後的實現損益。', episode['淨損益']),
        ('可達 MFE', amount(episode['可達MFE']), '持倉期間以收盤價計價的最大帳面獲利（含已實現部分）。', None),
        ('MAE', amount(episode['MAE']), '持倉期間以 K 棒低點（空單為高點）計價的最大帳面虧損。', None),
        ('回吐', amount(episode['回吐']), '可達 MFE 減淨損益：曾經有、最後沒拿到的獲利。', None),
        ('進場效率', efficiency('進場效率'), '(期間高點−首筆進場價)/(高−低)。1 代表買在持倉期間的最低點。', None),
        ('出場效率', efficiency('出場效率'), '(平均出場價−低點)/(高−低)。1 代表賣在持倉期間的最高點。', None)]
    out['metrics'] = [{'label': a, 'value': b, 'help': c, 'sign': cell(d)} for a, b, c, d in out['metrics']]
    path = _cache.get(ctx.key + ('episode-path', identity, unit_key, number_),
                      lambda: build_episodes(rows, bars, basis, paths=True)[1].get(1, pd.DataFrame()))
    if not path.empty:
        marks = []
        series = path.set_index('time').close
        for label, column in (('進場／加碼', 'open_Time'), ('出場', 'close_Time')):
            times = pd.to_datetime(rows[column]).drop_duplicates()
            found = series.reindex(times, method='nearest') if len(path) else pd.Series(dtype=float)
            marks.append({'label': label, 't': seconds(times), 'y': values(found, 2),
                          'text': [cell(t) for t in times]})
        out['path'] = {'t': seconds(path.time), 'close': values(path.close, 2), 'best': values(path.best, 2),
                       'worst': values(path.worst, 2), 'marks': marks, 'unit': out['unit'],
                       'mfe': cell(episode['可達MFE']), 'mae': cell(episode['MAE'])}
    out['waterfall'] = [{'label': '基礎倉', 'value': cell(episode['基礎倉損益'])}, {'label': '加碼', 'value': cell(episode['加碼損益'])},
                        {'label': '成本', 'value': cell(-episode['成本'])}]
    out['detail_caption'] = (f"加碼 {episode['加碼次數']} 次 · 最大 {episode['最大口數']:,.0f} 口 · 到 MFE {episode['到MFE分鐘']:,.0f} 分鐘 · "
                             f"到 MAE {episode['到MAE分鐘']:,.0f} 分鐘 · 持倉 {episode['持倉分鐘']:,.0f} 分鐘 · 出場：{episode['出場條件']}")
    out['peers'] = peers(ctx, identity, cost_key, episodes, original, bars)
    return out


def peers(ctx, identity, cost_key, episodes, episode, bars):
    from episodes import entry_snapshot, feature_fields, peer_differences
    from trade_features import declared_features
    group = episodes.loc[episodes['進場條件'] == episode['進場條件']]
    out = {'title': f"與同條件（{episode['進場條件']}）的持倉比較 · {len(group):,} 筆"}
    if len(group) < 10:
        out['info'] = '同條件持倉少於 10 筆，不做比較。'
        return out
    source = ((ctx.data.get('metadata') or {}).get('strategy_version') or {}).get('source')
    fields = feature_fields(bars, declared_features(source))
    snapshots = _cache.get(ctx.key + ('position-snapshots', identity, cost_key), lambda: entry_snapshot(
        bars, episodes['開始'], episodes['name'].tolist() if 'name' in episodes else None))
    frame = snapshots.loc[group.index] if len(snapshots) == len(episodes) else snapshots.iloc[0:0]
    current = snapshots.loc[episode.name] if episode.name in snapshots.index else pd.Series(dtype=float)
    result = peer_differences(current, frame.reset_index(drop=True), group['淨損益'].reset_index(drop=True), fields)
    if result.empty:
        out['info'] = '同條件的獲利或虧損組各少於 5 筆，或沒有可比較的特徵。'
        return out
    out['table'] = table(result)
    return out


# ------------------------------------------------------------------ 出場分析
EXIT_HORIZONS = (5, 20, 60)


def _number(value, default, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, value)) if np.isfinite(value) else default


class _ExitBase:
    """出場分析三個請求共用：紀錄、K 棒、成本、單位、出場明細 (含出場時機)"""

    def __init__(self, body, legs=True):
        from episodes import assign_episodes, classify_exits, exit_legs
        self.error = None
        self.ctx = ctx = context(body)
        if ctx is None:
            self.error = {'info': empty_message(body)}
            return
        self.data, self.records = ctx.data, ctx.raw
        if self.records is None or self.records.empty:
            self.error = {'caption_only': '這筆紀錄沒有交易。'}
            return
        try:
            bars_all, self.identity = market(ctx)
        except FileNotFoundError:
            self.error = {'info': '交易明細已更新，這批原始 KBar 正在準備供查閱。'}
            return
        frames = bars_all.get('KBars_'+ctx.mode) or {}
        scale = ((self.data.get('metadata') or {}).get('positions') or {}).get('primary_scale')
        self.scale = scale if scale in frames else next(iter(frames), None)
        self.bars = frames.get(self.scale)
        if self.bars is None:
            self.error = {'info': '這筆紀錄沒有可用的 KBar，無法計算出場前後的走勢。'}
            return
        self.costs, self.stored = _costs(self.data)
        self.points = body.get('unit') == '點數'
        self.basis = dict(self.costs, point_value=1., fee=0., tax_pct=0.) if self.points else self.costs
        self.unit_key = tuple(sorted((k, v) for k, v in self.basis.items() if isinstance(v, (int, float))))
        self.horizon = int(body.get('horizon')) if body.get('horizon') in EXIT_HORIZONS else 20
        self.early = _number(body.get('early'), .2, 0., 10.)
        self.late = _number(body.get('late'), 50., 1., 100.)
        records, bars = self.records, self.bars
        self.ids = _cache.get(ctx.key + ('episode-ids', self.identity), lambda: assign_episodes(records)[0])
        self.filtered = filtered_trades(ctx, body.get('profit'), body.get('model'))['frame']
        if not legs:
            return
        basis, ids, horizon = self.basis, self.ids, self.horizon
        found = _cache.get(ctx.key + ('exit-legs', self.identity, self.unit_key, horizon),
                           lambda: exit_legs(records, bars, basis, ids, horizon))
        if found.empty:
            self.error = {'caption_only': '這筆紀錄沒有可分析的出場。'}
            return
        found = found.assign(出場時機=classify_exits(found, float(basis.get('point_value') or 1.), self.early, self.late))
        found.insert(0, '出場編號', np.arange(1, len(found)+1))
        allowed = set(self.filtered.index)
        self.legs = found
        self.kinds = [str(v) for v in dict.fromkeys(found['出場類型']) if str(v)]
        self.kinds.sort(key=lambda v: (v not in ('停利', '停損'), v))
        self.kind = body.get('kind') if body.get('kind') in self.kinds else '全部'
        shown = found.loc[found['_rows'].map(lambda rows: any(row in allowed for row in rows))]
        self.shown = shown if self.kind == '全部' else shown.loc[shown['出場類型'] == self.kind]


def exits(body):
    from episodes import _bars, exit_summary
    base = _ExitBase(body)
    if base.error:
        return base.error
    ctx, records, bars, costs, stored, points = base.ctx, base.records, base.bars, base.costs, base.stored, base.points
    horizon, early, late, scale = base.horizon, base.early, base.late, base.scale
    point = float(costs.get('point_value') or 1.)
    out = {'unit': '點數' if points else '金額', 'horizon': horizon, 'horizons': list(EXIT_HORIZONS), 'early': early, 'late': late,
           'scale': scale, 'kinds': ['全部', *base.kinds], 'kind': base.kind,
           'caption': '以「出場」為單位：同一筆持倉、同一時間、同一出場條件的平倉合成一筆出場（分批出場會分成多筆）。'
           + f'出場前用 K 棒收盤價找可達高點，出場後觀察接下來 {horizon} 根 {scale} K 棒的收盤價。'
           + ('點數由成交價與 K 棒價差 × 口數直接計算，出場損益只扣滑價。' if points else
              f"金額 = 點數 × 每點 {point:,.0f}；出場損益另扣這批平倉的手續費、交易稅與滑價"
              + ('' if stored else '（此紀錄未保存成本設定，沿用目前設定）') + '。')}
    filtered, shown = base.filtered, base.shown
    out['count'] = len(shown)
    public_columns = [c for c in shown.columns if not str(c).startswith('_')]
    out['conditions'] = table(exit_summary(shown))
    out['list'] = table(shown[public_columns].sort_values('出場時間', ascending=False))
    if shown.empty:
        return out
    numbers = shown['出場編號'].tolist()
    requested = body.get('exit')
    selected = selected_trades(ctx, body, filtered)
    if selected is not None:
        first = set(selected.index[:1])
        hit = shown.loc[shown['_rows'].map(lambda rows: bool(first & set(rows)))]
        if len(hit):
            requested = int(hit['出場編號'].iloc[0])
    number_ = requested if requested in numbers else int(shown.sort_values('出場時間').iloc[-1]['出場編號'])
    leg = shown.loc[shown['出場編號'] == number_].iloc[0]
    out['exit'] = number_
    unit = lambda v: '—' if v is None or pd.isna(v) else f'{v:,.0f}'  # noqa: E731
    per = unit
    out['metrics'] = [{'label': a, 'value': b, 'help': c, 'sign': cell(d)} for a, b, c, d in [
        ('出場時機', leg['出場時機'], '依右上門檻判定，規則見「出場列表」標題旁的「?」。', None),
        ('出場損益', unit(leg['出場損益']), '這批平倉的損益（金額模式已扣成本）。', leg['出場損益']),
        ('回吐/口', per(leg['回吐/口']), '出場前可達高點（收盤）到出場價的差距，每口。', None),
        ('回吐比例', '—' if pd.isna(leg['回吐比例%']) else f"{leg['回吐比例%']:.1f}%", '回吐 ÷ 進場後可達獲利。出場前從未獲利則不計。', None),
        ('出場後順向/口', per(leg['出場後順向/口']), f'出場後 {horizon} 根 K 棒內，收盤價往原方向最多再走多少（每口）。大代表出太早。', None),
        ('出場後逆向/口', per(leg['出場後逆向/口']), f'出場後 {horizon} 根 K 棒內，收盤價往反方向最多走多少（每口）。大代表出對了。', None)]]
    series = _bars(bars, leg['_name'] if 'name' in records else None)
    times = series.time.to_numpy()
    start = max(0, times.searchsorted(pd.Timestamp(leg['_opened']).to_datetime64())-5)
    stop = times.searchsorted(pd.Timestamp(leg['出場時間']).to_datetime64())
    window = series.iloc[start:min(len(series), stop+horizon)]
    rows = records.loc[leg['_rows']]
    entry_times = pd.to_datetime(rows.open_Time).drop_duplicates()
    out['path'] = {
        't': seconds(window.time), 'close': values(window.close, 2), 'high': values(window.high, 2), 'low': values(window.low, 2),
        'exit_t': seconds(pd.Series([leg['出場時間']]))[0], 'exit_price': cell(leg['出場均價']),
        'entry_price': cell(leg['進場均價']), 'peak': cell(leg['出場前最佳價']),
        'entries': {'t': seconds(entry_times), 'y': values(pd.to_numeric(rows.drop_duplicates('open_Time').entry_price, errors='coerce'), 2)},
        'side': int(leg['_side'])}
    out['detail_caption'] = (f"出場 #{number_} · 持倉 #{leg['持倉']} · {leg['出場條件']} · {leg['口數']:,.0f} 口 · "
                             f"進場均價 {leg['進場均價']:,.2f} → 出場均價 {leg['出場均價']:,.2f} · 出場前最佳價 {leg['出場前最佳價']:,.2f}")
    return out


EXIT_TARGETS = ('太晚', '太早', '吐回後續行')


def exit_rules(body):
    """④ 替代出場規則模擬：用每筆持倉的逐棒路徑重算，比較實際出場"""
    from episodes import build_episodes
    import exit_rules as rules
    base = _ExitBase(body, legs=False)
    if base.error:
        return base.error
    ctx, records, bars = base.ctx, base.records, base.bars
    points_basis = dict(base.costs, point_value=1., fee=0., tax_pct=0.)
    points_key = tuple(sorted((k, v) for k, v in points_basis.items() if isinstance(v, (int, float))))
    built_points = _cache.get(ctx.key + ('episode-paths', base.identity, points_key),
                              lambda: build_episodes(records, bars, points_basis, paths=True))
    built_unit = built_points if base.points else _cache.get(
        ctx.key + ('episode-paths', base.identity, base.unit_key), lambda: build_episodes(records, bars, base.basis, paths=True))
    episodes = built_unit[0]
    if episodes.empty:
        return {'caption_only': '這筆紀錄沒有可模擬的持倉。'}
    visible = set((base.ids.loc[base.filtered.index.intersection(base.ids.index)]+1).tolist())
    shown = episodes.loc[episodes['持倉'].isin(visible)]
    no_adds = bool(body.get('noAdds'))
    if no_adds:
        shown = shown.loc[shown['加碼次數'] == 0]
    signature = hashlib.md5(json.dumps(sorted(int(v) for v in shown['持倉'])).encode()).hexdigest()

    def run():
        prepared = rules.prepare(built_points[1], built_unit[1], shown, base.basis)
        grid = rules.grids(prepared)
        return prepared and rules.actual_summary(prepared), rules.simulate(prepared, grid), grid
    actual, result, grid = _cache.get(ctx.key + ('exit-rules', base.identity, base.unit_key, signature), run)
    if not actual:
        return {'caption_only': '篩選範圍內沒有可模擬的持倉。'}
    unit = '點' if base.points else '元'
    out = {'noAdds': no_adds, 'unit': '點數' if base.points else '金額', 'actual': actual, 'rules': list(rules.RULES),
           'labels': rules.PARAM_LABEL,
           'caption': f"對篩選範圍內 {actual['筆數']:,} 筆持倉，逐一套用替代出場規則重算淨損益（{unit}），與實際出場比較。"
           '規則一律在 K 棒收盤判斷、以該收盤價近似下一根開盤成交（策略只在開盤決策，不假設盤中先碰停利或停損）；'
           '門檻為每口點數（帳面點數 ÷ 到當下為止的最大口數）；沒觸發的持倉維持實際結果；提早出場後的加碼不會發生，也不會新增加碼。'
           + ('金額模式另扣提早平倉的手續費、交易稅與滑價。' if not base.points else '點數模式只扣滑價。')
           + f"參數取自篩選範圍內每口 MFE／MAE／持倉 K 棒數的 10%～98% 分位數。前 {actual['樣本內筆數']:,} 筆（70%）為樣本內、"
           + (f"{actual['樣本外起點']} 起為樣本外" if actual['樣本外起點'] else '沒有樣本外') + '：只看樣本內挑出的最佳參數在樣本外是否仍改善。'}
    out['table'] = table(result)
    out['series'] = {rule: {'x': [float(v) for v in grid.get(rule, [])],
                            **{name: values(result.loc[result['規則'] == rule, column], 0) for name, column in
                               (('all', '差異（全期）'), ('ins', '差異（樣本內）'), ('oos', '差異（樣本外）'))}}
                     for rule in rules.RULES}
    best = result.loc[result['樣本內最佳']] if not result.empty else result
    out['best'] = [{'rule': row['規則'], 'param': float(row['參數']), 'ins': int(row['差異（樣本內）']), 'oos': int(row['差異（樣本外）']),
                    'all': int(row['差異（全期）'])} for _, row in best.iterrows()]
    return out


def exit_features(body):
    """⑤ 出場當下特徵：某類出場時機 vs 適時出場，出場決策那根 K 棒的特徵差異"""
    from episodes import entry_snapshot, feature_fields, group_differences
    from trade_features import declared_features
    base = _ExitBase(body)
    if base.error:
        return base.error
    ctx, legs, shown = base.ctx, base.legs, base.shown
    target = body.get('target') if body.get('target') in EXIT_TARGETS else '太晚'
    condition = body.get('condition')
    names = legs['_name'].tolist() if 'name' in base.records else None
    snapshots = _cache.get(ctx.key + ('exit-snapshots', base.identity, base.unit_key, base.horizon),
                           lambda: entry_snapshot(base.bars, legs['出場時間'], names))
    scope = shown if not condition else shown.loc[shown['出場條件'] == condition]
    counts = scope['出場時機'].value_counts()
    out = {'target': target, 'targets': list(EXIT_TARGETS), 'condition': condition or None,
           'counts': {name: int(counts.get(name, 0)) for name in ('適時', *EXIT_TARGETS)},
           'title': f"出場當下特徵：{target} vs 適時 · {('出場條件 ' + condition) if condition else ('全部' + (base.kind if base.kind != '全部' else '') + '出場條件')}"}
    source = ((base.data.get('metadata') or {}).get('strategy_version') or {}).get('source')
    fields = feature_fields(base.bars, declared_features(source))
    if len(snapshots) != len(legs):
        out['info'] = '無法對齊出場當下的 K 棒特徵。'
        return out
    result = group_differences(snapshots.loc[scope.index], scope['出場時機'], target, '適時', fields)
    if result.empty:
        out['info'] = f'「{target}」或「適時」的出場少於 5 筆，或沒有可比較的數值特徵。'
        return out
    out['table'] = table(result)
    return out


# ------------------------------------------------------------------ 加碼分析
ADD_GROUPS = ('加碼條件', '第幾次加碼')


class _AddBase(_ExitBase):
    """加碼分析共用：沿用出場分析的紀錄、K 棒、成本與單位，明細改成一筆加碼一列"""

    def __init__(self, body):
        from episodes import add_legs
        super().__init__(body, legs=False)
        if self.error:
            return
        records, bars, basis, ids = self.records, self.bars, self.basis, self.ids
        found = _cache.get(self.ctx.key + ('add-legs', self.identity, self.unit_key),
                           lambda: add_legs(records, bars, basis, ids))
        if found.empty:
            self.error = {'caption_only': '這筆紀錄沒有加碼（開倉原因沒有「加碼 - 」開頭的紀錄）。'}
            return
        found = found.assign(結果=np.where(found['加碼損益'] > 0, '獲利加碼', '虧損加碼'))
        found.insert(0, '加碼編號', np.arange(1, len(found)+1))
        allowed = set(self.filtered.index)
        self.legs = found
        self.shown = found.loc[found['_rows'].map(lambda rows: any(row in allowed for row in rows))]
        self.group = body.get('group') if body.get('group') in ADD_GROUPS else ADD_GROUPS[0]
        condition = body.get('condition')
        values_ = set(self.shown[self.group].astype(str))
        self.condition = str(condition) if condition is not None and str(condition) in values_ else None
        self.scope = (self.shown if self.condition is None
                      else self.shown.loc[self.shown[self.group].astype(str) == self.condition])


def adds(body):
    from episodes import _bars, add_summary
    base = _AddBase(body)
    if base.error:
        return base.error
    ctx, records, bars, points, scale = base.ctx, base.records, base.bars, base.points, base.scale
    point = float(base.costs.get('point_value') or 1.)
    shown, scope = base.shown, base.scope
    out = {'unit': '點數' if points else '金額', 'group': base.group, 'groups': list(ADD_GROUPS), 'condition': base.condition,
           'count': len(scope), 'total': len(shown),
           'caption': '以「加碼」為單位：同一筆持倉、同一時間、同一加碼條件開的口數合成一筆加碼，追蹤這些口數從加碼到各自出場。'
           + f'加碼後 MAE 用 {scale} K 棒低點（空單為高點），可達 MFE 用收盤價。'
           + ('點數由成交價與 K 棒價差 × 口數直接計算，只扣滑價。' if points else
              f"金額 = 點數 × 每點 {point:,.0f}；加碼損益扣這些口數的進出場手續費、交易稅與滑價"
              + ('' if base.stored else '（此紀錄未保存成本設定，沿用目前設定）') + '。')}
    summary = add_summary(shown, base.group)
    if base.group == '第幾次加碼' and not summary.empty:
        summary['第幾次加碼'] = summary['第幾次加碼'].map(lambda n: f'第 {n} 次')
    out['conditions'] = table(summary)
    public_columns = [c for c in shown.columns if not str(c).startswith('_')]
    out['list'] = table(scope[public_columns].sort_values('加碼時間', ascending=False))
    if scope.empty:
        return out
    numbers = scope['加碼編號'].tolist()
    requested = body.get('add')
    selected = selected_trades(ctx, body, base.filtered)
    if selected is not None:
        first = set(selected.index[:1])
        hit = scope.loc[scope['_rows'].map(lambda rows: bool(first & set(rows)))]
        if len(hit):
            requested = int(hit['加碼編號'].iloc[0])
    number_ = requested if requested in numbers else int(scope.sort_values('加碼時間').iloc[-1]['加碼編號'])
    leg = scope.loc[scope['加碼編號'] == number_].iloc[0]
    out['add'] = number_
    unit = lambda v: '—' if v is None or pd.isna(v) else f'{v:,.0f}'  # noqa: E731
    out['metrics'] = [{'label': a, 'value': b, 'help': c, 'sign': cell(d)} for a, b, c, d in [
        ('加碼損益', unit(leg['加碼損益']), '這次加碼的口數從加碼到出場的損益（金額模式已扣成本）。', leg['加碼損益']),
        ('加碼前浮盈/口', unit(leg['加碼前浮盈/口']), '加碼價相對加碼前持倉均價的距離，每口。正 = 在獲利中加碼。', leg['加碼前浮盈/口']),
        ('加碼後 MAE/口', unit(leg['加碼後MAE/口']), '加碼到這些口數出場前，K 棒低點（空單為高點）相對加碼價最多虧多少，每口。', None),
        ('加碼後可達 MFE/口', unit(leg['加碼後可達MFE/口']), '同期間以收盤價計，相對加碼價最多賺多少，每口。', None),
        ('拿掉後持倉淨損益', unit(leg['拿掉後持倉淨損益']), '整筆持倉淨損益減去這次加碼的損益（假設其他口數的進出場不變）。', leg['拿掉後持倉淨損益']),
        ('對持倉的影響', leg['對持倉的影響'], '由盈轉虧：沒有這次加碼原本會賺、加了之後整筆虧。由虧轉盈則相反。', None)]]
    series = _bars(bars, leg['_name'] if 'name' in records else None)
    times = series.time.to_numpy()
    start = max(0, times.searchsorted(pd.Timestamp(leg['_opened']).to_datetime64())-5)
    stop = times.searchsorted(pd.Timestamp(leg['_close']).to_datetime64())
    window = series.iloc[start:min(len(series), stop+5)]
    rows = records.loc[base.ids == leg['持倉']-1]
    mine = records.loc[leg['_rows']]
    others = rows.drop(index=leg['_rows'], errors='ignore')
    entries = others.drop_duplicates('open_Time')
    exits_ = mine.drop_duplicates('close_Time')
    out['path'] = {
        't': seconds(window.time), 'close': values(window.close, 2), 'high': values(window.high, 2), 'low': values(window.low, 2),
        'add_t': seconds(pd.Series([leg['加碼時間']]))[0], 'add_price': cell(leg['加碼價']), 'average': cell(leg['加碼前均價']),
        'entries': {'t': seconds(pd.to_datetime(entries.open_Time)), 'y': values(pd.to_numeric(entries.entry_price, errors='coerce'), 2)},
        'exits': {'t': seconds(pd.to_datetime(exits_.close_Time)), 'y': values(pd.to_numeric(exits_.exit_price, errors='coerce'), 2)},
        'side': int(leg['_side'])}
    out['detail_caption'] = (f"加碼 #{number_} · 持倉 #{leg['持倉']} 的第 {leg['第幾次加碼']} 次加碼 · {leg['加碼條件']} · {leg['口數']:,.0f} 口 @ "
                             f"{leg['加碼價']:,.2f} · 加碼前 {leg['加碼前口數']:,.0f} 口 · 出場：{leg['出場條件']} · "
                             f"持到出場 {leg['持到出場分鐘']:,.0f} 分鐘")
    return out


def add_features(body):
    """加碼當下特徵：虧損加碼 vs 獲利加碼，加碼決策那根 K 棒的特徵差異"""
    from episodes import entry_snapshot, feature_fields, group_differences
    from trade_features import declared_features
    base = _AddBase(body)
    if base.error:
        return base.error
    ctx, legs, scope = base.ctx, base.legs, base.scope
    names = legs['_name'].tolist() if 'name' in base.records else None
    snapshots = _cache.get(ctx.key + ('add-snapshots', base.identity, base.unit_key),
                           lambda: entry_snapshot(base.bars, legs['加碼時間'], names))
    counts = scope['結果'].value_counts()
    scope_text = f"{base.group} {base.condition}" if base.condition else '全部加碼'
    out = {'counts': {name: int(counts.get(name, 0)) for name in ('獲利加碼', '虧損加碼')},
           'title': f'加碼當下特徵：虧損加碼 vs 獲利加碼 · {scope_text}'}
    source = ((base.data.get('metadata') or {}).get('strategy_version') or {}).get('source')
    fields = feature_fields(base.bars, declared_features(source))
    if len(snapshots) != len(legs):
        out['info'] = '無法對齊加碼當下的 K 棒特徵。'
        return out
    result = group_differences(snapshots.loc[scope.index], scope['結果'], '虧損加碼', '獲利加碼', fields)
    if result.empty:
        out['info'] = '「虧損加碼」或「獲利加碼」少於 5 筆，或沒有可比較的數值特徵。'
        return out
    out['table'] = table(result)
    return out


def _release_trades():
    for cache in (_cache, _windows, _frames, _features, _csv):
        cache.clear()
    with _bars_lock:
        _bars['identity'] = None


from .settings import register_cache_release  # noqa: E402
register_cache_release(_release_trades)
