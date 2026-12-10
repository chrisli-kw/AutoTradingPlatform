'''① 資料研究 & 分析 (Streamlit 版「欄位研究」) 的後端

- K 棒檔 (約 1.3GB 的 pickle) 依檔案識別只讀一次並快取；網頁只拿到需要的欄位清單、統計結果與圖表數列
- 八項工具在背景執行緒批次計算，網頁輪詢進度 (與 Streamlit 版「[工具] 分析中 n/8」相同)
- 最近三批結果留在記憶體 (目前一批 + 最近兩批)，切回不必重跑
- 自訂特徵、條件篩選、匯出到 StrategyConfig 都沿用回測平台的 research_features / filters 模組
'''
import hashlib
import threading
import time
import uuid
from collections import OrderedDict
from difflib import unified_diff
from pathlib import Path

import numpy as np
import pandas as pd

from .service import workbench, bt_data, bt_prefs
from . import research_compute as rc

PYTHON_FUNCTION_EXAMPLE = """def rolling_zscore(df: pd.DataFrame, target_col):
    values = df[target_col]
    window = values.shift().rolling(120)
    return (values - window.mean()) / window.std()
"""
RESERVED = {'time', 'ttime', 'name', 'open', 'high', 'low', 'close', 'volume'}
PERIODS = {'每月': 'month', '每年': 'year', '盤中時段': 'session'}
RECORD_SOURCES = ('使用頁首選取的回測', '不使用交易紀錄')


def sha(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def research_key(source, scale, name):
    '''研究設定記住的 key (與回測偏好檔中既有的 key 相同)'''
    return sha(f'{source}:{scale}:{name}')[:12]


def stamp(created_at):
    try:
        time_ = pd.Timestamp(created_at)
        return (time_.tz_convert('Asia/Taipei') if time_.tzinfo else time_).strftime('%m/%d %H:%M:%S')
    except (TypeError, ValueError):
        return str(created_at)


class Research:
    def __init__(self):
        self.lock = threading.RLock()
        self._bars = (None, None)
        self._product = (None, None)
        self._prepared = OrderedDict()
        self._formulas = OrderedDict()
        self._python = None
        self.job = {'state': 'idle'}
        self.job_lock = threading.Lock()
        self.batch = None
        self.recent = []
        self._serialized = {}

    # ------------------------------------------------------------ K 棒檔
    def _bars_payload(self, path):
        stat = Path(path).stat()
        identity = (str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)
        with self.lock:
            if self._bars[0] != identity:
                # 先放掉舊的一份，避免兩份 1GB 以上的 K 棒同時在記憶體
                self._bars = (None, None)
                self._product = (None, None)
                self._prepared.clear()
                self._formulas.clear()
                import pickle
                with open(path, 'rb') as stream:
                    payload = pickle.load(stream)
                self._bars = (identity, payload)
            return self._bars

    # ------------------------------------------------------------ 回測紀錄與資料集
    def resolve(self, reference=None, source=None, scale=None, name=None):
        w = workbench()
        workspace, snapshot = w.paths()
        header = w.header()
        if not header:
            raise ValueError('尚無回測快照。請在「策略編輯 & 測試」執行回測，或重新讀取已匯出的快照。')
        versions = {}
        for mode in ('short', 'long'):
            for item in bt_data.history_for_mode(header, mode):
                versions.setdefault(item['created_at'], mode)
        mode = w.mode()
        data = None
        if bt_data.history_for_mode(header, mode):
            data = bt_data.select_result(header, w.selection(mode), mode=mode)
        if not versions:
            raise ValueError(f'{mode} 尚無回測紀錄，請切換模式或執行回測。')
        current = data['created_at'] if data else None
        if reference not in versions:
            reference = current if current in versions else next(iter(versions))
        if reference != current:
            data = bt_data.select_result(header, reference, mode=versions[reference])
        references = [{'id': key, 'mode': value, 'label': f'{stamp(key)} · {value}'} for key, value in versions.items()]
        context = {'w': w, 'workspace': workspace, 'snapshot': snapshot, 'data': data, 'reference': reference,
                   'references': references, 'warning': ''}
        if not data.get('history_available', True):
            context['warning'] = '此舊紀錄只保存 Summary，沒有交易與 KBar，無法還原該次圖表。之後的新回測會保存完整分析資料。'
        if not data.get('bars_file'):
            raise ValueError('快照沒有 KBar 資料')
        path = Path(snapshot).parent / data['bars_file']
        try:
            identity, bars = self._bars_payload(path)
        except FileNotFoundError:
            raise ValueError('交易明細已更新，這批原始 KBar 正在準備供查閱。') from None
        sources = [key for key in ('KBars_short', 'KBars_long') if bars.get(key)]
        if not sources:
            raise ValueError('快照沒有 KBar 資料')
        if source not in sources:
            source = 'KBars_'+data['mode'] if 'KBars_'+data['mode'] in sources else sources[0]
        scales = list(bars[source])
        if scale not in scales:
            scale = scales[0]
        raw = bars[source][scale]
        names = raw['name'].dropna().unique().tolist() if 'name' in raw else []
        names = [str(n) if not isinstance(n, str) else n for n in names]
        if names:
            name = name if name in names else names[0]
        else:
            name = None
        product = self._product_frame(identity, source, scale, name, raw, names)
        records = data.get('Records')
        records = records if isinstance(records, pd.DataFrame) else pd.DataFrame()
        selected, selected_ids = self._selected_trades(workspace, snapshot, data, records, name)
        context.update(identity=identity, source=source, sources=sources, scale=scale, scales=scales,
                       name=name, names=names, product=product, frame=product['frame'], numeric=product['numeric'],
                       key=research_key(source, scale, name), records=records, selected=selected,
                       selected_ids=selected_ids,
                       token=str(data.get('bars_file', data['created_at']))+f':{source}:{scale}:{name}')
        return context

    def _product_frame(self, identity, source, scale, name, raw, names):
        key = (identity, source, scale, name)
        with self.lock:
            if self._product[0] == key:
                return self._product[1]
        frame = raw
        if names and len(names) > 1:
            frame = frame.loc[frame['name'] == name]
        if frame.empty:
            raise ValueError('此資料集沒有對應商品資料。')
        if ('Time' not in frame or not pd.api.types.is_datetime64_any_dtype(frame.Time)
                or not frame.Time.is_monotonic_increasing):
            frame = bt_data.normalize_bars(frame)
        schema = bt_data.normalize_bars(frame.iloc[:0])
        numeric = [str(c) for c in schema if c not in ('Time', 'tTime', 'name')
                   and pd.api.types.is_numeric_dtype(schema[c])]
        from research import local_times
        bounds = local_times(frame.Time.iloc[[0, -1]])
        product = {'frame': frame, 'numeric': numeric, 'has_ttime': 'tTime' in frame,
                   'bounds': [bounds.iloc[0].strftime('%Y/%m/%d %H:%M:%S'), bounds.iloc[-1].strftime('%Y/%m/%d %H:%M:%S')],
                   'categories': {}}
        with self.lock:
            self._product = (key, product)
        return product

    @staticmethod
    def _selected_trades(workspace, snapshot, data, records, name):
        '''③ 回測結果分析勾選的交易 (偏好設定 'trade-selection:…')'''
        if records.empty or data.get('_validation_trial'):
            return None, []
        raw = bt_prefs.load_source_paths().get('workspace_path') or str(workspace)
        candidates = list(dict.fromkeys([str(raw), str(workspace)]))
        ids = []
        for candidate in candidates:
            identity = sha(candidate+'\0'+str(Path(snapshot).resolve())+'\0'+str(data['created_at']))
            saved = bt_prefs.load_filter_preferences('trade-selection:'+identity).get('rows', [])
            if isinstance(saved, list) and saved:
                ids = list(dict.fromkeys(v for v in saved if type(v) is int and 0 <= v < len(records)))
                if ids:
                    break
        if not ids:
            return None, []
        selected = pd.DataFrame(bt_data.trade_records(records.iloc[ids]))
        if selected.empty:
            return None, []
        if 'name' in selected and name is not None:
            selected = selected.loc[selected['name'] == name]
        return selected, ids

    # ------------------------------------------------------------ 欄位清單 (條件篩選用)
    def _columns(self, ctx, frame, names, ready):
        from filters import field_kind
        product = ctx['product']
        out = []
        for column in frame.columns:
            series = frame[column]
            kind = field_kind(series)
            item = {'name': str(column), 'kind': kind}
            if kind == 'str' or isinstance(series.dtype, pd.CategoricalDtype):
                cache = product['categories']
                if column not in cache:
                    cache[column] = sorted({str(v) for v in series.dropna().unique()})[:200]
                item['categories'] = cache[column]
            out.append(item)
        if names and not ready:
            existing = {c['name'] for c in out}
            out.extend({'name': n, 'kind': 'float'} for n in names if n not in existing)
        return out

    # ------------------------------------------------------------ 自訂特徵
    def _formula_values(self, token, program, frame):
        from research_features import calculate_features
        key = (token, program)
        with self.lock:
            if key in self._formulas:
                self._formulas.move_to_end(key)
                return self._formulas[key]
        values = calculate_features(frame, program)
        with self.lock:
            self._formulas[key] = values
            while len(self._formulas) > 2:
                self._formulas.popitem(last=False)
        return values

    def prepare(self, ctx, spec, apply=False):
        '''步驟 1：直接分析原始欄位，或用 Python／快速算式建立衍生欄位'''
        from research_features import feature_program, python_features, calculate_python_features
        frame, token, scale = ctx['frame'], ctx['token'], ctx['scale']
        spec = spec or {}
        out = dict(custom=bool(spec.get('custom')), python=False, names=(), program=None, definitions=[],
                   functions='', ready=False, error=None, run_error=None, frame=frame, numeric=list(ctx['numeric']),
                   token=token, source_columns=list(frame.columns))
        if not out['custom']:
            return out
        python = spec.get('format', 'Python') == 'Python'
        functions, assignments = str(spec.get('functions') or ''), str(spec.get('assignments') or '')
        out.update(python=python, functions=functions)
        definitions, names, program = [], (), None
        try:
            if python:
                program = python_features(functions, assignments)
                names = program.names
            else:
                for line in assignments.splitlines():
                    if line.strip():
                        feature_name, separator, expression = line.partition('=')
                        if not separator or not expression.strip():
                            raise ValueError('請使用「欄位名稱 = 數值算式」，每行一個。')
                        definitions.append((feature_name.strip(), expression.strip()))
                names = tuple(feature_name for feature_name, _ in definitions)
                if len(names) > 20:
                    raise ValueError('最多同時建立 20 個衍生欄位。')
                if {value.casefold() for value in names}.intersection(RESERVED):
                    raise ValueError('衍生欄位不可使用時間、商品或 OHLCV 的欄位名稱。')
            if names:
                source_columns = [column for column in frame.columns if column not in names]
                input_frame = frame if len(source_columns) == len(frame.columns) else frame.loc[:, source_columns]
                out['source_columns'] = source_columns
                if python:
                    revision = (token, program)
                    with self.lock:
                        stored = self._python
                    if apply:
                        try:
                            values = calculate_python_features(input_frame, program, scale)
                            stored = (revision, values, uuid.uuid4().hex)
                        except Exception as error:  # 使用者的程式碼：任何錯誤都顯示給使用者
                            stored = None
                            out['run_error'] = f'自訂特徵執行失敗（{type(error).__name__}）：{error}'
                        with self.lock:
                            self._python = stored
                    out['ready'] = stored is not None and stored[0] == revision
                    if out['ready']:
                        frame = pd.concat([input_frame, stored[1]], axis=1, copy=False)
                        token += ':'+stored[2]
                else:
                    program, _ = feature_program(source_columns, definitions, functions)
                    values = self._formula_values(token, program, input_frame)
                    frame = pd.concat([input_frame, values], axis=1, copy=False)
                    out['ready'] = True
                out['numeric'] = list(dict.fromkeys([*out['numeric'], *names]))
                token += ':'+sha(repr(program))
        except (SyntaxError, ValueError, KeyError, TypeError, OverflowError) as error:
            out['error'] = f'無法建立衍生欄位（{type(error).__name__}）：{error}'
            return out
        canonical = {column: str(column).lower() for column in frame
                     if str(column).lower() in ('open', 'high', 'low', 'close', 'volume')}
        frame = frame.rename(columns=canonical)
        out.update(frame=frame, token=token, names=tuple(names), program=program, definitions=definitions)
        return out

    # ------------------------------------------------------------ 畫面資料
    def context(self, params):
        ctx = self.resolve(**params)
        product = ctx['product']
        selected = ctx['selected']
        return {
            'references': ctx['references'], 'reference': ctx['reference'], 'warning': ctx['warning'],
            'sources': ctx['sources'], 'source': ctx['source'], 'scales': ctx['scales'], 'scale': ctx['scale'],
            'names': ctx['names'], 'name': ctx['name'], 'key': ctx['key'], 'numeric': product['numeric'],
            'bounds': product['bounds'], 'has_ttime': product['has_ttime'], 'rows': int(len(ctx['frame'])),
            'records': int(len(ctx['records'])), 'selected': int(len(selected)) if selected is not None else None,
            'selected_ids': [int(i) for i in ctx['selected_ids']],
            'workspace': str(ctx['workspace']), 'workspace_hash': sha(str(ctx['workspace']))[:16],
            'python_example': PYTHON_FUNCTION_EXAMPLE,
            'tools': rc.TOOLS, 'tool_help': rc.TOOL_HELP, 'result_help': rc.RESULT_HELP,
        }

    def check(self, payload):
        '''步驟 1 的即時檢查：衍生欄位名稱與錯誤、可用欄位、條件篩選筆數'''
        ctx = self.resolve(**(payload.get('context') or {}))
        prep = self.prepare(ctx, payload.get('prep'))
        out = {'names': list(prep['names']), 'error': prep['error'], 'python': prep['python'], 'ready': prep['ready'],
               'numeric': prep['numeric'], 'columns': [], 'condition': None}
        if prep['error'] or not prep['custom']:
            return out
        frame = prep['frame']
        if prep['python'] and prep['names'] and not prep['ready']:
            frame = frame.iloc[:0].assign(**{n: pd.Series(dtype=float) for n in prep['names']})
        out['columns'] = self._columns(ctx, frame, prep['names'], True)
        conditions, match = payload.get('conditions') or [], payload.get('match', 'AND')
        if payload.get('use_conditions') and conditions:
            out['condition'] = self._preview(frame, conditions, match)
        return out

    @staticmethod
    def _preview(frame, conditions, match):
        from filters import apply_filters
        from filter_expression import parse_expression
        try:
            fields = [c['field'] for c in conditions if 'field' in c]
            missing = [f for f in fields if f not in frame]
            if missing:
                raise ValueError('請重新選擇不存在的篩選欄位：'+', '.join(map(str, missing)))
            for condition in conditions:
                if 'expression' in condition:
                    _, referenced = parse_expression(condition['expression'], frame.columns)
                    fields.extend(referenced.values())
            inputs = frame.loc[:, list(dict.fromkeys(fields))]
            filtered = apply_filters(inputs, conditions, match)
        except ValueError as error:
            return {'error': str(error)}
        return {'matched': int(len(filtered)), 'total': int(len(frame)), 'count': len(conditions), 'match': match}

    # ------------------------------------------------------------ 批次分析
    def _validate(self, payload):
        ctx = self.resolve(**(payload.get('context') or {}))
        prep = self.prepare(ctx, payload.get('prep'))
        if prep['error']:
            raise ValueError(prep['error'])
        use_conditions = bool(prep['custom'] and payload.get('use_conditions'))
        conditions = [dict(c) for c in (payload.get('conditions') or [])] if use_conditions else []
        match = payload.get('match', 'AND') if use_conditions else 'AND'
        if match not in ('AND', 'OR'):
            raise ValueError('條件組合必須是 AND 或 OR。')
        if prep['python'] and not prep['names'] and not conditions:
            raise ValueError('請輸入特徵指定式，或切換至條件篩選並輸入條件。')
        settings = payload.get('settings') or {}
        field = payload.get('field')
        if field not in prep['numeric']:
            raise ValueError('請選擇研究欄位。')
        horizons = settings.get('horizons') or []
        try:
            if any(not str(value).strip().isdecimal() for value in horizons):
                raise ValueError
            horizons = list(dict.fromkeys(int(str(value).strip()) for value in horizons))
            if any(value <= 0 or value > np.iinfo(np.int64).max for value in horizons):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError('後續 K 棒數請輸入正整數，例如 360、720。') from None
        if not horizons:
            raise ValueError('請至少選擇或輸入一個後續 K 棒數。')
        try:
            start, end = pd.Timestamp(str(settings.get('start', ''))), pd.Timestamp(str(settings.get('end', '')))
            if pd.isna(start) or pd.isna(end) or start.tzinfo is not None or end.tzinfo is not None:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError('請輸入完整起訖時間：YYYY/MM/DD HH:mm:ss（台北時間）。') from None
        if start > end:
            raise ValueError('起始時間不可晚於結束時間。')
        records_enabled = settings.get('record_source', RECORD_SOURCES[0]) == RECORD_SOURCES[0]
        selected = ctx['selected']
        chosen = selected if selected is not None and records_enabled else pd.DataFrame()
        scope = rc.SCOPES.get(settings.get('scope'), 'all')
        if scope == 'trades' and chosen.empty:
            raise ValueError('請先在左側選取交易。')
        others = [c for c in (settings.get('others') or []) if c in prep['numeric'] and c != field][:7]
        lags = [int(v) for v in (settings.get('lags') or []) if str(v).lstrip('-').isdigit()]

        def number(key, default, cast=float, low=None, high=None):
            try:
                value = cast(settings.get(key, default))
                if not np.isfinite(value):
                    raise ValueError
            except (TypeError, ValueError):
                value = default
            value = max(low, value) if low is not None else value
            return min(high, value) if high is not None else value
        config = dict(field=field, tool=None, start=str(start), end=str(end), scope=scope,
                      bins=number('bins', 30, int, 5, 100), bandwidth=number('bandwidth', 1., float, .25, 3.),
                      threshold=number('threshold', 35.), horizons=horizons, horizon=number('horizon', 20, int, 1, 10000),
                      quantiles=number('quantiles', 5, int, 2, 10),
                      side=1 if settings.get('side', '多方') == '多方' else -1,
                      cost=number('cost', 0., float, 0., 10000.), folds=number('folds', 4, int, 2, 8),
                      others=others, lags=lags, period=PERIODS.get(settings.get('period'), 'month'),
                      selected_only=bool(settings.get('selected_only')) and selected is not None and records_enabled,
                      bars_token=prep['token'], conditions=conditions, match=match,
                      score_minimum=number('score_minimum', 30, int, 3), score_reference=number('score_reference', .2, float, .0001),
                      records_enabled=records_enabled)
        # 條件算式先以欄位名稱檢查 (Python 特徵尚未執行時用名稱代替)
        from filter_expression import parse_expression
        columns = list(prep['frame'].columns)+[n for n in prep['names'] if n not in prep['frame']]
        for condition in conditions:
            if 'expression' in condition:
                parse_expression(condition['expression'], columns)
            elif condition.get('field') not in columns:
                raise ValueError('請重新選擇不存在的篩選欄位：'+str(condition.get('field')))
        return ctx, prep, config, chosen

    def run(self, payload):
        ctx, prep, config, chosen = self._validate(payload)
        with self.job_lock:
            if self.job.get('state') == 'running':
                raise ValueError('上一批分析仍在進行中，請稍候。')
            job = {'state': 'running', 'id': uuid.uuid4().hex, 'current': 1, 'tool': rc.TOOLS[0],
                   'field': config['field'], 'started': time.time()}
            self.job = job
        threading.Thread(target=self._run, args=(job, payload, ctx, prep, config, chosen), daemon=True,
                         name='research-batch').start()
        return {'id': job['id']}

    def _run(self, job, payload, ctx, prep, config, chosen):
        def report(current, tool):
            job.update(current=current, tool=tool)
        try:
            report(1, rc.TOOLS[0])
            if prep['python'] and prep['names']:
                prep = self.prepare(ctx, payload.get('prep'), apply=True)
                if prep['run_error']:
                    raise ValueError(prep['run_error'])
                if prep['error']:
                    raise ValueError(prep['error'])
                config['bars_token'] = prep['token']
            frame = prep['frame']
            conditions = config['conditions']
            filter_fields = [c['field'] for c in conditions if 'field' in c]
            from filter_expression import parse_expression
            for condition in conditions:
                if 'expression' in condition:
                    _, referenced = parse_expression(condition['expression'], frame.columns)
                    filter_fields.extend(referenced.values())
            preserved = tuple(dict.fromkeys(filter_fields))
            required = tuple(dict.fromkeys([config['field'], *config['others'], *preserved, 'high', 'low']))
            bars = self._prepared_frame(prep['token'], required, frame, preserved)
            records = ctx['records'] if config['records_enabled'] else pd.DataFrame()
            if ctx['name'] is not None and 'name' in records:
                records = records.loc[records['name'] == ctx['name']]
            results, scores, included, timeline = rc.compute_batch(bars, records, chosen, config, report=report)
            batch = {'id': job['id'], 'signature': str(payload.get('signature') or ''), 'config': config,
                     'results': results, 'scores': scores, 'included': included, 'bars': bars, 'key': ctx['key'],
                     'has_ttime': 'tTime' in bars, 'context': {k: ctx[k] for k in ('reference', 'source', 'scale', 'name')},
                     'created': time.time()}
            with self.lock:
                previous = self.batch
                recent = [item for item in self.recent if item['signature'] != batch['signature']]
                if previous is not None and previous['signature'] != batch['signature']:
                    recent = [previous, *[item for item in recent if item['id'] != previous['id']]]
                self.recent = recent[:2]
                self.batch = batch
                live = {b['id'] for b in [batch, *self.recent]}
                self._serialized = {k: v for k, v in self._serialized.items() if k[0] in live}
            job.update(state='done')
        except (ValueError, KeyError, TypeError) as error:
            job.update(state='error', error=f'無法分析：{error}')
        except Exception as error:  # noqa: BLE001  背景執行緒：錯誤顯示在頁面上
            job.update(state='error', error=f'無法分析（{type(error).__name__}）：{error}')

    def _prepared_frame(self, token, fields, frame, preserve):
        from research import research_frame
        key = (token, fields, preserve)
        with self.lock:
            if key in self._prepared:
                self._prepared.move_to_end(key)
                return self._prepared[key]
        bars = research_frame(frame, fields, preserve)
        with self.lock:
            self._prepared[key] = bars
            while len(self._prepared) > 3:
                self._prepared.popitem(last=False)
        return bars

    # ------------------------------------------------------------ 結果
    @staticmethod
    def _summary(batch):
        if batch is None:
            return None
        config = batch['config']
        return {'id': batch['id'], 'signature': batch['signature'], 'key': batch['key'], 'context': batch['context'],
                'config': {k: config[k] for k in ('field', 'start', 'end', 'scope', 'threshold', 'records_enabled', 'folds',
                                                  'horizons')},
                'scores': [{'value': rc.num(s['value']) if s['value'] is not None else None, 'evidence': s['evidence'],
                            'parts': [[label, rc.num(points), rc.num(maximum)] for label, points, maximum in s['parts']]}
                           for s in batch['scores']],
                'unavailable': [bool(r.get('unavailable')) for r in batch['results']]}

    def state(self):
        with self.lock:
            job = dict(self.job)
            return {'job': {k: job.get(k) for k in ('state', 'id', 'current', 'tool', 'error', 'field')},
                    'batch': self._summary(self.batch), 'recent': [self._summary(b) for b in self.recent]}

    def _find(self, batch_id):
        with self.lock:
            for batch in [self.batch, *self.recent]:
                if batch is not None and batch['id'] == batch_id:
                    return batch
        raise ValueError('這批分析結果已不在記憶體，請重新分析。')

    def result(self, batch_id, index):
        batch = self._find(batch_id)
        if not 0 <= index < len(batch['results']):
            raise ValueError('沒有這項工具')
        key = (batch_id, index)
        with self.lock:
            if key in self._serialized:
                return self._serialized[key]
        result = batch['results'][index]
        payload = {'tool': rc.TOOLS[index], 'unavailable': result.get('unavailable'),
                   'quality': {k: int(v) for k, v in (result.get('quality') or {}).items()},
                   'notes': list(result.get('notes') or []), 'has_ttime': batch['has_ttime'],
                   'figures': [{'title': title, 'help': rc.RESULT_HELP.get(title, rc.TOOL_HELP[rc.TOOLS[index]]), **data}
                               for title, data in result.get('figures', [])],
                   'tables': [{'title': title, 'index': i, 'help': rc.RESULT_HELP.get(title, rc.TOOL_HELP[rc.TOOLS[index]]),
                               **rc.table_payload(table)}
                              for i, (title, table) in enumerate(result.get('tables', []))],
                   'ecdf': result.get('ecdf'), 'highlight': result.get('highlight'),
                   'timeline': result.get('timeline') if index == 0 else None}
        with self.lock:
            self._serialized[key] = payload
        return payload

    def table_csv(self, batch_id, index, table):
        batch = self._find(batch_id)
        tables = batch['results'][index].get('tables', [])
        if not 0 <= table < len(tables):
            raise ValueError('沒有這張表')
        return tables[table][1].to_csv(index=False).encode('utf-8-sig')

    def observations_csv(self, batch_id):
        batch = self._find(batch_id)
        return batch['bars'].loc[batch['included']].to_csv(index=False).encode('utf-8-sig')

    def restore(self, batch_id):
        with self.lock:
            index = next((i for i, b in enumerate(self.recent) if b['id'] == batch_id), None)
            if index is None:
                raise ValueError('這批分析結果已不在記憶體，請重新分析。')
            chosen = self.recent[index]
            others = [b for i, b in enumerate(self.recent) if i != index]
            self.recent = [b for b in [self.batch, *others] if b is not None][:2]
            self.batch = chosen
        return self.state()

    # ------------------------------------------------------------ 匯出到 StrategyConfig
    def _export_program(self, ctx, prep, field):
        from research_features import feature_program
        eligible = field in prep['names'] and (not prep['python'] or prep['ready'])
        if not eligible:
            raise ValueError('輸入並套用特徵指定式，再選取要加入的研究欄位。')
        if prep['python']:
            return prep['program'], list(prep['names'])
        program, names = feature_program(prep['source_columns'], prep['definitions'], prep['functions'], target=field)
        return program, list(names)

    def export_preview(self, payload):
        from research_features import strategy_feature_preview
        ctx = self.resolve(**(payload.get('context') or {}))
        prep = self.prepare(ctx, payload.get('prep'))
        if prep['error']:
            raise ValueError(prep['error'])
        program, names = self._export_program(ctx, prep, payload.get('field'))
        w = ctx['w']
        try:
            strategy = w.read_strategy()
            base = strategy['classes']['StrategyConfig']
            draft, note = payload.get('draft'), ''
            source = base
            if isinstance(draft, str) and draft != base and payload.get('draft_path'):
                same = Path(str(payload['draft_path'])).resolve() == Path(strategy['path']).resolve()
                if same and payload.get('draft_hash') == strategy['hash']:
                    source = draft
                elif same:
                    note = '編輯器的草稿不是目前的腳本版本，預覽未包含草稿；請先在「策略編輯 & 測試」重新載入策略腳本。'
            updated, diff = strategy_feature_preview(source, names, program, ctx['scale'])
            if source != base:
                diff = ''.join(unified_diff(base.splitlines(True), updated.splitlines(True),
                                            fromfile='已儲存的 StrategyConfig', tofile='將儲存的 StrategyConfig'))
        except (OSError, SyntaxError, ValueError) as error:
            raise ValueError(f'無法產生策略預覽：{error}') from None
        return {'caption': f'新增或更新 {ctx["scale"]} 的特徵 {", ".join(names)}。目標腳本為 {strategy["path"]}。',
                'path': strategy['path'], 'digest': strategy['hash'], 'source': source, 'updated': updated, 'diff': diff,
                'includes_draft': source != base, 'note': note, 'names': names, 'scale': ctx['scale']}

    @staticmethod
    def export_save(payload):
        updated, digest = payload.get('updated'), str(payload.get('digest') or '')
        if not isinstance(updated, str) or not updated.strip():
            raise ValueError('格式錯誤')
        w = workbench()
        try:
            strategy = w.read_strategy()
            replacements = {**strategy['classes'], 'StrategyConfig': updated}
            saved = w.save_strategy(replacements, digest)
        except (OSError, SyntaxError, ValueError) as error:
            raise ValueError(f'策略腳本未儲存：{error}') from None
        return {'ok': True, 'hash': saved, 'path': strategy['path'], 'message': '已加入特徵並儲存策略腳本'}

    def validation_draft(self, payload):
        '''「帶入策略驗證」的內容'''
        ctx = self.resolve(**(payload.get('context') or {}))
        prep = self.prepare(ctx, payload.get('prep'))
        if prep['error']:
            raise ValueError(prep['error'])
        field = payload.get('field')
        use_conditions = bool(prep['custom'] and payload.get('use_conditions'))
        conditions = [dict(c) for c in (payload.get('conditions') or [])] if use_conditions else []
        match = payload.get('match', 'AND') if use_conditions else 'AND'
        eligible = field in prep['names'] and (not prep['python'] or prep['ready'])
        if not (eligible or conditions):
            raise ValueError('需要可匯出的研究欄位或條件。')
        program, names = None, []
        try:
            if eligible:
                program, names = self._export_program(ctx, prep, field)
        except (SyntaxError, ValueError) as error:
            raise ValueError(str(error)) from None
        if program is None:
            spec = None
        elif prep['python']:
            spec = {'kind': 'python', 'functions': program.functions, 'assignments': program.assignments,
                    'names': list(program.names)}
        else:
            spec = {'kind': 'formula', 'code': program}
        return {'workspace': str(ctx['workspace']), 'field': field, 'scale': ctx['scale'], 'program': spec,
                'names': names, 'conditions': conditions, 'match': match}

    # ------------------------------------------------------------ Streamlit 版記住的設定
    @staticmethod
    def legacy(key):
        '''舊版 (Streamlit) 欄位研究記住的值；網站沒有自己的設定時當作初始值'''
        workspace, _ = workbench().paths()
        raw = bt_prefs.load_source_paths().get('workspace_path') or str(workspace)
        values, base = {}, str(raw)
        for candidate in dict.fromkeys([str(raw), str(workspace)]):
            values = bt_prefs.load_filter_preferences('view:'+sha(candidate))
            if values:
                base = candidate
                break
        suffix = '-'+str(key)
        study = {k[len('study-'):-len(suffix)]: v for k, v in values.items()
                 if k.startswith('study-') and k.endswith(suffix)}
        common = {k: v for k, v in values.items()
                  if k in ('research_kbar_source', 'research_reference_record', 'research_settings_folded',
                           'field-research-result-section')
                  or k.startswith(('research_kbar_scale-', 'research_kbar_product-'))}
        conditions = bt_prefs.load_filter_preferences(sha(base+'\0'+'study-combination-'+str(key)))
        weights = bt_prefs.load_filter_preferences('field-research-weights:'+sha(base)).get('weights')
        return {'study': study, 'common': common, 'conditions': conditions or None,
                'weights': weights if isinstance(weights, list) and len(weights) == 8 else None}

    def release(self):
        with self.lock:
            self._bars = (None, None)
            self._product = (None, None)
            self._prepared.clear()
            self._formulas.clear()
            self._python = None


_instance = None
_instance_lock = threading.Lock()


def research() -> Research:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = Research()
        return _instance


def cached_bars(path):
    '''其他模組共用：① ③ 已載入同一個 K 棒檔時直接回傳那一份 (不新增載入)，否則回傳 None。
    service 的日 K 與 extras 的交易抽屜先用這個，避免同時有兩份 1GB 以上的 K 棒在記憶體'''
    instance = _instance
    if instance is None:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    identity = (str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)
    with instance.lock:
        cached_identity, payload = instance._bars
        return payload if cached_identity == identity else None


def _release_research():
    if _instance is not None:
        _instance.release()


from .settings import register_cache_release  # noqa: E402
register_cache_release(_release_research)   # 「釋放回測快取」一併放掉 ① ③ 共用的 K 棒
