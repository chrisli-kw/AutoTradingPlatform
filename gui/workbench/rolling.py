'''滾動評估、時間隔離檢查、保留期檢驗與綜合評估

滾動評估、時間隔離、保留期與綜合評估的計算，不載入 Streamlit。
「每窗重新開始」在共用的 BacktestWorker 執行 (排隊中的一般回測會等它完成)；
這裡用背景執行緒跑，網頁輪詢進度。
'''
import hashlib
import tempfile
import threading
from concurrent.futures import CancelledError
from pathlib import Path

import pandas as pd

from . import service  # noqa: F401  先放好回測平台的模組路徑
from .service import workbench

import preferences as bt_prefs  # noqa: E402
from result_statistics import record_equity  # noqa: E402
from rolling import rolling_windows, slice_continuous, window_statistics  # noqa: E402
from summary_score import DEFAULT_WEIGHTS, DIMENSIONS, KEYS, raw_values, score, window_scores  # noqa: E402

LABELS = [item[1] for item in DIMENSIONS]
DEFAULTS = [float(DEFAULT_WEIGHTS[key]) for key in KEYS]

CHIP_HELP = {
    '窗數': '有資料的窗數。',
    '獲利窗比例%': '淨損益為正的窗佔全部窗的比例；越高代表越不依賴特定時段。',
    '中位數': '各窗淨損益的中位數，代表「一般」3 個月的表現。',
    'P10': '各窗淨損益的第 10 百分位：十個窗裡大約有一個比這更差，是壞時段的參考值。',
    '最差窗': '淨損益最低的一窗。',
    '最佳窗': '淨損益最高的一窗；若遠大於中位數，代表獲利集中在少數時段。',
    '最差窗MDD': '各窗權益 MDD 中最深的一個。窗內權益 MDD 與全站定義相同（含持倉中的浮動虧損、扣成本），但高點從窗起點的權益起算，以每小時權益計算。',
    'MDD中位數': '各窗權益 MDD 的中位數（窗內權益 MDD，定義同上）。',
    '強制平倉筆數': '每窗重新開始時，窗末仍有部位而被強制平倉的總筆數；越多代表結果越受窗界切斷影響。',
}


def _stamp(value):
    return pd.Timestamp(value).strftime('%Y-%m-%d') if value else ''


def _rows(frame):
    return workbench()._rows(frame) if frame is not None and not frame.empty else []


def _chips(stats):
    return [{'key': key, 'value': value, 'help': CHIP_HELP.get(key, '')} for key, value in stats.items() if value is not None]


def _workspace():
    return workbench().paths()[0]


def _holdout_run(data):
    return bool(((data.get('metadata') or {}).get('holdout') or {}).get('run'))


# ------------------------------------------------------------------ 評分權重
def balance_weights(weights, defaults, index=None, value=None):
    '''分配剛好 100 個百分點，固定被修改的那一項'''
    units = [round(weight * 100) for weight in weights]
    remaining = [position for position in range(len(units)) if position != index]
    budget = 10_000
    if index is not None:
        units[index] = round(min(100., max(0., value)) * 100)
        budget -= units[index]
    proportions = [units[position] for position in remaining]
    if not any(proportions):
        proportions = [defaults[position] for position in remaining]
    total = sum(proportions)
    allocations = [divmod(budget * weight, total) for weight in proportions]
    # 原版在其餘權重全為 0 (改用浮點預設值) 時 spare 是浮點數，切片會出錯；這裡轉成整數
    spare = int(round(budget - sum(points for points, _ in allocations)))
    priority = sorted(range(len(allocations)), key=lambda position: -allocations[position][1])
    for i, position in enumerate(remaining):
        units[position] = allocations[i][0] + (i in priority[:spare])
    return [unit / 100 for unit in units]


def _valid(saved, count):
    return isinstance(saved, list) and len(saved) == count and all(
        type(value) in (int, float) and 0 <= value <= 100 for value in saved)


def _view_scope():
    return 'view:' + hashlib.sha256(str(_workspace()).encode()).hexdigest()


def weight_scope():
    return 'summary-score-weights:' + hashlib.sha256(str(_workspace()).encode()).hexdigest()


def _legacy_weights():
    '''舊版逐項輸入的權重 (Streamlit 的 score_weight_*)，有改過才用'''
    context = bt_prefs.load_filter_preferences(_view_scope())
    try:
        values = [float(context.get('score_weight_' + key, DEFAULT_WEIGHTS[key])) for key in KEYS]
    except (TypeError, ValueError):
        return None
    return values if values != DEFAULTS and sum(values) > 0 else None


def saved_weights():
    saved = bt_prefs.load_filter_preferences(weight_scope()).get('weights', [])
    if not _valid(saved, len(DEFAULTS)):
        fallback = _legacy_weights()
        saved = fallback if fallback is not None and _valid(list(fallback), len(DEFAULTS)) else DEFAULTS
    return balance_weights(list(saved), DEFAULTS)


def save_weights(weights):
    weights = parse_weights(weights)
    if weights is None:
        raise ValueError('權重格式錯誤')
    weights = balance_weights(weights, DEFAULTS)
    bt_prefs.save_filter_preferences(weight_scope(), {'weights': list(weights)})
    return weights


def parse_weights(values):
    '''網頁送來的草稿權重 (逗號分隔或清單)；無效時回傳 None (改用已儲存的權重)'''
    if values is None or values == '':
        return None
    if isinstance(values, str):
        values = values.split(',')
    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError):
        return None
    return values if _valid(values, len(DEFAULTS)) and sum(values) > 0 else None


def current_weights(draft=None):
    weights = parse_weights(draft) or saved_weights()
    return dict(zip(KEYS, weights))


def context():
    '''權重編輯器與 Streamlit 版記住的滾動評估設定 (網站沒有自己的設定時沿用)'''
    view = bt_prefs.load_filter_preferences(_view_scope())
    legacy = {key: view[name] for key, name in (('start', 'rolling_start'), ('end', 'rolling_end'),
                                                ('length', 'rolling_length'), ('step', 'rolling_step')) if name in view}
    return {'scope': weight_scope(), 'saved': saved_weights(), 'defaults': balance_weights(list(DEFAULTS), DEFAULTS),
            'labels': LABELS, 'legacy': legacy}


# ------------------------------------------------------------------ 綜合評估
def record_score(data, weights=None):
    '''單筆紀錄的綜合分數；滾動項目用 3 個月窗、每月移動'''
    equity = record_equity(data)
    rolling = None
    if equity:
        try:
            windows = rolling_windows(equity['start'], equity['stop'], 3, 1)
            rolling = workbench()._cached((data['created_at'], 'rolling-slices-score'),
                                          lambda: slice_continuous(data, windows))
        except ValueError:
            rolling = None
    values = raw_values(data.get('Summary'), equity, data.get('Records'), rolling)
    return score(values, weights or current_weights())


def score_view(mode, draft=None):
    data, _ = workbench().selected_result(mode)
    if data is None:
        return None
    composite, coverage, rows = record_score(data, current_weights(draft))
    table = []
    for row in rows:
        raw, points = row['原始值'], row['分數']
        table.append({'key': row['key'], '項目': row['項目'],
                      '原始值': None if raw is None or pd.isna(raw) else round(float(raw), 2),
                      '單位': row['單位'], '分數': None if points is None else round(float(points)),
                      '權重%': round(float(row['權重%']), 1), '說明': row['說明']})
    return {'composite': None if composite is None else round(float(composite)), 'coverage': float(coverage),
            'rows': table, 'created_at': data['created_at']}


# ------------------------------------------------------------------ 滾動評估
def _int(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return int(number) if number == int(number) else default


def settings(data, start='', end='', length=3, step=1):
    '''輸入框的值 → 實際使用的期間 (空白用紀錄的起訖日；不跨進保留期)'''
    equity = record_equity(data) or {}
    length, step = min(120, max(1, _int(length, 3))), min(120, max(1, _int(step, 1)))
    placeholders = {'start': _stamp(equity.get('start')) or 'YYYY-MM-DD', 'end': _stamp(equity.get('stop')) or 'YYYY-MM-DD'}
    start = str(start or '').strip() or _stamp(equity.get('start'))
    end = str(end or '').strip() or _stamp(equity.get('stop'))
    boundary = bt_prefs.load_evaluation()['holdout'].get(data.get('mode', 'short'))
    clipped = None
    if boundary and end and not _holdout_run(data):
        last = (pd.Timestamp(boundary) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        if end > last:
            end = last
            clipped = f'結束日已截至保留期前一天（{last}），避免滾動評估看到保留期。'
    return {'start': start, 'end': end, 'length': length, 'step': step, 'placeholders': placeholders,
            'clipped': clipped, 'equity': equity}


def _windows(start, end, length, step):
    try:
        return rolling_windows(start, end, length, step), None
    except (ValueError, TypeError) as error:
        return None, str(error) if start and end else '這筆紀錄沒有權益曲線；請重新回測後再做滾動評估。'


def _date_error(value, label):
    try:
        stamp = pd.Timestamp(str(value).replace('/', '-'))
    except (TypeError, ValueError):
        return f'{label}須為 YYYY-MM-DD'
    return f'{label}須為 YYYY-MM-DD' if pd.isna(stamp) else None


def window_problem(start, end, length, step):
    '''期間無法切窗時的 (訊息, 對應欄位)；欄位為 start／end／length／step，沒有對應欄位時為 None'''
    if not (start and end):
        return '這筆紀錄沒有權益曲線；請重新回測後再做滾動評估。', None
    for value, label, field in ((start, '起始日期', 'start'), (end, '結束日期', 'end')):
        if message := _date_error(value, label):
            return message, field
    windows, warning = _windows(start, end, length, step)
    if windows is not None:
        return None, None
    if warning.startswith('最多'):
        return warning, 'step'
    if warning.startswith('窗長'):
        return warning, 'length'
    if warning.startswith('移動間隔'):
        return warning, 'step'
    # 期間不足一個完整窗長：起始日晚於結束日時指向起始日，否則指向窗長
    return warning, 'start' if pd.Timestamp(start) > pd.Timestamp(end) else 'length'


def rolling_view(mode, start='', end='', length=3, step=1, draft=None):
    bench = workbench()
    data, _ = bench.selected_result(mode)
    if data is None:
        return None
    s = settings(data, start, end, length, step)
    start, end, length, step, equity = s['start'], s['end'], s['length'], s['step'], s['equity']
    out = {'mode': data['mode'], 'created_at': data['created_at'], 'placeholders': s['placeholders'],
           'clipped': s['clipped'], 'start': start, 'end': end, 'length': length, 'step': step,
           'job': job_state(), 'isolation': isolation_state(data, start, end, length)}
    windows, warning = _windows(start, end, length, step)
    if windows is None:
        warning, field = window_problem(start, end, length, step)
        out.update(warning=warning, warningField=field, isolation=None)
        return out
    info = None
    if not equity:
        info = '這筆紀錄是舊版回測，沒有權益曲線。重新回測後即可切片；也可以直接執行「每窗重新開始」。'
        rows = pd.DataFrame()
    else:
        rows = bench._cached((data['created_at'], 'rolling-slices', start, end, length, step),
                             lambda: slice_continuous(data, windows))
    overlap = max(0., 1 - step / length)
    caption = (f"{data['mode']} · {start} ～ {end} · {len(windows)} 窗（{length} 個月窗、每 {step} 個月移動"
               + (f'，相鄰窗重疊 {overlap:.0%}' if overlap else '，窗不重疊') + '）')
    identity = _identity(data, start, end, length, step)
    saved = _result.get('value')
    restarts = pd.DataFrame(saved['rows']) if saved and saved['identity'] == identity else None
    out.update(info=info, caption=caption, windows=len(windows), stats=[])
    if not rows.empty:
        out['stats'].append({'title': '連續切片', 'chips': _chips(window_statistics(rows))})
    if restarts is not None and not restarts.empty and '淨損益' in restarts:
        stats = window_statistics(restarts.dropna(subset=['淨損益']))
        forced = pd.to_numeric(restarts.get('窗末強制平倉筆數'), errors='coerce').fillna(0)
        stats['強制平倉筆數'] = int(forced.sum())
        out['stats'].append({'title': '每窗重新開始', 'chips': _chips(stats)})
    if rows.empty and (restarts is None or restarts.empty):
        out.update(chart=None, table=None)
        return out
    base = rows if not rows.empty else restarts
    chart = {'labels': [str(v) for v in base['起日']],
             'profit': [workbench()._cell(v) for v in pd.to_numeric(base.get('淨損益'), errors='coerce')],
             'mdd': [workbench()._cell(v) for v in pd.to_numeric(base.get('權益MDD'), errors='coerce')]
             if '權益MDD' in base else [], 'restarts': None}
    if restarts is not None and not restarts.empty and '淨損益' in restarts:
        chart['restarts'] = [[str(a), workbench()._cell(b)] for a, b in
                             zip(restarts['起日'], pd.to_numeric(restarts['淨損益'], errors='coerce'))]
    table = rows.copy()
    if restarts is not None and not restarts.empty and not table.empty:
        extra = restarts.set_index('窗')[[column for column in ('淨損益', '權益MDD', '窗末強制平倉筆數', '略過原因')
                                          if column in restarts]]
        extra = extra.rename(columns={'淨損益': '重新開始淨損益', '權益MDD': '重新開始MDD'})
        table = table.join(extra, on='窗')
        table['起點差異'] = pd.to_numeric(table['重新開始淨損益'], errors='coerce') - table['淨損益']
    elif table.empty:
        table = restarts.copy()
    if not table.empty and '淨損益' in table and '權益MDD' in table:
        table['窗分數'] = window_scores(table, None, current_weights(draft)).round()
    out['chart'] = chart
    out['table'] = {'columns': [str(c) for c in table.columns], 'rows': _rows(table)}
    return out


def _identity(data, start, end, length, step):
    return [data.get('created_at'), start, end, length, step]


# ------------------------------------------------------------------ 每窗重新開始 (app.run_rolling_restarts)
_result = {}           # 最近一次成功的結果 {'identity', 'rows', 'sha'}；與 Streamlit 版相同只留一份
_job_lock = threading.Lock()
_job = {}


class RestartJob:
    def __init__(self, mode, rolling, identity, windows):
        self.mode, self.rolling, self.identity, self.windows = mode, rolling, identity, windows
        self.state, self.label, self.fraction, self.error = 'running', '等待回測 worker（排隊中的回測完成後開始）', 0., None
        self.stop_requested = False
        self.thread = threading.Thread(target=self.run, name='rolling-restarts', daemon=True)

    def view(self):
        return {'state': self.state, 'label': self.label, 'fraction': self.fraction, 'error': self.error,
                'identity': self.identity, 'mode': self.mode, 'windows': self.windows}

    def progress(self, stage=None, current=None, total=None, **_):
        # 由 worker.execute 呼叫 (已取得 worker)；停止時從這裡中斷，worker 會在進度邊界停下並保留特徵
        if self.stop_requested:
            raise CancelledError('滾動回測已停止')
        if stage == 'heartbeat':
            if self.label.startswith('等待回測 worker'):
                self.label = '準備滾動回測'
            return
        name = service.STAGES.get(stage, stage)
        if total:
            self.fraction = min(1., (current or 0) / total)
            self.label = f'{name} · {current or 0:,}/{total:,}'
        else:
            self.fraction = 0.
            self.label = str(name)

    def run(self):
        bench = workbench()
        try:
            worker = bench.worker()
            workspace, snapshot = bench.paths()
            rolling = {**self.rolling, 'costs': self.rolling.get('costs') or bt_prefs.load_evaluation()['costs']}
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
                result = worker.execute(Path(workspace).resolve(), Path(snapshot).expanduser().resolve(), self.mode,
                                        Path(directory) / 'rolling.log', timeout=3600, progress=self.progress,
                                        rolling=rolling)
        except CancelledError:
            self.state, self.label = 'stopped', '已停止滾動回測'
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            self.state, self.error, self.label = 'error', f'滾動回測未完成：{error}', '滾動回測未完成'
        except Exception as error:  # noqa: BLE001  背景執行緒：任何錯誤都要回報給網頁
            self.state, self.error, self.label = 'error', f'滾動回測未完成：{error}', '滾動回測未完成'
        else:
            _result['value'] = {'identity': self.identity, 'rows': result['rolling'], 'sha': result.get('strategy_sha256')}
            self.state, self.fraction, self.label = 'done', 1., '滾動回測完成'


def job_state():
    job = _job.get('current')
    return job.view() if job is not None else None


def start_restarts(mode, start='', end='', length=3, step=1):
    data, _ = workbench().selected_result(mode)
    if data is None:
        raise ValueError(f'{mode} 尚無回測紀錄')
    s = settings(data, start, end, length, step)
    windows, _ = _windows(s['start'], s['end'], s['length'], s['step'])
    if windows is None:
        raise ValueError(window_problem(s['start'], s['end'], s['length'], s['step'])[0])
    costs = dict((s['equity'] or {}).get('costs') or {})
    costs = {key: costs[key] for key in ('point_value', 'fee', 'tax_pct', 'slippage', 'capital') if key in costs} or None
    if costs is None:
        costs = bt_prefs.load_evaluation()['costs']
    with _job_lock:
        current = _job.get('current')
        if current is not None and current.state == 'running':
            raise ValueError('滾動回測正在執行')
        job = RestartJob(data['mode'], dict(start=s['start'], end=s['end'], length=s['length'], step=s['step'], costs=costs),
                         _identity(data, s['start'], s['end'], s['length'], s['step']), len(windows))
        _job['current'] = job
        job.thread.start()
    return job.view()


def stop_restarts():
    job = _job.get('current')
    if job is None or job.state != 'running':
        return False
    job.stop_requested = True
    job.label = '正在停止滾動回測'
    return True


# ------------------------------------------------------------------ 時間隔離檢查
_checks = {}
_checks_lock = threading.Lock()


def _check_class():
    from parameter_validation import IsolationCheck

    class WebIsolationCheck(IsolationCheck):
        def watch_browser(self):
            # Streamlit 版在全部分頁關閉 30 秒後停止；網站關閉時 (全部分頁關閉後) 由 _stop_all 停止。
            # 不呼叫 parameter_validation.browser_connected：它會載入 Streamlit。
            return

    return WebIsolationCheck


def _stop_all():
    with _checks_lock:
        checks = list(_checks.values())
    for check in checks:
        try:
            if check.view()['state'] == 'running':
                check.stop()
        except Exception:  # noqa: BLE001
            pass
    stop_restarts()


try:  # 結束網站時先停止檢查，免得 ProcessPoolExecutor 等待進行中的模擬
    threading._register_atexit(_stop_all)
except Exception:  # noqa: BLE001
    import atexit
    atexit.register(_stop_all)


def isolation_running():
    '''給「策略驗證」模組：時間隔離檢查是否正在執行'''
    with _checks_lock:
        return any(check.view()['state'] == 'running' for check in _checks.values())


def _validation_running():
    '''「策略驗證」正在執行時不能同時檢查 (與 Streamlit 版相同)；需要該模組提供 running()'''
    try:
        from . import validation
    except ImportError:
        return False
    running = getattr(validation, 'running', None)
    try:
        return bool(running()) if callable(running) else False
    except Exception:  # noqa: BLE001
        return False


def _isolation_costs(data):
    costs = (record_equity(data) or {}).get('costs') or {}
    if not costs:
        costs = dict(bt_prefs.load_evaluation()['costs'])
    return (float(costs.get('point_value') or 1.), float(costs.get('fee') or 0.),
            float(costs.get('tax_pct') or 0.) / 100, float(costs.get('slippage') or 0.))


def _isolation_setup(data, start, end, length):
    import workspace as bt_workspace
    workspace = str(Path(_workspace()).resolve())
    mode = data.get('mode', 'short')
    windows = rolling_windows(start, end, length, length)
    source, _, digest, _ = bt_workspace.read_workspace(workspace)
    return workspace, mode, windows, source, [workspace, mode, start, end, length, digest]


def isolation_state(data, start, end, length):
    try:
        workspace, mode, windows, _, identity = _isolation_setup(data, start, end, length)
    except (OSError, SyntaxError, ValueError, TypeError) as error:
        return {'error': f'無法建立檢查：{error}'}
    with _checks_lock:
        check = _checks.get(workspace)
    out = {'caption': f'{mode} · {start} ～ {end} · {len(windows)} 個不重疊的 {length} 個月窗 · 每窗跑兩次。'
                      '使用目前已儲存的策略與「策略驗證」的並行 worker 設定，記憶體上限同樣是整台電腦 70%。'
                      '比較的是已平倉的扣成本損益與交易筆數。',
           'windows': len(windows), 'status': None, 'result': None, 'stale': False}
    if check is None:
        return out
    value = check.view()
    label = value['stage']
    if value['total']:
        label += f" · 完成 {value['done']:,}/{value['total']:,} · 派工 {value['active']}/{value['workers']}"
        plan = value.get('plan')
        if plan and plan['workers'] < check.requested:
            label += f" · 受「{plan['reason']}」限制"
    if value.get('error'):
        label += f" · {value['error']}"
    out['status'] = {'state': value['state'], 'label': label,
                     'fraction': min(1., value['done'] / value['total']) if value['total'] else 0.}
    if value['state'] == 'running':
        return out
    out['stale'] = getattr(check, 'identity', None) != identity
    out['result'] = isolation_result(check)
    return out


def isolation_result(check):
    from parameter_validation import isolation_table
    skipped = [f"{row['起日']}～{row['迄日']}" for row in check.skipped_windows]
    if not check.results:
        return {'skipped': skipped, 'table': None}
    table = isolation_table(check.results, check.windows)
    different = table.loc[table['結果不同']]
    return {'chips': [{'key': '窗數', 'value': len(table)}, {'key': '結果不同的窗', 'value': len(different)},
                      {'key': '隔離差異合計', 'value': f"{table['隔離差異'].sum():,.0f}"}],
            'failures': len(check.failures), 'failure': str(check.failures[0][1]) if check.failures else '',
            'different': int(len(different)), 'skipped': skipped,
            'table': {'columns': [str(c) for c in table.columns], 'rows': _rows(table)}}


def start_isolation(mode, start='', end='', length=3, step=1):
    data, _ = workbench().selected_result(mode)
    if data is None:
        raise ValueError(f'{mode} 尚無回測紀錄')
    s = settings(data, start, end, length, step)
    if _windows(s['start'], s['end'], s['length'], s['step'])[0] is None:
        raise ValueError(window_problem(s['start'], s['end'], s['length'], s['step'])[0] or '期間設定無效')
    try:
        workspace, mode, windows, source, identity = _isolation_setup(data, s['start'], s['end'], s['length'])
    except (OSError, SyntaxError, ValueError, TypeError) as error:
        raise ValueError(f'無法建立檢查：{error}') from None
    if _validation_running():
        raise ValueError('策略驗證正在執行，請等它完成或停止後再檢查。')
    from parameter_validation import strategy_definition
    with _checks_lock:
        current = _checks.get(workspace)
        if current is not None and current.view()['state'] == 'running':
            raise ValueError('時間隔離檢查正在執行')
        check = _check_class()(workspace, strategy_definition(workspace, source), mode, windows,
                               _isolation_costs(data), bt_prefs.load_validation_workers())
        check.identity = identity
        _checks[workspace] = check
    return True


def stop_isolation():
    workspace = str(Path(_workspace()).resolve())
    with _checks_lock:
        check = _checks.get(workspace)
    if check is None or check.view()['state'] != 'running':
        return False
    check.stop()
    return True


# ------------------------------------------------------------------ 保留期檢驗
def _record_figures(item):
    equity = record_equity(item) or {}
    summary = item.get('Summary') or {}
    months = None
    if equity.get('start') and equity.get('stop'):
        months = max(.5, (pd.Timestamp(equity['stop']) - pd.Timestamp(equity['start'])).days / 30.44)

    def number(key):
        value = pd.to_numeric(pd.Series([summary.get(key)]), errors='coerce').iloc[0]
        return None if pd.isna(value) else float(value)
    net, trades = number('NetProfit'), number('TotalTrade')
    return {'期間': f"{_stamp(equity.get('start'))} ～ {_stamp(equity.get('stop'))}" if equity else '—',
            '月數': months,
            '扣成本淨損益／月': net / months if net is not None and months else None,
            '權益 MDD（% 資金）': number('EquityMDDPct'),
            '勝率 %': number('WinRate'), '盈虧比': number('ProfitRatio'),
            '平倉筆數／月': trades / months if trades is not None and months else None}


def _sha(item):
    return ((item.get('metadata') or {}).get('strategy_version') or {}).get('sha256')


def _shown(name, value):
    if isinstance(value, float):
        return f'{value:,.2f}' if name in ('盈虧比', '月數') else f'{value:,.1f}'
    return '—' if value is None else str(value)


def holdout_view(mode):
    import data as bt_data
    evaluation = bt_prefs.load_evaluation()
    start, end = evaluation['periods'][mode]
    boundary = evaluation['holdout'].get(mode) or ''
    uses = int(evaluation.get('holdout_uses', {}).get(mode, 0))
    out = {'mode': mode, 'start': start, 'end': end, 'holdout': boundary, 'uses': uses}
    if boundary:
        last = (pd.Timestamp(boundary) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        out['period'] = (f'開發期（執行回測）：{start or "資料起點"} ~ {min(end, last) if end else last}　｜　'
                         f'保留期（以保留期回測）：{boundary} ~ {end or "資料終點"}。期間在執行時套用，不需重新初始化。')
    else:
        out['period'] = (f'回測期間：{start or "資料起點"} ~ {end or "資料終點"}。設定保留期起始日後，'
                         '執行回測會自動停在保留期前一天。期間在執行時套用，不需重新初始化。')
        return out
    history = bt_data.history_for_mode(workbench().header(), mode)
    held = [item for item in history if _holdout_run(item)]
    if not held:
        out['pending'] = (f'尚未執行 {mode} 保留期回測。步驟：① 用「執行回測」跑開發期並調整到定案；'
                          '② 儲存後按上方「以保留期回測」；③ 這裡會並排比較兩者。')
        return out
    latest = held[0]
    development = [item for item in history if not _holdout_run(item)]
    same = [item for item in development if _sha(item) and _sha(item) == _sha(latest)]
    reference = same[0] if same else (development[0] if development else None)
    rows = {'保留期': _record_figures(latest)}
    if reference is not None:
        rows = {'開發期': _record_figures(reference), **rows}
    columns = list(rows)
    table = []
    for name in rows['保留期']:
        row = {'項目': name, **{column: _shown(name, rows[column][name]) for column in columns}}
        if reference is not None:
            dev, hold = rows['開發期'][name], rows['保留期'][name]
            row['保留期／開發期'] = (f'{hold / dev:.0%}' if isinstance(dev, float) and isinstance(hold, float) and dev
                                 and name != '期間' and name != '權益 MDD（% 資金）' else '')
        table.append(row)
    if reference is not None:
        columns.append('保留期／開發期')
    notes = [f'保留期已使用 {uses} 次。']
    if reference is None:
        notes.append('找不到開發期紀錄可對照。')
    elif not same:
        notes.append('開發期紀錄的策略版本與保留期不同，比較僅供參考。')
    if uses > 1:
        notes.append('每多看一次保留期再修改策略，它就更不像樣本外；使用次數越少越可信。')
    out['table'] = {'columns': ['項目', *columns], 'rows': table}
    out['note'] = (' '.join(notes) + ' 解讀：保留期每月淨損益明顯低於開發期（例如不到一半）或轉為虧損，'
                   '代表開發期的結果有部分來自貼合過去；MDD 明顯更深則代表風險被低估。')
    return out


def save_periods(mode, start, end, holdout):
    '''寫入 evaluation 偏好，回傳正規化後的值'''
    evaluation = bt_prefs.load_evaluation()
    periods = {**evaluation['periods'], mode: [str(start or '').strip(), str(end or '').strip()]}
    try:
        bt_prefs.save_evaluation({**evaluation, 'periods': periods,
                                  'holdout': {**evaluation['holdout'], mode: str(holdout or '').strip()}})
    except (OSError, ValueError) as error:
        raise ValueError(f'期間未儲存：{error}') from None
    saved = bt_prefs.load_evaluation()
    return {'start': saved['periods'][mode][0], 'end': saved['periods'][mode][1], 'holdout': saved['holdout'][mode]}
