'''② 策略驗證（條件參數 walk-forward）

策略驗證的流程與計算，不載入 Streamlit：
- 依策略區塊與條件代碼找出可調整的數字，建立參數網格（條件限制、等效合併）
- 在背景執行 parameter_validation.Experiment（子程序 worker）；網頁輪詢狀態，可停止
- 結果：參數掃描、樣本外驗證、成交壓力、CSV、所選配置的交易明細與套用至編輯草稿

Streamlit 版以「瀏覽器連線數」判斷網站是否關閉；這裡改用網頁的心跳（任何頁面開著都會送），
所有網頁關閉超過 BROWSER_GRACE 秒就自動停止，與原版相同。
'''
import atexit
import hashlib
import pickle
import threading
import time
from datetime import date
from difflib import unified_diff
from pathlib import Path

import pandas as pd

from .service import workbench  # 先把回測平台的模組資料夾放上 sys.path

import engine_runtime  # noqa: E402
import parameter_validation as pv  # noqa: E402
from parameter_grid import (REASON_CLASS, add_research_guard, class_code, collapse_equivalent,  # noqa: E402
                            combinations, guard_choices, literal_options, parameter_values, replace_literals)
from preferences import load_validation_workers, save_validation_workers  # noqa: E402
from validation import validation_windows  # noqa: E402
from workspace import STRATEGY_CLASSES, read_workspace, replace_strategy_classes  # noqa: E402

METRICS = ['淨損益差', '淨損益', '最大回撤', '交易筆數']
TABLE_PREVIEW = 500


# ------------------------------------------------------------------ 背景實驗
class WebExperiment(pv.Experiment):
    '''Streamlit 的連線檢查換成網頁心跳；其餘與 Experiment 完全相同'''

    def __init__(self, *args):
        self.seen = time.monotonic()  # 必須在父類別啟動監看執行緒之前設定
        self.frame_cache = None
        super().__init__(*args)

    def touch(self):
        self.seen = time.monotonic()

    def watch_browser(self):
        while self.status['state'] == 'running':
            if time.monotonic() - self.seen >= pv.BROWSER_GRACE:
                self.closed_by_browser = True
                self.stop()
                return
            time.sleep(1)


_experiments = {}
_lock = threading.Lock()


def _key(workspace):
    return str(Path(workspace).resolve())


def _workspace():
    return workbench().paths()[0]


def _running(experiment):
    return experiment.view()['state'] == 'running' or experiment.detail.get('state') == 'running'


def active(workspace=None):
    with _lock:
        return _experiments.get(_key(workspace or _workspace()))


def busy():
    '''任何工作區的策略驗證正在執行（滾動評估的時間隔離檢查用來互斥）'''
    with _lock:
        return any(item.view()['state'] == 'running' for item in _experiments.values())


running = busy  # 滾動評估 (gui/workbench/rolling.py) 以 validation.running() 互斥


def heartbeat():
    with _lock:
        for item in _experiments.values():
            item.touch()


def start_experiment(workspace, *args):
    key = _key(workspace)
    with _lock:
        previous = _experiments.get(key)
        if previous and _running(previous):
            raise ValueError('目前已有策略驗證或交易明細處理中')
        if any(item.view()['state'] == 'running' for item in _experiments.values()):
            raise ValueError('另一個策略工作區正在執行批次驗證')
        experiment = WebExperiment(key, *args)
        _experiments[key] = experiment
        return experiment


@atexit.register
def _shutdown():
    for item in list(_experiments.values()):
        try:
            item.stop()
        except Exception:
            pass


# ------------------------------------------------------------------ 設定與網格
def _int(value, low, high, default, label):
    if value in (None, ''):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{label}須為數字') from None
    if number != int(number) or not low <= number <= high:
        raise ValueError(f'{label}須為 {low} 到 {high} 的整數')
    return int(number)


def _float(value, low, high, default, label):
    if value in (None, ''):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{label}須為數字') from None
    if not low <= number <= (high if high is not None else float('inf')):
        raise ValueError(f'{label}須介於 {low} 到 {high}' if high is not None else f'{label}不可小於 {low}')
    return number


def _date(value, fallback):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return fallback


def defaults(mode):
    '''驗證期間的預設值：目前回測紀錄的有效期間，其次引擎設定'''
    data, _ = workbench().selected_result(mode)
    effective = ((data or {}).get('metadata') or {}).get('effective_period') or {}
    settings = engine_runtime.load_settings()
    today = date.today()

    def pick(name, fallback):
        try:
            return date.fromisoformat((effective.get(name) or settings.get(name) or '')[:10])
        except (TypeError, ValueError):
            return fallback

    return {'start': pick('start_date', date(today.year-1, 1, 1)).isoformat(),
            'end': pick('end_date', today).isoformat(),
            'workers': load_validation_workers(), 'kinds': list(REASON_CLASS),
            'hasRecord': data is not None}


def save_workers(workers):
    save_validation_workers(_int(workers, 1, 12, None, '並行 worker 數'))


def _span_text(key):
    return ','.join(map(str, key))


def _span_key(text):
    try:
        parts = tuple(int(part) for part in str(text).split(','))
    except ValueError:
        return None
    return parts if len(parts) == 4 else None


def _research(workspace, source, class_name, reason, draft, guard, out):
    '''欄位研究帶入的特徵與條件；回傳 None 代表需先指定條件代碼'''
    if not draft or Path(str(draft.get('workspace') or '')).resolve() != Path(workspace).resolve():
        return source
    from research_features import python_features, strategy_feature_preview
    conditions, names = list(draft.get('conditions') or []), list(draft.get('names') or [])
    info = {'caption': f"來自欄位研究 · {draft.get('field')} · {draft.get('scale')} · {len(conditions)} 項條件",
            'guards': [], 'guard': None, 'needCode': False}
    out['research'] = info
    if conditions:
        guards = guard_choices(source, class_name, reason)
        if not guards:
            info['needCode'] = True
            return None
        keys = list(guards)
        choice = _span_key(guard) if _span_key(guard) in guards else keys[-1]
        info['guards'] = [[_span_text(key), guards[key]] for key in keys]
        info['guard'] = _span_text(choice)
        signal = '_research_match_'+hashlib.sha256(
            repr((conditions, draft.get('match'), draft.get('scale'))).encode()).hexdigest()[:10]
        source = add_research_guard(source, choice, signal)
    config = class_code(source, 'StrategyConfig')
    if names:
        # ① 送來的是可 JSON 傳遞的描述：快速算式為程式字串，Python 特徵需還原成 python_features 物件
        spec = draft.get('program')
        if isinstance(spec, dict):
            spec = (python_features(spec.get('functions') or '', spec.get('assignments') or '')
                    if spec.get('kind') == 'python' else spec.get('code'))
        config, _ = strategy_feature_preview(config, names, spec, draft.get('scale'))
    if conditions:
        functions = ('from trader.backtester.analysis.results.filters import apply_filters\n'
                     'def research_matches(frame, conditions, match):\n'
                     '    frame = frame.reset_index(drop=True)\n'
                     '    return frame.index.isin(apply_filters(frame, conditions, match).index).astype(int)')
        assignments = f"df[{signal!r}] = research_matches(df, {conditions!r}, {draft.get('match')!r})"
        program = python_features(functions, assignments)
        config, _ = strategy_feature_preview(config, [signal], program, draft.get('scale'))
    classes = {name: class_code(source, name) for name in STRATEGY_CLASSES}
    return replace_strategy_classes(source, {**classes, 'StrategyConfig': config}, workspace)


def _bad_part(row, message):
    '''parameter_values 的錯誤對應到哪一個輸入框'''
    if row['discrete'].strip():
        return 'discrete'
    if message.startswith('參數須為有限數字'):
        for part in ('start', 'end', 'step'):
            try:
                number = float(str(row[part]).strip())
            except ValueError:
                return part
            if number != number or abs(number) == float('inf'):
                return part
        return 'start'
    if message.startswith('下限須小於等於上限'):
        try:
            if float(row['step']) <= 0:
                return 'step'
        except ValueError:
            return 'step'
        return 'end'
    return 'step'  # 單一參數最多 N 個候選值


def _grid(candidate, class_name, reason, selections, out):
    '''參數網格：回傳 (keys, 實跑組合, 排除數) 或 None'''
    options = literal_options(candidate, class_name, reason)
    if not options:
        out['literalsInfo'] = '找不到可調整的數字。請確認條件代碼，或清空代碼以檢視整個策略區塊。'
        return None
    scope = hashlib.sha256(repr((class_name, reason, options)).encode()).hexdigest()[:12]
    order = list(options)

    def label(key):
        item = options[key]
        return f"P{order.index(key)+1} · {item['value']} ｜ L{item['line']}:{item['column']+1} · {item['context']}"

    out['scope'] = scope
    out['literals'] = [{'key': _span_text(key), 'label': label(key), 'value': options[key]['value']} for key in order]
    chosen = (selections or {}).get(scope) or {}
    keys = []
    for text in chosen.get('keys') or []:
        key = _span_key(text)
        if key in options and key not in keys:
            keys.append(key)
    out['keys'] = [_span_text(key) for key in keys]
    params = chosen.get('params') or {}
    values, rows_out = [], []
    out['params'] = rows_out
    for index, key in enumerate(keys):
        original = options[key]['value']
        given = params.get(_span_text(key)) or {}
        row = {'key': _span_text(key), 'title': f'參數 {index+1} · {label(key)}',
               'start': str(given.get('start', original)), 'end': str(given.get('end', original)),
               'step': str(given.get('step', '1')), 'discrete': str(given.get('discrete', ''))}
        rows_out.append(row)
        try:
            values.append(parameter_values(row['start'], row['end'], row['step'], row['discrete'], original))
        except ValueError as error:
            out['gridError'] = str(error)
            out['gridField'] = {'key': row['key'], 'part': _bad_part(row, str(error))}
            return None
    if not keys:
        return None
    pairs = [(a, b) for a in range(len(keys)) for b in range(len(keys)) if a != b]
    out['pairs'] = [[a, b, f'參數 {a+1} < 參數 {b+1}'] for a, b in pairs]
    signature = '|'.join(out['keys'])
    rules = [tuple(rule) for rule in (chosen.get('rules') or [])
             if chosen.get('rulesFor') == signature and isinstance(rule, list) and tuple(rule) in pairs]
    out['rules'] = [list(rule) for rule in rules]
    try:
        total, rows = combinations(values, rules)
        effective = collapse_equivalent(candidate, class_name, reason, keys, rows)
    except ValueError as error:
        out['gridError'] = str(error)
        # 網格過大：指向候選值最多的參數的步長
        widest = max(range(len(values)), key=lambda position: len(values[position]))
        out['gridField'] = {'key': out['keys'][widest], 'part': 'discrete' if rows_out[widest]['discrete'].strip() else 'step'}
        return None
    if not effective:
        out['gridError'] = '參數大小限制排除了全部組合，請調整限制或參數範圍。'
        out['gridField'] = {'key': None, 'part': 'rules'}
    out['gridCaption'] = (f'原始 {total:,} 組 · 條件排除 {total-len(rows):,} 組 · 等效合併 {len(rows)-len(effective):,} 組'
                          f' · 每窗實跑 {len(effective):,} 組')
    if len(effective) < len(rows):
        out['gridNote'] = '等效區間每組選一個代表值，原參數的基準回測另行保留。'
    return keys, effective, total-len(effective)


def _context(mode, form):
    '''執行設定的全部計算；底線開頭的欄位只給 start() 用'''
    workspace = _workspace()
    source, _, digest, _ = read_workspace(workspace)
    kind = form.get('kind') if form.get('kind') in REASON_CLASS else list(REASON_CLASS)[0]
    class_name, reason = REASON_CLASS[kind], str(form.get('reason') or '').strip()
    out = {'kind': kind, 'reason': reason, 'hash': digest, 'mode': mode, 'research': None}
    baseline = pv.strategy_definition(workspace, source)
    candidate = _research(workspace, source, class_name, reason, form.get('research'), form.get('guard'), out)
    if candidate is None:
        out['canRun'] = False
        out['blocked'] = {'message': '請先指定要套用研究條件的進出場代碼，例如 c2。', 'field': 'reason'}
        return out
    grid = _grid(candidate, class_name, reason, form.get('selections'), out)
    fallback = defaults(mode)
    start = _date(form.get('start'), date.fromisoformat(fallback['start']))
    end = _date(form.get('end'), date.fromisoformat(fallback['end']))
    out['start'], out['end'] = start.isoformat(), end.isoformat()
    parsed = {}
    for field, parse, low, high, default, label in (
            ('train', _int, 1, 60, 6, '樣本內月數'), ('test', _int, 1, 60, 3, '樣本外月數'),
            ('point', _float, .01, None, 1., '每點金額'), ('fee', _float, 0., None, 0., '單邊手續費'),
            ('tax', _float, 0., 100., 0., '單邊稅率'), ('slip', _float, 0., None, 0., '單邊滑價'),
            ('extra', _float, 0., None, 1., '壓力情境額外單邊滑價'), ('delay', _int, 1, 100, 1, '延後成交棒數')):
        try:
            parsed[field] = parse(form.get(field), low, high, default, label)
        except ValueError as error:
            # 欄位錯誤不擋住整個設定區（Streamlit 版的數字框不會讓值超出範圍）；執行時跳到該欄位
            out.setdefault('fieldError', {'field': field, 'message': str(error)})
            parsed[field] = default
    try:
        _int(form.get('workers'), 1, 12, 1, '並行 worker 數')
    except ValueError as error:
        out['workersError'] = str(error)
    train, test, point, fee, tax, slippage, extra, delay = (
        parsed[name] for name in ('train', 'test', 'point', 'fee', 'tax', 'slip', 'extra', 'delay'))
    options = dict(start=start.isoformat(), end=end.isoformat(), train_months=train, test_months=test,
                   costs=(point, fee, tax/100, slippage), delay=delay, extra_slippage=extra)
    try:
        periods = validation_windows(options, max_windows=None)
    except ValueError as error:
        periods = []
        out['windowsInfo'] = str(error)
        out['windowsField'] = 'train' if '月數' in str(error) else 'start'
    if periods:
        message = f'依日期排出 {len(periods):,} 窗，讀取資料後確認可執行窗數'
        if grid and grid[1]:
            message += f' · 最多 {len(periods)*(len(grid[1])+7):,} 次模擬（含基準與壓力情境）'
        out['windows'] = message
    experiment = active(workspace)
    out['canRun'] = bool(periods and grid and grid[1] and not out.get('fieldError')
                         and not (experiment is not None and _running(experiment)))
    out['blocked'] = _blocked(out, grid, periods)
    out.update(_workspace=workspace, _baseline=baseline, _candidate=candidate, _grid=grid, _options=options)
    return out


def _blocked(out, grid, periods):
    '''無法執行的第一個原因：{'message', 'field'}；field 為網頁要跳到的位置（沒有則 None）'''
    if out.get('fieldError'):
        return dict(out['fieldError'])
    if out.get('literalsInfo'):
        return {'message': out['literalsInfo'], 'field': 'reason'}
    if out.get('gridError'):
        located = out.get('gridField') or {}
        return {'message': out['gridError'], 'field': 'param', **located}
    if not grid:
        return {'message': '請先選取要測試的參數位置。', 'field': 'literals'}
    if not periods:
        return {'message': out.get('windowsInfo') or '驗證期間無法排出任何窗。', 'field': out.get('windowsField') or 'start'}
    return None


def plan(mode, form):
    '''設定區的即時內容：可選的參數位置、網格組數、視窗數、能否執行'''
    try:
        out = _context(mode, form)
    except (OSError, RuntimeError, SyntaxError, ValueError) as error:
        return {'fatal': str(error), 'canRun': False}
    return {key: value for key, value in out.items() if not key.startswith('_')}


def start(mode, form):
    try:
        context = _context(mode, form)
    except (OSError, RuntimeError, SyntaxError) as error:
        raise ValueError(str(error)) from error
    experiment = active(context.get('_workspace'))
    if experiment is not None and _running(experiment):
        raise ValueError('目前已有策略驗證或交易明細處理中')
    if not context.get('canRun'):
        raise ValueError((context.get('blocked') or {}).get('message') or '請先選取要測試的參數並確認驗證期間')
    workers = _int(form.get('workers'), 1, 12, load_validation_workers(), '並行 worker 數')
    keys, rows, skipped = context['_grid']
    options = {**context['_options'], 'skipped_per_window': skipped, 'workspace_hash': context['hash']}
    start_experiment(context['_workspace'], context['_baseline'], context['_candidate'], keys, rows, mode,
                     options, workers)
    return status()


def stop():
    experiment = active()
    if experiment is not None:
        experiment.stop()


# ------------------------------------------------------------------ 狀態
def label_values(values):
    return '固定基準' if values is None else ' / '.join(str(value) for value in values)


def trial_label(trial):
    return f'第 {trial.fold} 窗 · {trial.phase} · {trial.scenario} · {label_values(trial.values)}'


def status():
    '''狀態列的內容；同時當作網頁心跳'''
    heartbeat()
    experiment = active()
    if experiment is None:
        return {'experiment': None, 'busy': busy()}
    value = experiment.view()
    running = value['state'] == 'running'
    seconds = time.monotonic()-experiment.started if running else value.get('seconds', 0)
    if value['total']:
        label = (f"{value['stage']} · 完成 {value['done']:,}/{value['total']:,} · 跳過 {value['skipped']:,}"
                 f" · 失敗 {value['errors']:,} · 派工 {value['active']}/{value['workers']}（設定 {experiment.requested}）")
        plan_ = value.get('plan')
        if plan_ and plan_['workers'] < experiment.requested:
            memory = (f"，每個約 {plan_['footprint']/2**30:.1f} GB，可用 {plan_['available']/2**30:.1f}／{plan_['total']/2**30:.0f} GB"
                      if plan_.get('total') else '')
            label += f" · 受「{plan_['reason']}」限制{memory}"
    else:
        label = f"{value['stage']} · 設定 {experiment.requested} 個 worker"
    result = {'experiment': experiment.id, 'state': value['state'], 'mode': experiment.mode,
              'label': label+f' · 已用 {seconds:.1f} 秒',
              'fraction': min(1., value['done']/value['total']) if value['total'] else 0.,
              'error': value.get('error'), 'busy': busy(),
              'version': f"{experiment.id}:{value['state']}:{len(experiment.rows)}"}
    coverage = value.get('coverage')
    if coverage is not None:
        available = f"{coverage['start']}～{coverage['end']}" if coverage['start'] else '沒有日盤資料'
        missing = coverage['planned']-coverage['eligible']
        result['coverage'] = (f"{experiment.mode} 資料的交易日 {available} · 可執行 {coverage['eligible']}/{coverage['planned']} 窗"
                              + (f' · 資料不足跳過 {missing} 窗' if missing else ''))
        if missing and not running:
            result['skipped'] = _table(pd.DataFrame(coverage['skipped']))
    detail = experiment.detail
    if detail:
        result['detail'] = {'state': detail.get('state'), 'error': detail.get('error'), 'token': detail.get('token'),
                            'index': _index(experiment, detail.get('trial')),
                            'label': label_values(detail['trial'].values) if detail.get('trial') else ''}
    return result


def _index(experiment, trial):
    for index, (item, _) in enumerate(experiment.results or ()):
        if item == trial:
            return index
    return None


# ------------------------------------------------------------------ 結果
def _cell(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return str(value)
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float):
        return value if value == value and abs(value) != float('inf') else None
    return value if isinstance(value, (int, str, bool)) else str(value)


def _table(frame):
    return {'columns': [str(column) for column in frame.columns],
            'rows': [[_cell(value) for value in row] for row in frame.itertuples(index=False, name=None)]}


def results_frame(pairs):
    baselines = {(trial.fold, trial.phase, trial.scenario): row['淨損益']
                 for trial, row in pairs if trial.values is None}
    return pd.DataFrame([
        {'視窗': trial.fold, '期間': trial.phase, '情境': trial.scenario,
         '起日': trial.window[0], '迄日': trial.window[1],
         '配置': label_values(trial.values), '基準': trial.values is None,
         **({f'參數 {i+1}': value for i, value in enumerate(trial.values)} if trial.values else {}),
         **row, '淨損益差': row['淨損益']-baselines.get((trial.fold, trial.phase, trial.scenario), float('nan'))}
        for trial, row in pairs
    ])


def _finished(experiment):
    if experiment is None or experiment.view()['state'] == 'running' or not experiment.results:
        return None
    if experiment.frame_cache is None or experiment.frame_cache[0] is not experiment.results:
        experiment.frame_cache = (experiment.results, results_frame(experiment.results))
    return experiment.frame_cache[1]


def _grid_chart(training, experiment, choice, out):
    '''網格圖：回傳選定的樣本內視窗'''
    folds = sorted(training['視窗'].unique())
    fold = next((item for item in folds if str(item) == str(choice.get('fold'))), folds[0])
    metric = choice.get('metric') if choice.get('metric') in METRICS else METRICS[0]
    out.update(folds=[_cell(item) for item in folds], fold=_cell(fold), metric=metric, metrics=METRICS)
    plotted = training[(training['視窗'] == fold) & ~training['基準']]
    if plotted.empty:
        return fold
    axes = [f'參數 {index+1}' for index in range(len(experiment.keys))]
    out['axes'] = axes
    base = training[(training['視窗'] == fold) & training['基準']]
    if not base.empty:
        out['baseline'] = f"固定基準淨損益 {base.iloc[0]['淨損益']:,.2f}"
    if len(axes) == 1:
        out['chart'] = {'kind': 'line', 'x': axes[0], 'y': metric,
                        'points': [[_cell(a), _cell(b)] for a, b in zip(plotted[axes[0]], plotted[metric])]}
        return fold
    x = choice.get('x') if choice.get('x') in axes else axes[0]
    names = [name for name in axes if name != x]
    y = choice.get('y') if choice.get('y') in names else names[0]
    out.update(x=x, y=y)
    slices, chosen = [], choice.get('slices') or {}
    for name in [name for name in axes if name not in (x, y)]:
        if plotted.empty:
            return fold
        options = sorted(plotted[name].dropna().unique())
        value = next((item for item in options if str(_cell(item)) == str(chosen.get(name))), options[0])
        slices.append({'name': name, 'options': [_cell(item) for item in options], 'value': _cell(value)})
        plotted = plotted[plotted[name] == value]
    out['slices'] = slices
    matrix = plotted.groupby([y, x], sort=True)[metric].first().unstack(x)
    out['chart'] = {'kind': 'heat', 'x': x, 'y': y, 'metric': metric,
                    'xs': [_cell(item) for item in matrix.columns], 'ys': [_cell(item) for item in matrix.index],
                    'z': [[_cell(item) for item in row] for row in matrix.to_numpy().tolist()]}
    return fold


def results(choice):
    '''結果與動作的資料。choice：fold、metric、x、y、slices、group'''
    experiment = active()
    if experiment is None:
        return {'empty': True}
    frame = _finished(experiment)
    if frame is None:
        failure = experiment.failures[0][1] if experiment.failures and experiment.view()['state'] != 'running' else None
        return {'empty': True, 'failure': failure}
    out = {'empty': False, 'experiment': experiment.id, 'mode': experiment.mode}
    training = frame[frame['期間'] == '樣本內']
    if not training.empty:
        fold = _grid_chart(training, experiment, choice, out)
        window = training[training['視窗'] == fold]
        out['training'] = _table(window.head(TABLE_PREVIEW))
        out['trainingCount'] = len(window)
    held_out = frame[frame['期間'] == '樣本外']
    report = held_out[held_out['情境'] == '基準成本']
    out['outOfSample'] = _table(report) if not report.empty else None
    candidate = held_out[~held_out['基準']]
    if not candidate.empty:
        summary = candidate.groupby('情境', sort=False)['淨損益差'].agg(['sum', 'min', 'count']).reset_index()
        summary.columns = ['情境', '合計損益差', '最差窗損益差', '有效窗數']
        out['stress'] = _table(summary)
        configurations = (candidate[candidate['情境'] == '基準成本'].groupby('配置', sort=False)['視窗']
                          .count().rename('入選窗數').reset_index().sort_values('入選窗數', ascending=False))
        out['stability'] = _table(configurations)
        pairs, neighbors = experiment.results, []
        for trial, _ in pairs:
            if trial.phase != '樣本外' or trial.scenario != '基準成本' or trial.values is None:
                continue
            rows = [(item, row) for item, row in pairs if item.fold == trial.fold and item.phase == '樣本內']
            baseline = next((row['淨損益'] for item, row in rows if item.values is None), None)
            nearby = pv.neighborhood(trial.values, rows)
            if baseline is not None:
                neighbors.append({'視窗': trial.fold, '選中配置': label_values(trial.values),
                                  '相鄰配置數': len(nearby),
                                  '相鄰配置優於基準數': sum(value > baseline for value in nearby),
                                  '相鄰配置最小損益差': min(nearby)-baseline if nearby else None})
        if neighbors:
            out['neighbors'] = _table(pd.DataFrame(neighbors))
    if experiment.failures:
        out['failures'] = _table(pd.DataFrame([{'視窗': trial.fold, '配置': label_values(trial.values), '錯誤': error}
                                               for trial, error in experiment.failures]))
    # 選取驗證結果：先選「視窗 · 期間 · 情境」，再選配置（與原版單一選單的選項相同，只是分兩層）
    groups = list(dict.fromkeys((trial.fold, trial.phase, trial.scenario) for trial, _ in experiment.results))
    out['groups'] = [f'第 {fold} 窗 · {phase} · {scenario}' for fold, phase, scenario in groups]
    group = choice.get('group')
    group = group if isinstance(group, int) and 0 <= group < len(groups) else 0
    out['group'] = group
    out['trials'] = [[index, label_values(trial.values), trial.values is None]
                     for index, (trial, _) in enumerate(experiment.results)
                     if (trial.fold, trial.phase, trial.scenario) == groups[group]]
    return out


def locate(index):
    '''結果索引所在的組別（網頁從表格點選時用）'''
    experiment = active()
    if experiment is None or not experiment.results or not 0 <= index < len(experiment.results):
        return None
    trial = experiment.results[index][0]
    groups = list(dict.fromkeys((item.fold, item.phase, item.scenario) for item, _ in experiment.results))
    return groups.index((trial.fold, trial.phase, trial.scenario))


def csv_bytes():
    frame = _finished(active())
    if frame is None:
        raise ValueError('沒有可下載的驗證結果')
    return frame.to_csv(index=False).encode('utf-8-sig')


def _trial(index):
    experiment = active()
    if experiment is None or experiment.results is None or experiment.view()['state'] == 'running':
        raise ValueError('沒有已完成的策略驗證')
    try:
        index = int(index)
        if index < 0:
            raise IndexError
        return experiment, experiment.results[index][0]
    except (TypeError, ValueError, IndexError):
        raise ValueError('找不到所選的驗證結果') from None


def preview(index):
    '''「預覽套用至編輯區」：目前已儲存腳本 → 實驗配置的 diff'''
    experiment, trial = _trial(index)
    if trial.values is None:
        raise ValueError('固定基準沒有參數可套用')
    before = read_workspace(experiment.workspace)[0]
    updated = replace_literals(experiment.candidate, experiment.keys, trial.values)
    change = ''.join(unified_diff(before.splitlines(True), updated.splitlines(True), fromfile='目前腳本', tofile='實驗配置'))
    return {'diff': change or '相同配置', 'label': trial_label(trial)}


def apply(index):
    '''「套用至編輯草稿」：回傳五個類別的程式碼，由網頁放進編輯器草稿（不寫入腳本）'''
    experiment, trial = _trial(index)
    if trial.values is None:
        raise ValueError('固定基準沒有參數可套用')
    if read_workspace(experiment.workspace)[2] != experiment.options['workspace_hash']:
        raise ValueError('實驗開始後策略腳本已變更。請以目前版本重新驗證。')
    updated = replace_literals(experiment.candidate, experiment.keys, trial.values)
    return {'classes': {name: class_code(updated, name) for name in STRATEGY_CLASSES}}


def request_detail(index):
    experiment, trial = _trial(index)
    if experiment.detail.get('state') == 'running':
        raise ValueError('交易明細處理中')
    experiment.request_detail(trial)
    return status()


# ------------------------------------------------------------------ ③ 回測結果分析用
_detail_cache = {}


def _read_detail(path, token):
    if token not in _detail_cache:
        with Path(path).open('rb') as handle:
            value = pickle.load(handle)
        _detail_cache.clear()  # 只留一份（與原版 max_entries=1 相同）
        _detail_cache[token] = value
    return _detail_cache[token]


def trial_result(trial: dict) -> dict | None:
    '''策略驗證試驗的回測結果。

    參數 trial：網頁 GUI.go('trades', {trial:{experiment, key, label}}) 帶的物件；
    `experiment` 為實驗 id，`key` 為交易明細的 token（label 只供顯示，不檢查）。

    回傳 None 的情況（③ 應顯示原本選取的回測紀錄，並可提示「這次驗證結果已不存在」）：
    目前工作區沒有實驗、實驗 id 不同（已被新的驗證取代）、交易明細尚未完成／失敗、或 token 不符
    （之後又對別的配置按了「查看交易與 KBar」）。

    回傳 dict（與快照 data 同形，但 K 棒直接內含、沒有 bars_file）：
    - 'Records'：DataFrame，所選配置在該視窗（window）重跑的交易明細（引擎原始輸出，未扣驗證成本）
    - 'Summary'：dict，引擎的 Summary
    - 'KBars_short' / 'KBars_long'：dict[scale → DataFrame]；只有實驗 mode 那一邊有資料，另一邊是 {}
    - 'created_at'：'validation-<token>'（可當快取鍵，與一般紀錄的時間戳不會重複）
    - 'mode'：'short' 或 'long'（實驗的模式）
    - '_validation_trial'：配置標籤，例如 '5 / 20' 或 '固定基準'；③ 顯示「策略驗證 · {此值}」
    - '_bars_identity'：('validation', token)
    沒有 'metadata'、'history_available'、'bars_file'、權益曲線等欄位。
    讀檔結果快取一份（同 token 重複呼叫不會重讀）；回傳的是同一份物件，請勿就地修改。
    '''
    if not isinstance(trial, dict):
        return None
    experiment = active()
    if experiment is None or experiment.id != trial.get('experiment'):
        return None
    detail = experiment.detail
    if detail.get('state') != 'done' or detail.get('token') != trial.get('key'):
        return None
    return {**_read_detail(detail['path'], detail['token']), 'created_at': 'validation-'+detail['token'],
            'mode': experiment.mode, '_validation_trial': label_values(detail['trial'].values),
            '_bars_identity': ('validation', detail['token'])}
