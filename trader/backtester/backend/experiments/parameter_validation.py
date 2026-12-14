"""Run isolated parameter experiments without publishing backtest snapshots."""
import ast
from concurrent.futures import CancelledError, FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
import tempfile
from threading import Lock, Thread
import time
from types import ModuleType
from uuid import uuid4

import pandas as pd

import engine_runtime
from data import ROOT
from exposure import label_sessions, local_times
from parameter_grid import REASON_CLASS, replace_literals
from runner import simulation_progress, strategy_package
from strategy_loader import strategy_tree
from validation import truncate_source, validation_windows


def strategy_definition(workspace, source):
    return ast.unparse(strategy_tree(Path(workspace), source))


@lru_cache(maxsize=16)
def compiled(workspace, source):
    feature_tree = [node for node in ast.parse(source).body if not (
        isinstance(node, ast.ClassDef) and node.name in REASON_CLASS.values())]
    feature_code = ast.dump(ast.Module(body=feature_tree, type_ignores=[]))
    return compile(source, workspace, 'exec'), hashlib.sha256(feature_code.encode()).hexdigest()


def config_class(workspace, source):
    path = Path(workspace)
    package, root = strategy_package(path)
    for folder in (ROOT, root, path.parent):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    code, key = compiled(workspace, source)
    module = ModuleType('__parameter_validation__')
    module.__dict__.update(__file__=workspace, __package__=package)
    sys.modules[module.__name__] = module
    exec(code, module.__dict__)
    return module.StrategyConfig, key


def prepare_inputs(directory, workspace, source, mode, settings, periods, comparison):
    config, _ = config_class(workspace, source)
    other, _ = config_class(workspace, comparison)
    engine = engine_runtime.create_engine(settings)
    scales = set(engine._get_kbar_scales(config))
    if set(engine._get_kbar_scales(other)) != scales:
        raise ValueError('基準與實驗策略需使用相同的 K 線週期')
    engine._ensure_datasets(config)
    raw = engine.data_short, engine.data_long
    trading = trading_days(engine, config, raw[0 if mode == 'short' else 1])
    bounds, skipped = covered_windows(trading, periods)
    coverage = {'planned': len(periods), 'eligible': len(bounds), 'skipped': skipped,
                'start': trading.index[0].date().isoformat() if len(trading) else None,
                'end': trading.index[-1].date().isoformat() if len(trading) else None}
    if not bounds:
        return bounds, 0, coverage
    return bounds, write_inputs(directory, engine, mode, raw, max(test[1] for _, _, test in bounds)), coverage


def trading_days(engine, config, source):
    """First and last bar of every day-session date in the selected dataset."""
    selected = engine._normalize_kbars(source)
    primary = selected[engine._get_primary_scale(config, selected)] if selected else pd.DataFrame()
    times = local_times(primary['Time']) if 'Time' in primary else pd.DatetimeIndex([])
    labels = label_sessions(times, ())
    days = labels.loc[labels.session.eq('日盤'), 'date'].dropna()
    sessions = label_sessions(times, days).assign(time=times).dropna(subset=['date'])
    return sessions.groupby('date').time.agg(['min', 'max'])


def write_inputs(directory, engine, mode, raw, cutoff):
    """Only the selected mode's data, truncated at the last window, goes to the workers."""
    # The engine prepares features for both modes: the other one gets a short head
    # of the same data instead of the whole second dataset.
    used = truncate_source(raw[0 if mode == 'short' else 1], cutoff)
    other = placeholder_source(used)
    raw = (used, other) if mode == 'short' else (other, used)
    with (Path(directory)/'inputs.pkl').open('wb') as handle:
        pickle.dump((engine.account_name, engine.data_path, raw), handle, protocol=pickle.HIGHEST_PROTOCOL)
    return estimate_footprint(raw)


def prepare_windows(directory, workspace, source, mode, settings, windows):
    """Inputs for the isolation check: plain windows without an in/out-of-sample split."""
    config, _ = config_class(workspace, source)
    engine = engine_runtime.create_engine(settings)
    engine._ensure_datasets(config)
    raw = engine.data_short, engine.data_long
    trading = trading_days(engine, config, raw[0 if mode == 'short' else 1])
    bounds, skipped = [], []
    for index, (left, right) in enumerate(windows, 1):
        left, right = pd.Timestamp(left), pd.Timestamp(right)
        days = trading.loc[(trading.index >= left) & (trading.index < right)]
        last = right-pd.Timedelta(days=1)
        if days.empty or days.index[0] > left+pd.Timedelta(days=7) or days.index[-1] < last-pd.Timedelta(days=7):
            skipped.append({'窗': index, '起日': left.date().isoformat(), '迄日': last.date().isoformat(),
                            '原因': '資料未涵蓋整個窗'})
            continue
        bounds.append((index, (days['min'].min(), days['max'].max())))
    if not bounds:
        return bounds, 0, skipped
    return bounds, write_inputs(directory, engine, mode, raw, max(window[1] for _, window in bounds)), skipped


def copy_source(source):
    if isinstance(source, dict):
        return {key: frame.copy() for key, frame in source.items()}
    return source.copy()


PLACEHOLDER_ROWS = 20_000
# Measured on TX 1T with ~60 features at the last (largest) window: peak worker RSS
# was 3.1 GB for short (0.79M bars) and 8.4 GB for long (2.13M bars), i.e. ~3.4 KB
# per prepared bar (feature frame, per-bar trade dicts, records) beyond the raw frames.
BYTES_PER_BAR = 3800
WORKER_BASE = 600*1024**2


def placeholder_source(source):
    if isinstance(source, dict):
        return {key: placeholder_source(frame) for key, frame in source.items()}
    return source.head(PLACEHOLDER_ROWS).copy()


def estimate_footprint(raw):
    frames = [frame for value in raw for frame in (value.values() if isinstance(value, dict) else [value])]
    return int(sum(frame.memory_usage(deep=True).sum()*2 + len(frame)*BYTES_PER_BAR for frame in frames)) + WORKER_BASE


def covered_windows(trading, periods):
    bounds, skipped = [], []
    for index, (start, turn, end) in enumerate(periods, 1):
        window = []
        for phase, left, right in [('樣本內', start, turn), ('樣本外', turn, end)]:
            days = trading.loc[(trading.index >= left) & (trading.index < right)]
            last = right-pd.Timedelta(days=1)
            if days.empty:
                reason = '區間內沒有日盤交易日'
            elif days.index[0] > left+pd.Timedelta(days=7) or days.index[-1] < last-pd.Timedelta(days=7):
                reason = f'區間內只有 {days.index[0]:%Y-%m-%d} 至 {days.index[-1]:%Y-%m-%d} 的交易日'
            else:
                window.append((days['min'].min(), days['max'].max()))
                continue
            skipped.append({'視窗': index, '期間': phase, '起日': left.date().isoformat(),
                            '迄日': last.date().isoformat(), '原因': reason})
        if len(window) == 2:
            bounds.append((index, *window))
    return bounds, skipped


MAX_WORKERS = 12          # worker processes (one thread each)
MEMORY_LIMIT = .70        # share of physical memory the whole system may use


def memory_status():
    """(total, available) physical memory in bytes, or (None, None) when unknown."""
    try:
        if os.name == 'nt':
            import ctypes
            fields = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)]
            fields += [(name, ctypes.c_ulonglong) for name in
                       ('total', 'available', 'page', 'available_page', 'virtual', 'available_virtual', 'extended')]
            status_type = type('MemoryStatus', (ctypes.Structure,), {'_fields_': fields})
            status = status_type()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total, status.available
        else:
            page = os.sysconf('SC_PAGE_SIZE')
            return os.sysconf('SC_PHYS_PAGES')*page, os.sysconf('SC_AVPHYS_PAGES')*page
    except (AttributeError, OSError, ValueError):
        pass
    return None, None


def memory_budget(total, available):
    """Bytes new workers may take before the system passes MEMORY_LIMIT."""
    return available - (1-MEMORY_LIMIT)*total


def worker_plan(requested, footprint, trials=None):
    """Workers to start and which limit decided it."""
    total, available = memory_status()
    limits = {'設定': requested, '執行緒上限': min(MAX_WORKERS, os.cpu_count() or 1)}
    if trials is not None:
        limits['每批參數組數'] = trials
    if total is not None:
        limits['記憶體 70%'] = int(max(0., memory_budget(total, available))//max(1, footprint))
    reason = min(limits, key=lambda name: (limits[name], name != '設定'))
    workers = max(1, min(limits.values()))
    return {'workers': workers, 'reason': reason, 'footprint': footprint,
            'total': total, 'available': available}


def worker_count(requested, footprint):
    return worker_plan(requested, footprint)['workers']


BROWSER_GRACE = 30   # seconds without any open page before a website run stops


def memory_pressure():
    total, available = memory_status()
    return total is not None and memory_budget(total, available) < 0


@dataclass(frozen=True)
class Trial:
    fold: int
    phase: str
    scenario: str
    values: tuple | None
    window: tuple
    costs: tuple
    delay: int = 0
    isolated: bool = True   # features only from bars up to the window's end


def calculate_metrics(records, costs, bars=None, window=None):
    """淨損益 (已實現、扣成本) 與最大回撤。

    有 K 棒時，最大回撤用全站統一的權益 MDD 定義 (equity.drawdown_profile)：逐根 K 棒計價，含持倉中的浮動虧損
    (多單用低點、空單用高點)，高點不低於 0 (資金設 0，所以是金額)。沒有 K 棒時退回已實現淨損益的回撤。
    """
    point, fee, tax, slippage = costs
    if records.empty:
        return {'淨損益': 0., '最大回撤': 0., '交易筆數': 0}
    drawdown = None
    if bars is not None and len(bars):
        from equity import drawdown_profile, equity_curve, mode_side
        start, stop = window if window is not None else (None, None)
        curve = equity_curve(records, bars, dict(point_value=point, fee=fee, tax_pct=tax*100, slippage=slippage, capital=0.),
                             side=mode_side(records), start=start, stop=stop)
        if not curve.empty:
            drawdown = float(min(0., drawdown_profile(curve, 0.)[1].min()))
    opened = records.qty*(fee + point*(slippage + records.entry_price.abs()*tax))
    closed = records.qty*(fee + point*(slippage + records.exit_price.abs()*tax))
    events = pd.concat([
        pd.Series(-opened.to_numpy(), index=local_times(records.open_Time)),
        pd.Series((point*records.profit-closed).to_numpy(), index=local_times(records.close_Time)),
    ]).groupby(level=0).sum().sort_index()
    balance = events.cumsum()
    if drawdown is None:
        drawdown = float((balance-balance.cummax().clip(lower=0)).min())
    return {'淨損益': float(balance.iloc[-1]), '最大回撤': drawdown, '交易筆數': len(records)}


class TrialEngine:
    def __init__(self, directory, workspace, mode, baseline, candidate, keys, stop):
        self.directory, self.workspace, self.mode = Path(directory), workspace, mode
        self.baseline, self.candidate, self.keys, self.stop = baseline, candidate, keys, stop
        self.engine = self.prepared = None
        with (self.directory/'inputs.pkl').open('rb') as handle:
            self.account, self.data_path, self.raw = pickle.load(handle)

    def check_stop(self, **_):
        if self.stop.is_set():
            raise CancelledError

    def run(self, trial, detail=False):
        self.check_stop()
        source = self.baseline if trial.values is None else strategy_definition(
            self.workspace, replace_literals(self.candidate, self.keys, trial.values))
        config, signature = config_class(self.workspace, source)
        cutoff = trial.window[1] if trial.isolated else None
        if self.prepared != (signature, cutoff):
            self.prepared = self.engine = None
            from trader.performance.backtest import FuturesBackTester
            cut = (lambda source: truncate_source(source, cutoff)) if cutoff is not None else copy_source
            self.engine = FuturesBackTester(account_name=self.account, data_path=self.data_path,
                                            data_short=cut(self.raw[0]), data_long=cut(self.raw[1]))
            self.engine._prepare_features(config)
            self.prepared = signature, cutoff
        self.check_stop()
        with simulation_progress(self.engine, self.check_stop):
            result = self.engine.run(config, mode=self.mode, window=trial.window, delay_bars=trial.delay)
        self.check_stop()
        if detail:
            return {key: result[key] for key in ('Records', 'Summary')} | {
                'KBars_short': self.engine.KBars_short if self.mode == 'short' else {},
                'KBars_long': self.engine.KBars_long if self.mode == 'long' else {},
            }
        frames = getattr(self.engine, 'KBars_'+self.mode, None) or {}
        scale = (result.get('PositionMetadata') or {}).get('primary_scale')
        bars = frames.get(scale) if scale in frames else next(iter(frames.values()), None)
        return calculate_metrics(result['Records'], trial.costs, bars, trial.window)


_worker = None


def init_worker(*args):
    global _worker
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    _worker = TrialEngine(*args)


def run_trial(trial):
    return _worker.run(trial)


def chart_detail(trial, output):
    # Keep full KBar frames off the multiprocessing result channel.
    value = _worker.run(trial, detail=True)
    with Path(output).open('wb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def rank_training(results):
    eligible = [(trial, row) for trial, row in results if row['交易筆數'] and trial.values is not None]
    return max(eligible, key=lambda item: (item[1]['淨損益'], item[1]['最大回撤'], item[0].values),
               default=(None, None))[0]


def neighborhood(values, rows):
    """Summarize the closest tested values on either side of each parameter."""
    scores = {trial.values: row['淨損益'] for trial, row in rows if trial.values is not None and row['交易筆數']}
    nearby = []
    for axis, original in enumerate(values):
        candidates = [item for item in scores if item[:axis] == values[:axis] and item[axis+1:] == values[axis+1:]]
        lower = max((item for item in candidates if item[axis] < original), default=None)
        upper = min((item for item in candidates if item[axis] > original), default=None)
        nearby.extend(scores[item] for item in (lower, upper) if item is not None)
    return nearby


class Experiment:
    strict_baseline = True   # a failing fixed baseline aborts the batch

    def __init__(self, workspace, baseline, candidate, keys, grid, mode, options, requested):
        self.id = uuid4().hex
        self.workspace, self.baseline, self.candidate = str(workspace), baseline, candidate
        self.keys, self.grid, self.mode, self.options = keys, grid, mode, options
        self.requested = requested
        self.folder = tempfile.TemporaryDirectory(prefix='backtest-parameters-', ignore_cleanup_errors=True)
        self.context = mp.get_context('spawn')
        self.stop_flag = self.context.Event()
        self.closed_by_browser = False
        self.lock = Lock()
        self.rows, self.failures = [], []
        self.status = {'state': 'running', 'stage': '準備驗證資料', 'done': 0, 'total': 0, 'active': 0,
                       'workers': 0, 'errors': 0, 'skipped': 0}
        self.started = time.monotonic()
        self.results = None
        self.detail = {}
        self.settings = engine_runtime.load_settings()
        self.settings = {key: date.today().isoformat() if value == 'today' and key in ('start_date', 'end_date')
                         else value for key, value in self.settings.items()}
        Thread(target=self.run, name='parameter-validation', daemon=True).start()
        Thread(target=self.watch_browser, name='parameter-validation-watch', daemon=True).start()

    def watch_browser(self):
        """Hook for the website: stop once no page has polled for BROWSER_GRACE seconds.

        The base run has no browser to watch (tests, scripts); gui/workbench overrides this.
        """

    def update(self, **values):
        with self.lock:
            self.status.update(values)

    def view(self):
        with self.lock:
            return dict(self.status)

    def stop(self):
        if self.stop_flag.is_set():
            return
        self.stop_flag.set()
        self.update(stage='正在停止，等待進行中的模擬結束')

    def args(self, stop):
        return (self.folder.name, self.workspace, self.mode, self.baseline,
                self.candidate, self.keys, stop)

    def execute(self, pool, trials, phase):
        limit = self.status['workers']
        pending, rows = {}, []
        queue = iter(trials)
        self.update(stage=phase)
        while True:
            if self.stop_flag.is_set():
                raise CancelledError
            while len(pending) < limit and not (pending and memory_pressure()) and (
                    trial := next(queue, None)) is not None:
                pending[pool.submit(run_trial, trial)] = trial
            self.update(active=len(pending))
            if not pending:
                return rows
            done, _ = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
            for future in done:
                trial = pending.pop(future)
                try:
                    row = future.result()
                except CancelledError:
                    raise
                except Exception as error:
                    if trial.values is None and self.strict_baseline:
                        raise RuntimeError(f'固定基準執行失敗：{error}') from error
                    self.failures.append((trial, str(error)))
                else:
                    rows.append((trial, row))
                    self.rows.append((trial, row))
                self.update(done=self.status['done']+1, errors=len(self.failures))

    def run(self):
        try:
            periods = validation_windows(self.options, max_windows=None)
            candidate = strategy_definition(self.workspace, self.candidate)
            with ProcessPoolExecutor(max_workers=1, mp_context=self.context) as loader:
                bounds, footprint, coverage = loader.submit(prepare_inputs, self.folder.name, self.workspace,
                    self.baseline, self.mode, self.settings, periods, candidate).result()
            if self.stop_flag.is_set():
                raise CancelledError
            self.update(coverage=coverage)
            if not bounds:
                available = (f"{self.mode} 交易日資料為 {coverage['start']} 至 {coverage['end']}"
                             if coverage['start'] else f'{self.mode} 資料集沒有日盤資料')
                raise ValueError(f'{available}。目前沒有同時涵蓋樣本內與樣本外的視窗，請調整驗證期間或資料集。')
            plan = worker_plan(self.requested, footprint, len(self.grid)+1)
            workers = plan['workers']
            self.update(workers=workers, plan=plan, total=len(bounds)*(len(self.grid)+7),
                        skipped=self.options.get('skipped_per_window', 0)*len(bounds))
            costs = self.options['costs']
            high = costs[:3]+(costs[3]+self.options['extra_slippage'],)
            with ProcessPoolExecutor(max_workers=workers, mp_context=self.context,
                                     initializer=init_worker, initargs=self.args(self.stop_flag)) as pool:
                for ordinal, (index, train, test) in enumerate(bounds, 1):
                    label = f'視窗 {index}（第 {ordinal}/{len(bounds)} 個可執行視窗）'
                    training = [Trial(index, '樣本內', '基準成本', value, train, costs)
                                for value in [None, *self.grid]]
                    rows = self.execute(pool, training, f'{label} · 掃描樣本內參數')
                    winner = rank_training(rows)
                    if winner is None:
                        self.update(skipped=self.status['skipped']+6, total=self.status['total']-6)
                        continue
                    # All out-of-sample scenarios share one cutoff: run the six trials together.
                    self.execute(pool, [Trial(index, '樣本外', scenario, values, test, charges, delay)
                                        for scenario, charges, delay in [
                                            ('基準成本', costs, 0), ('保守滑價', high, 0),
                                            ('滑價＋延後成交', high, self.options['delay'])]
                                        for values in (None, winner.values)],
                                 f'{label} · 樣本外 · 三種成本情境')
            self.results = tuple(self.rows)
            self.update(state='done', stage='策略驗證完成', active=0, seconds=time.monotonic()-self.started)
        except CancelledError:
            self.results = tuple(self.rows)
            self.update(state='stopped', active=0, seconds=time.monotonic()-self.started,
                        stage='網站已關閉，已自動停止驗證' if self.closed_by_browser else '已停止驗證')
        except Exception as error:
            self.results = tuple(self.rows)
            self.update(state='error', stage='驗證未完成', error=str(error), active=0,
                        seconds=time.monotonic()-self.started)

    def request_detail(self, trial):
        with self.lock:
            if self.status['state'] == 'running' or self.detail.get('state') == 'running':
                return
            token = uuid4().hex
            self.detail = {'state': 'running', 'token': token, 'trial': trial}
        Thread(target=self.build_detail, args=(token, trial), name='parameter-detail', daemon=True).start()

    def build_detail(self, token, trial):
        path = Path(self.folder.name)/'detail.pkl'
        try:
            stop = self.context.Event()
            with ProcessPoolExecutor(max_workers=1, mp_context=self.context,
                                     initializer=init_worker, initargs=self.args(stop)) as pool:
                pool.submit(chart_detail, trial, str(path)).result()
            detail = {'state': 'done', 'path': str(path)}
        except Exception as error:
            detail = {'state': 'error', 'error': str(error)}
        with self.lock:
            self.detail.update(detail)


class IsolationCheck(Experiment):
    """Whole-strategy look-ahead check on non-overlapping windows.

    Every window runs twice from a flat book with the saved strategy: once with
    features prepared from all bars, once with features prepared only from bars
    up to the window's end.  Causal features give identical trades; any
    difference means a feature used data that was not yet available.
    """
    strict_baseline = False

    def __init__(self, workspace, source, mode, windows, costs, requested):
        self.id = uuid4().hex
        self.workspace, self.baseline, self.candidate = str(workspace), source, source
        self.keys, self.grid, self.mode = (), [], mode
        self.windows, self.costs, self.requested = list(windows), tuple(costs), requested
        self.options = {'costs': self.costs}
        self.folder = tempfile.TemporaryDirectory(prefix='backtest-isolation-', ignore_cleanup_errors=True)
        self.context = mp.get_context('spawn')
        self.stop_flag = self.context.Event()
        self.closed_by_browser = False
        self.lock = Lock()
        self.rows, self.failures, self.skipped_windows = [], [], []
        self.status = {'state': 'running', 'stage': '準備檢查資料', 'done': 0, 'total': 0, 'active': 0,
                       'workers': 0, 'errors': 0, 'skipped': 0}
        self.started = time.monotonic()
        self.results = None
        self.detail = {}
        self.settings = engine_runtime.load_settings()
        self.settings = {key: date.today().isoformat() if value == 'today' and key in ('start_date', 'end_date')
                         else value for key, value in self.settings.items()}
        Thread(target=self.run, name='isolation-check', daemon=True).start()
        Thread(target=self.watch_browser, name='isolation-check-watch', daemon=True).start()

    def run(self):
        try:
            with ProcessPoolExecutor(max_workers=1, mp_context=self.context) as loader:
                bounds, footprint, skipped = loader.submit(prepare_windows, self.folder.name, self.workspace,
                    self.baseline, self.mode, self.settings, self.windows).result()
            self.skipped_windows = skipped
            if self.stop_flag.is_set():
                raise CancelledError
            if not bounds:
                raise ValueError(f'{self.mode} 資料沒有涵蓋任何一個完整的窗，請調整期間。')
            trials = [Trial(index, '時間隔離', label, None, window, self.costs, 0, isolated)
                      for index, window in bounds for label, isolated in (('一般', False), ('隔離', True))]
            plan = worker_plan(self.requested, footprint, len(trials))
            self.update(workers=plan['workers'], plan=plan, total=len(trials), skipped=len(skipped))
            with ProcessPoolExecutor(max_workers=plan['workers'], mp_context=self.context,
                                     initializer=init_worker, initargs=self.args(self.stop_flag)) as pool:
                self.execute(pool, trials, '時間隔離檢查 · 每窗一般與隔離各跑一次')
            self.results = tuple(self.rows)
            self.update(state='done', stage='時間隔離檢查完成', active=0, seconds=time.monotonic()-self.started)
        except CancelledError:
            self.results = tuple(self.rows)
            self.update(state='stopped', active=0, seconds=time.monotonic()-self.started,
                        stage='網站已關閉，已自動停止檢查' if self.closed_by_browser else '已停止檢查')
        except Exception as error:
            self.results = tuple(self.rows)
            self.update(state='error', stage='檢查未完成', error=str(error), active=0,
                        seconds=time.monotonic()-self.started)


def isolation_table(pairs, windows=None):
    """One row per window: normal vs isolated features, and whether they differ."""
    labels = {index: (pd.Timestamp(left).date().isoformat(), (pd.Timestamp(right)-pd.Timedelta(days=1)).date().isoformat())
              for index, (left, right) in enumerate(windows or [], 1)}
    rows = {}
    for trial, metrics in pairs:
        start, stop = labels.get(trial.fold, (pd.Timestamp(trial.window[0]).date().isoformat(),
                                              pd.Timestamp(trial.window[1]).date().isoformat()))
        row = rows.setdefault(trial.fold, {'窗': trial.fold, '起日': start, '迄日': stop})
        row[trial.scenario+'淨損益'] = metrics['淨損益']
        row[trial.scenario+'交易筆數'] = metrics['交易筆數']
    frame = pd.DataFrame(sorted(rows.values(), key=lambda row: row['窗']))
    for column in ('一般淨損益', '隔離淨損益', '一般交易筆數', '隔離交易筆數'):
        if column not in frame:
            frame[column] = float('nan')
    frame['隔離差異'] = frame['隔離淨損益']-frame['一般淨損益']
    frame['結果不同'] = ((frame['隔離差異'].abs() > .5) | (frame['一般交易筆數'] != frame['隔離交易筆數'])) & \
        frame[['一般淨損益', '隔離淨損益']].notna().all(axis=1)
    return frame[['窗', '起日', '迄日', '一般淨損益', '隔離淨損益', '隔離差異', '一般交易筆數', '隔離交易筆數', '結果不同']]
