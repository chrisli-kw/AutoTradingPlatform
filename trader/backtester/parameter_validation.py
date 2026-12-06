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
    selected = engine._normalize_kbars(raw[0 if mode == 'short' else 1])
    primary = selected[engine._get_primary_scale(config, selected)] if selected else pd.DataFrame()
    times = local_times(primary['Time']) if 'Time' in primary else pd.DatetimeIndex([])
    labels = label_sessions(times, ())
    days = labels.loc[labels.session.eq('日盤'), 'date'].dropna()
    sessions = label_sessions(times, days).assign(time=times).dropna(subset=['date'])
    trading = sessions.groupby('date').time.agg(['min', 'max'])
    bounds, skipped = covered_windows(trading, periods)
    coverage = {'planned': len(periods), 'eligible': len(bounds), 'skipped': skipped,
                'start': trading.index[0].date().isoformat() if len(trading) else None,
                'end': trading.index[-1].date().isoformat() if len(trading) else None}
    if not bounds:
        return bounds, 0, coverage
    cutoff = max(test[1] for _, _, test in bounds)
    raw = tuple(truncate_source(item, cutoff) for item in raw)
    with (Path(directory)/'inputs.pkl').open('wb') as handle:
        pickle.dump((engine.account_name, engine.data_path, raw), handle, protocol=pickle.HIGHEST_PROTOCOL)
    frames = [frame for value in raw for frame in (value.values() if isinstance(value, dict) else [value])]
    # Prepared dictionaries and record objects can be much larger than OHLC arrays.
    footprint = sum(frame.memory_usage(deep=True).sum()*3 + len(frame)*6500 for frame in frames)
    return bounds, int(footprint)+256*1024**2, coverage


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


def worker_count(requested, footprint):
    available = None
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
                available = status.available
        else:
            available = os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, OSError, ValueError):
        pass
    budget = min(int(available*.65), 28*1024**3) if available is not None else footprint
    return max(1, min(requested, os.cpu_count() or 1, budget//footprint))


@dataclass(frozen=True)
class Trial:
    fold: int
    phase: str
    scenario: str
    values: tuple | None
    window: tuple
    costs: tuple
    delay: int = 0


def calculate_metrics(records, costs):
    point, fee, tax, slippage = costs
    if records.empty:
        return {'淨損益': 0., '最大回撤': 0., '交易筆數': 0}
    opened = records.qty*(fee + point*(slippage + records.entry_price.abs()*tax))
    closed = records.qty*(fee + point*(slippage + records.exit_price.abs()*tax))
    events = pd.concat([
        pd.Series(-opened.to_numpy(), index=local_times(records.open_Time)),
        pd.Series((point*records.profit-closed).to_numpy(), index=local_times(records.close_Time)),
    ]).groupby(level=0).sum().sort_index()
    balance = events.cumsum()
    return {'淨損益': float(balance.iloc[-1]), '最大回撤': float((balance-balance.cummax().clip(lower=0)).min()),
            '交易筆數': len(records)}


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
        cutoff = trial.window[1]
        if self.prepared != (signature, cutoff):
            self.prepared = self.engine = None
            from trader.performance.backtest import FuturesBackTester
            self.engine = FuturesBackTester(account_name=self.account, data_path=self.data_path,
                                            data_short=truncate_source(self.raw[0], cutoff),
                                            data_long=truncate_source(self.raw[1], cutoff))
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
        return calculate_metrics(result['Records'], trial.costs)


_worker = None


def init_worker(*args):
    global _worker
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
    def __init__(self, workspace, baseline, candidate, keys, grid, mode, options, requested):
        self.id = uuid4().hex
        self.workspace, self.baseline, self.candidate = str(workspace), baseline, candidate
        self.keys, self.grid, self.mode, self.options = keys, grid, mode, options
        self.requested = requested
        self.folder = tempfile.TemporaryDirectory(prefix='backtest-parameters-', ignore_cleanup_errors=True)
        self.context = mp.get_context('spawn')
        self.stop_flag = self.context.Event()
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

    def update(self, **values):
        with self.lock:
            self.status.update(values)

    def view(self):
        with self.lock:
            return dict(self.status)

    def stop(self):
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
            while len(pending) < limit and (trial := next(queue, None)) is not None:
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
                    if trial.values is None:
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
            workers = min(worker_count(self.requested, footprint), len(self.grid)+1)
            self.update(workers=workers, total=len(bounds)*(len(self.grid)+7),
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
                    for scenario, charges, delay in [('基準成本', costs, 0), ('保守滑價', high, 0),
                                                     ('滑價＋延後成交', high, self.options['delay'])]:
                        self.execute(pool, [Trial(index, '樣本外', scenario, values, test, charges, delay)
                                           for values in (None, winner.values)],
                                     f'{label} · 樣本外 · {scenario}')
            self.results = tuple(self.rows)
            self.update(state='done', stage='策略驗證完成', active=0, seconds=time.monotonic()-self.started)
        except CancelledError:
            self.results = tuple(self.rows)
            self.update(state='stopped', stage='已停止驗證', active=0, seconds=time.monotonic()-self.started)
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
