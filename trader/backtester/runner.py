"""Run selected strategy definitions through the website-owned backtest runtime."""
import argparse
import ast
import base64
import os
import pickle
from pathlib import Path
import sys
import tokenize
from contextlib import contextmanager
from concurrent.futures import CancelledError
import time
import uuid
from datetime import datetime, timezone
from functools import partial
from types import ModuleType, SimpleNamespace

from data import DEFAULT_SNAPSHOT, ROOT, save_snapshot
from workspace import read_workspace
import engine_runtime
from strategy_loader import strategy_tree, DEFAULT_STRATEGY
from result_statistics import SUMMARY_KEYS, risk_counts


def workspace_prefix(source, filename):
    tree = ast.parse(source, filename=filename)
    for index, node in enumerate(tree.body):
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'results' for t in node.targets)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == 'run'
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == 'fms'):
            return ast.Module(body=tree.body[:index+1], type_ignores=[])
    raise ValueError('找不到頂層 results = fms.run(...)，未執行工作區')


def execution_plan(tree, mode=None):
    """Split initialization from run so fresh-data can replace the engine first."""
    run_node = tree.body[-1]
    setup = ast.Module(body=tree.body[:-1], type_ignores=[])
    if mode is not None:
        if mode not in ('short', 'long'):
            raise ValueError('mode must be short or long')
        if len(run_node.value.args) >= 2:
            run_node.value.args[1] = ast.Constant(mode)
            run_node.value.keywords = [k for k in run_node.value.keywords if k.arg != 'mode']
        else:
            run_node.value.keywords = [k for k in run_node.value.keywords if k.arg != 'mode']
            run_node.value.keywords.append(ast.keyword(arg='mode', value=ast.Constant(mode)))
    run = ast.fix_missing_locations(ast.Module(body=[run_node], type_ignores=[]))
    return setup, run


def legacy_workspace_plan(workspace, mode=None, setup_workspace=None):
    """Validate/read a full workspace or five-class strategy module, without execution."""
    workspace = Path(workspace).resolve()
    with tokenize.open(workspace) as handle:
        source = handle.read()
    try:
        prefix = workspace_prefix(source, str(workspace))
    except ValueError:
        module = ast.parse(source, filename=str(workspace))
        # A malformed standalone backtest must never be executed in full as a
        # strategy module (which could run a second backtest or scratch analysis).
        for node in module.body:
            value = getattr(node, 'value', None)
            targets = getattr(node, 'targets', [getattr(node, 'target', None)])
            if (any(isinstance(t, ast.Name) and t.id == 'fms' for t in targets)
                    or isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == 'run'):
                raise ValueError(f'{workspace.name} 含回測初始化或執行程式，但缺少頂層 results = fms.run(...)；請補上回測入口')
        read_workspace(workspace)
        if setup_workspace is None:
            raise ValueError('相容模式需要完整回測工作區，或明確指定初始化工作區')
        setup_path = Path(setup_workspace).resolve()
        if setup_path == workspace:
            raise ValueError(f'{workspace.name} 沒有可執行的回測入口')
        with tokenize.open(setup_path) as handle:
            prefix = workspace_prefix(handle.read(), str(setup_path))
        setup, run = execution_plan(prefix, mode)
        return setup, run, module, setup_path
    setup, run = execution_plan(prefix, mode)
    return setup, run, None, workspace


def workspace_plan(workspace, mode=None, setup_workspace=None):
    if setup_workspace is not None:
        return legacy_workspace_plan(workspace, mode, setup_workspace)
    if mode is not None and mode not in ('short', 'long'):
        raise ValueError('mode must be short or long')
    return None, None, strategy_tree(Path(workspace).resolve()), engine_runtime.SETTINGS_PATH


def strategy_package(workspace):
    folder = Path(workspace).parent
    package_root = None
    for ancestor in (folder, *folder.parents):
        if (ancestor/'__init__.py').is_file():
            package_root = ancestor.parent
    if package_root is None:
        return '', folder
    # Namespace subpackages need not contain __init__.py (e.g. trader/scripts).
    return '.'.join(folder.relative_to(package_root).parts), package_root


class WorkspaceSession:
    """Reuse only the engine's datasets/features; recreate all strategy definitions."""
    def __init__(self, setup_workspace=None, legacy_workspace=False, engine_factory=None, prepared_cache=None):
        self.engine = None
        self.signature = None
        self.bars_key = None
        self.setup_workspace = setup_workspace
        self.legacy_workspace = legacy_workspace or setup_workspace is not None
        self.engine_factory = engine_factory or engine_runtime.create_engine
        self.settings = None
        self.prepared_cache = prepared_cache
        self.persist_features = prepared_cache is not None or (not self.legacy_workspace and engine_factory is None)

    def execute(self, workspace, output=DEFAULT_SNAPSHOT, mode=None, fresh_data=False, progress=None, history_limit=5, cancel_requested=None, validation=None, preview_thresholds=None, defer_snapshot=None, workspace_source=None):
        def report(**event):
            if cancel_requested is not None and cancel_requested():
                raise CancelledError('回測已停止，已完成的特徵快取保留')
            if progress is not None:
                progress(**event)
        report(stage='setup')
        started = time.perf_counter()
        # A freshly launched script has only trader/backtester on sys.path.
        # Restore project imports before reading persisted engine/data state.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        workspace = Path(workspace).resolve()
        if mode is not None and mode not in ('short', 'long'):
            raise ValueError('mode must be short or long')
        version = None
        if self.legacy_workspace:
            setup, run, strategy, setup_path = legacy_workspace_plan(workspace, mode, self.setup_workspace)
        else:
            frozen = base64.b64decode(workspace_source) if workspace_source is not None else None
            source, _, digest, classes = read_workspace(workspace, raw=frozen)
            strategy = strategy_tree(workspace, source)
            setup_path = engine_runtime.SETTINGS_PATH
            version = {'sha256': digest, 'classes': classes, 'source': ast.unparse(strategy)}
        if validation is not None:
            if version is None:
                raise ValueError('樣本外驗證需要五區塊策略腳本')
            from validation import run_validation
            return run_validation(workspace, version, mode or 'short', validation, self.engine_factory,
                                  engine_runtime.load_settings(), report)
        # Dataset/features stay frozen for this workspace until explicit initialization.
        signature = str(workspace) if self.legacy_workspace else 'runtime:'+str(engine_runtime.SETTINGS_PATH.resolve())
        cache = self.prepared_cache
        restored_features = False
        if self.persist_features:
            if cache is None:
                from feature_cache import PreparedFeatureCache
                cache = PreparedFeatureCache.for_runtime(signature)
            if not fresh_data and self.engine is None:
                if cache.path.is_file():
                    report(stage='cache')
                restored = cache.load(signature)
                if restored is not None:
                    self.engine, self.bars_key, self.settings = restored
                    self.signature = signature
                    restored_features = True
        reuse = not fresh_data and self.engine is not None and signature == self.signature
        strategy_namespace = ModuleType('__backtest_workspace__')
        namespace = strategy_namespace.__dict__
        namespace['__file__'] = str(setup_path)
        sys.modules[strategy_namespace.__name__] = strategy_namespace
        if reuse and self.legacy_workspace:
            namespace['fms'] = self.engine
            setup.body = [node for node in setup.body if not (
                isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fms' for t in node.targets))]
        os.chdir(ROOT)
        timings = {}
        try:
            if self.legacy_workspace:
                exec(compile(setup, str(setup_path), 'exec'), namespace)
            else:
                if reuse:
                    namespace['fms'] = self.engine
                else:
                    prepared_settings = engine_runtime.load_settings()
                    namespace['fms'] = self.engine_factory(prepared_settings)
            if strategy is not None:
                package, package_root = strategy_package(workspace)
                for folder in (workspace.parent, package_root):
                    if str(folder) not in sys.path:
                        sys.path.insert(0, str(folder))
                namespace.update(__file__=str(workspace), __package__=package)
                exec(compile(strategy, str(workspace), 'exec'), namespace)
            if mode is not None:
                namespace['mode'] = mode
            if fresh_data and self.legacy_workspace:
                previous = namespace['fms']
                namespace['fms'] = type(previous)(
                    account_name=previous.account_name, start_date=previous.start_date,
                    end_date=previous.end_date, data_path=previous.data_path)
            timings['workspace_setup'] = time.perf_counter()-started
            preparing = time.perf_counter()
            report(stage='features')
            engine = namespace['fms']
            if not reuse and hasattr(engine, '_prepare_features'):
                engine._prepare_features(namespace['StrategyConfig'])
            timings['data_and_features'] = time.perf_counter()-preparing
            if not reuse:
                self.bars_key = uuid.uuid4().hex
                if not self.legacy_workspace:
                    self.settings = prepared_settings
            self.engine, self.signature = engine, signature
            cache_warning = None
            if cache is not None and not reuse:
                persisting = time.perf_counter()
                try:
                    cache.save(engine, signature, self.bars_key, self.settings)
                except (OSError, ValueError, TypeError, AttributeError, pickle.PicklingError) as error:
                    cache_warning = '本次仍沿用記憶體快取，但無法保存跨頁面快取：'+str(error)
                timings['feature_cache_save'] = time.perf_counter()-persisting
            simulating = time.perf_counter()
            report(stage='simulation')
            report_progress = report if progress is not None or cancel_requested is not None else None
            with (frozen_features(engine), simulation_profile(engine, report_progress) as phases,
                  simulation_progress(engine, report_progress) as progress_stats):
                if self.legacy_workspace:
                    exec(compile(run, str(workspace), 'exec'), namespace)
                else:
                    namespace['results'] = engine_runtime.run_strategy(engine, namespace['StrategyConfig'], mode or 'short')
            timings['simulation_and_summary'] = time.perf_counter()-simulating
            if phases:
                timings['trade_loop'] = phases['trade_loop']
                timings['result_processing'] = max(0., timings['simulation_and_summary']-phases['trade_loop'])
            results = namespace['results']
            if preview_thresholds is not None and progress is not None:
                preview = {key: results['Summary'][key] for key in SUMMARY_KEYS if key in results['Summary']}
                # The progress protocol only needs six scalars, never the trade or KBar frames.
                preview = {key: str(value) if value is not None else None for key, value in preview.items()}
                preview.update(risk_counts(results['Records'], *preview_thresholds))
                report(stage='result_ready', summary=preview)
            else:
                report(stage='saving')
            saving = time.perf_counter()
            created_at = datetime.now(timezone.utc).isoformat()
            features = SimpleNamespace(KBars_long=engine.KBars_long, KBars_short=engine.KBars_short)
            mode = namespace.get('mode', 'short')
            metadata = {'workspace': str(workspace), 'fresh_data': fresh_data, 'setup_workspace': str(setup_path),
                        'engine_settings': self.settings, 'strategy_version': version,
                        'effective_period': {key: str(getattr(engine, key, '') or '') for key in ('start_date', 'end_date')},
                        'reused_features': reuse, 'timings': dict(timings)}
            if isinstance(results.get('PositionMetadata'), dict):
                metadata['positions'] = results['PositionMetadata']
            bars_file = Path(Path(output).stem+'.kbars') / (self.bars_key+'.pkl')
            bars_archived = (Path(output).parent / bars_file).is_file()
            save = partial(save_snapshot, features, results, output, created_at=created_at,
                           mode=mode, bars_key=self.bars_key, history_limit=history_limit, metadata=metadata)
            save_id = None
            viewer_data = None
            if defer_snapshot is None:
                save()
                timings['snapshot_save'] = time.perf_counter()-saving
            else:
                save_id = defer_snapshot(created_at, save)
                live = {'created_at': created_at, 'mode': mode, 'Summary': results['Summary'], 'Records': results['Records'],
                        'metadata': metadata, 'bars_file': str(bars_file)}
                if not bars_archived:
                    scale = metadata.get('positions', {}).get('primary_scale')
                    key = self.bars_key, mode, scale
                    if getattr(self, '_viewer_market_key', None) != key:
                        from analytics import daily_catalog
                        from exposure_ui import sessions_from_scales
                        scales = getattr(features, 'KBars_'+mode)
                        sessions = sessions_from_scales(scales, scale)
                        sessions.attrs['file_identity'] = (str(bars_file), mode, scale)
                        self._viewer_market = {'catalog': daily_catalog(scales), 'sessions': sessions}
                        self._viewer_market_key = key
                    live['_viewer_market'] = self._viewer_market
                viewer_data = base64.b64encode(pickle.dumps(live, protocol=pickle.HIGHEST_PROTOCOL)).decode('ascii')
            timings['worker_total'] = time.perf_counter()-started
            self.engine, self.signature = engine, signature
            return {'path': str(output), 'save_id': save_id, 'viewer_data': viewer_data,
                    'timings': timings, 'reused_features': reuse, 'restored_features': restored_features,
                    'cache_warning': cache_warning, 'progress_metrics': progress_stats,
                    'setup_workspace': str(setup_path)}
        except BaseException:
            # A rule/saving error must not discard already prepared feature data.
            raise

@contextmanager
def simulation_progress(engine, report):
    """Throttle progress by time with a small, fixed iteration check interval."""
    metrics = {'events': 0, 'report_seconds': 0., 'iterations': 0}
    module = sys.modules.get(type(engine).__module__)
    original = getattr(module, 'tqdm', None)
    if original is None or report is None:
        yield metrics
        return

    def emit(current, total, elapsed):
        started = time.perf_counter()
        report(stage='simulation', current=current, total=total, elapsed=elapsed)
        metrics['events'] += 1
        metrics['report_seconds'] += time.perf_counter()-started
        metrics['iterations'] = current

    from tqdm.std import tqdm as native_tqdm
    if isinstance(original, type) and issubclass(original, native_tqdm):
        class WebProgress(original):
            def __init__(self, *args, **kwargs):
                self.bridge_started = time.perf_counter()
                kwargs.setdefault('mininterval', .25)
                # tqdm can otherwise keep an iteration threshold learned from a fast
                # part of the run while later bars take much longer to process.
                kwargs.setdefault('miniters', 128)
                super().__init__(*args, **kwargs)

            def display(self, msg=None, pos=None):
                # Keep tqdm's optimized loop and replace only its renderer.
                emit(self.n, self.total, time.perf_counter()-self.bridge_started)
                return True
        replacement = WebProgress
    else:
        replacement = None

    def tracked(iterable, *args, **kwargs):
        total = kwargs.get('total')
        if total is None and hasattr(iterable, '__len__'):
            total = len(iterable)
        started = last = time.perf_counter()
        current = 0
        stride = min(256, max(1, (total or 256)//100))
        remaining = stride
        emit(0, total, 0)
        for item in original(iterable, *args, **kwargs):
            yield item
            current += 1
            remaining -= 1
            if not remaining:
                remaining = stride
                now = time.perf_counter()
                if now-last >= .25:
                    emit(current, total, now-started)
                    last = now
        emit(current, total, time.perf_counter()-started)

    module.tqdm = replacement or tracked
    try:
        yield metrics
    finally:
        module.tqdm = original


@contextmanager
def simulation_profile(engine, report=None):
    """Separate actual strategy iteration from result processing without engine edits."""
    phases = {}
    method = getattr(engine, 'simulate_trades', None)
    if not callable(method):
        yield phases
        return
    missing = object()
    previous = vars(engine).get('simulate_trades', missing)
    def timed(*args, **kwargs):
        started = time.perf_counter()
        try:
            result = method(*args, **kwargs)
        finally:
            phases['trade_loop'] = phases.get('trade_loop', 0.)+time.perf_counter()-started
        if report is not None:
            report(stage='result_processing')
        return result
    engine.simulate_trades = timed
    try:
        yield phases
    finally:
        if previous is missing:
            del engine.simulate_trades
        else:
            engine.simulate_trades = previous


@contextmanager
def frozen_features(engine):
    """Prevent run() from invalidating features when the user edits StrategyConfig."""
    if not hasattr(engine, '_prepare_features'):
        yield
        return
    missing = object()
    previous = vars(engine).get('_prepare_features', missing)
    engine._prepare_features = lambda *args, **kwargs: None
    try:
        yield
    finally:
        if previous is missing:
            del engine._prepare_features
        else:
            engine._prepare_features = previous


def run_workspace(workspace, output=DEFAULT_SNAPSHOT, mode=None, fresh_data=False):
    return Path(WorkspaceSession().execute(workspace, output, mode, fresh_data)['path'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', default=str(DEFAULT_STRATEGY))
    parser.add_argument('--output', default=str(DEFAULT_SNAPSHOT))
    parser.add_argument('--mode', choices=['short', 'long'])
    parser.add_argument('--fresh-data', action='store_true')
    parser.add_argument('--legacy-workspace', action='store_true', help='Explicit compatibility mode for a complete standalone workspace')
    args = parser.parse_args()
    print(WorkspaceSession(legacy_workspace=args.legacy_workspace).execute(args.workspace, args.output, args.mode, args.fresh_data)['path'])
