"""Prepared-state persistence checks with a synthetic engine, no account access."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
import unittest
import subprocess
import sys
import base64
import json
import time

import pandas as pd

from data import load_snapshot
from feature_cache import PreparedFeatureCache
from runner import WorkspaceSession, simulation_progress


class FakeEngine:
    builds = preparations = 0

    def __init__(self, settings):
        type(self).builds += 1
        self.account_name = settings['account_name']
        self.KBars_short = self.KBars_long = {}
        self.secret = lambda: None  # Cannot be pickled; must never enter the cache.

    def _prepare_features(self, config):
        type(self).preparations += 1
        self.created_feature_key = type(self).preparations
        self.KBars_short = {'1T': pd.DataFrame({'feature': [self.created_feature_key]})}
        self.KBars_long = {'1T': pd.DataFrame({'feature': [self.created_feature_key+1]})}

    def run(self, config, mode):
        self._prepare_features(config)
        return {'Summary': {'TotalProfit': config.value+self.created_feature_key}, 'Records': pd.DataFrame()}


class FeatureCacheTests(unittest.TestCase):
    def test_native_progress_reports_through_a_slow_tail(self):
        from tqdm.std import tqdm

        module = ModuleType('_variable_speed_progress')
        module.tqdm = tqdm
        engine = type('ProgressEngine', (), {'__module__': module.__name__})()
        now = 100.
        fast_bars, total = 50_000, 51_280
        events = []

        def clock():
            return now

        with (patch.dict(sys.modules, {module.__name__: module}), patch('tqdm.std.time', clock),
              patch('runner.time.perf_counter', clock),
              simulation_progress(engine, lambda **event: events.append(event))):
            for index in module.tqdm(range(total), file=StringIO()):
                now += 1/180_000 if index < fast_bars else .004

        tail = [event for event in events if fast_bars < event['current'] < total]
        self.assertGreaterEqual(len(tail), 8)
        self.assertEqual(events[-1]['current'], total)
        self.assertLess(max(b['elapsed']-a['elapsed'] for a, b in zip(tail, tail[1:])), .6)

    def test_worker_runs_again_while_previous_snapshots_wait_to_write(self):
        from worker import BacktestWorker

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            gate, snapshot, script = (folder/name for name in ('start-writes', 'runs.pkl', 'strategy.py'))
            script.write_text(
                'from pathlib import Path\nimport time\nimport pandas as pd\n'
                'import runner\nfrom data import save_snapshot\n'
                f'gate = Path({str(gate)!r})\n'
                'def delayed(*args, **kwargs):\n'
                '    deadline = time.monotonic() + 10\n'
                '    while not gate.exists() and time.monotonic() < deadline: time.sleep(.02)\n'
                '    return save_snapshot(*args, **kwargs)\n'
                'runner.save_snapshot = delayed\n'
                'class Tester:\n'
                '    KBars_short = KBars_long = {}\n'
                '    count = 0\n'
                '    def run(self, mode="short"):\n'
                '        self.count += 1\n'
                '        return {"Summary": {"TotalProfit": self.count}, "Records": pd.DataFrame()}\n'
                'fms = Tester()\nresults = fms.run()\n', encoding='utf-8')
            worker = BacktestWorker(legacy_workspace=True)
            try:
                saves = [worker.execute(script, snapshot, 'short', folder/'run.log', background_save=True, timeout=5)
                         for _ in range(3)]
                ids = [item['save_id'] for item in saves]
                self.assertTrue(all(worker.snapshot_save(key)['pending'] for key in ids))
                self.assertFalse(snapshot.exists())
                self.assertEqual([item['viewer_result']['Summary']['TotalProfit'] for item in saves], [1, 2, 3])
                self.assertEqual([item['viewer_result']['created_at'] for item in saves], ids)
                gate.touch()
                deadline = time.monotonic()+5
                while any(worker.snapshot_save(key)['pending'] for key in ids) and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertTrue(all(not worker.snapshot_save(key)['pending'] and
                                    'error' not in worker.snapshot_save(key) for key in ids))
                history = load_snapshot(snapshot, include_bars=False)['history']
                self.assertEqual([item['created_at'] for item in history], ids[::-1])
                self.assertEqual([item['Summary']['TotalProfit'] for item in history], [3, 2, 1])
                receipts = [worker.snapshot_save(key)['receipt'] for key in ids]
                self.assertIsNone(receipts[0]['before'])
                self.assertEqual([receipt['after'] for receipt in receipts[:-1]],
                                 [receipt['before'] for receipt in receipts[1:]])
            finally:
                gate.touch(exist_ok=True)
                worker.close()

    def test_reopen_and_code_edits_restore_features_until_manual_initialization(self):
        FakeEngine.builds = FakeEngine.preparations = 0
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            cache = PreparedFeatureCache(folder/'features.pkl', engine_class=FakeEngine)
            script = folder/'strategy.py'
            def write(value):
                script.write_text('class ExamineOpen: pass\nclass RaisePosition: pass\nclass StopLoss: pass\n'
                                  'class StopProfit: pass\n'+f'class StrategyConfig: value={value}\n', encoding='utf-8')
            settings = dict(account_name='fixture', start_date=None, end_date=None, data_path=None)
            with patch('engine_runtime.load_settings', return_value=settings):
                write(1)
                queued_source = base64.b64encode(script.read_bytes()).decode('ascii')
                first = WorkspaceSession(engine_factory=FakeEngine, prepared_cache=cache)
                target = folder/'result.pkl'
                previews = []
                def progress(**event):
                    if event['stage'] == 'result_ready':
                        self.assertFalse(target.exists())
                        previews.append(event['summary'])
                first.execute(script, target, progress=progress, preview_thresholds=(1.5, -10.))
                self.assertEqual(previews, [{'TotalProfit': '2', 'LossBelowThreshold': 0, 'DrawdownEpisodes': 0}])
                self.assertTrue(target.is_file())
                bars_key = first.bars_key
                self.assertTrue(cache.path.is_file())
                self.assertEqual((FakeEngine.builds, FakeEngine.preparations), (1, 1))
                script_text = ('import sys,json; sys.path.insert(0, ".."); import module_paths; from feature_cache import PreparedFeatureCache; '
                    'from check_feature_cache import FakeEngine; '
                    'engine,key,settings=PreparedFeatureCache(sys.argv[1],engine_class=FakeEngine).load(sys.argv[2]); '
                    'print(json.dumps([FakeEngine.builds,FakeEngine.preparations,engine.created_feature_key]))')
                reopened_process = subprocess.run([sys.executable, '-c', script_text, str(cache.path), first.signature],
                    cwd=Path(__file__).resolve().parent, text=True, capture_output=True, check=True)
                self.assertEqual(json.loads(reopened_process.stdout), [0, 0, 1])
                write(20)
                reopened = WorkspaceSession(engine_factory=FakeEngine, prepared_cache=cache)
                with patch('engine_runtime.load_settings', side_effect=AssertionError('must not reinitialize')):
                    result = reopened.execute(script, folder/'result.pkl', mode='long')
                self.assertTrue(result['restored_features'])
                self.assertTrue(result['reused_features'])
                self.assertEqual(reopened.bars_key, bars_key)
                self.assertFalse(hasattr(reopened.engine, 'secret'))
                self.assertEqual((FakeEngine.builds, FakeEngine.preparations), (1, 1))
                reopened.execute(script, target, mode='long', workspace_source=queued_source)
                self.assertEqual(load_snapshot(target)['Summary']['TotalProfit'], 2)
                reopened.execute(script, folder/'result.pkl', fresh_data=True)
                self.assertEqual((FakeEngine.builds, FakeEngine.preparations), (2, 2))
                self.assertNotEqual(reopened.bars_key, bars_key)
                third = WorkspaceSession(engine_factory=FakeEngine, prepared_cache=cache)
                third.execute(script, folder/'result.pkl')
                self.assertEqual(third.engine.created_feature_key, 2)
                self.assertEqual((FakeEngine.builds, FakeEngine.preparations), (2, 2))

    def test_clean_script_process_restores_project_imports_before_loading_cache(self):
        from feature_cache import FIELDS
        from data import _atomic_pickle
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            project = folder/'fixture-project'
            package = project/'trader'/'performance'
            package.mkdir(parents=True)
            (project/'trader'/'__init__.py').write_text('', encoding='utf-8')
            (package/'__init__.py').write_text('', encoding='utf-8')
            (package/'backtest.py').write_text('class FuturesBackTester:\n'
                '    def __init__(self):\n        raise AssertionError("must restore without initializing")\n', encoding='utf-8')
            state = dict.fromkeys(FIELDS)
            state.update(account_name='fixture', KBars_short={}, KBars_long={})
            path = folder/'features.pkl'
            _atomic_pickle(dict(version=1, signature='fixture', state=state, bars_key='saved-key', settings={}), path)
            outside = folder/'outside'
            outside.mkdir()
            code = ('import sys,json,importlib.util; from pathlib import Path; '
                'repo=Path(sys.argv[1]).parents[1]; sys.path[:]=[p for p in sys.path if p and Path(p).resolve()!=repo]; '
                'sys.path.insert(0,sys.argv[1]); import module_paths; assert importlib.util.find_spec("trader") is None; '
                'import feature_cache; feature_cache.ROOT=Path(sys.argv[2]); '
                'assert sys.argv[2] not in sys.path; '
                'engine,key,settings=feature_cache.PreparedFeatureCache(sys.argv[3]).load("fixture"); '
                'print(json.dumps([type(engine).__module__,engine.account_name,key]))')
            result = subprocess.run([sys.executable, '-c', code, str(Path(__file__).resolve().parents[1]),
                str(project), str(path)], cwd=outside, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), ['trader.performance.backtest', 'fixture', 'saved-key'])

    def test_failed_write_preserves_previous_cache_and_bad_cache_requires_manual_init(self):
        with TemporaryDirectory() as directory:
            cache = PreparedFeatureCache(Path(directory)/'features.pkl', engine_class=FakeEngine)
            engine = FakeEngine({'account_name': 'fixture'})
            engine._prepare_features(None)
            cache.save(engine, 'fixture', 'key', {})
            saved = cache.path.read_bytes()
            with patch('feature_cache._atomic_pickle', side_effect=OSError('disk unavailable')):
                with self.assertRaises(OSError):
                    cache.save(engine, 'fixture', 'new', {})
            self.assertEqual(cache.path.read_bytes(), saved)
            self.assertIsNone(PreparedFeatureCache(cache.path.with_name('missing')).load('fixture'))
            with self.assertRaises(ValueError):
                cache.load('different source')
            cache.path.write_bytes(b'incomplete pickle')
            with self.assertRaises(ValueError):
                cache.load('fixture')


if __name__ == '__main__':
    unittest.main()
