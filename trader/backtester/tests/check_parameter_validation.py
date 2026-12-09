"""Regression coverage for parameter binding and the isolated process pipeline."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from uuid import uuid4
from unittest.mock import patch

import pandas as pd

from parameter_grid import collapse_equivalent, combinations, literal_options, parameter_values, replace_literals
from parameter_validation import Experiment, strategy_definition
from preferences import load_validation_workers, save_validation_workers


CONDITION = """class RaisePosition:
    def check(self, tr3, std15, atr, dtp2, close_diff60):
        if (((std15 < atr) and (-500 < tr3 < 0)) or ((dtp2 < 8) and (0 <= tr3))) and (
            tr3 < -55 and close_diff60 <= -std15 * 30
        ):
            return 'c2', True
"""

STRATEGY = """from types import SimpleNamespace
class ExamineOpen:
    def check(self, trade):
        if trade['tOpen'] < 106:
            return 'c1', True
        return None, False
class RaisePosition: pass
class StopLoss: pass
class StopProfit: pass
class StrategyConfig:
    name = 'synthetic'
    mode = 'long'
    Features = []
    def __init__(self, account, name, backtest=False):
        self.open_qty = self.stop_profit_qty = 1
        self.raiseQuota = 0
        self.reasons = SimpleNamespace(open='c1', stop_profit='c1')
    @staticmethod
    def add_features(df, scale=None):
        return df
    def examineOpen(self, trade, **kwargs):
        reason, ok = ExamineOpen().check(trade)
        self.reasons.open = reason
        return ok
    def stop_loss(self, *args, **kwargs):
        return False
    def stop_profit(self, *args, **kwargs):
        return True
"""


class ParameterValidationTests(unittest.TestCase):
    def test_parameter_validation_accepts_thirteen_complete_windows(self):
        from validation import validation_windows
        settings = dict(start='2023-01-01', end='2026-12-06', train_months=6, test_months=3)
        windows = validation_windows(settings, max_windows=None)
        self.assertEqual(len(windows), 13)
        self.assertEqual(windows[0][1], pd.Timestamp('2023-07-01'))
        self.assertEqual(windows[-1][2], pd.Timestamp('2026-10-01'))
        with self.assertRaisesRegex(ValueError, '12'):
            validation_windows(settings)

    def test_c2_inactive_upper_bound_and_literal_identity(self):
        options = literal_options(CONDITION, 'RaisePosition', 'c2')
        lower, upper = [key for key, item in options.items() if item['context'] == '-500 < tr3 < 0']
        total, candidates = combinations([list(range(-1000, 1, 100)), list(range(0, 501, 50))], [])
        distinct = collapse_equivalent(CONDITION, 'RaisePosition', 'c2', [lower, upper], candidates)
        self.assertEqual(total, 121)
        self.assertEqual(distinct, [(value, 0) for value in range(-1000, 1, 100)])
        patched = replace_literals(CONDITION, [upper], [150])
        self.assertIn('tr3 < (150)', patched)
        self.assertIn('0 <= tr3', patched)
        self.assertEqual(parameter_values('.1', '.3', '.1', '', .1), [.1, .2, .3])

    def test_worker_preference_survives_other_settings_save(self):
        from preferences import save_appearance
        with tempfile.TemporaryDirectory() as folder:
            with patch('preferences.PREFERENCES_PATH', Path(folder)/'prefs.json'):
                self.assertEqual(load_validation_workers(), 10)
                save_validation_workers(4)
                save_appearance('oled')
                self.assertEqual(load_validation_workers(), 4)

    def test_batch_processes_score_following_windows_and_delay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            strategy = root/'strategy.py'
            strategy.write_text(STRATEGY, encoding='utf-8')
            days = pd.bdate_range('2024-01-01', '2024-02-29')
            bars = pd.DataFrame([(day+pd.Timedelta(hours=9, minutes=index), price)
                                 for day in days for index, price in enumerate([101, 103, 106, 108, 110])],
                                columns=['Time', 'tOpen'])
            bars = bars.assign(tTime=bars.Time, name='TX', open=bars.tOpen, high=bars.tOpen, low=bars.tOpen,
                               close=bars.tOpen, volume=100)
            for name in ('valid_data_1T.pkl', 'train_data_1T.pkl'):
                bars.to_pickle(root/name)
            options = dict(start='2023-12-01', end='2024-02-29', train_months=1, test_months=1,
                           costs=(1., 0., 0., 0.), extra_slippage=1., delay=1, skipped_per_window=2)
            keys = list(literal_options(STRATEGY, 'ExamineOpen', 'c1'))
            with patch('parameter_validation.engine_runtime.load_settings',
                       return_value=dict(account_name='synthetic', start_date=None, end_date=None, data_path=folder)):
                batch = Experiment(strategy, strategy_definition(strategy, STRATEGY), STRATEGY, keys,
                                   [(104,), (109,)], 'short', options, 2)
            deadline = time.monotonic()+40
            while batch.view()['state'] == 'running' and time.monotonic() < deadline:
                time.sleep(.05)
            if batch.view()['state'] == 'running':
                batch.stop()
            self.assertEqual(batch.view()['state'], 'done', batch.view())
            self.assertEqual(batch.view()['done'], 9)
            self.assertEqual(batch.view()['skipped'], 2)
            coverage = batch.view()['coverage']
            self.assertEqual((coverage['planned'], coverage['eligible']), (2, 1))
            self.assertEqual([(row['視窗'], row['期間']) for row in coverage['skipped']], [(1, '樣本內')])
            self.assertEqual({trial.fold for trial, _ in batch.results}, {2})
            held_out = [(trial, row) for trial, row in batch.results if trial.phase == '樣本外' and trial.values is not None]
            self.assertEqual({trial.values for trial, _ in held_out}, {(109,)})
            self.assertLess(held_out[-1][1]['淨損益'], held_out[0][1]['淨損益'])
            batch.request_detail(held_out[-1][0])
            deadline = time.monotonic()+25
            while batch.detail['state'] == 'running' and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertEqual(batch.detail['state'], 'done', batch.detail)
            detail = pd.read_pickle(batch.detail['path'])
            records = detail['Records']
            self.assertGreater(len(records), 0)
            self.assertEqual(records.open_Time.iloc[0].minute, 1)
            self.assertEqual(strategy.read_text(encoding='utf-8'), STRATEGY)
            self.assertFalse(list(root.glob('*.kbars')))
            from streamlit.testing.v1 import AppTest
            app = AppTest.from_file(str((Path(__file__).resolve().parents[1]/'app.py')))
            app.session_state['topic'] = '回測工作區與績效'
            app.session_state['workspace_path'] = str(strategy)
            app.session_state['snapshot_path'] = str(root/'latest.pkl')
            app.session_state['_parameter_validation_open'] = True
            with patch('parameter_ui.active_experiment', return_value=batch), patch(
                    'preferences.PREFERENCES_PATH', root/'preferences.json'), patch(
                    'preferences.FILTERS_PATH', root/'filters.json'):
                app.run(timeout=20)
                self.assertFalse(app.exception)
                self.assertEqual(app.number_input(key='_validation_worker_setting').value, 10)
                self.assertTrue(app.get('plotly_chart'))
                self.assertFalse((root/'latest.pkl').exists())
                from data import save_snapshot
                save_snapshot(SimpleNamespace(KBars_short=detail['KBars_short'],
                                              KBars_long=detail['KBars_short']),
                              {'Summary': detail['Summary'], 'Records': records}, root/'latest.pkl')
                app.run(timeout=20)
                app.radio(key='workspace_analysis_view').set_value('統計').run(timeout=20)
                reason = next(item for item in app.get('component_instance') if 'reason_statistics-' in item.proto.id)
                options = json.loads(reason.proto.json_args)
                event = {'revision': options['revision'], 'event_id': uuid4().hex,
                         'row_action': options['row_action_rows'][0], 'selection': {'rows': [], 'columns': []}}
                widget_states = app._tree.get_widget_states()
                widget_states.widgets.add(id=reason.proto.id, json_value=json.dumps(event))
                app._run(widget_states)
                self.assertFalse(app.exception)
                self.assertEqual(app.text_input(key='_parameter_reason').value, 'c1')
                self.assertEqual(app.session_state['topic'], '回測工作區與績效')
            batch.folder.cleanup()


class BrowserWatchTests(unittest.TestCase):
    def fake(self):
        stops = []
        run = SimpleNamespace(status={'state': 'running'}, closed_by_browser=False)
        run.stop = lambda: (stops.append(True), run.status.update(state='stopped'))
        return run, stops

    def test_closing_every_tab_stops_after_grace_but_reload_does_not(self):
        import parameter_validation
        run, stops = self.fake()
        states = iter([True, False, True, False, False, False, False])
        with patch.object(parameter_validation, 'BROWSER_GRACE', 2.5),                 patch.object(parameter_validation, 'browser_connected', lambda: next(states)),                 patch.object(parameter_validation.time, 'sleep', lambda _: None),                 patch.object(parameter_validation.time, 'monotonic', iter(range(100)).__next__):
            Experiment.watch_browser(run)
        self.assertEqual(stops, [True])
        self.assertTrue(run.closed_by_browser)

    def test_no_streamlit_server_never_stops(self):
        import parameter_validation
        run, stops = self.fake()
        calls = []

        def unknown():
            calls.append(1)
            if len(calls) > 5:
                run.status['state'] = 'done'
            return None
        with patch.object(parameter_validation, 'browser_connected', unknown),                 patch.object(parameter_validation.time, 'sleep', lambda _: None):
            Experiment.watch_browser(run)
        self.assertEqual(stops, [])
        self.assertIsNone(parameter_validation.browser_connected())


class IsolationTableTests(unittest.TestCase):
    def test_pairs_become_one_row_per_window_and_flag_differences(self):
        from parameter_validation import Trial, isolation_table
        windows = [('2024-01-01', '2024-04-01'), ('2024-04-01', '2024-07-01')]
        bar = (pd.Timestamp('2024-01-02'), pd.Timestamp('2024-03-29'))
        pairs = [(Trial(1, '時間隔離', '一般', None, bar, (1, 0, 0, 0), 0, False), {'淨損益': 100., '交易筆數': 3}),
                 (Trial(1, '時間隔離', '隔離', None, bar, (1, 0, 0, 0)), {'淨損益': 100., '交易筆數': 3}),
                 (Trial(2, '時間隔離', '一般', None, bar, (1, 0, 0, 0), 0, False), {'淨損益': 50., '交易筆數': 2}),
                 (Trial(2, '時間隔離', '隔離', None, bar, (1, 0, 0, 0)), {'淨損益': 20., '交易筆數': 2})]
        table = isolation_table(pairs, windows)
        self.assertEqual(table['窗'].tolist(), [1, 2])
        self.assertEqual(table['迄日'].tolist(), ['2024-03-31', '2024-06-30'])
        self.assertEqual(table['結果不同'].tolist(), [False, True])
        self.assertEqual(table['隔離差異'].tolist(), [0., -30.])

    def test_missing_half_is_not_flagged(self):
        from parameter_validation import Trial, isolation_table
        bar = (pd.Timestamp('2024-01-02'), pd.Timestamp('2024-03-29'))
        table = isolation_table([(Trial(1, '時間隔離', '一般', None, bar, (1, 0, 0, 0), 0, False),
                                  {'淨損益': 10., '交易筆數': 1})])
        self.assertFalse(table['結果不同'].iloc[0])


class RollingViewTests(unittest.TestCase):
    def test_rolling_view_renders_isolation_and_holdout_cards(self):
        from streamlit.testing.v1 import AppTest

        def view(base):
            import sys
            from pathlib import Path
            root = Path(base)
            sys.path.insert(0, str(root))
            import module_paths  # noqa: F401
            import streamlit as st
            from data import DEFAULT_SNAPSHOT, load_snapshot, history_for_mode
            from rolling_ui import render_rolling
            history = history_for_mode(load_snapshot(DEFAULT_SNAPSHOT, include_bars=False), 'short')
            st.session_state.setdefault('workspace_path', str(root/'backend'/'engine'/'default_strategy.py'))
            if history:
                held = {**history[0], 'metadata': {**history[0].get('metadata', {}), 'holdout': {'run': True}}}
                render_rolling(history[0], lambda *_: {'rolling': []}, [held, *history[1:]])

        from data import DEFAULT_SNAPSHOT
        if not Path(DEFAULT_SNAPSHOT).is_file():
            self.skipTest('no snapshot')
        with tempfile.TemporaryDirectory() as folder, \
                patch('preferences.FILTERS_PATH', Path(folder)/'filters.json'):
            app = AppTest.from_function(view, default_timeout=60,
                                          args=(str(_Path(__file__).resolve().parents[1]),))
            app.run()
            self.assertFalse(app.exception, app.exception)
            self.assertTrue(any(button.key == 'isolation_run' for button in app.button))

    def test_holdout_card_sets_periods_and_runs_holdout(self):
        from streamlit.testing.v1 import AppTest

        def view(base):
            import sys
            from pathlib import Path
            sys.path.insert(0, base)
            import module_paths  # noqa: F401
            import streamlit as st
            from rolling_ui import render_holdout
            render_holdout({'mode': 'long'}, [], lambda mode: st.session_state.update(holdout_called=mode))

        with tempfile.TemporaryDirectory() as folder,                 patch('preferences.PREFERENCES_PATH', Path(folder)/'preferences.json'),                 patch('preferences.FILTERS_PATH', Path(folder)/'filters.json'):
            import preferences
            app = AppTest.from_function(view, default_timeout=30, args=(str(_Path(__file__).resolve().parents[1]),))
            app.run()
            self.assertFalse(app.exception, app.exception)
            app.text_input(key='holdout_long_start').set_value('2020/01/02').run()
            app.text_input(key='holdout_long_holdout').set_value('2025-10-01').run()
            evaluation = preferences.load_evaluation()
            self.assertEqual(evaluation['periods']['long'], ['2020-01-02', ''])
            self.assertEqual(evaluation['holdout']['long'], '2025-10-01')
            self.assertEqual(app.text_input(key='holdout_long_start').value, '2020-01-02')
            self.assertEqual(preferences.run_evaluation('long')['period'], ['2020-01-02', '2025-09-30'])
            app.text_input(key='holdout_long_end').set_value('bad').run()
            self.assertTrue(app.error)
            self.assertEqual(preferences.load_evaluation()['periods']['long'], ['2020-01-02', ''])
            app.button(key='holdout_run').click().run()
            self.assertEqual(app.session_state['holdout_called'], 'long')


if __name__ == '__main__':
    unittest.main()
