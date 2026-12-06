"""Regression coverage for parameter binding and the isolated process pipeline."""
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
            app = AppTest.from_file(str(Path(__file__).with_name('app.py')))
            app.session_state['topic'] = '回測工作區與績效'
            app.session_state['workspace_path'] = str(strategy)
            app.session_state['snapshot_path'] = str(root/'latest.pkl')
            app.session_state['_parameter_validation_open'] = True
            with patch('parameter_ui.active_experiment', return_value=batch), patch(
                    'preferences.PREFERENCES_PATH', root/'preferences.json'):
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


if __name__ == '__main__':
    unittest.main()
