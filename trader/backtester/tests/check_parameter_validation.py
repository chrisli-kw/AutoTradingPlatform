"""Regression coverage for parameter binding and the isolated process pipeline."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from parameter_grid import collapse_equivalent, combinations, literal_options, parameter_values, replace_literals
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


if __name__ == '__main__':
    unittest.main()
