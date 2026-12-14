"""Synthetic regression cases for futures sessions and validation isolation."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from exposure import daily_exposure, equity_at_marks, label_sessions, session_prices
from validation import run_validation, validation_windows


class ExposureTests(unittest.TestCase):
    def test_friday_night_and_holiday_map_to_next_observed_day(self):
        timestamps = pd.to_datetime([
            '2026-05-29 08:45', '2026-05-29 13:45', '2026-05-29 14:59',
            '2026-05-29 15:00', '2026-05-30 05:00', '2026-05-30 05:01', '2026-06-02 08:45',
        ])
        dates = label_sessions(timestamps, ['2026-05-29', '2026-06-02'])
        self.assertEqual(list(dates.session), ['日盤', '日盤', '盤外', '夜盤', '夜盤', '盤外', '日盤'])
        self.assertEqual(list(dates.date.iloc[3:5]), [pd.Timestamp('2026-06-02')]*2)
        self.assertTrue(pd.isna(dates.date.iloc[2]))

    def test_carry_over_and_instantaneous_high_from_ordered_fills(self):
        bars = pd.DataFrame({'Time': pd.to_datetime([
            '2026-05-29 08:45', '2026-05-29 13:45', '2026-05-29 15:00',
            '2026-05-30 05:00', '2026-06-01 08:45', '2026-06-01 13:45',
            '2026-06-02 08:45', '2026-06-02 13:45', '2026-06-02 15:00']),
            'close': 100, 'name': 'TX'})
        positions = {'events': [
            ('2026-05-29 08:45', 'TX', 2), ('2026-05-29 15:00', 'TX', 3),
            ('2026-05-29 15:00', 'TX', -2), ('2026-06-02 13:45', 'TX', -3)]}
        market = session_prices(bars)
        self.assertEqual(market.attrs['unassigned_night_bars'], 1)
        daily, sessions = daily_exposure(market, pd.DataFrame(), positions, 'TX')
        self.assertEqual(list(daily.end_qty), [2, 3, 0])
        self.assertEqual(list(daily.peak_qty), [2, 5, 3])
        self.assertEqual(sessions.loc[sessions.session.eq('夜盤'), 'peak_qty'].item(), 5)
        self.assertEqual(daily.iloc[-1].exits_qty, 3)

    def test_legacy_partial_close_and_costed_equity(self):
        bars = pd.DataFrame({'Time': pd.to_datetime([
            '2026-06-01 08:45', '2026-06-01 13:45', '2026-06-02 08:45', '2026-06-02 13:45']),
            'close': [100, 105, 107, 110], 'name': 'TX'})
        records = pd.DataFrame({'open_Time': [bars.Time[0]]*2, 'close_Time': [bars.Time[1], bars.Time[3]],
                                'qty': [1, 2], 'entry_price': [100, 100], 'exit_price': [105, 110],
                                'profit': [5, 20]})
        daily, _ = daily_exposure(session_prices(bars), records, {}, 'TX')
        self.assertEqual(list(daily.end_qty), [2, 0])
        self.assertEqual(list(daily.peak_qty), [3, 2])
        equity = equity_at_marks(daily, records, point_value=2, fee=1, tax_rate=0, slippage=.5, capital=100)
        self.assertEqual(list(equity.unrealized), [20, 0])
        self.assertEqual(list(equity.cost), [8, 12])
        self.assertEqual(list(equity.equity), [122, 138])


class ValidationTests(unittest.TestCase):
    def test_disjoint_out_of_sample_windows_and_fold_feature_cutoffs(self):
        days = pd.bdate_range('2026-01-01', '2026-04-30')
        bars = pd.DataFrame({'Time': days + pd.Timedelta(hours=9)})
        prepared, runs = [], []

        class Engine:
            def __init__(self, account_name, data_short=None, data_long=None, data_path=None):
                self.account_name, self.data_path = account_name, data_path
                self.data_short = bars if data_short is None else data_short
                self.data_long = bars if data_long is None else data_long

            def _ensure_datasets(self, config):
                pass

            def _normalize_kbars(self, source):
                return {'1T': source}

            def _get_primary_scale(self, config, source):
                return '1T'

            def _prepare_features(self, config):
                prepared.append(self.data_short.Time.max())

            def run(self, config, mode, window):
                runs.append(window)
                return {'Records': pd.DataFrame({'drawdown': [-2]}), 'Summary': {'TotalProfit': 5}}

        settings = dict(start='2026-01-01', end='2026-04-30', train_months=2, test_months=1)
        windows = validation_windows(settings)
        self.assertEqual(windows[0][2], windows[1][1])
        with TemporaryDirectory() as directory:
            result = run_validation(Path(directory)/'strategy.py',
                                    {'source': 'class StrategyConfig: pass', 'sha256': 'fixture'},
                                    'short', settings, Engine, {'account_name': 'fixture'}, lambda **_: None)
        self.assertEqual(prepared, [window[1] for window in runs])
        self.assertEqual(len(result['validation']), 4)
        self.assertLess(runs[1][1], runs[3][0])
        # 回撤改用權益 MDD：沒有 K 棒的假引擎算不出權益，欄位為 None (不再使用逐筆報酬累加的 Records.drawdown)
        self.assertIn('權益 MDD', result['validation'][1])
        self.assertIsNone(result['validation'][1]['權益 MDD'])


if __name__ == '__main__':
    unittest.main()
