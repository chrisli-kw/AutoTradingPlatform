"""Feature alignment and rankings for synthetic backtest records."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import unittest

import pandas as pd

from trade_features import FeatureBars, best_lag_columns, feature_columns, rank_features, trade_target


class TradeFeatureTests(unittest.TestCase):
    def setUp(self):
        times = pd.date_range('2024-06-01 08:45', periods=22, freq='min')
        self.bars = pd.DataFrame({'Time': times, 'tTime': times+pd.Timedelta(minutes=1), 'name': 'TX',
                                  'open': 100., 'high': 105., 'low': 95., 'close': 100., 'volume': 100,
                                  'Amount': 10000., 'period': 1, 'date': 20240601, 'yClose': 99.,
                                  'close_diff30': range(22), 'diff_atr30': range(21, -1, -1),
                                  'fixed': 10., **{f'indicator_{n}': range(22) for n in range(4)}})
        self.trades = pd.DataFrame({'open_Time': times[[2, 5, 8, 11, 14, 17]],
                                    'close_Time': times[[4, 7, 10, 13, 16, 19]],
                                    'profit': [-3., -2., -1., 1., 2., 3.], 'qty': 1,
                                    'entry_price': 100., 'exit_price': 101., 'name': 'TX',
                                    'trade_type': 'long', 'open_reason': '建倉 - c1',
                                    'close_reason': ['停損 - c17']*3+['停利 - c1']*3})

    def test_alignment_correlation_and_holding_bounds(self):
        self.assertNotIn('Amount', feature_columns(self.bars))
        self.assertNotIn('period', feature_columns(self.bars))
        self.assertIn('close_diff30', feature_columns(self.bars))
        fields = ['close_diff30', 'diff_atr30', 'fixed']
        model = FeatureBars(self.bars)
        values = model.snapshots(self.trades, fields, 'open_Time')
        self.assertEqual(values.close_diff30.tolist(), [1, 4, 7, 10, 13, 16])
        stale = model.indices(pd.DatetimeIndex([self.bars.tTime.iloc[-1]+pd.Timedelta(days=1)]))
        self.assertEqual(list(stale), [-1])
        ranked = rank_features(values, trade_target(self.trades, 'profit')).set_index('特徵')
        self.assertAlmostEqual(ranked.loc['close_diff30', 'Spearman ρ'], 1.)
        self.assertAlmostEqual(ranked.loc['diff_atr30', 'Spearman ρ'], -1.)
        self.assertTrue(pd.isna(ranked.loc['fixed', 'Spearman ρ']))
        bands = model.aligned(self.trades, 'close_diff30', 'close_Time', 4)
        self.assertEqual(bands['count'].tolist(), [0, 0, 6, 6, 6])

    def test_lag_profiles_find_known_best_bar_and_exclude_pre_entry_for_exit(self):
        model = FeatureBars(self.bars.assign(probe=[0, 9, 3, 1, -5, 2, 2, 12, 1, 3, 4, 0,
                                                      4, -6, -1, 5, 4, -2, 0, 0, 0, 0]))
        outcome = trade_target(self.trades, 'profit')
        entries = model.lag_correlations(self.trades, ['probe'], 'open_Time', outcome, 3)
        best = best_lag_columns(entries, '進場前最有效K棒數').iloc[0]
        self.assertEqual((best['進場前最有效K棒數'], best['最佳棒有效交易']), (1, 6))
        self.assertAlmostEqual(best['最佳棒 ρ'], 1.)
        exits = model.lag_correlations(self.trades, ['probe'], 'close_Time', outcome, 3)['probe']
        self.assertEqual(exits['count'].tolist(), [6, 6, 0])
        self.assertTrue(pd.isna(exits['ρ'].iloc[-1]))

if __name__ == '__main__':
    unittest.main()
