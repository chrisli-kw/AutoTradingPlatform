"""Synthetic-only research tests: python -m unittest discover -s trader/backtester -p check_research.py."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research import (research_frame, entry_samples, selection_mask, describe, density,
                      forward_samples, quantile_report, time_stability, lag_relationship,
                      excursions, walk_forward)
from research_ui import compute, TOOLS


class ResearchTests(unittest.TestCase):
    def setUp(self):
        n = 600
        times = pd.date_range('2026-01-01 09:00', periods=n, freq='min')
        x = np.arange(n)
        self.bars = pd.DataFrame({'Time': times, 'tTime': times+pd.Timedelta(minutes=1),
            'close': 100+np.sin(x/10)+x*.01, 'high': 102+np.sin(x/10)+x*.01,
            'low': 98+np.sin(x/10)+x*.01, 'ATR': 10+np.sin(x/20), 'other': x.astype(float)})
        self.records = pd.DataFrame({'open_Time': times[[2, 2, 10, 200]],
            'close_Time': times[[6, 8, 14, 230]], 'entry_price': [100.]*4,
            'profit': [10., -5., 0., 30.], 'trade_type': ['long', 'short', 'long', 'long']})

    def config(self, tool):
        return dict(field='ATR', tool=tool, start=str(self.bars.Time.min()), end=str(self.bars.tTime.max()),
            scope='all', bins=20, bandwidth=1., threshold=10., horizons=[5, 20], horizon=5,
            quantiles=5, side=1, cost=2., folds=3, others=['other'], lags=[0, 2],
            period='month', selected_only=False, appearance='light', bars_token='synthetic')

    def test_schema_aliases_timezone_and_input_immutability(self):
        original = self.bars.rename(columns={'Time': 'time', 'close': 'Close', 'high': 'High'})
        original['time'] = original.time.dt.tz_localize('Asia/Taipei')
        expected = original.copy(deep=True)
        result = research_frame(original, ['ATR', 'high', 'close'])
        self.assertIn('high', result)
        self.assertIn('close', result)
        self.assertIsNone(result.Time.dt.tz)
        pd.testing.assert_frame_equal(original, expected)

    def test_describe_and_kde_handle_invalid_and_constant_values(self):
        stat, quality = describe(pd.Series([1., 2., 3., 4., np.nan, np.inf, -np.inf]))
        self.assertEqual(quality, {'總筆數': 7, '有效': 4, '缺失': 1, '非有限': 2})
        self.assertEqual(stat.loc['50%', '值'], 2.5)
        self.assertEqual(stat.loc['25%', '值'], 1.75)
        self.assertFalse(len(density(pd.Series([3.]*10))['x']))
        dist = density(pd.Series(np.linspace(-3, 3, 20001)), max_sample=500)
        self.assertEqual(dist['sample'], 500)
        self.assertTrue(np.isfinite(dist['y']).all())
        self.assertGreater(np.trapezoid(dist['y'], dist['x']), .98)

    def test_trade_intervals_use_union_not_enclosing_range(self):
        selected = self.records.iloc[[0, 2]]
        mask = selection_mask(self.bars, self.records, 'ATR', self.bars.Time.min(), self.bars.Time.max(), 'trades', selected)
        self.assertEqual(np.flatnonzero(mask).tolist(), list(range(2, 7))+list(range(10, 15)))
        empty = selection_mask(self.bars, self.records, 'ATR', self.bars.Time.min(), self.bars.Time.max(), 'trades', pd.DataFrame())
        self.assertFalse(empty.any())

    def test_entry_alignment_never_uses_future_signal_and_deduplicates(self):
        entries = entry_samples(self.bars, self.records, 'ATR')
        self.assertEqual(entries.bar_id.astype(int).tolist(), [1, 1, 9, 199])
        self.assertTrue(entries.available.le(entries.open_Time).all())
        self.assertTrue(entries.signal_Time.lt(entries.open_Time).all())
        mask = selection_mask(self.bars, self.records, 'ATR', self.bars.Time.min(), self.bars.Time.max(), 'entry')
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 9, 199])
        fallback = entry_samples(self.bars.drop(columns='tTime'), self.records, 'ATR')
        self.assertEqual(fallback.bar_id.astype(int).tolist(), [1, 1, 9, 199])

    def test_forward_horizons_respect_end_direction_cost_and_full_bars(self):
        bars = self.bars.iloc[:5].copy()
        bars['close'] = [100., 110., 121., 133.1, 146.41]
        mask = np.ones(5, dtype=bool)
        samples = forward_samples(bars, 'ATR', 1, mask, bars.Time.iloc[3], side=-1, cost_bps=10)
        self.assertEqual(len(samples), 2)  # Target availability is tTime, not bar start.
        np.testing.assert_allclose(samples.net_pct, [-10.1, -10.1])
        self.assertTrue(samples.target_Time.le(bars.Time.iloc[3]).all())
        self.assertEqual(quantile_report(samples, 5)['樣本數'].sum(), 2)

    def test_mae_mfe_exclude_partial_entry_and_exit_bars(self):
        bars = self.bars.iloc[:4].copy()
        bars['high'] = [1000., 110., 1000., 1000.]
        bars['low'] = [1., 95., 1., 1.]
        records = pd.DataFrame({'open_Time': [bars.Time.iloc[0]+pd.Timedelta(seconds=30)]*2,
            'close_Time': [bars.Time.iloc[2]+pd.Timedelta(seconds=30)]*2,
            'entry_price': [100., 100.], 'trade_type': ['long', 'short']})
        result = excursions(bars, records)
        self.assertEqual(result['完整K棒數'].tolist(), [1, 1])
        np.testing.assert_allclose(result.MFE_pct, [10., 5.])
        np.testing.assert_allclose(result.MAE_pct, [-5., -10.])
        records['close_Time'] = records.open_Time+pd.Timedelta(seconds=1)
        result = excursions(bars, records)
        self.assertTrue(result.MFE_pct.isna().all())

    def test_walk_forward_purges_labels_and_freezes_training_cutpoints(self):
        samples = forward_samples(self.bars, 'ATR', 20, np.ones(len(self.bars), dtype=bool), self.bars.tTime.max())
        report, costs = walk_forward(samples, 3, 5, 2.)
        self.assertEqual(len(report), 3)
        self.assertTrue(report['訓練最晚目標'].lt(report['測試起始']).all())
        changed = samples.copy()
        changed.loc[changed.Time.ge(report['測試起始'].iloc[0]), ['feature', 'net_pct']] = 1e6
        altered, _ = walk_forward(changed, 3, 5, 2.)
        columns = ['規則下界_不含', '規則上界_含', '訓練淨報酬_pct']
        pd.testing.assert_series_equal(report[columns].iloc[0], altered[columns].iloc[0])
        self.assertTrue(costs['平均淨報酬_pct'].diff().dropna().le(0).all())

    def test_all_tools_compute_without_mutating_inputs_or_empty_failures(self):
        expected = self.bars.copy(deep=True)
        for tool in TOOLS:
            with self.subTest(tool=tool):
                output = compute(self.bars, self.records, self.records.iloc[:1], self.config(tool))
                self.assertTrue(output['tables'])
                self.assertTrue(output['figures'])
                for title, chart in output['figures']:
                    chart.to_json()  # Validate Plotly specs, including box/heatmap.
        pd.testing.assert_frame_equal(self.bars, expected)
        config = self.config(TOOLS[0]); config['start'] = '2030-01-01'; config['end'] = '2030-01-02'
        self.assertEqual(compute(self.bars, self.records, None, config)['quality']['有效'], 0)

    def test_monthly_stats_and_positive_lag_are_exact(self):
        bars = pd.DataFrame({'Time': pd.to_datetime(['2025-12-31', '2026-01-01', '2026-01-02']),
                             'x': [1., 2., 9.], 'y': [0., 1., 2.]})
        report = time_stability(bars, 'x', [True]*3)
        self.assertEqual(report['樣本數'].tolist(), [1, 2])
        self.assertEqual(report['中位數'].tolist(), [1., 5.5])
        lag = lag_relationship(self.bars, 'other', 'other', np.ones(len(self.bars), dtype=bool), [0, 5])
        np.testing.assert_allclose(lag.Spearman, [1., 1.])
        self.assertEqual(lag['樣本數'].tolist(), [600, 595])

    def test_research_streamlit_tools_render_and_apply(self):
        from streamlit.testing.v1 import AppTest
        code = '''
import pandas as pd, numpy as np, streamlit as st
from research_ui import render_research
times=pd.date_range('2026-01-01 09:00',periods=300,freq='min')
bars=pd.DataFrame({'Time':times,'tTime':times+pd.Timedelta(minutes=1),
    'close':100+np.arange(300)*.1,'high':102+np.arange(300)*.1,
    'low':98+np.arange(300)*.1,'ATR':10+np.sin(np.arange(300)/10),'other':np.arange(300)})
records=pd.DataFrame({'open_Time':times[[3,50,100]],'close_Time':times[[15,65,120]],
    'entry_price':[100.]*3,'profit':[1.,-1.,0.],'trade_type':['long']*3})
render_research(bars,['close','high','low','ATR','other'],{'created_at':'fixture','Records':records},None,'KBars_short','1T','TX')
'''
        page = AppTest.from_string(code).run(timeout=20)
        self.assertFalse(page.exception)
        for tool in TOOLS[1:]:
            next(w for w in page.selectbox if w.label == '分析工具').set_value(tool).run()
            self.assertFalse(page.exception, tool)
            next(w for w in page.button if w.label == '套用區間並分析').click().run(timeout=20)
            self.assertFalse(page.exception, tool)
            self.assertFalse(page.error, tool)


if __name__ == '__main__':
    unittest.main()
