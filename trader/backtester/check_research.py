"""Synthetic-only research tests: python -m unittest discover -s trader/backtester -p check_research.py."""
import json
import sys
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research import (research_frame, entry_samples, selection_mask, describe, density,
                      forward_samples, quantile_report, time_stability, lag_relationship,
                      excursions, walk_forward, conditional_returns)
from research_ui import compute, TOOLS


def apply_formula(page, value):
    component = next(element for element in page.get('component_instance')
                     if json.loads(element.proto.json_args).get('formula') is True)
    revision = json.loads(component.proto.json_args)['revision']
    states = page._tree.get_widget_states()
    states.widgets.add(id=component.proto.id, json_value=json.dumps(dict(revision=revision, value=value)))
    page._run(states)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch('preferences.FILTERS_PATH', Path(directory.name)/'filters.json'))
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

    def test_combined_conditions_count_forward_bars_before_filtering(self):
        bars = self.bars.copy()
        bars['tag'] = np.where(np.arange(len(bars)) % 10 == 0, 'signal', 'other')
        bars['ATR'] = np.nan  # An unrelated missing main field must not remove returns.
        conditions = [dict(field='tag', op='等於', value='signal'), dict(field='other', op='小於', value='25')]
        expected = bars.copy(deep=True)
        report, details, mask = conditional_returns(bars, 'ATR', np.ones(len(bars), bool), conditions,
            'AND', [5, 60, 120], bars.tTime.max(), cost_bps=10.)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 10, 20])
        self.assertEqual(report.loc[report['樣本'].eq('符合組合條件'), '樣本數'].tolist(), [3, 3, 3])
        for horizon in [5, 60, 120]:
            observed = details.loc[details['後續棒數'].eq(horizon)]
            returns = (bars.close.iloc[np.array([0,10,20])+horizon].to_numpy()/bars.close.iloc[[0,10,20]].to_numpy()-1)*100-.1
            np.testing.assert_allclose(observed.net_pct, returns)
        pd.testing.assert_frame_equal(bars, expected)
        empty, _, _ = conditional_returns(bars, 'ATR', np.ones(len(bars), bool),
            [dict(field='tag', op='等於', value='missing')], 'AND', [5], bars.tTime.max())
        self.assertEqual(empty.loc[empty['樣本'].eq('符合組合條件'), '樣本數'].iloc[0], 0)

    def test_combined_datetime_or_conditions_and_endpoint_use_exact_seconds(self):
        conditions = [dict(field='Time', op='介於', value='2026-01-01 09:02:30', upper='2026-01-01 09:04:30'),
                      dict(field='other', op='等於', value='10')]
        end = self.bars.tTime.iloc[12]
        report, details, mask = conditional_returns(self.bars, 'ATR', np.ones(len(self.bars), bool),
            conditions, 'OR', [5], end, side=-1)
        self.assertEqual(np.flatnonzero(mask).tolist(), [3, 4, 10])
        self.assertEqual(details.Time.tolist(), self.bars.Time.iloc[[3,4]].tolist())
        self.assertTrue(details.target_Time.le(end).all())
        self.assertEqual(report.loc[report['樣本'].eq('符合組合條件'), '樣本數'].iloc[0], 2)

    def test_formula_uses_original_bars_and_supports_typed_filter_rows(self):
        bars = self.bars.assign(std15=11., cum_high=self.bars.close + np.where(self.bars.other < 3, 40, 0))
        conditions = [dict(field='other', op='大於', value='0'),
                      dict(expression='atr < std15 and (atr * 3 < cum_high - price)')]
        _, details, mask = conditional_returns(bars, 'ATR', np.ones(len(bars), bool), conditions,
                                               'AND', [5], bars.tTime.max())
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 2])
        self.assertEqual(details.target_Time.tolist(), bars.tTime.iloc[[6, 7]].tolist())

    def test_formula_reports_unknown_fields_and_rejects_calls(self):
        from filters import apply_filters
        for expression in ('missing > 3', 'ATR.shift(-1) > 3', 'ATR + 3', 'ATR ** 4 > 3'):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                apply_filters(self.bars, [dict(expression=expression)])
        data = pd.DataFrame({'x': [0., 2., np.nan], 'tag': ['A', 'B', 'B']})
        matched = apply_filters(data, [dict(expression='not (5 / x > 3) or tag == "A"')])
        self.assertEqual(matched.index.tolist(), [0, 1])

    def test_formula_only_pauses_and_restores_dropdown_conditions(self):
        from streamlit.testing.v1 import AppTest
        code = r'''
import pandas as pd
import streamlit as st
from filter_ui import render_filters, seed_filters
if not st.session_state.get('fixture'):
    seed_filters('formula-toggle', [dict(field='ATR', op='\u5c0f\u65bc', value='5')])
    st.session_state['fixture'] = True
filtered, _ = render_filters(pd.DataFrame({'ATR': [3, 8, 12]}), 'formula-toggle', allow_formula=True)
st.session_state['matched'] = filtered.ATR.tolist()
'''
        page = AppTest.from_string(code).run()
        apply_formula(page, 'ATR > 6')
        self.assertEqual(page.session_state['matched'], [])
        page.toggle[0].set_value(False).run()
        self.assertFalse(page.selectbox)
        self.assertFalse(page.radio)
        self.assertEqual(page.session_state['matched'], [8, 12])
        page.toggle[0].set_value(True).run()
        self.assertEqual(page.text_input[0].value, '5')
        self.assertEqual(page.session_state['matched'], [])

    def test_monthly_stats_and_positive_lag_are_exact(self):
        bars = pd.DataFrame({'Time': pd.to_datetime(['2025-12-31', '2026-01-01', '2026-01-02']),
                             'x': [1., 2., 9.], 'y': [0., 1., 2.]})
        report = time_stability(bars, 'x', [True]*3)
        self.assertEqual(report['樣本數'].tolist(), [1, 2])
        self.assertEqual(report['中位數'].tolist(), [1., 5.5])
        lag = lag_relationship(self.bars, 'other', 'other', np.ones(len(self.bars), dtype=bool), [0, 5])
        np.testing.assert_allclose(lag.Spearman, [1., 1.])
        self.assertEqual(lag['樣本數'].tolist(), [600, 595])

    def test_large_combination_details_preview_and_export_are_bounded(self):
        import json
        from streamlit.testing.v1 import AppTest
        code = '''
import hashlib, numpy as np, pandas as pd, streamlit as st
from research_ui import render_research, TOOLS
key=hashlib.sha256(b'KBars_short:1T:TX').hexdigest()[:12]
st.session_state.setdefault('study-tool-'+key,TOOLS[-1])
times=pd.date_range('2026-01-01',periods=7000,freq='min')
bars=pd.DataFrame({'Time':times,'close':100+np.arange(7000)*.01,'ATR':np.arange(7000,dtype=float)})
render_research(bars,['ATR'],{'created_at':'large-fixture','Records':pd.DataFrame()},None,'KBars_short','1T','TX')
'''
        page = AppTest.from_string(code).run(timeout=20)
        next(w for w in page.button if w.label == '套用區間並分析').click().run(timeout=20)
        self.assertFalse(page.exception)
        details = page.session_state['_research_result'][1]['tables'][1][1]
        self.assertGreater(len(details), 20000)
        payloads = [json.loads(e.proto.json_args) for e in page.get('component_instance')]
        tables = [json.loads(item['payload']) for item in payloads if 'payload' in item]
        self.assertEqual(max(len(table['data']) for table in tables), 1000)
        self.assertNotIn('_research_table_csv', page.session_state.filtered_state)
        next(w for w in page.button if w.label == '產生完整 符合條件的前瞻樣本 CSV').click().run(timeout=20)
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['_research_table_csv'][2].count(b'\n'), len(details)+1)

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
            if tool == TOOLS[-1]:
                apply_formula(page, 'atr < other and Close > 100')
            next(w for w in page.button if w.label == '套用區間並分析').click().run(timeout=20)
            self.assertFalse(page.exception, tool)
            self.assertFalse(page.error, tool)


if __name__ == '__main__':
    unittest.main()
