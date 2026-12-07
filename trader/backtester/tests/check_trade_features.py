"""Feature alignment, rankings and drill-through for synthetic backtest records."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
from streamlit.testing.v1 import AppTest

from data import save_snapshot
from trade_feature_ui import exit_comparison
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
        cross = exit_comparison(self.trades, self.trades.head(3), '停損 - c17', {'match': 'AND', 'conditions': []})
        self.assertEqual(trade_target(cross, 'exit', '停損 - c17').tolist(), [1, 1, 1, 0, 0, 0])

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

    def test_annual_monthly_and_reason_rows_open_features(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            snapshot = root/'fixture.pkl'
            tester = SimpleNamespace(KBars_long={'1T': self.bars}, KBars_short={'1T': self.bars})
            save_snapshot(tester, {'Summary': {}, 'Records': self.trades}, snapshot, mode='short')
            app = AppTest.from_file(str((Path(__file__).resolve().parents[1]/'app.py')))
            app.session_state['topic'] = '回測工作區與績效'
            app.session_state['snapshot_path'] = str(snapshot)
            app.session_state['history_mode'] = 'short'

            def event(prefix, row=0, action=None):
                component = next(item for item in app.get('component_instance') if prefix in item.proto.id)
                options = json.loads(component.proto.json_args)
                value = dict(revision=options['revision'], selection_session=options.get('selection_session'),
                             event_id=uuid4().hex, selection={'rows': [] if action else [row], 'columns': []})
                if action:
                    value.update(row_action=row, row_action_id=action)
                    self.assertTrue(any(action == item['id'] and row in item['rows'] for item in options['extra_row_actions']))
                states = app._tree.get_widget_states()
                states.widgets.add(id=component.proto.id, json_value=json.dumps(value))
                app._run(states)
                self.assertFalse(app.exception)

            with patch('preferences.PREFERENCES_PATH', root/'preferences.json'), patch(
                    'preferences.FILTERS_PATH', root/'filters.json'):
                app.run()
                app.radio(key='workspace_analysis_view').set_value('統計').run()
                event('annual_statistics-', action='features')
                self.assertEqual(app.radio(key='trade_analysis_view').value, '特徵關聯')
                limit = app.number_input(key='trade_feature_limit')
                self.assertEqual((limit.value, limit.max), (5, 7))
                self.assertTrue(app.get('plotly_chart'))
                chart = next(item for item in app.get('plotly_chart') if 'trade_feature_aligned' in item.proto.id)
                self.assertTrue(any(series.get('yaxis') == 'y2' for series in json.loads(chart.proto.spec)['data']))
                app.selectbox(key='trade_feature_time').set_value('出場前').run()
                for table_id in ('trade_feature_rank_最高', 'trade_feature_rank_最低', 'trade_feature_all'):
                    item = next(item for item in app.get('component_instance') if table_id in item.proto.id)
                    table = json.loads(json.loads(item.proto.json_args)['payload'])
                    self.assertIn('出場前最有效K棒數', table['columns'])
                event('trades-')
                self.assertTrue(any('trade_feature_single_path' in item.proto.id for item in app.get('plotly_chart')))
                app.button(key='return_to_trade_condition').click().run()
                event('annual_statistics-')
                event('monthly_statistics-', action='features')
                self.assertEqual(app.radio(key='trade_analysis_view').value, '特徵關聯')
                app.button(key='return_to_trade_condition').click().run()
                event('reason_statistics-', action='features')
                self.assertEqual(app.radio(key='trade_analysis_view').value, '特徵關聯')
                self.assertTrue(any('建倉 - c1' in item.value for item in app.text))

    def test_two_trades_automatically_list_both_ends_of_percentile_comparison(self):
        app = AppTest.from_string("""
import streamlit as st
from trade_feature_ui import render_trade_features
trades = st.session_state['trades']
data = dict(mode='short', created_at='two-trades', Records=trades,
            KBars_short={'1T': st.session_state['bars']})
render_trade_features(data, trades, trades.iloc[[1]], {'match': 'AND', 'conditions': []}, None)
""")
        app.session_state['trades'] = self.trades.iloc[:2]
        app.session_state['bars'] = self.bars
        with TemporaryDirectory() as folder, patch('preferences.FILTERS_PATH', Path(folder)/'filters.json'):
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.toggle(key='trade_feature_custom_lines').value)
            app.number_input(key='trade_feature_limit').set_value(3).run()
            self.assertFalse(app.exception)
            tables = {}
            for item in app.get('component_instance'):
                if 'trade_feature_percentiles_' not in item.proto.id:
                    continue
                payload = json.loads(json.loads(item.proto.json_args)['payload'])
                tables[item.proto.id.rsplit('trade_feature_percentiles_', 1)[-1]] = payload
            self.assertEqual({name: len(payload['data']) for name, payload in tables.items()},
                             {'最偏離': 3, '最接近': 3})
            strongest = tables['最偏離']
            row = next(row for row in strongest['data'] if row[0] == 'close_diff30')
            self.assertEqual(row[strongest['columns'].index('篩選結果百分位（％）')], 75)


if __name__ == '__main__':
    unittest.main()
