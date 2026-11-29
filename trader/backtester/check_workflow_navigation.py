"""Synthetic UI checks; no trading accounts, real strategy runs or user settings."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import save_snapshot


def select_row(page, prefix, predicate=None):
    component = next(e for e in page.get('component_instance') if e.proto.id.split('-')[-1] == prefix or prefix in e.proto.id)
    args = json.loads(component.proto.json_args)
    payload = json.loads(args['payload'])
    rows = [] if predicate is None else [next(i for i, r in enumerate(payload['data']) if predicate(dict(zip(payload['columns'], r))))]
    key = next(key for key in page.session_state.filtered_state if component.proto.id.endswith(key))
    page.session_state[key] = dict(revision=args['revision'], selection=dict(rows=rows, columns=[]))
    page.run()


def widget(page, kind, label):
    return next(w for w in getattr(page, kind) if w.label == label)


class NavigationChecks(unittest.TestCase):
    def app(self, source):
        import uuid
        path = self.folder/(uuid.uuid4().hex+'.py')
        path.write_text(source, encoding='utf-8')
        return AppTest.from_file(str(path))

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        for attr, filename in [('PREFERENCES_PATH', 'preferences.json'), ('FILTERS_PATH', 'filters.json')]:
            self.enterContext(patch('preferences.'+attr, self.folder/filename))
        settings = self.folder/'engine.json'
        settings.write_bytes(Path(__file__).with_name('engine_settings.json').read_bytes())
        self.enterContext(patch('engine_runtime.SETTINGS_PATH', settings))
        self.frame = pd.DataFrame({'Time': pd.date_range('2025-01-01', periods=800, freq='D'), 'name': 'TX',
                                   'open': 100., 'high': 102., 'low': 99., 'close': 101., 'volume': 10,
                                   'ATR': [float(i % 5) for i in range(800)]})

    def test_filter_rows_categories_typed_values_and_reopening(self):
        source = """
import streamlit as st
from filters import render_filters
frame, token = render_filters(st.session_state['frame'], 'trade_filters')
st.session_state['result'] = frame.index.tolist()
"""
        frame = pd.DataFrame({'reason': ['加碼 - c1', '加碼 - c1', '建倉 - c1'], 'profit': [12, -3, 5],
                              'time': pd.to_datetime(['2026-01-01', '2026-02-01', '2026-01-01'])})
        def open_page():
            p = self.app(source)
            p.session_state['frame'] = frame
            return p.run()
        page = open_page()
        self.assertFalse(page.toggle)
        widget(page, 'selectbox', '條件值').set_value('加碼 - c1').run()
        self.assertEqual(page.session_state['result'], [0, 1])
        widget(page, 'button', '＋').click().run()
        widget(page, 'selectbox', '條件 2 欄位').set_value('profit').run()
        ops = [w for w in page.selectbox if w.label.startswith('運算子')]
        ops[1].set_value('大於').run()
        widget(page, 'text_input', '條件值').set_value('0').run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['result'], [0])
        reopened = open_page()
        self.assertFalse(reopened.exception)
        self.assertEqual(reopened.session_state['result'], [0])
        self.assertEqual(len([w for w in reopened.selectbox if '欄位' in w.label]), 2)
        widget(reopened, 'button', '−').click().run()
        self.assertEqual(reopened.session_state['result'], [0, 2])
        widget(reopened, 'text_input', '條件值').set_value('invalid').run()
        self.assertTrue(reopened.error)
        self.assertEqual(reopened.session_state['result'], [])
        widget(reopened, 'button', '清除條件').click().run()
        self.assertEqual(open_page().session_state['result'], [0, 1, 2])

    def test_filter_clear_only_affects_its_own_block(self):
        source = """
import streamlit as st
from filters import render_filters
from filter_ui import seed_filters
if not st.session_state.get('seeded'):
    seed_filters('trade_filters', [dict(field='ATR',op='等於',value='2')])
    seed_filters('kbar_filters', [dict(field='ATR',op='等於',value='3')])
    st.session_state['seeded']=True
for key in ['trade_filters','kbar_filters']:
    filtered, _ = render_filters(st.session_state['frame'], key)
    st.session_state[key+'_count'] = len(filtered)
"""
        page = self.app(source)
        page.session_state['frame'] = self.frame
        page.run()
        [w for w in page.button if w.label == '清除條件'][0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['trade_filters_count'], 800)
        self.assertEqual(page.session_state['kbar_filters_count'], 160)

    def test_kbar_presets_manual_dates_limit_and_persisted_filters(self):
        source = """
import streamlit as st
from views import render_kbars
render_kbars(dict(mode='short',created_at='fixture',KBars_short={'1T':st.session_state['frame']},KBars_long={'1T':st.session_state['frame']}),None)
"""
        page = self.app(source)
        page.session_state['frame'] = self.frame
        page.run()
        self.assertFalse(page.exception)
        self.assertEqual(widget(page, 'number_input', '最多顯示 K 棒數').value, 5000)
        self.assertFalse(any(w.label == '依選取交易定位' for w in page.checkbox))
        self.assertTrue(widget(page, 'checkbox', '壓縮休市時間').value)
        widget(page, 'selectbox', '資料集').set_value('KBars_long').run()
        widget(page, 'radio', '瀏覽期間').set_value('近3個月').run()
        self.assertFalse(page.exception)
        dates = widget(page, 'date_input', '自訂起訖日').value
        self.assertEqual(dates[0], (self.frame.Time.iloc[-1]-pd.DateOffset(months=3)).date())
        self.assertEqual(dates[1], self.frame.Time.iloc[-1].date())
        widget(page, 'selectbox', '條件 1 欄位').set_value('ATR').run()
        next(w for w in page.selectbox if w.label.startswith('運算子')).set_value('小於').run()
        widget(page, 'text_input', '條件值').set_value('2').run()
        self.assertFalse(page.exception)
        before = json.loads(page.get('plotly_chart')[0].proto.spec)
        widget(page, 'text_input', '條件值').set_value('1').run()
        after = json.loads(page.get('plotly_chart')[0].proto.spec)
        self.assertLess(len(after['data'][0]['x']), len(before['data'][0]['x']))
        widget(page, 'text_input', '條件值').set_value('-1').run()
        self.assertFalse(page.exception)
        self.assertFalse(page.get('plotly_chart'))
        reopened = self.app(source)
        reopened.session_state['frame'] = self.frame
        reopened.run()
        self.assertFalse(reopened.exception)
        self.assertEqual(widget(reopened, 'selectbox', '資料集').value, 'KBars_long')
        self.assertEqual(widget(reopened, 'text_input', '條件值').value, '-1')
        self.assertFalse(reopened.get('plotly_chart'))

    def test_daily_chart_is_lazy_and_panel_order_survives_reopening(self):
        import analytics
        from preferences import load_performance_order
        records = pd.DataFrame(dict(open_Time=pd.to_datetime(['2026-01-01', '2026-02-01']),
                                    close_Time=pd.to_datetime(['2026-01-02', '2026-02-02']),
                                    entry_price=[100., 100.], profit=[5., -2.], qty=[1, 1], trade_type=['short']*2))
        path = self.folder/'lazy.pkl'
        save_snapshot(SimpleNamespace(KBars_long={'1T':self.frame}, KBars_short={'1T':self.frame}),
                      {'Summary': {}, 'Records': records}, path, mode='short')
        def open_page():
            page = AppTest.from_file(str(Path(__file__).with_name('app.py')))
            page.session_state['snapshot_path'] = str(path)
            return page
        page = open_page()
        with patch('analytics.cached_daily_catalog', side_effect=AssertionError('daily prices must stay lazy')):
            page.run()
        self.assertFalse(page.exception)
        self.assertFalse(widget(page, 'toggle', '顯示日 K 與均線').value)
        self.assertEqual(len(page.get('plotly_chart')), 6)
        widget(page, 'toggle', '顯示日 K 與均線').set_value(True).run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get('plotly_chart')), 7)
        price = json.loads(page.get('plotly_chart')[0].proto.spec)
        self.assertEqual([trace['type'] for trace in price['data']], ['candlestick', 'scatter', 'scatter', 'scatter'])
        page.session_state['controls_performance_drawdown'] = dict(action='reorder', id='drag1', source='performance_drawdown', target='performance_balance', before=True)
        page.run()
        self.assertFalse(page.exception)
        self.assertLess(load_performance_order().index('drawdown'), load_performance_order().index('balance'))
        page.session_state['controls_performance_balance'] = dict(action='reorder', id='drag2', source='performance_balance', target='performance_drawdown', before=True)
        page.run()
        self.assertFalse(page.exception)
        self.assertLess(load_performance_order().index('balance'), load_performance_order().index('drawdown'))
        page.run()
        self.assertFalse(page.exception)
        self.assertLess(load_performance_order().index('balance'), load_performance_order().index('drawdown'))
        reopened = open_page()
        with patch('analytics.cached_daily_catalog', side_effect=AssertionError('reopen should default to daily off')):
            reopened.run()
        self.assertFalse(reopened.exception)
        self.assertFalse(widget(reopened, 'toggle', '顯示日 K 與均線').value)
        self.assertEqual(reopened.session_state['performance_order'], load_performance_order())
        first = json.loads(reopened.get('plotly_chart')[0].proto.spec)
        self.assertTrue(first['data'][0]['name'].endswith('balance'))
        widget(page, 'toggle', '顯示日 K 與均線').set_value(False)
        with patch('analytics.cached_daily_catalog', side_effect=AssertionError('disabled daily cannot load bars')):
            page.run()
        self.assertFalse(page.exception)

    def test_bulk_history_clear_keeps_best_and_other_mode_with_atomic_failure_safety(self):
        from data import clear_history_except_best, load_snapshot, history_for_mode, set_history_mark
        path = self.folder/'prune.pkl'
        tester = SimpleNamespace(KBars_short={'1T':self.frame}, KBars_long={'1T':self.frame})
        for index, (mode, profit) in enumerate([('short',100), ('short',500), ('long',1000), ('long',600), ('short',500), ('short',50)]):
            save_snapshot(tester, {'Summary': {'TotalProfit':profit}, 'Records':pd.DataFrame({'profit':[profit]})},
                          path, mode=mode, bars_key='batch'+str(index), history_limit=100)
        payload = load_snapshot(path, include_bars=False)
        current = history_for_mode(payload,'short')[0]
        set_history_mark(path, current['created_at'], True)
        payload = load_snapshot(path, include_bars=False)
        best = next(item for item in history_for_mode(payload,'short') if item['Summary']['TotalProfit']==500)
        long_ids = [item['created_at'] for item in history_for_mode(payload,'long')]
        original = path.read_bytes()
        original_bars = {item.name for item in path.with_suffix('.kbars').glob('*.pkl')}
        with patch('data._atomic_pickle', side_effect=OSError('fixture write failure')):
            with self.assertRaises(OSError):
                clear_history_except_best(path,'short')
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual({item.name for item in path.with_suffix('.kbars').glob('*.pkl')}, original_bars)
        result = clear_history_except_best(path,'short')
        self.assertEqual(result, {'removed':3,'retained_id':best['created_at']})
        after = load_snapshot(path, include_bars=False)
        remaining = history_for_mode(after,'short')
        self.assertEqual(len(remaining),1)
        self.assertEqual(remaining[0]['Summary']['TotalProfit'],500)
        self.assertTrue(remaining[0]['marked'])
        self.assertEqual(remaining[0]['Records'].profit.tolist(),[500])
        self.assertEqual([item['created_at'] for item in history_for_mode(after,'long')],long_ids)
        self.assertEqual(after['created_at'],best['created_at'])
        self.assertTrue(after['marked'])
        self.assertTrue((path.parent/best['bars_file']).is_file())
        self.assertEqual(len(list(path.with_suffix('.kbars').glob('*.pkl'))),3)

    def test_indicator_choices_survive_selection_schema_navigation_and_reopening(self):
        from preferences import save_source_paths
        from workspace import STRATEGY_CLASSES
        script = self.folder/'strategy.py'
        script.write_text(''.join(f'class {name}: pass\n' for name in STRATEGY_CLASSES), encoding='utf-8')
        records = pd.DataFrame(dict(open_Time=pd.to_datetime(['2026-01-01','2026-02-01']),
                                    close_Time=pd.to_datetime(['2026-01-02','2026-02-02']), name='TX',
                                    entry_price=100., exit_price=101., profit=1., qty=1, trade_type='short'))
        path = self.folder/'indicators.pkl'
        save_snapshot(SimpleNamespace(KBars_short={'1T':self.frame,'5T':self.frame},
                                      KBars_long={'1T':self.frame.drop(columns='ATR')}),
                      {'Summary': {}, 'Records': records}, path, mode='short')
        save_source_paths(script, path)
        app = str(Path(__file__).with_name('app.py'))
        page = AppTest.from_file(app).run()
        widget(page, 'radio', '檢視主題').set_value('交易與 KBar 分析').run()
        self.assertFalse(page.exception)
        self.assertEqual(widget(page, 'multiselect', '折線指標（各自使用獨立縱軸）').value, [])
        widget(page, 'multiselect', '折線指標（各自使用獨立縱軸）').set_value(['ATR']).run()
        select_row(page, 'trades-', lambda row: row['profit'] == 1.)
        self.assertFalse(page.exception)
        self.assertEqual(widget(page, 'multiselect', '折線指標（各自使用獨立縱軸）').value, ['ATR'])
        widget(page, 'button', '顯示全部 K 線／清除選取').click().run()
        widget(page, 'selectbox', 'K 線週期').set_value('5T').run()
        self.assertEqual(widget(page, 'multiselect', '折線指標（各自使用獨立縱軸）').value, ['ATR'])
        widget(page, 'selectbox', '資料集').set_value('KBars_long').run()
        self.assertFalse(page.exception)
        self.assertEqual(widget(page, 'multiselect', '折線指標（各自使用獨立縱軸）').value, ['ATR'])
        widget(page, 'selectbox', '資料集').set_value('KBars_short').run()
        widget(page, 'radio', '檢視主題').set_value('回測工作區與績效').run()
        widget(page, 'radio', '檢視主題').set_value('交易與 KBar 分析').run()
        self.assertEqual(widget(page, 'multiselect', '折線指標（各自使用獨立縱軸）').value, ['ATR'])
        reopened = AppTest.from_file(app).run()
        self.assertFalse(reopened.exception)
        self.assertEqual(reopened.session_state['topic'], '交易與 KBar 分析')
        self.assertEqual(widget(reopened, 'multiselect', '折線指標（各自使用獨立縱軸）').value, ['ATR'])
        spec = json.loads(reopened.get('plotly_chart')[0].proto.spec)
        self.assertEqual(spec['data'][0]['xaxis'], spec['data'][1]['xaxis'])
        self.assertEqual(spec['layout']['yaxis2']['overlaying'], 'y')
        widget(reopened, 'button', '清除全部選取').click().run()
        self.assertEqual(widget(reopened, 'multiselect', '折線指標（各自使用獨立縱軸）').value, [])
        final = AppTest.from_file(app).run()
        self.assertEqual(final.session_state['topic'], '交易與 KBar 分析')
        self.assertEqual(widget(final, 'multiselect', '折線指標（各自使用獨立縱軸）').value, [])

    def test_year_month_reason_and_trade_drillthrough_in_real_app(self):
        records = pd.DataFrame({'open_Time': pd.to_datetime(['2025-01-01','2026-01-01','2026-02-01','2026-02-02']),
                                'close_Time': pd.to_datetime(['2025-01-02','2026-01-02','2026-02-02','2026-02-03']),
                                'open_reason': ['建倉 - c1','加碼 - c1','加碼 - c1','建倉 - c2'],
                                'close_reason': ['停利 - c1','停損 - c1','停利 - c1','停利 - c2'],
                                'profit': [1., -2., 3., 4.], 'entry_price': 100., 'exit_price': 101.,
                                'name': 'TX', 'qty': 1, 'trade_type': 'short'})
        path = self.folder/'snapshot.pkl'
        save_snapshot(SimpleNamespace(KBars_long={'1T':self.frame},KBars_short={'1T':self.frame}),
                      {'Summary': {}, 'Records': records}, path, mode='short')
        page = AppTest.from_file(str(Path(__file__).with_name('app.py')))
        page.session_state['snapshot_path'] = str(path)
        page.session_state['topic'] = '年度／月份與條件統計'
        page.run()
        self.assertFalse(page.exception)
        select_row(page, 'annual_statistics-', lambda row: row['year'] == 2026)
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['_condition_period'], (2026, None))
        self.assertTrue(any('monthly_statistics-' in e.proto.id for e in page.get('component_instance')))
        select_row(page, 'monthly_statistics-', lambda row: row['month'] == 2)
        self.assertEqual(page.session_state['_condition_period'], (2026, 2))
        widget(page, 'radio', '條件類型').set_value('加碼').run()
        select_row(page, 'reason_statistics-', lambda row: row['open_reason'] == '加碼 - c1')
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['topic'], '交易與 KBar 分析')
        table = next(e for e in page.get('component_instance') if 'trades-' in e.proto.id)
        payload = json.loads(json.loads(table.proto.json_args)['payload'])
        self.assertEqual(len(payload['data']), 1, (payload, page.session_state.filtered_state))
        self.assertEqual(payload['data'][0][payload['columns'].index('profit')], 3.)
        widget(page, 'radio', '檢視主題').set_value('年度／月份與條件統計').run()
        self.assertFalse(page.exception)
        widget(page, 'button', '← 返回年度統計').click().run()
        self.assertIsNone(page.session_state['_condition_period'])
        widget(page, 'radio', '進出場').set_value('出場').run()
        widget(page, 'radio', '條件類型').set_value('停利').run()
        self.assertFalse(page.exception)
        select_row(page, 'reason_statistics-', lambda row: row['close_reason'] == '停利 - c2')
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['topic'], '交易與 KBar 分析')


if __name__ == '__main__':
    unittest.main()
