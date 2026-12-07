"""Synthetic UI checks; no trading accounts, real strategy runs or user settings."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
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


def select_row(page, prefix, predicate=None, wire=False):
    component = next(e for e in page.get('component_instance') if e.proto.id.split('-')[-1] == prefix or prefix in e.proto.id)
    args = json.loads(component.proto.json_args)
    payload = json.loads(args['payload'])
    rows = [] if predicate is None else [next(i for i, r in enumerate(payload['data']) if predicate(dict(zip(payload['columns'], r))))]
    key = next(key for key in page.session_state.filtered_state if component.proto.id.endswith(key))
    import uuid
    event = dict(revision=args['revision'], event_id=uuid.uuid4().hex,
                 selection_session=args.get('selection_session'), selection=dict(rows=rows, columns=[]))
    if wire:
        states = page._tree.get_widget_states()
        states.widgets.add(id=component.proto.id,json_value=json.dumps(event))
        page._run(states)
    else:
        page.session_state[key] = event
        page.run()


def widget(page, kind, label):
    return next(w for w in getattr(page, kind) if w.label == label)


class NavigationChecks(unittest.TestCase):
    def test_research_preview_confirmation_saves_configured_script(self):
        from workspace import STRATEGY_CLASSES, read_workspace

        script = self.folder/'strategy.py'
        prefix = ''.join(f'class {name}:\n    value = 1\n\n' for name in STRATEGY_CLASSES[:-1])
        original = prefix+"""class StrategyConfig:
    Features = ['ATR']

    @staticmethod
    def add_features(df, scale='1T'):
        return df
"""
        script.write_text(original, encoding='utf-8')
        snapshot = self.folder/'research.pkl'
        save_snapshot(SimpleNamespace(KBars_long={'1T': self.frame}, KBars_short={'1T': self.frame}),
                      {'Summary': {}, 'Records': pd.DataFrame()}, snapshot, mode='short')
        page = AppTest.from_file(str((Path(__file__).resolve().parents[1]/'app.py')))
        page.session_state['snapshot_path'] = str(snapshot)
        page.session_state['workspace_path'] = str(script)
        page.session_state['topic'] = '欄位研究'
        def preview_and_save(previous_source):
            widget(page, 'button', '套用區間並分析').click().run()
            self.assertFalse(page.exception)
            self.assertTrue(any(metric.label == '原始權重覆蓋' for metric in page.metric))
            self.assertTrue(page.get('plotly_chart'))
            with patch('research_ui.compute_batch', side_effect=AssertionError('switching tabs must reuse the batch')):
                widget(page, 'radio', '分析結果分頁').set_value('欄位分布').run()
                self.assertTrue(any(metric.label == '得分' for metric in page.metric))
                widget(page, 'radio', '分析結果分頁').set_value('綜合評估結果').run()
            widget(page, 'button', '加入交易策略').click().run()
            self.assertEqual(script.read_text(encoding='utf-8'), previous_source)
            editor = next(item for item in page.get('component_instance')
                          if json.loads(item.proto.json_args).get('draft_preview'))
            args = json.loads(editor.proto.json_args)
            editor_state = json.dumps(dict(revision=args['revision'], value=args['code']))
            # AppTest replays full runs; real dialog events rerun the dialog fragment.
            widget(page, 'button', '加入交易策略').click()
            states = page._tree.get_widget_states()
            states.widgets.add(id=editor.proto.id, json_value=editor_state)
            page._run(states)
            widget(page, 'button', '確定加入並儲存策略腳本').click()
            widget(page, 'button', '加入交易策略').click()
            states = page._tree.get_widget_states()
            states.widgets.add(id=editor.proto.id, json_value=editor_state)
            page._run(states)
            self.assertFalse(page.exception)
            self.assertFalse(page.error)
        with patch('workspace.ROOT', self.folder):
            page.run()
            widget(page, 'radio', '資料處理方式').set_value('自訂特徵／條件').run()
            widget(page, 'text_area', '自訂共用函數（Python）').set_value(
                'def twice(df: pd.DataFrame, column):\n    return df[column] * 2').run()
            assignment = "df['atr_twice'] = twice(df, 'ATR')"
            widget(page, 'text_area', '特徵指定式（Python）').set_value(assignment).run()
            preview_and_save(original)
            first_save = script.read_text(encoding='utf-8')
            page.radio(key='topic').set_value('欄位研究').run()
            widget(page, 'text_area', '自訂共用函數（Python）').set_value(
                'def twice(df: pd.DataFrame, column):\n    return df[column] * 3').run()
            preview_and_save(first_save)
        self.assertEqual(page.session_state['topic'], '回測工作區與績效')
        saved = script.read_text(encoding='utf-8')
        self.assertTrue(saved.startswith(prefix))
        self.assertIn(assignment, read_workspace(script)[3]['StrategyConfig'])
        self.assertEqual(saved.count("Features += ['atr_twice']"), 1)
        self.assertEqual(saved.count(assignment), 1)
        self.assertIn('return df[column] * 3', saved)
        self.assertNotIn('return df[column] * 2', saved)

    def test_entry_duration_median_supports_legacy_records(self):
        from result_statistics import reason_statistics
        records = pd.DataFrame({'open_reason': ['建倉 - c1', '建倉 - c1', '加碼 - c1', '加碼 - c1'],
                                'close_reason': ['停利']*4, 'profit': [1, -1, 0, 2],
                                'duration': [10, None, 0, -1], 'open_Time': ['2026-01-01 09:00']*4,
                                'close_Time': ['2026-01-01 10:00', '2026-01-01 09:30',
                                               '2026-01-01 09:02', '2026-01-01 08:00']})
        entry = reason_statistics(records, 'open_reason').set_index('open_reason')
        self.assertEqual(entry.median_duration.to_dict(), {'建倉 - c1': 20., '加碼 - c1': 0.})
        self.assertNotIn('median_duration', reason_statistics(records, 'close_reason'))

    def test_reason_table_defaults_to_numeric_condition_order(self):
        page = self.app("""
import pandas as pd
from statistics_ui import render_reasons
frame = pd.DataFrame({'open_reason': ['Open - c10', 'Open - c2', 'Open - c1', 'Other'],
                      'close_reason': ['Exit - c10', 'Exit - c2', 'Exit - c1', 'Other'], 'profit': [1., 2., 3., 4.]})
render_reasons(frame, {'created_at': 'fixture', 'mode': 'short', 'Records': frame})
""").run()
        for show_exit in (False, True):
            page.toggle(key='reason_show_exit').set_value(show_exit).run()
            table = next(e for e in page.get('component_instance') if 'reason_statistics-' in e.proto.id)
            payload = json.loads(json.loads(table.proto.json_args)['payload'])
            index = payload['columns'].index('condition')
            self.assertEqual([row[index] for row in payload['data']], [1, 2, 10, None])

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
        settings.write_bytes((Path(__file__).resolve().parents[1]/'backend'/'engine'/'engine_settings.json').read_bytes())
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

    def test_datetime_calendar_manual_text_and_reopening_in_both_filters(self):
        for scope in ['trade_filters', 'kbar_filters']:
            source = f"""
import streamlit as st
from filter_ui import render_filters, seed_filters
if not st.session_state.get('seeded'):
    seed_filters('{scope}', [dict(field='Time',op='介於',value='2026-01-01 09:00:00+08:00',upper='2026-01-03')])
    st.session_state['seeded']=True
filtered, _ = render_filters(st.session_state['frame'], '{scope}')
st.session_state['result'] = filtered.index.tolist()
"""
            frame = pd.DataFrame({'Time':pd.date_range('2026-01-01 12:00', periods=4, freq='D', tz='Asia/Taipei')})
            page = self.app(source)
            page.session_state['frame'] = frame
            page.run()
            self.assertFalse(page.exception)
            self.assertEqual(len(page.date_input), 0)
            self.assertEqual(len(page.text_input), 2)
            self.assertEqual(page.session_state['result'], [0,1,2])
            widget(page, 'text_input', '下限').set_value('2026-01-02 09:00:00+08:00').run()
            self.assertEqual(widget(page, 'text_input', '下限').value, '2026-01-02 09:00:00+08:00')
            self.assertEqual(page.session_state['result'], [1,2])
            widget(page, 'text_input', '上限').set_value('2026-01-02 13:00:00+08:00').run()
            self.assertEqual(page.session_state['result'], [1])
            self.assertFalse(page.exception)
            reopened = self.app(f"""
import streamlit as st
from filter_ui import render_filters
filtered, _ = render_filters(st.session_state['frame'], '{scope}')
st.session_state['result'] = filtered.index.tolist()
""")
            reopened.session_state['frame'] = frame
            reopened.run()
            self.assertFalse(reopened.exception)
            self.assertEqual(reopened.session_state['result'], [1])

    def test_trade_selection_survives_component_unmount_and_explicit_clear(self):
        snapshot = self.folder/'selection.pkl'
        snapshot.touch()
        source = """
import streamlit as st
from pathlib import Path
from views import render_transactions
topic = st.radio('topic', ['trades','other'])
if topic=='trades':
    selected = render_transactions(st.session_state['data'], Path(st.session_state['path']))
    st.session_state['selected_ids'] = [] if selected is None else selected['交易編號'].tolist()
"""
        def open_page(created_at='2026-01-01'):
            page = self.app(source)
            page.session_state['path'] = str(snapshot)
            page.session_state['data'] = {'created_at':created_at, 'Records':pd.DataFrame({'profit':[1.,2.,3.]})}
            return page.run()
        page = open_page()
        select_row(page, 'trades-', lambda row: row['profit']==2.)
        self.assertEqual(page.session_state['selected_ids'], [1])
        widget(page, 'radio', 'topic').set_value('other').run()
        widget(page, 'radio', 'topic').set_value('trades').run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['selected_ids'], [1])
        table = next(e for e in page.get('component_instance') if 'trades-' in e.proto.id)
        self.assertEqual(json.loads(table.proto.json_args)['selected_rows'], [1])
        reopened = open_page()
        self.assertFalse(reopened.exception)
        self.assertEqual(reopened.session_state['selected_ids'], [1])
        self.assertEqual(open_page('another-backtest').session_state['selected_ids'], [])
        select_row(page, 'trades-')
        self.assertEqual(page.session_state['selected_ids'], [])
        self.assertEqual(open_page().session_state['selected_ids'], [])
        select_row(page, 'trades-', lambda row: row['profit']==3.)
        table = next(e for e in page.get('component_instance') if 'trades-' in e.proto.id)
        args = json.loads(table.proto.json_args)
        key = next(key for key in page.session_state.filtered_state if table.proto.id.endswith(key))
        page.session_state[key] = dict(revision=args['revision'], event_id='multi-select-1',
                                       selection_session=args.get('selection_session'), selection=dict(rows=[0,2], columns=[]))
        page.run()
        self.assertEqual(open_page().session_state['selected_ids'], [0,2])
        widget(page, 'button', '顯示全部 K 線／清除選取').click().run()
        self.assertEqual(page.session_state['selected_ids'], [])
        self.assertEqual(open_page().session_state['selected_ids'], [])

    def test_trade_selection_commits_even_when_navigating_in_the_same_request(self):
        path = self.folder/'fast-selection.pkl'
        path.touch()
        source = """
import streamlit as st
from pathlib import Path
from views import render_transactions
if st.radio('page',['trades','other'])=='trades':
    selected=render_transactions(st.session_state['data'],Path(st.session_state['path']))
    st.session_state['selected_ids']=[] if selected is None else selected['交易編號'].tolist()
"""
        def open_page():
            page=self.app(source)
            page.session_state['path']=str(path)
            page.session_state['data']={'created_at':'fast-run','Records':pd.DataFrame({'profit':[1.,2.,3.]})}
            return page.run()
        page=open_page()
        component=next(e for e in page.get('component_instance') if 'trades-' in e.proto.id)
        args=json.loads(component.proto.json_args)
        key=next(key for key in page.session_state.filtered_state if component.proto.id.endswith(key))
        event=dict(revision=args['revision'],event_id='fast-click-1',
                   selection_session=args.get('selection_session'),selection=dict(rows=[1],columns=[]))
        widget(page,'radio','page').set_value('other')
        states=page._tree.get_widget_states()
        states.widgets.add(id=component.proto.id,json_value=json.dumps(event))
        page._run(states)
        widget(page,'radio','page').set_value('trades').run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['selected_ids'],[1])
        self.assertEqual(open_page().session_state['selected_ids'],[1])
        component=next(e for e in page.get('component_instance') if 'trades-' in e.proto.id)
        key=next(key for key in page.session_state.filtered_state if component.proto.id.endswith(key))
        page.session_state[key]={**event,'selection':dict(rows=[],columns=[])}
        page.run()
        self.assertEqual(page.session_state['selected_ids'],[1])
        page.session_state[key]={**event,'event_id':'stale-page-empty','selection_session':'old-browser-session',
                                 'selection':dict(rows=[],columns=[])}
        page.run()
        self.assertEqual(page.session_state['selected_ids'],[1])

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
        page.button(key='kbar_toggle_kbar_figure').click().run()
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

    def test_chart_preferences_survive_unmount_reopen_and_trade_changes(self):
        source = """
import streamlit as st
from views import render_kbars
if st.radio('page',['chart','other'])=='chart':
    render_kbars(dict(mode='short',created_at='fixture',KBars_short={'1T':st.session_state['frame']},KBars_long={'1T':st.session_state['frame']}),st.session_state.get('selected'))
"""
        trade = pd.DataFrame([dict(交易編號=2, name='TX', open_Time=self.frame.Time.iloc[350],
                                    close_Time=self.frame.Time.iloc[360], entry_price=100.,exit_price=101.)])
        def open_page(selected=None):
            page = self.app(source)
            page.session_state['frame'] = self.frame
            page.session_state['selected'] = selected
            return page.run()
        page = open_page()
        widget(page, 'number_input', '最多顯示 K 棒數').set_value(7000).run()
        widget(page, 'number_input', '價格 Y 軸下方留白（點）').set_value(15.5).run()
        widget(page, 'checkbox', '壓縮休市時間').set_value(False).run()
        widget(page, 'radio', '瀏覽期間').set_value('近6個月').run()
        dates = (self.frame.Time.iloc[200].date(), self.frame.Time.iloc[600].date())
        widget(page, 'date_input', '自訂起訖日').set_value(dates).run()
        widget(page, 'radio', 'page').set_value('other').run()
        widget(page, 'radio', 'page').set_value('chart').run()
        def assert_settings(page):
            self.assertFalse(page.exception)
            self.assertEqual(widget(page, 'number_input', '最多顯示 K 棒數').value, 7000)
            self.assertEqual(widget(page, 'number_input', '價格 Y 軸下方留白（點）').value, 15.5)
            self.assertFalse(widget(page, 'checkbox', '壓縮休市時間').value)
        assert_settings(page)
        reopened = open_page()
        assert_settings(reopened)
        self.assertEqual(widget(reopened, 'radio', '瀏覽期間').value, '近6個月')
        self.assertEqual(widget(reopened, 'date_input', '自訂起訖日').value, dates)
        reopened.session_state['selected'] = trade
        reopened.run()
        widget(reopened, 'number_input', '進出場前後 K 棒數').set_value(250).run()
        reopened.session_state['selected'] = None
        reopened.run()
        self.assertEqual(widget(reopened, 'date_input', '自訂起訖日').value, dates)
        changed_trade = trade.copy()
        changed_trade['交易編號'] = 9
        newest = open_page(changed_trade)
        assert_settings(newest)
        self.assertEqual(widget(newest, 'number_input', '進出場前後 K 棒數').value, 250)
        widget(newest, 'checkbox', '依選取交易定位').set_value(False).run()
        final = open_page(trade)
        assert_settings(final)
        self.assertFalse(widget(final, 'checkbox', '依選取交易定位').value)
        self.assertEqual(widget(final, 'date_input', '自訂起訖日').value, dates)

    def test_kbar_numeric_and_datetime_filters_survive_unmount_and_reopen(self):
        source = """
import streamlit as st
from views import render_kbars
if st.radio('page',['chart','other'])=='chart':
    render_kbars(dict(mode='short',created_at='fixture',KBars_short={'1T':st.session_state['frame']}),None)
"""
        def open_page():
            page = self.app(source)
            page.session_state['frame'] = self.frame
            return page.run()
        page = open_page()
        widget(page, 'selectbox', '條件 1 欄位').set_value('ATR').run()
        widget(page, 'selectbox', '運算子').set_value('介於').run()
        widget(page, 'text_input', '下限').set_value('1').run()
        widget(page, 'text_input', '上限').set_value('3').run()
        widget(page, 'button', '＋').click().run()
        widget(page, 'selectbox', '條件 2 欄位').set_value('Time').run()
        [w for w in page.selectbox if w.label=='運算子'][1].set_value('大於等於').run()
        widget(page, 'text_input', '條件值').set_value('2026-01-01').run()
        page.button(key='kbar_toggle_kbar_figure').click().run()
        before = json.loads(page.get('plotly_chart')[0].proto.spec)['data'][0]['x']
        widget(page, 'radio', 'page').set_value('other').run()
        widget(page, 'radio', 'page').set_value('chart').run()
        for restored in [page, open_page()]:
            self.assertFalse(restored.exception)
            self.assertEqual(widget(restored, 'text_input', '下限').value, '1')
            self.assertEqual(widget(restored, 'text_input', '上限').value, '3')
            self.assertEqual(widget(restored, 'text_input', '條件值').value, '2026-01-01')
            self.assertEqual(json.loads(restored.get('plotly_chart')[0].proto.spec)['data'][0]['x'], before)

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
            page = AppTest.from_file(str((Path(__file__).resolve().parents[1]/'app.py')))
            page.session_state['snapshot_path'] = str(path)
            return page
        page = open_page()
        with patch('analytics.cached_daily_catalog', side_effect=AssertionError('daily prices must stay lazy')):
            page.run()
            page.radio(key='workspace_analysis_view').set_value('績效圖表').run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get('plotly_chart')), 0)
        page.button(key='performance_toggle_price').click().run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get('plotly_chart')), 1)
        price = json.loads(page.get('plotly_chart')[0].proto.spec)
        self.assertEqual([trace['type'] for trace in price['data']], ['candlestick', 'scatter', 'scatter', 'scatter'])
        page.button(key='performance_toggle_balance').click().run()
        page.button(key='performance_toggle_drawdown').click().run()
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
        reopened.run()
        reopened.radio(key='workspace_analysis_view').set_value('績效圖表').run()
        self.assertFalse(reopened.exception)
        self.assertEqual(len(reopened.get('plotly_chart')), 3)
        self.assertEqual(reopened.session_state['performance_order'], load_performance_order())
        first = json.loads(reopened.get('plotly_chart')[1].proto.spec)
        self.assertTrue(first['data'][0]['name'].endswith('balance'))
        with patch('analytics.cached_daily_catalog', side_effect=AssertionError('disabled daily cannot load bars')):
            page.button(key='performance_toggle_price').click().run()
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

    def test_bulk_clear_keeps_manual_benchmark_even_when_profit_is_lower(self):
        from data import clear_history_except_best, load_snapshot, history_for_mode, set_history_record
        from result_statistics import record_baseline
        tester = SimpleNamespace(KBars_short={'1T':self.frame}, KBars_long={'1T':self.frame})
        for mode, other in [('short', 'long'), ('long', 'short')]:
            with self.subTest(mode=mode):
                path = self.folder/(mode+'-manual.pkl')
                for index, (run_mode, profit) in enumerate([(mode, 500), (mode, 100), (other, 900), (mode, 600)]):
                    save_snapshot(tester, {'Summary': {'TotalProfit': profit}, 'Records':pd.DataFrame({'profit':[profit]})},
                                  path, mode=run_mode, bars_key='manual'+str(index), history_limit=100)
                before = load_snapshot(path, include_bars=False)
                benchmark = next(item for item in history_for_mode(before, mode) if item['Summary']['TotalProfit']==100)
                other_ids = [item['created_at'] for item in history_for_mode(before, other)]
                set_history_record(path, benchmark['created_at'])
                result = clear_history_except_best(path, mode)
                self.assertEqual(result, {'removed':2, 'retained_id':benchmark['created_at']})
                after = load_snapshot(path, include_bars=False)
                kept = history_for_mode(after, mode)
                self.assertEqual(len(kept), 1)
                self.assertEqual(kept[0]['created_at'], benchmark['created_at'])
                self.assertEqual(kept[0]['Records'].profit.tolist(), [100])
                self.assertTrue(kept[0]['new_record'])
                self.assertEqual(record_baseline(kept)['created_at'], benchmark['created_at'])
                self.assertTrue((path.parent/kept[0]['bars_file']).is_file())
                self.assertEqual([item['created_at'] for item in history_for_mode(after, other)], other_ids)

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
        app = str((Path(__file__).resolve().parents[1]/'app.py'))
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
        app = str((Path(__file__).resolve().parents[1]/'app.py'))
        page = self.app(f"import streamlit as st\nimport runpy\nst.session_state['_script_starts']=st.session_state.get('_script_starts',0)+1\nrunpy.run_path({app!r},run_name='__main__')\n")
        page.session_state['snapshot_path'] = str(path)
        page.session_state['topic'] = '回測工作區與績效'
        page.run()
        page.radio(key='workspace_analysis_view').set_value('統計').run()
        self.assertFalse(page.exception)
        select_row(page, 'annual_statistics-', lambda row: row['year'] == 2026)
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['_condition_period'], (2026, None))
        self.assertIn('(2026 年每月統計)', [caption.value for caption in page.caption])
        self.assertIn('(目前統計年度：2026)', [caption.value for caption in page.caption])
        self.assertTrue(any('monthly_statistics-' in e.proto.id for e in page.get('component_instance')))
        select_row(page, 'monthly_statistics-', lambda row: row['month'] == 2)
        self.assertEqual(page.session_state['_condition_period'], (2026, 2))
        self.assertIn('(目前統計月份：2026/02)', [caption.value for caption in page.caption])
        widget(page, 'radio', '條件類型').set_value('加碼').run()
        reopened = AppTest.from_file(app)
        reopened.session_state['snapshot_path'] = str(path)
        reopened.session_state['topic'] = '回測工作區與績效'
        reopened.run()
        self.assertFalse(reopened.exception)
        self.assertEqual(reopened.session_state['_condition_period'], (2026, 2))
        self.assertEqual(widget(reopened, 'radio', '條件類型').value, '加碼')
        before = page.session_state['_script_starts']
        select_row(page, 'reason_statistics-', lambda row: row['open_reason'] == '加碼 - c1', wire=True)
        self.assertEqual(page.session_state['_script_starts']-before,1)
        self.assertFalse(page.exception)
        # A condition row opens the drill drawer in place, limited to the selected month.
        self.assertEqual(page.session_state['topic'], '回測工作區與績效')
        drawer = next(e for e in page.get('component_instance') if 'drill_drawer_trades-' in e.proto.id)
        drawer_payload = json.loads(json.loads(drawer.proto.json_args)['payload'])
        self.assertEqual(len(drawer_payload['data']), 1)
        self.assertEqual(drawer_payload['data'][0][drawer_payload['columns'].index('profit')], 3.)
        page.button(key='drill_drawer_open').click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['topic'], '交易與 KBar 分析')
        self.assertEqual(page.session_state['_drill_drawer'], {})
        table = next(e for e in page.get('component_instance') if 'trades-' in e.proto.id)
        payload = json.loads(json.loads(table.proto.json_args)['payload'])
        self.assertEqual(len(payload['data']), 1, (payload, page.session_state.filtered_state))
        self.assertEqual(payload['data'][0][payload['columns'].index('profit')], 3.)
        page.button(key='return_to_trade_condition').click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['_condition_period'], (2026, 2))
        widget(page, 'button', '← 返回年度統計').click().run()
        self.assertIsNone(page.session_state['_condition_period'])
        page.toggle(key='reason_show_exit').set_value(True).run()
        widget(page, 'radio', '條件類型').set_value('停利').run()
        self.assertFalse(page.exception)
        select_row(page, 'reason_statistics-', lambda row: row['close_reason'] == '停利 - c2')
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['_drill_drawer']['reason'], '停利 - c2')
        page.button(key='drill_drawer_close').click().run()
        self.assertFalse(page.exception)
        self.assertFalse(any('drill_drawer_trades-' in e.proto.id for e in page.get('component_instance')))
        select_row(page, 'reason_statistics-', lambda row: row['close_reason'] == '停利 - c2')
        page.button(key='drill_drawer_open').click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state['topic'], '交易與 KBar 分析')


if __name__ == '__main__':
    unittest.main()
