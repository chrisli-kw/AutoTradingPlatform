"""Offline checks: python -m unittest discover -s trader/backtester -p check_filters.py"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filters import apply_filters, condition_mask, field_kind


class FilterChecks(unittest.TestCase):
    def test_filter_drafts_survive_page_cleanup_and_clear_is_scoped(self):
        source = """
import streamlit as st
from filters import render_filters, remembered_widget
if st.radio('Page', ['main', 'other'], key='page') == 'main':
    render_filters(st.session_state['fixture'], 'trade_filters')
    render_filters(st.session_state['fixture'], 'kbar_filters')
    remembered_widget(st.multiselect, 'Indicators', ['ATR', 'sma360'], default=['ATR'], key='indicators')
else:
    st.write('Other page')
"""
        page = AppTest.from_string(source)
        page.session_state['fixture'] = pd.DataFrame({'profit': [100, 200], 'reason': ['c1', 'c2'], 'ATR': [20., 40.]})
        page.run()
        for prefix in ('trade_filters:0', 'kbar_filters:0'):
            page.toggle(key=prefix+':enabled').set_value(True).run()
            page.number_input(key=prefix+':count').set_value(2).run()
            page.selectbox(key=prefix+':0:field').set_value('reason')
            page.selectbox(key=prefix+':1:field').set_value('ATR').run()
            page.selectbox(key=prefix+':0:op:str').set_value('包含')
            page.selectbox(key=prefix+':1:op:float').set_value('介於').run()
            page.text_input(key=prefix+':0:value:str').set_value('c2')
            page.text_input(key=prefix+':1:value:float').set_value('30')
            page.text_input(key=prefix+':1:upper:float').set_value('50').run()
        page.multiselect(key='indicators').set_value(['ATR', 'sma360']).run()
        for _ in range(2):
            page.radio(key='page').set_value('other').run()
            self.assertEqual(len(page.text_input), 0)
            page.radio(key='page').set_value('main').run()
            self.assertFalse(page.exception)
            for prefix in ('trade_filters:0', 'kbar_filters:0'):
                self.assertTrue(page.toggle(key=prefix+':enabled').value)
                self.assertEqual(page.number_input(key=prefix+':count').value, 2)
                self.assertEqual(page.selectbox(key=prefix+':0:field').value, 'reason')
                self.assertEqual(page.text_input(key=prefix+':0:value:str').value, 'c2')
                self.assertEqual(page.selectbox(key=prefix+':1:op:float').value, '介於')
                self.assertEqual(page.text_input(key=prefix+':1:upper:float').value, '50')
            self.assertEqual(page.multiselect(key='indicators').value, ['ATR', 'sma360'])
        page.button(key='trade_filters:0:clear').click().run()
        self.assertFalse(page.toggle(key='trade_filters:1:enabled').value)
        self.assertTrue(page.toggle(key='kbar_filters:0:enabled').value)
        self.assertEqual(page.text_input(key='kbar_filters:0:0:value:str').value, 'c2')

    def test_dtype_detection_and_exact_large_integer(self):
        for series, kind in [(pd.Series([1, None], dtype='Int64'), 'int'),
                             (pd.Series([1.5, None], dtype='Float64'), 'float'),
                             (pd.Series([True, None], dtype='boolean'), 'bool'),
                             (pd.Series(['001', '010']), 'str'),
                             (pd.Series(pd.Categorical([1, 2])), 'int'),
                             (pd.Series([pd.Timestamp('2026-01-01'), None], dtype=object), 'datetime')]:
            self.assertEqual(field_kind(series), kind)
        series = pd.Series([9007199254740992, 9007199254740993], dtype='int64')
        self.assertEqual(condition_mask(series, dict(op='等於', value='9007199254740993')).tolist(), [False, True])
        with self.assertRaises(ValueError):
            condition_mask(series, dict(op='大於', value='1.2'))

    def test_numeric_ranges_and_same_column_multiple_conditions(self):
        frame = pd.DataFrame({'profit': [-10., 0., 100.25, 200., None]})
        conditions = [dict(field='profit', op='大於', value='0'), dict(field='profit', op='小於等於', value='100.25')]
        self.assertEqual(apply_filters(frame, conditions).index.tolist(), [2])
        self.assertEqual(apply_filters(frame, [dict(field='profit', op='介於', value='0', upper='100.25')]).index.tolist(), [1, 2])
        with self.assertRaisesRegex(ValueError, '下限'):
            apply_filters(frame, [dict(field='profit', op='介於', value='100', upper='0')])

    def test_text_is_literal_and_preserves_missing_values(self):
        frame = pd.DataFrame({'reason': ['建倉 - c1', '加碼 - c2', 'a.b', 'axb', '', None]})
        self.assertEqual(apply_filters(frame, [dict(field='reason', op='包含', value='a.b')]).index.tolist(), [2])
        self.assertEqual(apply_filters(frame, [dict(field='reason', op='不包含', value='a.b')]).index.tolist(), [0, 1, 3, 4])
        self.assertEqual(apply_filters(frame, [dict(field='reason', op='為空字串')]).index.tolist(), [4])
        self.assertEqual(apply_filters(frame, [dict(field='reason', op='為空值')]).index.tolist(), [5])
        self.assertEqual(apply_filters(frame, [dict(field='reason', op='開頭是', value='加碼')]).index.tolist(), [1])

    def test_csv_lists_and_boolean_values(self):
        frame = pd.DataFrame({'name': ['TX', 'a,b', 'MX'], 'flag': pd.Series([True, False, None], dtype='boolean')})
        self.assertEqual(apply_filters(frame, [dict(field='name', op='屬於清單', value='TX,"a,b"')]).index.tolist(), [0, 1])
        self.assertEqual(apply_filters(frame, [dict(field='flag', op='不等於', value='false')]).index.tolist(), [0])
        with self.assertRaises(ValueError):
            apply_filters(frame, [dict(field='flag', op='等於', value='perhaps')])

    def test_datetime_date_only_equality_range_and_timezone(self):
        times = pd.Series(pd.to_datetime(['2026-01-01 09:00:00', '2026-01-01 23:59:59', '2026-01-02', None], format='mixed'))
        self.assertEqual(condition_mask(times, dict(op='等於', value='2026-01-01')).tolist(), [True, True, False, False])
        self.assertEqual(condition_mask(times, dict(op='介於', value='2026-01-01 12:00', upper='2026-01-01')).tolist(), [False, True, False, False])
        aware = times.dt.tz_localize('Asia/Taipei')
        self.assertEqual(condition_mask(aware, dict(op='等於', value='2026-01-01 01:00:00+00:00')).tolist(), [True, False, False, False])
        with self.assertRaisesRegex(ValueError, '未含時區'):
            condition_mask(times, dict(op='等於', value='2026-01-01T01:00:00Z'))
        with self.assertRaises(ValueError):
            condition_mask(times, dict(op='等於', value='2026-02-30'))

    def test_and_or_and_no_mutation(self):
        frame = pd.DataFrame({'profit': [10, 20, 30], 'reason': ['c1', 'c2', 'c3']}, index=[5, 2, 8])
        original = frame.copy(deep=True)
        conditions = [dict(field='profit', op='小於', value='20'), dict(field='reason', op='等於', value='c3')]
        self.assertTrue(apply_filters(frame, conditions).empty)
        self.assertEqual(apply_filters(frame, conditions, 'OR').index.tolist(), [5, 8])
        self.assertIs(apply_filters(frame, []), frame)
        pd.testing.assert_frame_equal(frame, original)
        with self.assertRaises(ValueError):
            apply_filters(frame, [dict(field='missing', op='等於', value='1')])

    def test_trade_filter_ui_preserves_source_trade_identity_and_clear(self):
        source = """
import streamlit as st
from pathlib import Path
from views import render_transactions
selected = render_transactions({'Records': st.session_state['fixture']}, Path(st.session_state['path']))
st.session_state['selected_ids'] = [] if selected is None else selected.iloc[:, 0].tolist()
"""
        frame = pd.DataFrame({'profit': [392, 172, -78], 'open_Time': pd.to_datetime(['2024-01-01', '2024-02-15 10:00', '2024-02-16'], format='mixed'),
                              'reason': ['c1', 'c2', 'c2']})
        with TemporaryDirectory() as directory:
            path = Path(directory)/'snapshot';path.touch()
            page = AppTest.from_string(source)
            page.session_state['fixture'] = frame
            page.session_state['path'] = str(path)
            with patch('views.dataframe', return_value={'selection': {'rows': [0]}}) as table:
                page.run()
                prefix = 'trade_filters:0'
                page.toggle(key=prefix+':enabled').set_value(True).run()
                page.number_input(key=prefix+':count').set_value(3).run()
                for index, field in enumerate(['profit', 'open_Time', 'reason']):
                    page.selectbox(key=f'{prefix}:{index}:field').set_value(field)
                page.run()
                page.selectbox(key=prefix+':0:op:int').set_value('大於')
                page.selectbox(key=prefix+':1:op:datetime').set_value('介於')
                page.selectbox(key=prefix+':2:op:str').set_value('包含').run()
                page.text_input(key=prefix+':0:value:int').set_value('100')
                page.text_input(key=prefix+':1:value:datetime').set_value('2024-02-15')
                page.text_input(key=prefix+':1:upper:datetime').set_value('2024-02-15')
                page.text_input(key=prefix+':2:value:str').set_value('c2').run()
                self.assertFalse(page.exception)
                self.assertEqual(table.call_args.args[0]['profit'].tolist(), [172])
                self.assertEqual(page.session_state['selected_ids'], [1])
                page.text_input(key=prefix+':0:value:int').set_value('not a number').run()
                self.assertTrue(page.error)
                self.assertEqual(page.session_state['selected_ids'], [])
                page.button(key=prefix+':clear').click().run()
                self.assertFalse(page.exception)
                self.assertFalse(page.toggle(key='trade_filters:1:enabled').value)
                self.assertEqual(len(table.call_args.args[0]), 3)

    def test_kbar_filter_ui_invalidates_overview_with_same_time_endpoints(self):
        source = """
import streamlit as st
from views import render_kbars
render_kbars({'Records': __import__('pandas').DataFrame(), 'mode': 'short', 'created_at': 'filter-fixture',
              'KBars_short': {'1T': st.session_state['fixture']}}, None)
"""
        frame = pd.DataFrame({'Time': pd.date_range('2026-01-01', periods=7, freq='min'),
                              'open': range(100, 107), 'high': range(101, 108), 'low': range(99, 106),
                              'close': range(100, 107), 'volume': [10]*7, 'ATR': [0., 5., 1., 5., 2., 5., 0.]})
        page = AppTest.from_string(source)
        page.session_state['fixture'] = frame
        page.run()
        prefix = 'kbar_filters-KBars_short-1T-None:0'
        page.toggle(key=prefix+':enabled').set_value(True).run()
        page.selectbox(key=prefix+':0:field').set_value('ATR').run()
        page.selectbox(key=prefix+':0:op:float').set_value('小於').run()
        page.text_input(key=prefix+':0:value:float').set_value('3').run()
        self.assertFalse(page.exception)
        spec = json.loads(page.get('plotly_chart')[0].proto.spec)
        self.assertEqual(len(spec['data'][0]['x']), 4)
        endpoints = [spec['data'][0]['x'][i] for i in (0, -1)]
        page.text_input(key=prefix+':0:value:float').set_value('2').run()
        self.assertFalse(page.exception)
        spec = json.loads(page.get('plotly_chart')[0].proto.spec)
        self.assertEqual(len(spec['data'][0]['x']), 3)
        self.assertEqual([spec['data'][0]['x'][i] for i in (0, -1)], endpoints)
        page.text_input(key=prefix+':0:value:float').set_value('-1').run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get('plotly_chart')), 0)


if __name__ == '__main__':
    unittest.main()
