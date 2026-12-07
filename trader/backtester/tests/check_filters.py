"""Offline checks: python -m unittest discover -s trader/backtester -p check_filters.py"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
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




if __name__ == '__main__':
    unittest.main()
