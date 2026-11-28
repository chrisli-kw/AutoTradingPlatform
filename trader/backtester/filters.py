"""Typed, non-mutating DataFrame filters shared by trades and feature bars."""
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import re

import pandas as pd
from pandas.api import types as pt


NULL_OPS = ('為空值', '非空值')
ORDER_OPS = ('等於', '不等於', '大於', '大於等於', '小於', '小於等於', '介於')
LIST_OPS = ('屬於清單', '不屬於清單')
TEXT_OPS = ('等於', '不等於', '包含', '不包含', '開頭是', '結尾是', *LIST_OPS,
            '為空字串', '非空字串', *NULL_OPS)


def field_kind(series):
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return field_kind(pd.Series(series.cat.categories))
    if pt.is_bool_dtype(dtype):
        return 'bool'
    if pt.is_datetime64_any_dtype(dtype):
        return 'datetime'
    if pt.is_integer_dtype(dtype):
        return 'int'
    if pt.is_float_dtype(dtype):
        return 'float'
    if pt.is_object_dtype(dtype):
        inferred = pt.infer_dtype(series.dropna().head(200), skipna=True)
        if inferred in ('datetime', 'datetime64', 'date'):
            return 'datetime'
        if inferred == 'boolean':
            return 'bool'
        if inferred == 'integer':
            return 'int'
        if inferred in ('floating', 'mixed-integer-float', 'decimal'):
            return 'float'
    return 'str'


def operators(kind):
    if kind == 'str':
        return TEXT_OPS
    if kind == 'bool':
        return ('等於', '不等於', *NULL_OPS)
    return (*ORDER_OPS, *(() if kind == 'datetime' else LIST_OPS), *NULL_OPS)


def _number(value, kind):
    try:
        number = Decimal(str(value).strip().replace(',', ''))
        if not number.is_finite() or (kind == 'int' and number != number.to_integral_value()):
            raise ValueError
        result = int(number) if kind == 'int' else float(number)
        if kind == 'float' and not math.isfinite(result):
            raise ValueError
        return result
    except (InvalidOperation, ValueError, OverflowError):
        raise ValueError('請輸入有效整數。' if kind == 'int' else '請輸入有效數值。') from None


def _timestamp(value, series, end_of_day=False):
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError
        zone = series.dt.tz
        if zone is not None:
            timestamp = timestamp.tz_localize(zone, ambiguous='NaT', nonexistent='NaT') if timestamp.tzinfo is None else timestamp.tz_convert(zone)
            if pd.isna(timestamp):
                raise ValueError
        elif timestamp.tzinfo is not None:
            raise ValueError('此欄位未含時區，請使用不含時區的日期時間。')
        if end_of_day and re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(value).strip()):
            timestamp = timestamp+pd.DateOffset(days=1)-pd.Timedelta(nanoseconds=1)
        return timestamp
    except (TypeError, ValueError, OverflowError) as error:
        if '此欄位' in str(error):
            raise
        raise ValueError('請使用 YYYY-MM-DD 或 YYYY-MM-DD HH:mm:ss；日期時間必須有效且時區一致。') from None


def condition_mask(series, condition):
    """Missing values match only explicit NULL tests; ranges include both ends."""
    kind = field_kind(series)
    op = condition['op']
    if op not in operators(kind):
        raise ValueError(f'{kind} 欄位不支援「{op}」。')
    if op in NULL_OPS:
        return series.isna() if op == '為空值' else series.notna()
    valid = series.notna()
    if op in ('為空字串', '非空字串'):
        return valid & (series.eq('') if op == '為空字串' else series.ne(''))
    if kind == 'datetime':
        try:
            series = pd.to_datetime(series)
        except (ValueError, TypeError):
            raise ValueError('日期欄位含不一致的時區或無效資料。') from None
        cast = lambda value: _timestamp(value, series)
    elif kind in ('int', 'float'):
        cast = lambda value: _number(value, kind)
        if not pt.is_numeric_dtype(series.dtype):
            series = pd.to_numeric(series, errors='raise')
    elif kind == 'bool':
        def cast(value):
            normalized = str(value).strip().lower()
            if normalized not in ('true', 'false', '1', '0'):
                raise ValueError('布林值請使用 true 或 false。')
            return normalized in ('true', '1')
    else:
        series = series.astype('string')
        cast = str
    raw = condition.get('value', '')
    if op in LIST_OPS:
        values = next(csv.reader([str(raw)], skipinitialspace=True))
        if not values:
            raise ValueError('清單至少需要一個值，以逗號分隔。')
        mask = series.isin([cast(value) for value in values])
        return valid & (mask if op == '屬於清單' else ~mask)
    value = cast(raw)
    if op == '介於':
        upper = (_timestamp(condition.get('upper', ''), series, end_of_day=True)
                 if kind == 'datetime' else cast(condition.get('upper', '')))
        if value > upper:
            raise ValueError('區間下限不可大於上限。')
        mask = series.between(value, upper)
    elif kind == 'datetime' and op in ('等於', '不等於') and re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(raw).strip()):
        mask = series.between(value, _timestamp(raw, series, end_of_day=True))
        if op == '不等於':
            mask = ~mask
    elif op in ('包含', '不包含'):
        mask = series.str.contains(value, regex=False, na=False)
        if op == '不包含':
            mask = ~mask
    elif op == '開頭是':
        mask = series.str.startswith(value, na=False)
    elif op == '結尾是':
        mask = series.str.endswith(value, na=False)
    else:
        method = {'等於': 'eq', '不等於': 'ne', '大於': 'gt', '大於等於': 'ge', '小於': 'lt', '小於等於': 'le'}[op]
        mask = getattr(series, method)(value)
    return (valid & mask).fillna(False)


def apply_filters(frame, conditions, match='AND'):
    if match not in ('AND', 'OR'):
        raise ValueError('條件組合必須是 AND 或 OR。')
    if not conditions:
        return frame
    mask = pd.Series(match == 'AND', index=frame.index, dtype=bool)
    for index, condition in enumerate(conditions, 1):
        field = condition.get('field')
        if field not in frame:
            raise ValueError(f'條件 {index}：找不到欄位 {field}。')
        try:
            current = condition_mask(frame[field], condition)
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f'條件 {index}（{field}）：{error}') from None
        mask = mask & current if match == 'AND' else mask | current
    return frame.loc[mask]


def remembered_widget(widget, label, *args, key, **kwargs):
    """Keep a session draft independent of Streamlit's widget cleanup on navigation."""
    import streamlit as st
    drafts = st.session_state.setdefault('_filter_widget_drafts', {})
    if key not in st.session_state and key in drafts:
        value = drafts[key]
        kind = getattr(widget, '__name__', '')
        options = kwargs.get('options', args[0] if args else [])
        if kind == 'multiselect':
            value = [item for item in value if item in options]
        valid = kind not in ('selectbox', 'radio') or value in options
        if valid:
            st.session_state[key] = value
            kwargs.pop('value', None)
            kwargs.pop('default', None)
    def remember():
        st.session_state.setdefault('_filter_widget_drafts', {})[key] = st.session_state[key]
    value = widget(label, *args, key=key, on_change=remember, **kwargs)
    drafts[key] = value
    return value


def render_filters(frame, key):
    """Render typed condition rows. Return a cache/selection token with the view."""
    import streamlit as st
    def clear():
        st.session_state[key+'_epoch'] = st.session_state.get(key+'_epoch', 0)+1
        drafts = st.session_state.get('_filter_widget_drafts', {})
        for widget_key in list(drafts):
            if widget_key.startswith(key+':'):
                drafts.pop(widget_key)
    prefix = f"{key}:{st.session_state.get(key+'_epoch', 0)}"
    conditions, match = [], 'AND'
    with st.expander('欄位條件篩選'):
        enabled = remembered_widget(st.toggle, '啟用條件篩選', key=prefix+':enabled',
                            help='可設定多欄位或同欄位多條件。只篩選顯示資料，不重算指標。空白條件值不套用；空字串請使用專用運算子。')
        if enabled:
            match_label = remembered_widget(st.radio, '條件組合', ['全部符合（AND）', '任一符合（OR）'], horizontal=True, key=prefix+':match')
            match = 'AND' if match_label.startswith('全部') else 'OR'
            count = remembered_widget(st.number_input, '條件數量', min_value=1, max_value=20, value=1, step=1, key=prefix+':count')
            for index in range(int(count)):
                row = f'{prefix}:{index}'
                left, right = st.columns(2)
                field = remembered_widget(left.selectbox, f'條件 {index+1} 欄位', frame.columns.tolist(), key=row+':field')
                kind = field_kind(frame[field])
                op = remembered_widget(right.selectbox, f'運算子 · {kind}', operators(kind), key=row+':op:'+kind)
                condition = dict(field=field, op=op)
                if op not in (*NULL_OPS, '為空字串', '非空字串'):
                    help_text = ('日期可輸入 YYYY-MM-DD；等於日期會匹配整天，介於的結束日期包含當天。時間可輸入 YYYY-MM-DD HH:mm:ss；未填時區時採欄位時區。'
                                 if kind == 'datetime' else '文字區分大小寫；包含會直接比較文字。清單以逗號分隔，含逗號的單一值請加雙引號。'
                                 if kind == 'str' else '整數不接受小數部分；清單以逗號分隔。')
                    if kind == 'bool':
                        value = remembered_widget(st.selectbox, f'條件 {index+1} 值', ['true', 'false'], key=row+':value:bool')
                    else:
                        value = remembered_widget(st.text_input, f'條件 {index+1} 值', key=row+':value:'+kind, help=help_text,
                                              placeholder='2026-01-01 09:00:00' if kind == 'datetime' else '輸入條件值')
                    condition['value'] = value
                    if op == '介於':
                        condition['upper'] = remembered_widget(st.text_input, f'條件 {index+1} 上限', key=row+':upper:'+kind, help=help_text)
                    if not (str(value) if kind == 'str' else str(value).strip()) or (op == '介於' and not condition.get('upper', '').strip()):
                        continue
                conditions.append(condition)
            st.button('清除條件', key=prefix+':clear', on_click=clear, use_container_width=True)
    if not conditions:
        return frame, 'all'
    token = hashlib.sha256(json.dumps([match, conditions], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    try:
        filtered = apply_filters(frame, conditions, match)
    except ValueError as error:
        st.error(str(error))
        return frame.iloc[:0], token
    st.caption(f'條件篩選：{len(filtered):,} / {len(frame):,} 筆 · {len(conditions)} 個條件 · {match}')
    return filtered, token
