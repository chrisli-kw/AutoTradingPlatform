"""Typed, non-mutating DataFrame filters shared by trades and feature bars."""
import csv
from decimal import Decimal, InvalidOperation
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
        if 'expression' in condition:
            if __package__:
                from .filter_expression import expression_mask, parse_expression
            else:
                from filter_expression import expression_mask, parse_expression
            current = expression_mask(frame, parse_expression(condition['expression'], frame.columns))
            mask = mask & current if match == 'AND' else mask | current
            continue
        field = condition.get('field')
        if field not in frame:
            raise ValueError(f'條件 {index}：找不到欄位 {field}。')
        try:
            current = condition_mask(frame[field], condition)
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f'條件 {index}（{field}）：{error}') from None
        mask = mask & current if match == 'AND' else mask | current
    return frame.loc[mask]
