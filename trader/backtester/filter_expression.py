"""Evaluate row-wise filter formulas using a small, explicitly supported grammar."""
import ast
import math
import operator

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Mod: operator.mod}
COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


MATH_ARITY = {'min': (2, 12), 'max': (2, 12), 'sqrt': (1, 1), 'log': (1, 1),
              'exp': (1, 1), 'rolling_zscore': (2, 2)}


def parse_expression(expression, columns, functions=None):
    if len(expression) > 2000:
        raise ValueError('條件算式最多 2,000 個字元。')
    try:
        tree = ast.parse('('+expression.strip()+')', mode='eval').body
    except SyntaxError as error:
        raise ValueError(f'條件算式語法錯誤（第 {error.lineno} 行）。請檢查括號及比較運算子。') from None
    nodes = list(ast.walk(tree))
    if len(nodes) > 200:
        raise ValueError('條件算式太複雜，請縮短後再試。')
    functions = MATH_ARITY if functions is None else functions
    allowed = (ast.Name, ast.Load, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp,
               ast.Call, ast.And, ast.Or, ast.Not, ast.UAdd, ast.USub, *ARITHMETIC, *COMPARISONS)
    callees = set()
    for node in nodes:
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name not in functions or node.keywords:
                raise ValueError('算式只能呼叫已支援的函式，參數請依序輸入。')
            minimum, maximum = functions[name]
            if not minimum <= len(node.args) <= maximum:
                raise ValueError(f'{name} 的參數數量不正確。')
            if name == 'rolling_zscore':
                window = node.args[1]
                if not isinstance(window, ast.Constant) or type(window.value) is not int or window.value < 1:
                    raise ValueError('rolling_zscore 的視窗須為正整數。')
            callees.add(node.func)
    fields = {}
    exact = set(columns)
    folded = {}
    for column in columns:
        folded.setdefault(str(column).casefold(), []).append(column)
    for node in nodes:
        if not isinstance(node, allowed):
            raise ValueError('只支援欄位、常數、比較、四則運算、餘數及 and／or／not。')
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) not in (int, float, str, bool) or type(value) in (int, float) and (
                    abs(value) > 1e100 or not math.isfinite(value)):
                raise ValueError('常數必須是有限數字、引號內文字或 True／False。')
        if isinstance(node, ast.Name) and node not in callees:
            name = node.id
            candidates = folded.get(name.casefold(), [])
            if name in exact:
                fields[name] = name
            elif len(candidates) == 1:
                fields[name] = candidates[0]
            elif not candidates and name.casefold() == 'price' and len(folded.get('close', [])) == 1:
                fields[name] = folded['close'][0]
            else:
                raise ValueError(f'找不到唯一對應的欄位「{name}」。')
    return tree, fields


def numeric_operation(name, *args):
    """Apply the same numeric operations in research and exported strategy scripts."""
    import numpy as np

    with np.errstate(all='ignore'):
        if name in ('min', 'max'):
            result = args[0]
            for value in args[1:]:
                result = (np.minimum if name == 'min' else np.maximum)(result, value)
        elif name == 'rolling_zscore':
            values, window = args
            history = values.shift(1).rolling(window, min_periods=window)
            deviation = history.std(ddof=0)
            result = (values - history.mean()) / deviation.where(deviation > 0)
        else:
            operation = {'sqrt': np.sqrt, 'log': np.log, 'exp': np.exp, 'Add': np.add,
                         'Sub': np.subtract, 'Mult': np.multiply, 'Div': np.divide,
                         'Mod': np.remainder, 'USub': np.negative, 'UAdd': np.positive}[name]
            result = operation(*args)
        return result.where(np.isfinite(result))


def expression_mask(frame, parsed):
    tree, fields = parsed

    def series(value):
        return value if isinstance(value, pd.Series) else pd.Series(value, index=frame.index)

    def boolean(value):
        values = series(value)
        if not is_bool_dtype(values.dtype):
            raise ValueError('條件必須是比較式或布林欄位，例如 ATR < std15。')
        return values.astype('boolean')

    def number(value):
        values = series(value)
        if not is_numeric_dtype(values.dtype) or is_bool_dtype(values.dtype):
            raise ValueError('算術運算的欄位與常數必須是數值。')
        return values.astype(float)

    def visit(node):
        if isinstance(node, ast.Name):
            return frame[fields[node.id]]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Call):
            args = [number(visit(arg)) for arg in node.args]
            if node.func.id == 'rolling_zscore':
                args[1] = node.args[1].value
            return numeric_operation(node.func.id, *args)
        if isinstance(node, ast.BinOp):
            left, right = number(visit(node.left)), number(visit(node.right))
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                result = ARITHMETIC[type(node.op)](left, right)
            return result.where(np.isfinite(result))
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            if isinstance(node.op, ast.Not):
                return ~boolean(value)
            return -number(value) if isinstance(node.op, ast.USub) else number(value)
        if isinstance(node, ast.BoolOp):
            merge = operator.and_ if isinstance(node.op, ast.And) else operator.or_
            values = iter(node.values)
            result = boolean(visit(next(values)))
            for part in values:
                result = merge(result, boolean(visit(part)))
            return result
        result = pd.Series(True, index=frame.index, dtype='boolean')
        left = series(visit(node.left))
        for op, right_node in zip(node.ops, node.comparators):
            right = series(visit(right_node))
            valid = left.notna() & right.notna()
            for operand in (left, right):
                if is_numeric_dtype(operand.dtype):
                    valid &= np.isfinite(operand).fillna(False)
            compared = COMPARISONS[type(op)](left, right)
            result &= boolean(compared).where(valid)
            left = right
        return result

    try:
        return boolean(visit(tree)).fillna(False).astype(bool)
    except (TypeError, ArithmeticError) as error:
        raise ValueError('條件運算失敗，請確認左右欄位的資料型態相容。') from error
