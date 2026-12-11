"""Evaluate row-wise filter formulas using a small, explicitly supported grammar."""
import ast
import math
import operator

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


MATH_ARITY = {'min': (2, 12), 'max': (2, 12), 'abs': (1, 1), 'sqrt': (1, 1), 'log': (1, 1),
              'exp': (1, 1), 'rolling_zscore': (2, 2)}


def parse_expression(expression, columns, functions=None):
    # 上限放寬到可容納幾段策略條件 (每段約 100～200 個節點)
    if len(expression) > 8000:
        raise ValueError('條件算式最多 8,000 個字元。')
    source = '('+expression.strip()+')'
    # 錯誤訊息標出使用者輸入的第幾行與那一段算式 (strip 掉的開頭空行要加回行號)
    lead = expression[:len(expression)-len(expression.lstrip())].count('\n')

    def where(node):
        segment = ast.get_source_segment(source, node) or ''
        segment = ' '.join(segment.split())
        if len(segment) > 60:
            segment = segment[:57]+'…'
        return f'第 {node.lineno+lead} 行「{segment}」'

    try:
        tree = ast.parse(source, mode='eval').body
    except SyntaxError as error:
        raise ValueError(f'條件算式語法錯誤（第 {(error.lineno or 1)+lead} 行）。請檢查括號及比較運算子。') from None
    nodes = list(ast.walk(tree))
    if len(nodes) > 1500:
        raise ValueError(f'條件算式太複雜 ({len(nodes)} 個語法節點，上限 1,500)，請縮短後再試。')
    functions = MATH_ARITY if functions is None else functions
    allowed = (ast.Name, ast.Load, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp,
               ast.Call, ast.IfExp, ast.And, ast.Or, ast.Not, ast.UAdd, ast.USub, *ARITHMETIC, *COMPARISONS)
    callees = set()
    for node in nodes:
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name not in functions:
                supported = '、'.join(functions)
                raise ValueError(f'{where(node)}：{ast.unparse(node.func)} 不是支援的函式。可用的函式：{supported}。')
            if node.keywords:
                raise ValueError(f'{where(node)}：{name} 的參數請依序輸入，不能用「名稱=值」。')
            minimum, maximum = functions[name]
            if not minimum <= len(node.args) <= maximum:
                count = f'{minimum} 個' if minimum == maximum else f'{minimum}～{maximum} 個'
                raise ValueError(f'{where(node)}：{name} 需要 {count}參數，目前是 {len(node.args)} 個。')
            if name == 'rolling_zscore':
                window = node.args[1]
                if not isinstance(window, ast.Constant) or type(window.value) is not int or window.value < 1:
                    raise ValueError(f'{where(node)}：rolling_zscore 的視窗須為正整數。')
            callees.add(node.func)
    fields = {}
    exact = set(columns)
    folded = {}
    for column in columns:
        folded.setdefault(str(column).casefold(), []).append(column)
    for node in nodes:
        if not isinstance(node, allowed):
            kind = {ast.IfExp: '「a if 條件 else b」', ast.Attribute: '屬性存取 (a.b)', ast.Subscript: '索引 (a[...])',
                    ast.List: '清單 [...]', ast.Tuple: '多個值 (a, b)', ast.Pow: '次方 **', ast.FloorDiv: '整除 //',
                    ast.In: 'in', ast.NotIn: 'not in', ast.Is: 'is', ast.IsNot: 'is not'}.get(type(node), type(node).__name__)
            # 運算子節點沒有位置，改標出所在的運算式
            owner = next((n for n in nodes if hasattr(n, 'lineno') and node in [*getattr(n, 'ops', []), getattr(n, 'op', None)]), node)
            place = where(owner) if hasattr(owner, 'lineno') else '算式中'
            raise ValueError(f'{place}：不支援 {kind}。只支援欄位、常數、比較、四則運算、次方、餘數、a if 條件 else b 及 and／or／not。')
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) not in (int, float, str, bool) or type(value) in (int, float) and (
                    abs(value) > 1e100 or not math.isfinite(value)):
                raise ValueError(f'{where(node)}：常數必須是有限數字、引號內文字或 True／False。')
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
                raise ValueError(f'第 {node.lineno+lead} 行：找不到唯一對應的欄位「{name}」。')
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
            operation = {'abs': np.abs, 'sqrt': np.sqrt, 'log': np.log, 'exp': np.exp, 'Add': np.add,
                         'Sub': np.subtract, 'Mult': np.multiply, 'Div': np.divide, 'Pow': np.power,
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
        if isinstance(node, ast.IfExp):
            # a if 條件 else b：逐列挑選；條件為空值時結果也是空值
            test = boolean(visit(node.test))
            body, other = series(visit(node.body)), series(visit(node.orelse))
            if is_bool_dtype(body.dtype) and is_bool_dtype(other.dtype):
                body, other = body.astype('boolean'), other.astype('boolean')
            else:
                body, other = number(body), number(other)
            result = other.where(test.fillna(False) == False, body)  # noqa: E712
            return result.mask(test.isna())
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
