"""把策略類別 (ExamineOpen／RaisePosition／StopProfit／StopLoss) 的 check() 條件轉成研究頁的條件算式。

每個條件是 check() 裡回傳 ('cN', True) 的 if：
- 函式開頭 `x = trade.get('欄位', 預設)`／`trade['欄位']` 視為欄位別名，換回欄位名稱
- 條件之前的區域變數 (例如 `x = atr*std15*13.7`、`is_raise_high = ...`) 代入成括號算式
- 外層的 if 條件一併加上 (`if True:` 略過)；函式開頭回傳 ('', False) 的排除條件以 not (...) 加上
- 研究資料沒有的值 (args[0]、reasons.xxx、datetime…) 保留原樣並列在 warnings，交給使用者修改
"""
import ast

CLASSES = {'open': 'ExamineOpen', 'raise_position': 'RaisePosition',
           'stop_profit': 'StopProfit', 'stop_loss': 'StopLoss'}


def _alias(value):
    """trade.get('COL', d) / trade['COL'] → 'COL'。"""
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == 'get'
            and isinstance(value.func.value, ast.Name) and value.func.value.id == 'trade'
            and value.args and isinstance(value.args[0], ast.Constant) and isinstance(value.args[0].value, str)):
        return value.args[0].value
    if (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == 'trade'
            and isinstance(value.slice, ast.Constant) and isinstance(value.slice.value, str)):
        return value.slice.value
    return None


def _returns(body, hit):
    """body 直接 return (字串, hit) 時回傳那個字串，否則 None。"""
    for stmt in body:
        if (isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Tuple) and len(stmt.value.elts) == 2
                and isinstance(stmt.value.elts[0], ast.Constant) and isinstance(stmt.value.elts[0].value, str)
                and isinstance(stmt.value.elts[1], ast.Constant) and stmt.value.elts[1].value is hit):
            return stmt.value.elts[0].value
    return None


def _is_true(test):
    return isinstance(test, ast.Constant) and test.value is True


class _Substitute(ast.NodeTransformer):
    def __init__(self, aliases, local):
        self.aliases, self.local = aliases, local

    def visit_Name(self, node):
        if node.id in self.local:
            value = self.local.pop(node.id)  # 避免 x = x + 1 這類自我參照無限展開
            try:
                return ast.copy_location(self.visit(_copy(value)), node)
            finally:
                self.local[node.id] = value
        if node.id in self.aliases:
            return ast.copy_location(ast.Name(self.aliases[node.id], ast.Load()), node)
        return node

    def visit_Call(self, node):
        column = _alias(node)
        if column:
            return ast.copy_location(ast.Name(column, ast.Load()), node)
        return self.generic_visit(node)

    def visit_Subscript(self, node):
        column = _alias(node)
        if column:
            return ast.copy_location(ast.Name(column, ast.Load()), node)
        return self.generic_visit(node)


def _copy(node):
    return ast.parse(ast.unparse(node), mode='eval').body


def _format(test):
    """最外層的 and 每段一行，與策略程式的排版相近。"""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        parts = [ast.unparse(value) for value in test.values]
        return ' and\n'.join(f'({part})' if not (part.startswith('(') and part.endswith(')')) else part for part in parts)
    return ast.unparse(test)


RUNTIME = {'args', 'kwargs', 'reasons', 'basic', 'trade', 'datetime', 'self'}


def _runtime(value):
    """值來自策略執行時才有的參數 (args[0]、reasons.xxx、datetime.now()…)：研究資料沒有，不代入。"""
    return any(isinstance(n, ast.Name) and n.id in RUNTIME for n in ast.walk(value))


def _problems(tree, columns, runtime):
    """研究資料沒有對應欄位或算式不支援的部分。"""
    found = []
    known = {str(c).casefold() for c in columns} | {'price'}
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    # a.b、a[...] 已整段列出，裡面的 a 不再重複列
    inner = {id(n.value) for n in ast.walk(tree) if isinstance(n, (ast.Attribute, ast.Subscript))}
    # x in [...] 已列出時，左邊的 a.b 不重複列
    inner |= {id(n.left) for n in ast.walk(tree) if isinstance(n, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in n.ops)}
    for node in ast.walk(tree):
        text = None
        if id(node) in inner:
            continue
        if isinstance(node, ast.Attribute):
            text = f'{ast.unparse(node)}：屬性存取，研究資料沒有這個值'
        elif isinstance(node, ast.Subscript):
            text = f'{ast.unparse(node)}：索引取值，研究資料沒有這個值'
        elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            text = f'{ast.unparse(node)}：不支援 in 比較'
        elif isinstance(node, ast.Name) and node.id in runtime:
            text = f'{node.id} = {ast.unparse(runtime[node.id])}：策略執行時才有的值，研究資料沒有'
        elif isinstance(node, ast.Name) and id(node) not in calls and columns and node.id.casefold() not in known:
            text = f'{node.id}：研究資料沒有這個欄位'
        if text and text not in found:
            found.append(text)
    return found


def strategy_conditions(source, columns=()):
    """回傳 {'class': 類別名稱, 'conditions': [{'code', 'expression', 'warnings'}]}。"""
    try:
        module = ast.parse(source)
    except SyntaxError as error:
        raise ValueError(f'策略程式語法錯誤 (第 {error.lineno} 行)，無法讀取條件。') from None
    klass = next((n for n in module.body if isinstance(n, ast.ClassDef)), None)
    check = next((n for n in ast.walk(klass or module) if isinstance(n, ast.FunctionDef) and n.name == 'check'), None)
    if check is None:
        raise ValueError('找不到 check() 函式。')
    aliases, out, order, runtime = {}, {}, [], {}
    # 名稱別名：函式開頭的 x = trade.get('X', 0)
    for stmt in check.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            column = _alias(stmt.value)
            if column:
                aliases[stmt.targets[0].id] = column

    def walk(body, local, outer, guards):
        local = dict(local)
        for stmt in body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if _alias(stmt.value):
                    continue
                if _runtime(stmt.value):
                    runtime[name] = stmt.value
                    local.pop(name, None)
                else:
                    local[name] = stmt.value
            elif isinstance(stmt, ast.If):
                tests = outer if _is_true(stmt.test) else [*outer, stmt.test]
                code = _returns(stmt.body, True)
                if code:
                    parts = []
                    for part in [*(ast.UnaryOp(ast.Not(), g) for g in guards), *tests]:
                        # 外層與條件本身的 and 攤平，每段一行
                        parts.extend(part.values if isinstance(part, ast.BoolOp) and isinstance(part.op, ast.And) else [part])
                    test = parts[0] if len(parts) == 1 else ast.BoolOp(ast.And(), parts)
                    test = _Substitute(aliases, local).visit(_copy(test))
                    if code in out:
                        out[code] = ast.BoolOp(ast.Or(), [out[code], test])
                    else:
                        out[code] = test
                        order.append(code)
                    continue
                if _returns(stmt.body, False) is not None and not outer:
                    # 函式層級的排除條件：之後所有條件都要不成立
                    guards.append(stmt.test)
                    continue
                walk(stmt.body, local, tests, guards)
                if stmt.orelse:
                    walk(stmt.orelse, local, [*outer, ast.UnaryOp(ast.Not(), stmt.test)], guards)

    walk(check.body, {}, [], [])
    conditions = []
    for code in order:
        tree = out[code]
        conditions.append({'code': code, 'expression': _format(tree), 'warnings': _problems(tree, columns, runtime)})
    return {'class': klass.name if klass else '', 'conditions': conditions}
