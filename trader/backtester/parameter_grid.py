"""Identify individual strategy literals and build bounded parameter grids."""
import ast
from decimal import Decimal, InvalidOperation
from itertools import product
import math

REASON_CLASS = {'建倉': 'ExamineOpen', '加碼': 'RaisePosition',
                '停損': 'StopLoss', '停利': 'StopProfit'}
MAX_GRID = 10_000


def numeric(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        child = node.operand
        if isinstance(child, ast.Constant) and type(child.value) in (int, float):
            return -child.value if isinstance(node.op, ast.USub) else child.value
    return None


def condition_guards(tree, class_name, reason):
    """Find the enclosing tests of each matching literal return."""
    parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    block = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    if not reason:
        return [block]
    tests = {}
    for node in ast.walk(block):
        if not isinstance(node, ast.Return):
            continue
        value = node.value
        first = value.elts[0] if isinstance(value, (ast.Tuple, ast.List)) and value.elts else value
        if not isinstance(first, ast.Constant) or first.value != reason:
            continue
        cursor = node
        while cursor is not block:
            outer = parent[cursor]
            if isinstance(outer, ast.If) and cursor in outer.body:
                tests[outer.test.lineno, outer.test.col_offset] = outer.test
            cursor = outer
    return [tests[key] for key in sorted(tests)]


def literal_options(source, class_name, reason=None):
    tree = ast.parse(source)
    guards = condition_guards(tree, class_name, reason)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    options = {}
    for guard in guards:
        for node in ast.walk(guard):
            value = numeric(node)
            outer = parents.get(node)
            if value is None or (isinstance(outer, ast.UnaryOp) and numeric(outer) is not None):
                continue
            context = node
            while context in parents and not isinstance(context, (ast.Compare, ast.stmt)):
                context = parents[context]
            key = span(node)
            options[key] = {'value': value, 'line': node.lineno, 'column': node.col_offset,
                            'context': ast.unparse(context), 'guard': span(guard)}
    return dict(sorted(options.items()))


def span(node):
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


def replace_literals(source, keys, values):
    lines = source.encode('utf-8').splitlines(keepends=True)
    for (line, col, end_line, end_col), value in sorted(zip(keys, values), reverse=True):
        literal = f'({value!r})'.encode()
        if line != end_line:
            # Signed constants may be parenthesized over several lines.
            lines[line-1:end_line] = [lines[line-1][:col] + literal + lines[end_line-1][end_col:]]
        else:
            content = lines[line-1]
            lines[line-1] = content[:col] + literal + content[end_col:]
    return b''.join(lines).decode('utf-8')


def parameter_values(start, end, step, discrete, original):
    def decimal(text):
        try:
            value = Decimal(str(text).strip())
            if not value.is_finite() or not math.isfinite(float(value)):
                raise ValueError
            return value
        except (InvalidOperation, OverflowError, ValueError):
            raise ValueError('參數須為有限數字') from None

    if discrete.strip():
        values = [decimal(value) for value in discrete.replace('，', ',').split(',')]
    else:
        first, last, stride = map(decimal, (start, end, step))
        if first > last or stride <= 0:
            raise ValueError('下限須小於等於上限，步長須大於 0')
        if last-first >= stride*MAX_GRID:
            raise ValueError(f'單一參數最多 {MAX_GRID:,} 個候選值')
        count = (last-first)//stride+1
        values = [first+i*stride for i in range(int(count))]
    if type(original) is int and any(value != value.to_integral_value() for value in values):
        # Comparison thresholds can use decimals even when the original literal was an integer.
        return list(dict.fromkeys(float(value) for value in values))
    cast = type(original)
    return list(dict.fromkeys(cast(value) for value in values))


def combinations(values, rules):
    total = math.prod(map(len, values))
    if total > MAX_GRID:
        raise ValueError(f'網格有 {total:,} 組，單次最多 {MAX_GRID:,} 組，請調大步長或分批測試')
    return total, [row for row in product(*values) if all(row[left] < row[right] for left, right in rules)]


def class_code(source, class_name):
    tree = ast.parse(source)
    block = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    lines = source.splitlines(keepends=True)
    start = min([block.lineno]+[node.lineno for node in block.decorator_list])
    return ''.join(lines[start-1:block.end_lineno])


def guard_choices(source, class_name, reason):
    return {span(node): ast.unparse(node) for node in condition_guards(ast.parse(source), class_name, reason)
            if isinstance(node, ast.expr)}


def add_research_guard(source, guard, feature):
    lines = source.encode('utf-8').splitlines(keepends=True)
    line, col, end_line, end_col = guard
    block = lines[line-1:end_line]
    prefix = block[0][:col]
    suffix = block[-1][end_col:]
    expression = block[0][col:end_col] if len(block) == 1 else b''.join(
        [block[0][col:], *block[1:-1], block[-1][:end_col]])
    clause = f" and trade.get({feature!r}, 0) == 1)".encode()
    lines[line-1:end_line] = [prefix+b'(('+expression+b')'+clause+suffix]
    return b''.join(lines).decode('utf-8')


def collapse_equivalent(source, class_name, reason, keys, rows):
    """Compare scalar range predicates only when all edits are in one guard."""
    if not reason:
        return rows
    guards = condition_guards(ast.parse(source), class_name, reason)
    guard = next((item for item in reversed(guards)
                  if set(keys) <= {span(node) for node in ast.walk(item) if numeric(node) is not None}), None)
    if guard is None:
        return rows
    seen = set()
    distinct = []
    for row in rows:
        source_guard = _predicate(guard, dict(zip(keys, row)))
        if source_guard is None:
            return rows
        if source_guard not in seen:
            seen.add(source_guard)
            distinct.append(row)
    return distinct


def _predicate(node, changes):
    """Canonicalize AND/OR within pure scalar predicates, retaining other terms."""
    def expression(item):
        value = changes.get(span(item), numeric(item))
        if value is not None:
            return 'constant', value
        if isinstance(item, ast.Name):
            return 'name', item.id
        if isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.USub, ast.UAdd)):
            return type(item.op).__name__, expression(item.operand)
        if isinstance(item, ast.BinOp) and isinstance(item.op, (ast.Mult, ast.Add, ast.Sub)):
            return type(item.op).__name__, expression(item.left), expression(item.right)
        raise ValueError

    def branches(item):
        if isinstance(item, ast.BoolOp):
            terms = [branches(child) for child in item.values]
            if isinstance(item.op, ast.Or):
                return [clause for term in terms for clause in term]
            if math.prod(map(len, terms)) > 128:
                raise ValueError
            return [sum(parts, []) for parts in product(*terms)]
        if not isinstance(item, ast.Compare):
            raise ValueError
        operands = [expression(value) for value in [item.left, *item.comparators]]
        comparisons = [(type(op).__name__, a, b) for op, a, b in zip(item.ops, operands, operands[1:])]
        return [comparisons]

    def clause_key(comparisons):
        limits = {}
        other = []
        for op, left, right in comparisons:
            if left[0] == 'constant' and right[0] == 'name':
                left, right = right, left
                op = {'Lt': 'Gt', 'LtE': 'GtE', 'Gt': 'Lt', 'GtE': 'LtE'}.get(op, op)
            if left[0] != 'name' or right[0] != 'constant' or op not in ('Lt', 'LtE', 'Gt', 'GtE'):
                other.append((op, left, right))
                continue
            direction = op.startswith('Gt')
            value = (right[1] if direction else -right[1], not op.endswith('E'))
            limit_key = left[1], direction
            limits[limit_key] = max(value, limits.get(limit_key, value))
        for (name, lower), (value, strict) in limits.items():
            upper = limits.get((name, False))
            if lower and upper and (value > -upper[0] or (value == -upper[0] and (strict or upper[1]))):
                return None
        return tuple(sorted(limits.items())), tuple(other)

    try:
        return tuple(key for term in branches(node) if (key := clause_key(term)) is not None)
    except ValueError:
        return None
