"""Compile numeric feature formulas and insert their portable Python into StrategyConfig."""
import ast
import difflib
import inspect
import keyword
import re
import textwrap
from dataclasses import dataclass

from filter_expression import MATH_ARITY, numeric_operation, parse_expression


def _numeric_code(expression, columns, functions, referenced, parameters=()):
    tree, fields = parse_expression(expression, [*columns, *parameters], functions)

    def emit(node):
        if isinstance(node, ast.Name):
            column = fields[node.id]
            if column in parameters:
                return f'values[{column!r}]'
            referenced.add(column)
            return f'column({column!r})'
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return f'constant({node.value!r})'
        if isinstance(node, ast.BinOp):
            return f'operation({type(node.op).__name__!r}, {emit(node.left)}, {emit(node.right)})'
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return f'operation({type(node.op).__name__!r}, {emit(node.operand)})'
        if isinstance(node, ast.Call):
            name = node.func.id
            if name == 'rolling_zscore':
                return f'operation({name!r}, {emit(node.args[0])}, {node.args[1].value})'
            arguments = ', '.join(emit(value) for value in node.args)
            return f'operation({name!r}, {arguments})' if name in MATH_ARITY else f'custom_{name}({arguments})'
        raise ValueError('衍生欄位須為數值算式。比較及布林組合請填在條件篩選。')

    return emit(tree)


def feature_program(columns, definitions, custom_functions, target=None):
    """Return one portable calculation used by both the viewer and the saved script."""
    functions = dict(MATH_ARITY)
    helpers = []
    available = list(columns)
    referenced = set()
    for index, line in enumerate(line for line in custom_functions.splitlines() if line.strip()):
        match = re.fullmatch(r'\s*([A-Za-z_]\w*)\s*\(([^()]*)\)\s*=\s*(.+)', line)
        if not match:
            raise ValueError('自訂函數格式為 名稱(參數) = 數值算式，每行一個。')
        name, signature, expression = match.groups()
        parameters = tuple(value.strip() for value in signature.split(','))
        if (index >= 10 or name in functions or keyword.iskeyword(name) or
                not 1 <= len(parameters) <= 8 or len(set(parameters)) != len(parameters) or
                any(not value.isidentifier() or keyword.iskeyword(value) for value in parameters)):
            raise ValueError(f'無法使用自訂函數「{name}」的名稱或參數。')
        code = _numeric_code(expression, (), functions, referenced, parameters)
        helpers.extend([f'def custom_{name}(*args):', f'    values = dict(zip({parameters!r}, args))',
                        f'    return {code}'])
        functions[name] = (len(parameters), len(parameters))

    assignments = []
    dependencies = {}
    for name, expression in definitions:
        if (not name.isidentifier() or keyword.iskeyword(name) or
                name.casefold() in {str(column).casefold() for column in available}):
            raise ValueError(f'衍生欄位「{name}」必須使用不重複的 Python 欄位名稱。')
        inputs = set()
        try:
            code = _numeric_code(expression, available, functions, inputs)
        except ValueError as error:
            raise ValueError(f'{name}：{error}') from error
        dependencies[name] = inputs
        assignments.append((name, f'output[{name!r}] = {code}'))
        available.append(name)
    if target is not None:
        required = {target}
        for name in reversed(dependencies):
            if name in required:
                required.update(dependencies[name])
        assignments = [(name, code) for name, code in assignments if name in required]
    for name, _ in assignments:
        referenced.update(dependencies[name])
    names = [name for name, _ in assignments]
    assignments = [code for _, code in assignments]
    inputs = sorted({name for name in referenced if name in columns} | {'Time'})
    lines = ['def calculate(frame):', '    import pandas as pd', '',
             '    def calculate_group(bars):', '        output = pd.DataFrame(index=bars.index)', '',
             '        def column(name):', '            values = output[name] if name in output else bars[name]',
             '            if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):',
             "                raise ValueError(f'欄位 {name} 必須是數值。')",
             "            return values.astype(float).replace([float('inf'), float('-inf')], float('nan'))", '',
             '        def constant(value):', '            return pd.Series(float(value), index=bars.index)', '',
             *['        '+line for line in textwrap.dedent(inspect.getsource(numeric_operation))
               .replace('def numeric_operation(', 'def operation(', 1).rstrip().splitlines()],
             *['        '+line for line in helpers + assignments],
             '        return output', '',
             '    def resolve(name):',
             '        if name in frame:',
             '            return name',
             '        matches = [field for field in frame if str(field).casefold() == name.casefold()]',
             '        if len(matches) != 1:',
             '            raise ValueError(f"找不到唯一對應的欄位 {name}。")',
             '        return matches[0]', '',
             f'    inputs = {inputs!r} + (["name"] if "name" in frame else [])',
             '    mapping = {resolve(name): name for name in inputs}',
             '    ordered = frame.loc[:, list(mapping)].rename(columns=mapping).reset_index(drop=True)',
             '    if not ordered["Time"].is_monotonic_increasing:',
             '        ordered = ordered.sort_values("Time", kind="stable")',
             '    if "name" in ordered and ordered["name"].nunique(dropna=False) > 1:',
             '        groups = ordered.groupby("name", dropna=False, observed=True, sort=False)',
             '        result = pd.concat([calculate_group(group) for _, group in groups])',
             '    else:',
             '        result = calculate_group(ordered)',
             '    result = result.reindex(range(len(frame)))',
             '    result.index = frame.index',
             '    return result']
    return '\n'.join(lines), names


def calculate_features(frame, program):
    namespace = {}
    # The program contains only generated operations and quoted column names.
    exec(compile(program, '<research features>', 'exec'), namespace)
    return namespace['calculate'](frame)


@dataclass(frozen=True)
class PythonFeatures:
    functions: str
    assignments: str
    names: tuple


def python_features(functions, assignments):
    """Check the Python integration points without running the user's code."""
    functions, assignments = textwrap.dedent(functions).strip(), textwrap.dedent(assignments).strip()
    helpers = ast.parse(functions, filename='<自訂共用函數>')
    if any(not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for node in helpers.body):
        raise ValueError('自訂共用函數區請使用 def 定義函數。需要的 import 可以放在同區或函數內。')
    names = []
    for node in ast.parse(assignments, filename='<特徵指定式>').body:
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        if (not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name) or
                target.value.id != 'df' or not isinstance(target.slice, ast.Constant) or
                not isinstance(target.slice.value, str) or not target.slice.value.strip()):
            raise ValueError("每項特徵需使用 df['欄位名稱'] = 算式。")
        name = target.slice.value
        if name.casefold() in {value.casefold() for value in names} | {
                'time', 'ttime', 'name', 'open', 'high', 'low', 'close', 'volume'}:
            raise ValueError(f'特徵名稱重複或與原始欄位衝突：{name}')
        names.append(name)
    if names:
        compile(_python_body(PythonFeatures(functions, assignments, tuple(names))), '<自訂特徵>', 'exec')
    return PythonFeatures(functions, assignments, tuple(names))


def _python_body(program):
    return '\n\n'.join(part for part in (
        'import pandas as pd\nimport numpy as np', program.functions, program.assignments) if part)


def calculate_python_features(frame, program, scale):
    """Execute the user's local strategy code on an isolated copy of the selected KBar data."""
    sample = frame.copy(deep=True)
    if not sample.Time.is_monotonic_increasing:
        sample.sort_values('Time', kind='stable', inplace=True)
    expected_index = sample.index
    namespace = {'df': sample, 'scale': scale}
    exec(compile(_python_body(program), '<自訂特徵>', 'exec'), namespace)
    derived = sample.loc[:, list(program.names)]
    if namespace['df'] is not sample or len(sample) != len(frame) or not sample.index.equals(expected_index):
        raise ValueError('特徵運算需保留原始 K 棒的列與索引。')
    import pandas as pd
    for name in program.names:
        if not pd.api.types.is_numeric_dtype(derived[name]) or pd.api.types.is_bool_dtype(derived[name]):
            raise ValueError(f'「{name}」須產生數值欄位。比較式請輸入在手動條件算式。')
    return derived if sample.index.equals(frame.index) else derived.reindex(frame.index)


def _method_statements(node):
    """Walk executable statements, skipping the bodies of user-defined helpers."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield from _method_statements(child)


def _assigned_column(statement, frame):
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
    elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        target = statement.target
    else:
        return None
    if not isinstance(target, ast.Subscript):
        return None
    value, key = target.value, target.slice
    if (isinstance(value, ast.Attribute) and value.attr == 'loc' and isinstance(key, ast.Tuple) and
            len(key.elts) == 2 and isinstance(key.elts[0], ast.Slice) and
            not any(ast.iter_child_nodes(key.elts[0]))):
        value, key = value.value, key.elts[1]
    if (isinstance(value, ast.Name) and value.id == frame and isinstance(key, ast.Constant) and
            isinstance(key.value, str)):
        return key.value
    return None


def _generated_feature_block(node, frame):
    """Recognize both generations of the export format, including older unmarked files."""
    if not isinstance(node, ast.If) or not node.orelse:
        return None
    test = node.test
    if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and
            test.left.id == 'scale' and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq) and
            isinstance(test.comparators[0], ast.Constant)):
        return None
    names = [_assigned_column(statement, frame) for statement in node.orelse]
    if not all(names) or any(not isinstance(statement, ast.Assign) or ast.unparse(statement.value) != "float('nan')"
                             for statement in node.orelse):
        return None
    entry = node.body[0]
    if isinstance(entry, ast.FunctionDef) and entry.name.startswith('_apply_research_features') and len(node.body) == 2:
        call = node.body[-1]
        if isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and ast.unparse(call.value.func) == entry.name:
            assignments = [statement for statement in entry.body if _assigned_column(statement, 'df') is not None]
            if {_assigned_column(statement, 'df') for statement in assignments} == set(names):
                return assignments, 'df', None
    if isinstance(entry, ast.Assign) and isinstance(entry.value, ast.Call) and isinstance(entry.value.func, ast.Attribute):
        callee = entry.value.func
        if ast.unparse(callee.value) == 'StrategyConfig' and callee.attr.startswith('_research_'):
            assignments = node.body[1:]
            if {_assigned_column(statement, frame) for statement in assignments} == set(names):
                return assignments, frame, callee.attr
    return None


def _feature_registry(config, first_list, names):
    """Collect literal entries without rewriting hand-maintained Features lists."""
    existing = {item.value for item in first_list.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)}
    for statement in config.body:
        if (isinstance(statement, ast.AugAssign) and isinstance(statement.target, ast.Name) and
                statement.target.id == 'Features' and isinstance(statement.op, ast.Add) and
                isinstance(statement.value, (ast.List, ast.Tuple))):
            existing.update(item.value for item in statement.value.elts if isinstance(item, ast.Constant))
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
            if ast.unparse(call.func) == 'Features.append' and len(call.args) == 1 and isinstance(call.args[0], ast.Constant):
                existing.add(call.args[0].value)
            if ast.unparse(call.func) == 'Features.extend' and len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)):
                existing.update(item.value for item in call.args[0].elts if isinstance(item, ast.Constant))
    return [name for name in names if name not in existing]


def _overwritten_statements(config, method, frame, names):
    """Find obsolete writes and the earliest point where their replacements are needed."""
    earliest, obsolete, unused_helpers, partial_helpers = method.body[-1], set(), set(), {}
    for top_level in method.body[:-1]:
        block = _generated_feature_block(top_level, frame)
        if block:
            assignments, target, helper = block
            replaced = {node for node in assignments if _assigned_column(node, target) in names}
            if replaced == set(assignments) and replaced:
                obsolete.add(top_level)
                if helper:
                    unused_helpers.add(helper)
            elif replaced:
                obsolete.update(replaced)
                obsolete.update(node for node in top_level.orelse if _assigned_column(node, frame) in names)
                if helper:
                    partial_helpers[helper] = {_assigned_column(node, target) for node in replaced}
        elif not isinstance(top_level, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            replaced = {node for node in (top_level, *_method_statements(top_level))
                        if _assigned_column(node, frame) in names}
            obsolete.update(replaced)
        else:
            replaced = set()
        if replaced and top_level.lineno < earliest.lineno:
            earliest = top_level
    for helper in unused_helpers:
        references = [node for node in ast.walk(config) if isinstance(node, ast.Attribute) and node.attr == helper]
        if len(references) == 1:
            obsolete.update(node for node in config.body if isinstance(node, ast.FunctionDef) and node.name == helper)
    return earliest, obsolete, partial_helpers


def _removal_edits(source, tree, obsolete):
    """Keep unrelated code and leave pass only where deleting a write empties a suite."""
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1]+len(line))

    def offset(line, column):
        return offsets[line-1]+len(lines[line-1].encode()[:column].decode())

    required = set()
    for parent in ast.walk(tree):
        for _, suite in ast.iter_fields(parent):
            if isinstance(suite, list) and suite and all(statement in obsolete for statement in suite):
                required.add(suite[0])
    edits = []
    for node in obsolete:
        first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, 'decorator_list', []))])
        start = offset(first, node.col_offset)
        finish = offset(node.end_lineno, node.end_col_offset)
        after = source[finish:offsets[node.end_lineno]].strip()
        if source[offsets[first-1]:start].strip() or (after and not after.startswith('#')):
            edits.append((start, finish, 'pass'))
        elif node in required:
            edits.append((start, finish, 'pass'))
        else:
            edits.append((offsets[first-1], offsets[node.end_lineno], ''))
    return offsets, offset, edits


def _quick_dependency_edits(config, partial_helpers, offset):
    """Keep older sibling formulas reading the newly updated feature values."""
    edits = []
    for method in config.body:
        if not isinstance(method, ast.FunctionDef) or method.name not in partial_helpers:
            continue
        replacements = partial_helpers[method.name]
        inputs = next((node.value.left for node in method.body if isinstance(node, ast.Assign) and
                       len(node.targets) == 1 and ast.unparse(node.targets[0]) == 'inputs' and
                       isinstance(node.value, ast.BinOp) and isinstance(node.value.left, ast.List)), None)
        if inputs is None or not all(isinstance(item, ast.Constant) for item in inputs.elts):
            continue
        original_inputs = [item.value for item in inputs.elts]
        required = original_inputs+sorted(replacements.difference(original_inputs))
        edits.append((offset(inputs.lineno, inputs.col_offset),
                      offset(inputs.end_lineno, inputs.end_col_offset), repr(required)))
        for statement in ast.walk(method):
            name = _assigned_column(statement, 'output')
            if name in replacements:
                value = statement.value
                edits.append((offset(value.lineno, value.col_offset),
                              offset(value.end_lineno, value.end_col_offset), f'column({name!r})'))
    return edits


def strategy_feature_preview(source, names, program, scale):
    names = list(names)
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef) or tree.body[0].name != 'StrategyConfig':
        raise ValueError('請先確認 StrategyConfig 區塊的類別定義。')
    config = tree.body[0]
    methods = [node for node in config.body if isinstance(node, ast.FunctionDef) and node.name == 'add_features']
    targets = [node for node in config.body if isinstance(node, (ast.Assign, ast.AnnAssign)) and
               any(isinstance(target, ast.Name) and target.id == 'Features'
                   for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    if len(methods) != 1 or len(targets) != 1 or not isinstance(targets[0].value, ast.List):
        raise ValueError('需要一個 add_features 和一份以串列宣告的 Features。')
    method = methods[0]
    returns = [node for node in _method_statements(method) if isinstance(node, ast.Return)]
    end = method.body[-1]
    if (returns != [end] or not isinstance(end.value, ast.Name) or end.col_offset <= method.col_offset or
            'scale' not in {arg.arg for arg in [*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs]}):
        raise ValueError('需要帶有 scale 參數、且最後只有一個 return 資料框的 add_features。')
    registered = _feature_registry(config, targets[0].value, names)
    first_replaced, obsolete, partial_helpers = _overwritten_statements(config, method, end.value.id, set(names))
    lines = source.splitlines(keepends=True)
    indent = re.match(r'\s*', lines[end.lineno-1]).group()
    class_indent = re.match(r'\s*', lines[method.lineno-1]).group()
    frame = end.value.id
    removed_nodes = {child for node in obsolete for child in ast.walk(node)}
    method_names = {node.id for node in ast.walk(method) if isinstance(node, ast.Name) and node not in removed_nodes}
    extra_method = ''
    if isinstance(program, PythonFeatures):
        # Isolate the user's imports and helpers from any earlier local variables in add_features.
        local_scope = '_apply_research_features'
        while local_scope in method_names:
            local_scope += '_'
        body = _python_body(program)
        body = f'def {local_scope}(df, scale):\n'+textwrap.indent(body, '    ')+f'\n{local_scope}({frame}, scale)'
        additions = [f'if scale == {scale!r}:', textwrap.indent(body, '    ')]
    else:
        helper = '_research_' + names[-1]
        occupied = {getattr(node, 'name', None) for node in config.body if node not in obsolete}
        while helper in occupied:
            helper += '_'
        temporary = helper + '_values'
        while temporary in method_names:
            temporary += '_'
        additions = [f'if scale == {scale!r}:', f'    {temporary} = StrategyConfig.{helper}({frame})']
        additions.extend(f'    {frame}[{name!r}] = {temporary}[{name!r}]' for name in names)
        method_source = program.replace('def calculate(frame):', f'def {helper}(frame):', 1)
        extra_method = textwrap.indent('@staticmethod\n'+method_source+'\n', class_indent)
    additions += ['else:', *(f'    {frame}[{name!r}] = float("nan")' for name in names)]
    scale_flag = '' if any(isinstance(node, ast.Assign) and
                          any(isinstance(target, ast.Name) and target.id == '_research_scale_aware' for target in node.targets)
                          for node in config.body) else class_indent+'_research_scale_aware = True\n\n'
    offsets, offset, edits = _removal_edits(source, tree, obsolete)
    edits.extend(_quick_dependency_edits(config, partial_helpers, offset))
    position = offsets[first_replaced.lineno-1]
    edits.append((position, position, textwrap.indent('\n'.join(additions)+'\n', indent)))
    if registered:
        position = offsets[targets[0].end_lineno]
        edits.append((position, position, class_indent+f'Features += {registered!r}\n'))
    if scale_flag or extra_method:
        position = offsets[config.end_lineno]
        edits.append((position, position, '\n'+scale_flag+extra_method))
    updated = source
    for start, finish, replacement in sorted(edits, reverse=True):
        updated = updated[:start]+replacement+updated[finish:]
    compile(updated, '<StrategyConfig>', 'exec')
    return updated, ''.join(difflib.unified_diff(source.splitlines(True), updated.splitlines(True),
                                               fromfile='StrategyConfig', tofile='StrategyConfig（預覽）'))
