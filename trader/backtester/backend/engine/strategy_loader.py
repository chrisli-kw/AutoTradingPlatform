"""Load strategy definitions and their dependencies, excluding workspace actions."""
import ast
from pathlib import Path
import symtable

from workspace import STRATEGY_CLASSES, read_workspace

DEFAULT_STRATEGY = Path(__file__).with_name('default_strategy.py')


def _bindings(node):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return {node.name}
    if isinstance(node, ast.Import):
        return {item.asname or item.name.split('.')[0] for item in node.names}
    if isinstance(node, ast.ImportFrom):
        return {item.asname or item.name for item in node.names if item.name != '*'}
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {child.id for target in targets for child in ast.walk(target) if isinstance(child, ast.Name)}
    if isinstance(node, (ast.If, ast.Try)):
        return set().union(*(_bindings(child) for child in [*node.body, *node.orelse,
            *(child for handler in getattr(node, 'handlers', []) for child in handler.body)]))
    return set()


def _references(node):
    table = symtable.symtable(ast.unparse(node), '<strategy>', 'exec')
    def visit(scope):
        names = {symbol.get_name() for symbol in scope.get_symbols() if symbol.is_referenced() and symbol.is_global()}
        for child in scope.get_children():
            names.update(visit(child))
        return names
    return visit(table)


def strategy_tree(path, source=None):
    if source is None:
        source, _, _, _ = read_workspace(path)
    tree = ast.parse(source, filename=str(path))
    bindings = {}
    selected = set()
    for index, node in enumerate(tree.body):
        for name in _bindings(node):
            if name not in ('fms', 'results'):
                bindings.setdefault(name, []).append(index)
        if isinstance(node, ast.ImportFrom) and (node.module == '__future__' or any(item.name == '*' for item in node.names)):
            selected.add(index)
    pending = list(STRATEGY_CLASSES)
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        for index in bindings.get(name, []):
            if index not in selected:
                selected.add(index)
                pending.extend(_references(tree.body[index]))
    return ast.Module(body=[node for index, node in enumerate(tree.body) if index in selected], type_ignores=[])
