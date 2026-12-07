"""Read and replace the five strategy classes without executing a workspace."""
import ast
import hashlib
from io import BytesIO
import os
from pathlib import Path
import tempfile
import tokenize
from datetime import datetime, timezone

from data import ROOT

STRATEGY_CLASSES = ('ExamineOpen', 'RaisePosition', 'StopLoss', 'StopProfit', 'StrategyConfig')


def read_workspace(path, raw=None):
    path = Path(path).resolve()
    if raw is None:
        raw = path.read_bytes()
    encoding, _ = tokenize.detect_encoding(BytesIO(raw).readline)
    source = raw.decode(encoding)
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines(keepends=True)
    classes = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in STRATEGY_CLASSES:
            if node.name in classes:
                raise ValueError(f'{node.name} 有重複定義，請先整理工作區')
            start = min([node.lineno] + [item.lineno for item in node.decorator_list])-1
            classes[node.name] = ''.join(lines[start:node.end_lineno])
    missing = set(STRATEGY_CLASSES)-classes.keys()
    if missing:
        raise ValueError('找不到策略類別：'+', '.join(sorted(missing)))
    return source, encoding, hashlib.sha256(raw).hexdigest(), classes


def replace_strategy_classes(source, replacements, filename='<strategy>'):
    if set(replacements) != set(STRATEGY_CLASSES):
        raise ValueError('需提供五個策略類別')
    newline = '\r\n' if '\r\n' in source else '\n'
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    for node in reversed(tree.body):
        if not isinstance(node, ast.ClassDef) or node.name not in replacements:
            continue
        code = replacements[node.name].strip()
        parsed = ast.parse(code)
        if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.ClassDef) or parsed.body[0].name != node.name:
            raise ValueError(f'{node.name} 區塊必須保留同名 class 定義')
        start = min([node.lineno] + [item.lineno for item in node.decorator_list])-1
        lines[start:node.end_lineno] = [code.replace('\r\n', '\n').replace('\n', newline)+newline]
    updated = ''.join(lines)
    compile(updated, str(filename), 'exec')
    return updated


def save_workspace(path, replacements, expected_hash):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('策略編輯僅支援本專案內的檔案')
    source, encoding, current_hash, _ = read_workspace(path)
    if current_hash != expected_hash:
        raise ValueError('腳本已被外部修改，請先重新載入策略腳本再編輯，以免覆蓋新內容')
    updated = replace_strategy_classes(source, replacements, path)
    if updated == source:
        return current_hash
    backup = ROOT / 'runtime' / 'backtester' / 'workspace-backups'
    backup.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (backup / f'{path.stem}-{stamp}.py').write_bytes(source.encode(encoding))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = handle.name
            handle.write(updated.encode(encoding))
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return hashlib.sha256(updated.encode(encoding)).hexdigest()
