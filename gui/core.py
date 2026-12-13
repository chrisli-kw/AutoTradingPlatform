'''路徑、偏好設定、帳號清單、交易程式啟動與指令

這個模組不 import trader 套件 (會連帶載入 shioaji)，runtime 檔案的讀寫直接載入
trader/utils/runtime.py 這一個檔案，與交易程式使用同一份格式。
'''
import os
import re
import sys
import json
import time
import threading
import subprocess
import configparser
import importlib.util
from pathlib import Path
from datetime import datetime

PROJECT = Path(__file__).resolve().parent.parent
RUNTIME = PROJECT / 'runtime'
GUI_RUNTIME = RUNTIME / 'gui'
LOG_DIR = PROJECT / 'logs'
STRATEGY_DIR = PROJECT / 'trader' / 'scripts' / 'StrategySet'
RESERVED_DIRS = {'backtester', 'gui'}
ACTIVE_STATES = {'running', 'paused', 'starting', 'stopping', 'reconnecting', 'restarting'}

CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def _load_runtime():
    spec = importlib.util.spec_from_file_location('gui_trader_runtime', PROJECT / 'trader' / 'utils' / 'runtime.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUNTIME_ROOT = RUNTIME
    return module


runtime = _load_runtime()


# ---------------------------------------------------------------- 偏好設定
PREF_PATH = GUI_RUNTIME / 'preferences.json'
PREF_DEFAULTS = {
    'theme': 'dark', 'collapsed': False, 'page': 'live', 'account': '',
    'target': '', 'scale': '1', 'level': 'all', 'line': False, 'follow': True,
    'indicators': {},  # 即時 K 線圖的技術指標 {名稱: {'on': bool, 'p': '參數'}}
    'wsClass': 'ExamineOpen', 'wsTab': 'overview', 'features': [],
    'statYear': 0, 'statMonth': 0, 'statExit': False, 'statSubset': '',
    'perfCharts': ['price', 'balance', 'drawdown', 'monthly', 'yearly'], 'perfCompare': True, 'perfProduct': '', 'perfPeriod': 'trade',
    'durStat': '中位數', 'durAdd': False, 'durLoss': False,
    'ui': {},  # 功能模組各自的畫面選擇 (gui/static/modules)，以 key 合併更新
}
_pref_lock = threading.Lock()


def load_prefs() -> dict:
    prefs = dict(PREF_DEFAULTS)
    try:
        saved = json.loads(PREF_PATH.read_text(encoding='utf-8'))
        prefs.update({k: v for k, v in saved.items() if k in PREF_DEFAULTS})
    except (OSError, ValueError):
        pass
    return prefs


UI_VALUE_LIMIT = 16 * 1024
UI_TOTAL_LIMIT = 512 * 1024


def merge_ui(current: dict, patch: dict) -> dict:
    '''模組的畫面選擇：鍵 ≤ 80 字、值可 JSON 化且 ≤ 16KB；值為 None 代表刪除'''
    merged = dict(current) if isinstance(current, dict) else {}
    for key, value in patch.items():
        if not isinstance(key, str) or not 0 < len(key) <= 80:
            continue
        if value is None:
            merged.pop(key, None)
            continue
        try:
            text = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            continue
        if len(text) <= UI_VALUE_LIMIT:
            merged[key] = value
    while merged and len(json.dumps(merged, ensure_ascii=False)) > UI_TOTAL_LIMIT:
        merged.pop(next(iter(merged)))
    return merged


def save_prefs(values: dict) -> dict:
    '''只接受白名單內的畫面選擇；金鑰等資料不會經過這裡'''
    with _pref_lock:
        prefs = load_prefs()
        for key, value in values.items():
            if key == 'ui' and isinstance(value, dict):
                prefs['ui'] = merge_ui(prefs.get('ui') or {}, value)
                continue
            if key in PREF_DEFAULTS and isinstance(value, type(PREF_DEFAULTS[key])):
                if isinstance(value, list):  # 疊圖特徵：只收短字串，最多 12 個
                    value = [v for v in value if isinstance(v, str) and 0 < len(v) <= 80][:12]
                if key == 'indicators':  # 技術指標：名稱 ≤ 12 字、參數 ≤ 40 字，最多 20 項
                    value = {str(k)[:12]: {'on': bool(v.get('on')), 'p': str(v.get('p') or '')[:40]}
                             for k, v in list(value.items())[:20] if isinstance(v, dict)}
                prefs[key] = value
        GUI_RUNTIME.mkdir(parents=True, exist_ok=True)
        tmp = PREF_PATH.with_suffix('.tmp')
        tmp.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(PREF_PATH)
        return prefs


# ---------------------------------------------------------------- 帳號
def config_accounts() -> list[str]:
    config = configparser.ConfigParser()
    config.read(PROJECT / 'lib' / 'config.ini', encoding='utf8')
    text = config.get('ACCOUNT', 'USERS', fallback='')
    return [x for x in text.replace(' ', '').split(',') if x]


def runtime_accounts() -> list[str]:
    if not RUNTIME.exists():
        return []
    return [p.name for p in RUNTIME.iterdir()
            if p.is_dir() and p.name not in RESERVED_DIRS and (p / 'status.json').exists()]


def strategy_names() -> list[str]:
    if not STRATEGY_DIR.exists():
        return []
    return sorted(p.stem for p in STRATEGY_DIR.glob('*.py') if not p.name.startswith('_'))


# ---------------------------------------------------------------- 狀態
def parse_time(value):
    try:
        return datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
    except (TypeError, ValueError):
        return None


def status_age(status: dict):
    updated = parse_time(status.get('updated_at'))
    return (datetime.now() - updated).total_seconds() if updated else None


def pid_alive(pid) -> bool:
    try:
        import psutil
        return bool(pid) and psutil.pid_exists(int(pid))
    except (ImportError, ValueError, TypeError):
        return False


def is_active(account: str, status: dict | None = None) -> bool:
    status = runtime.read_status(account) if status is None else status
    if status.get('status') in ACTIVE_STATES:
        age = status_age(status)
        return age is not None and age <= 60 and pid_alive(status.get('pid'))
    return False


# ---------------------------------------------------------------- 交易程式
_start_lock = threading.Lock()


def _creation_flags(breakaway: bool) -> int:
    flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    return flags | CREATE_BREAKAWAY_FROM_JOB if breakaway else flags


def start_trader(account: str) -> tuple[bool, str]:
    '''交易程式獨立於網站執行：關閉網頁、網站或啟動器都不影響它'''
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', account or ''):
        return False, '帳號名稱不正確'
    with _start_lock:
        if is_active(account):
            return False, f'{account} 已經在執行'
        LOG_DIR.mkdir(exist_ok=True)
        command = [sys.executable, str(PROJECT / 'run.py'), '-TASK', 'auto_trader', '-ACCT', account]
        out_path = LOG_DIR / f'{account}.session.log'
        kwargs = dict(cwd=str(PROJECT), stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        with out_path.open('a', encoding='utf-8', errors='ignore') as out:
            kwargs['stdout'] = out
            if os.name == 'nt':
                try:
                    # 啟動器以 job object 管理網站；交易程式需脫離該 job，啟動器結束時才不會被一起關閉
                    process = subprocess.Popen(command, creationflags=_creation_flags(True), **kwargs)
                except OSError:
                    # 不在 job 內或 job 不允許脫離時，以一般方式啟動
                    process = subprocess.Popen(command, creationflags=_creation_flags(False), **kwargs)
            else:
                process = subprocess.Popen(command, start_new_session=True, **kwargs)
        runtime.write_status(account, 'starting', '網站已啟動交易程式', pid=process.pid)
        runtime.write_session(
            account, pid=process.pid, command=' '.join(command), cwd=str(PROJECT),
            session_log=str(out_path), started_at=runtime.now_text(), launcher='gui')
        return True, f'{account} 交易程式已啟動 (PID {process.pid})'


COMMANDS = {'pause', 'resume', 'stop'}


def send_command(account: str, command: str, payload: dict | None = None):
    runtime.write_command(account, command, payload)


# ---------------------------------------------------------------- log
LOG_RE = re.compile(r'^(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')


def log_path(account: str) -> Path:
    return LOG_DIR / f'{account}.log'


class FileTail:
    '''追蹤檔案新增的行；檔案被換掉或截短時從頭讀'''

    def __init__(self, path: Path, initial_lines: int = 300):
        self.path = path
        self.initial_lines = initial_lines
        self.offset = None
        self.identity = None

    def read(self) -> tuple[list[str], bool]:
        try:
            stat = self.path.stat()
        except OSError:
            reset = self.offset is not None
            self.offset = self.identity = None
            return [], reset
        identity = (stat.st_ctime_ns, getattr(stat, 'st_ino', 0))
        reset = self.offset is None or identity != self.identity or stat.st_size < self.offset
        if not reset and stat.st_size == self.offset:
            return [], False
        with self.path.open('rb') as f:
            start = max(0, stat.st_size - 256 * 1024) if reset else self.offset
            f.seek(start)
            data = f.read()
            if reset and start:
                head, _, data = data.partition(b'\n')
                start += len(head) + 1
            # 只取完整的行，最後一行還在寫入時留到下次
            cut = data.rfind(b'\n')
            self.identity = identity
            if cut < 0:
                self.offset = start
                return [], reset
            consumed = data[:cut + 1]
            self.offset = start + len(consumed)
        lines = [runtime.strip_ansi(x) for x in consumed.decode('utf-8', 'ignore').splitlines()]
        return (lines[-self.initial_lines:] if reset else lines), reset


def wait_until(predicate, timeout: float, step: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()
