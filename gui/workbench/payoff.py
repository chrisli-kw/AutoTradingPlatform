'''期權獲利曲線模擬：期交所每日 Delta 值、手動查詢庫存

- Delta 值讀 {DATA_PATH}/option-delta/YYYY/YYYYMM/YYYY-MM-DD-delta.csv (排程 08:40／16:45 下載)
- 查詢庫存另開一個 Python 程序 (payoff_query.py)：每次從 DB 讀金鑰登入 API、查完就登出；
  網站本身不保留 API 連線，金鑰也不經過這個程序。結果存在 runtime/gui/payoff/<帳號>.json，
  重開網站、切換頁面、重新整理都讀這份暫存，只有手動重新查詢才會再登入 API
'''
import configparser
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
MARK = '@@PAYOFF@@'
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
ACCOUNT_RE = re.compile(r'^[\w.\-]{1,50}$')
UNDERLYING = 'TXO'  # 臺指選擇權 (含週選)；Delta 表只取這個商品

_lock = threading.Lock()
_query_lock = threading.Lock()
_last: dict[str, dict] = {}
_tables: dict[str, tuple] = {}


def _data_path() -> Path:
    override = os.environ.get('GUI_DATA_PATH')
    if override:
        return Path(override)
    config = configparser.ConfigParser()
    config.read(PROJECT / 'lib' / 'config.ini', encoding='utf8')
    path = Path(config.get('DATA', 'DATA_PATH', fallback='./data') or './data')
    return path if path.is_absolute() else PROJECT / path


def _delta_root() -> Path:
    return _data_path() / 'option-delta'


def _delta_file(date: str) -> Path:
    year, month, _ = date.split('-')
    return _delta_root() / year / f'{year}{month}' / f'{date}-delta.csv'


def _published(path: Path) -> str:
    '''檔案第一筆資料的公布日期時間 (只讀前兩行)'''
    try:
        with open(path, encoding='utf-8-sig') as file:
            header = file.readline().rstrip('\r\n').split(',')
            first = file.readline().rstrip('\r\n').split(',')
        index = header.index('公布日期時間')
        return first[index].strip() if index < len(first) else ''
    except (OSError, ValueError):
        return ''


def delta_dates() -> dict:
    '''已下載的 Delta 資料日期 (新到舊)'''
    root = _delta_root()
    files = sorted(root.glob('*/*/*-delta.csv'), reverse=True) if root.exists() else []
    dates = []
    for path in files:
        date = path.name[:10]
        if DATE_RE.match(date):
            dates.append({'date': date, 'published': _published(path)})
    return {'dates': dates, 'folder': str(root)}


def delta_table(date: str) -> dict:
    '''某日臺指選擇權各到期、各履約價的買賣權 Delta：
    {date, published, expiries:[{code, expiry, rows:[[strike, call, put]]}]}'''
    if not DATE_RE.match(str(date or '')):
        raise ValueError('日期格式須為 YYYY-MM-DD')
    path = _delta_file(date)
    if not path.exists():
        raise ValueError(f'尚未下載 {date} 的 Delta 資料')
    stamp = path.stat().st_mtime
    with _lock:
        cached = _tables.get(date)
        if cached and cached[0] == stamp:
            return cached[1]

    df = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    df = df[df['商品'].str.strip() == UNDERLYING].copy()
    df['K'] = pd.to_numeric(df['履約價格'], errors='coerce')
    df['delta'] = pd.to_numeric(df['Delta值'], errors='coerce')
    df = df.dropna(subset=['K', 'delta'])
    expiries = []
    for (code, expiry), group in df.groupby(['到期月份(週別)', '契約到期日']):
        calls = group[group['買賣權'].str.contains('買')].set_index('K')['delta']
        puts = group[group['買賣權'].str.contains('賣')].set_index('K')['delta']
        calls = calls[~calls.index.duplicated()]
        puts = puts[~puts.index.duplicated()]
        strikes = sorted(set(calls.index) | set(puts.index))
        expiry = str(expiry).strip()
        expiries.append({
            'code': str(code).strip(),
            'expiry': f'{expiry[:4]}-{expiry[4:6]}-{expiry[6:8]}' if len(expiry) == 8 else expiry,
            'rows': [[float(k),
                      None if k not in calls.index else float(calls[k]),
                      None if k not in puts.index else float(puts[k])] for k in strikes],
        })
    expiries.sort(key=lambda e: (e['expiry'], e['code']))
    result = {'date': date, 'published': _published(path), 'expiries': expiries}
    with _lock:
        _tables[date] = (stamp, result)
    return result


def download_delta() -> dict:
    '''立即下載今天的 Delta 值 (與排程相同：run.py -TASK crawl_option_delta)'''
    command = [sys.executable, str(PROJECT / 'run.py'), '-TASK', 'crawl_option_delta']
    try:
        subprocess.run(command, cwd=str(PROJECT), capture_output=True, timeout=120,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.TimeoutExpired:
        raise ValueError('下載逾時，請稍後再試')
    return delta_dates()


def _account(account: str) -> str:
    account = str(account or '').strip()
    if not ACCOUNT_RE.match(account):
        raise ValueError('請先選擇交易帳號')
    return account


def _cache_file(account: str) -> Path:
    '''最後一次查詢結果的暫存 (只有庫存與報價，不含金鑰)：runtime/gui/payoff/<帳號>.json'''
    return PROJECT / 'runtime' / 'gui' / 'payoff' / f'{account}.json'


def last_positions(account: str) -> dict:
    '''最後一次查詢結果：先看記憶體，再讀 runtime 暫存；只有手動按「重新查詢」才會再登入 API'''
    account = _account(account)
    if account not in _last:
        try:
            _last[account] = json.loads(_cache_file(account).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {'none': True}
    return _last[account]


def query_positions(account: str) -> dict:
    '''登入 API 查庫存 (另開程序)；同時間只跑一個查詢'''
    account = _account(account)
    if not _query_lock.acquire(blocking=False):
        raise ValueError('另一個查詢還在進行中，請稍候')
    try:
        command = [sys.executable, '-m', 'gui.workbench.payoff_query', account]
        # 獨立的 Shioaji 家目錄 (token pool、合約快取)：與交易程式的 ~/.shioaji 完全分開，
        # 查詢程序登出只作廢自己的 token；事件記在 logs/shioaji.log (與交易程式同一份，可對照 pid)
        # 路徑不能含非 ASCII 字元 (專案在「文件」底下時 Shioaji 寫不進合約快取)，所以放在使用者目錄
        home = Path.home() / '.shioaji_gui'
        home.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1',
               'SJ_HOME_PATH': str(home), 'SJ_CONTRACTS_PATH': str(home),
               'SJ_LOG_PATH': str(PROJECT / 'logs' / 'shioaji.log')}
        started = time.time()
        try:
            done = subprocess.run(command, cwd=str(PROJECT), capture_output=True, timeout=180, env=env,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired:
            raise ValueError('查詢逾時 (180 秒)：API 登入或下載合約太久，請稍後再試')
        output = done.stdout.decode('utf-8', errors='replace')
        line = next((x for x in reversed(output.splitlines()) if x.startswith(MARK)), None)
        if line is None:
            tail = done.stderr.decode('utf-8', errors='replace').strip().splitlines()[-3:]
            raise ValueError('查詢失敗：' + (' / '.join(tail) or f'程序結束碼 {done.returncode}'))
        result = json.loads(line[len(MARK):])
        if not result.get('ok'):
            raise ValueError('查詢失敗：' + str(result.get('error') or '未知錯誤'))
        result.pop('ok', None)
        result.update(account=account, queried_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                      seconds=round(time.time() - started, 1))
        _last[account] = result
        try:
            path = _cache_file(account)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, path)
        except OSError:
            pass
        return result
    finally:
        _query_lock.release()
