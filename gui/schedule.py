'''使用者專區 → 排程：爬蟲類 tasker 的排程設定 (試用版)

設定存在 lib/tasker_config.json (lib/ 不進 git)，格式：
    {"delta_table": {"enable": true, "schedule": ["08:40", "16:45"], "repeat": "weekdays"}, ...}
repeat：daily 每天、weekdays 週一～五、weekly 自訂星期 (另給 "days": ["Mon", "Wed", ...])。

儲存時把設定套用到 Windows 工作排程器的對應工作 (觸發時間與啟用／停用)，實際執行仍由工作排程器負責；
第一次讀取時若 JSON 沒有該任務，就以工作排程器目前的設定建立。
'''
import json
import os
import re
import subprocess
import threading
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT / 'lib' / 'tasker_config.json'

# 試用的三個爬蟲排程：設定鍵 → 顯示名稱、Windows 工作名稱、執行內容
TASKS = {
    'delta_table': {'label': 'Delta Table', 'windows_task': 'AutoTradingPlatform Delta Table',
                    'command': 'python run.py -TASK delta_table'},
    'update_and_select_stock': {'label': 'Tasker（update_and_select_stock）', 'windows_task': 'AutoTradingPlatform Tasker',
                                'command': 'python run.py -TASK update_and_select_stock'},
    'crawl_option_liquidity': {'label': 'Option Liquidity', 'windows_task': 'AutoTradingPlatform Option Liquidity',
                               'command': 'python run.py -TASK crawl_option_liquidity'},
}
REPEATS = ('daily', 'weekdays', 'weekly')
DAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
DAY_NAMES = {'Mon': 'Monday', 'Tue': 'Tuesday', 'Wed': 'Wednesday', 'Thu': 'Thursday', 'Fri': 'Friday',
             'Sat': 'Saturday', 'Sun': 'Sunday'}
DAY_BITS = {'Sun': 1, 'Mon': 2, 'Tue': 4, 'Wed': 8, 'Thu': 16, 'Fri': 32, 'Sat': 64}  # 工作排程器的 DaysOfWeek
WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri')
TIME_RE = re.compile(r'^([01]\d|2[0-3]):[0-5]\d$')
# 工作排程器「上次執行結果」：run.py 的結束碼與常見的排程器狀態碼
RESULTS = {0: '成功', 1: '失敗', 2: '沒有這個任務', 75: '要求重新啟動', 267008: '就緒', 267009: '執行中',
           267011: '尚未執行過', 267014: '被使用者終止', 2147750687: '已在執行中，略過這次'}

_lock = threading.Lock()


# ---------------------------------------------------------------- 工作排程器 (PowerShell)
def _powershell(script: str, env: dict | None = None, timeout: int = 30) -> str:
    '''執行 PowerShell；名稱與參數一律由環境變數傳入，不拼進指令字串'''
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    done = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command',
                           '[Console]::OutputEncoding=[Text.Encoding]::UTF8;' + script],
                          capture_output=True, timeout=timeout, env={**os.environ, **(env or {})}, creationflags=flags)
    out, err = done.stdout.decode('utf-8', 'replace').strip(), done.stderr.decode('utf-8', 'replace').strip()
    if done.returncode != 0:
        raise RuntimeError(err.splitlines()[0] if err else f'PowerShell 結束代碼 {done.returncode}')
    return out


STATUS_SCRIPT = r'''
$names = $env:TS_NAMES | ConvertFrom-Json
$out = foreach ($n in $names) {
  $t = Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue
  if (-not $t) { [pscustomobject]@{name=$n; found=$false}; continue }
  $i = Get-ScheduledTaskInfo -TaskName $n
  $tr = foreach ($x in $t.Triggers) { [pscustomobject]@{
      kind=($x.CimClass.CimClassName -replace 'MSFT_Task',''); start=$x.StartBoundary; days=$x.DaysOfWeek;
      interval=$x.DaysInterval; weeks=$x.WeeksInterval; enabled=$x.Enabled } }
  [pscustomobject]@{name=$n; found=$true; state=[string]$t.State;
    last_run=$(if ($i.LastRunTime -and $i.LastRunTime.Year -gt 2000) { $i.LastRunTime.ToString('yyyy-MM-dd HH:mm:ss') } else { $null });
    last_result=$i.LastTaskResult;
    next_run=$(if ($i.NextRunTime) { $i.NextRunTime.ToString('yyyy-MM-dd HH:mm:ss') } else { $null });
    catch_up=$t.Settings.StartWhenAvailable; triggers=@($tr) }
}
ConvertTo-Json -InputObject @($out) -Depth 5 -Compress
'''

APPLY_SCRIPT = r'''
$c = $env:TS_CONFIG | ConvertFrom-Json
$triggers = foreach ($at in $c.schedule) {
  if ($c.repeat -eq 'daily') { New-ScheduledTaskTrigger -Daily -At $at }
  else { New-ScheduledTaskTrigger -Weekly -WeeksInterval 1 -DaysOfWeek $c.days -At $at }
}
Set-ScheduledTask -TaskName $env:TS_NAME -Trigger @($triggers) -ErrorAction Stop | Out-Null
if ($c.enable) { Enable-ScheduledTask -TaskName $env:TS_NAME -ErrorAction Stop | Out-Null }
else { Disable-ScheduledTask -TaskName $env:TS_NAME -ErrorAction Stop | Out-Null }
'''


def windows_status(names) -> dict:
    raw = _powershell(STATUS_SCRIPT, {'TS_NAMES': json.dumps(list(names))})
    rows = json.loads(raw or '[]')
    return {row['name']: row for row in (rows if isinstance(rows, list) else [rows])}


def windows_apply(name: str, config: dict):
    days = [DAY_NAMES[d] for d in _days(config)]
    payload = {'schedule': config['schedule'], 'repeat': config['repeat'], 'days': days, 'enable': bool(config['enable'])}
    _powershell(APPLY_SCRIPT, {'TS_NAME': name, 'TS_CONFIG': json.dumps(payload)})


def windows_run(name: str):
    _powershell('Start-ScheduledTask -TaskName $env:TS_NAME -ErrorAction Stop', {'TS_NAME': name})


# ---------------------------------------------------------------- 設定檔
def _days(config: dict) -> list:
    if config['repeat'] == 'weekdays':
        return list(WEEKDAYS)
    if config['repeat'] == 'daily':
        return list(DAYS)
    return [d for d in DAYS if d in config.get('days', [])]


def _bool(value) -> bool:
    return value.strip().lower() in ('true', '1', 'yes', 'on') if isinstance(value, str) else bool(value)


def normalize(raw: dict) -> dict:
    '''驗證並整理一個任務的設定；格式錯誤時 ValueError'''
    if not isinstance(raw, dict):
        raise ValueError('設定格式錯誤')
    times = raw.get('schedule', [])
    if isinstance(times, str):
        times = [t for t in re.split(r'[,，\s]+', times) if t]
    times = [str(t).strip() for t in times]
    times = [f'0{t}' if re.match(r'^\d:\d\d$', t) else t for t in times]
    bad = [t for t in times if not TIME_RE.match(t)]
    if bad:
        raise ValueError(f'時間格式需為 HH:MM：{", ".join(bad)}')
    times = sorted(set(times))
    if not times:
        raise ValueError('至少要有一個排程時間')
    repeat = str(raw.get('repeat', 'weekdays')).strip().lower()
    if repeat not in REPEATS:
        raise ValueError('repeat 需為 daily、weekdays 或 weekly')
    config = {'enable': _bool(raw.get('enable', True)), 'schedule': times, 'repeat': repeat}
    if repeat == 'weekly':
        days = [d for d in DAYS if d in (raw.get('days') or [])]
        if not days:
            raise ValueError('自訂星期至少要選一天')
        config['days'] = days
    return config


def from_windows(status: dict) -> dict | None:
    '''以工作排程器目前的觸發條件建立設定 (只取每日／每週的時間觸發)'''
    if not status or not status.get('found'):
        return None
    times, masks, daily = set(), set(), False
    for trig in status.get('triggers') or []:
        if trig.get('kind') not in ('DailyTrigger', 'WeeklyTrigger') or not trig.get('start'):
            continue
        match = re.search(r'T(\d\d:\d\d)', str(trig['start']))
        if not match:
            continue
        times.add(match.group(1))
        if trig['kind'] == 'DailyTrigger':
            daily = True
        else:
            masks.add(int(trig.get('days') or 0))
    if not times:
        return None
    mask = 127 if daily else (masks.pop() if len(masks) == 1 else 62)
    days = [d for d in DAYS if mask & DAY_BITS[d]]
    repeat = 'daily' if mask == 127 else 'weekdays' if mask == 62 else 'weekly'
    config = {'enable': status.get('state') != 'Disabled', 'schedule': sorted(times), 'repeat': repeat}
    if repeat == 'weekly':
        config['days'] = days
    return config


def load() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data: dict):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=4) + '\n', encoding='utf-8')
    os.replace(tmp, CONFIG_PATH)


def _in_sync(config: dict, status: dict) -> bool:
    current = from_windows(status)
    return bool(current) and current == config


def overview(with_status: bool = True) -> dict:
    '''排程頁：每個任務的設定、工作排程器狀態，以及兩者是否一致

    with_status=False 只讀 JSON (瞬間完成)，讓頁面先顯示設定；工作排程器狀態 (PowerShell 約 1~2 秒) 再另外讀。
    JSON 還缺任務時仍會讀工作排程器，以便建立初始設定。'''
    error = None
    if not with_status and all(key in load() for key in TASKS):
        statuses = None
    else:
        try:
            statuses = windows_status([t['windows_task'] for t in TASKS.values()])
        except Exception as exc:  # PowerShell 不可用、逾時
            statuses, error = {}, f'無法讀取工作排程器：{exc}'
    pending = statuses is None
    statuses = statuses or {}
    with _lock:
        data, changed = load(), False
        for key, task in TASKS.items():
            if key in data:
                continue
            initial = from_windows(statuses.get(task['windows_task']))
            if initial:
                data[key], changed = initial, True
        if changed:
            save(data)
    items = []
    for key, task in TASKS.items():
        status = statuses.get(task['windows_task'])
        try:
            config = normalize(data[key]) if key in data else None
            invalid = None
        except ValueError as exc:
            config, invalid = None, f'tasker_config.json 的 {key} 格式錯誤：{exc}'
        result = status.get('last_result') if status else None
        items.append({
            'key': key, 'label': task['label'], 'windows_task': task['windows_task'], 'command': task['command'],
            'config': config, 'invalid': invalid,
            'status': None if not status else {
                'found': status.get('found', False), 'state': status.get('state'), 'last_run': status.get('last_run'),
                'last_result': result, 'last_result_text': RESULTS.get(result, f'0x{result:X}' if isinstance(result, int) else None),
                'next_run': status.get('next_run'), 'catch_up': status.get('catch_up'),
                'windows_config': from_windows(status)},
            'in_sync': bool(config and status and _in_sync(config, status)),
        })
    return {'path': str(CONFIG_PATH), 'items': items, 'error': error, 'status_pending': pending}


def update(key: str, raw: dict) -> dict:
    '''儲存設定到 JSON，並套用到工作排程器'''
    if key not in TASKS:
        raise KeyError(key)
    config = normalize(raw)
    with _lock:
        data = load()
        data[key] = config
        save(data)
    try:
        windows_apply(TASKS[key]['windows_task'], config)
        applied = None
    except Exception as exc:
        applied = f'已儲存設定，但套用到工作排程器失敗：{exc}'
    return {'config': config, 'error': applied}


def run_now(key: str):
    if key not in TASKS:
        raise KeyError(key)
    windows_run(TASKS[key]['windows_task'])
