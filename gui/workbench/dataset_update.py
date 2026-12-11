'''②「資料操作 → 更新回測資料集」：在背景執行 python run.py -TASK update_dataset

與 test2.py 的 runUpdateDataset(scales=['1T', '5T', '15T']) 相同 (trader/scripts/TaskList.py)：
把 data/train/{train,valid}_data_{1T,5T,15T}.pkl 補到今天。執行紀錄即時收集給網頁顯示，
同時照常寫入 logs/update_dataset.log。同一時間只允許一個更新。
run.py 結束時一律 os._exit(0)，失敗與否改看紀錄中的例外訊息。
'''
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
MAX_LINES = 3000
COMMAND = ['-u', 'run.py', '-TASK', 'update_dataset']  # 以目前的 python 執行
ERROR_MARKS = ('Traceback (most recent call last)', 'Catch an exception', '|ERROR:', '|CRITICAL:')

_lock = threading.Lock()
_state = {'running': False, 'lines': deque(maxlen=MAX_LINES), 'started': None, 'finished': None,
          'error': None, 'process': None}


def _reader(process):
    lines = _state['lines']
    try:
        for raw in iter(process.stdout.readline, b''):
            text = raw.decode('utf-8', errors='replace').rstrip('\r\n')
            with _lock:
                lines.append(text)
    finally:
        code = process.wait()
        with _lock:
            failed = code != 0 or any(mark in line for line in lines for mark in ERROR_MARKS)
            _state.update(running=False, finished=time.time(), process=None,
                          error=(f'結束代碼 {code}' if code else '執行時發生錯誤，詳見紀錄') if failed else None)
            lines.append('—' * 40)
            lines.append('更新失敗。' if failed else
                         '更新完成。回測資料已改變：請在「資料操作」按「重新初始化並回測」載入新資料。')


def start():
    with _lock:
        if _state['running']:
            raise ValueError('回測資料集正在更新中，請等目前這次完成')
        env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}
        command = [sys.executable, *COMMAND]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        process = subprocess.Popen(command, cwd=str(PROJECT), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
        _state['lines'].clear()
        _state['lines'].append(f'$ python run.py -TASK update_dataset  (更新 1T、5T、15T 的 train／valid 資料)')
        _state.update(running=True, started=time.time(), finished=None, error=None, process=process)
    threading.Thread(target=_reader, args=(process,), daemon=True, name='dataset-update').start()
    return status()


def status():
    with _lock:
        started, finished = _state['started'], _state['finished']
        end = finished or time.time()
        return {'running': _state['running'], 'log': '\n'.join(_state['lines']), 'error': _state['error'],
                'started': started, 'finished': finished,
                'elapsed': round(end - started, 1) if started else None}
