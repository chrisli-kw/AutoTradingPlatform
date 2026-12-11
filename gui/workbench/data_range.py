'''短線／長線回測資料 (data_short／data_long) 的起訖日期

與回測引擎 (trader/performance/backtest.py) 載入資料的方式相同：
  data_long  = {data_path}/train_data_{freq}.pkl，整份使用
  data_short = {data_path}/valid_data_{freq}.pkl，再依「回測初始化設定」的起始／結束日期截取
data_path 空白時為 {DATA_PATH}/train；週期優先用 1T (網站無法得知策略設定的週期，各週期資料的期間相同)。
資料檔動輒上百 MB：讀過一次就依檔案修改時間與大小快取，檔案沒變不重讀。
'''
import threading
from datetime import date
from pathlib import Path

import pandas as pd

from .payoff import _data_path

_lock = threading.Lock()
_cache: dict[str, tuple] = {}
FILES = {'short': 'valid_data', 'long': 'train_data'}


def _engine_settings():
    import engine_runtime
    try:
        return engine_runtime.load_settings()
    except (OSError, ValueError, TypeError):
        return dict(start_date=None, end_date='today', data_path=None)


def _dataset(folder: Path, mode: str):
    prefix = FILES[mode]
    preferred = folder / f'{prefix}_1T.pkl'
    if preferred.exists():
        return preferred
    found = sorted(folder.glob(f'{prefix}_*.pkl'))
    return found[0] if found else None


def _span(path: Path):
    '''資料檔 Time 欄的最早、最晚時間 (依修改時間與大小快取)'''
    stat = path.stat()
    key = (stat.st_mtime_ns, stat.st_size)
    with _lock:
        hit = _cache.get(str(path))
        if hit and hit[0] == key:
            return hit[1]
        frame = pd.read_pickle(path)
        times = pd.to_datetime(frame['Time'] if 'Time' in frame else frame.index)
        span = (times.min(), times.max()) if len(times) else (None, None)
        del frame
        _cache[str(path)] = (key, span)
        return span


def _day(value):
    if not value:
        return None
    return pd.Timestamp(date.today()) if value == 'today' else pd.Timestamp(value)


def data_range(mode: str):
    settings = _engine_settings()
    folder = Path(settings.get('data_path') or _data_path() / 'train')
    path = _dataset(folder, mode)
    if path is None:
        return {'start': None, 'end': None, 'message': f'找不到 {FILES[mode]} 資料檔'}
    start, end = _span(path)
    if start is None:
        return {'start': None, 'end': None, 'message': f'{path.name} 沒有資料'}
    if mode == 'short':
        # 與回測引擎 _filter_data_short 相同：只有 data_short 依起訖日期截取
        lo, hi = _day(settings.get('start_date')), _day(settings.get('end_date'))
        if lo is not None:
            start = max(start, lo)
        if hi is not None:
            end = min(end, hi + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))
        if start > end:
            return {'start': None, 'end': None, 'message': '起訖日期範圍內沒有資料'}
    return {'start': start.strftime('%Y-%m-%d'), 'end': end.strftime('%Y-%m-%d'), 'file': path.name}
