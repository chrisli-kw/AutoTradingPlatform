'''把盤中資料寫成 runtime 檔案，給 gui 網站的盤中監控讀取

只整理交易程式已經持有的資料，不呼叫任何券商 API：
- account.json：啟動時已查過的帳戶餘額與保證金；每 10 分鐘的連線檢查順便更新的餘額
- kbars.json：目前交易時段的 1 分 K (啟動時抓的歷史 K 棒 + 盤中由 tick 組成的 K 棒) 與昨收，1 分 K 表換新時才寫
- kfeatures.json：策略在 1/5/15/60 分 K 表上算好的特徵欄位 (數值欄)，給網頁疊圖；與 kbars.json 同時寫
- kbars_history.json、kfeatures_history.pkl：本時段開盤前 (最多 HISTORY_DAYS 天) 的 1 分 K 與各週期特徵，每個時段寫一次
- events_<交易日>.jsonl：送出的委託與成交回報 (成交回報是券商主動推送)
- status.json 的額外欄位：最新報價、持倉、策略狀態、FILTER_OUT 清單、連線健康
所有寫入都包在 try 裡，失敗只記 log，不影響交易。
'''
import os
import math
import time
import logging
import calendar
from datetime import datetime, date, timedelta

import numpy as np
import pandas as pd

from . import runtime
from .objects.data import TradeData
from ..config import TODAY_STR, StrategyList

HISTORY_DAYS = 35   # 即時 K 線圖可往回看的天數 (程式啟動前)
FEATURE_FREQS = ('1T', '5T', '15T', '60T')   # 網頁 K 線圖的週期；特徵取各自週期的 K 棒表

MARGIN_FIELDS = (
    'equity', 'equity_amount', 'available_margin', 'initial_margin', 'maintenance_margin',
    'risk_indicator', 'today_balance', 'yesterday_balance', 'deposit_withdraw', 'fee', 'tax',
    'future_open_position', 'future_settle_profitloss', 'margin_call',
)
STRATEGY_FIELDS = ('stop_profit_price', 'stop_loss_price', 'open_price', 'avg_cost', 'record_high')


def jsonable(value):
    '''轉成瀏覽器 JSON.parse 讀得到的值：NaN/inf → None、numpy → 內建型別、時間 → 字串'''
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.strftime('%Y-%m-%d %H:%M:%S') if isinstance(value, (pd.Timestamp, datetime)) else value.isoformat()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def session_window(now=None):
    '''目前 (或最近一個) 交易時段的開收盤時間：日盤 08:45–13:45，夜盤 15:00–次日 05:00'''
    now = now or datetime.now()
    if now.hour >= 15 or now.hour < 5:
        start = (now if now.hour >= 15 else now - timedelta(days=1)).replace(hour=15, minute=0, second=0, microsecond=0)
        return start, start + timedelta(hours=14)
    start = now.replace(hour=8, minute=45, second=0, microsecond=0)
    return start, start.replace(hour=13, minute=45)


def clock_seconds(value) -> int:
    '''台北時間的時鐘值當作 UTC 秒數，圖表上直接顯示當地時間'''
    return calendar.timegm(pd.Timestamp(value).timetuple())


def feature_columns(frame) -> list:
    '''K 棒表上 OHLCV 以外的數值欄 (策略 featureFuncs 算出的特徵)'''
    skip = set(TradeData.KBars.kbar_columns)
    return sorted(str(col) for col in frame.columns
                  if col not in skip and pd.api.types.is_numeric_dtype(frame[col]) and not pd.api.types.is_bool_dtype(frame[col]))


def compact(series) -> list:
    '''有效位數 6 位以內、NaN/inf → None，縮小檔案'''
    out = []
    for value in pd.to_numeric(series, errors='coerce').astype(float):
        out.append(float(f'{value:.6g}') if math.isfinite(value) else None)
    return out


class LivePublisher:
    def __init__(self, account_name: str):
        self.account = account_name
        self._kbar_frames = None
        self._history_key = None
        self._account = {}

    # ------------------------------------------------------------------ 帳戶
    def publish_account(self, balance=None, margin=None, usage=None, simulate=False):
        try:
            data = {
                'queried_at': runtime.now_text(),
                'simulate': bool(simulate),
                'balance': balance,
                'balance_at': runtime.now_text(),
                'usage_mb': usage,
                'margin': {key: getattr(margin, key, None) for key in MARGIN_FIELDS} if margin is not None else {},
            }
            self._account = jsonable(data)
            runtime.write_live(self.account, 'account', self._account)
        except Exception:
            logging.exception('[LivePublish] account 寫入失敗')

    def update_balance(self, balance):
        '''定期連線檢查已經查到的餘額，順便更新'''
        if balance in (None, -1) or not self._account:
            return
        try:
            self._account.update(balance=jsonable(balance), balance_at=runtime.now_text())
            runtime.write_live(self.account, 'account', self._account)
        except Exception:
            logging.exception('[LivePublish] balance 寫入失敗')

    # ------------------------------------------------------------------ K 棒
    def publish_kbars(self, force=False):
        frame = TradeData.KBars.Freq.get('1T')
        # 任一週期的 K 棒表換新 (1 分 K 每分鐘、5/15/60 分 K 收棒時) 就重寫
        frames = tuple(id(TradeData.KBars.Freq.get(freq)) for freq in FEATURE_FREQS)
        if frame is None or (frames == self._kbar_frames and not force):
            return
        self._kbar_frames = frames
        try:
            df = frame[TradeData.KBars.kbar_columns].dropna(subset=['Time', 'Close']).copy()
            df['Time'] = pd.to_datetime(df.Time)
            start, end = session_window()
            bars, prev_close, history = {}, {}, {}
            # 本時段開盤前的 K 棒 (最多 HISTORY_DAYS 天)：開盤前的資料不會再變，每個時段只寫一次 kbars_history
            write_history = self._history_key != start
            for name, group in df.groupby('name'):
                group = group.sort_values('Time')
                before = group[group.Time < pd.Timestamp(start)]
                if write_history:
                    older = before[before.Time >= pd.Timestamp(start) - pd.Timedelta(days=HISTORY_DAYS)]
                    older_seconds = (older.Time - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
                    history[str(name)] = [
                        [int(t), *(jsonable(v) for v in row)]
                        for t, row in zip(older_seconds, older[['Open', 'High', 'Low', 'Close', 'Volume']].itertuples(index=False))
                    ]
                if not before.empty:
                    prev_close[str(name)] = jsonable(before.Close.iloc[-1])  # 本時段開盤前最後一根的收盤 (昨收)
                group = group[(group.Time >= pd.Timestamp(start)) & (group.Time <= pd.Timestamp(end))]
                seconds = (group.Time - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
                bars[str(name)] = [
                    [int(t), *(jsonable(v) for v in row)]
                    for t, row in zip(seconds, group[['Open', 'High', 'Low', 'Close', 'Volume']].itertuples(index=False))
                ]
            runtime.write_live(self.account, 'kbars', {
                'updated_at': runtime.now_text(), 'day': TODAY_STR, 'bars': bars, 'prev_close': prev_close,
                'session': {'open': clock_seconds(start), 'close': clock_seconds(end)},
            })
            freqs, feature_history = self._features(start, end, write_history)
            one = freqs.pop('1T', {'columns': [], 'data': {}})
            # 1 分 K 放在最上層 (舊格式)，其他週期放在 freqs
            runtime.write_live(self.account, 'kfeatures', {
                'updated_at': runtime.now_text(), 'columns': one['columns'], 'data': one['data'], 'freqs': freqs})
            if write_history:
                self._write_pickle('kfeatures_history.pkl', feature_history)
                runtime.write_live(self.account, 'kbars_history', {
                    'updated_at': runtime.now_text(), 'session_open': clock_seconds(start), 'days': HISTORY_DAYS, 'bars': history})
                self._history_key = start
        except Exception:
            logging.exception('[LivePublish] kbars 寫入失敗')

    @staticmethod
    def _features(start, end, with_history):
        '''各週期 K 棒表上的特徵：本時段的值 (JSON) 與開盤前 HISTORY_DAYS 天的值 (DataFrame)'''
        freqs, history = {}, {}
        begin, start, end = pd.Timestamp(start) - pd.Timedelta(days=HISTORY_DAYS), pd.Timestamp(start), pd.Timestamp(end)
        for freq in FEATURE_FREQS:
            table = TradeData.KBars.Freq.get(freq)
            if table is None or not len(table) or 'Time' not in table.columns:
                continue
            columns = feature_columns(table)
            if not columns:
                continue
            time_ = pd.to_datetime(table.Time, errors='coerce')
            seconds = (time_ - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
            today = (time_ >= start) & (time_ <= end)
            data = {}
            for name, index in table[today].groupby('name').groups.items():
                values = table.loc[index, columns]
                data[str(name)] = {'t': [int(t) for t in seconds[index]],
                                   'v': {col: compact(values[col]) for col in columns}}
            freqs[freq] = {'columns': columns, 'data': data}
            if with_history:
                older = (time_ >= begin) & (time_ < start)
                frame = table.loc[older, columns].apply(pd.to_numeric, errors='coerce').astype('float32')
                frame.insert(0, 't', seconds[older].astype('int64'))
                frame.insert(0, 'name', table.loc[older, 'name'].astype(str))
                history[freq] = frame.reset_index(drop=True)
        return freqs, history

    def _write_pickle(self, filename, data):
        '''原子寫入 (先寫暫存檔再改名)，網站讀到的一定是完整檔案'''
        path = runtime._account_dir(self.account) / filename
        tmp = path.with_name(f'.{filename}.{os.getpid()}.tmp')
        try:
            pd.to_pickle(data, tmp)
            tmp.replace(path)
        except Exception:
            logging.exception(f'[LivePublish] {filename} 寫入失敗')
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ 委託 / 成交
    def record_order(self, order, quote_price=None, simulated=False):
        try:
            record = {
                'kind': 'order', 'time': runtime.now_text(),
                'target': getattr(order, 'target', ''), 'action': getattr(order, 'action', ''),
                'quantity': getattr(order, 'quantity', 0), 'octype': getattr(order, 'octype', ''),
                'action_type': getattr(order, 'action_type', ''), 'reason': getattr(order, 'reason', ''),
                'strategy': TradeData.Securities.Strategy.get(getattr(order, 'target', ''), ''),
                'price': quote_price,
            }
            runtime.append_event(self.account, TODAY_STR, jsonable(record))
            if simulated:
                # 模擬帳戶沒有成交回報：以送單當下的報價記成交 (此時監控部位尚未更新)
                self.record_deal(record['target'], record['action'], quote_price, record['quantity'],
                                 simulated=True, position=self.position_of(record['target']))
        except Exception:
            logging.exception('[LivePublish] order 記錄失敗')

    @staticmethod
    def multiplier_of(target) -> float:
        conf = StrategyList.Config.get(TradeData.Securities.Strategy.get(target, ''))
        return float(getattr(conf, 'multipler', 1) or 1)

    @staticmethod
    def position_of(target):
        '''成交回報更新監控部位前的部位，用來推算這筆成交的已實現損益'''
        record = TradeData.Securities.Monitor.get(target)
        if not isinstance(record, dict):
            return None
        return {k: record.get(k) for k in ('action', 'quantity', 'cost_price')}

    def _realized(self, target, action, price, quantity, position):
        '''平倉成交的已實現損益 (不含手續費與稅)；組合單或資料不足時回傳 None'''
        try:
            held_action, held, cost = position['action'], float(position['quantity'] or 0), float(position['cost_price'] or 0)
            if not held or not cost or not action or str(action) == str(held_action):
                return None
            sign = 1 if str(held_action) == 'Buy' else -1
            return (float(price) - cost) * min(float(quantity or 0), held) * self.multiplier_of(target) * sign
        except (TypeError, ValueError, KeyError):
            return None

    def record_deal(self, target, action, price, quantity, ts=None, simulated=False, position=None):
        try:
            when = datetime.fromtimestamp(ts) if isinstance(ts, (int, float)) and ts > 1e9 else datetime.now()
            if when.year < 2000:
                when = datetime.now()
            action = getattr(action, 'value', action)
            runtime.append_event(self.account, TODAY_STR, jsonable({
                'kind': 'deal', 'time': when.strftime('%Y-%m-%d %H:%M:%S'), 'target': target, 'action': action,
                'price': price, 'quantity': quantity, 'simulated': simulated,
                'strategy': TradeData.Securities.Strategy.get(target, ''),
                'realized': self._realized(target, action, price, quantity, position) if position else None,
            }))
        except Exception:
            logging.exception('[LivePublish] deal 記錄失敗')

    # ------------------------------------------------------------------ 狀態
    @staticmethod
    def _quotes():
        quotes = {}
        for target, tick in list(TradeData.Quotes.NowTargets.items()):
            bar = TradeData.Quotes.AllTargets.get(target) or {}
            price, change = tick.get('price'), tick.get('price_chg')
            quotes[target] = {
                'price': price, 'time': tick.get('datetime'),
                # 券商報價的漲跌以參考價 (昨收) 計算
                'price_chg': change, 'pct_chg': tick.get('pct_chg'),
                'reference': (price - change) if price is not None and change is not None else None,
                'bar': {k: bar.get(k) for k in ('Open', 'High', 'Low', 'Close', 'Volume')},
            }
        for target, tick in list(getattr(TradeData.Quotes, 'NowIndex', {}).items()):
            quotes[target] = {'price': tick.get('Close'), 'time': tick.get('Time'), 'bar': {}}
        return quotes

    @classmethod
    def _positions(cls):
        '''監控中的部位；未實現損益以最新報價推算 (不含手續費與稅)'''
        positions = {}
        for target, info in list(TradeData.Securities.Monitor.items()):
            records = info if isinstance(info, list) else [info] if isinstance(info, dict) else []
            rows = []
            for r in records:
                if not isinstance(r, dict):
                    continue
                code = r.get('code') or target
                row = {k: r.get(k) for k in ('code', 'action', 'quantity', 'cost_price', 'strategy', 'market', 'timestamp')}
                row['code'] = code
                price = (TradeData.Quotes.NowTargets.get(code) or {}).get('price')
                try:
                    sign = 1 if str(r.get('action')) == 'Buy' else -1
                    row['multiplier'] = cls.multiplier_of(code)
                    row['unrealized'] = ((float(price) - float(r.get('cost_price') or 0)) * float(r.get('quantity') or 0)
                                         * row['multiplier'] * sign) if price and r.get('cost_price') else None
                except (TypeError, ValueError):
                    row['unrealized'] = None
                rows.append(row)
            positions[target] = rows
        return positions

    @staticmethod
    def _strategies(reloader):
        loaded = getattr(reloader, 'loaded', {}) if reloader else {}
        result = {}
        for name, conf in list(StrategyList.Config.items()):
            entries = getattr(getattr(conf, 'positions', None), 'entries', None) or []
            result[name] = {
                'mode': getattr(conf, 'mode', ''), 'market': getattr(conf, 'market', ''),
                'targets': list(getattr(conf, 'Targets', []) or []),
                'max_qty': getattr(conf, 'max_qty', None),
                'multiplier': getattr(conf, 'multipler', None),
                'entry_quantity': sum((e.get('quantity') or 0) for e in entries if isinstance(e, dict)),
                'digest': (loaded.get(name) or '')[:12],
                **{key: getattr(conf, key, None) for key in STRATEGY_FIELDS},
            }
        return result

    def status_extra(self, executor) -> dict:
        try:
            reloader = getattr(executor, 'reloader', None)
            conn = getattr(executor, 'conn', None)
            last_tick = getattr(conn, 'last_tick', 0) or 0
            clock = getattr(conn, '_clock', time.monotonic)
            day, _, restarts = os.environ.get('TRADER_AUTO_RESTART', '').partition(':')
            pending = getattr(getattr(getattr(executor, 'notifier', None), 'send', None), '_pending', {}) or {}
            return jsonable({
                'trading_day': TODAY_STR,
                'quotes': self._quotes(),
                'positions': self._positions(),
                'strategy_info': self._strategies(reloader),
                'target_strategy': dict(TradeData.Securities.Strategy),
                'filter_outs': executor._get_filter_out(),
                'health': {
                    'last_tick_age': round(clock() - last_tick, 1) if last_tick else None,
                    'ready': conn.is_ready() if conn else None,
                    'auto_restarts_today': int(restarts) if day == datetime.now().strftime('%Y%m%d') and restarts.isdigit() else 0,
                    'telegram_pending': len(pending),
                },
                'hot_reload': reloader.summary() if reloader else {'enabled': False},
            })
        except Exception:
            logging.exception('[LivePublish] status 整理失敗')
            return {}
