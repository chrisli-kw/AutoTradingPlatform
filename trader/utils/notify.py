import os
import json
import time
import queue
import atexit
import logging
import weakref
import threading
from datetime import datetime

import requests
import pandas as pd

from ..config import API, NotifyConfig, LOG_LEVEL


class TelegramNotify:
    '''Telegram 推播 (背景佇列發送 + 檔案暫存補送)

    * post() 只把訊息放進佇列就返回，不會因為網路卡住而阻塞交易流程。
    * 背景執行緒負責發送：每次請求都有逾時，失敗會一直重試 (間隔逐步拉長到 60 秒)，
      網路恢復後補送；延遲超過 1 分鐘的訊息會標註原始時間。
    * 尚未送出的訊息同步寫到 logs/telegram_pending/ (每個程序一個檔案)。
      程式在斷網期間結束 (手動關閉、自動重啟、當機) 時訊息不會遺失：
      下次同一帳號的程式啟動時，會把「已結束程序」留下的檔案接手並補送。
    '''

    TIMEOUT = (5, 15)          # (連線, 讀取) 秒
    MAX_QUEUE = 500
    DELAY_MARK_SEC = 60
    INITIAL_BACKOFF_SEC = 5
    MAX_BACKOFF_SEC = 60
    STORE_DIR = './logs/telegram_pending'
    MAX_PENDING_AGE_SEC = 3 * 86400   # 超過 3 天的暫存訊息不再補送
    _instance_seq = 0
    _instances = weakref.WeakSet()

    def __init__(self, token: str, chat_id: str, store_name: str = None, store_dir: str = None):
        self.NotifyURL = 'https://api.telegram.org'
        self._token_ = token
        self._chat_id_ = chat_id
        self._queue = queue.Queue(maxsize=self.MAX_QUEUE)
        self._session = requests.Session()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = None
        self._thread_lock = threading.Lock()

        # 檔案暫存
        self._pending = {}          # seq -> (created, message)
        self._pending_lock = threading.Lock()
        self._seq = 0
        self._store_file = None
        if store_name and token and chat_id:
            TelegramNotify._instance_seq += 1
            self._store_dir = store_dir or self.STORE_DIR
            safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(store_name))
            self._store_prefix = f'{safe}__'
            self._store_file = os.path.join(
                self._store_dir,
                f'{self._store_prefix}{os.getpid()}_{TelegramNotify._instance_seq}.json')
            try:
                self._load_orphans()
            except Exception:
                logging.exception('Telegram Notify 讀取暫存訊息失敗')

        atexit.register(self.flush, 10)
        TelegramNotify._instances.add(self)

    @classmethod
    def flush_all(cls, timeout: float = 30) -> bool:
        '''等待所有 TelegramNotify 送完 (共用 timeout 秒)

        os._exit() 不會執行 atexit，程式結束前必須先呼叫這個，
        否則剛發出的訊息 (例如【停止監控】) 會留到下次啟動才補送。
        '''
        deadline = time.time() + timeout
        ok = True
        for notify in list(cls._instances):
            ok = notify.flush(max(deadline - time.time(), 0.5)) and ok
        return ok

    def post(self, message: str, image_name=None):
        if not self._token_ or not self._chat_id_:
            return
        self._enqueue(datetime.now(), str(message))

    def _enqueue(self, created: datetime, message: str):
        self._ensure_worker()
        # 先寫入暫存再放進佇列，避免背景執行緒先送完、暫存卻殘留
        with self._pending_lock:
            self._seq += 1
            seq = self._seq
            self._pending[seq] = (created, message)
            self._save_pending_locked()
        try:
            self._idle.clear()
            self._queue.put_nowait((seq, created, message))
        except queue.Full:
            logging.error(f'Telegram Notify 佇列已滿，丟棄訊息：{message[:80]}')
            self._done(seq)

    def flush(self, timeout: float = 10) -> bool:
        '''等待佇列送完 (最多 timeout 秒)，回傳是否全部送出；未送出的仍保留在暫存檔'''
        if self._thread is None:
            return True
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.empty() and self._idle.is_set():
                return True
            time.sleep(0.2)
        left = self._queue.qsize()
        if left:
            kept = '，已存檔待下次啟動補送' if self._store_file else ''
            logging.warning(f'Telegram Notify 結束時仍有 {left} 則訊息未送出{kept}')
        return False

    # ---------------- 檔案暫存 ----------------
    def _save_pending_locked(self):
        if not self._store_file:
            return
        try:
            if not self._pending:
                if os.path.exists(self._store_file):
                    os.remove(self._store_file)
                return
            os.makedirs(self._store_dir, exist_ok=True)
            items = [
                {'created': created.isoformat(), 'message': message}
                for _, (created, message) in sorted(self._pending.items())]
            tmp = f'{self._store_file}.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(items, f, ensure_ascii=False)
            os.replace(tmp, self._store_file)
        except Exception as e:
            logging.warning(f'Telegram Notify 暫存訊息寫檔失敗：{e!r}')

    def _done(self, seq: int):
        with self._pending_lock:
            if self._pending.pop(seq, None) is not None:
                self._save_pending_locked()

    @staticmethod
    def _owner_alive(pid: int, file_mtime: float) -> bool:
        '''暫存檔的擁有程序是否仍在執行 (排除 PID 被其他程序重複使用的情況)'''
        if pid == os.getpid():
            return True
        try:
            import psutil
        except ImportError:
            return False
        try:
            proc = psutil.Process(pid)
            # 程序建立時間晚於檔案最後寫入 -> PID 已被其他程序重用
            return proc.create_time() <= file_mtime + 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
            return False

    def _load_orphans(self):
        if not os.path.isdir(self._store_dir):
            return
        items = []
        for name in sorted(os.listdir(self._store_dir)):
            if not (name.startswith(self._store_prefix) and name.endswith('.json')):
                continue
            path = os.path.join(self._store_dir, name)
            if path == self._store_file:
                continue
            try:
                pid = int(name[len(self._store_prefix):-5].split('_')[0])
                if self._owner_alive(pid, os.path.getmtime(path)):
                    continue
                # 原子改名接手，避免兩個 Notification 同時補送同一份
                claimed = f'{self._store_file}.claim{len(items)}_{name}'
                os.replace(path, claimed)
            except (ValueError, OSError):
                continue
            try:
                with open(claimed, encoding='utf-8') as f:
                    for item in json.load(f):
                        items.append((datetime.fromisoformat(item['created']), str(item['message'])))
            except Exception as e:
                logging.warning(f'Telegram Notify 暫存檔 {name} 讀取失敗：{e!r}')
            finally:
                try:
                    os.remove(claimed)
                except OSError:
                    pass

        now = datetime.now()
        items = [i for i in sorted(items, key=lambda x: x[0])
                 if (now - i[0]).total_seconds() <= self.MAX_PENDING_AGE_SEC]
        if items:
            logging.warning(f'Telegram Notify 補送上次程式結束前未送出的 {len(items)} 則訊息')
            for created, message in items:
                self._enqueue(created, message)

    # ---------------- 背景發送 ----------------
    def _ensure_worker(self):
        with self._thread_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._worker, daemon=True, name='TelegramNotify')
                self._thread.start()

    def _format(self, created: datetime, message: str) -> str:
        now = datetime.now()
        if (now - created).total_seconds() < self.DELAY_MARK_SEC:
            return message
        fmt = '%H:%M:%S' if created.date() == now.date() else '%m/%d %H:%M:%S'
        return f'[延遲送出，原始時間 {created.strftime(fmt)}]\n{message}'

    def _worker(self):
        url = f'{self.NotifyURL}/bot{self._token_}/sendMessage'
        while True:
            seq, created, message = self._queue.get()
            backoff = self.INITIAL_BACKOFF_SEC
            failures = 0
            while True:
                text = self._format(created, message)
                try:
                    resp = self._session.post(
                        url, data={'chat_id': self._chat_id_, 'text': text},
                        timeout=self.TIMEOUT)
                    if resp.status_code == 200:
                        if failures:
                            delay = (datetime.now() - created).total_seconds()
                            logging.info(
                                f'Telegram Notify 重試成功 (失敗 {failures} 次，延遲 {int(delay)} 秒)')
                        break
                    if resp.status_code == 429:
                        retry_after = 5
                        try:
                            retry_after = int(resp.json().get(
                                'parameters', {}).get('retry_after', 5))
                        except Exception:
                            pass
                        time.sleep(min(max(retry_after, 1), self.MAX_BACKOFF_SEC))
                        continue
                    if 400 <= resp.status_code < 500:
                        # 訊息內容或設定錯誤 (例如 token / chat_id)，重試也不會成功
                        logging.error(
                            f'Telegram Notify 發送失敗 (HTTP {resp.status_code})，丟棄訊息：{resp.text[:200]}')
                        break
                    raise requests.HTTPError(f'HTTP {resp.status_code}')
                except Exception as e:
                    failures += 1
                    if failures == 1 or failures % 10 == 0:
                        logging.warning(
                            f'Telegram Notify 發送失敗 (第 {failures} 次，{backoff} 秒後重試)：{e}')
                    time.sleep(backoff)
                    backoff = min(backoff * 2, self.MAX_BACKOFF_SEC)

            self._done(seq)
            self._queue.task_done()
            if self._queue.empty():
                self._idle.set()


class LineNotify:
    def __init__(self, token: str):
        self.NotifyURL = "https://notify-api.line.me/api/notify"
        self._token_ = token

    def post(self, message: str, image_name=None):
        '''Line Notify 推播，可傳送文字或圖片訊息'''

        if not self._token_:
            return

        data = {'message': message}
        headers = {"Authorization": f"Bearer {self._token_}"}

        if image_name:
            image = open(image_name, 'rb')
            files = {'imageFile': image}
            requests.post(
                self.NotifyURL,
                headers=headers,
                data=data,
                files=files
            )
        else:
            requests.post(self.NotifyURL, headers=headers, data=data)

    def flush(self, timeout: float = 10) -> bool:
        return True


class Notification:
    def __init__(self, config: NotifyConfig, account: str = 'default'):
        if config.PLATFORM == 'Line':
            self.send = LineNotify(token=config.LINE_TOKEN)
        else:
            if account == 'default':
                self.send = TelegramNotify(
                    token=list(config.TELEGRAM_TOKEN.keys())[0],
                    chat_id=list(config.TELEGRAM_CHAT_ID.keys())[0],
                    store_name='default'
                )
            else:
                self.send = TelegramNotify(
                    token=config.TELEGRAM_TOKEN.get(account, ''),
                    chat_id=config.TELEGRAM_CHAT_ID.get(account, ''),
                    store_name=account
                )

        self.order_cond = {
            'Cash': '現股',
            'MarginTrading': '融資',
            'ShortSelling': '融券'
        }
        self.order_lot = {
            'Common': '張',
            'IntradayOdd': '股'
        }
        self.oc_type = {
            'New': '新倉',
            'Cover': '平倉'
        }

    @staticmethod
    def _fop_contract_info(contract: dict):
        code = contract.get('code', '')
        delivery_month = contract.get('delivery_month', '')
        option_right = contract.get('option_right', 'Future')
        is_option = (
            contract.get('security_type') == 'OPT' or
            option_right not in [None, '', 'Future']
        )

        if is_option:
            option = 'C' if 'Call' in option_right else 'P'
            strike = int(contract.get('strike_price', 0) or 0)
            symbol = f'{code}{delivery_month}{strike}{option}'
            contracts = API.Contracts.Options.get(code)
        else:
            symbol = f'{code}{delivery_month}'
            contracts = API.Contracts.Futures.get(code)

        try:
            name = contracts[symbol].name if contracts else symbol
        except (KeyError, TypeError, AttributeError):
            name = contract.get('full_code') or symbol

        return name, symbol

    def post_tftOrder(self, stat, msg: dict):
        '''發送推播-股票委託'''
        logging.debug(f'[{stat}][{msg}]')
        if LOG_LEVEL != 'DEBUG':
            return

        stock = msg['contract']['code']
        name = API.Contracts.Stocks[stock].name
        order = msg['order']
        account = order['account']['account_id']
        cond = self.order_cond[order['order_cond']]
        lot = self.order_lot[order['order_lot']]

        operation = msg['operation']
        if operation['op_code'] == '00':
            if operation['op_type'] == 'Cancel':
                text = f"\n【刪單成功】{name}-{stock}\n【帳號】{account}\n【{cond}】{order['action']} {order['quantity']}{lot}"
                self.send.post(text)

            elif operation['op_msg'] == '':
                text = f"\n【委託成功】{name}-{stock}\n【帳號】{account}\n【{cond}】{order['action']} {order['quantity']}{lot}"
                self.send.post(text)

        if operation['op_code'] == '88':
            text = f"\n【委託失敗】{name}-{stock}\n【帳號】{account}\n【{operation['op_msg']}】"
            self.send.post(text)

    def post_tftDeal(self, stat, msg: dict):
        '''發送推播-股票成交'''
        logging.debug(f'[{stat}][{msg}]')

        stock = msg['code']
        name = API.Contracts.Stocks[stock].name
        account = msg['account_id']
        cond = self.order_cond[msg['order_cond']]
        lot = self.order_lot[msg['order_lot']]
        price = msg['price']
        text = f"\n【成交】{name}-{stock}\n【帳號】{account}\n【{cond}】{msg['action']} {msg['quantity']}{lot} {price}元"
        self.send.post(text)

    def post_fOrder(self, stat, msg: dict):
        '''發送推播-期貨委託'''
        logging.debug(f'[{stat}][{msg}]')
        if LOG_LEVEL != 'DEBUG':
            return

        name, symbol = self._fop_contract_info(msg['contract'])
        order = msg['order']
        account = order['account']['account_id']
        raw_oc_type = order['oc_type']
        normalized_oc_type = (
            'New' if raw_oc_type in ['NewPosition', 'DayTrade']
            else raw_oc_type
        )
        oc_type = self.oc_type.get(normalized_oc_type, normalized_oc_type)
        quantity = order['quantity']

        operation = msg['operation']
        if operation['op_code'] == '00':
            if operation['op_type'] == 'Cancel':
                text = f"\n【刪單成功】{name}({symbol})\n【帳號】{account}\n【{oc_type}】{order['action']} {quantity}口"
                self.send.post(text)

            elif operation['op_msg'] == '':
                text = f"\n【委託成功】{name}({symbol})\n【帳號】{account}\n【{oc_type}】{order['action']} {quantity}口"
                self.send.post(text)
        else:
            text = f"\n【委託失敗】{name}({symbol})\n【帳號】{account}\n【{operation['op_msg']}】"
            self.send.post(text)

    def post_fDeal(self, stat, msg: dict):
        '''發送推播-期貨成交'''
        logging.debug(f'[{stat}][{msg}]')

        name, symbol = self._fop_contract_info(msg)

        account = msg['account_id']
        price = msg['price']
        quantity = msg['quantity']
        text = f"\n【成交】{name}({symbol})\n【帳號】{account}\n【{msg['action']}】{quantity}口 {price}元"
        self.send.post(text)

    def post_human_deal(
            self,
            name: str,
            oc_type: str,
            quantity: int,
            total_qty: int
    ):
        if oc_type == 'New':
            action = '建倉'
        elif oc_type == 'Cover':
            action = '平倉'
        else:
            action = '下單'

        text = f"【更新部位】手動{action} {quantity} 口\n 最新部位: {name} - {total_qty}"
        logging.info(text.replace('\n', ' | '))
        self.send.post(text)

    def post_put_call_ratio(self, df_pcr: pd.DataFrame):
        '''發送推播-Put/Call Ratio'''

        if df_pcr.shape[0]:
            put_call_ratio = df_pcr.PutCallRatio.values[0]
        else:
            put_call_ratio = '查無資料'

        text = f"\n【本日Put/Call Ratio】 {put_call_ratio}"
        self.send.post(text)

    def post_account_info(self, account_id: str, info: dict):
        '''發送推播-每日帳務'''

        if info:
            text = f'\n帳號: {account_id}'
            for k, i in info.items():
                text += f'\n{k}: {i}'
        else:
            text = '查無資訊'

        text = f"\n【盤後帳務資訊】{text}"
        self.send.post(text)

    def post_stock_selection(self, df: pd.DataFrame):
        '''發送推播-每日選股清單'''

        if df.shape[0]:
            strategies = df.Strategy.unique()

            text = ''
            for s in strategies:
                temp = df[df.Strategy == s]
                temp = temp.set_index('company_name').code.to_dict()

                _text = ''
                for k, v in temp.items():
                    _text += f'\n{k}({v}), '

                text += f"\n----------{s}----------{_text.rstrip(', ')}\n"
            text = text.rstrip('\n')

        else:
            text = '無'

        text = f"\n【本日選股清單】{text}"
        self.send.post(text)
