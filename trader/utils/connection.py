'''Shioaji 斷線偵測與自動恢復

設計重點
--------
* Shioaji 的事件回呼 (on_event / on_session_down) 只做「記錄 + 發出訊號」，立刻返回。
  過去在回呼執行緒裡直接呼叫 API.logout()/login() 會讓 logout 永遠卡住，
  其他執行緒接著出現 "RuntimeError: Already mutably borrowed"，報價也停止更新。
* 真正的恢復流程由獨立的背景執行緒負責：
    1. 斷線後立即暫停下單 (is_ready() == False)
    2. 等待網路恢復
    3. 觀察一段時間，若報價自行恢復且主動查詢成功 -> 視為已恢復
    4. 否則重新登入 (logout -> login -> CA -> 回呼 -> 訂閱)
    5. 以主動查詢 (balance) + 報價是否恢復 驗證連線
    6. 網路正常下多次失敗或 API 卡住 -> 要求整個程式重啟 (程式自己啟動新程序)
       斷網期間的失敗不計次，只會繼續等網路，所以本地斷線不論多久都不會觸發重啟
'''

import re
import time
import socket
import logging
import threading
from typing import Callable, Optional, Tuple, Any


RESTART_EXIT_CODE = 75


def call_with_timeout(fn: Callable, timeout: float) -> Tuple[bool, Any]:
    '''在背景執行緒執行 fn，逾時則放棄等待。

    回傳 (ok, value)：
      ok=True  -> value 為 fn 的回傳值
      ok=False -> value 為例外物件，或字串 'timeout'
    '''
    box = {}

    def runner():
        try:
            box['value'] = fn()
        except BaseException as exc:  # noqa: B902 - 需要把所有例外帶回呼叫端
            box['error'] = exc

    t = threading.Thread(target=runner, daemon=True, name='call_with_timeout')
    t.start()
    t.join(timeout)
    if t.is_alive():
        return False, 'timeout'
    if 'error' in box:
        return False, box['error']
    return True, box.get('value')


class ConnectionGuard:
    DOWN_EVENT_CODES = {1}            # Session down
    PEER_PATTERN = re.compile(r"peer host '([\d.]+):(\d+)'")
    FALLBACK_HOSTS = [('8.8.8.8', 53), ('1.1.1.1', 443)]

    def __init__(
        self,
        account_name: str,
        relogin: Callable[[], Any],
        probe: Callable[[], bool],
        notify: Callable[[str], None],
        *,
        grace_sec: float = 20,
        relogin_timeout: float = 120,
        probe_timeout: float = 30,
        tick_verify_sec: float = 90,
        tick_active_window: float = 120,
        max_relogin: int = 3,
        retry_wait_sec: float = 15,
        max_retry_wait_sec: float = 300,
        probe_interval_sec: float = 5,
        network_check: Optional[Callable[[], bool]] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self.account_name = account_name
        self._relogin = relogin
        self._probe = probe
        self._notify = notify
        self.grace_sec = grace_sec
        self.relogin_timeout = relogin_timeout
        self.probe_timeout = probe_timeout
        self.tick_verify_sec = tick_verify_sec
        self.tick_active_window = tick_active_window
        self.max_relogin = max_relogin
        self.retry_wait_sec = retry_wait_sec
        self.max_retry_wait_sec = max_retry_wait_sec
        self.probe_interval_sec = probe_interval_sec
        self._network_check = network_check or self._default_network_check
        self._sleep = sleep
        self._clock = clock

        self._lock = threading.Lock()
        self._down = threading.Event()
        self._ready = threading.Event()
        self._ready.set()
        self.restart_requested = threading.Event()
        self.restart_reason = ''

        self.last_tick = 0.0
        self._stall_reported_tick = -1.0
        self.down_since: Optional[float] = None
        self.down_reason = ''
        self.ticks_before_down = False
        self.peer: Optional[Tuple[str, int]] = None
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # 給主程式使用
    # ------------------------------------------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._worker, daemon=True, name='ConnectionGuard')
        self._thread.start()

    def is_ready(self) -> bool:
        '''連線正常、可以下單'''
        return self._ready.is_set() and not self.restart_requested.is_set()

    def mark_tick(self):
        '''報價回呼每次收到資料時呼叫 (只記錄時間，不做任何耗時動作)'''
        self.last_tick = self._clock()

    def check_stall(self, max_silence_sec: float = 300) -> bool:
        '''沒有收到斷線事件、但報價停止更新太久 (連線靜默卡住) -> 啟動恢復流程。

        只在曾經收過報價時判斷；同一段停滯只觸發一次，
        避免報價本來就少的商品在恢復後一再重新登入。
        '''
        if not self.is_ready() or self.last_tick <= 0:
            return False
        if self.last_tick == self._stall_reported_tick:
            return False
        silence = self._clock() - self.last_tick
        if silence <= max_silence_sec:
            return False
        self._stall_reported_tick = self.last_tick
        self.report_down(f'超過 {int(silence)} 秒沒有收到報價 (未收到斷線事件)')
        return True

    # ------------------------------------------------------------------
    # Shioaji 回呼：只記錄並發出訊號，絕對不能呼叫 API 或阻塞
    # ------------------------------------------------------------------
    def on_event(self, resp_code: int, event_code: int, info: str, event: str):
        info = str(info)
        event = str(event)
        if 'Subscription Not Found' in info:
            logging.warning(info)
            return

        logging.info(
            f'Response code: {resp_code} | Event code: {event_code} | info: {info} | Event: {event}')

        m = self.PEER_PATTERN.search(info)
        if m:
            self.peer = (m.group(1), int(m.group(2)))

        if (
            event_code in self.DOWN_EVENT_CODES or
            'Session down' in event or
            info == 'Session connect timeout'
        ):
            self.report_down(f'{event}: {info}'[:200])

    def on_session_down(self, *args, **kwargs):
        self.report_down('on_session_down callback')

    def report_down(self, reason: str):
        with self._lock:
            if self._down.is_set() or self.restart_requested.is_set():
                return
            now = self._clock()
            self.down_since = now
            self.down_reason = reason
            self.ticks_before_down = (
                self.last_tick > 0 and now - self.last_tick <= self.tick_active_window)
            self._ready.clear()
            self._down.set()
        logging.warning(f'[Connection] 偵測到斷線，暫停下單：{reason}')

    # ------------------------------------------------------------------
    # 背景恢復流程
    # ------------------------------------------------------------------
    def _worker(self):
        while not self.restart_requested.is_set():
            self._down.wait()
            if self.restart_requested.is_set():
                break
            try:
                self._recover()
            except Exception:
                logging.exception('[Connection] 恢復流程發生未預期錯誤')
                self._request_restart('恢復流程發生未預期錯誤')

    def _safe_notify(self, msg: str):
        try:
            self._notify(msg)
        except Exception:
            logging.exception('[Connection] 通知發送失敗')

    def _wait_network(self):
        waited = 0.0
        while not self._network_check():
            if waited and int(waited) % 60 == 0:
                logging.warning(f'[Connection] 網路尚未恢復 (已等待 {int(waited)} 秒)')
            self._sleep(5)
            waited += 5
        return waited

    def _recover(self):
        self._safe_notify(
            f'\n【斷線】{self.account_name} 與券商連線中斷，已暫停下單，等待恢復\n{self.down_reason[:120]}')

        # 1. 等網路恢復 (不限時間；本地網卡/路由器/ISP 斷線都在這裡等)
        self._wait_network()
        logging.info('[Connection] 網路已恢復，觀察報價是否自動恢復')

        # 2. 觀察：報價自行恢復 + 主動查詢成功 -> 不需要重新登入
        down_at = self.down_since or self._clock()
        deadline = self._clock() + self.grace_sec
        next_probe = 0.0
        while self._clock() < deadline:
            # 主動查詢至少間隔 probe_interval_sec 秒，避免查詢失敗時每秒打一次 API
            if self.last_tick > down_at and self._clock() >= next_probe:
                if self._probe_ok():
                    self._finish('報價已自動恢復')
                    return
                next_probe = self._clock() + self.probe_interval_sec
            self._sleep(1)

        # 3. 重新登入 (relogin 內一律先 logout，確保舊 session 已斷開，不會累積連線數)
        #    只有「網路正常但仍失敗」才計入次數；失敗當下網路又斷了 -> 回去等網路，不計次
        #    每次失敗後的等待時間加倍 (15 -> 30 -> 60 ... 最多 300 秒)，不論是否計次，
        #    網路時好時壞時也不會短時間內大量登入/登出
        attempt = 0
        failures = 0
        while attempt < self.max_relogin:
            self._wait_network()
            attempt += 1
            logging.warning(f'[Connection] 重新登入 (第 {attempt}/{self.max_relogin} 次)')
            started = self._clock()
            worker = self._start_relogin()
            worker.join(self.relogin_timeout)

            if worker.is_alive():
                if self._network_check():
                    # 網路正常但 API 卡住：核心物件可能已被鎖住，同一程序內重試沒有意義
                    logging.error(f'[Connection] 重新登入超過 {self.relogin_timeout} 秒沒有回應')
                    self._request_restart('重新登入卡住沒有回應')
                    return
                # 登入途中網路又斷了：等網路恢復，再給登入呼叫一段時間自行結束
                logging.warning('[Connection] 重新登入途中網路中斷，等待網路恢復')
                self._wait_network()
                worker.join(self.relogin_timeout)
                if worker.is_alive():
                    logging.error('[Connection] 網路恢復後重新登入仍卡住')
                    self._request_restart('重新登入卡住沒有回應')
                    return

            err = worker.error
            if err is None:
                if self._verify(started):
                    self._finish(f'重新登入成功 (第 {attempt} 次)')
                    return
                logging.warning('[Connection] 重新登入後驗證失敗')
            else:
                logging.error(f'[Connection] 重新登入失敗：{err!r}')

            if not self._network_check():
                logging.warning('[Connection] 失敗當下網路已中斷，不計入重試次數')
                attempt -= 1
            failures += 1
            wait = min(self.retry_wait_sec * 2 ** (failures - 1), self.max_retry_wait_sec)
            logging.warning(f'[Connection] {int(wait)} 秒後再重新登入')
            self._sleep(wait)

        self._request_restart(f'網路正常但重新登入 {self.max_relogin} 次仍無法恢復')

    def _start_relogin(self) -> threading.Thread:
        def runner():
            try:
                self._relogin()
            except BaseException as exc:  # noqa: B902
                t.error = exc

        t = threading.Thread(target=runner, daemon=True, name='ConnectionGuard-relogin')
        t.error = None
        t.start()
        return t

    def _probe_ok(self) -> bool:
        ok, value = call_with_timeout(self._probe, self.probe_timeout)
        if not ok:
            logging.warning(f'[Connection] 主動查詢失敗：{value!r}')
            return False
        return bool(value)

    def _verify(self, relogin_started: float) -> bool:
        # 主動查詢 (balance)
        for _ in range(3):
            if self._probe_ok():
                break
            self._sleep(5)
        else:
            return False

        # 斷線前有在收報價 (交易時段) -> 確認報價也恢復
        if self.ticks_before_down:
            deadline = self._clock() + self.tick_verify_sec
            while self._clock() < deadline:
                if self.last_tick > relogin_started:
                    return True
                self._sleep(1)
            logging.warning(f'[Connection] 重新登入後 {self.tick_verify_sec} 秒內沒有收到報價')
            return False
        return True

    def _finish(self, how: str):
        dur = int(self._clock() - (self.down_since or self._clock()))
        with self._lock:
            self.down_since = None
            self._down.clear()
            self._ready.set()
        logging.warning(f'[Connection] 連線已恢復：{how}，中斷約 {dur} 秒，恢復下單')
        self._safe_notify(
            f'\n【恢復連線】{self.account_name} {how}，中斷約 {dur} 秒，已恢復下單')

    def _request_restart(self, reason: str):
        self.restart_reason = reason
        self.restart_requested.set()
        self._ready.clear()
        logging.error(f'[Connection] {reason}，要求重新啟動程式 (exit code {RESTART_EXIT_CODE})')
        self._safe_notify(
            f'\n【自動重啟】{self.account_name} {reason}，程式將自動重新啟動')

    def _default_network_check(self) -> bool:
        return network_available(([self.peer] if self.peer else []) + self.FALLBACK_HOSTS)


def network_available(hosts=None, timeout: float = 3) -> bool:
    '''能否連上任一主機 (預設為券商主機 + 公共 DNS)'''
    for host, port in hosts or ConnectionGuard.FALLBACK_HOSTS:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def wait_for_network(check: Callable[[], bool] = None, sleep: Callable[[float], None] = time.sleep,
                     log_every: int = 12) -> float:
    '''阻塞直到網路可用，回傳等待秒數'''
    check = check or network_available
    waited = 0.0
    n = 0
    while not check():
        if n % log_every == 0:
            logging.warning(f'[Connection] 網路無法使用，等待恢復中 (已等待 {int(waited)} 秒)')
        n += 1
        sleep(5)
        waited += 5
    return waited
