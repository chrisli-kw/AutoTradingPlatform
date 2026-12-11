import os
import sys
import time
import logging
import subprocess
import pandas as pd
from datetime import datetime
from importlib import import_module
from concurrent.futures import as_completed

from . import exec, picker, tdp
from .config import (
    create_api,
    API,
    PATH,
    TODAY_STR,
    ACCOUNTS,
    holidays,
    TimeEndStock,
    ConvertScales,
    NotifyConfig
)
from .utils import tasker, get_contract, safe_logout
from .utils.time import time_tool
from .utils.crawler import crawler
from .utils.notify import Notification
from .utils.file import file_handler
from .utils.database import db, redis_tick
from .utils.database.tables import SecurityList
from .utils.objects.env import UserEnv
from .utils.subscribe import Subscriber
from .utils.accounts import AccountInfo
from .utils.callback import CallbackHandler
from .utils.connection import (
    call_with_timeout,
    network_available,
    wait_for_network,
    RESTART_EXIT_CODE
)
from .executor import StrategyExecutor


@tasker
def runCreateENV(**kwargs):
    file_handler.Operate.create_folder('./lib')
    file_handler.Operate.create_folder('./lib/envs')
    file_handler.Operate.create_folder('./lib/schedules')
    logging.warning(
        'The create_env task has been archived. '
        'Run `python -m gui` and use 使用者專區 to manage UserSettings.'
    )


@tasker
def runAccountInfo(**kwargs):
    account = AccountInfo()
    df = account.create_info_table()
    tables = {}

    logging.debug(f'ACCOUNTS: {ACCOUNTS}')
    for env in ACCOUNTS:
        logging.debug(f'Load 【{env}】 config')
        config = UserEnv(env)
        notifier = Notification(config=NotifyConfig, account=env)

        acct = config.ACCOUNT_NAME
        account.login_(config)
        time.sleep(1)

        row = account.query_all()
        if row:
            for i, data in enumerate(row):
                if i < 3:
                    logging.info(f"{data}： {row[data]}")
                else:
                    logging.info(f"{data}： NT$ {'{:,}'.format(row[data])}")

            if hasattr(df, 'sheet_names') and acct in df.sheet_names:
                tb = account.update_info(df, row)
            else:
                tb = pd.DataFrame([row])

            tables[acct] = tb

            # 推播訊息
            notifier.post_account_info(API.stock_account.account_id, info=row)
        elif hasattr(df, 'sheet_names') and account.account_name in df.sheet_names:
            tables[acct] = pd.read_excel(df, sheet_name=env)
        else:
            tables[acct] = account.DEFAULT_TABLE

        # 登出
        time.sleep(5)
        safe_logout()
        time.sleep(10)

    logging.info('Export data')
    writer = pd.ExcelWriter(
        f'{PATH}/daily_info/{account.filename}', engine='xlsxwriter')

    for sheet in tables:
        try:
            tables[sheet].to_excel(writer, index=False, sheet_name=sheet)
        except:
            logging.exception('Catch an exception:')
            tables[sheet].to_excel(sheet+'.csv', index=False)
    writer.close()


@tasker
def runSelectStock(**kwargs):
    notifier = Notification(config=NotifyConfig)
    df = picker.pick(3, 1.8, 3)
    df = picker.melt_table(df)
    tb = df[df.Time == TODAY_STR].reset_index(drop=True)
    picker.export(tb)
    notifier.post_stock_selection(tb)


#  ------------------------------------------------------------ 每日爬蟲補爬框架
# 1. 啟動時先檢查前一個交易日 (跳過六日與 holidays 國定假日) 是否已下載，沒有就先補下載
# 2. 再抓當天資料：抓完立刻檢查，失敗就等 10 分鐘重試，最多重試 3 次；仍失敗則拋出例外 (tasker 會推播錯誤)
CRAWL_RETRY_TIMES = 3
CRAWL_RETRY_WAIT = 600  # 秒


def is_trading_day(date: str):
    day = pd.to_datetime(date)
    return day.weekday() < 5 and day not in holidays


def previous_trading_day(date: str):
    return time_tool.last_business_day(date).strftime('%Y-%m-%d')


def crawl_with_backfill(name: str, date: str, fetch, downloaded, succeeded=None):
    '''每日爬蟲的補爬流程

    fetch(date)：下載該日資料，回傳值交給 succeeded 判斷
    downloaded(date)：該日資料是否已完整下載 (用來決定前一交易日要不要補爬)
    succeeded(date, result)：這次下載是否成功，預設與 downloaded(date) 相同
    '''
    succeeded = succeeded or (lambda day, result: downloaded(day))

    def attempt(day: str):
        try:
            return succeeded(day, fetch(day))
        except Exception:
            logging.exception(f'【{name}】{day} 下載失敗：')
            return False

    prev = previous_trading_day(date)
    if downloaded(prev):
        logging.info(f'【{name}】前一交易日 {prev} 已下載')
    elif attempt(prev):
        logging.info(f'【{name}】已補下載前一交易日 {prev}')
    else:
        logging.warning(f'【{name}】前一交易日 {prev} 補下載失敗')

    if not is_trading_day(date):
        logging.info(f'【{name}】{date} 非交易日，不抓當天資料')
        return

    for retry in range(CRAWL_RETRY_TIMES + 1):
        if attempt(date):
            if retry:
                logging.info(f'【{name}】{date} 第 {retry} 次重試成功')
            return
        if retry < CRAWL_RETRY_TIMES:
            logging.warning(
                f'【{name}】{date} 下載失敗，{CRAWL_RETRY_WAIT // 60} 分鐘後重試 ({retry + 1}/{CRAWL_RETRY_TIMES})')
            time.sleep(CRAWL_RETRY_WAIT)
    raise RuntimeError(f'【{name}】{date} 重試 {CRAWL_RETRY_TIMES} 次仍下載失敗')


def _published_after(filename: str, hour: int, minute: int = 0):
    '''檔案存在，且「公布日期時間」不早於指定時間 (收盤後的最終版)'''
    if not os.path.exists(filename):
        return False
    try:
        published = pd.read_csv(filename, dtype=str, usecols=['公布日期時間'], nrows=1).iloc[0, 0]
        stamp = pd.to_datetime(published, errors='coerce')
    except Exception:
        return False
    return pd.notna(stamp) and (stamp.hour, stamp.minute) >= (hour, minute)


def _not_empty(day, df):
    return isinstance(df, pd.DataFrame) and not df.empty


@tasker
def runCrawlPutCallRatio(date=TODAY_STR, **kwargs):
    def stored_dates():
        if not db.HAS_DB:
            return None
        from .utils.database.tables import PutCallRatioList
        dates = db.query(PutCallRatioList.Date).Date
        return set(pd.to_datetime(dates).dt.strftime('%Y-%m-%d'))

    def fetch(day):
        d = day.replace('-', '/')
        df = crawler.FromHTML.PutCallRatio(d, d)
        crawler.FromHTML.export_put_call_ratio(df)
        return df

    def downloaded(day):
        dates = stored_dates()
        return True if dates is None else day in dates  # 沒有資料庫就無從檢查，不補爬

    def succeeded(day, df):
        return isinstance(df, pd.DataFrame) and (df.Date.dt.strftime('%Y-%m-%d') == day).any()

    crawl_with_backfill('Put/Call Ratio', date, fetch, downloaded, succeeded)


@tasker
def runCrawlExDividendList(**kwargs):
    dividends = crawler.FromHTML.ex_dividend_list()
    crawler.FromHTML.export_ex_dividend_list(dividends)


@tasker
def runCrawlFuturesTickData(date=TODAY_STR, **kwargs):
    def downloaded(day):
        y, m, d = day.split('-')
        return os.path.exists(f'{PATH}/ticks/futures/{y}/Daily_{y}_{m}/Daily_{y}_{m}_{d}.csv')

    crawl_with_backfill(
        '期貨逐筆成交', date, crawler.FromHTML.get_FuturesTickData, downloaded)

    # # 轉換&更新期貨逐筆成交資料
    # df = tdp.convert_daily_tick(date, '1T')
    # crawler.FromHTML.export_futures_kbar(df)


@tasker
def runCrawlDeltaTable(date=TODAY_STR, **kwargs):
    '''下載期交所每日選擇權 Delta 值到 data/option-delta

    前一交易日以收盤後 (14:00 以後公布) 的版本為準，只有盤前版就補下載最終版'''
    def downloaded(day):
        y, m, _ = day.split('-')
        return _published_after(f'{PATH}/option-delta/{y}/{y}{m}/{day}-delta.csv', 14)

    crawl_with_backfill(
        '選擇權 Delta', date, crawler.FromHTML.get_OptionDelta, downloaded, _not_empty)


@tasker
def runCrawlOptionLiquidity(date=TODAY_STR, **kwargs):
    '''下載期交所每日選擇權流動性資訊 (含各履約價未平倉量) 到 data/option-liquidity

    前一交易日以 16:30 以後公布的最終版為準，只有 14:50 的初版就補下載最終版'''
    def downloaded(day):
        y, m, _ = day.split('-')
        return _published_after(f'{PATH}/option-liquidity/{y}/{y}{m}/{day}-liquidity.csv', 16, 30)

    crawl_with_backfill(
        '選擇權流動性', date, crawler.FromHTML.get_OptionLiquidity, downloaded, _not_empty)


@tasker
def runCrawlIndexMargin(**kwargs):
    df = crawler.FromHTML.get_IndexMargin()
    file_handler.Process.save_table(df, './lib/indexMarging.csv')


@tasker
def runShioajiSubscriber(**kwargs):
    # TODO: 讀取要盤中選股的股票池
    df = db.query(SecurityList)
    codes = df[df.exchange.isin(['TSE', 'OTC'])].code.astype(str).values

    N = 200
    futures = []
    for i, user in enumerate(ACCOUNTS):
        targets = codes[N*i:N*(i+1)]
        future = exec.submit(thread_subscribe, user, targets)
        futures.append(future)

    for future in as_completed(futures):
        logging.info(future.result())


MAX_AUTO_RESTART_PER_DAY = 5
STABLE_UPTIME_SEC = 1800        # 執行超過 30 分鐘才要求重啟 -> 重新計算次數
INIT_TIMEOUT_SEC = 300          # 登入 + 下載合約 + 啟用憑證 的最長等待時間
MAX_INIT_FAILURES = 3           # 網路正常下初始化連續失敗次數上限 (視為券商端異常)
PARENT_EXIT_TIMEOUT_SEC = 120
_PROCESS_STARTED = time.time()


class _RestartNeeded(Exception):
    def __init__(self, reason: str, counted: bool = True):
        super().__init__(reason)
        self.counted = counted


def _restart_self(account: str, notifier, counted: bool = True) -> bool:
    '''以相同參數啟動新的交易程序 (GUI 或 bat 啟動都適用)，回傳是否已啟動

    counted=False：斷網造成的重啟不計入每日上限 (本地斷線不應讓程式停擺)。
    新程序會先等本程序完全結束 (OS 關閉所有 socket、伺服器釋放連線) 才登入，
    確保新舊程序不會同時佔用券商連線。
    '''
    today = datetime.now().strftime('%Y%m%d')
    day, _, count = os.environ.get('TRADER_AUTO_RESTART', '').partition(':')
    count = int(count) if day == today and count.isdigit() else 0
    if time.time() - _PROCESS_STARTED >= STABLE_UPTIME_SEC:
        count = 0               # 上次重啟後已穩定執行一段時間，不是連續重啟
    if counted:
        count += 1
    if count > MAX_AUTO_RESTART_PER_DAY:
        msg = f'【自動重啟】{account} 今天已連續自動重啟 {MAX_AUTO_RESTART_PER_DAY} 次，不再重啟，請手動檢查'
        logging.error(msg)
        notifier.send.post(f'\n{msg}')
        return False

    env = dict(
        os.environ,
        TRADER_AUTO_RESTART=f'{today}:{count}',
        TRADER_PARENT_PID=str(os.getpid()),
    )
    kwargs = {'cwd': os.getcwd(), 'env': env}
    if os.name == 'nt':
        kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen([sys.executable] + sys.argv, **kwargs)
    logging.warning(
        f'【自動重啟】{account} 已啟動新的程序 (PID {process.pid}，今天第 {count} 次{"" if counted else "，斷網不計次"})')
    return True


def _wait_parent_exit(timeout: float = PARENT_EXIT_TIMEOUT_SEC):
    '''自動重啟的新程序：等舊程序結束後才登入，避免同時佔用兩條券商連線'''
    pid = os.environ.pop('TRADER_PARENT_PID', '')
    if not pid.isdigit():
        return
    try:
        import psutil
    except ImportError:
        logging.warning('未安裝 psutil，改為固定等待 20 秒讓舊程序結束')
        time.sleep(20)
        return

    pid = int(pid)
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    logging.info(f'[AutoRestart] 等待舊程序 (PID {pid}) 結束')
    try:
        proc.wait(timeout)
        logging.info(f'[AutoRestart] 舊程序 (PID {pid}) 已結束')
        return
    except psutil.TimeoutExpired:
        pass
    except psutil.NoSuchProcess:
        return

    # 舊程序卡住沒有結束：確認是同一支交易程式後強制結束，釋放它佔用的連線
    try:
        same = proc.cmdline()[1:] == sys.argv
        if same:
            logging.warning(f'[AutoRestart] 舊程序 (PID {pid}) 超過 {timeout} 秒未結束，強制結束')
            proc.kill()
            proc.wait(15)
        else:
            logging.warning(f'[AutoRestart] PID {pid} 已不是舊交易程序，略過')
    except psutil.NoSuchProcess:
        pass
    except Exception:
        logging.exception('[AutoRestart] 結束舊程序失敗')


def _logout_quietly():
    ok, err = call_with_timeout(safe_logout, 15)
    if not ok:
        logging.warning(f'API logout 失敗或逾時：{err!r}')


def _init_account_with_retry(se, account: str, notifier):
    '''登入/初始化；斷網造成的失敗會一直等網路恢復後重試，不計次'''
    failures = 0
    retries = 0
    notified = False
    while True:
        waited = wait_for_network()
        if waited:
            logging.warning(f'[Init] 網路已恢復 (等待約 {int(waited)} 秒)，開始登入')

        ok, err = call_with_timeout(se.init_account, INIT_TIMEOUT_SEC)
        if ok:
            if notified:
                notifier.send.post(f'\n【恢復連線】{account} 登入成功，開始監控')
            return

        if err == 'timeout':
            # 登入呼叫卡住：Shioaji 核心可能已被鎖住，只能換新程序
            counted = network_available()
            if not counted:
                wait_for_network()
            raise _RestartNeeded(f'登入超過 {INIT_TIMEOUT_SEC} 秒沒有回應', counted=counted)

        logging.error(f'[Init] 登入/初始化失敗：{err!r}')
        # 確保失敗的 session 已斷開，避免重試時累積連線數
        _logout_quietly()
        if not notified:
            notifier.send.post(f'\n【斷線】{account} 登入失敗，持續重試中\n{str(err)[:120]}')
            notified = True

        if network_available():
            failures += 1
            if failures >= MAX_INIT_FAILURES:
                raise RuntimeError(f'網路正常但登入連續失敗 {failures} 次：{err!r}')
        else:
            logging.warning('[Init] 失敗當下網路中斷，不計入失敗次數')
        retries += 1
        wait = min(15 * 2 ** (retries - 1), 300)   # 15 -> 30 -> 60 ... 最多 300 秒
        logging.warning(f'[Init] {wait} 秒後重試登入')
        time.sleep(wait)


def runAutoTrader(account: str):
    restart = False
    restart_counted = True
    se = None
    notifier = Notification(config=NotifyConfig, account=account)
    try:
        _wait_parent_exit()
        se = StrategyExecutor(account)
        _init_account_with_retry(se, account, notifier)
        se.run()
        restart = se.restart_requested()
    except _RestartNeeded as e:
        logging.error(f'【自動重啟】{account} {e}')
        restart = True
        restart_counted = e.counted
    except KeyboardInterrupt:
        notifier.send.post(
            f"\n【Interrupt】【下單機監控】{account}已手動關閉")
    except:
        logging.exception('Catch an exception:')
        notifier.send.post(
            f"\n【Error】【下單機監控】{account}發生異常")
    finally:
        try:
            if se is not None:
                se.output_files()
        except:
            logging.exception('Catch an exception (output_files):')
            notifier.send.post(
                f"\n【Error】【下單機監控】{account}資料儲存失敗")

        # 連線異常時 logout 可能卡住，最多等 15 秒
        _logout_quietly()
        if restart:
            notifier.send.post(f"\n【停止監控】{account}連線無法恢復，關閉程式準備自動重啟")
        else:
            notifier.send.post(f"\n【停止監控】{account}關閉程式並登出")

    del se

    if restart:
        if _restart_self(account, notifier, counted=restart_counted):
            logging.warning('【自動重啟】新程序將在本程序結束後登入')
        # 未送出的 Telegram 訊息會留在暫存檔，由新程序補送
        notifier.send.flush(15)
        logging.shutdown()
        # 不等待卡住的 Shioaji / 執行緒池執行緒，直接結束
        os._exit(RESTART_EXIT_CODE)


def runCrawlStockData(account: str, start=None, end=None):
    target = pd.to_datetime('15:05:00')
    config = UserEnv(account)
    aInfo = AccountInfo()
    notifier = Notification(config=NotifyConfig, account=account)

    try:
        now = datetime.now()
        if now < target and not start:
            logging.info(
                f'Current time is still early, will start to crawl after {target}')
            time_tool.CountDown(target)

        logging.info('Start the crawler')

        # Log-in account
        aInfo.login_(config)
        time.sleep(30)

        # Update stock list
        logging.info('Updating stock list')
        stock_list = crawler.FromSJ.get_security_list(stock_only=True)
        crawler.FromSJ.export_security_list(stock_list)

        # Crawler daily stock data from Sinopac
        crawler.FromSJ.run(stockids='all', update=True, start=start, end=end)
        crawler.FromSJ.merge_stockinfo()

        # Update historical data
        for scale in ConvertScales:
            crawler.FromSJ.add_new_data(scale, save=True, start=TODAY_STR)
            crawler.FromSJ.merge_daily_data(TODAY_STR, scale, save=True)
        crawler.FromSJ.merge_daily_data(TODAY_STR, '1T', save=True)

    except KeyboardInterrupt:
        notifier.send.post(f"\n【Interrupt】【爬蟲程式】已手動關閉")
    except:
        logging.exception('Catch an exception:')
        notifier.send.post(f"\n【Error】【爬蟲程式】股價爬蟲發生異常")
        if len(crawler.FromSJ.StockData):
            df = pd.concat(crawler.FromSJ.StockData)
            filename = f'{crawler.FromSJ.folder_path}/stock_data_1T.pkl'
            file_handler.Process.save_table(df, filename)
    finally:
        safe_logout()


def thread_subscribe(user: str, targets: list):
    config = UserEnv(user)
    subscriber = Subscriber()
    api = create_api()

    @api.quote.on_event
    def event_callback(resp_code: int, event_code: int, info: str, event: str):
        CallbackHandler.events(resp_code, event_code, info, event, config)

    @api.on_quote_stk_v1()
    def stk_quote_callback_v1(exchange, tick):
        if tick.intraday_odd == 0 and tick.simtrade == 0:
            tick_data = subscriber.update_quote_v1(tick)
            redis_tick.to_redis({tick.code: tick_data})

    api.login(config.api_key(), config.secret_key())
    time.sleep(2)

    try:
        logging.info('Subscribe targets')
        for t in targets:
            target = get_contract(t, api=api)
            api.subscribe(target, quote_type='tick', version='v1')

        logging.info(f'Done subscribe {len(targets)} targets')
        time.sleep(max((TimeEndStock - datetime.now()).total_seconds(), 0))
    except:
        logging.exception('Catch an exception:')
    finally:
        safe_logout()
    return "Task completed"


baseTasks = {
    'create_env': [runCreateENV],
    'account_info': [runAccountInfo],
    'crawl_stock_data': [runCrawlStockData],
    'select_stock': [runSelectStock],
    'crawl_put_call_ratio': [runCrawlPutCallRatio],
    'crawl_ex_dividend_list': [runCrawlExDividendList],
    'crawl_futures_tick_data': [runCrawlFuturesTickData],
    'crawl_index_margin': [runCrawlIndexMargin],
    'crawl_option_delta': [runCrawlDeltaTable],
    'crawl_option_liquidity': [runCrawlOptionLiquidity],
    'auto_trader': [runAutoTrader],
    'subscribe': [runShioajiSubscriber],
}


def get_tasks():
    try:
        customTasks = import_module('trader.scripts.TaskList').customTasks
    except ModuleNotFoundError as e:
        logging.error(e)
        customTasks = {}

    for taskName, tasks in customTasks.items():
        if taskName in baseTasks:
            baseTasks[taskName] += tasks
        else:
            baseTasks[taskName] = tasks
    return baseTasks
