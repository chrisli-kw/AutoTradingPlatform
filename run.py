import os
import logging
import pandas as pd
from argparse import ArgumentParser
from logging.handlers import RotatingFileHandler

from trader import __version__ as ver
from trader.config import TODAY_STR, holidays, LOG_LEVEL
from trader.tasker import get_tasks


def parse_args():
    """
    Command: $ python run.py -TASK auto_trader -ACCT account_name

    Parameters:
    1. task: The name of tasks. 
       EX: auto_trader, account_info, update_and_select_stock
    2. account: An account name is required if task == 'auto_trader'
    """

    parser = ArgumentParser()
    parser.add_argument(
        '--task', '-TASK', type=str, default='auto_trader', help='Target task name')
    parser.add_argument(
        '--account', '-ACCT', type=str, default='chrisli_1', help='account name')
    args = parser.parse_args()
    return (args)


args = parse_args()
task = args.task
account = args.account
filename = account if task == 'auto_trader' else task

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=LOG_LEVEL,
    format='%(asctime)s.%(msecs)03d|%(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %a %H:%M:%S',
    handlers=[
        RotatingFileHandler(
            f'./logs/{filename}.log',
            'a',
            maxBytes=1*1024*1024,
            backupCount=5,
            encoding='utf-8'
        ),
        logging.StreamHandler()
    ]
)
logging.info('—'*100)
logging.info(f'Current trader version is {ver}')

# 結束碼 (工作排程器的「上次執行結果」)：0 成功或休市略過、1 任務失敗、2 沒有這個任務；
# auto_trader 要求自動重啟時另以 RESTART_EXIT_CODE (75) 結束
EXIT_OK, EXIT_FAILED, EXIT_UNKNOWN_TASK = 0, 1, 2

if __name__ == "__main__":
    from trader.utils import FAILED_TASKS
    exit_code = EXIT_OK
    Tasks = get_tasks()
    date = pd.to_datetime(TODAY_STR)
    if task in [
        'account_info',
        'auto_trader',
        'crawl_html',
        'select_stock',
        'subscribe',
        'update_and_select_stock'
    ] and date in holidays:
        logging.warning(f'{holidays[date]}不開盤')
    elif task in Tasks:
        functions = Tasks[task]
        for func in functions:
            try:
                if func.__name__ in ['runAutoTrader', 'runCrawlStockData']:
                    func(account=account)
                else:
                    func()
            except Exception:
                FAILED_TASKS.append(func.__name__)
                logging.exception(f'【{task}】{func.__name__} 執行失敗：')
        if FAILED_TASKS:
            exit_code = EXIT_FAILED
            logging.error(f'【{task}】失敗的任務：{", ".join(FAILED_TASKS)}')
    else:
        exit_code = EXIT_UNKNOWN_TASK
        logging.warning(f"The input task 【{task}】 does not exist.")

    logging.debug('End of tasker')
    # os._exit 不會執行 atexit：先送完 Telegram 訊息 (例如收盤的【停止監控】)
    try:
        from trader.utils.notify import TelegramNotify
        if not TelegramNotify.flush_all(30):
            logging.warning('Telegram 訊息未能在結束前送出，將於下次啟動補送')
    except Exception:
        logging.exception('Telegram flush failed:')
    logging.shutdown()
    os._exit(exit_code)
