# AutoTradingPlatform

[![PyPI - Status](https://img.shields.io/pypi/v/shioaji.svg?style=for-the-badge)](https://pypi.org/project/shioaji)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/shioaji.svg?style=for-the-badge)]()

AutoTradingPlatform is a *trading framework* built on top of the [Shioaji API](https://sinotrade.github.io/) and supports **Shioaji 1.5+**. It can trade **stocks, futures, and options**, including single-leg option orders and option combo orders. The framework streamlines the use of the API, making it easy for users to start trading without being familiar with the API's interface specifications. With just two simple steps, users can start trading:

1. Develop a trading strategy.
2. Set the risk tolerance.

When using AutoTradingPlatform, users can execute trades with multiple strategies on a single account, or even on multiple accounts. The platform also supports multi-frequency intraday monitoring, runtime strategy controls such as updating `max_qty`, and position synchronization between broker-side positions and local monitoring records.

A local web app ([GUI](#0-gui-web-app)) runs the traders, shows live monitoring, and hosts backtesting and data analysis:

![Live monitor (demo data)](./docs/images/gui_live_monitor.png)

*Live monitor with demo data: the account, balances, fills and strategy name are fake; prices are market data.*


- [AutoTradingPlatform](#autotradingplatform)
  - [What AutoTradingPlatform is capable of?](#what-autotradingplatform-is-capable-of)
    - [1. Position control](#1-position-control)
    - [2. Multi-frequency K-bars and technical indicators](#2-multi-frequency-k-bars-and-technical-indicators)
    - [3. Real-time notification](#3-real-time-notification)
    - [4. Stock selection](#4-stock-selection)
    - [5. Historical backtesting](#5-historical-backtesting)
    - [6. Full automation](#6-full-automation)
    - [7. Telegram Bot interactions](#7-telegram-bot-interactions)
    - [8. Stocks, futures, and options orders](#8-stocks-futures-and-options-orders)
    - [9. Runtime position synchronization](#9-runtime-position-synchronization)
  - [Required packages](#required-packages)
  - [Project Structure](#project-structure)
  - [Preparation](#preparation)
    - [Step 1: Create system settings (config.ini)](#step-1-create-system-settings-configini)
    - [Step 2: Create user settings (user env settings)](#step-2-create-user-settings-user-env-settings)
    - [Step 3: Create strategy scripts](#step-3-create-strategy-scripts)
  - [Execute Commands](#execute-commands)
      - [0. GUI web app](#0-gui-web-app)
      - [1. Auto trader](#1-auto-trader)
      - [2. Stock selection](#2-stock-selection)
  - [Releases and Contributing](#releases-and-contributing)
  
## What AutoTradingPlatform is capable of?

#### 1. Position control
The system monitors order amount, position size, strategy-level quantity limits, and batch exits. Multiple strategies can run on the same account while each strategy keeps its own position state and `max_qty` controls.

#### 2. Multi-frequency K-bars and technical indicators
In addition to traditional indicators such as MACD, KD, RSI, you can customize indicators based on technical, chip, and fundamental information. Intraday monitoring stores K-bars by frequency in `TradeData.KBars.Freq`, and strategies can monitor multiple frequencies such as `1T`, `5T`, `15T`, `30T`, `60T`, and `1D`.

#### 3. Real-time notification
Receive real-time order/deal messages through Telegram or LINE Notify.

#### 4. Stock selection
By customizing the selection criterias, the stock selection program can be seamlessly integrated with the trading system to place orders. There is no limit to the number of strategies.

#### 5. Historical backtesting
Using historical data and customizable strategy functions, the backtesting framework supports single-frequency and multi-frequency K-bar strategies. Futures-style strategies can prepare all configured `kbarScales` in advance and receive aligned multi-frequency data in strategy callbacks through `**kwargs`.

#### 6. Full automation
Once everything is set up, you can schedule and achieve fully automated trading.

#### 7. Telegram Bot interactions
Read [TelegramBot.md](./TelegramBot.md) for more instructions. Telegram commands can be used to check and update strategy `max_qty` while the monitor is running.

#### 8. Stocks, futures, and options orders
The order layer supports stock, futures, single-option, and option-combo order workflows for Shioaji 1.5+. Option helpers normalize option contract lookup and order creation so strategy code can focus on trading logic.

#### 9. Runtime position synchronization
AutoTradingPlatform can synchronize broker-side positions into local monitoring records. This helps recover monitoring state after manual orders, restarts, fills from outside the strategy loop, or changes made while the bot is running.

## Required packages
Install Shioaji 1.5+ and other packages at a time. The current requirements pin Shioaji to `1.5.3`.
```ini
pip install -r requirements.txt
```

## Project Structure
```lua
.  
  |-- templates
  |-- trader                         (Python trading modules, details as below:)
    |-- indicators                   (trading indicators)
    |-- scripts                      (folder for putting CUSTOMIZED TRADING SCRIPTS)
      |-- ...
    |-- ...
  |-- lib                            (keys, settings, ..., etc)
    |-- ckey                         (has public/private keys to encrypt/decrypt password text)  
    |-- ekey                         (Sinopac ca files for placing orders)  
      |-- 551  
        |--...  
    |-- envs                         (AutoTradingPlatform user settings)  
    |-- schedules                    (schedule task files, ex: *.bat)
    |-- config.ini                   (AutoTradingPlatform system settings)
    |-- 政府行政機關辦公日曆表.csv
    ...
  |--data
    |-- Kbars                        (stores any kinds of stock/futures/options/indexes data)  
    |-- selections                   (selected stocks)  
    |-- stock_pool                   (stores watchlist, order list files for AutoTradingPlatform)  
    |-- ticks                        (futures tick data from TAIFEX)
  |-- archives                       (legacy create_env Flask page kept for reference)
  |-- gui                            (local web app: live monitor, backtest & data analysis, user settings)
  |-- tasker.py                      (AutoTradingPlatform task execution file)
  ...
```


## Preparation
#### Step 1: Create system settings (config.ini)
Go to ```./lib``` and create a ```config.ini``` file, which has 6 main sections: 

```ini
[ACCOUNT] # user names
USERS = your_env_file_name
LOG_LEVEL = DEBUG

[COST] # Account trading costs for stocks/futures/options
STOCK_FEE_RATE = 0.001425
FUTURES_FEE_TXF = 100
FUTURES_FEE_MXF = 100
FUTURES_FEE_TMF = 100
FUTURES_FEE_TXO = 100

[DATA]
DATA_PATH = your/path/to/save/datasets

[DB] # optional, can be left blank
DB_ENGINE = mysql+pymysql/postgresql
REDIS_HOST = your_redis_host
REDIS_PORT = your_redis_port
REDIS_PWD = your_redis_password
DB_HOST = your_DB_host
DB_PORT = your_DB_port
DB_USER = your_DB_user_name
DB_PWD = your_DB_password
DB_NAME = your_DB_schema_name

[NOTIFY] # optional, can be left blank, PLATFORM = Telegram/Line
PLATFORM = Telegram
TELEGRAM_TOKEN = {"user_name": "your_Telegram_Notify_token"}
TELEGRAM_CHAT_ID = {"user_name": "your_Telegram_Chat_ID"}
LINE_TOKEN = your_LINE_Notify_token

[STRATEGY]
MonitorFreq = 5      # monitor frequency (seconds per loop)
HotReload = True     # hot-swap committed strategy versions while monitoring (default True)
HotReloadInterval = 30   # seconds between checks for a new commit in trader/scripts (default 30)

[CRAWLER] # determine what K-bar frequency data you want for monitor/backtest
SCALES = 1T, 5T, 15T, 30T, 60T, 1D
```

#### Step 2: Create user settings (user env settings)
It is necessary to create user settings for each trading account before starting the auto trader. Start the local web app (see [GUI](#0-gui-web-app)):

```bash
python -m gui
```

Then go to `使用者專區` in the left menu. You can add, edit, or delete account settings there; they are saved to the `user_settings` database table. Key fields only show whether they are set: leave them blank to keep the stored value.

The old `python run.py -TASK create_env` Flask setup page has been archived under `archives/legacy_create_env_app`. Use the GUI `使用者專區` for new account setup and maintenance.

#### Step 3: Create strategy scripts
Go to ```./trader/scripts``` and follow the [instructions](./trader/scripts/README.md) to create your own trading strategy before starting the auto-trader. Strategy modules can define:

```python
scale = '1T'
kbarScales = ['1T', '15T']

def add_features(df, scale='1T'):
    ...

def examineOpen(trade, price=None, **kwargs):
    K15min = kwargs.get('K15T')
    ...
```

During backtesting, `scale` is the main loop frequency and `kbarScales` determines which frequencies are prepared and aligned. During intraday monitoring, `TradeData.KBars.Freq[scale]` remains a pandas DataFrame for each frequency.

**Hot-swapping strategy versions.** When `./trader/scripts` is its own git repository, the running monitor switches to a new strategy version without restarting:

- It switches only when the working tree is clean (no uncommitted or untracked files) and the local `HEAD` has a new commit; pushing is not required.
- A background thread loads the committed source and recomputes K-bar features. The main loop then swaps them in between two monitor loops when no order is awaiting a callback.
- Runtime state on the strategy object (positions, stop prices, etc.) carries over; class attributes (parameters) take the new values. If the new version fails to load, the current one keeps running.
- Adding or removing strategy files, changing `Targets`/`market`/`mode`, or changing other `.py` files in `scripts` needs a restart; you get a notification instead of a switch.
- If `scripts` has no `.git` of its own or git is not installed, the feature turns itself off and monitoring runs as usual.
- At startup the working-tree files are loaded, so start with a clean working tree.

## Execute Commands
Open a terminal and execute the following task command type:

#### 0. GUI web app
> **Recommended on Windows: use the launcher `gui/launcher/GuiLauncher.exe` for both backtesting and live trading.**

Double-click `gui/launcher/GuiLauncher.exe` (it is committed with the project). It starts the local web app at http://127.0.0.1:8501, shows a tray icon, and opens the browser; if a page of the web app is already open, it does not open another tab, because the open page reconnects by itself.

- **Live trading**: on **盤中即時監控 › 即時監控**, pick the account and press start. The page's stop button stops only that account's trader; the web app keeps running. The trader runs as its own process, so stopping the web app does not stop it; open the launcher again to reconnect to the running trader.
- **Backtesting & analysis**: the pages under **回測 & 資料分析**.
- **Stopping**: the stop button on the live monitor stops only that account's trader. Every other way of closing affects only the platform and never stops a trader:
  - closing every page, or **停止服務** in the launcher (window button or tray-icon menu), stops the web app and its backtest worker; the launcher stays in the tray and **開啟網站** starts the web app again;
  - **退出程式** stops the whole platform service (web app and launcher);
  - the launcher window's X only hides it to the tray.

The launcher finds the project from its own location, so it keeps working after the project is cloned or moved. It uses the Python recorded at build time, or `python.exe` on `PATH` if that one is missing. Rebuild it after changing the launcher source (`gui/launcher/GuiLauncher.cs`) or to record another Python:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File gui/launcher/Build-GuiLauncher.ps1
```

Without the launcher (any OS), start the web app from a terminal:

```bash
python -m gui                 # options: --port 8501 --no-browser --keep-alive
```

The live monitor is shown in the [screenshot at the top](#autotradingplatform). The header is the same on every page: quotes of the monitored targets and indexes, the trading-account dropdown, the trader status (監控中 / 已停止 …), layout settings (zoom, density, colors) and the dark/light switch. The left menu has three groups (collapsible; every selection is remembered in `runtime/gui/preferences.json`):

- **盤中即時監控**: start/pause/resume/stop the trader; account equity, margin and balance; today's P&L (FILTER_OUT targets excluded); positions with stop-profit/stop-loss distance, today's fills, strategy version (hot reload) and the trading log.
  - K-bar chart of the strategy-monitored targets and the indexes (001, 101): 1/5/15/60-minute bars with 35 days of history, fill markers, average-cost, stop-profit/stop-loss and previous-close lines, an optional line mode and "keep latest bar in view".
  - Overlays: the strategy's feature columns for the selected frequency (history included), and technical indicators computed in the browser from the bars on the chart (SMA, EMA, Bollinger, VWAP, RSI, MACD, KD, ATR).
- **回測 & 資料分析**: the three backtester pages (資料研究 & 分析、策略編輯 & 測試、回測結果分析), served by the web app itself on top of the `trader/backtester` backend (see its [README](./trader/backtester/README.md)). The short/long switch selects which backtest history is shown; the strategy editor can open as a large window (Ctrl+E) with save / run / data actions and the latest performance in its title bar.
- **設定 › 使用者專區**: `UserSettings` maintenance and `策略 max_qty`. API keys and other secrets are read from the database each time and never written to the preference files.

Live data comes from files the trader writes under `runtime/<account>/` (status, account, kbars, events); the web app never calls the broker API. The broker account is queried once at trader startup, and the balance again with the existing 10-minute connection check.

Closing every page stops the web app and its backtest worker after about 15 seconds (`--keep-alive` turns this off). A running trader is a separate process and keeps running; start the web app again to reconnect to it.

#### 1. Auto trader  
parameter ACCT: account_name defined by users
```
python run.py -TASK auto_trader -ACCT YourAccountName
```

#### 2. Stock selection  
This task will run stock data crawler (using API) and then select stock. Details of establishing selection scripts see the [instructions](./trader/scripts/README.md).
```
python run.py -TASK update_and_select_stock
```

## Releases and Contributing
AutoTradingPlatform has a 7-day release cycle, any updates will be committed by each Friday (git commits are not included).
