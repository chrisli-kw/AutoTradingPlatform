# gui 功能模組介面

回測區（① 資料研究 & 分析、② 策略編輯 & 測試、③ 回測結果分析）的各項功能，每項做成一個獨立模組：

| 位置 | 內容 |
|---|---|
| `gui/static/modules/<名稱>.js` | 前端；網站啟動時自動以 `<script>` 載入（依檔名排序，在 `app.js` 之後） |
| `gui/static/modules/<名稱>.css` | 樣式；自動載入 |
| `gui/routes/<名稱>.py` | API；提供 `router = APIRouter()`，自動掛載（底線開頭的檔案除外） |
| `gui/workbench/<名稱>.py` | 計算；只用 pandas 與回測平台的後端模組，**不可 import streamlit** |

模組只能呼叫下列介面，不改動 `app.js`、`index.html`、`server.py`、`core.py` 內部。

## 前端：`window.GUI`

### 共用工具

| 名稱 | 說明 |
|---|---|
| `api(path, {method, body})` | 呼叫網站 API。自動帶 `X-GUI-Token`；失敗時拋出 `Error(detail)` |
| `toast(message, error=false)` | 右下角提示 |
| `esc(text)` | HTML 跳脫。所有插入 innerHTML 的資料都要經過 |
| `num(v)`, `fmt(v, digits)`, `signed(v, digits)` | 數字轉換與千分位格式 |
| `cls(v)` | 正值回傳 `'up'`（紅）、負值回傳 `'down'`（綠）、0 回傳 `'flat'`、空值回傳 `'mut'` |
| `colors()` | 目前主題的顏色：`ink`、`muted`、`line`、`accent`、`up`、`down`、`warn`、`surface`、`soft` |
| `cssColor(name)`, `alpha(rgb, a)` | 讀取 CSS 變數；加透明度 |
| `chips(el, [[value, label]], current, onPick)` | 單選按鈕列 |
| `lwChart(el, {height, time, options})` | 套好主題的 Lightweight Charts 4.1.3 圖表。時間用 UTC 秒，數值本身就是台北時間 |
| `svgBars(el, items, {height, yTitle, caption, rotate, legend})` | 類別／分組長條圖。`items` 為 `[{label, value, color, tip}]` 或 `[{label, stack:[[value, color, name]], tip}]` |
| `showTip(html, event)`, `moveTip(event)`, `hideTip()` | 滑鼠提示框 |
| `csvDownload(filename, rows, [[key, 標題]])` | 下載 UTF-8 BOM CSV（Excel 可直接開） |

### 狀態

| 名稱 | 說明 |
|---|---|
| `prefs`、`savePrefs(patch)` | 網站偏好（`runtime/gui/preferences.json`） |
| `ui(key, fallback)`、`setUi(key, value)` | 模組自己的畫面選擇，存在偏好的 `ui` 命名空間，以 key 合併。**所有畫面選擇都要用這個記住** |
| `page` | 目前頁面：`live`、`maxqty`、`research`、`workspace`、`trades`、`users` |
| `mode` | `'short'` 或 `'long'`（與回測紀錄共用） |
| `results` | 目前回測結果 `{mode, snapshot, history:{cards, current}, summary, overview}` |
| `strategy` | 策略工作區 `{path, name, hash, classes, order}` |
| `progress` | 回測進度（`/api/bt/state` 的 `progress`） |
| `onResults(fn)` | 快照、選取的紀錄或短線／長線改變時呼叫 |
| `onTheme(fn)` | 深色／淺色切換時呼叫（圖表要重畫） |
| `refreshResults()` | 改動快照後重新讀取 |

### 註冊

| 名稱 | 說明 |
|---|---|
| `registerTab(key, label, {el, show(payload), hide()})` | ② 右側分析分頁。`key` 為 `rolling` 或 `validation`；`el` 要自行加進 `#wsModules` |
| `registerPage(name, {el, show(payload), hide()})` | ① `research` 或 ③ `trades` 整頁。`el` 用 `#pg-research` 或 `#pg-trades` |
| `registerPerfChart(key, label, help, render(el, ctx, controlsEl))` | ② 績效圖表的額外圖表。`ctx` 為 `{mode, results, data, colors, benchmark}`；回傳 `{remove()}` 或 `{timeChart}`（加入時間軸連動） |
| `registerSettings(open)` | 頁首齒輪按鈕的動作 |

### 跨頁導覽：`go(target, payload)`

`target` 為 `'workspace:<分頁>'`、`'trades'` 或 `'research'`。目標模組的 `show(payload)` 會收到 `payload`。

| 來源 → 目標 | payload |
|---|---|
| 統計（特徵關聯）、交易抽屜 → `trades` | `{conditions:[{field, op, value, upper?}], view:'走勢與進出場'\|'特徵關聯'\|'持倉拆解', scope?:'全部篩選結果', origin:{run, mode, period, reason, section}}` |
| 統計（參數測試）→ `workspace:validation` | `{seed:{kind:'建倉'\|'加碼'\|'停損'\|'停利', code:'c3'}}` |
| 策略驗證 → `trades` | `{trial:{experiment, key, label}}`：③ 改顯示這次驗證試驗的結果，並提供「← 回到策略驗證」 |
| ③ 回到策略驗證 → `workspace:validation` | `{returnFromTrial:true}` |
| 欄位研究匯出 → `workspace:overview` | `{reload:true}` |

`conditions` 的 `op` 與回測平台 `filters.py` 相同（`等於`、`介於`…）。

### 策略編輯器：`editor`

`classes()`（含未儲存的草稿）、`saved()`、`set(name, text)`、`focus(name)`、`save()`、`reload()`、`dirty()`、`run({fresh, holdout, mode})`。

## 後端

### `gui/routes/_common.py`

`bench()` 回傳 `Workbench`；另有 `check_mode(mode)`、`await body_of(request)`、`call(fn, ...)`（`ValueError` 轉成 400）。

### `gui/workbench/service.py` 的 `Workbench`

- `paths()` → `(workspace, snapshot)`
- `mode()`、`history_limit()`、`thresholds()`
- `header()`：快照標頭，不含 K 棒
- `selected_result(mode)` → `(data, baseline)`。`data` 與 Streamlit 版的 `data` 相同：`Records`、`Summary`、`created_at`、`mode`、`bars_file`…
- `snapshot_version()`
- `_cached(key_tuple, build)`：依快照版本快取計算結果
- `worker()`：共用的 `BacktestWorker`（約佔 13GB 記憶體，只能有一個）
- `queue`、`writes`、`submit(...)`、`progress()`

K 棒檔讀取請比照 `Workbench._price`：`Path(snapshot).parent / data['bars_file']`，以 pickle 讀取並依檔案識別快取。

## 後續補充的共用介面

- `GUI.refreshTheme()`：外觀 (配色) 改變後，重畫依主題著色的圖表；會觸發 `GUI.onTheme` 的回呼。
- `GUI.editor.ace`、`GUI.editor.session(name)`、`GUI.editor.current`、`GUI.editor.onLoad(fn(strategy, forced))`：
  Ace 編輯器、各類別的 EditSession、目前類別；onLoad 在策略腳本載入 (含重新載入) 後呼叫。
- `GUI.editor.set(name, text)` 以 `doc.setValue` 替換，替換會留在復原紀錄裡 (Ctrl+Z 可回到替換前)。
- 後端快取釋放：`from gui.workbench.settings import register_cache_release`，模組載入時
  `register_cache_release(fn)`；按「釋放回測快取」且釋放成功時呼叫 `fn()`。① ③ 與交易抽屜已登記。
- K 棒共用：① `research()._bars_payload(path)` 是唯一常駐的一份 K 棒；其他模組先用
  `gui.workbench.research.cached_bars(path)` 取用已載入的那份，取不到才自行暫時讀取，用完即釋放。
- 績效圖表順序：`GET/PUT /api/bt/perf-order`，與舊版回測平台共用 `performance_order` 偏好；
  圖表標題左側 ⠿ 拖曳或 Alt+↑↓ 調整。
- 導覽 payload 補充：`workspace:statistics` 可帶 `{returnFrom:'trades', section, origin}`，返回後捲回原區塊；
  `workspace:validation` 可帶 `{research:{workspace, field, scale, program, names, conditions, match}}`，
  `program` 為 `{kind:'formula', code}` 或 `{kind:'python', functions, assignments, names}`。
- 表格對齊 (app.css 全站共用，範圍 `#ws`、`#pg-research`、`#pg-trades`、設定對話框 `.bts`，以及掛在 body 上、
  自行加上 `class="bt-area"` 的抽屜／浮動視窗)：`th` 一律置中；`td` 預設置中 (`td.n` 也置中)；
  **金額欄 (損益、價格、資金、手續費…) 的 `td` 加 `class="money"` 靠右**，可與 `n`、`up`/`down` 並用。
  規則用 `:where()` 不增加權重，模組自己更特定的表格規則仍會覆寫，不要再寫 th/td 的 text-align:left/right。
  即時監控頁 (`#live`) 不受影響，`td.n` 在那裡仍靠右。
- 設定對話框的錯誤：`POST /api/bt/settings`、`/api/bt/settings/roundness`、`/api/bt/settings/appearance` 失敗時回傳
  400 `{detail, field}`，`field` 為表單欄位 (`workspace_path`、`snapshot_path`、`history_limit`、`loss_threshold_pct`、
  `drawdown_threshold_pct`、`fee`、`tax_pct`、`slippage`、`account_name`、`start_date`、`end_date`、`roundness`) 或 null；
  後端為 `gui.workbench.settings.SettingsError(message, field)` (ValueError 子類別)。
- `GUI.focusField(target, message)`：阻擋訊息跳到欄位。`target` 為元素或 CSS 選擇器 (取第一個看得見的)；
  展開所在的 `<details>`、捲到畫面中央、框出 (`.field-flash`) 並聚焦；`message` 有給時以錯誤 toast 顯示。
  欄位在隱藏的分頁裡時，先切到該分頁再呼叫。
- 期權獲利曲線模擬 (`payoff`)：`registerPage('payoff', …)`，頁面容器 `#pg-payoff`，側邊選單在「盤中即時監控」組。
  `GUI.account` 為頁首目前選的交易帳號。API：`GET /api/payoff/delta/dates`、`GET /api/payoff/delta?date=`、
  `POST /api/payoff/delta/download`、`GET|POST /api/payoff/positions` (POST 另開 `gui/workbench/payoff_query.py`
  程序登入 API 查庫存，查完登出；結果暫存在 `runtime/gui/payoff/<帳號>.json`，GET 讀暫存)。Delta 檔讀 `{DATA_PATH}/option-delta/`，測試可用環境變數
  `GUI_DATA_PATH` 改資料根目錄。
- 市場資訊 › 選擇權 (`options`)：`registerPage('options', …)`，容器 `#pg-options`。API：`GET /api/market/options/dates`
  (`{delta:[{version:'YYYY-MM-DD HH:MM', …}], oi:[{date, oi, pcr}]}`；Delta 一天公布兩次，每版另存 `YYYY-MM-DD-delta-HHMM.csv`)、
  `GET /api/market/options?delta=<版本>&oi=<日期>` (Delta + 未平倉合併，rows 為 `[履約價, 買權OI, 買權Δ, 賣權Δ, 賣權OI]`)、
  `POST /api/market/options/download {kind:'delta'|'oi'}`、`GET /api/market/pcr` (DB put_call_ratio 最新一筆，頁首行情列使用)、
  `GET /api/market/pcr/history` (`rows:[[日期, 買權未平倉, 賣權未平倉, P/C Ratio]]`)。
  Delta 版本與未平倉／P/C 日期分開選；選未平倉／P/C 日期時 Delta 跳到該天最新一版。
  未平倉量讀 `{DATA_PATH}/option-liquidity/`。期權獲利曲線模擬的查詢程序用獨立的 `SJ_HOME_PATH=~/.shioaji_gui` (路徑須為 ASCII)
  且 `force_refresh=True` 登入，不沿用交易程式的 token。
