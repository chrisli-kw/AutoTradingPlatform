'''FastAPI 網站：靜態前端 + JSON API + SSE 即時推送

- 只監聽 127.0.0.1；檢查 Host 標頭 (防 DNS rebinding)；會改變狀態的 API 需帶頁面內的 token (防跨站請求)
- 盤中資料來自 runtime/<帳號>/ 的檔案，每秒檢查是否更新，有變動才推送
- 所有網頁都關閉一段時間後 (SSE 連線歸零)，結束回測平台與網站本身；交易程式不受影響
'''
import json
import time
import asyncio
import logging
import secrets
import threading
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import core, db
from .core import runtime

STATIC = Path(__file__).resolve().parent / 'static'
ACE = core.PROJECT / 'trader' / 'backtester' / 'frontend' / 'static' / 'editor' / 'vendor'
TOKEN = secrets.token_urlsafe(24)
ALLOWED_HOSTS = {'127.0.0.1', 'localhost'}


class Lifecycle:
    '''追蹤開著的網頁數；歸零超過寬限時間就關閉網站'''

    def __init__(self, grace: float, startup_grace: float):
        self.grace = grace
        self.startup_grace = startup_grace
        self.clients = 0
        self.ever_connected = False
        self.empty_since = time.monotonic()
        self.lock = threading.Lock()
        self.on_idle = None
        self.enabled = True

    def connect(self):
        with self.lock:
            self.clients += 1
            self.ever_connected = True

    def disconnect(self):
        with self.lock:
            self.clients = max(0, self.clients - 1)
            if not self.clients:
                self.empty_since = time.monotonic()

    def idle(self) -> bool:
        with self.lock:
            if not self.enabled or self.clients:
                return False
            limit = self.grace if self.ever_connected else self.startup_grace
            return time.monotonic() - self.empty_since > limit


def create_app(lifecycle: Lifecycle) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount('/static', StaticFiles(directory=STATIC), name='static')
    app.mount('/vendor/ace', StaticFiles(directory=ACE), name='ace')
    db_accounts = {'list': [], 'loaded': False}

    def load_db_accounts():
        db_accounts['list'] = db.user_accounts()
        db_accounts['loaded'] = True

    threading.Thread(target=load_db_accounts, daemon=True).start()

    def accounts() -> list[str]:
        return sorted(set(core.config_accounts()) | set(core.runtime_accounts()) | set(db_accounts['list']))

    def check_account(account: str) -> str:
        if account not in accounts():
            raise HTTPException(404, '找不到帳號')
        return account

    @app.middleware('http')
    async def guard(request: Request, call_next):
        host = (request.headers.get('host') or '').rsplit(':', 1)[0].strip('[]')
        if host not in ALLOWED_HOSTS:
            return PlainTextResponse('forbidden host', status_code=403)
        if request.method not in ('GET', 'HEAD') and request.headers.get('x-gui-token') != TOKEN:
            return PlainTextResponse('missing token', status_code=403)
        response = await call_next(request)
        response.headers.setdefault('Cache-Control', 'no-store')
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        return response

    @app.get('/api/token')
    def token():
        '''網站重新啟動後，已開著的頁面用這裡取得新的驗證碼 (只有同源頁面讀得到，與 index.html 內嵌的相同)'''
        return {'token': TOKEN}

    @app.get('/', response_class=HTMLResponse)
    def index():
        html = (STATIC / 'index.html').read_text(encoding='utf-8')
        modules = sorted((STATIC / 'modules').glob('*.js'))
        styles = sorted((STATIC / 'modules').glob('*.css'))
        stamp = lambda path: path.stat().st_mtime_ns  # noqa: E731  檔案更新後瀏覽器重新下載
        html = html.replace('__GUI_MODULES__', '\n'.join(
            f'<script src="/static/modules/{path.name}?v={stamp(path)}"></script>' for path in modules))
        html = html.replace('__GUI_MODULE_STYLES__', '\n'.join(
            f'<link rel="stylesheet" href="/static/modules/{path.name}?v={stamp(path)}">' for path in styles))
        return html.replace('__GUI_TOKEN__', TOKEN)

    @app.get('/api/health', response_class=PlainTextResponse)
    def health():
        return 'ok'

    @app.get('/api/clients', response_class=PlainTextResponse)
    def clients():
        '''目前連線中的網頁數：啟動器據此判斷是否已有分頁，不再重複開新分頁'''
        return str(lifecycle.clients)

    @app.get('/api/bootstrap')
    def bootstrap():
        return {'prefs': core.load_prefs(), 'accounts': accounts(), 'strategies': core.strategy_names()}

    @app.put('/api/prefs')
    async def put_prefs(request: Request):
        values = await request.json()
        if not isinstance(values, dict):
            raise HTTPException(400, '格式錯誤')
        return core.save_prefs(values)

    # ------------------------------------------------------------ 交易程式控制
    @app.post('/api/trader/{account}/start')
    def start(account: str):
        ok, message = core.start_trader(check_account(account))
        return {'ok': ok, 'message': message}

    @app.post('/api/trader/{account}/command')
    async def command(account: str, request: Request):
        check_account(account)
        body = await request.json()
        name = body.get('command') if isinstance(body, dict) else None
        if name not in core.COMMANDS:
            raise HTTPException(400, '不支援的指令')
        core.send_command(account, name)
        return {'ok': True, 'message': {'pause': '已送出暫停指令', 'resume': '已送出恢復指令', 'stop': '已送出停止指令'}[name]}

    # ------------------------------------------------------------ 策略 max_qty
    @app.get('/api/maxqty')
    def get_max_qty(account: str):
        check_account(account)
        try:
            return {'available': db.available(), 'rows': db.list_max_qty(account), 'strategies': core.strategy_names()}
        except Exception as error:
            logging.exception('[gui] 讀取 max_qty 失敗')
            return JSONResponse({'available': False, 'rows': [], 'error': str(error)}, status_code=500)

    @app.post('/api/maxqty')
    async def post_max_qty(request: Request):
        body = await request.json()
        account = check_account(str(body.get('account') or ''))
        strategy, target = str(body.get('strategy') or '').strip(), str(body.get('target') or '').strip()
        market = str(body.get('market') or '')
        try:
            quantity = int(body.get('max_qty'))
        except (TypeError, ValueError):
            raise HTTPException(400, 'max_qty 需為整數')
        if not strategy or not target or market not in ('Futures', 'Stocks', 'Options') or quantity < 0:
            raise HTTPException(400, '請輸入策略、市場、標的與不小於 0 的 max_qty')
        row_id = body.get('id')
        try:
            row_id = None if row_id in (None, '') else int(row_id)
        except (TypeError, ValueError):
            raise HTTPException(400, 'id 格式錯誤')
        try:
            saved = await asyncio.to_thread(db.save_max_qty, account, strategy, market, target, quantity, row_id)
        except ValueError as error:
            raise HTTPException(409, str(error))
        if not saved:
            raise HTTPException(409, 'max_quantity_list 資料表尚未建立')
        core.send_command(account, 'update_max_qty', {'strategy': strategy, 'target': target, 'max_qty': quantity})
        return {'ok': True, 'message': f'已{"更新" if row_id is not None else "儲存"} {strategy} · {target} max_qty = {quantity}，並送出同步指令'}

    # ------------------------------------------------------------ 使用者專區
    @app.get('/api/users')
    def get_users():
        try:
            return {'available': db.available(), 'rows': db.list_users()}
        except Exception as error:
            logging.exception('[gui] 讀取 UserSettings 失敗')
            return JSONResponse({'available': False, 'rows': [], 'error': str(error)}, status_code=500)

    @app.put('/api/users')
    async def put_user(request: Request):
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, '格式錯誤')
        try:
            account = await asyncio.to_thread(db.save_user, body)
        except ValueError as error:
            raise HTTPException(400, str(error))
        threading.Thread(target=load_db_accounts, daemon=True).start()
        return {'ok': True, 'account': account, 'message': f'{account} 已儲存'}

    @app.delete('/api/users/{account}')
    async def remove_user(account: str):
        await asyncio.to_thread(db.delete_user, account)
        threading.Thread(target=load_db_accounts, daemon=True).start()
        return {'ok': True, 'message': f'{account} 已刪除'}

    # ------------------------------------------------------------ 使用者專區 → 排程 (爬蟲類 tasker，試用)
    @app.get('/api/schedule')
    async def get_schedule(status: int = 1):
        from . import schedule
        return await asyncio.to_thread(schedule.overview, bool(status))

    @app.put('/api/schedule/{key}')
    async def put_schedule(key: str, request: Request):
        from . import schedule
        body = await request.json()
        try:
            result = await asyncio.to_thread(schedule.update, key, body)
        except KeyError:
            raise HTTPException(404, '沒有這個排程')
        except ValueError as error:
            raise HTTPException(400, str(error))
        return {'ok': not result['error'], 'config': result['config'],
                'message': result['error'] or '已儲存並套用到工作排程器'}

    @app.post('/api/schedule/{key}/run')
    async def run_schedule(key: str):
        from . import schedule
        try:
            await asyncio.to_thread(schedule.run_now, key)
        except KeyError:
            raise HTTPException(404, '沒有這個排程')
        except Exception as error:
            raise HTTPException(409, f'無法啟動：{error}')
        return {'ok': True, 'message': '已請工作排程器立即執行'}

    # ------------------------------------------------------------ K 棒特徵 (疊圖)
    feature_cache = {}

    def kfeatures(account: str) -> dict:
        path = runtime._account_dir(account) / 'kfeatures.json'
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return {}
        cached = feature_cache.get(account)
        if not cached or cached[0] != mtime:
            cached = (mtime, runtime.read_live(account, 'kfeatures'))
            feature_cache[account] = cached
        return cached[1]

    # ------------------------------------------------------------ 程式啟動前的 K 棒 (即時圖往回看)
    history_cache = {}

    @app.get('/api/live/history')
    def live_history(account: str, target: str):
        check_account(account)
        path = runtime._account_dir(account) / 'kbars_history.json'
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return {'bars': [], 'days': 0}
        cached = history_cache.get(account)
        if not cached or cached[0] != mtime:
            cached = (mtime, runtime.read_live(account, 'kbars_history'))
            history_cache.clear()  # 只留一個帳號，避免佔記憶體
            history_cache[account] = cached
        data = cached[1]
        started = (runtime.read_live(account, 'session') or {}).get('started_at')  # 監控程式啟動時間：圖表預設從這裡開始顯示
        return {'bars': (data.get('bars') or {}).get(target) or [], 'days': data.get('days', 0), 'started_at': started,
                'session_open': data.get('session_open'), 'updated_at': data.get('updated_at')}

    # 開盤前的特徵 (各週期，交易程式每個時段寫一次 kfeatures_history.pkl)；只留一個帳號
    feature_history_cache = {}

    def feature_history(account: str) -> dict:
        path = runtime._account_dir(account) / 'kfeatures_history.pkl'
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return {}
        cached = feature_history_cache.get(account)
        if not cached or cached[0] != mtime:
            import pandas as pd
            try:
                cached = (mtime, pd.read_pickle(path))
            except Exception:
                logging.exception('kfeatures_history.pkl 讀取失敗')
                return {}
            feature_history_cache.clear()
            feature_history_cache[account] = cached
        return cached[1] if isinstance(cached[1], dict) else {}

    def feature_freqs(data: dict) -> dict:
        '''各週期可選的特徵欄位；1 分 K 在最上層 (舊格式)'''
        out = {'1T': data.get('columns') or []}
        for freq, item in (data.get('freqs') or {}).items():
            out[freq] = item.get('columns') or []
        return out

    @app.get('/api/live/features')
    def live_features(account: str, target: str, names: str = '', freq: str = '1T'):
        check_account(account)
        data = kfeatures(account)
        table = data if freq == '1T' else (data.get('freqs') or {}).get(freq)
        if table is None:   # 交易程式沒有這個週期的 K 棒表：用 1 分 K 的值 (網頁取每根最後一分鐘)
            table, freq = data, '1T'
        series = (table.get('data') or {}).get(target) or {}
        wanted = [name for name in names.split(',') if name][:12]
        values = series.get('v') or {}
        t = list(series.get('t') or [])
        v = {name: list(values[name]) for name in wanted if name in values}
        # 接上開盤前的特徵，讓疊圖跟歷史 K 棒一起往回畫
        older = feature_history(account).get(freq)
        if older is not None and len(older) and v:
            rows = older[older['name'] == target]
            if len(rows):
                first = t[0] if t else None
                if first is not None:
                    rows = rows[rows['t'] < first]
                t = rows['t'].astype('int64').tolist() + t
                for name in v:
                    past = rows[name].astype('float64').round(6) if name in rows.columns else None
                    v[name] = ([None if x != x else float(f'{x:.6g}') for x in past.tolist()] if past is not None
                               else [None] * len(rows)) + v[name]
        return {'updated_at': data.get('updated_at'), 'freq': freq, 't': t, 'v': v}

    # ------------------------------------------------------------ 策略編輯 & 測試
    def bench():
        from .workbench.service import workbench
        return workbench()

    def bt_call(function, *args):
        try:
            return function(*args)
        except ValueError as error:
            raise HTTPException(400, str(error))

    def check_mode(mode: str) -> str:
        if mode not in ('short', 'long'):
            raise HTTPException(400, 'mode 須為 short 或 long')
        return mode

    async def body_of(request: Request) -> dict:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, '格式錯誤')
        return body

    @app.get('/api/bt/strategy')
    def bt_strategy():
        return bt_call(bench().read_strategy)

    @app.put('/api/bt/strategy')
    async def bt_save(request: Request):
        body = await body_of(request)
        classes = body.get('classes')
        if not isinstance(classes, dict) or not all(isinstance(v, str) for v in classes.values()):
            raise HTTPException(400, '格式錯誤')
        digest = await asyncio.to_thread(bt_call, bench().save_strategy, classes, str(body.get('hash') or ''))
        return {'ok': True, 'hash': digest, 'message': '策略已儲存'}

    @app.get('/api/bt/state')
    def bt_state():
        w = bench()
        return {'mode': w.mode(), 'progress': w.progress(), 'snapshot': w.snapshot_version(),
                'holdout': w.holdout_boundaries(), 'custom': w.custom_period()}

    @app.get('/api/bt/results')
    def bt_results(mode: str, period: str = 'trade'):
        w = bench()
        check_mode(mode)
        return {'mode': mode, 'snapshot': w.snapshot_version(), 'history': w.history(mode),
                'summary': w.summary(mode, period), 'overview': w.overview(mode)}

    @app.get('/api/bt/summary')
    def bt_summary(mode: str, period: str = 'trade'):
        return bench().summary(check_mode(mode), period)

    @app.get('/api/bt/statistics')
    def bt_statistics(mode: str, year: int = 0, month: int = 0, exit: bool = False, subset: str = ''):
        return bench().statistics(check_mode(mode), year or None, month or None, exit, subset) or {'empty': True, 'none': True}

    @app.get('/api/bt/trades')
    def bt_trades(mode: str, column: str, reason: str, year: int = 0, month: int = 0):
        result = bench().reason_trades(check_mode(mode), column, reason, year or None, month or None)
        if result is None:
            raise HTTPException(400, '查無回測紀錄')
        return result

    @app.get('/api/bt/performance')
    def bt_performance(mode: str, stat: str = '中位數', add: bool = False, loss: bool = False, product: str = '',
                       period: str = 'trade'):
        return bench().performance(check_mode(mode), stat, add, loss, product or None, period) or {'empty': True, 'none': True}

    @app.put('/api/bt/mode')
    async def bt_mode(request: Request):
        mode = check_mode(str((await body_of(request)).get('mode')))
        bench().set_mode(mode)
        return {'ok': True, 'mode': mode}

    @app.put('/api/bt/custom-period')
    async def bt_custom_period(request: Request):
        body = await body_of(request)
        custom = await asyncio.to_thread(bt_call, bench().set_custom_period, bool(body.get('on')),
                                         str(body.get('start') or ''), str(body.get('end') or ''))
        return {'ok': True, **custom}

    @app.post('/api/bt/run')
    async def bt_run(request: Request):
        body = await body_of(request)
        mode = check_mode(str(body.get('mode')))
        message = await asyncio.to_thread(bt_call, bench().submit, mode, bool(body.get('fresh')), bool(body.get('holdout')))
        return {'ok': True, 'message': message or ('重新初始化並回測已送出' if body.get('fresh') else '回測已送出')}

    @app.post('/api/bt/stop')
    def bt_stop():
        bench().stop()
        return {'ok': True, 'message': '已送出停止指令'}

    @app.post('/api/bt/select')
    async def bt_select(request: Request):
        body = await body_of(request)
        await asyncio.to_thread(bt_call, bench().select, check_mode(str(body.get('mode'))), str(body.get('id') or ''))
        return {'ok': True}

    @app.post('/api/bt/benchmark')
    async def bt_benchmark(request: Request):
        body = await body_of(request)
        await asyncio.to_thread(bt_call, bench().set_benchmark, str(body.get('id') or ''))
        return {'ok': True, 'message': '已設為 Benchmark'}

    @app.post('/api/bt/mark')
    async def bt_mark(request: Request):
        body = await body_of(request)
        await asyncio.to_thread(bt_call, bench().mark, str(body.get('id') or ''), bool(body.get('marked')))
        return {'ok': True, 'message': '已標記回測紀錄' if body.get('marked') else '已取消標記'}

    @app.post('/api/bt/delete')
    async def bt_delete(request: Request):
        body = await body_of(request)
        await asyncio.to_thread(bt_call, bench().delete, str(body.get('id') or ''))
        return {'ok': True, 'message': '已刪除這筆回測紀錄'}

    # ------------------------------------------------------------ 功能模組的 API (gui/routes/*.py 的 router)
    import importlib
    import pkgutil
    from . import routes
    for info in pkgutil.iter_modules(routes.__path__):
        if not info.name.startswith('_'):
            app.include_router(importlib.import_module(f'{routes.__name__}.{info.name}').router)

    # ------------------------------------------------------------ 即時推送
    @app.get('/api/stream')
    async def stream(request: Request, account: str = ''):
        if account and account not in accounts():
            account = ''

        async def events():
            lifecycle.connect()
            try:
                # 網站重啟後，已開著的分頁 1 秒內重新連線 (啟動器靠連線數判斷是否已有分頁)
                yield 'retry: 1000\n\n'
                async for chunk in live_events(request, account):
                    yield chunk
            finally:
                lifecycle.disconnect()

        return StreamingResponse(events(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})

    def sidebar_summary() -> dict:
        summary = {}
        for name in accounts():
            status = runtime.read_status(name)
            summary[name] = {'status': status.get('status', ''), 'active': core.is_active(name, status)}
        return summary

    async def live_events(request: Request, account: str):
        mtimes, day = {}, None
        events_tail = log_tail = None
        last_meta = last_ping = 0.0
        if account:
            log_tail = core.FileTail(core.log_path(account), initial_lines=400)
        while not await request.is_disconnected():
            now = time.monotonic()
            out = []
            if now - last_meta >= 2:
                last_meta = now
                out.append({'type': 'meta', 'accounts': sidebar_summary()})
            if account:
                status = None
                for name in ('status', 'account', 'kbars'):
                    path = runtime._account_dir(account) / f'{name}.json'
                    try:
                        mtime = path.stat().st_mtime_ns
                    except OSError:
                        mtime = None
                    if mtime != mtimes.get(name):
                        mtimes[name] = mtime
                        data = runtime.read_live(account, name)
                        if name == 'status':
                            status = data
                            data = {**data, 'active': core.is_active(account, data)}
                        out.append({'type': name, 'data': data})
                path = runtime._account_dir(account) / 'kfeatures.json'
                try:
                    mtime = path.stat().st_mtime_ns
                except OSError:
                    mtime = None
                if mtime != mtimes.get('kfeatures'):
                    mtimes['kfeatures'] = mtime
                    data = await asyncio.to_thread(kfeatures, account) if mtime else {}
                    out.append({'type': 'kfeatures', 'updated_at': data.get('updated_at'), 'columns': data.get('columns') or [],
                                'freqs': feature_freqs(data)})
                status = status or runtime.read_status(account)
                if now - mtimes.get('_active_at', 0) >= 5:
                    # heartbeat 逾時或 process 結束時，即使檔案沒變也要更新狀態燈
                    mtimes['_active_at'] = now
                    out.append({'type': 'active', 'active': core.is_active(account, status)})
                trading_day = status.get('trading_day') or time.strftime('%Y-%m-%d')
                if trading_day != day:
                    day = trading_day
                    events_tail = core.FileTail(runtime.events_path(account, day), initial_lines=5000)
                lines, reset = events_tail.read()
                if lines or reset:
                    rows = []
                    for line in lines:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            continue
                    out.append({'type': 'events', 'reset': reset, 'day': day, 'rows': rows})
                lines, reset = log_tail.read()
                if lines or reset:
                    out.append({'type': 'log', 'reset': reset, 'lines': lines})
            if out:
                yield ''.join(f'data: {json.dumps(item, ensure_ascii=False, separators=(",", ":"))}\n\n' for item in out)
                last_ping = now
            elif now - last_ping >= 15:
                last_ping = now
                yield ': ping\n\n'
            await asyncio.sleep(1)

    return app
