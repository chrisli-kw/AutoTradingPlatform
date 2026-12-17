'''策略編輯 & 測試：工作區、回測佇列、回測紀錄與績效摘要

回測在常駐的 BacktestWorker 子程序執行 (與 Streamlit 版相同的引擎與特徵快取)；
這裡持有佇列與背景快照寫入，網頁以輪詢 /api/bt/state 取得進度。
'''
import math
import threading
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ..core import PROJECT

BACKTESTER = PROJECT / 'trader' / 'backtester'


def _install_paths():
    import sys
    if str(BACKTESTER) not in sys.path:
        sys.path.insert(0, str(BACKTESTER))
    import module_paths  # noqa: F401  把回測平台的模組資料夾放上 sys.path


_install_paths()

import pandas as pd  # noqa: E402

import data as bt_data  # noqa: E402
import workspace as bt_workspace  # noqa: E402
import preferences as bt_prefs  # noqa: E402
from result_statistics import (record_baseline, comparison_baseline, risk_counts, summary_changes,  # noqa: E402
                               summary_deltas, is_highest_profit, record_equity, equity_comparable)

SUMMARY_LABELS = {
    'TotalProfit': '回測總損益', 'NetProfit': '扣成本淨損益', 'WinRate': '勝率', 'ProfitRatio': '盈虧比',
    'TotalTrade': '回測交易筆數', 'EquityMDD': '權益 MDD', 'LossBelowThreshold': '虧損 < -{loss}%',
    'DrawdownEpisodes': 'MDD < {drawdown}%',
}
SUMMARY_HELP = {
    'TotalProfit': '全部平倉交易的損益點數 × 口數加總，未扣手續費、稅與滑價。與 Benchmark 比較策略邏輯本身的改變。',
    'NetProfit': '以每點金額（StrategyConfig.multipler）換算成金額後，扣除手續費、交易稅與滑價的淨損益。',
    'WinRate': '獲利筆數 ÷ 全部平倉筆數（每個 FIFO 出場批次算一筆）。勝率要和盈虧比一起看。',
    'ProfitRatio': '平均獲利 ÷ 平均虧損的絕對值。勝率 × 盈虧比 > 1 − 勝率 時期望值才為正。',
    'TotalTrade': '平倉成交明細筆數。筆數少時勝率與盈虧比的抽樣誤差大。',
    'EquityMDD': '全站統一的回撤定義。逐根 K 棒的權益（已實現 + 未實現，未實現虧損用 K 棒低點／空單用高點計價）從高點到低點的最大回落，'
                 '已扣成本；高點取之前各根收盤權益的最高值（不低於資金）。百分比以「保證金 margin × 最大持倉口數」為資金分母；'
                 '超過 -100% 代表實盤需要比此資金更多的錢才撐得住。逐筆為逐根 1 分 K 的官方值；切換計算週期時改用該週期的權益 K 棒計算。',
    'LossBelowThreshold': '出場價 ÷ 進場價 低於 1 − 門檻% 的成交明細筆數（以價格比例計算，多單代表跌幅超過門檻出場），用來找出單筆大虧。門檻在「設定」調整。',
    'DrawdownEpisodes': '權益 MDD 定義下，從高點回落超過門檻（% 資金）的回撤事件次數：回到前高才算結束一次，未回復的末段也計入。'
                        '隨計算週期切換；沒有權益資料的舊紀錄顯示「—」，重新回測後才有。',
}
STAGES = {'setup': '初始化工作區', 'cache': '載入本機特徵快取', 'features': '載入資料／準備特徵',
          'simulation': '策略模擬', 'result_processing': '整理回測結果', 'saving': '儲存回測結果',
          'result_ready': '回測完成 · 更新分析結果'}


def fmt_value(value):
    if value is None:
        return '—'
    try:
        number = Decimal(str(value).replace(',', ''))
        if not number.is_finite():
            return '—'
        text = format(number, ',f')
        return text.rstrip('0').rstrip('.') if '.' in text else text
    except (InvalidOperation, ValueError):
        return str(value)


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


class SnapshotWrites:
    '''背景快照寫入的登記 (不依賴 Streamlit)'''

    def __init__(self):
        self.jobs = {}
        self.lock = threading.Lock()

    def register(self, save_id, job):
        with self.lock:
            self.jobs[save_id] = job

    def for_path(self, path):
        with self.lock:
            return {key: job for key, job in self.jobs.items() if job['path'] == path}

    def reconcile(self):
        finished = {}
        with self.lock:
            for key, job in list(self.jobs.items()):
                status = job['worker'].snapshot_save(key)
                if not status['pending']:
                    finished[key] = status
                    del self.jobs[key]
        return finished


class Workbench:
    def __init__(self):
        from simulation_queue import BacktestQueue
        self.writes = SnapshotWrites()
        self.queue = BacktestQueue(self.writes)
        self._worker = None
        self._lock = threading.Lock()
        self._snapshot_cache = (None, None)
        self.notices = []

    # ------------------------------------------------------------ 設定
    @staticmethod
    def paths():
        saved = bt_prefs.load_source_paths()
        from strategy_loader import DEFAULT_STRATEGY
        workspace = Path(saved.get('workspace_path') or DEFAULT_STRATEGY).expanduser().resolve()
        snapshot = Path(saved.get('snapshot_path') or bt_data.DEFAULT_SNAPSHOT).expanduser().resolve()
        return workspace, snapshot

    @staticmethod
    def history_limit():
        return bt_prefs.load_history_limit(5) or 5

    @staticmethod
    def thresholds():
        values = bt_prefs.load_risk_thresholds()
        return float(values['loss_threshold_pct']), float(values['drawdown_threshold_pct'])

    @staticmethod
    def mode():
        mode = bt_prefs.load_filter_preferences('shared-mode').get('mode', 'short')
        return mode if mode in ('short', 'long') else 'short'

    @staticmethod
    def set_mode(mode):
        if mode not in ('short', 'long'):
            raise ValueError('mode 須為 short 或 long')
        bt_prefs.save_filter_preferences('shared-mode', {'mode': mode})

    @staticmethod
    def custom_period():
        '''長線的「自訂期間」：開啟時長線回測只跑 data_long 中這段期間 (沿用已算好的特徵)'''
        saved = bt_prefs.load_filter_preferences('shared-custom-period') or {}
        return {'on': bool(saved.get('on')), 'start': str(saved.get('start') or ''), 'end': str(saved.get('end') or '')}

    @staticmethod
    def set_custom_period(on, start, end):
        from preferences import _period_bound
        start, end = _period_bound(start, '自訂起始日期'), _period_bound(end, '自訂結束日期')
        if start and end and start > end:
            raise ValueError('自訂起始日期不可晚於結束日期')
        if on and not (start or end):
            raise ValueError('請輸入自訂起始日期或結束日期')
        bt_prefs.save_filter_preferences('shared-custom-period', {'on': bool(on), 'start': start, 'end': end})
        return {'on': bool(on), 'start': start, 'end': end}

    def worker(self):
        from worker import BacktestWorker
        with self._lock:
            if self._worker is None:
                self._worker = BacktestWorker()
            return self._worker

    def close(self):
        try:
            self.queue.stop(self.paths()[1])
        except Exception:
            pass
        if self._worker is not None:
            self._worker.close()

    # ------------------------------------------------------------ 策略工作區
    def read_strategy(self):
        workspace, _ = self.paths()
        _, _, digest, classes = bt_workspace.read_workspace(workspace)
        return {'path': str(workspace), 'name': workspace.name, 'hash': digest, 'classes': classes,
                'order': list(bt_workspace.STRATEGY_CLASSES)}

    def save_strategy(self, classes, expected_hash):
        '''儲存五個策略區塊；語法錯誤指出類別與行號 (網頁據此跳到該分頁與該行)'''
        import ast
        workspace, _ = self.paths()
        for name in bt_workspace.STRATEGY_CLASSES:
            code = classes.get(name)
            if not isinstance(code, str):
                continue
            offset = code[:len(code) - len(code.lstrip())].count('\n')
            try:
                ast.parse(code.strip())
            except SyntaxError as error:
                raise ValueError(f'{name} 第 {(error.lineno or 1) + offset} 行語法錯誤：{error.msg}') from None
        try:
            return bt_workspace.save_workspace(workspace, classes, expected_hash)
        except SyntaxError as error:
            raise ValueError(f'策略腳本第 {error.lineno or "?"} 行語法錯誤：{error.msg}') from None
        except OSError as error:
            raise ValueError(f'策略腳本未儲存：{error}') from None

    # ------------------------------------------------------------ 執行回測
    def _custom_run_period(self, mode):
        custom = self.custom_period()
        return [custom['start'], custom['end']] if mode == 'long' and custom['on'] else None

    def submit(self, mode, fresh=False, holdout=False):
        workspace, snapshot = self.paths()
        options = dict(mode=mode, fresh_data=bool(fresh), history_limit=self.history_limit(),
                       preview_thresholds=self.thresholds(),
                       evaluation=bt_prefs.run_evaluation(mode, holdout, self._custom_run_period(mode)))
        message = None
        worker = self.worker()
        try:
            source = workspace.read_bytes()
        except OSError as error:
            raise ValueError(f'無法讀取策略腳本：{error}') from None
        if holdout:
            uses = bt_prefs.count_holdout_use(mode)
            message = f'保留期回測已送出（{mode} 第 {uses} 次使用保留期）。這筆結果不會自動成為 Benchmark。'
        self._observe_outcome()  # 先記下目前的結果，這次回測完成時才認得出是新的
        self.queue.submit(workspace, snapshot, worker, options, source)
        if mode != self.mode():
            self.set_mode(mode)
        return message

    def stop(self):
        self.queue.stop(self.paths()[1])

    def _observe_outcome(self):
        '''本工作區的回測完成時，該模式改回顯示最新一筆 (清掉先前選取的舊紀錄)。
        否則選取的舊紀錄要等到被保存上限淘汰 (預設 5 次) 後，畫面才會跳到新紀錄。'''
        workspace, snapshot = self.paths()
        outcome = self.queue.view(snapshot)[2]
        observed = self.__dict__.setdefault('_observed', {})
        key = (str(workspace), str(snapshot))
        identifier = outcome.get('id') if outcome else None
        if key not in observed or identifier == observed[key]:
            observed[key] = identifier
            return
        observed[key] = identifier
        mode = outcome.get('mode')
        clearing, _ = self.queue.history_changes(snapshot)
        if outcome.get('profile') and str(outcome.get('workspace')) == str(workspace) and mode in ('short', 'long') \
                and mode not in clearing and bt_prefs.load_result_selections(workspace, snapshot).get(mode) is not None:
            bt_prefs.save_result_selection(workspace, snapshot, mode, None)

    def progress(self):
        _, snapshot = self.paths()
        self._observe_outcome()
        state, queued, outcome = self.queue.view(snapshot)
        profile = (outcome or {}).get('profile') or {}
        for save_id, status in self.writes.reconcile().items():
            if status.get('error'):
                self.notices.append(f"回測已完成，但無法儲存快照：{status['error']}")
            elif profile.get('save_id') == save_id and 'timings' in profile:
                profile['timings']['snapshot_save'] = status.get('seconds', 0.)  # 與舊版相同，補上「快照儲存」耗時
        info = {'running': bool(state), 'queued': queued, 'fraction': 0.0, 'label': '', 'error': None,
                'outcome_id': outcome.get('id') if outcome else None, 'saving': bool(self.writes.for_path(snapshot))}
        if state:
            stage = state.get('stage')
            label = STAGES.get(stage, stage)
            current, total = state.get('current'), state.get('total')
            elapsed = state.get('elapsed', 0) or 0
            from time import perf_counter
            now = perf_counter()
            age = max(0.0, now - state.get('reported_at', now))  # 與舊版相同：距上次進度回報的秒數
            if current is not None and total:
                fraction = min(1.0, current / total)
                rate = current / elapsed if elapsed > 0 else 0
                remaining = f'{(total - current) / rate:,.1f} 秒' if rate else '計算中'
                detail = f'上次進度回報於 {age:,.1f} 秒前' if age > .75 else f'{rate:,.0f} 筆/秒 ｜ 預估剩餘 {remaining}'
                info['fraction'] = fraction
                info['label'] = f'{label} · {fraction:.1%} · {current:,}/{total:,} ｜ 已用 {elapsed + age:,.1f} 秒 ｜ {detail}'
            else:
                info['fraction'] = 1.0 if stage in ('result_processing', 'result_ready', 'saving') else 0.0
                info['label'] = f"{label}… ｜ 已用 {(state.get('wall_elapsed', 0) or 0) + age:,.1f} 秒"
            info['mode'] = state.get('mode')
            info['preview'] = self.preview_summary(state)
        elif outcome:
            if outcome.get('profile'):
                info['fraction'] = 1.0
                info['label'] = f"回測完成 · 總耗時 {outcome['profile']['timings']['request_total']:,.2f} 秒"
            elif outcome.get('stopped'):
                info['label'] = '已停止回測 · 保留既有結果與已完成的特徵快取'
            else:
                info['label'] = '回測未完成，保留前次成功快照'
            info['error'] = outcome.get('error')
            info['log'] = (outcome.get('log') or '')[-6000:] if outcome.get('error') else ''
        if queued:
            info['label'] = f"{info['label'] or '等待執行'} ｜ 回測排隊 · {queued} 筆"
        info['notices'], self.notices = self.notices, []
        return info

    # ------------------------------------------------------------ 快照與紀錄
    def header(self):
        '''快照的標頭 (含各次回測的 Summary 與 Records，不含 K 棒)；檔案沒變就沿用'''
        _, snapshot = self.paths()
        identity = bt_data.snapshot_identity(snapshot)
        if identity is None:
            return self._with_pending(snapshot, None, None)
        cached_identity, payload = self._snapshot_cache
        if cached_identity != (str(snapshot), identity):
            payload = bt_data.load_snapshot(snapshot, include_bars=False)
            self._snapshot_cache = ((str(snapshot), identity), payload)
        payload = self._with_pending(snapshot, identity, payload)
        clearing, _ = self.queue.history_changes(snapshot)
        if payload and clearing:
            # 與舊版 visible_snapshot 相同：清除進行中，列表只顯示保留的 Benchmark
            history = [item for item in bt_data.snapshot_history_entries(payload)
                       if item.get('mode', 'short') not in clearing]
            history.extend({**keeper, 'marked': True, 'new_record': True} for keeper in clearing.values())
            payload = {**payload, 'history': sorted(history, key=lambda item: item['created_at'], reverse=True)}
        return payload

    def _pending_results(self, snapshot):
        '''回測完成、快照仍在背景寫入的結果 (只在記憶體中)'''
        return {key: job for key, job in self.writes.for_path(snapshot).items() if job.get('result') is not None}

    def _with_pending(self, snapshot, identity, payload):
        '''與舊版 latest_snapshot 相同：背景寫入尚未完成時，把記憶體中的新結果先放進紀錄，回測一完成就能顯示'''
        pending = self._pending_results(snapshot)
        if not pending:
            return payload
        existing = {item['created_at'] for item in bt_data.snapshot_history_entries(payload)}
        todo = sorted(key for key in pending if key not in existing)
        if not todo:
            return payload
        key = (str(snapshot), identity, tuple(todo))
        cached = self.__dict__.get('_projected')
        if cached and cached[0] == key:
            return cached[1]
        for save_id in todo:
            job = pending[save_id]
            payload = bt_data.project_snapshot(job['result'], payload, job['limit'])
        self._projected = (key, payload)
        return payload

    def clearing(self):
        return self.queue.history_changes(self.paths()[1])

    def clear_history(self, mode):
        '''清除目前模式的回測紀錄，保留 Benchmark（背景清理快照，與舊版相同）'''
        workspace, snapshot = self.paths()
        header = self.header()
        chronological = bt_data.history_for_mode(header, mode, self.history_limit()) if header else []
        keeper = record_baseline(chronological)
        if keeper is None:
            raise ValueError('找不到可保留的 Benchmark，未清除紀錄。')
        if not self.queue.clear_history(snapshot, mode, keeper):
            raise ValueError('這個模式的紀錄正在清除中')
        bt_prefs.save_result_selection(workspace, snapshot, mode, keeper['created_at'])
        return keeper['created_at']

    def history_previews(self, mode):
        '''⌄ 紀錄列表每筆的完整 Summary 預覽'''
        header = self.header()
        if not header:
            return []
        limit = self.history_limit()
        chronological = bt_data.history_for_mode(header, mode, limit)
        order = {item['created_at']: index for index, item in enumerate(chronological)}
        rows = []
        for card in bt_data.history_cards_for_mode(header, mode, limit):
            title = 'Benchmark' if card['display_new_record'] else f"No. {order.get(card['created_at'], 0) + 1:02d}"
            rows.append({'id': card['created_at'], 'title': f'{title} · {mode}',
                         'rows': [[str(key), fmt_value(value)] for key, value in (card.get('Summary') or {}).items()]})
        return rows

    def snapshot_version(self):
        '''快照版本：檔案識別＋尚在背景寫入的結果 (寫入前就先顯示，寫完檔案識別改變再重新讀取)'''
        snapshot = self.paths()[1]
        identity = bt_data.snapshot_identity(snapshot)
        pending = sorted(self._pending_results(snapshot))
        if identity is None and not pending:
            return None
        version = f'{identity[1]}-{identity[2]}' if identity else 'none'
        return version + (f"+{len(pending)}:{pending[-1]}" if pending else '')

    @staticmethod
    def holdout_boundaries():
        holdout = bt_prefs.load_evaluation().get('holdout') or {}
        return {mode: str(holdout.get(mode) or '') for mode in ('short', 'long')}

    def selection(self, mode):
        workspace, snapshot = self.paths()
        return bt_prefs.load_result_selections(workspace, snapshot).get(mode)

    def select(self, mode, created_at):
        workspace, snapshot = self.paths()
        header = self.header()
        latest = bt_data.history_for_mode(header, mode)
        if latest and latest[0]['created_at'] == created_at:
            created_at = None
        bt_prefs.save_result_selection(workspace, snapshot, mode, created_at)

    def history(self, mode):
        self._observe_outcome()
        header = self.header()
        if not header:
            return {'cards': [], 'current': None, 'count': 0, 'latest': None, 'clearing': False, 'clear_result': None}
        limit = self.history_limit()
        cards = bt_data.history_cards_for_mode(header, mode, limit)
        chronological = bt_data.history_for_mode(header, mode, limit)
        current = self.selection(mode)
        if current not in [c['created_at'] for c in cards]:
            current = chronological[0]['created_at'] if chronological else None
        order = {item['created_at']: index for index, item in enumerate(chronological)}
        rows = []
        for card in cards:
            when = pd.Timestamp(card['created_at']).tz_convert('Asia/Taipei')
            title = 'Benchmark' if card['display_new_record'] else f"No. {order.get(card['created_at'], 0) + 1:02d}"
            holdout = ((card.get('metadata') or {}).get('holdout') or {}).get('run')
            custom = (card.get('metadata') or {}).get('custom_period')
            rows.append({'id': card['created_at'], 'title': title, 'time': f'{when:%m/%d %H:%M:%S}',
                         'profit': fmt_value(card.get('Summary', {}).get('TotalProfit')),
                         'benchmark': bool(card['display_new_record']), 'marked': bool(card.get('marked')),
                         'holdout': bool(holdout),
                         'custom': f"{custom[0] or '資料起點'} ~ {custom[1] or '資料終點'}" if custom else ''})
        clearing, result = self.queue.history_changes(self.paths()[1])
        latest = (f"{pd.Timestamp(chronological[0]['created_at']).tz_convert('Asia/Taipei'):%m/%d %H:%M}"
                  if chronological else None)
        return {'cards': rows, 'current': current, 'count': len(chronological), 'latest': latest,
                'clearing': mode in clearing, 'clear_result': result}

    def _writable(self):
        _, snapshot = self.paths()
        if self.writes.for_path(snapshot):
            raise ValueError('回測結果仍在寫入快照，請稍候再修改回測紀錄')
        if self.queue.history_changes(snapshot)[0]:
            raise ValueError('回測紀錄正在清除中，請稍候再修改回測紀錄')
        return snapshot

    def set_benchmark(self, created_at):
        bt_data.set_history_record(self._writable(), created_at)

    def mark(self, created_at, marked):
        bt_data.set_history_mark(self._writable(), created_at, bool(marked))

    def delete(self, created_at):
        changed = bt_data.delete_history(self._writable(), created_at)
        if changed:
            workspace, snapshot = self.paths()
            for mode, value in bt_prefs.load_result_selections(workspace, snapshot).items():
                if value == created_at:
                    bt_prefs.save_result_selection(workspace, snapshot, mode, None)
        return changed

    def selected_result(self, mode):
        header = self.header()
        if not header or not bt_data.history_for_mode(header, mode):
            return None, None
        data = bt_data.select_result(header, self.selection(mode), mode=mode)
        history = bt_data.history_for_mode(header, mode)
        baseline = record_baseline(history)
        if baseline and baseline['created_at'] == data['created_at']:
            previous = comparison_baseline(history, data['created_at'])
            baseline = next((item for item in history if previous and item['created_at'] == previous['created_at']), None)
        if baseline:
            baseline = bt_data.select_result(header, baseline['created_at'], mode)
            if not baseline.get('history_available'):
                baseline = None
        return data, baseline

    def _period_item(self, item, period):
        '''權益 MDD 與 MDD 事件改用所選週期的權益 K 棒重算；逐筆或沒有權益曲線時原樣傳回'''
        from .overview import period_metrics
        equity = record_equity(item) if isinstance(item, dict) else None
        curve = (equity or {}).get('curve')
        if period == 'trade' or curve is None or len(curve) == 0:
            return item
        created = item.get('created_at')
        build = lambda: period_metrics(item, period)  # noqa: E731
        metrics = self._cached((str(created), 'period-mdd', period, len(curve)), build) if created else build()
        if not metrics:
            return item
        summary, detail = metrics
        out = {**item, 'Summary': {**(item.get('Summary') or {}), **summary},
               'metadata': {**item['metadata'], 'equity': {**equity, **detail}}}
        if isinstance(item.get('previous_record'), dict):
            out['previous_record'] = self._period_item(item['previous_record'], period)
        return out

    def summary(self, mode, period='trade'):
        '''績效列：數值、變化方向與比較基準 (權益 MDD／MDD 事件依 period：trade 逐筆、H 時、D 日、W 週、M 月)'''
        from .overview import PERIOD_NAMES
        period = period if period in PERIOD_NAMES else 'trade'
        header = self.header()
        data, _ = self.selected_result(mode)
        if data is None:
            return {'items': [], 'mode': mode, 'period': period}
        history = [self._period_item(item, period) for item in bt_data.history_for_mode(header, mode)]
        data = self._period_item(data, period)
        previous = self._period_item(bt_data.previous_latest_result(header, data), period)
        items = self.summary_items(data['Summary'], data.get('Records'), previous,
                                   history, data['created_at'], equity=record_equity(data))
        if period != 'trade':
            for item in items:
                if item['key'] in ('EquityMDD', 'DrawdownEpisodes'):
                    item['label'] = item['label'].replace('MDD', f'MDD（{PERIOD_NAMES[period]}）', 1)
                    item['help'] += (f'\n目前以「{PERIOD_NAMES[period]}」為週期：把 K 棒合併成每{PERIOD_NAMES[period]}的權益 K 棒後套用同一規則，'
                                     '高點取之前各期收盤權益的最高值（不低於資金），低點取當期最不利的權益。')
        return {'items': items, 'mode': mode, 'created_at': data['created_at'], 'period': period}

    def summary_items(self, summary, records, previous, history, created_at, *, preview=False, equity=None):
        '''績效列項目 (preview：回測剛完成、尚未整理紀錄時的預覽)'''
        loss, drawdown = self.thresholds()
        risk = ({key: summary.get(key) for key in ('LossBelowThreshold', 'DrawdownEpisodes')} if preview
                else risk_counts(records, loss, drawdown, equity=equity))
        if not preview and equity is None:
            # 沒有權益曲線的舊紀錄：不再用逐筆報酬累加回撤代替 (定義不同)，重新回測後才有
            risk = {**risk, 'DrawdownEpisodes': None}
        changes = summary_changes(summary, records, previous, loss, drawdown, current_risk=risk, equity=equity)
        baseline = comparison_baseline(history, created_at)
        designated = record_baseline(history)
        deltas = summary_deltas(summary, records, baseline, loss, drawdown, current_risk=risk, equity=equity)
        summary = {**summary, **risk}
        items = []
        for key, label in SUMMARY_LABELS.items():
            value, number = summary.get(key), _number(summary.get(key))
            if number is None:
                text = '—' if value is None else str(value)
            elif key in ('WinRate', 'ProfitRatio'):
                text = f'{number:,.2f}' + ('%' if key == 'WinRate' else '')
            else:
                text = f'{number:,.0f}'
            difference = deltas[key]
            if difference is None:
                delta = '(—)'
            else:
                precision = 2 if key in ('WinRate', 'ProfitRatio') else 0
                difference = abs(difference) if difference == 0 else difference
                delta = f"({'+' if difference > 0 else ''}{difference:,.{precision}f}{'%' if key == 'WinRate' else ''})"
            label = label.format(loss=fmt_value(loss), drawdown=fmt_value(drawdown))
            if key == 'EquityMDD' and summary.get('EquityMDDPct') is not None:
                label += f" · {float(summary['EquityMDDPct']):,.1f}%"
            record_high = key == 'TotalProfit' and (
                designated.get('created_at') == created_at if designated and designated.get('new_record') is True
                else is_highest_profit(summary, history))
            items.append({'key': key, 'label': label, 'value': text, 'delta': delta, 'help': SUMMARY_HELP[key],
                          'change': changes[key],
                          'delta_change': (int(difference > 0) - int(difference < 0)) if difference is not None else 0,
                          'record_high': bool(record_high)})
        return items

    def preview_summary(self, state):
        '''回測完成 · 更新分析結果：先以回測程序回報的 Summary 顯示績效列 (舊版 render_backtest_progress)'''
        try:
            mode = state.get('mode')
            if state.get('stage') != 'result_ready' or not state.get('summary') or mode not in ('short', 'long'):
                return None
            if mode in self.queue.history_changes(self.paths()[1])[0]:
                return None
            header = self.header()
            current = {'created_at': 'pending', 'mode': mode, 'Summary': state['summary']}
            history = bt_data.snapshot_history(current, bt_data.history_for_mode(header, mode), self.history_limit())
            previous = history[1] if len(history) > 1 else None
            return {'mode': mode, 'items': self.summary_items(state['summary'], None, previous, history, 'pending', preview=True)}
        except Exception:
            return None

    # ------------------------------------------------------------ 總覽
    def overview(self, mode):
        data, baseline = self.selected_result(mode)
        if data is None:
            return None
        from .overview import yearly_summary, condition_ranking, equity_caption
        records = data.get('Records')
        records = records if isinstance(records, pd.DataFrame) else pd.DataFrame()
        caption = equity_caption({**data, '_benchmark': baseline})
        equity = record_equity(data)
        curve = self._equity_series(data)
        reference = None
        if baseline is not None:
            if equity and equity_comparable(equity, record_equity(baseline)):
                reference = self._equity_series(baseline)
            elif not equity:
                reference = self._cumulative(baseline.get('Records'))
        series = curve if curve is not None else self._cumulative(records)
        years = yearly_summary(records)
        best, worst = condition_ranking(records)
        conditions = []
        for label, table in (('最好', best), ('最差', worst)):
            for row in table.itertuples(index=False):
                conditions.append({'rank': label, 'condition': row[0], 'profit': float(row[1]), 'count': int(row[2])})
        profit = pd.to_numeric(records.get('profit', pd.Series(dtype=float)), errors='coerce')
        return {
            'kind': 'equity' if curve is not None else 'cumulative',
            'title': ('扣成本淨權益與回撤' if curve is not None else '累積損益') + (' vs Benchmark' if baseline is not None else ''),
            'caption': caption, 'series': series, 'benchmark': reference,
            'years': [{'year': r['年度'], 'profit': float(r['損益']), 'count': int(r['筆數']), 'win': float(r['勝率%'])}
                      for r in years.to_dict('records')],
            'conditions': conditions, 'trades': int(len(records)),
            'total': fmt_value(profit.sum()) if len(records) else '—',
            'history_available': bool(data.get('history_available', True)),
        }

    @staticmethod
    def _seconds(times):
        return ((pd.to_datetime(times) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')).astype('int64')

    def _equity_series(self, item):
        from .overview import equity_frame
        frame, _ = equity_frame(item)
        if frame is None or frame.empty:
            return None
        exact = bool(frame.attrs.get('exact'))
        frame = frame.dropna(subset=['time']).sort_values('time').drop_duplicates('time', keep='last')
        if len(frame) > 4000:  # 圖上用不到更細的點，降低傳輸量；每段保留回撤最深的一點，避免漏掉 MDD
            chunk = math.ceil(len(frame) / 4000)
            frame = frame.reset_index(drop=True)
            frame = frame.loc[frame.drawdown.groupby(frame.index // chunk).idxmin()]
        t = self._seconds(frame.time)
        return {'value': [[int(a), round(float(b), 2)] for a, b in zip(t, frame.net)],
                'drawdown': [[int(a), round(float(b), 2)] for a, b in zip(t, frame.drawdown)], 'exact': exact}

    def _cumulative(self, records):
        from .overview import cumulative
        if not isinstance(records, pd.DataFrame):
            return None
        frame = cumulative(records)
        if frame is None:
            return None
        frame = frame.drop_duplicates('time', keep='last')
        t = self._seconds(frame.time)
        return {'value': [[int(a), round(float(b), 2)] for a, b in zip(t, frame.total)], 'drawdown': None}


    # ------------------------------------------------------------ 統計
    def _cached(self, key, build):
        cache = self.__dict__.setdefault('_analysis', {})
        clearing, _ = self.queue.history_changes(self.paths()[1])
        full = (self.snapshot_version(), tuple(sorted(clearing))) + key
        if full not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[full] = build()
        return cache[full]

    @staticmethod
    def _cell(value):
        if value is None or value is pd.NA or value is pd.NaT:
            return None
        if hasattr(value, 'item'):
            value = value.item()
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        return value if isinstance(value, (int, str, bool)) else str(value)

    def _rows(self, frame):
        return [{str(k): self._cell(v) for k, v in row.items()} for row in frame.to_dict('records')]

    @staticmethod
    def _period_mask(records, year, month):
        closed = pd.to_datetime(records['close_Time'], errors='coerce')
        mask = closed.dt.year == year
        if month:
            mask &= closed.dt.month == month
        return mask

    def statistics(self, mode, year=None, month=None, exit=False, subset=''):
        from result_statistics import period_statistics, reason_statistics
        data, _ = self.selected_result(mode)
        if data is None:
            return None
        records = data.get('Records')
        records = records if isinstance(records, pd.DataFrame) else pd.DataFrame()
        created = data['created_at']
        if records.empty:
            return {'empty': True, 'years': [], 'months': [], 'reasons': [], 'year': None, 'month': None}
        years = self._cached((created, 'year'), lambda: period_statistics(records, 'year'))
        valid_years = {int(y) for y in years['year'].dropna()}
        year = year if year in valid_years else None
        months = None
        if year is not None:
            months = self._cached((created, 'month'), lambda: period_statistics(records, 'month'))
            months = months.loc[months.year == year].sort_values(['month', 'trade_type'])
            if month not in {int(m) for m in months['month'].dropna()}:
                month = None
        else:
            month = None
        column = 'close_reason' if exit else 'open_reason'
        scoped = records.loc[self._period_mask(records, year, month)] if year is not None else records
        reasons = self._cached((created, 'reason', column, year, month), lambda: reason_statistics(scoped, column))
        if subset and not subset.startswith('全部') and not reasons.empty:
            reasons = reasons.loc[reasons[column].astype(str).str.strip().str.startswith(subset)]
        if not reasons.empty:
            reasons = reasons.sort_values('condition', kind='stable', na_position='last')
        keep = [c for c in (column, 'count', 'wins', 'loss', 'profit', 'avg_profit', 'win_rate', 'median_duration') if c in reasons]
        return {'empty': False, 'year': year, 'month': month, 'column': column,
                'years': self._rows(years), 'months': self._rows(months) if months is not None else [],
                'reasons': self._rows(reasons[keep].rename(columns={column: 'reason'})) if not reasons.empty else []}

    def reason_trades(self, mode, column, reason, year=None, month=None, limit=500):
        data, _ = self.selected_result(mode)
        if data is None or column not in ('open_reason', 'close_reason'):
            return None
        records = data.get('Records')
        if not isinstance(records, pd.DataFrame) or column not in records:
            return {'rows': [], 'total': 0}
        mask = records[column].astype(str) == reason
        if year:
            mask &= self._period_mask(records, year, month)
        picked = records.loc[mask]
        columns = [c for c in ('name', 'trade_type', 'open_Time', 'close_Time', 'entry_price', 'exit_price', 'qty', 'profit',
                               'open_reason', 'close_reason') if c in picked]
        frame = picked[columns].sort_values('open_Time', ascending=False).head(limit).copy()
        for c in ('open_Time', 'close_Time'):
            if c in frame:
                frame[c] = pd.to_datetime(frame[c], errors='coerce').dt.strftime('%Y-%m-%d %H:%M')
        profit = pd.to_numeric(picked['profit'], errors='coerce') if 'profit' in picked else pd.Series(dtype=float)
        return {'rows': self._rows(frame), 'total': int(len(picked)), 'profit': float(profit.sum()) if len(picked) else 0.0,
                'win_rate': float((profit > 0).mean() * 100) if len(picked) else None}

    # ------------------------------------------------------------ 績效圖表
    @staticmethod
    def _daily_series(daily):
        out = {}
        for kind, group in daily.groupby('trade_type') if not daily.empty else []:
            t = Workbench._seconds(pd.to_datetime(group.date))
            out[str(kind)] = {col: [[int(a), None if pd.isna(b) else round(float(b), 4)] for a, b in zip(t, group[col])]
                              for col in ('balance', 'drawdown', 'return_pct')}
        return out

    def _curve_series(self, item, period):
        '''累積損益／回撤 (權益與已實現兩種)：依週期 (逐筆／時／日／週／月) 取點；回撤一律用權益 MDD 定義'''
        from .overview import period_curves
        curves = period_curves(item, period)
        if curves is None:
            return None
        pairs = lambda t, v: [[int(a), round(float(b), 4)] for a, b in zip(self._seconds(t), v) if pd.notna(b)]  # noqa: E731
        out = {'unit': curves['unit'], 'balance_unit': curves['balance_unit'], 'exact': curves['exact'],
               'sides': {}, 'equity': None}
        for side, data in curves['sides'].items():
            out['sides'][side] = {'balance': pairs(data['time'], data['balance']),
                                  'drawdown': pairs(data['time'], data['drawdown'])}
        frame = curves['equity']
        if frame is not None and not frame.empty:
            if len(frame) > 6000:  # 每小時權益：每段保留回撤最深的一點，避免抽樣漏掉 MDD
                chunk = math.ceil(len(frame) / 6000)
                frame = frame.loc[frame.drawdown.groupby(frame.index // chunk).idxmin()]
            out['equity'] = {'net': pairs(frame.time, frame.net), 'drawdown': pairs(frame.time, frame.pct)}
        return out

    def performance(self, mode, statistic='中位數', add=False, loss=False, product=None, period='trade'):
        from result_statistics import prepare_records, daily_performance, holding_minutes
        from .overview import histogram, duration_histograms, duration_by_reason
        data, baseline = self.selected_result(mode)
        if data is None:
            return None
        records = data.get('Records')
        records = records if isinstance(records, pd.DataFrame) else pd.DataFrame()
        created = data['created_at']
        required = {'profit', 'open_Time', 'entry_price', 'qty'}
        if records.empty or not required.issubset(records):
            missing = sorted(required - set(records.columns)) if not records.empty else []
            return {'empty': True, 'missing': missing, 'price': self._price(data, product)}

        def build():
            frame = prepare_records(records)
            daily = daily_performance(records)
            long = frame.loc[frame.trade_type.astype(str).str.lower() == 'long']
            distribution = long if not long.empty else frame
            periods = {}
            for key, period in (('monthly', 'M'), ('yearly', 'Y')):
                grouped = frame.groupby(frame.open_Time.dt.to_period(period)).profit.sum()
                periods[key] = [[str(k), round(float(v), 2)] for k, v in grouped.items()]
            minutes = holding_minutes(records)
            return {'daily': self._daily_series(daily), 'distribution': histogram(distribution.profit, 50),
                    'distribution_label': 'Long 損益分布' if not long.empty else '全部損益分布',
                    'monthly': periods['monthly'], 'yearly': periods['yearly'],
                    'duration': duration_histograms(records, minutes), '_minutes': minutes}

        base = self._cached((created, 'performance'), build)
        result = {k: v for k, v in base.items() if not k.startswith('_')}
        result['duration_reason'] = self._cached((created, 'duration-reason', statistic, add, loss),
                                                 lambda: duration_by_reason(records, base['_minutes'], statistic, add, loss))
        from .overview import PERIOD_NAMES
        period = period if period in PERIOD_NAMES else 'trade'
        result['period'] = period
        result['curves'] = self._cached((created, 'curves', period), lambda: self._curve_series(data, period))
        result['benchmark'] = result['benchmark_curves'] = None
        if baseline is not None and required.issubset(baseline.get('Records', pd.DataFrame())):
            result['benchmark'] = self._cached((baseline['created_at'], 'benchmark-daily'),
                                               lambda: self._daily_series(daily_performance(baseline['Records'])))
            result['benchmark_curves'] = self._cached((baseline['created_at'], 'benchmark-curves', period),
                                                      lambda: self._curve_series(baseline, period))
        result['price'] = self._price(data, product)
        result['empty'] = False
        return result

    def _price(self, data, product):
        # 日 K 與均線：從回測的 K 棒檔讀出後只留日 K
        from .overview import daily_catalog
        if not data.get('bars_file'):
            return None
        _, snapshot = self.paths()
        path = Path(snapshot).parent / data['bars_file']
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (str(path.resolve()), stat.st_mtime_ns, data['mode'])
        catalogs = self.__dict__.setdefault('_catalogs', {})
        if key not in catalogs:
            from .research import cached_bars
            payload = cached_bars(path)  # ① ③ 已載入同一份就直接用
            if payload is None:
                import pickle
                with open(path, 'rb') as stream:
                    payload = pickle.load(stream)
            catalogs.clear()  # 只留最新一份，避免佔記憶體
            catalogs[key] = daily_catalog(payload.get('KBars_' + data['mode'], {}))
            del payload
        catalog = catalogs[key]
        names = catalog['names']
        name = product if product in names else (names[0] if names else None)
        prices = catalog['prices'].get(name, pd.DataFrame())
        if prices.empty:
            return None
        t = self._seconds(prices.index.to_series())
        ma = {f'MA{w}': prices.close.rolling(w).mean() for w in (5, 20, 60)}
        return {'names': names, 'name': name,
                'bars': [[int(a), float(r.open), float(r.high), float(r.low), float(r.close)] for a, r in zip(t, prices.itertuples())],
                'ma': {k: [[int(a), round(float(v), 2)] for a, v in zip(t, s) if pd.notna(v)] for k, s in ma.items()}}


_instance = None
_instance_lock = threading.Lock()


def workbench() -> Workbench:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = Workbench()
        return _instance
