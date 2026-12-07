"""Launch: python -m streamlit run trader/backtester/app.py"""
import sys
from pathlib import Path

# Modules live in backend/, analysis/ and frontend/ but keep flat names; see module_paths.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import module_paths  # noqa: E402,F401

from layout_shell import pinned_header
from split_layout import resizable_panels
from ui import inject_theme, dataframe, format_summary_value
from theme_options import COLOR_SCHEMES, UI_STYLES
from preferences import load_design_preferences, load_ui_profile, save_roundness
from appearance_ui import render_palette_controls
from code_editor import strategy_editor
from worker import BacktestWorker
from simulation_queue import BacktestQueue
from workspace import STRATEGY_CLASSES, save_workspace
from views import render_transactions, render_kbars, persisted_trade_rows
from analytics import render_analytics
from preferences import load_topic, save_topic
from preferences import load_result_selections, save_result_selection
from data import (DEFAULT_SNAPSHOT, ROOT, select_result, history_for_mode,
                  delete_history, set_history_mark, set_history_record, previous_latest_result, history_cards_for_mode,
                  snapshot_history, snapshot_history_entries, project_snapshot)
from preferences import load_source_paths, load_appearance, save_appearance, load_history_limit, save_application_settings, load_risk_thresholds
from result_statistics import record_equity, risk_counts, summary_changes, summary_deltas, comparison_baseline, record_baseline, is_highest_profit
from strategy_loader import DEFAULT_STRATEGY
from viewer_cache import (file_identity, snapshot_header, strategy_source, read_bars,
                          recent_analysis, release_viewer_data, worker_slot,
                          snapshot_writes, remember_live_market)
import engine_runtime
from pathlib import Path
import sys
from time import perf_counter
import uuid
from html import escape
import math
import json
import hashlib

import pandas as pd
import streamlit as st


st.set_page_config(page_title='策略回測工作區', page_icon='📈', layout='wide')
try:
    # remembered_widget seeds session state and also passes the saved default on purpose
    # (widgets keep their value across conditional lifetimes); hide Streamlit's one-time notice.
    from streamlit.elements.lib import policies as _widget_policies
    _widget_policies._shown_default_value_warning = True
except ImportError:
    pass


def summary_items(summary, records=None, previous=None, history=None, created_at=None, *, preview=False, equity=None):
    loss_threshold = st.session_state.get('loss_threshold_pct', 1.5)
    drawdown_threshold = st.session_state.get('drawdown_threshold_pct', -10.)
    risk = ({key: summary.get(key) for key in ('LossBelowThreshold', 'DrawdownEpisodes')} if preview
            else risk_counts(records, loss_threshold, drawdown_threshold, equity=equity))
    changes = summary_changes(summary, records, previous, loss_threshold, drawdown_threshold, current_risk=risk, equity=equity)
    baseline = comparison_baseline(history, created_at)
    designated = record_baseline(history)
    deltas = summary_deltas(summary, records, baseline, loss_threshold, drawdown_threshold, current_risk=risk, equity=equity)
    summary = {**summary, **risk}
    labels = {'TotalProfit': '回測總損益', 'NetProfit': '扣成本淨損益', 'WinRate': '勝率',
              'ProfitRatio': '盈虧比', 'TotalTrade': '回測交易筆數', 'EquityMDD': '權益 MDD',
              'LossBelowThreshold': f'虧損 < -{format_summary_value(loss_threshold)}%',
              'DrawdownEpisodes': f'MDD < {format_summary_value(drawdown_threshold)}%'}
    items = []
    for key in labels:
        value = summary.get(key)
        try:
            number = float(value)
            value = (f'{number:,.0f}' if key in [
                     'TotalTrade', 'TotalProfit', 'NetProfit', 'EquityMDD', 'LossBelowThreshold', 'DrawdownEpisodes'] else f'{number:,.2f}') if math.isfinite(number) else str(value)
            if key == 'WinRate':
                value += '%'

        except (TypeError, ValueError):
            value = '—' if value is None else str(value)
        difference = deltas[key]
        # Every card keeps its change slot; without a comparison record it reads (—).
        if difference is None:
            delta = '(—)'
        else:
            precision = 2 if key in ('WinRate', 'ProfitRatio') else 0
            difference = abs(difference) if difference == 0 else difference
            delta = f"({'+' if difference > 0 else ''}{difference:,.{precision}f}{'%' if key == 'WinRate' else ''})"
        label = labels[key]
        if key == 'EquityMDD' and summary.get('EquityMDDPct') is not None:
            label += f" · {float(summary['EquityMDDPct']):,.1f}% 資金"
        items.append({'key': key, 'label': label, 'value': value, 'change': changes[key],
                      'delta': delta, 'delta_change': (int(difference > 0)-int(difference < 0)) if difference is not None else 0,
                      'record_high': key == 'TotalProfit' and (designated.get('created_at') == created_at if designated and designated.get('new_record') is True else is_highest_profit(summary, history))})
    return items


def display_summary(summary, records=None, previous=None, history=None, created_at=None, equity=None):
    display_summary_items(summary_items(summary, records, previous, history, created_at, equity=equity))


SUMMARY_HELP = {
    'TotalProfit': '全部平倉交易的損益點數 × 口數加總，未扣手續費、稅與滑價。與 Benchmark 比較策略邏輯本身的改變。',
    'NetProfit': '以每點金額（StrategyConfig.multipler）換算成金額後，扣除手續費、交易稅與滑價的淨損益。',
    'WinRate': '獲利筆數 ÷ 全部平倉筆數（每個 FIFO 出場批次算一筆）。勝率要和盈虧比一起看。',
    'ProfitRatio': '平均獲利 ÷ 平均虧損的絕對值。勝率 × 盈虧比 > 1 − 勝率 時期望值才為正。',
    'TotalTrade': '平倉成交明細筆數。筆數少時勝率與盈虧比的抽樣誤差大。',
    'EquityMDD': '逐根 K 棒的權益（已實現 + 未實現，未實現虧損用 K 棒低點／空單用高點計價）從高點到低點的最大回落，'
                 '已扣成本。百分比以「保證金 margin × 最大持倉口數」為資金分母；超過 -100% 代表實盤需要比此資金更多的錢才撐得住。',
    'LossBelowThreshold': '出場價 ÷ 進場價 低於 1 − 門檻% 的成交明細筆數（以價格比例計算，多單代表跌幅超過門檻出場），用來找出單筆大虧。門檻在「設定」調整。',
    'DrawdownEpisodes': '權益從高點回落超過門檻（% 資金）的回撤事件次數；沒有權益資料時改用舊的逐筆報酬累加回撤。',
}


def display_summary_items(items, prefix='metric_'):
    colors = {1: 'var(--studio-down)', -1: 'var(--studio-up)', 0: 'var(--studio-foreground)'}
    rules = ''.join(
        f'.st-key-{prefix}{item["key"]} [data-testid="stMetricValue"]{{color:{"#d6a66d" if item["record_high"] else colors[item["change"]]}!important}}'
        f'.st-key-{prefix}{item["key"]} [data-testid="stMetricDelta"],.st-key-{prefix}{item["key"]} [data-testid="stMetricDelta"] *{{color:{"#d6a66d" if item["key"] == "TotalProfit" and item["record_high"] else colors[item["delta_change"]]}!important}}'
        for item in items)
    st.markdown('<style>'+rules+'</style>', unsafe_allow_html=True)
    for column, item in zip(st.columns(len(items), gap='small'), items):
        with column, st.container(key=prefix+item['key']):
            st.metric(item['label'], item['value'], delta=item['delta'], delta_color='off',
                      help=SUMMARY_HELP.get(item['key']))


def remember_result_choice(mode, created_at):
    try:
        save_result_selection(st.session_state['workspace_path'], st.session_state['snapshot_path'], mode, created_at)
    except OSError as error:
        st.warning(f'本次回測選取仍保留，但本機保存失敗：{error}')


@st.cache_resource(show_spinner=False)
def backtest_queue():
    return BacktestQueue(snapshot_writes())


def shared_worker():
    identity = (BacktestWorker.__module__, BacktestWorker.__qualname__, BacktestWorker.protocol_version)
    return worker_slot(identity, BacktestWorker)


def submit_backtest(workspace, snapshot_path, mode, fresh_data, holdout_run=False):
    worker = st.session_state.get('backtest_worker')
    if worker is None or getattr(worker, 'protocol_version', None) != BacktestWorker.protocol_version:
        worker = shared_worker().worker
    workspace = Path(workspace).resolve()
    options = dict(mode=mode, fresh_data=fresh_data, history_limit=st.session_state.get('history_limit', 5),
                   preview_thresholds=(st.session_state.get('loss_threshold_pct', 1.5),
                                       st.session_state.get('drawdown_threshold_pct', -10.)))
    from preferences import count_holdout_use, run_evaluation
    try:
        options['evaluation'] = run_evaluation(mode, holdout_run)
    except ValueError as error:
        st.error(str(error))
        return
    if holdout_run:
        uses = count_holdout_use(mode)
        st.toast(f'保留期回測已送出（{mode} 第 {uses} 次使用保留期）。這筆結果不會自動成為 Benchmark。')
    backtest_queue().submit(workspace, Path(snapshot_path).expanduser().resolve(), worker, options, workspace.read_bytes())
    if st.session_state['history_mode'] != mode:
        st.session_state['history_mode'] = mode
        st.session_state['history_selection'] = st.session_state.get('history_selections', {}).get(mode)


def run_rolling_restarts(mode, rolling, progress):
    """Run in the shared worker so prepared features are reused; queued backtests wait for it."""
    import tempfile
    worker = st.session_state.get('backtest_worker')
    if worker is None or getattr(worker, 'protocol_version', None) != BacktestWorker.protocol_version:
        worker = shared_worker().worker
    from preferences import load_evaluation
    rolling = {**rolling, 'costs': rolling.get('costs') or load_evaluation()['costs']}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        return worker.execute(Path(st.session_state['workspace_path']).resolve(),
                              Path(st.session_state['snapshot_path']).expanduser().resolve(), mode,
                              Path(directory)/'rolling.log', timeout=3600, progress=progress, rolling=rolling)


def render_backtest_progress(path, state, analysis_header, clearing):
    progress, queued, outcome = state
    fraction, label = 0., None
    if progress:
        stage = progress['stage']
        labels = {'setup': '初始化工作區', 'cache': '載入本機特徵快取', 'features': '載入資料／準備特徵',
                  'simulation': '策略模擬', 'result_processing': '整理回測結果',
                  'saving': '儲存回測結果', 'result_ready': '回測完成 · 更新分析結果'}
        label = labels.get(stage, stage)
        current, total = progress.get('current'), progress.get('total')
        elapsed = progress.get('elapsed', 0)
        now = perf_counter()
        age = max(0., now-progress.get('reported_at', now))
        if current is not None and total:
            fraction = min(1., current/total)
            rate = current/elapsed if elapsed > 0 else 0
            remaining = f'{(total-current)/rate:,.1f} 秒' if rate else '計算中'
            detail = f'{rate:,.0f} 筆/秒 ｜ 預估剩餘 {remaining}'
            if age > .75:
                detail = f'上次進度回報於 {age:,.1f} 秒前'
            label = (f'{label} · {fraction:.1%} · {current:,}/{total:,}'
                     f' ｜ 已用 {elapsed+age:,.1f} 秒 ｜ {detail}')
        else:
            fraction = 1. if stage in ('result_processing', 'result_ready', 'saving') else 0.
            label = f"{label}… ｜ 已用 {progress.get('wall_elapsed', 0)+age:,.1f} 秒"
        mode = st.session_state['history_mode']
        if stage == 'result_ready' and progress['mode'] == mode and mode not in clearing:
            current_run = {'created_at': 'pending', 'mode': mode, 'Summary': progress['summary']}
            previous_runs = history_for_mode(analysis_header, mode)
            history = snapshot_history(current_run, previous_runs, st.session_state.get('history_limit', 5))
            previous = history[1] if len(history) > 1 else None
            items = summary_items(progress['summary'], previous=previous, history=history,
                                  created_at='pending', preview=True)
            with st.container():
                display_summary_items(items, prefix='preview_metric_')
                payload = escape(json.dumps({'items': items, 'label': f'{mode} · 回測完成'}, ensure_ascii=False), quote=True)
                st.markdown('<style>.st-key-global_summary [data-testid="stHorizontalBlock"]:has(.st-key-metric_TotalProfit)'
                            '{display:none!important}</style>'
                            f'<span data-studio-backtest-preview="{payload}" hidden></span>', unsafe_allow_html=True)
    elif outcome:
        if outcome.get('profile'):
            fraction = 1.
            elapsed = outcome['profile']['timings']['request_total']
            label = f'回測完成 · 總耗時 {elapsed:,.2f} 秒'
        elif outcome.get('stopped'):
            label = '已停止回測 · 保留既有結果與已完成的特徵快取'
        else:
            label = '回測未完成，保留前次成功快照'
    if queued:
        label = f'{label or "等待執行"} ｜ 回測排隊 · {queued} 筆'

    with st.container(key='backtest_progress_row'):
        track, stop = st.columns([1, .03], gap='small', vertical_alignment='center')
        with track:
            st.progress(fraction, text=label)
        with stop:
            if progress or queued:
                st.button('■', key='stop_backtest', help='停止目前回測並取消待執行的回測。',
                          on_click=backtest_queue().stop, args=(path,))
    if outcome and outcome.get('error'):
        st.error(outcome['error'])


@st.fragment(run_every=.25)
def monitor_backtests(path, outcome, pending_ids, analysis_header, clearing, clear_result):
    state = backtest_queue().view(path)
    current_clear, current_result = history_changes(path)
    if state[2] is not outcome or current_clear.keys() != clearing.keys() or current_result is not clear_result:
        st.rerun()
    if not (state[0] or state[1]):
        jobs = snapshot_writes().for_path(path)
        if tuple(jobs) != pending_ids or any(
                not job['worker'].snapshot_save(save_id)['pending'] for save_id, job in jobs.items()):
            st.rerun()
    render_backtest_progress(path, state, analysis_header, clearing)


def history_changes(path):
    changes = getattr(backtest_queue(), 'history_changes', None)
    return changes(path) if changes else ({}, None)


def visible_snapshot(header, clearing):
    if not header or not clearing:
        return header
    history = [item for item in snapshot_history_entries(header) if item.get('mode', 'short') not in clearing]
    history.extend({**keeper, 'marked': True, 'new_record': True} for keeper in clearing.values())
    return {**header, 'history': sorted(history, key=lambda item: item['created_at'], reverse=True)}


def refresh_snapshot_writes(path):
    writes = snapshot_writes()
    for save_id, status in writes.reconcile(path).items():
        profile = st.session_state.get('last_profile', {})
        if status.get('error'):
            st.error(f"回測已完成，但無法儲存快照：{status['error']}")
        elif profile.get('save_id') == save_id:
            profile['timings']['snapshot_save'] = status.get('seconds', 0.)
            st.toast('回測紀錄已儲存')
    return writes.for_path(path)


def latest_snapshot(header, pending):
    if not pending:
        return header
    existing = {item['created_at'] for item in snapshot_history_entries(header)}
    for save_id, job in pending.items():
        if job['result'] is not None and save_id not in existing:
            header = project_snapshot(job['result'], header, job['limit'])
    return header


def request_source_reload():
    st.session_state['_reload_strategy_source'] = True


def load_historical_draft(classes):
    st.session_state['_historical_strategy_draft'] = dict(classes)


def render_research_export(workspace, appearance, names, program, scale):
    from research_features import strategy_feature_preview
    from difflib import unified_diff

    identity = str(Path(workspace).resolve())
    st.caption(f'新增或更新 {scale} 的特徵 {", ".join(names)}。目標腳本為 {identity}。')
    try:
        digest, classes = strategy_source(identity)
        bundle = st.session_state.get('editor_bundle')
        same_workspace = bundle and bundle['path'] == identity
        base = classes['StrategyConfig']
        source = st.session_state.get('strategy_StrategyConfig', base) if same_workspace else base
        revision = bundle.get('feature_revision', bundle['editor_revision']) if same_workspace else digest
        with st.expander('目前的 StrategyConfig 草稿（唯讀）'):
            source = strategy_editor('StrategyConfig', source, revision, key='research_export_editor',
                                     identity=identity+':StrategyConfig', appearance=appearance, saved_source=base,
                                     draft_preview=True)
        if source is None:
            st.caption('正在讀取目前的 StrategyConfig 草稿。')
            return False
        updated, diff = strategy_feature_preview(source, names, program, scale)
        if source != base:
            st.caption('此預覽也包含 StrategyConfig 裡尚未儲存的變更。')
            diff = ''.join(unified_diff(base.splitlines(True), updated.splitlines(True),
                                        fromfile='已儲存的 StrategyConfig', tofile='將儲存的 StrategyConfig'))
    except (OSError, SyntaxError, ValueError) as error:
        st.error(f'無法產生策略預覽：{error}')
        return False
    st.code(diff, language='diff')
    preview_id = hashlib.sha256((digest+updated).encode()).hexdigest()
    _, confirm = st.columns([2, 1])
    if confirm.button('確定加入並儲存策略腳本', key='research_export_confirm_'+preview_id, type='primary'):
        replacements = {**classes, 'StrategyConfig': updated}
        try:
            saved_hash = save_workspace(identity, replacements, digest)
        except (OSError, SyntaxError, ValueError) as error:
            st.error(f'策略腳本未儲存：{error}')
            return False
        if same_workspace and bundle['hash'] == digest:
            bundle['hash'] = saved_hash
            bundle['classes'] = replacements
            bundle['feature_revision'] = bundle['feature_reset'] = uuid.uuid4().hex
            st.session_state['strategy_StrategyConfig'] = updated
        st.session_state['_research_strategy_saved'] = identity
        st.session_state['_requested_topic'] = TOPICS[0]
        return True
    return False


def render_workspace_editor(workspace, snapshot_path, appearance):
    st.subheader('策略編輯器', help='回測由 backtester 統一執行；資料、帳號與期間使用右上角的「回測初始化設定」。所選腳本只載入策略與相關 helper。\n\n五個策略區塊的修改沿用資料／特徵快取；修改 add_features、Features、週期或資料設定後，需手動「重新初始化並回測」。\n\nCtrl+Enter 執行回測，Ctrl+S 儲存，Ctrl+E 開啟／關閉策略編輯視窗。Ctrl+K 後按 Ctrl+1～4 折疊；⤢ 放大，Esc 退出。')
    st.markdown('<button type="button" class="studio-strategy-window-open" data-strategy-window-open '
                'title="在大視窗編輯策略並回測（Ctrl+E）" aria-label="開啟策略編輯視窗">⤢ 視窗編輯 <kbd>Ctrl+E</kbd></button>',
                unsafe_allow_html=True)
    reload_source = st.session_state.pop('_reload_strategy_source', False)
    identity = str(Path(workspace).resolve())
    bundle = st.session_state.get('editor_bundle')
    if reload_source or not bundle or bundle['path'] != identity:
        try:
            digest, classes = strategy_source(identity, refresh=reload_source)
            bundle = {'path': identity, 'hash': digest,
                      'classes': dict(classes), 'editor_revision': uuid.uuid4().hex,
                      'reset_token': uuid.uuid4().hex if reload_source else ''}
            st.session_state['editor_bundle'] = bundle
            for name, code in classes.items():
                st.session_state['strategy_'+name] = code
        except (OSError, SyntaxError, ValueError) as error:
            st.error(f'策略腳本讀取失敗：{error}')
            return
    for name in STRATEGY_CLASSES:
        if 'strategy_'+name not in st.session_state:
            st.session_state['strategy_'+name] = bundle['classes'][name]
    draft = st.session_state.pop('_historical_strategy_draft', None)
    if draft is not None and set(draft) == set(STRATEGY_CLASSES):
        bundle['editor_revision'] = uuid.uuid4().hex
        bundle['reset_token'] = uuid.uuid4().hex
        bundle.pop('feature_revision', None)
        bundle.pop('feature_reset', None)
        for name, code in draft.items():
            st.session_state['strategy_'+name] = code
    if st.session_state.pop('_research_strategy_saved', None) == identity:
        st.toast('特徵已儲存至策略腳本。可使用「重新初始化並回測」。')
    bundle.setdefault('editor_revision', bundle['hash'])
    with st.form('strategy_editor', enter_to_submit=False):
        replacements = {}
        with st.container(key='strategy_tabs'):
            for tab, name in zip(st.tabs(list(STRATEGY_CLASSES)), STRATEGY_CLASSES):
                with tab:
                    feature_config = name == 'StrategyConfig'
                    revision = bundle.get('feature_revision', bundle['editor_revision']) if feature_config else bundle['editor_revision']
                    reset_token = bundle.get('feature_reset', bundle.get('reset_token', '')) if feature_config else bundle.get('reset_token', '')
                    replacements[name] = strategy_editor(name, st.session_state['strategy_'+name],
                                                         revision, key='_ace_'+name,
                                                         appearance=appearance, identity=identity+':'+name,
                                                         reset_token=reset_token,
                                                         saved_source=bundle['classes'][name],
                                                         execution_mode=st.session_state['history_mode'])
                    st.session_state['strategy_'+name] = replacements[name]
        with st.container(key='editor_toolbar'):
            st.markdown('<div class="studio-action-status"><span class="studio-editor-status" role="status">已儲存</span></div>', unsafe_allow_html=True)
            mode_column, save, execute, operations = st.columns([1, 1.3, 1.5, 1.1], vertical_alignment='center', gap='small')
            with mode_column:
                with st.container(key='execution_mode'):
                    st.session_state.setdefault('execution_mode_long', st.session_state.get('history_mode', 'short') == 'long')
                    long_mode = st.toggle('long', key='execution_mode_long',
                                          help='關閉：short；開啟：long。選擇資料集；不改變 StrategyConfig.mode 的交易方向。')
                    mode = 'long' if long_mode else 'short'
                    st.session_state['execution_mode'] = mode
            with save:
                with st.container(key='editor_save'):
                    save_only = st.form_submit_button('儲存策略腳本', help='Ctrl+S：只儲存五個策略區塊，不執行回測。', use_container_width=True)
            with execute:
                with st.container(key='editor_run'):
                    run = st.form_submit_button('執行回測', help='Ctrl+Enter：先儲存策略，再沿用快取執行回測。', type='primary', use_container_width=True)
            with operations:
                with st.popover('資料操作', use_container_width=True):
                    st.form_submit_button('重新載入策略腳本（捨棄未儲存編輯）', on_click=request_source_reload,
                                          help='重新讀取目前腳本，捨棄尚未儲存的編輯；不執行回測或初始化。', use_container_width=True)
                    st.caption('資料集或特徵設定更新後，才需要重新初始化。此操作沒有快捷鍵。')
                    fresh = st.form_submit_button('重新初始化並回測', use_container_width=True)
                    holdout = st.form_submit_button('以保留期回測（定案時才用）', use_container_width=True,
                                                    help='只跑保留期起始日之後的資料。每用一次，保留期就多被看過一次，'
                                                         '依結果再修改策略會讓它失去樣本外的意義。')
    if save_only or run or fresh or holdout:
        try:
            bundle['hash'] = save_workspace(
                identity, replacements, bundle['hash'])
            bundle['classes'] = dict(replacements)
        except (OSError, SyntaxError, ValueError) as error:
            st.error(f'未儲存／執行：{error}')
            return
        if save_only:
            st.toast('策略腳本已儲存')
        else:
            try:
                submit_backtest(identity, snapshot_path, mode, fresh, holdout_run=holdout)
            except OSError as error:
                st.error(f'無法送出回測：{error}')


def render_history(data, path, clearing, work_pending=False):
    limit = st.session_state.get('history_limit', 5)
    mode = st.session_state['history_mode']
    history = history_cards_for_mode(data, mode, limit)
    chronological = history_for_mode(data, mode, limit)
    latest_id = chronological[0]['created_at'] if chronological else None
    current = st.session_state.get('history_selection')
    if history and current not in [item['created_at'] for item in history]:
        current = latest_id

    def change_mode():
        mode = 'long' if st.session_state['history_mode_long'] else 'short'
        st.session_state['history_mode'] = mode
        st.session_state['history_selection'] = st.session_state.get('history_selections', {}).get(mode)
        st.session_state['execution_mode'] = mode
        st.session_state['execution_mode_long'] = mode == 'long'
        from preferences import save_filter_preferences
        save_filter_preferences('shared-mode', {'mode': mode})

    def choose_result(created_at):
        st.session_state.pop('_parameter_trade', None)
        if created_at == latest_id:
            created_at = None
        st.session_state['history_selection'] = created_at
        st.session_state.setdefault('history_selections', {})[mode] = created_at
        remember_result_choice(mode, created_at)

    def card(index, result, prefix='history_'):
        when = pd.Timestamp(result['created_at']).tz_convert('Asia/Taipei')
        profit = format_summary_value(result['Summary'].get('TotalProfit', '—'))
        title = 'Benchmark' if result['display_new_record'] else f'No. {index+1:02d}'
        st.button(f"{title} | {when:%m/%d %H:%M:%S} | {profit}",
                  key=prefix+result['created_at'], use_container_width=True,
                  type='primary' if result['created_at'] == current else 'secondary',
                  on_click=choose_result, args=(result['created_at'],))

    def clear_records():
        if Path(st.session_state['snapshot_path']).expanduser().resolve() != path:
            return
        clear = getattr(backtest_queue(), 'clear_history', None)
        if clear is None:
            st.toast('請在回測與背景儲存結束後重新啟動服務，再清除紀錄。')
            return
        keeper = record_baseline(chronological)
        if keeper is None:
            st.toast('找不到可保留的 Benchmark，未清除紀錄。')
            return
        if not clear(path, mode, keeper):
            return
        identifier = keeper['created_at']
        st.session_state['history_selection'] = identifier
        st.session_state.setdefault('history_selections', {})[mode] = identifier
        remember_result_choice(mode, identifier)
        st.toast('已從列表移除紀錄，背景正在清理快照。')

    with st.container(key='history_heading'):
        title, records, more, switch = st.columns([1, 7.5, .3, .65], gap='small', vertical_alignment='center')
        with title:
            st.markdown('<div role="heading" aria-level="1" class="studio-history-title">回測紀錄</div>', unsafe_allow_html=True)
        with records, st.container(key='history_records'):
            # The bar shows the record in view; every record (and clearing) lives in the ⌄ list.
            shown = next(((index, result) for index, result in enumerate(history) if result['created_at'] == current), None)
            if shown:
                card(*shown, prefix='current_record_')
            else:
                st.caption(f'{mode} 尚無回測紀錄')
        with switch, st.container(key='history_mode'):
            st.session_state['history_mode_long'] = mode == 'long'
            st.toggle('long', key='history_mode_long', on_change=change_mode,
                      help='切換 short／long 回測紀錄，並同步回測 mode；不執行回測。')
        with more, st.container(key='history_more'):
            with st.popover('⌄', help='切換回測紀錄、標記 Benchmark 與清除紀錄', use_container_width=True):
                with st.container(key='history_more_records'):
                    st.markdown(f'**回測紀錄 · {mode}**')
                    with st.container(key='history_more_list'):
                        if not history:
                            st.caption('尚無回測紀錄')
                        for index, result in enumerate(history):
                            card(index, result)
                    with st.container(key='history_clear_footer'):
                        st.button('清除回測紀錄', key='clear_backtest_history', on_click=clear_records,
                                  disabled=(mode in clearing or not chronological or
                                            (len(chronological) == 1 and not work_pending)),
                                  help='立即移除目前模式的紀錄並保留 Benchmark。已送出的回測結果稍後一併清理。')


def history_previews(data):
    if not data:
        return []
    return [dict(id=result['created_at'], title=f"{'Benchmark' if result['display_new_record'] else f'No. {index+1:02d}'} · {result['mode']}", marked=bool(result.get('marked')), new_record=result['display_new_record'],
                 card_label=f"{'Benchmark' if result['display_new_record'] else f'No. {index+1:02d}'} | {pd.Timestamp(result['created_at']).tz_convert('Asia/Taipei'):%m/%d %H:%M:%S} | {format_summary_value(result['Summary'].get('TotalProfit'))}",
                 rows=[[str(key), format_summary_value(value)] for key, value in result['Summary'].items()])
            for index, result in enumerate(history_cards_for_mode(data, st.session_state['history_mode'], st.session_state.get('history_limit', 5)))]


def render_diagnostics():
    if 'run_log' in st.session_state:
        with st.expander('執行紀錄'):
            st.code(st.session_state['run_log'])
    if 'last_profile' in st.session_state:
        profile = st.session_state['last_profile']
        st.caption(
            '本次重用資料與特徵：'+('是' if profile['reused_features'] else '否（首次載入／手動初始化）'))
        names = {'workspace_setup': '工作區初始化', 'data_and_features': '載入資料／準備特徵',
                 'feature_cache_save': '本機特徵快取儲存',
                 'trade_loop': '策略逐棒模擬', 'result_processing': '結果整理與 Summary',
                 'simulation_and_summary': '策略模擬與 Summary', 'snapshot_save': '快照儲存',
                 'worker_total': '回測程序合計', 'request_total': '回測請求合計（含程序啟動）'}
        with st.expander('本次分段耗時'):
            timings = dict(profile['timings'])
            if 'trade_loop' in timings:
                timings.pop('simulation_and_summary')
                timings = {key: timings[key] for key in names if key in timings}
            dataframe(pd.DataFrame([{'階段': names.get(k, k), '秒': round(v, 3)}
                                    for k, v in timings.items()]), hide_index=True, key='profile_timings')
            if 'progress_metrics' in profile:
                metrics = profile['progress_metrics']
                st.caption(f"進度傳送：{metrics['events']:,} 次，工作程序耗時 {metrics['report_seconds']:.4f} 秒（已包含在模擬時間內）。")


TOPICS = ['回測工作區與績效', '交易與 KBar 分析', '欄位研究']
TOPIC_IDS = ['workspace', 'trades', 'research']
TOPIC_LABELS = dict(zip(TOPICS, ['② 策略編輯 & 測試', '③ 回測結果分析', '① 資料研究 & 分析']))
PANE_WEIGHTS = (39, 61)
for setting, value in load_design_preferences().items():
    st.session_state.setdefault('studio_'+setting, value)
if 'studio_profile' not in st.session_state:
    st.session_state['studio_profile'] = load_ui_profile()
APPEARANCES = {'light': '淺色', 'oled': 'OLED 深色'}
# Session state is recreated on browser refresh. Keep these display choices
# in the URL so they are available before the first widget/chart is rendered.
if 'topic' not in st.session_state:
    saved_topic = load_topic()
    view = st.query_params.get('view', saved_topic)
    if view == 'statistics':
        view = 'workspace'
        st.query_params['view'] = view
        st.session_state['_scroll_to_conditions'] = True
    st.session_state['topic'] = TOPICS[TOPIC_IDS.index(view)] if view in TOPIC_IDS else TOPICS[0]
    if view in TOPIC_IDS and view != saved_topic:
        try:
            save_topic(view)
        except OSError as error:
            st.toast(f'分頁已還原，但本機偏好儲存失敗：{error}')
if 'appearance' not in st.session_state:
    saved_appearance = load_appearance()
    url_appearance = st.query_params.get('theme')
    st.session_state['appearance'] = APPEARANCES.get(url_appearance, APPEARANCES[saved_appearance])
    # Migrate existing bookmarked/refresh URLs too, so current OLED users do
    # not need to toggle the dropdown again before closing the page.
    if url_appearance in APPEARANCES and url_appearance != saved_appearance:
        try:
            save_appearance(url_appearance)
        except OSError as error:
            st.toast(f'外觀已套用，但本機偏好儲存失敗：{error}')


def remember_topic():
    st.query_params['view'] = TOPIC_IDS[TOPICS.index(st.session_state['topic'])]
    try:
        save_topic(st.query_params['view'])
    except OSError as error:
        st.toast(f'分頁已切換，但本機偏好儲存失敗：{error}')


if '_requested_topic' in st.session_state:
    st.session_state['topic'] = st.session_state.pop('_requested_topic')
    remember_topic()


def remember_appearance():
    appearance = 'oled' if st.session_state['appearance'] == APPEARANCES['oled'] else 'light'
    st.query_params['theme'] = appearance
    try:
        save_appearance(appearance)
    except OSError as error:
        st.toast(f'外觀已切換，但本機偏好儲存失敗：{error}')


# Preserve editor drafts when their widgets aren't rendered on another topic.
for name in STRATEGY_CLASSES:
    widget_key = 'strategy_'+name
    if widget_key in st.session_state:
        st.session_state[widget_key] = st.session_state[widget_key]
# Streamlit 1.45 tabs eagerly execute every hidden panel. This navigation renders one topic.
if st.session_state.get('topic') in ['回測工作區', '績效圖表']:
    st.session_state['topic'] = TOPICS[0]
elif st.session_state.get('topic') in ['回測交易明細', 'KBar 與技術指標']:
    st.session_state['topic'] = TOPICS[1]
elif st.session_state.get('topic') not in TOPICS:
    st.session_state['topic'] = TOPICS[0]


def cached_header(path):
    cached = snapshot_header(path, refresh=st.session_state.pop('_force_snapshot_reload', False))
    if cached is None:
        st.session_state.pop('snapshot_cache', None)
        return None
    st.session_state['snapshot_cache'] = cached
    return cached[1]


def apply_application_settings():
    """Validate the entire form, persist it, then activate its paths and limit."""
    try:
        workspace_value = st.session_state['workspace_path_draft'].strip()
        snapshot_value = st.session_state['snapshot_path_draft'].strip()
        if not workspace_value or not snapshot_value:
            raise ValueError('策略工作區與本地快照路徑都不可空白')
        workspace = Path(workspace_value).expanduser().resolve()
        snapshot = Path(snapshot_value).expanduser().resolve()
        strategy_source(workspace)
        if snapshot.exists() and not snapshot.is_file():
            raise ValueError('本地快照必須是檔案路徑')
        selected_snapshot = snapshot_header(snapshot)
        snapshot_data = selected_snapshot[1] if selected_snapshot else None
        limit = st.session_state['history_limit_draft']
        from preferences import load_evaluation, normalize_evaluation, save_evaluation
        evaluation = normalize_evaluation({
            'periods': {mode: [st.session_state.get(f'eval_{mode}_start', ''), st.session_state.get(f'eval_{mode}_end', '')]
                        for mode in ('short', 'long')},
            'holdout': {mode: st.session_state.get(f'eval_{mode}_holdout', '') for mode in ('short', 'long')},
            'holdout_uses': load_evaluation().get('holdout_uses', {}),
            'costs': {'point_value': 0., 'capital': 0.,
                      **{key: float(st.session_state.get('eval_'+key, default)) for key, default in
                         (('fee', 0.), ('tax_pct', .002), ('slippage', 0.))}}})
        engine_changed = save_application_settings(workspace, snapshot, limit,
            dict(account_name=st.session_state['engine_account'], start_date=st.session_state['engine_start'],
                 end_date=st.session_state['engine_end'], data_path=st.session_state['engine_data']),
            'oled' if st.session_state['appearance'] == APPEARANCES['oled'] else 'light',
            loss_threshold_pct=st.session_state['loss_threshold_draft'], drawdown_threshold_pct=st.session_state['drawdown_threshold_draft'])
        save_evaluation(evaluation)
    except Exception as error:
        st.session_state['_settings_error'] = f'設定未儲存，保留目前設定：{error}'
        return
    workspace_changed = str(workspace) != str(Path(st.session_state['workspace_path']).resolve())
    snapshot_changed = str(snapshot) != str(Path(st.session_state['snapshot_path']).resolve())
    st.session_state['workspace_path'] = str(workspace)
    st.session_state['snapshot_path'] = str(snapshot)
    st.session_state['history_limit'] = limit
    st.session_state['loss_threshold_pct'] = st.session_state['loss_threshold_draft']
    st.session_state['drawdown_threshold_pct'] = st.session_state['drawdown_threshold_draft']
    st.session_state.pop('_settings_error', None)
    if workspace_changed:
        st.session_state.pop('editor_bundle', None)
        for name in STRATEGY_CLASSES:
            st.session_state.pop('strategy_'+name, None)
            st.session_state.pop('_ace_'+name, None)
    if snapshot_changed:
        for key in ('snapshot_cache', 'history_selection', '_displayed_result'):
            st.session_state.pop(key, None)
        st.session_state.pop('history_mode', None)
        st.session_state.pop('history_selections', None)
    if not snapshot_changed:
        selections = st.session_state.get('history_selections', {})
        for selected_mode in list(selections):
            ids = {item['created_at'] for item in history_for_mode(snapshot_data, selected_mode, limit)}
            if selections[selected_mode] not in ids:
                selections.pop(selected_mode)
        active_mode = st.session_state.get('history_mode', 'short')
        active_ids = {item['created_at'] for item in history_for_mode(snapshot_data, active_mode, limit)}
        if st.session_state.get('history_selection') not in active_ids:
            st.session_state.pop('history_selection', None)
    st.session_state['_settings_notice'] = ('所有設定已儲存。初始化設定已變更，請手動「重新初始化並回測」以更新資料快取。'
                                           if engine_changed else '所有設定已儲存；尚未執行回測。')


saved_paths = load_source_paths()
st.session_state.setdefault('workspace_path', saved_paths.get('workspace_path', str(DEFAULT_STRATEGY)))
st.session_state.setdefault('snapshot_path', saved_paths.get('snapshot_path', str(DEFAULT_SNAPSHOT)))
if 'history_limit' not in st.session_state:
    try:
        existing = cached_header(
            Path(st.session_state['snapshot_path']).expanduser())
        st.session_state['history_limit'] = load_history_limit((existing or {}).get('history_limit', 5))
    except Exception:
        st.session_state['history_limit'] = load_history_limit(5)
for key, value in load_risk_thresholds().items():
    st.session_state.setdefault(key, value)

def apply_roundness():
    """Geometry changes are safe to commit without applying source/engine drafts."""
    try:
        save_roundness(st.session_state['roundness_draft'])
    except OSError as error:
        st.session_state['_roundness_error'] = str(error)
        return
    st.session_state['studio_roundness'] = st.session_state['roundness_draft']
    st.session_state['_reopen_settings'] = True
    st.session_state['_roundness_refresh'] = True


@st.dialog("設定", width="large")
def settings_dialog():
    from filters import remembered_widget
    from slider_ui import adjustable_slider
    with st.container(key='settings_dialog_content'):
        appearance_tab, source_tab = st.tabs(['外觀', '資料來源與快取'])
        with appearance_tab:
            with st.container(key='design_settings_row'):
                colors, shapes, corners = st.columns([1, 1, 1.15], gap='small')
                # Drafts start from the applied design each time; a stale remembered draft would
                # overwrite the saved style on the next roundness or palette rerun.
                drafts = st.session_state.setdefault('_design_drafts', {})
                for draft, applied in (('color_scheme_draft', 'studio_color_scheme'), ('ui_style_draft', 'studio_ui_style')):
                    st.session_state[draft] = drafts.get(draft, st.session_state[applied])
                def keep_draft(draft):
                    drafts[draft] = st.session_state[draft]
                scheme = colors.selectbox('UI 配色', list(COLOR_SCHEMES), format_func=COLOR_SCHEMES.get, key='color_scheme_draft',
                                          on_change=keep_draft, args=('color_scheme_draft',))
                style = shapes.selectbox('按鈕與邊界風格', list(UI_STYLES), format_func=UI_STYLES.get, key='ui_style_draft',
                                         on_change=keep_draft, args=('ui_style_draft',))
                roundness = adjustable_slider(corners, '按鈕與邊界圓角程度', 0, 100,
                    st.session_state.get('studio_roundness', 50), key='roundness_draft', row_key='roundness_adjust',
                    buttons=('roundness_less', 'roundness_more'), on_change=apply_roundness,
                    help='0 為方形，100 為最大圓角。拖曳、點按或輸入數字後自動儲存。')
                if st.session_state.pop('_roundness_refresh', False):
                    st.session_state['_reopen_settings'] = True
                    st.rerun(scope='app')
                if error := st.session_state.pop('_roundness_error', None):
                    st.error(f'圓角未儲存：{error}')
            if st.session_state.pop('_appearance_saved', False):
                st.success('外觀已儲存')
            render_palette_controls(scheme, style, roundness)
        with source_tab:
            reload_column, release_column = st.columns(2, gap='small', vertical_alignment='center')
            with reload_column:
                if st.button('重新讀取快照', use_container_width=True):
                    st.session_state['_force_snapshot_reload'] = True
                    recent_analysis(str(Path(st.session_state['snapshot_path']).resolve())).clear()
                    st.rerun()
            with release_column:
                if st.button('釋放回測快取', use_container_width=True):
                    if backtest_queue().busy():
                        released = False
                    elif 'backtest_worker' in st.session_state:
                        st.session_state.pop('backtest_worker').close()
                        released = True
                    else:
                        slot = shared_worker()
                        released = slot.lock.acquire(blocking=False)
                        if released:
                            try:
                                slot.worker.close()
                            finally:
                                slot.lock.release()
                    if released:
                        release_viewer_data(st.session_state['snapshot_path'])
                        if trade_features_ui := sys.modules.get('trade_feature_ui'):
                            trade_features_ui.indexed_bars.clear()
                        from research_ui import prepared, prepared_features
                        prepared.clear()
                        prepared_features.clear()
                        for key in ('_research_python_values', '_research_result', '_research_batch_result', '_research_batch_recent',
                                    '_research_csv', '_research_batch_csv', '_research_table_csv'):
                            st.session_state.pop(key, None)
                        st.success('已釋放記憶體快取；下次按需載入。更新資料請手動初始化。')
                    else:
                        st.warning('回測執行中，結束後即可釋放快取。')
            try:
                settings = engine_runtime.load_settings()
            except (OSError, ValueError, TypeError):
                settings = dict(account_name='', start_date=None, end_date='today', data_path=None)
            with st.container(key='application_settings'):
                remembered_widget(st.text_input, '策略工作區', value=st.session_state['workspace_path'], key='workspace_path_draft')
                remembered_widget(st.text_input, '本地快照', value=st.session_state['snapshot_path'], key='snapshot_path_draft')
                remembered_widget(st.number_input, '保存回測次數', min_value=1, max_value=100, value=st.session_state['history_limit'], step=1, key='history_limit_draft',
                                help='short／long 各自保留最多 N 次；按下方「儲存」記住設定，成功回測時按上限淘汰舊紀錄。')
                with st.expander('風險統計門檻'):
                    remembered_widget(st.number_input, '虧損門檻（%，輸入正值）', min_value=.01, max_value=100., value=float(st.session_state['loss_threshold_pct']), step=.1,
                                    format='%.2f', key='loss_threshold_draft', help='依 exit_price / entry_price < 1 − 門檻 / 100 計算筆數，與工作區原公式一致。')
                    remembered_widget(st.number_input, 'MDD 門檻（%，輸入負值）', max_value=-.01, value=float(st.session_state['drawdown_threshold_pct']), step=1., format='%.2f',
                                    key='drawdown_threshold_draft', help='依權益曲線回撤（佔初始資金 %）計算跌破門檻的區段數；回到高點才結束一個區段，未回復的末段也計入。舊紀錄沿用 Records.drawdown。')
                with st.expander('回測期間與交易成本'):
                    from preferences import load_evaluation
                    evaluation = load_evaluation()
                    st.caption('期間在執行回測時套用，不需重新初始化；特徵仍以完整資料計算，起始日前的 K 棒只用於指標暖機。空白代表不限制。')
                    for mode in ('short', 'long'):
                        start_column, end_column = st.columns(2, gap='small')
                        start, end = evaluation['periods'][mode]
                        remembered_widget(start_column.text_input, f'{mode} 起始日期', value=start, key=f'eval_{mode}_start',
                                          placeholder='YYYY-MM-DD')
                        remembered_widget(end_column.text_input, f'{mode} 結束日期', value=end, key=f'eval_{mode}_end',
                                          placeholder='YYYY-MM-DD')
                    hold_short, hold_long = st.columns(2, gap='small')
                    for column, mode in ((hold_short, 'short'), (hold_long, 'long')):
                        uses = evaluation.get('holdout_uses', {}).get(mode, 0)
                        remembered_widget(column.text_input, f'{mode} 保留期起始日', value=evaluation['holdout'][mode],
                                          key=f'eval_{mode}_holdout', placeholder='YYYY-MM-DD',
                                          help=f'設定後一般回測只跑到前一天；保留期只用「資料操作 → 以保留期回測」查看。已使用 {uses} 次。')
                    costs = evaluation['costs']
                    fee_column, tax_column, slip_column = st.columns(3, gap='small')
                    remembered_widget(fee_column.number_input, '單邊每口手續費', min_value=0., value=float(costs['fee']), step=1.,
                                      key='eval_fee')
                    remembered_widget(tax_column.number_input, '交易稅率（%）', min_value=0., max_value=5., value=float(costs['tax_pct']),
                                      step=.001, format='%.4f', key='eval_tax_pct', help='股價指數期貨法定稅率為 0.002%，按成交金額單邊計。')
                    remembered_widget(slip_column.number_input, '單邊滑價（點）', min_value=0., value=float(costs['slippage']), step=1.,
                                      key='eval_slippage')
                    st.caption('每點金額使用 StrategyConfig.multipler；資金以 StrategyConfig.margin × 最大持倉口數計算（滿倉所需原始保證金），'
                               '權益 MDD % 與回撤區段門檻都以它為分母。要改數字請直接編輯 StrategyConfig。')
                    st.caption('扣成本淨損益與權益 MDD 以每根 K 棒計價：持倉期間用 K 棒低點（空單用高點）計算浮動虧損。只影響之後的回測。')
                with st.expander('回測初始化設定'):
                    remembered_widget(st.text_input, '回測帳號', value=settings['account_name'], key='engine_account')
                    remembered_widget(st.text_input, '起始日期', value=settings['start_date'] or '', key='engine_start', help='YYYY-MM-DD；空白代表不限制。')
                    remembered_widget(st.text_input, '結束日期', value=settings['end_date'] or '', key='engine_end', help='YYYY-MM-DD，或 today 代表執行當日。')
                    remembered_widget(st.text_input, '回測資料目錄', value=settings['data_path'] or '', key='engine_data', help='空白沿用專案 DATA_PATH/train；相對路徑以專案根目錄為基準。')
                st.caption('資料集與特徵變更需手動初始化。')
                if '_settings_error' in st.session_state:
                    st.error(st.session_state['_settings_error'])
                elif '_settings_notice' in st.session_state:
                    st.success(st.session_state['_settings_notice'])
                with st.container(key='settings_footer'):
                    _, save_column = st.columns([2, 1], gap='small')
                    with save_column:
                        submitted = st.button('儲存', on_click=apply_application_settings, type='primary', use_container_width=True)
            if submitted and '_settings_error' not in st.session_state:
                st.toast(st.session_state['_settings_notice'])
                st.rerun()


def navigation_status_style():
    """Each step shows where it stands: researched field, latest record, trades in view."""
    statuses = []
    batch = st.session_state.get('_research_batch_result')
    statuses.append(f"欄位 {batch['config']['field']}" if batch and batch.get('config', {}).get('field') else '')
    latest = ''
    try:
        cached = st.session_state.get('snapshot_cache')
        history = history_for_mode(cached[1], st.session_state.get('history_mode', 'short')) if cached else []
        if history:
            latest = '最新 '+pd.Timestamp(history[0]['created_at']).tz_convert('Asia/Taipei').strftime('%m/%d %H:%M')
    except (TypeError, ValueError, KeyError, IndexError):
        latest = ''
    statuses.append(latest)
    statuses.append(st.session_state.get('_nav_status_trades', ''))
    rules = ''.join(
        f'.st-key-top_navigation [role="radiogroup"]>label:nth-of-type({index}) [data-testid="stMarkdownContainer"] p::after'
        f'{{content:"{escape(text).replace(chr(34), "")}";display:block;font-size:10.5px;font-weight:400;line-height:1.2;color:var(--studio-muted);opacity:.85}}'
        for index, text in enumerate(statuses, 1) if text)
    return f'<style>{rules}</style>' if rules else ''


layout_names = {TOPICS[0]: ('workspace', 'workspace_left', 'workspace_right'),
                TOPICS[1]: ('trades', 'trade_panel', 'kbar_panel'),
                TOPICS[2]: ('research', 'research_left', 'research_right')}
# Apply theme and history dimensions before streaming any visible widgets.
appearance = 'oled' if st.session_state['appearance'] == APPEARANCES['oled'] else 'light'
st.session_state['studio_appearance'] = appearance
inject_theme(appearance)
resizable_panels(*layout_names[st.session_state['topic']],
                 ratio=PANE_WEIGHTS[0]/sum(PANE_WEIGHTS), min_left=240, min_right=300)

with st.container(key='global_header'):
    with st.container(key='topbar'):
        breadcrumb, navigation, theme_control, settings = st.columns(
            [2.1, 5.5, 1.2, .4], gap='small', vertical_alignment='center')
        with breadcrumb:
            st.markdown(
                f'<div class="studio-brand-inline">策略回測工作區 <span>{escape(Path(st.session_state["workspace_path"]).name)}</span></div>', unsafe_allow_html=True)
        with navigation, st.container(key='top_navigation'):
            st.markdown(navigation_status_style(), unsafe_allow_html=True)
            topic = st.radio('檢視主題', [TOPICS[2], *TOPICS[:2]], key='topic',
                             format_func=lambda name: TOPIC_LABELS.get(name, name),
                             horizontal=True, label_visibility='collapsed', on_change=remember_topic)
        with theme_control, st.container(key='appearance_control'):
            theme_choice = st.selectbox(
                '外觀模式', ['淺色', 'OLED 深色'], key='appearance', label_visibility='collapsed', on_change=remember_appearance)
        with settings, st.container(key='source_settings'):
            reopen_settings = st.session_state.pop('_reopen_settings', False)
            opened = st.button('⋯', key='open_settings_dialog', use_container_width=True)
            if opened:
                # A fresh open shows the applied design; reruns inside the dialog keep the drafts.
                st.session_state.pop('_design_drafts', None)
            if opened or reopen_settings:
                settings_dialog()
    with st.container(key='global_result_bar'):
        history_slot = st.container(key='global_history')
        with st.container(key='global_summary'):
            summary_slot = st.container()
            progress_slot = st.container(key='backtest_progress')
    shell_slot = st.container()
    with st.container(key=TOPIC_IDS[TOPICS.index(topic)]+'_context'):
        market_controls = None
        if topic == TOPICS[0]:
            st.subheader(TOPIC_LABELS[topic])
        else:
            titles = {TOPICS[1]: '回測結果分析', TOPICS[2]: '資料研究 & 分析'}
            columns = st.columns([1.1, 1.5, 1.4, 1.25, 3] if topic == TOPICS[2] else
                                 [1.1, 1.5, 1.4, 1.25], gap='small', vertical_alignment='center')
            columns[0].subheader(titles[topic])
            market_controls = columns[1:4]
            research_reference_slot = columns[4] if topic == TOPICS[2] else None
appearance = 'oled' if theme_choice == 'OLED 深色' else 'light'
workspace = st.session_state['workspace_path']
snapshot_path = st.session_state['snapshot_path']
path = Path(snapshot_path).expanduser().resolve()
workspace_path = Path(workspace).resolve()
history_context = (str(workspace_path), str(path))
queue = backtest_queue()
observed = st.session_state.setdefault('_observed_backtest_outcomes', {})
if history_context not in observed:
    existing_outcome = queue.view(path)[2]
    observed[history_context] = existing_outcome.get('id', id(existing_outcome)) if existing_outcome else None
st.session_state['studio_appearance'] = appearance
if 'history_mode' not in st.session_state:
    from preferences import load_filter_preferences
    saved_mode = load_filter_preferences('shared-mode').get('mode', 'short')
    st.session_state['history_mode'] = saved_mode if saved_mode in ('short', 'long') else 'short'
    st.session_state['execution_mode_long'] = st.session_state['history_mode'] == 'long'

workspace_left = workspace_right = None
if topic == TOPICS[0]:
    left, right = st.columns(PANE_WEIGHTS, gap='large')
    workspace_left = left.container(key='workspace_left')
    workspace_right = right.container(key='workspace_right')
    with workspace_left:
        with st.container(key='workspace_strategy_card', border=True):
            render_workspace_editor(workspace, snapshot_path, appearance)

run_state = queue.view(path)
outcome = run_state[2]
if outcome:
    st.session_state['run_log'] = outcome['log']
    if outcome.get('profile'):
        st.session_state['last_profile'] = outcome['profile']
        if outcome.get('live') is not None:
            remember_live_market(path, outcome['live'])
with progress_slot:
    pending = refresh_snapshot_writes(path)
clearing, clear_result = history_changes(path)
if clear_result and clear_result['id'] != st.session_state.get('_shown_history_clear'):
    st.session_state['_shown_history_clear'] = clear_result['id']
    if clear_result.get('error'):
        st.error(f"清除回測紀錄失敗：{clear_result['error']}")
    else:
        st.toast(f"已清除 {clear_result['removed']} 筆 {clear_result['mode']} 紀錄，保留 Benchmark。")
data = None
header = None
if path.is_file():
    try:
        header = cached_header(path)
    except Exception as error:
        st.error(f'快照讀取失敗：{error}')
analysis_header = visible_snapshot(latest_snapshot(header, pending), clearing)
if analysis_header:
    if st.session_state.get('_restored_history_context') != history_context:
        selections = load_result_selections(workspace, path)
        if '_restored_history_context' not in st.session_state:
            selections.update(st.session_state.get('history_selections', {}))
            if st.session_state.get('history_selection'):
                selections[st.session_state['history_mode']] = st.session_state['history_selection']
        st.session_state['_restored_history_context'] = history_context
        st.session_state['history_selections'] = {mode: value for mode, value in selections.items()
            if value in {item['created_at'] for item in history_for_mode(analysis_header, mode, st.session_state.get('history_limit', 5))}}
        st.session_state['history_selection'] = st.session_state['history_selections'].get(st.session_state['history_mode'])
    if outcome and (outcome_id := outcome.get('id', id(outcome))) != observed[history_context]:
        observed[history_context] = outcome_id
        live = outcome.get('live') or {}
        completed_workspace = outcome.get('workspace', live.get('metadata', {}).get('workspace'))
        mode = outcome.get('mode', live.get('mode'))
        if outcome.get('profile') and str(completed_workspace) == str(workspace_path) and mode is not None and mode not in clearing:
            selections = st.session_state['history_selections']
            if selections.pop(mode, None) is not None:
                remember_result_choice(mode, None)
            if mode == st.session_state['history_mode']:
                st.session_state['history_selection'] = None
    data = select_result(analysis_header, st.session_state.get('history_selection'), mode=st.session_state['history_mode'])

if topic == TOPICS[2]:
    from filters import remembered_widget
    with research_reference_slot:
        versions = {item['created_at']: item['mode'] for mode in ('short', 'long')
                    for item in history_for_mode(analysis_header, mode)}

        def reference_label(created_at):
            try:
                time = pd.Timestamp(created_at)
                stamp = (time.tz_convert('Asia/Taipei') if time.tzinfo else time).strftime('%m/%d %H:%M:%S')
            except (TypeError, ValueError):
                stamp = created_at
            return f'{stamp} · {versions[created_at]}'

        if versions:
            choices = list(versions)
            current = data['created_at'] if data else None
            reference = remembered_widget(st.selectbox, '回測紀錄', choices,
                index=choices.index(current) if current in versions else 0,
                format_func=reference_label, key='research_reference_record')
            if reference != current:
                data = select_result(analysis_header, reference, mode=versions[reference])

if topic != TOPICS[2]:
    with summary_slot:
        display_summary(data['Summary'] if data else {}, data['Records'] if data and data.get('history_available', True) else None,
                        previous_latest_result(analysis_header, data),
                        history_for_mode(analysis_header, data['mode'] if data else st.session_state['history_mode']),
                        created_at=data['created_at'] if data else None, equity=record_equity(data))
with progress_slot:
    if run_state[0] or run_state[1] or pending or clearing:
        monitor_backtests(path, outcome, tuple(pending), analysis_header, clearing, clear_result)
    elif topic != TOPICS[2]:
        render_backtest_progress(path, run_state, analysis_header, clearing)
if topic != TOPICS[2]:
    with history_slot:
        render_history(analysis_header, path, clearing, work_pending=bool(run_state[0] or run_state[1] or pending))
with shell_slot:
    bundle = st.session_state.get('editor_bundle', {})
    mode_history = history_for_mode(analysis_header, st.session_state['history_mode'])
    latest = select_result(analysis_header, mode=st.session_state['history_mode']) if mode_history else None
    latest_items = (summary_items(latest['Summary'], latest['Records'], previous_latest_result(analysis_header, latest),
                                  mode_history, created_at=latest['created_at'], equity=record_equity(latest)) if latest else [])
    latest_label = latest['created_at']+' · '+latest['mode'] if latest else '尚無回測結果'
    action = pinned_header(history_previews(analysis_header), {bundle['path']+':'+name: code for name, code in bundle.get('classes', {}).items()},
                           latest_summary=latest_items, latest_label=latest_label,
                           snapshot_context=str(path.resolve()), editor_workspace=bundle.get('path', ''),
                           history_mode=st.session_state['history_mode'], history_writing=bool(pending or clearing))
    if isinstance(action, dict) and action.get('type') in ('delete_history', 'set_history_mark', 'set_history_record') and action.get('token') != st.session_state.get('_history_action_token'):
        st.session_state['_history_action_token'] = action.get('token')
        if action.get('context') == str(path.resolve()) and not (pending or clearing):
            try:
                deleting = action['type'] == 'delete_history'
                changed = (delete_history(path, action.get('id')) if deleting else
                           set_history_record(path, action.get('id')) if action['type'] == 'set_history_record' else
                           set_history_mark(path, action.get('id'), action.get('marked')))
                if changed:
                    st.session_state.pop('snapshot_cache', None)
                    if deleting and st.session_state.get('history_selection') == action['id']:
                        st.session_state.pop('history_selection', None)
                    if deleting:
                        selections = st.session_state.get('history_selections', {})
                        st.session_state['history_selections'] = {mode: value for mode, value in selections.items() if value != action['id']}
                    st.toast('已刪除回測紀錄' if deleting else '已設為 Benchmark' if action['type'] == 'set_history_record' else ('已標記回測紀錄' if action.get('marked') else '已取消標記'))
                    st.rerun()
            except (OSError, ValueError) as error:
                st.error(f'無法更新回測紀錄：{error}')

if topic == TOPICS[1] and st.session_state.get('_parameter_trade'):
    from parameter_ui import selected_trial
    trial = selected_trial(workspace)
    if trial:
        data = trial


def parameter_section(current_data=None, gated=False):
    # Inside the workspace views the validation renders as soon as its view is chosen;
    # only the no-record page keeps the explicit open button.
    with st.container(key='parameter_validation_section', border=True):
        if st.session_state.pop('_scroll_to_validation', False):
            st.session_state['_parameter_validation_open'] = True
            st.markdown('<span data-analysis-jump="parameter_validation_section" hidden></span>', unsafe_allow_html=True)
        if gated and not st.session_state.get('_parameter_validation_open'):
            if st.button('開啟策略驗證', key='open_parameter_validation'):
                st.session_state['_parameter_validation_open'] = True
                st.session_state['_scroll_to_validation'] = True
                st.rerun()
            return
        from parameter_ui import render_parameter_validation
        with st.container(key='parameter_validation_content'):
            render_parameter_validation(workspace, st.session_state.get('execution_mode', st.session_state['history_mode']),
                                        current_data, appearance)


if data is None:
    st.info(f"{st.session_state['history_mode']} 尚無回測紀錄，請切換模式或執行回測。" if header else '尚無回測快照。請在「策略編輯 & 測試」執行回測，或重新讀取已匯出的快照。')
    if workspace_right is not None:
        with workspace_right:
            parameter_section(gated=True)
else:
    result_identity = (str(path.resolve()), data['created_at'])
    analysis_cache = recent_analysis(result_identity[0])
    analysis_cache.configure(analysis_header)
    data = {**data, '_analysis_cache': analysis_cache}
    if st.session_state.get('_displayed_result') != result_identity:
        st.session_state['_displayed_result'] = result_identity
        for key in ('_period_selections', '_condition_period', 'annual_statistics', 'monthly_statistics'):
            st.session_state.pop(key, None)
        st.session_state['trade_selection_epoch'] = st.session_state.get(
            'trade_selection_epoch', 0)+1
        for key in list(st.session_state):
            if key.startswith('dates-'):
                del st.session_state[key]
    if not data.get('history_available', True):
        st.warning('此舊紀錄只保存 Summary，沒有交易與 KBar，無法還原該次圖表。之後的新回測會保存完整分析資料。')
    records = data['Records']
    if topic == TOPICS[0]:
        from strategy_review import show_strategy_version
        mode_history = history_for_mode(analysis_header, data['mode'])
        baseline = record_baseline(mode_history)
        if baseline and baseline['created_at'] == data['created_at']:
            previous = comparison_baseline(mode_history, data['created_at'])
            baseline = next((item for item in mode_history
                             if previous and item['created_at'] == previous['created_at']), None)
        if baseline:
            baseline = {**select_result(analysis_header, baseline['created_at'], data['mode']),
                        '_snapshot_path': str(path), '_analysis_cache': analysis_cache}
            if not baseline.get('history_available'):
                baseline = None
        data = {**data, '_snapshot_path': str(path), '_benchmark': baseline}
        with workspace_left:
            render_diagnostics()
        with workspace_right:
            from workspace_overview import render_overview, request_view, view_switch
            # Requests from other pages pick the view that holds their target before the switch mounts.
            if st.session_state.get('_scroll_to_validation'):
                request_view('策略驗證')
            elif any(st.session_state.get(name) for name in
                     ('_scroll_to_conditions', '_return_to_condition_origin', '_return_to_period_origin')):
                request_view('統計')
            analysis_view = view_switch()
            if analysis_view == '統計':
                if st.session_state.pop('_scroll_to_conditions', False):
                    st.markdown('<span data-analysis-jump="statistics_right" hidden></span>', unsafe_allow_html=True)
                if st.session_state.pop('_return_to_condition_origin', False):
                    st.markdown('<span data-analysis-return="true" hidden></span>', unsafe_allow_html=True)
                if st.session_state.pop('_return_to_period_origin', False):
                    st.markdown('<span data-analysis-jump="statistics_left" hidden></span>', unsafe_allow_html=True)
                with st.container(key='workspace_statistics_row'):
                    with st.container(key='statistics_left', border=True):
                        selected_period = render_analytics(records, data, 'period')
                    with st.container(key='statistics_right', border=True):
                        condition_records = records
                        if selected_period is not None:
                            year, month = selected_period
                            closed = pd.to_datetime(records.close_Time, errors='coerce')
                            mask = closed.dt.year == year
                            if month is not None:
                                mask &= closed.dt.month == month
                            condition_records = records.loc[mask]
                        render_analytics(condition_records, data, 'reason')
            elif analysis_view == '績效圖表':
                with st.container(key='performance_section', border=True):
                    st.subheader('績效圖表', help='用上方標籤選擇要畫的圖，選擇會記住。累積損益、每日回撤與月年損益按進場日期歸屬。')
                    show_strategy_version(data, baseline, load_historical_draft)
                    render_analytics(records, data, 'performance')
            elif analysis_view == '滾動評估':
                from rolling_ui import render_rolling
                render_rolling(data, run_rolling_restarts, history_for_mode(analysis_header, data['mode']))
            elif analysis_view == '策略驗證':
                parameter_section(data)
            else:
                render_overview(data)
            from drill_drawer import render_drill_drawer
            render_drill_drawer(data, path)
    elif topic in TOPICS[1:]:
        research = topic == TOPICS[2]
        expected = None
        _, left_key, right_key = layout_names[topic]
        left, right = st.columns(PANE_WEIGHTS, gap='large')
        left_pane, right_pane = left.container(key=left_key), right.container(key=right_key)
        if research:
            status_slot = right_pane.empty()

            def report_research(current, tool):
                with status_slot.container():
                    st.subheader('分析結果')
                    st.info(f'[{tool}] 分析中 {current}/8')

            _, _, _, ids = persisted_trade_rows(data, path)
            selected = records.iloc[ids] if ids else None
        else:
            with left_pane, st.container(key='trade_details_card', border=True):
                if data.get('_validation_trial'):
                    label, back = st.columns([2, 1], gap='small', vertical_alignment='center')
                    label.caption(f"策略驗證 · {data['_validation_trial']}")
                    if back.button('← 回到策略驗證', key='return_to_parameter_validation'):
                        st.session_state.pop('_parameter_trade', None)
                        st.session_state['_requested_topic'] = TOPICS[0]
                        st.session_state['_scroll_to_validation'] = True
                        st.rerun()
                selected, filtered_trades, trade_filters = render_transactions(data, path, include_cohort=True)
        with left_pane if research else right_pane:
            try:
                if data.get('bars_file'):
                    bars_identity = file_identity(path.parent / data['bars_file'])
                    data = {**data, **read_bars(*bars_identity), '_bars_identity': bars_identity}
            except FileNotFoundError:
                st.info('交易明細已更新，這批原始 KBar 正在準備供查閱。')
            else:
                if research:
                    expected = render_kbars(data, selected, lambda names, program, scale:
                                            render_research_export(workspace, appearance, names, program, scale),
                                            batch_research=True, allow_research=False, market_controls=market_controls,
                                            report_research=report_research)
                else:
                    with st.container(key='trade_kbar_card', border=True):
                        from filters import remembered_widget
                        if '_trade_feature_from_stats' in st.session_state:
                            use_features = st.session_state.pop('_trade_feature_from_stats')
                            st.session_state.setdefault('_filter_widget_drafts', {})['trade_analysis_view'] = (
                                '特徵關聯' if use_features else '走勢與進出場')
                            if use_features:
                                st.session_state.setdefault('_filter_widget_drafts', {})['trade_feature_scope'] = '全部篩選結果'
                        view = remembered_widget(st.radio, '交易分析檢視', ['走勢與進出場', '特徵關聯', '持倉拆解'],
                                                 horizontal=True, label_visibility='collapsed', key='trade_analysis_view')
                        if view == '持倉拆解':
                            from position_ui import render_positions
                            render_positions(data, filtered_trades, selected)
                        elif view == '特徵關聯':
                            from trade_feature_ui import render_trade_features
                            render_trade_features(data, filtered_trades, selected, trade_filters, market_controls)
                        else:
                            render_kbars(data, selected, allow_research=False, market_controls=market_controls)
        if research:
            from research_results import render_batch_results
            with right_pane:
                render_batch_results(expected, status_slot)
