"""Launch: python -m streamlit run trader/backtester/app.py"""
from layout_shell import pinned_header
from split_layout import resizable_panels
from ui import inject_theme, dataframe, format_summary_value
from theme_options import COLOR_SCHEMES, UI_STYLES
from preferences import load_design_preferences, load_ui_profile, save_roundness
from appearance_ui import render_palette_controls
from code_editor import strategy_editor
from worker import BacktestWorker
from workspace import STRATEGY_CLASSES, save_workspace
from views import render_transactions, render_kbars
from analytics import render_analytics
from preferences import load_topic, save_topic
from preferences import load_result_selections, save_result_selection
from data import clear_history_except_best
from data import (DEFAULT_SNAPSHOT, ROOT, select_result, history_for_mode,
                  delete_history, set_history_mark, set_history_record, previous_latest_result, history_cards_for_mode,
                  snapshot_history, snapshot_history_entries, project_snapshot)
from preferences import load_source_paths, load_appearance, save_appearance, load_history_limit, save_application_settings, load_risk_thresholds
from result_statistics import risk_counts, summary_changes, summary_deltas, comparison_baseline, record_baseline, is_highest_profit
from strategy_loader import DEFAULT_STRATEGY
from viewer_cache import (file_identity, snapshot_header, strategy_source, read_bars,
                          recent_analysis, release_viewer_data, worker_slot, cancel_worker,
                          snapshot_writes, remember_live_market)
import engine_runtime
from pathlib import Path
import sys
import tempfile
import time
from contextlib import nullcontext
from concurrent.futures import CancelledError
import uuid
from html import escape
import math
import json

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title='策略回測工作區', page_icon='📈', layout='wide')


def summary_items(summary, records=None, previous=None, history=None, created_at=None, *, preview=False):
    loss_threshold = st.session_state.get('loss_threshold_pct', 1.5)
    drawdown_threshold = st.session_state.get('drawdown_threshold_pct', -10.)
    risk = ({key: summary.get(key) for key in ('LossBelowThreshold', 'DrawdownEpisodes')} if preview
            else risk_counts(records, loss_threshold, drawdown_threshold))
    changes = summary_changes(summary, records, previous, loss_threshold, drawdown_threshold, current_risk=risk)
    show_deltas = len(history or []) > 1
    baseline = comparison_baseline(history, created_at)
    designated = record_baseline(history)
    deltas = summary_deltas(summary, records, baseline, loss_threshold, drawdown_threshold, current_risk=risk)
    summary = {**summary, **risk}
    labels = {'TotalProfit': '回測總損益', 'WinRate': '勝率',
              'ProfitRatio': '盈虧比', 'TotalTrade': '回測交易筆數',
              'LossBelowThreshold': f'虧損 < -{format_summary_value(loss_threshold)}%',
              'DrawdownEpisodes': f'MDD < {format_summary_value(drawdown_threshold)}%'}
    items = []
    for key in labels:
        value = summary.get(key)
        try:
            number = float(value)
            value = (f'{number:,.0f}' if key in [
                     'TotalTrade', 'TotalProfit', 'LossBelowThreshold', 'DrawdownEpisodes'] else f'{number:,.2f}') if math.isfinite(number) else str(value)
            if key == 'WinRate':
                value += '%'
        except (TypeError, ValueError):
            value = '—' if value is None else str(value)
        difference = deltas[key]
        if not show_deltas:
            delta = None
        elif difference is None:
            delta = '(—)'
        else:
            precision = 2 if key in ('WinRate', 'ProfitRatio') else 0
            difference = abs(difference) if difference == 0 else difference
            delta = f"({'+' if difference > 0 else ''}{difference:,.{precision}f}{'%' if key == 'WinRate' else ''})"
        items.append({'key': key, 'label': labels[key], 'value': value, 'change': changes[key],
                      'delta': delta, 'delta_change': (int(difference > 0)-int(difference < 0)) if difference is not None else 0,
                      'record_high': key == 'TotalProfit' and (designated.get('created_at') == created_at if designated and designated.get('new_record') is True else is_highest_profit(summary, history))})
    return items


def display_summary(summary, records=None, previous=None, history=None, created_at=None):
    display_summary_items(summary_items(summary, records, previous, history, created_at))


def display_summary_items(items, prefix='metric_'):
    colors = {1: 'var(--studio-down)', -1: 'var(--studio-up)', 0: 'var(--studio-foreground)'}
    rules = ''.join(
        f'.st-key-{prefix}{item["key"]} [data-testid="stMetricValue"]{{color:{"#d6a66d" if item["record_high"] else colors[item["change"]]}!important}}'
        f'.st-key-{prefix}{item["key"]} [data-testid="stMetricDelta"],.st-key-{prefix}{item["key"]} [data-testid="stMetricDelta"] *{{color:{"#d6a66d" if item["key"] == "TotalProfit" and item["record_high"] else colors[item["delta_change"]]}!important}}'
        for item in items)
    st.markdown('<style>'+rules+'</style>', unsafe_allow_html=True)
    for column, item in zip(st.columns(6, gap='small'), items):
        with column, st.container(key=prefix+item['key']):
            st.metric(item['label'], item['value'], delta=item['delta'], delta_color='off')


def remember_result_choice(mode, created_at):
    try:
        save_result_selection(st.session_state['workspace_path'], st.session_state['snapshot_path'], mode, created_at)
    except OSError as error:
        st.warning(f'本次回測選取仍保留，但本機保存失敗：{error}')


def stop_backtest():
    active = st.session_state.get('_active_backtest_worker')
    if active is not None:
        worker, slot, lease = active
        if slot is None:
            cancel_worker(worker)
        else:
            slot.cancel(lease)
    st.session_state['_backtest_stopped'] = True


def shared_worker():
    identity = (BacktestWorker.__module__, BacktestWorker.__qualname__, BacktestWorker.protocol_version)
    return worker_slot(identity, BacktestWorker)


def execute_backtest(workspace, snapshot_path, mode, fresh_data, progress_widgets):
    worker = st.session_state.get('backtest_worker')
    if worker is None or getattr(worker, 'protocol_version', None) != BacktestWorker.protocol_version:
        if worker is not None:
            worker.close()
        worker = None
    slot = shared_worker() if worker is None else None
    lease = object()
    if slot is not None:
        if not slot.acquire(lease):
            st.warning('另一個網頁正在執行回測，請等這次回測結束。')
            return
        worker = slot.worker
    try:
        st.session_state['_active_backtest_worker'] = worker, slot, lease
        return execute_with_worker(worker, workspace, snapshot_path, mode, fresh_data, progress_widgets)
    finally:
        if slot is not None:
            slot.release()
        st.session_state.pop('_active_backtest_worker', None)


def render_backtest_progress():
    if st.session_state.pop('_backtest_stopped', False):
        st.session_state['backtest_progress_result'] = (0, '已停止回測 · 保留既有結果與已完成的特徵快取')
    value, label = st.session_state.get('backtest_progress_result', (0, None))
    preview_slot = st.empty()
    handoff_slot = st.empty()
    with st.container(key='backtest_progress_row'):
        track, stop = st.columns([1, .03], gap='small', vertical_alignment='bottom')
        with track:
            bar = st.progress(value, text=label)
        with stop:
            stop_slot = st.empty()
    return preview_slot, bar, stop_slot, handoff_slot


def execute_with_worker(worker, workspace, snapshot_path, mode, fresh_data, progress_widgets):
    started = time.perf_counter()
    preview_slot, bar, stop_slot, _ = progress_widgets
    st.session_state.pop('backtest_progress_result', None)
    bar.progress(0, text='準備回測…')
    stop_slot.button('■', key='stop_backtest', help='停止本次回測；保留已保存結果與已完成的特徵快取。', on_click=stop_backtest)
    output = Path(snapshot_path).expanduser().resolve()
    history_limit = st.session_state.get('history_limit', 5)
    writes = snapshot_writes()
    ready = {}
    poll = st.empty()

    def progress(stage, current=None, total=None, elapsed=0, summary=None):
        if stage == 'result_ready':
            current = {'created_at': 'pending', 'mode': mode, 'Summary': summary}
            history = snapshot_history(current, prior_history, history_limit)
            previous = history[1] if len(history) > 1 else None
            items = summary_items(summary, previous=previous, history=history, created_at=current['created_at'], preview=True)
            ready.update(summary=summary, items=items)
            payload = escape(json.dumps({'items': items, 'label': f'{mode} · 回測完成'}, ensure_ascii=False), quote=True)
            with preview_slot.container():
                display_summary_items(items, prefix='preview_metric_')
                st.markdown('<style>.st-key-global_summary [data-testid="stHorizontalBlock"]:has(.st-key-metric_TotalProfit)'
                            '{display:none!important}</style>'
                            f'<span data-studio-backtest-preview="{payload}" hidden></span>', unsafe_allow_html=True)
            stop_slot.empty()
            bar.progress(1., text='回測完成 · 更新分析結果…')
            return
        if stage == 'heartbeat':
            poll.empty()
            return
        labels = {'setup': '初始化工作區', 'cache': '載入本機特徵快取', 'features': '載入資料／準備特徵',
                  'simulation': '策略模擬', 'saving': '儲存回測結果'}
        label = labels.get(stage, stage)
        if current is not None and total:
            fraction = min(1., current/total)
            rate = current/elapsed if elapsed > 0 else 0
            remaining = f'{(total-current)/rate:,.1f} 秒' if rate else '計算中'
            bar.progress(fraction, text=f'{label} · {fraction:.1%} · {current:,}/{total:,}'
                         f' ｜ 已用 {elapsed:,.1f} 秒 ｜ {rate:,.0f} 筆/秒 ｜ 預估剩餘 {remaining}')
        else:
            bar.progress(1. if stage == 'saving' else 0.,
                         text=f'{label}… ｜ 已用 {time.perf_counter()-started:,.1f} 秒 ｜ 總筆數尚未確定')
    try:
        prior_history = [item for item in snapshot_history_entries(cached_header(output))
                         if item.get('mode', 'short') == mode]
        committed = {item['created_at'] for item in prior_history}
        for save_id, job in writes.for_path(output).items():
            if (job['mode'] == mode and save_id not in committed
                    and not job['worker'].snapshot_save(save_id).get('error')):
                earlier = job['result'] or {'created_at': save_id, 'mode': mode, 'Summary': job['summary']}
                prior_history = snapshot_history(earlier, prior_history, job['limit'])
        # Keep the request log alive until a cancelled worker finishes unwinding.
        if '_backtest_log_directory' not in st.session_state:
            st.session_state['_backtest_log_directory'] = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        with nullcontext(st.session_state['_backtest_log_directory'].name) as directory:
            log = Path(directory)/'run.log'
            try:
                result = worker.execute(
                    Path(workspace).resolve(), output,
                    mode, log, fresh_data=fresh_data, progress=progress,
                    history_limit=history_limit,
                    preview_thresholds=(st.session_state.get('loss_threshold_pct', 1.5),
                                        st.session_state.get('drawdown_threshold_pct', -10.)))
            finally:
                st.session_state['run_log'] = log.read_text(
                    encoding='utf-8', errors='replace')[-20000:] if log.exists() else ''
        result['timings']['request_total'] = time.perf_counter()-started
        viewer_result = result.pop('viewer_result', None)
        st.session_state['last_profile'] = result
        st.session_state.pop('history_selection', None)
        st.session_state.setdefault('history_selections', {}).pop(mode, None)
        remember_result_choice(mode, None)
        st.session_state['history_mode'] = mode
        save_id = result.get('save_id')
        if save_id:
            if viewer_result is not None:
                remember_live_market(output, viewer_result)
            writes.register(save_id, dict(path=output, mode=mode, worker=worker, limit=history_limit,
                                          result=viewer_result, **ready))
        else:
            st.toast(f'回測完成，已保存最近 {history_limit} 次結果。')
        completed = f"回測完成 · 總耗時 {result['timings']['request_total']:,.2f} 秒"
        st.session_state['backtest_progress_result'] = (1., completed)
        bar.progress(1., text=completed + (' · 紀錄已排入背景儲存' if save_id else ''))
        if result.get('cache_warning'):
            st.warning(result['cache_warning'])
        stop_slot.empty()
    except CancelledError:
        stop_slot.empty()
        stopped = '已停止回測 · 保留既有結果與已完成的特徵快取'
        st.session_state['backtest_progress_result'] = (0, stopped)
        bar.progress(0, text=stopped)
    except (OSError, RuntimeError, TimeoutError) as error:
        stop_slot.empty()
        bar.progress(0)
        st.error(f'回測未完成，保留前次成功快照：{error}')
    except BaseException:
        raise
    return preview_slot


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


@st.fragment(run_every=.5)
def watch_snapshot_writes(path, expected):
    jobs = snapshot_writes().for_path(path)
    if tuple(jobs) != expected or any(not job['worker'].snapshot_save(save_id)['pending']
                                      for save_id, job in jobs.items()):
        st.rerun()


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


def render_workspace_editor(workspace, snapshot_path, appearance, progress_slot, progress_widgets):
    st.subheader('策略編輯器', help='回測由 backtester 統一執行；資料、帳號與期間使用右上角的「回測初始化設定」。所選腳本只載入策略與相關 helper。\n\n五個策略區塊的修改沿用資料／特徵快取；修改 add_features、Features、週期或資料設定後，需手動「重新初始化並回測」。\n\nCtrl+Enter 執行回測，Ctrl+S 儲存。Ctrl+K 後按 Ctrl+1～4 折疊；⤢ 放大，Esc 退出。')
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
        for name, code in draft.items():
            st.session_state['strategy_'+name] = code
    bundle.setdefault('editor_revision', bundle['hash'])
    with st.form('strategy_editor', enter_to_submit=False):
        replacements = {}
        with st.container(key='strategy_tabs'):
            for tab, name in zip(st.tabs(list(STRATEGY_CLASSES)), STRATEGY_CLASSES):
                with tab:
                    replacements[name] = strategy_editor(name, st.session_state['strategy_'+name],
                                                         bundle['editor_revision'], key='_ace_'+name,
                                                         appearance=appearance, identity=identity+':'+name,
                                                         reset_token=bundle.get('reset_token', ''),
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
    if save_only or run or fresh:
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
            with progress_slot:
                preview = execute_backtest(identity, snapshot_path, mode, fresh, progress_widgets)
                if preview is not None and st.session_state.get('backtest_progress_result', (0,))[0] == 1.:
                    # The worker lease is released and the live result is registered.
                    # A new form submission may now interrupt rendering safely.
                    *_, handoff_slot = progress_widgets
                    handoff_slot.markdown(
                        f'<span data-backtest-handoff="{uuid.uuid4().hex}" hidden></span>', unsafe_allow_html=True)
                return preview


def render_history(data):
    limit = st.session_state.get('history_limit', 5)
    mode = st.session_state['history_mode']
    history = history_cards_for_mode(data, mode, limit)
    current = st.session_state.get('history_selection')
    if history and current not in [item['created_at'] for item in history]:
        current = history_for_mode(data, mode, limit)[0]['created_at']

    def change_mode():
        mode = 'long' if st.session_state['history_mode_long'] else 'short'
        st.session_state['history_mode'] = mode
        st.session_state['history_selection'] = st.session_state.get('history_selections', {}).get(mode)
        st.session_state['execution_mode'] = mode
        st.session_state['execution_mode_long'] = mode == 'long'
        from preferences import save_filter_preferences
        save_filter_preferences('shared-mode', {'mode': mode})

    def choose_result(created_at):
        st.session_state['history_selection'] = created_at
        st.session_state.setdefault('history_selections', {})[mode] = created_at
        remember_result_choice(mode, created_at)

    def card(index, result):
        when = pd.Timestamp(result['created_at']).tz_convert('Asia/Taipei')
        profit = format_summary_value(result['Summary'].get('TotalProfit', '—'))
        title = 'Benchmark' if result['display_new_record'] else f'No. {index+1:02d}'
        st.button(f"{title} | {when:%m/%d %H:%M:%S} | {profit}",
                  key='history_'+result['created_at'], use_container_width=True,
                  type='primary' if result['created_at'] == current else 'secondary',
                  on_click=choose_result, args=(result['created_at'],))

    def clear_records():
        try:
            result = clear_history_except_best(Path(st.session_state['snapshot_path']).expanduser(), mode)
        except (OSError, ValueError) as error:
            st.toast(f'未清除回測紀錄：{error}')
            return
        st.session_state.pop('snapshot_cache', None)
        st.session_state['history_selection'] = result['retained_id']
        st.session_state.setdefault('history_selections', {})[mode] = result['retained_id']
        remember_result_choice(mode, result['retained_id'])
        st.toast(f"已清除 {result['removed']} 筆 {mode} 紀錄，保留目前 Benchmark。")

    with st.container(key='history_heading'):
        title, records, more, switch = st.columns([1, 7.5, .3, .65], gap='small', vertical_alignment='center')
        with title:
            st.markdown('<div role="heading" aria-level="1" class="studio-history-title">回測紀錄</div>', unsafe_allow_html=True)
        with records, st.container(key='history_records'):
            if history:
                columns = st.columns(5, gap='small')
                for index, result in enumerate(history[:5]):
                    with columns[index]:
                        card(index, result)
            else:
                st.caption(f'{mode} 尚無回測紀錄')
        with switch, st.container(key='history_mode'):
            st.session_state['history_mode_long'] = mode == 'long'
            st.toggle('long', key='history_mode_long', on_change=change_mode,
                      help='切換 short／long 回測紀錄，並同步回測 mode；不執行回測。')
        with more, st.container(key='history_more'):
            with st.popover('⌄', help='展開其他回測紀錄與清除功能', use_container_width=True):
                with st.container(key='history_more_records'):
                    st.markdown('**其他回測紀錄**')
                    with st.container(key='history_more_list'):
                        if len(history) <= 5:
                            st.caption('已顯示全部回測紀錄')
                        for index, result in enumerate(history[5:], 5):
                            card(index, result)
                    with st.container(key='history_clear_footer'):
                        st.button('清除回測紀錄', key='clear_backtest_history', on_click=clear_records,
                                  disabled=len(history_for_mode(data, mode)) <= 1)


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


TOPICS = ['回測工作區與績效', '交易與 KBar 分析']
TOPIC_IDS = ['workspace', 'trades']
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
        engine_changed = save_application_settings(workspace, snapshot, limit,
            dict(account_name=st.session_state['engine_account'], start_date=st.session_state['engine_start'],
                 end_date=st.session_state['engine_end'], data_path=st.session_state['engine_data']),
            'oled' if st.session_state['appearance'] == APPEARANCES['oled'] else 'light',
            loss_threshold_pct=st.session_state['loss_threshold_draft'], drawdown_threshold_pct=st.session_state['drawdown_threshold_draft'])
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

def step_roundness(amount):
    value = max(0, min(100, st.session_state.get('roundness_draft', 50) + amount))
    st.session_state['roundness_draft'] = value
    st.session_state.setdefault('_filter_widget_drafts', {})['roundness_draft'] = value
    apply_roundness()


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
    with st.container(key='settings_dialog_content'):
        appearance_tab, source_tab = st.tabs(['外觀', '資料來源與快取'])
        with appearance_tab:
            with st.container(key='design_settings_row'):
                colors, shapes, corners = st.columns([1, 1, 1.15], gap='small')
                scheme = remembered_widget(colors.selectbox, 'UI 配色', list(COLOR_SCHEMES), index=list(COLOR_SCHEMES).index(st.session_state['studio_color_scheme']), format_func=COLOR_SCHEMES.get, key='color_scheme_draft')
                style = remembered_widget(shapes.selectbox, '按鈕與邊界風格', list(UI_STYLES), index=list(UI_STYLES).index(st.session_state['studio_ui_style']), format_func=UI_STYLES.get, key='ui_style_draft')
                with corners, st.container(key='roundness_control'):
                    st.markdown('按鈕與邊界圓角程度', help='0：方形；50：所選風格的預設圓角；100：最大圓角。拖曳或按 −／＋ 即套用並自動儲存，不會套用其他尚未儲存的設定。')
                    with st.container(key='roundness_adjust'):
                        less, track, more = st.columns([1, 8, 1], gap='small', vertical_alignment='center')
                        less.button('−', key='roundness_less', on_click=step_roundness, args=(-1,), help='圓角減少 1', disabled=st.session_state.get('roundness_draft', st.session_state.get('studio_roundness', 50)) <= 0)
                        roundness = remembered_widget(track.slider, '按鈕與邊界圓角程度', min_value=0, max_value=100, value=st.session_state.get('studio_roundness', 50), step=1, key='roundness_draft', on_change=apply_roundness, label_visibility='collapsed')
                        more.button(r'\+', key='roundness_more', on_click=step_roundness, args=(1,), help='圓角增加 1', disabled=st.session_state.get('roundness_draft', st.session_state.get('studio_roundness', 50)) >= 100)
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
                    if 'backtest_worker' in st.session_state:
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
                                    key='drawdown_threshold_draft', help='依 Records.drawdown 計算跌破門檻的回撤區段數；回到零才結束一個區段，未回復的末段也計入。')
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


layout_names = {TOPICS[0]: ('workspace', 'workspace_left', 'workspace_right'),
                TOPICS[1]: ('trades', 'trade_panel', 'kbar_panel')}
# Apply theme and history dimensions before streaming any visible widgets.
appearance = 'oled' if st.session_state['appearance'] == APPEARANCES['oled'] else 'light'
st.session_state['studio_appearance'] = appearance
inject_theme(appearance)
resizable_panels(*layout_names[st.session_state['topic']], ratio=1/3, min_left=240, min_right=300)

with st.container(key='global_header'):
    with st.container(key='topbar'):
        breadcrumb, navigation, theme_control, settings = st.columns(
            [2.1, 5.5, 1.2, .4], gap='small', vertical_alignment='center')
        with breadcrumb:
            st.markdown(
                f'<div class="studio-brand-inline">策略回測工作區 <span>{escape(Path(st.session_state["workspace_path"]).name)}</span></div>', unsafe_allow_html=True)
        with navigation, st.container(key='top_navigation'):
            topic = st.radio('檢視主題', TOPICS, key='topic',
                             horizontal=True, label_visibility='collapsed', on_change=remember_topic)
        with theme_control, st.container(key='appearance_control'):
            theme_choice = st.selectbox(
                '外觀模式', ['淺色', 'OLED 深色'], key='appearance', label_visibility='collapsed', on_change=remember_appearance)
        with settings, st.container(key='source_settings'):
            reopen_settings = st.session_state.pop('_reopen_settings', False)
            if st.button('⋯', key='open_settings_dialog', use_container_width=True) or reopen_settings:
                settings_dialog()
    history_slot = st.container(key='global_history')
    with st.container(key='global_summary'):
        summary_slot = st.container()
        progress_slot = st.container(key='backtest_progress')
        with progress_slot:
            progress_widgets = render_backtest_progress()
    shell_slot = st.container()
appearance = 'oled' if theme_choice == 'OLED 深色' else 'light'
workspace = st.session_state['workspace_path']
snapshot_path = st.session_state['snapshot_path']
st.session_state['studio_appearance'] = appearance
if 'history_mode' not in st.session_state:
    from preferences import load_filter_preferences
    saved_mode = load_filter_preferences('shared-mode').get('mode', 'short')
    st.session_state['history_mode'] = saved_mode if saved_mode in ('short', 'long') else 'short'
    st.session_state['execution_mode_long'] = st.session_state['history_mode'] == 'long'

workspace_left = workspace_right = None
preview_slot = None
if topic == TOPICS[0]:
    left, right = st.columns([1, 2], gap='large')
    workspace_left = left.container(key='workspace_left')
    workspace_right = right.container(key='workspace_right')
    with workspace_left:
        preview_slot = render_workspace_editor(workspace, snapshot_path, appearance, progress_slot, progress_widgets)
        from strategy_review import show_validation
        show_validation(workspace, snapshot_path, st.session_state.get('execution_mode', st.session_state.get('history_mode', 'short')))

path = Path(snapshot_path).expanduser().resolve()
with progress_slot:
    pending = refresh_snapshot_writes(path)
    if pending:
        watch_snapshot_writes(path, tuple(pending))
pending_result = next((job for job in reversed(pending.values())
                       if job['path'] == path.resolve() and job['mode'] == st.session_state['history_mode']), None)
data = None
header = None
if path.is_file():
    try:
        header = cached_header(path)
    except Exception as error:
        st.error(f'快照讀取失敗：{error}')
analysis_header = latest_snapshot(header, pending)
if analysis_header:
    history_context = (str(Path(workspace).resolve()), str(path.resolve()))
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
    data = select_result(analysis_header, st.session_state.get('history_selection'), mode=st.session_state['history_mode'])


with summary_slot:
    if pending_result is not None and not st.session_state.get('history_selection'):
        display_summary_items(pending_result['items'])
    else:
        display_summary(data['Summary'] if data else {}, data['Records'] if data and data.get('history_available', True) else None,
                        previous_latest_result(analysis_header, data), history_for_mode(analysis_header, st.session_state['history_mode']),
                        created_at=data['created_at'] if data else None)
if preview_slot is not None:
    preview_slot.empty()
with history_slot:
    render_history(header)
with shell_slot:
    bundle = st.session_state.get('editor_bundle', {})
    mode_history = history_for_mode(analysis_header, st.session_state['history_mode'])
    latest = select_result(analysis_header, mode=st.session_state['history_mode']) if mode_history else None
    latest_items = (pending_result['items'] if pending_result is not None else
                    summary_items(latest['Summary'], latest['Records'], previous_latest_result(analysis_header, latest),
                                  mode_history, created_at=latest['created_at']) if latest else [])
    latest_label = (pending_result['mode']+' · 背景儲存中' if pending_result is not None else
                    latest['created_at']+' · '+latest['mode'] if latest else '尚無回測結果')
    action = pinned_header(history_previews(header), {bundle['path']+':'+name: code for name, code in bundle.get('classes', {}).items()},
                           latest_summary=latest_items, latest_label=latest_label,
                           snapshot_context=str(path.resolve()), editor_workspace=bundle.get('path', ''), history_mode=st.session_state['history_mode'])
    if isinstance(action, dict) and action.get('type') in ('delete_history', 'set_history_mark', 'set_history_record') and action.get('token') != st.session_state.get('_history_action_token'):
        st.session_state['_history_action_token'] = action.get('token')
        if action.get('context') == str(path.resolve()):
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

if data is None:
    st.info(f"{st.session_state['history_mode']} 尚無回測紀錄，請切換模式或執行回測。" if header else '尚無回測快照。請在回測工作區執行回測，或重新讀取已匯出的快照。')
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
            st.markdown('<nav class="studio-analysis-jumps" aria-label="工作區分析區塊">'
                        '<button type="button" data-analysis-section="statistics_left">年度／月份</button>'
                        '<button type="button" data-analysis-section="statistics_right">進出場條件</button>'
                        '<button type="button" data-analysis-section="performance_section">績效圖表</button></nav>',
                        unsafe_allow_html=True)
            if st.session_state.pop('_scroll_to_conditions', False):
                st.markdown('<span data-analysis-jump="statistics_right" hidden></span>', unsafe_allow_html=True)
            if st.session_state.pop('_return_to_condition_origin', False):
                st.markdown('<span data-analysis-return="true" hidden></span>', unsafe_allow_html=True)
            with st.container(key='statistics_left'):
                selected_period = render_analytics(records, data, 'period')
            with st.container(key='statistics_right'):
                condition_records = records
                if selected_period is not None:
                    year, month = selected_period
                    closed = pd.to_datetime(records.close_Time, errors='coerce')
                    mask = closed.dt.year == year
                    if month is not None:
                        mask &= closed.dt.month == month
                    condition_records = records.loc[mask]
                render_analytics(condition_records, data, 'reason')
            with st.container(key='performance_section'):
                st.subheader('績效圖表', help='展開圖表才會繪製。累積損益、每日回撤與月年損益按進場日期歸屬。')
                show_strategy_version(data, baseline, load_historical_draft)
                render_analytics(records, data, 'performance')
    elif topic == TOPICS[1]:
        transactions, charts = st.columns([1, 2], gap='large')
        with transactions, st.container(key='trade_panel'):
            selected = render_transactions(data, path)
        with charts, st.container(key='kbar_panel'):
            try:
                if data.get('bars_file'):
                    bars_identity = file_identity(path.parent / data['bars_file'])
                    data = {**data, **read_bars(*bars_identity), '_bars_identity': bars_identity}
            except FileNotFoundError:
                st.info('交易明細已更新，這批原始 KBar 正在準備供查閱。')
            else:
                render_kbars(data, selected)
