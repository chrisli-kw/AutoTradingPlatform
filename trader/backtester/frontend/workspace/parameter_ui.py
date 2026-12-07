"""Strategy validation controls and experiment results."""
from datetime import date
from difflib import unified_diff
import hashlib
from pathlib import Path
import pickle
from threading import Lock
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine_runtime
from filters import remembered_widget
from parameter_grid import (REASON_CLASS, add_research_guard, class_code, collapse_equivalent,
                            combinations, guard_choices, literal_options, parameter_values, replace_literals)
from parameter_validation import Experiment, neighborhood, strategy_definition
from preferences import load_validation_workers, save_validation_workers
from ui import dataframe
from validation import validation_windows
from workspace import STRATEGY_CLASSES, read_workspace, replace_strategy_classes


@st.cache_resource(show_spinner=False)
def registry():
    return {}, Lock()


def active_experiment(workspace):
    experiments, lock = registry()
    with lock:
        return experiments.get(str(Path(workspace).resolve()))


def start_experiment(workspace, *args):
    experiments, lock = registry()
    key = str(Path(workspace).resolve())
    with lock:
        previous = experiments.get(key)
        if previous and (previous.view()['state'] == 'running' or previous.detail.get('state') == 'running'):
            raise ValueError('目前已有策略驗證或交易明細處理中')
        if any(item.view()['state'] == 'running' for item in experiments.values()):
            raise ValueError('另一個策略工作區正在執行批次驗證')
        experiment = Experiment(key, *args)
        experiments[key] = experiment
        return experiment


def use_worker_setting(slot):
    with slot:
        key = '_validation_worker_setting'
        st.session_state.setdefault(key, load_validation_workers())
        workers = st.number_input('並行 worker 數', 1, 12, key=key, step=1,
                                  help='每個 worker 使用 1 個執行緒，最多 12 個。執行時會再依記憶體降低實際並行數，'
                                       '確保整台電腦的記憶體使用量不超過 70%；只載入目前 short／long 模式的資料。')
    return workers


def render_research_draft(workspace, source, class_name, reason):
    draft = st.session_state.get('_parameter_research')
    if not draft or Path(draft['workspace']).resolve() != Path(workspace).resolve():
        return source
    from research_features import python_features, strategy_feature_preview
    info, action = st.columns([4, 1], vertical_alignment='center')
    info.caption(f"來自欄位研究 · {draft['field']} · {draft['scale']} · {len(draft['conditions'])} 項條件")
    if action.button('移除研究設定', key='remove_parameter_research'):
        st.session_state.pop('_parameter_research', None)
        st.rerun()
    if draft['conditions']:
        guards = guard_choices(source, class_name, reason)
        if not guards:
            st.info('請先指定要套用研究條件的進出場代碼，例如 c2。')
            return None
        choice = st.selectbox('加上研究條件的判斷式', list(guards), index=len(guards)-1,
                              format_func=guards.get, key='parameter_research_guard')
        signal = '_research_match_'+hashlib.sha256(
            repr((draft['conditions'], draft['match'], draft['scale'])).encode()).hexdigest()[:10]
        source = add_research_guard(source, choice, signal)
    config = class_code(source, 'StrategyConfig')
    if draft['names']:
        config, _ = strategy_feature_preview(config, draft['names'], draft['program'], draft['scale'])
    if draft['conditions']:
        functions = ('from trader.backtester.frontend.common.filters import apply_filters\n'
                     'def research_matches(frame, conditions, match):\n'
                     '    frame = frame.reset_index(drop=True)\n'
                     '    return frame.index.isin(apply_filters(frame, conditions, match).index).astype(int)')
        assignments = f"df[{signal!r}] = research_matches(df, {draft['conditions']!r}, {draft['match']!r})"
        program = python_features(functions, assignments)
        config, _ = strategy_feature_preview(config, [signal], program, draft['scale'])
    classes = {name: class_code(source, name) for name in STRATEGY_CLASSES}
    return replace_strategy_classes(source, {**classes, 'StrategyConfig': config}, workspace)


def make_grid(source, class_name, reason):
    options = literal_options(source, class_name, reason)
    if not options:
        st.info('找不到可調整的數字。請確認條件代碼，或清空代碼以檢視整個策略區塊。')
        return None
    scope = hashlib.sha256(repr((class_name, reason, options)).encode()).hexdigest()[:12]

    def label(key):
        item = options[key]
        return f"P{list(options).index(key)+1} · {item['value']} ｜ L{item['line']}:{item['column']+1} · {item['context']}"

    keys = st.multiselect('選取要測試的參數位置', list(options), format_func=label,
                          key='validation_literals_'+scope)
    values = []
    for index, key in enumerate(keys):
        original = options[key]['value']
        st.caption(f"參數 {index+1} · {label(key)}")
        first, last, step, discrete = st.columns([1, 1, 1, 1.8], gap='small', vertical_alignment='bottom')
        token = f'{scope}-{key}'
        start = first.text_input('起始值', str(original), key='validation_start_'+token)
        end = last.text_input('結束值', str(original), key='validation_end_'+token)
        stride = step.text_input('步長', '1', key='validation_step_'+token)
        listing = discrete.text_input('離散值（選填）', key='validation_discrete_'+token, placeholder='例：5, 10, 25')
        try:
            values.append(parameter_values(start, end, stride, listing, original))
        except ValueError as error:
            st.error(str(error))
            return None
    if not keys:
        return None
    pairs = [(a, b) for a in range(len(keys)) for b in range(len(keys)) if a != b]
    rules = st.multiselect('參數大小限制（選填）', pairs, format_func=lambda pair: f'參數 {pair[0]+1} < 參數 {pair[1]+1}',
                           key='validation_rules_'+scope+str(keys)) if pairs else []
    try:
        total, rows = combinations(values, rules)
        effective = collapse_equivalent(source, class_name, reason, keys, rows)
    except ValueError as error:
        st.error(str(error))
        return None
    st.caption(f'原始 {total:,} 組 · 條件排除 {total-len(rows):,} 組 · 等效合併 {len(rows)-len(effective):,} 組 · 每窗實跑 {len(effective):,} 組')
    if len(effective) < len(rows):
        st.caption('等效區間每組選一個代表值，原參數的基準回測另行保留。')
    return keys, effective, total-len(effective)


def run_controls(workspace, mode, data, experiment):
    source, _, digest, _ = read_workspace(workspace)
    baseline = strategy_definition(workspace, source)
    direction, condition = st.columns([1, 2], gap='small', vertical_alignment='bottom')
    seed = st.session_state.pop('_parameter_reason_seed', None)
    if seed:
        st.session_state['_parameter_kind'], st.session_state['_parameter_reason'] = seed
    kind = direction.selectbox('策略區塊', list(REASON_CLASS), key='_parameter_kind')
    reason = condition.text_input('條件代碼（選填）', key='_parameter_reason', placeholder='例如 c2').strip()
    candidate = render_research_draft(workspace, source, REASON_CLASS[kind], reason)
    if candidate is None:
        return
    grid = make_grid(candidate, REASON_CLASS[kind], reason)
    with st.expander('驗證期間與成交成本', expanded=True):
        effective = ((data or {}).get('metadata') or {}).get('effective_period') or {}
        settings = engine_runtime.load_settings()

        def date_default(name, fallback):
            try:
                return date.fromisoformat((effective.get(name) or settings.get(name) or '')[:10])
            except ValueError:
                return fallback

        today = date.today()
        a, b, c, d = st.columns([1.2, 1.2, 1, 1], gap='small', vertical_alignment='bottom')
        start = a.date_input('開始日期', date_default('start_date', date(today.year-1, 1, 1)), key='param_date_start')
        end = b.date_input('結束日期', date_default('end_date', today), key='param_date_end')
        train = remembered_widget(c.number_input, '樣本內月數', 1, 60, 6, key='param_train')
        test = remembered_widget(d.number_input, '樣本外月數', 1, 60, 3, key='param_test')
        a, b, c, d = st.columns(4, gap='small', vertical_alignment='bottom')
        point = remembered_widget(a.number_input, '每點金額', .01, value=1., key='param_point')
        fee = remembered_widget(b.number_input, '單邊手續費', 0., value=0., key='param_fee')
        tax = remembered_widget(c.number_input, '單邊稅率（%）', 0., 100., 0., format='%.5f', key='param_tax')
        slippage = remembered_widget(d.number_input, '單邊滑價（點）', 0., value=0., key='param_slip')
        a, b = st.columns(2, gap='small', vertical_alignment='bottom')
        extra = remembered_widget(a.number_input, '壓力情境額外單邊滑價（點）', 0., value=1., key='param_extra_slip')
        delay = remembered_widget(b.number_input, '延後成交棒數', 1, 100, 1, key='param_delay')
    options = dict(start=start.isoformat(), end=end.isoformat(), train_months=train, test_months=test,
                   costs=(point, fee, tax/100, slippage), delay=delay, extra_slippage=extra)
    try:
        periods = validation_windows(options, max_windows=None)
    except ValueError as error:
        periods = []
        st.info(str(error))
    if periods:
        message = f'依日期排出 {len(periods):,} 窗，讀取資料後確認可執行窗數'
        if grid and grid[1]:
            message += f' · 最多 {len(periods)*(len(grid[1])+7):,} 次模擬（含基準與壓力情境）'
        st.caption(message)
    slots = st.columns([1.25, 1.1, 2], gap='small', vertical_alignment='bottom')
    workers = use_worker_setting(slots[0])
    if slots[1].button('儲存 worker 設定', key='save_parameter_workers'):
        save_validation_workers(workers)
        st.toast(f'已儲存並行 worker 數：{workers}')
    disabled = not periods or not grid or not grid[1] or (experiment is not None and (
        experiment.view()['state'] == 'running' or experiment.detail.get('state') == 'running'))
    if slots[2].button(f'執行 {mode} 策略驗證', type='primary', key='start_parameter_validation', disabled=disabled):
        keys, rows, skipped = grid
        options.update(skipped_per_window=skipped, workspace_hash=digest)
        start_experiment(workspace, baseline, candidate, keys, rows, mode, options, workers)
        st.rerun()


def status_line(experiment):
    value = experiment.view()
    left, bar, stop = st.columns([3.6, 2, .45], gap='small', vertical_alignment='center')
    seconds = time.monotonic()-experiment.started if value['state'] == 'running' else value.get('seconds', 0)
    if value['total']:
        label = (f"{value['stage']} · 完成 {value['done']:,}/{value['total']:,} · 跳過 {value['skipped']:,}"
                 f" · 失敗 {value['errors']:,} · 派工 {value['active']}/{value['workers']}（設定 {experiment.requested}）")
        plan = value.get('plan')
        if plan and plan['workers'] < experiment.requested:
            memory = (f"，每個約 {plan['footprint']/2**30:.1f} GB，可用 {plan['available']/2**30:.1f}／{plan['total']/2**30:.0f} GB"
                      if plan.get('total') else '')
            label += f" · 受「{plan['reason']}」限制{memory}"
    else:
        label = f"{value['stage']} · 設定 {experiment.requested} 個 worker"
    left.caption(label+f' · 已用 {seconds:.1f} 秒')
    bar.progress(min(1., value['done']/value['total']) if value['total'] else 0.)
    if value['state'] == 'running':
        stop.button('■', help='停止策略驗證', key='stop_parameter_validation', on_click=experiment.stop)
    if value.get('error'):
        st.error(value['error'])
    if (coverage := value.get('coverage')) is not None:
        available = f"{coverage['start']}～{coverage['end']}" if coverage['start'] else '沒有日盤資料'
        missing = coverage['planned']-coverage['eligible']
        st.caption(f"{experiment.mode} 資料的交易日 {available} · 可執行 {coverage['eligible']}/{coverage['planned']} 窗"
                   + (f' · 資料不足跳過 {missing} 窗' if missing else ''))
        if missing and value['state'] != 'running':
            with st.expander('查看資料不足的視窗'):
                dataframe(pd.DataFrame(coverage['skipped']), key='parameter_skipped_windows', hide_index=True)


@st.fragment(run_every=.65)
def monitor(experiment, operation):
    if operation == 'batch':
        status_line(experiment)
        if experiment.view()['state'] != 'running':
            st.rerun()
    else:
        result = experiment.detail
        st.info('正在重跑所選配置並準備交易明細與 KBar…')
        if result.get('state') != 'running':
            st.rerun()


def label_values(values):
    return '固定基準' if values is None else ' / '.join(str(value) for value in values)


def grid_chart(frame, experiment, appearance):
    from performance_panels import _style
    settings = st.columns(3, gap='small', vertical_alignment='bottom')
    fold = settings[0].selectbox('樣本內視窗', sorted(frame['視窗'].unique()), key='param_result_fold')
    metric = settings[1].selectbox('圖表指標', ['淨損益差', '淨損益', '最大回撤', '交易筆數'], key='param_result_metric')
    plotted = frame[(frame['視窗'] == fold) & ~frame['基準']]
    if plotted.empty:
        return fold
    axis_names = [f'參數 {index+1}' for index in range(len(experiment.keys))]
    base = frame[(frame['視窗'] == fold) & frame['基準']]
    if not base.empty:
        st.caption(f"固定基準淨損益 {base.iloc[0]['淨損益']:,.2f}")
    if len(axis_names) == 1:
        figure = go.Figure(go.Scatter(x=plotted[axis_names[0]], y=plotted[metric], mode='markers+lines'))
        figure.update_xaxes(title=axis_names[0])
        figure.update_yaxes(title=metric)
    else:
        x = settings[2].selectbox('X 軸參數', axis_names, key='param_x')
        y = st.selectbox('Y 軸參數', [name for name in axis_names if name != x], key='param_y')
        other = [name for name in axis_names if name not in (x, y)]
        if other:
            columns = st.columns(min(len(other), 4), gap='small', vertical_alignment='bottom')
            for index, name in enumerate(other):
                if plotted.empty:
                    return fold
                value = columns[index % len(columns)].selectbox(name, sorted(plotted[name].dropna().unique()),
                                                               key='param_slice_'+name)
                plotted = plotted[plotted[name] == value]
        matrix = plotted.pivot(index=y, columns=x, values=metric)
        figure = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=matrix.columns, y=matrix.index,
                                      colorbar={'title': metric}, hoverongaps=False))
        figure.update_xaxes(title=x)
        figure.update_yaxes(title=y)
    from theme_options import ui_scale
    from ui import palette
    scheme = st.session_state.get('studio_color_scheme', 'warm')
    styled = _style(figure, appearance, scheme, 340, colors=palette(appearance), scale=ui_scale())
    st.plotly_chart(styled, use_container_width=True, theme=None, key='param_grid_chart')
    return fold


def results_frame(pairs, experiment):
    baselines = {(trial.fold, trial.phase, trial.scenario): row['淨損益']
                 for trial, row in pairs if trial.values is None}
    return pd.DataFrame([
        {'視窗': trial.fold, '期間': trial.phase, '情境': trial.scenario,
         '起日': trial.window[0], '迄日': trial.window[1],
         '配置': label_values(trial.values), '基準': trial.values is None,
         **({f'參數 {i+1}': value for i, value in enumerate(trial.values)} if trial.values else {}),
         **row, '淨損益差': row['淨損益']-baselines.get((trial.fold, trial.phase, trial.scenario), float('nan'))}
        for trial, row in pairs
    ])


def render_results(experiment, appearance):
    pairs = experiment.results
    if not pairs:
        if experiment.failures:
            st.error(f'沒有可用的驗證結果。第一筆失敗：{experiment.failures[0][1]}')
        return
    frame = results_frame(pairs, experiment)
    train, test, stress = st.tabs(['參數掃描', '樣本外驗證', '成交壓力與結果'])
    with train:
        training = frame[frame['期間'] == '樣本內']
        if not training.empty:
            fold = grid_chart(training, experiment, appearance)
            window = training[training['視窗'] == fold]
            dataframe(window.head(500), key='param_training_result', hide_index=True, sticky_header=True)
            if len(window) > 500:
                st.caption(f'本窗共 {len(window):,} 筆，表格預覽前 500 筆，完整結果可下載 CSV。')
    held_out = frame[frame['期間'] == '樣本外']
    with test:
        report = held_out[held_out['情境'] == '基準成本']
        if report.empty:
            st.info('目前沒有已完成的樣本外視窗。')
        else:
            dataframe(report, key='param_out_result', hide_index=True, sticky_header=True)
    with stress:
        candidate = held_out[~held_out['基準']]
        if not candidate.empty:
            summary = candidate.groupby('情境', sort=False)['淨損益差'].agg(['sum', 'min', 'count']).reset_index()
            summary.columns = ['情境', '合計損益差', '最差窗損益差', '有效窗數']
            st.caption('各窗使用當期訓練資料選出的配置。表內回撤是已實現淨損益的回撤金額。')
            dataframe(summary, key='param_stress_result', hide_index=True)
            configurations = (candidate[candidate['情境'] == '基準成本'].groupby('配置', sort=False)['視窗']
                              .count().rename('入選窗數').reset_index().sort_values('入選窗數', ascending=False))
            dataframe(configurations, key='param_parameter_stability', hide_index=True)
            neighbors = []
            for trial, _ in pairs:
                if trial.phase != '樣本外' or trial.scenario != '基準成本' or trial.values is None:
                    continue
                training = [(item, row) for item, row in pairs if item.fold == trial.fold and item.phase == '樣本內']
                baseline = next((row['淨損益'] for item, row in training if item.values is None), None)
                nearby = neighborhood(trial.values, training)
                if baseline is not None:
                    neighbors.append({'視窗': trial.fold, '選中配置': label_values(trial.values),
                                      '相鄰配置數': len(nearby),
                                      '相鄰配置優於基準數': sum(value > baseline for value in nearby),
                                      '相鄰配置最小損益差': min(nearby)-baseline if nearby else None})
            if neighbors:
                st.caption('相鄰配置以同一訓練窗為準，每次只將一個參數移到最近的已測數值。')
                dataframe(pd.DataFrame(neighbors), key='param_neighborhood', hide_index=True)
    if experiment.failures:
        with st.expander('失敗組合與原因'):
            dataframe(pd.DataFrame([{'視窗': trial.fold, '配置': label_values(trial.values), '錯誤': error}
                                    for trial, error in experiment.failures]), key='param_errors', hide_index=True)
    st.download_button('下載本次驗證 CSV', frame.to_csv(index=False).encode('utf-8-sig'),
                       'parameter-validation.csv', 'text/csv', key='param_download')
    result_actions(experiment, [trial for trial, _ in pairs])


def result_actions(experiment, trials):
    st.subheader('交易明細與套用')
    selection = st.selectbox('選取驗證結果', trials, format_func=lambda trial:
        f"第 {trial.fold} 窗 · {trial.phase} · {trial.scenario} · {label_values(trial.values)}", key='parameter_trial')
    a, b = st.columns(2, gap='small', vertical_alignment='center')
    if a.button('查看交易與 KBar', key='param_inspect', disabled=experiment.detail.get('state') == 'running'):
        experiment.request_detail(selection)
        st.rerun()
    if b.button('預覽套用至編輯區', key='param_apply', disabled=selection.values is None):
        before = read_workspace(experiment.workspace)[0]
        updated = replace_literals(experiment.candidate, experiment.keys, selection.values)

        @st.dialog('參數配置預覽', width='large')
        def confirm():
            change = ''.join(unified_diff(before.splitlines(True), updated.splitlines(True),
                                          fromfile='目前腳本', tofile='實驗配置'))
            st.code(change or '相同配置', language='diff')
            if st.button('套用至編輯草稿', type='primary', key='param_apply_confirm'):
                if read_workspace(experiment.workspace)[2] != experiment.options['workspace_hash']:
                    st.error('實驗開始後策略腳本已變更。請以目前版本重新驗證。')
                    return
                st.session_state['_historical_strategy_draft'] = {name: class_code(updated, name) for name in STRATEGY_CLASSES}
                st.rerun()
        confirm()
    detail = experiment.detail
    if detail.get('state') == 'running':
        monitor(experiment, 'detail')
    elif detail.get('state') == 'error':
        st.error(f"交易明細準備失敗：{detail['error']}")
    elif detail.get('state') == 'done' and detail.get('trial') == selection:
        if st.button('開啟所選配置的交易分析', type='primary', key='param_open_trades'):
            st.session_state['_parameter_trade'] = (experiment.workspace, experiment.id, detail['token'])
            st.session_state['_requested_topic'] = '交易與 KBar 分析'
            st.rerun()


@st.cache_resource(max_entries=1, show_spinner=False)
def _read_detail(path, token):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def selected_trial(workspace):
    requested = st.session_state.get('_parameter_trade')
    if not requested or requested[0] != str(Path(workspace).resolve()):
        return None
    experiment = active_experiment(workspace)
    if not experiment or experiment.id != requested[1]:
        return None
    detail = experiment.detail
    if detail.get('state') != 'done' or detail['token'] != requested[2]:
        return None
    return {**_read_detail(detail['path'], detail['token']), 'created_at': 'validation-'+detail['token'],
            'mode': experiment.mode, '_validation_trial': label_values(detail['trial'].values),
            '_bars_identity': ('validation', detail['token'])}


def render_parameter_validation(workspace, mode, data, appearance):
    with st.container(key='parameter_validation_title'):
        title, actions = st.columns([5, 1], gap='small', vertical_alignment='center')
        title.subheader('條件參數驗證', help='針對策略裡的特定條件參數做 walk-forward：在每段樣本內掃描參數、挑出最佳組合，再到樣本外檢驗，並比較成交成本情境；用來判斷調參是否只是貼合過去。'
                        '整支策略的時段穩定度與是否偷看未來，請到「滾動評估」；最終檢驗用保留期回測。')
        actions.markdown(
            '<div class="studio-validation-window-actions">'
            '<button type="button" data-validation-expand title="放大策略驗證" aria-label="放大策略驗證">⤢</button>'
            '<button type="button" data-validation-close title="關閉放大視窗 (Esc)" aria-label="關閉放大視窗">×</button>'
            '</div>', unsafe_allow_html=True)
    experiment = active_experiment(workspace)
    with st.container(key='parameter_settings', border=True):
        st.markdown('**實驗參數設定**')
        try:
            run_controls(workspace, mode, data, experiment)
        except (OSError, RuntimeError, SyntaxError, ValueError) as error:
            st.error(str(error))
    if experiment is None:
        return
    if experiment.view()['state'] == 'running':
        monitor(experiment, 'batch')
    else:
        status_line(experiment)
        render_results(experiment, appearance)
