"""Workspace view: rolling-window evaluation of the selected backtest record."""
from concurrent.futures import CancelledError
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import dataframe, palette

RESULT_KEY = '_rolling_restart_result'


def _stamp(value):
    return pd.Timestamp(value).strftime('%Y-%m-%d') if value else ''


def _settings(data):
    from filters import remembered_widget
    from result_statistics import record_equity
    equity = record_equity(data) or {}
    with st.container(key='rolling_settings'):
        start_column, end_column, length_column, step_column = st.columns([1.2, 1.2, .9, .9], gap='small')
        start = remembered_widget(start_column.text_input, '起始日期', value='', key='rolling_start',
                                  placeholder=_stamp(equity.get('start')) or 'YYYY-MM-DD', help='空白代表紀錄的第一天。')
        end = remembered_widget(end_column.text_input, '結束日期', value='', key='rolling_end',
                                placeholder=_stamp(equity.get('stop')) or 'YYYY-MM-DD', help='空白代表紀錄的最後一天。')
        length = remembered_widget(length_column.number_input, '窗長（月）', min_value=1, max_value=120, value=3, step=1,
                                   key='rolling_length')
        step = remembered_widget(step_column.number_input, '每次移動（月）', min_value=1, max_value=120, value=1, step=1,
                                 key='rolling_step')
    start = start.strip() or _stamp(equity.get('start'))
    end = end.strip() or _stamp(equity.get('stop'))
    from preferences import load_evaluation
    boundary = load_evaluation()['holdout'].get(data.get('mode', 'short'))
    holdout_run = bool(((data.get('metadata') or {}).get('holdout') or {}).get('run'))
    if boundary and end and not holdout_run:
        last = (pd.Timestamp(boundary)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        if end > last:
            end = last
            st.caption(f'結束日已截至保留期前一天（{last}），避免滾動評估看到保留期。')
    return start, end, int(length), int(step), equity


def _chart(rows, restarts, colors):
    figure = go.Figure()
    labels = rows['起日']
    figure.add_trace(go.Bar(x=labels, y=rows['淨損益'], name='連續回測切片 · 淨損益',
                            marker_color=[colors['up'] if value > 0 else colors['down'] for value in rows['淨損益']],
                            hovertemplate='%{x}<br>淨損益 %{y:,.0f}<extra></extra>'))
    figure.add_trace(go.Scatter(x=labels, y=rows['權益MDD'], name='切片 · 權益 MDD', mode='lines',
                                line=dict(color=colors['muted'], width=1.4),
                                hovertemplate='%{x}<br>MDD %{y:,.0f}<extra></extra>'))
    if restarts is not None and not restarts.empty and '淨損益' in restarts:
        figure.add_trace(go.Scatter(x=restarts['起日'], y=restarts['淨損益'], name='每窗重新開始 · 淨損益', mode='markers',
                                    marker=dict(color=colors['accent'], size=6, symbol='diamond'),
                                    hovertemplate='%{x}<br>重新開始 %{y:,.0f}<extra></extra>'))
    figure.update_layout(height=300, margin=dict(l=56, r=12, t=8, b=36), paper_bgcolor=colors['surface'],
                         plot_bgcolor=colors['surface'], font=dict(color=colors['muted'], size=11), hovermode='x unified',
                         bargap=.15, legend=dict(orientation='h', x=0, y=1.12, bgcolor='rgba(0,0,0,0)'))
    figure.update_xaxes(gridcolor=colors['grid'], type='category', nticks=12)
    figure.update_yaxes(gridcolor=colors['grid'], zeroline=True, zerolinecolor=colors['border'], tickformat=',.0f')
    return figure


CHIP_HELP = {
    '窗數': '有資料的窗數。',
    '獲利窗比例%': '淨損益為正的窗佔全部窗的比例；越高代表越不依賴特定時段。',
    '中位數': '各窗淨損益的中位數，代表「一般」3 個月的表現。',
    'P10': '各窗淨損益的第 10 百分位：十個窗裡大約有一個比這更差，是壞時段的參考值。',
    '最差窗': '淨損益最低的一窗。',
    '最佳窗': '淨損益最高的一窗；若遠大於中位數，代表獲利集中在少數時段。',
    '最差窗MDD': '各窗權益 MDD 中最深的一個。',
    'MDD中位數': '各窗權益 MDD 的中位數。',
    '強制平倉筆數': '每窗重新開始時，窗末仍有部位而被強制平倉的總筆數；越多代表結果越受窗界切斷影響。',
}
TABLE_NOTE = ('表格欄位：淨損益與權益MDD 為窗內扣成本金額，MDD% 以資金為分母；期初持倉口數 > 0 代表窗開始時已有部位（連續切片）；'
              '資料涵蓋未勾選表示窗超出紀錄期間（前後容許 7 天）。若已執行每窗重新開始：起點差異 = 重新開始淨損益 − 連續切片淨損益，'
              '差異大代表結果對起始時點敏感；窗分數只用年化淨利／MDD 與 MDD 兩項評分，跨窗比較用。')


def _chips(stats, title):
    if not stats:
        return
    cells = ''.join(f'<span class="studio-rolling-chip" title="{CHIP_HELP.get(key, "")}"><b>{key}</b> '
                    + (f'{value:,}' if isinstance(value, (int, float)) else f'{value}') + '</span>'
                    for key, value in stats.items() if value is not None)
    st.markdown(f'<div class="studio-rolling-stats"><span class="studio-rolling-title">{title}</span>{cells}</div>',
                unsafe_allow_html=True)


def render_rolling(data, run_restarts, history=None, run_holdout=None):
    settings = _rolling_body(data, run_restarts)
    if settings is not None:
        render_isolation(data, *settings)
    render_holdout(data, history or [], run_holdout)


def _rolling_body(data, run_restarts):
    from rolling import rolling_windows, slice_continuous, window_statistics
    colors = palette(st.session_state.get('studio_appearance', 'light'))
    with st.container(key='rolling_section', border=True):
        st.subheader('滾動評估', help='把回測期間切成重疊的窗，看策略在不同時段是否穩定。\n\n'
                     '「連續回測切片」用目前紀錄的權益曲線切窗，部位跨窗延續，最接近實盤；'
                     '「每窗重新開始」讓每窗從空手開始、窗末強制平倉，用來看結果對起始時點的敏感度。\n\n'
                     '窗互相重疊時（例如 3 個月窗每月移動），相鄰窗共用三分之二的資料，不能當成獨立樣本；請看分布（中位數、P10、最差窗），不要看平均的顯著性。')
        start, end, length, step, equity = _settings(data)
        try:
            windows = rolling_windows(start, end, length, step)
        except (ValueError, TypeError) as error:
            st.warning(str(error) if start and end else '這筆紀錄沒有權益曲線；請重新回測後再做滾動評估。')
            return None
        if not equity:
            st.info('這筆紀錄是舊版回測，沒有權益曲線。重新回測後即可切片；也可以直接執行「每窗重新開始」。')
            rows = pd.DataFrame()
        else:
            from viewer_cache import run_analysis
            rows = run_analysis(data, ('rolling-slices', start, end, length, step),
                                lambda: slice_continuous(data, windows))
        overlap = max(0., 1-step/length)
        st.caption(f"{data['mode']} · {start} ～ {end} · {len(windows)} 窗（{length} 個月窗、每 {step} 個月移動"
                   + (f'，相鄰窗重疊 {overlap:.0%}' if overlap else '，窗不重疊') + '）')
        identity = (data.get('created_at'), start, end, length, step)
        saved = st.session_state.get(RESULT_KEY)
        restarts = pd.DataFrame(saved['rows']) if saved and saved['identity'] == identity else None
        action, note = st.columns([1.3, 3], vertical_alignment='center')
        run = action.button(f'執行每窗重新開始（{len(windows)} 窗）', key='rolling_run_restarts', use_container_width=True,
                            help='用目前已儲存的策略腳本與相同成本設定，逐窗從空手重新回測。資料與特徵沿用快取。')
        note.caption('每窗重新開始使用目前已儲存的策略腳本；若已修改策略，與此紀錄的切片不是同一版本。')
        if run:
            costs = dict((equity or {}).get('costs') or {})
            costs = {key: costs[key] for key in ('point_value', 'fee', 'tax_pct', 'slippage', 'capital') if key in costs} or None
            if costs is None:
                from preferences import load_evaluation
                costs = load_evaluation()['costs']
            bar = st.progress(0., text='準備滾動回測')

            def progress(stage, current=None, total=None, **_):
                if stage == 'heartbeat':
                    return
                if total:
                    bar.progress(min(1., (current or 0)/total), text=f'{stage} · {current or 0:,}/{total:,}')
                else:
                    bar.progress(0., text=str(stage))

            try:
                result = run_restarts(data['mode'], dict(start=start, end=end, length=length, step=step, costs=costs), progress)
            except (OSError, RuntimeError, TimeoutError, CancelledError, ValueError) as error:
                st.error(f'滾動回測未完成：{error}')
            else:
                st.session_state[RESULT_KEY] = {'identity': identity, 'rows': result['rolling'],
                                                'sha': result.get('strategy_sha256')}
                restarts = pd.DataFrame(result['rolling'])
                bar.progress(1., text='滾動回測完成')
        if not rows.empty:
            _chips(window_statistics(rows), '連續切片')
        if restarts is not None and not restarts.empty and '淨損益' in restarts:
            stats = window_statistics(restarts.dropna(subset=['淨損益']))
            forced = pd.to_numeric(restarts.get('窗末強制平倉筆數'), errors='coerce').fillna(0)
            stats['強制平倉筆數'] = int(forced.sum())
            _chips(stats, '每窗重新開始')
        if rows.empty and (restarts is None or restarts.empty):
            return start, end, length
        base = rows if not rows.empty else restarts.rename(columns={})
        st.plotly_chart(_chart(base, restarts, colors), theme=None, use_container_width=True, key='rolling_chart',
                        config={'displaylogo': False})
        table = rows.copy()
        if restarts is not None and not restarts.empty and not table.empty:
            extra = restarts.set_index('窗')[[column for column in ('淨損益', '權益MDD', '窗末強制平倉筆數', '略過原因')
                                              if column in restarts]]
            extra = extra.rename(columns={'淨損益': '重新開始淨損益', '權益MDD': '重新開始MDD'})
            table = table.join(extra, on='窗')
            table['起點差異'] = table['重新開始淨損益'] - table['淨損益']
        elif table.empty:
            table = restarts
        if not table.empty and '淨損益' in table and '權益MDD' in table:
            from score_ui import current_weights
            from summary_score import window_scores
            table['窗分數'] = window_scores(table, None, current_weights()).round()
        st.caption('滑鼠停在上方統計標籤可看說明。'+TABLE_NOTE)
        dataframe(table, key='rolling_table', hide_index=True, use_container_width=True, sticky_header=True)
        st.download_button('下載滾動評估 CSV', table.to_csv(index=False).encode('utf-8-sig'), 'rolling-evaluation.csv',
                           'text/csv', key='rolling_download')
    return start, end, length


# --- Time isolation check -------------------------------------------------

ISOLATION_HELP = ('檢查整支策略的特徵有沒有用到「當下還拿不到」的資料。\n\n'
                  '把期間切成不重疊的窗（窗長沿用上方設定），每窗用目前已儲存的策略從空手各跑兩次：'
                  '「一般」用全部 K 棒計算特徵（和平常回測相同），「隔離」只用窗末之前的 K 棒計算特徵。\n\n'
                  '特徵若都只用過去資料，兩次的交易應完全相同；只要結果不同，就代表有特徵用到窗末之後的資料，'
                  '例如以整段資料計算的分位數或標準化、置中的移動平均、向後填補，或高週期 K 棒在未收盤時就使用收盤值。')


@st.cache_resource(show_spinner=False)
def isolation_registry():
    from threading import Lock
    return {}, Lock()


def _isolation_costs(data):
    from result_statistics import record_equity
    costs = (record_equity(data) or {}).get('costs') or {}
    if not costs:
        from preferences import load_evaluation
        costs = dict(load_evaluation()['costs'])
    return (float(costs.get('point_value') or 1.), float(costs.get('fee') or 0.),
            float(costs.get('tax_pct') or 0.)/100, float(costs.get('slippage') or 0.))


def render_isolation(data, start, end, length):
    from rolling import rolling_windows
    from workspace import read_workspace
    workspace = str(Path(st.session_state.get('workspace_path', '')).resolve())
    mode = data.get('mode', 'short')
    with st.container(key='isolation_check', border=True):
        st.markdown('**時間隔離檢查**', help=ISOLATION_HELP)
        try:
            windows = rolling_windows(start, end, length, length)
            source, _, digest, _ = read_workspace(workspace)
        except (OSError, SyntaxError, ValueError, TypeError) as error:
            st.caption(f'無法建立檢查：{error}')
            return
        identity = (str(workspace), mode, start, end, length, digest)
        checks, lock = isolation_registry()
        with lock:
            check = checks.get(str(workspace))
        running = check is not None and check.view()['state'] == 'running'
        st.caption(f'{mode} · {start} ～ {end} · {len(windows)} 個不重疊的 {length} 個月窗 · 每窗跑兩次。'
                   '使用目前已儲存的策略與「策略驗證」的並行 worker 設定，記憶體上限同樣是整台電腦 70%。'
                   '比較的是已平倉的扣成本損益與交易筆數。')
        action, note = st.columns([1.3, 3], vertical_alignment='center')
        if action.button(f'執行時間隔離檢查（{len(windows)} 窗）', key='isolation_run', use_container_width=True,
                         disabled=running):
            from parameter_validation import IsolationCheck, strategy_definition
            from parameter_ui import registry as parameter_registry
            from preferences import load_validation_workers
            experiments, _ = parameter_registry()
            if any(item.view()['state'] == 'running' for item in experiments.values()):
                st.warning('策略驗證正在執行，請等它完成或停止後再檢查。')
            else:
                check = IsolationCheck(workspace, strategy_definition(workspace, source), mode, windows,
                                       _isolation_costs(data), load_validation_workers())
                check.identity = identity
                with lock:
                    checks[str(workspace)] = check
                st.rerun()
        if check is None:
            note.caption('尚未執行。每次修改特徵後建議跑一次。')
            return
        if check.view()['state'] == 'running':
            _isolation_monitor(check)
            return
        _isolation_status(check)
        if getattr(check, 'identity', None) != identity:
            st.caption('下方是上次的檢查結果；期間、窗長、模式或策略已改變，請重新執行。')
        _isolation_result(check)


@st.fragment(run_every=.65)
def _isolation_monitor(check):
    _isolation_status(check)
    if check.view()['state'] != 'running':
        st.rerun()


def _isolation_status(check):
    value = check.view()
    left, bar, stop = st.columns([3.6, 2, .45], gap='small', vertical_alignment='center')
    label = value['stage']
    if value['total']:
        label += f" · 完成 {value['done']:,}/{value['total']:,} · 派工 {value['active']}/{value['workers']}"
        plan = value.get('plan')
        if plan and plan['workers'] < check.requested:
            label += f" · 受「{plan['reason']}」限制"
    if value.get('error'):
        label += f" · {value['error']}"
    left.caption(label)
    bar.progress(min(1., value['done']/value['total']) if value['total'] else 0.)
    if value['state'] == 'running':
        stop.button('■', help='停止時間隔離檢查', key='isolation_stop', on_click=check.stop)


def _isolation_result(check):
    from parameter_validation import isolation_table
    if not check.results:
        if check.skipped_windows:
            st.caption('資料未涵蓋而略過的窗：'+'、'.join(f"{row['起日']}～{row['迄日']}" for row in check.skipped_windows))
        return
    table = isolation_table(check.results, check.windows)
    different = table.loc[table['結果不同']]
    cells = {'窗數': len(table), '結果不同的窗': len(different),
             '隔離差異合計': f"{table['隔離差異'].sum():,.0f}"}
    _chips(cells, '時間隔離')
    if check.failures:
        st.warning(f'{len(check.failures)} 次執行失敗：{check.failures[0][1]}')
    if different.empty:
        st.success('每個窗的一般與隔離結果都相同：沒有發現特徵使用窗末之後的資料。')
    else:
        st.warning(f'{len(different)} 個窗的結果不同，代表至少有一個特徵用到窗末之後的資料。'
                   '先檢查以整段資料計算的統計量（分位數、平均、標準差）、置中或向後的計算，以及高週期 K 棒的對齊方式；'
                   '「隔離差異」為負代表一般回測因此高估了獲利。')
    dataframe(table, key='isolation_table', hide_index=True, use_container_width=True,
              column_config={'結果不同': st.column_config.CheckboxColumn('結果不同')})
    if check.skipped_windows:
        st.caption('資料未涵蓋而略過的窗：'+'、'.join(f"{row['起日']}～{row['迄日']}" for row in check.skipped_windows))
    st.download_button('下載時間隔離檢查 CSV', table.to_csv(index=False).encode('utf-8-sig'), 'isolation-check.csv',
                       'text/csv', key='isolation_download')


# --- Holdout: development vs held-out period ---------------------------------

def _record_figures(item):
    from result_statistics import record_equity
    equity = record_equity(item) or {}
    summary = item.get('Summary') or {}
    months = None
    if equity.get('start') and equity.get('stop'):
        months = max(.5, (pd.Timestamp(equity['stop'])-pd.Timestamp(equity['start'])).days/30.44)

    def number(key):
        value = pd.to_numeric(pd.Series([summary.get(key)]), errors='coerce').iloc[0]
        return None if pd.isna(value) else float(value)
    net, trades = number('NetProfit'), number('TotalTrade')
    return {'期間': f"{_stamp(equity.get('start'))} ～ {_stamp(equity.get('stop'))}" if equity else '—',
            '月數': months,
            '扣成本淨損益／月': net/months if net is not None and months else None,
            '權益 MDD（% 資金）': number('EquityMDDPct'),
            '勝率 %': number('WinRate'), '盈虧比': number('ProfitRatio'),
            '平倉筆數／月': trades/months if trades is not None and months else None}


def _sha(item):
    return (((item.get('metadata') or {}).get('strategy_version') or {}).get('sha256'))


PERIOD_FIELDS = (('start', '回測起始日', '空白代表資料的第一天。開發期回測從這天開始。'),
                 ('end', '回測結束日', '空白代表資料的最後一天。保留期回測跑到這天。'),
                 ('holdout', '保留期起始日', '設定後「執行回測」與滾動評估只跑到前一天；這天之後的資料只用下方「以保留期回測」查看。'))


def _period_key(mode, field):
    return f'holdout_{mode}_{field}'


def _save_periods(mode):
    from preferences import load_evaluation, save_evaluation
    evaluation = load_evaluation()
    values = {field: st.session_state.get(_period_key(mode, field), '') for field, *_ in PERIOD_FIELDS}
    periods = {**evaluation['periods'], mode: [values['start'], values['end']]}
    try:
        save_evaluation({**evaluation, 'periods': periods, 'holdout': {**evaluation['holdout'], mode: values['holdout']}})
    except (OSError, ValueError) as error:
        st.session_state['_holdout_period_error'] = f'期間未儲存：{error}'
        return
    st.session_state.pop('_holdout_period_error', None)
    saved = load_evaluation()
    for field, value in zip(('start', 'end', 'holdout'), (*saved['periods'][mode], saved['holdout'][mode])):
        st.session_state[_period_key(mode, field)] = value


def _period_settings(mode, evaluation):
    start, end = evaluation['periods'][mode]
    saved = {'start': start, 'end': end, 'holdout': evaluation['holdout'][mode]}
    with st.container(key='holdout_settings'):
        for column, (field, label, help_text) in zip(st.columns(3, gap='small'), PERIOD_FIELDS):
            key = _period_key(mode, field)
            if key not in st.session_state:
                st.session_state[key] = saved[field]
            column.text_input(f'{mode} {label}', key=key, placeholder='YYYY-MM-DD', help=help_text,
                              on_change=_save_periods, args=(mode,))
    if error := st.session_state.get('_holdout_period_error'):
        st.error(error)
    boundary = saved['holdout']
    if boundary:
        last = (pd.Timestamp(boundary)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        st.caption(f'開發期（執行回測）：{start or "資料起點"} ~ {min(end, last) if end else last}　｜　'
                   f'保留期（以保留期回測）：{boundary} ~ {end or "資料終點"}。期間在執行時套用，不需重新初始化。')
    else:
        st.caption(f'回測期間：{start or "資料起點"} ~ {end or "資料終點"}。設定保留期起始日後，'
                   '執行回測會自動停在保留期前一天。期間在執行時套用，不需重新初始化。')


def _holdout_button(mode, boundary, uses, run_holdout):
    if run_holdout is None:
        return
    with st.popover('以保留期回測（定案時才用）', disabled=not boundary, use_container_width=True,
                    help='先設定保留期起始日。' if not boundary else '使用已儲存的策略腳本，只跑保留期起始日之後的資料。'):
        st.caption(f'會以磁碟上已儲存的策略腳本（請先 Ctrl+S）執行 {mode} 保留期回測，這會是第 {uses+1} 次使用保留期。'
                   '看過結果再回頭修改策略，保留期就不再是樣本外；這筆紀錄不會自動成為 Benchmark。')
        st.button('確認執行', key='holdout_run', type='primary', use_container_width=True,
                  on_click=run_holdout, args=(mode,))


def render_holdout(data, history, run_holdout=None):
    from preferences import load_evaluation
    mode = data.get('mode', 'short')
    evaluation = load_evaluation()
    boundary = evaluation['holdout'].get(mode)
    uses = evaluation.get('holdout_uses', {}).get(mode, 0)
    with st.container(key='holdout_card', border=True):
        st.markdown('**保留期檢驗：開發期 vs 保留期**', help=(
            '保留期是開發時完全不看的最後一段資料，是整支策略唯一真正的樣本外。'
            '一般回測與滾動評估都只跑到保留期前一天；策略定案後才按「以保留期回測」，'
            '這裡會拿同一策略版本的開發期紀錄並排比較。數字已換算成每月，方便比較長短不同的期間。'))
        _period_settings(mode, evaluation)
        _holdout_button(mode, boundary, uses, run_holdout)
        if not boundary:
            return
        held = [item for item in history if ((item.get('metadata') or {}).get('holdout') or {}).get('run')]
        if not held:
            st.caption(f'尚未執行 {mode} 保留期回測。步驟：① 用「執行回測」跑開發期並調整到定案；'
                       '② Ctrl+S 儲存後按上方「以保留期回測」；③ 這裡會並排比較兩者。')
            return
        latest = held[0]
        development = [item for item in history if not ((item.get('metadata') or {}).get('holdout') or {}).get('run')]
        same = [item for item in development if _sha(item) and _sha(item) == _sha(latest)]
        reference = same[0] if same else (development[0] if development else None)
        rows = {'保留期': _record_figures(latest)}
        if reference is not None:
            rows = {'開發期': _record_figures(reference), **rows}
        table = pd.DataFrame(rows)
        if reference is not None:
            ratio = []
            for name in table.index:
                dev, hold = rows['開發期'][name], rows['保留期'][name]
                ratio.append(f'{hold/dev:.0%}' if isinstance(dev, float) and isinstance(hold, float) and dev and name != '期間'
                             and name != '權益 MDD（% 資金）' else '')
            table['保留期／開發期'] = ratio
        shown = table.copy()
        for name in shown.index:
            for column in ('開發期', '保留期'):
                if column in shown and isinstance(shown.at[name, column], float):
                    shown.at[name, column] = f'{shown.at[name, column]:,.2f}' if name in ('盈虧比', '月數') else f'{shown.at[name, column]:,.1f}'
        dataframe(shown.reset_index(names='項目').astype(str), key='holdout_table', hide_index=True, use_container_width=True)
        notes = [f'保留期已使用 {uses} 次。']
        if reference is None:
            notes.append('找不到開發期紀錄可對照。')
        elif not same:
            notes.append('開發期紀錄的策略版本與保留期不同，比較僅供參考。')
        if uses > 1:
            notes.append('每多看一次保留期再修改策略，它就更不像樣本外；使用次數越少越可信。')
        st.caption(' '.join(notes)+' 解讀：保留期每月淨損益明顯低於開發期（例如不到一半）或轉為虧損，'
                   '代表開發期的結果有部分來自貼合過去；MDD 明顯更深則代表風險被低估。')
