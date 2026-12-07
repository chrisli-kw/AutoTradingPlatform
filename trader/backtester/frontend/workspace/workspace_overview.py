"""Workspace analysis views: one view at a time, starting from a one-page overview."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import dataframe, format_summary_value, palette

VIEW_KEY = 'workspace_analysis_view'
VIEWS = ['總覽', '統計', '績效圖表', '滾動評估', '策略驗證']


def show_view(view):
    """Switch the workspace view from a callback; the radio picks the value up on the same run."""
    st.session_state[VIEW_KEY] = view
    st.session_state.setdefault('_filter_widget_drafts', {})[VIEW_KEY] = view


def request_view(view):
    """Switch before the radio mounts (outside callbacks)."""
    st.session_state.setdefault('_filter_widget_drafts', {})[VIEW_KEY] = view


def view_switch():
    from filters import remembered_widget
    with st.container(key='workspace_view_tabs'):
        return remembered_widget(st.radio, '工作區分析檢視', VIEWS, horizontal=True,
                                 label_visibility='collapsed', key=VIEW_KEY)


def _closed(records):
    return pd.to_datetime(records['close_Time'], errors='coerce') if 'close_Time' in records else pd.Series(dtype='datetime64[ns]')


def _cumulative(records):
    if records.empty or 'profit' not in records:
        return None
    frame = pd.DataFrame({'time': _closed(records), 'profit': pd.to_numeric(records['profit'], errors='coerce')})
    frame = frame.dropna().sort_values('time')
    if frame.empty:
        return None
    frame['total'] = frame.profit.cumsum()
    return frame


def _equity_chart(data, colors):
    current = _cumulative(data['Records'])
    if current is None:
        return None
    figure = go.Figure()
    baseline = data.get('_benchmark')
    reference = _cumulative(baseline['Records']) if baseline is not None and 'Records' in baseline else None
    if reference is not None:
        figure.add_trace(go.Scatter(x=reference.time, y=reference.total, mode='lines', name='Benchmark',
                                    line=dict(color=colors['muted'], width=1.4, dash='dot'),
                                    hovertemplate='%{y:,.0f}<extra>Benchmark</extra>'))
    figure.add_trace(go.Scatter(x=current.time, y=current.total, mode='lines', name='本次回測',
                                line=dict(color=colors['accent'], width=2),
                                hovertemplate='%{y:,.0f}<extra>本次回測</extra>'))
    figure.update_layout(height=220, margin=dict(l=56, r=12, t=8, b=28), paper_bgcolor=colors['surface'],
                         plot_bgcolor=colors['surface'], font=dict(color=colors['muted'], size=11), hovermode='x unified',
                         legend=dict(orientation='h', x=0, y=1.12, bgcolor='rgba(0,0,0,0)'))
    figure.update_xaxes(gridcolor=colors['grid'], zeroline=False)
    figure.update_yaxes(gridcolor=colors['grid'], zeroline=False, tickformat=',.0f')
    return figure


def _equity_frame(item):
    from result_statistics import record_equity
    equity = record_equity(item)
    curve = equity.get('curve') if equity else None
    if curve is None or len(curve) == 0:
        return None, None
    capital = float(equity['costs']['capital'])
    frame = pd.DataFrame({'time': pd.to_datetime(curve.time), 'net': curve.close.astype(float)-capital,
                          'high': curve.high.astype(float), 'low': curve.low.astype(float)})
    peak = frame.high.cummax().clip(lower=capital)
    frame['drawdown'] = frame.low-peak
    return frame, equity


def _marked_chart(data, colors):
    """Net-of-cost marked equity with its drawdown, when the record stored one."""
    from plotly.subplots import make_subplots
    frame, equity = _equity_frame(data)
    if frame is None:
        return None
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.7, .3], vertical_spacing=.04)
    baseline = data.get('_benchmark')
    from result_statistics import equity_comparable, record_equity
    reference, _ = (_equity_frame(baseline) if baseline is not None and equity_comparable(equity, record_equity(baseline))
                    else (None, None))
    if reference is not None:
        figure.add_trace(go.Scatter(x=reference.time, y=reference.net, mode='lines', name='Benchmark',
                                    line=dict(color=colors['muted'], width=1.4, dash='dot'),
                                    hovertemplate='%{y:,.0f}<extra>Benchmark</extra>'), row=1, col=1)
    figure.add_trace(go.Scatter(x=frame.time, y=frame.net, mode='lines', name='扣成本淨權益',
                                line=dict(color=colors['accent'], width=2),
                                hovertemplate='%{y:,.0f}<extra>扣成本淨權益</extra>'), row=1, col=1)
    figure.add_trace(go.Scatter(x=frame.time, y=frame.drawdown, mode='lines', name='回撤', fill='tozeroy',
                                line=dict(color=colors.get('down', '#d1495b'), width=1),
                                hovertemplate='%{y:,.0f}<extra>回撤</extra>'), row=2, col=1)
    figure.update_layout(height=280, margin=dict(l=56, r=12, t=8, b=28), paper_bgcolor=colors['surface'],
                         plot_bgcolor=colors['surface'], font=dict(color=colors['muted'], size=11), hovermode='x unified',
                         legend=dict(orientation='h', x=0, y=1.1, bgcolor='rgba(0,0,0,0)'))
    figure.update_xaxes(gridcolor=colors['grid'], zeroline=False)
    figure.update_yaxes(gridcolor=colors['grid'], zeroline=False, tickformat=',.0f')
    return figure


def equity_caption(data):
    from result_statistics import equity_comparable, record_equity
    equity = record_equity(data)
    if not equity:
        return '此紀錄沒有權益曲線（較舊的回測）；重新回測即可取得扣成本淨值與權益 MDD。'
    costs = equity['costs']
    stamp = lambda value: pd.Timestamp(value).strftime('%Y-%m-%d') if value else '—'
    parts = [f"期間 {stamp(equity.get('start'))} ～ {stamp(equity.get('stop'))}",
             f"每點 {costs['point_value']:,.0f}{'（multipler）' if costs.get('auto_point_value') else ''}",
             f"手續費 {costs['fee']:,.0f}/口", f"稅 {costs['tax_pct']:.4f}%", f"滑價 {costs['slippage']:,.1f} 點",
             f"資金 {costs['capital']:,.0f}{'（保證金×最大口數）' if costs.get('auto_capital') else ''}",
             f"MDD {stamp(equity.get('mdd_peak'))} → {stamp(equity.get('mdd_trough'))}"
             + (f"，{stamp(equity['mdd_recovered'])} 回復" if equity.get('mdd_recovered') else '，尚未回復')]
    baseline = data.get('_benchmark')
    if baseline is not None and not equity_comparable(equity, record_equity(baseline)):
        parts.append('Benchmark 的成本、資金或期間不同，未疊圖也不比較淨損益與權益 MDD')
    holdout = (data.get('metadata') or {}).get('holdout') or {}
    if holdout.get('run'):
        parts.insert(0, f"🔒 保留期回測（{holdout.get('boundary')} 起）")
    elif holdout.get('boundary'):
        parts.insert(0, f"樣本內（保留期 {holdout['boundary']} 起未納入）")
    return ' · '.join(parts)


def yearly_summary(records):
    if records.empty or 'profit' not in records:
        return pd.DataFrame()
    profit = pd.to_numeric(records['profit'], errors='coerce')
    frame = pd.DataFrame({'年度': _closed(records).dt.year, 'profit': profit}).dropna()
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby('年度').profit
    table = pd.DataFrame({'損益': grouped.sum().round(0), '筆數': grouped.size(),
                          '勝率%': (grouped.apply(lambda values: (values > 0).mean())*100).round(1)}).reset_index()
    table = table.sort_values('年度', ascending=False)
    table['年度'] = table['年度'].astype(int).astype(str)
    return table


def condition_ranking(records, column='open_reason', count=3):
    if records.empty or column not in records or 'profit' not in records:
        return pd.DataFrame(), pd.DataFrame()
    frame = pd.DataFrame({'條件': records[column].astype(str).str.strip(),
                          'profit': pd.to_numeric(records['profit'], errors='coerce')}).dropna()
    frame = frame.loc[frame['條件'].ne('') & frame['條件'].ne('nan')]
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    grouped = frame.groupby('條件').profit
    table = pd.DataFrame({'損益': grouped.sum().round(0), '筆數': grouped.size()}).reset_index()
    ordered = table.sort_values('損益', ascending=False)
    best = ordered.head(count)
    worst = ordered.loc[~ordered['條件'].isin(best['條件'])].tail(count).sort_values('損益')
    return best, worst


def _card_heading(title, link, view, key):
    left, right = st.columns([3, 1.4], vertical_alignment='center')
    left.markdown(f'**{title}**')
    right.button(link, key=key, on_click=show_view, args=(view,), type='tertiary', use_container_width=True)


def render_overview(data):
    from viewer_cache import run_analysis
    records = data['Records']
    colors = palette(st.session_state.get('studio_appearance', 'light'))
    baseline = data.get('_benchmark')
    with st.container(key='overview_equity', border=True):
        marked = _marked_chart if (data.get('metadata') or {}).get('equity') else None
        _card_heading(('扣成本淨權益與回撤' if marked else '累積損益')+(' vs Benchmark' if baseline is not None else ''),
                      '全部績效圖表 ›', '績效圖表', 'overview_to_performance')
        figure = run_analysis(data, ('overview-equity', bool(marked), baseline.get('created_at') if baseline else None,
                                     st.session_state.get('studio_appearance', 'light')),
                              lambda: (marked or _equity_chart)(data, colors))
        st.caption(equity_caption(data))
        if figure is None:
            st.caption('本次沒有可繪製的平倉損益。')
        else:
            st.plotly_chart(figure, theme=None, use_container_width=True, key='overview-equity-chart',
                            config={'displayModeBar': False})
    from score_ui import render_score
    render_score(data)
    with st.container(key='overview_tables'):
        with st.container(key='overview_years', border=True):
            _card_heading('年度', '統計 ›', '統計', 'overview_to_statistics')
            years = run_analysis(data, 'overview-years', lambda: yearly_summary(records))
            if years.empty:
                st.caption('沒有平倉紀錄。')
            else:
                st.caption('依平倉年度加總，損益為點數 × 口數（未扣成本）。各年差距大時，確認獲利不是只來自單一年度。')
                dataframe(years, key='overview_years_table', hide_index=True, use_container_width=True)
        with st.container(key='overview_conditions', border=True):
            _card_heading('進場條件排行', '全部條件 ›', '統計', 'overview_to_conditions')
            best, worst = run_analysis(data, 'overview-conditions', lambda: condition_ranking(records))
            if best.empty:
                st.caption('沒有進場條件紀錄。')
            else:
                st.caption('依進場原因加總點數損益（未扣成本）。筆數很少的條件排名靠前時，多半是少數交易的運氣。')
                rows = pd.concat([best.assign(排行='最好'), worst.assign(排行='最差')])[['排行', '條件', '損益', '筆數']]
                dataframe(rows, key='overview_conditions_table', hide_index=True, use_container_width=True)
    with st.container(key='overview_validation', border=True):
        text, action = st.columns([3, 1.2], vertical_alignment='center')
        trades = len(records)
        total = format_summary_value(pd.to_numeric(records.get('profit', pd.Series(dtype=float)), errors='coerce').sum()) if trades else '—'
        text.markdown(f'**策略驗證** <span style="color:var(--studio-muted);font-size:12px">· 本次 {trades:,} 筆交易 · 總損益 {total}'
                      '；參數掃描、樣本外與成交壓力在「策略驗證」檢視。</span>', unsafe_allow_html=True)
        action.button('開啟策略驗證 ›', key='overview_to_validation', on_click=show_view, args=('策略驗證',),
                      use_container_width=True)
