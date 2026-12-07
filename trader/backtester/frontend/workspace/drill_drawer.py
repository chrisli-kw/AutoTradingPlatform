"""Side drawer for a condition or period: inspect its trades without leaving the workspace."""
import hashlib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preferences import load_filter_preferences, save_filter_preferences
from ui import dataframe, format_summary_value, palette

STATE = '_drill_drawer'


def drawer_scope(data):
    workspace = str(st.session_state.get('workspace_path', ''))
    snapshot = str(Path(data.get('_snapshot_path', st.session_state.get('snapshot_path', ''))).expanduser().resolve())
    return 'drill-drawer:'+hashlib.sha256((workspace+'\0'+snapshot).encode()).hexdigest()


def _persist(data, value):
    try:
        save_filter_preferences(drawer_scope(data), value or {})
    except OSError as error:
        st.toast(f'抽屜狀態未能保存：{error}')


def open_drawer(data, column, reason, period, label, section='reason'):
    """Remember the drill target; the drawer renders on the next run of the workspace."""
    value = {'run': data.get('created_at'), 'mode': data.get('mode'), 'column': column, 'reason': reason,
             'period': list(period) if period else None, 'label': label, 'section': section}
    st.session_state[STATE] = value
    st.session_state['_drill_drawer_epoch'] = st.session_state.get('_drill_drawer_epoch', 0)+1
    _persist(data, value)


def close_drawer(data):
    st.session_state[STATE] = {}
    _persist(data, {})


def current_drawer(data):
    if STATE not in st.session_state:
        st.session_state[STATE] = load_filter_preferences(drawer_scope(data))
    value = st.session_state[STATE] or {}
    if value.get('run') != data.get('created_at') or value.get('mode') != data.get('mode'):
        return None
    return value


def drawer_records(records, target):
    frame = records.reset_index(drop=True)
    frame.insert(0, '交易編號', range(len(frame)))
    column, reason = target.get('column'), target.get('reason')
    if column in frame and reason:
        frame = frame.loc[frame[column].astype(str) == reason]
    period = target.get('period')
    if period and 'close_Time' in frame:
        closed = pd.to_datetime(frame.close_Time, errors='coerce')
        mask = closed.dt.year == period[0]
        if period[1] is not None:
            mask &= closed.dt.month == period[1]
        frame = frame.loc[mask]
    return frame


def _summary(frame):
    profit = pd.to_numeric(frame.get('profit', pd.Series(dtype=float)), errors='coerce')
    count = int(profit.notna().sum())
    rows = [('筆數', f'{len(frame):,}'), ('總損益', format_summary_value(profit.sum()) if count else '—'),
            ('勝率', f'{(profit > 0).mean()*100:.1f}%' if count else '—'),
            ('平均損益', format_summary_value(round(profit.mean(), 1)) if count else '—')]
    if {'open_Time', 'close_Time'}.issubset(frame.columns) and len(frame):
        minutes = (pd.to_datetime(frame.close_Time, errors='coerce')-pd.to_datetime(frame.open_Time, errors='coerce')).dt.total_seconds()/60
        if minutes.notna().any():
            rows.append(('持倉中位數', f'{minutes.median():,.0f} 分'))
    return rows


def _chart_layout(figure, colors, height):
    figure.update_layout(height=height, margin=dict(l=52, r=10, t=8, b=28), showlegend=False,
                         paper_bgcolor=colors['surface'], plot_bgcolor=colors['surface'],
                         font=dict(color=colors['muted'], size=11), hovermode='x unified')
    figure.update_xaxes(gridcolor=colors['grid'], zeroline=False, rangeslider_visible=False)
    figure.update_yaxes(gridcolor=colors['grid'], zeroline=False)
    return figure


def _cumulative_chart(frame, colors):
    if frame.empty or 'profit' not in frame:
        return None
    ordered = frame.assign(_closed=pd.to_datetime(frame.close_Time, errors='coerce')).dropna(subset=['_closed']).sort_values('_closed')
    if ordered.empty:
        return None
    figure = go.Figure(go.Scatter(x=ordered._closed, y=pd.to_numeric(ordered.profit, errors='coerce').cumsum(),
                                  mode='lines', line=dict(color=colors['accent'], width=1.8), name='累積損益',
                                  hovertemplate='%{y:,.0f}<extra>累積損益</extra>'))
    return _chart_layout(figure, colors, 150)


def _trade_chart(data, trade, colors, snapshot_path):
    from data import normalize_bars, trade_window
    from viewer_cache import file_identity, read_bars
    if not data.get('bars_file'):
        return None, '此紀錄沒有保存 KBar。'
    try:
        bars = read_bars(*file_identity(Path(snapshot_path).parent/data['bars_file']))
    except FileNotFoundError:
        return None, '這批 KBar 仍在準備中。'
    scales = bars.get('KBars_'+data.get('mode', 'short')) or next((bars[key] for key in ('KBars_short', 'KBars_long') if bars.get(key)), None)
    if not scales:
        return None, '快照沒有 KBar 資料。'
    frame = scales[next(iter(scales))]
    if 'Time' not in frame or not pd.api.types.is_datetime64_any_dtype(frame.Time) or not frame.Time.is_monotonic_increasing:
        frame = normalize_bars(frame)
    # Slice by time first; normalizing or filtering the whole dataset would copy every bar.
    window = trade_window(frame, pd.DataFrame([trade]), context=120)
    if 'name' in window and 'name' in trade and pd.notna(trade.get('name')):
        window = window.loc[window.name == trade['name']]
    window = normalize_bars(window) if not window.empty else window
    if window.empty or not {'open', 'high', 'low', 'close'}.issubset(window.columns):
        return None, '找不到這筆交易期間的 KBar。'
    figure = go.Figure(go.Candlestick(x=window.Time, open=window.open, high=window.high, low=window.low, close=window.close,
                                      increasing_line_color=colors.get('up', '#e5484d'), decreasing_line_color=colors.get('down', '#30a46c'),
                                      name='OHLC', yhoverformat=',.0f'))
    for label, time_key, price_key, symbol, color in (('進場', 'open_Time', 'entry_price', 'triangle-up', '#06b6d4'),
                                                      ('出場', 'close_Time', 'exit_price', 'triangle-down', '#f59e0b')):
        if time_key in trade and price_key in trade and pd.notna(trade[price_key]):
            figure.add_trace(go.Scatter(x=[pd.Timestamp(trade[time_key])], y=[trade[price_key]], mode='markers',
                                        marker=dict(symbol=symbol, size=12, color=color), name=label,
                                        hovertemplate=f'{label} %{{y:,.0f}}<extra></extra>'))
    return _chart_layout(figure, colors, 210), None


def _header(data, target, trades):
    from html import escape
    with st.container(key='drill_drawer_header'):
        title, close = st.columns([1, .09], gap='small', vertical_alignment='top')
        with title:
            kind = '年度／月份' if target.get('section') == 'period' else '進出場條件'
            crumbs = ' › '.join(part for part in (kind, target.get('reason', '').partition(' - ')[0]) if part)
            chips = ''.join(f'<span>{escape(str(value))}</span>' for value in
                            (target.get('label') or '全部年度', data.get('mode', ''), f'{len(trades):,} 筆') if value)
            heading = target.get('reason') or target.get('label') or '交易'
            st.markdown(f'<div class="studio-drawer-crumbs">{escape(crumbs)}</div><div class="studio-drawer-title">{escape(heading)}</div>'
                        f'<div class="studio-drawer-chips">{chips}</div>', unsafe_allow_html=True)
        with close:
            st.button('✕', key='drill_drawer_close', help='關閉（Esc）', on_click=close_drawer, args=(data,))


def _open_analysis(data, target):
    from statistics_ui import open_trade_analysis
    column, reason = target.get('column'), target.get('reason')
    conditions = [dict(field=column, op='等於', value=reason)] if column and reason else []
    period = tuple(target['period']) if target.get('period') else None
    close_drawer(data)
    open_trade_analysis(data, conditions, period, reason or '', section=target.get('section', 'reason'))


@st.fragment
def _drawer_body(data, target, snapshot_path):
    # Picking a trade reruns only this fragment; closing and leaving go through full reruns.
    colors = palette(st.session_state.get('studio_appearance', 'light'))
    trades = drawer_records(data['Records'], target)
    metrics = ''.join(f'<span><small>{name}</small><b>{value}</b></span>' for name, value in _summary(trades))
    st.markdown(f'<div class="studio-drawer-metrics">{metrics}</div>', unsafe_allow_html=True)
    if trades.empty:
        st.info('沒有符合的交易。')
        return
    epoch = st.session_state.get('_drill_drawer_epoch', 0)
    selected_key = f'_drill_drawer_trade-{epoch}'
    chosen = st.session_state.get(selected_key)
    if chosen is not None and chosen in set(trades['交易編號']):
        trade = trades.loc[trades['交易編號'] == chosen].iloc[0].to_dict()
        st.caption(f"選取交易 · {pd.Timestamp(trade.get('open_Time')):%Y-%m-%d %H:%M} → {pd.Timestamp(trade.get('close_Time')):%H:%M}"
                   if trade.get('open_Time') is not None and trade.get('close_Time') is not None else '選取交易')
        figure, note = _trade_chart(data, trade, colors, snapshot_path)
        if figure is not None:
            st.plotly_chart(figure, theme=None, use_container_width=True, key=f'drill-drawer-kbar-{epoch}-{chosen}',
                            config={'displayModeBar': False})
        else:
            st.caption(note)
    else:
        figure = _cumulative_chart(trades, colors)
        st.caption('累積損益 · 點選下方交易可看該筆 K 線')
        if figure is not None:
            st.plotly_chart(figure, theme=None, use_container_width=True, key=f'drill-drawer-cumulative-{epoch}',
                            config={'displayModeBar': False})
    columns = [column for column in ('交易編號', 'open_Time', 'close_Time', 'profit', 'trade_type') if column in trades]
    rows = list(trades['交易編號'])

    def choose(event):
        picked = event.get('selection', {}).get('rows', [])
        st.session_state[selected_key] = rows[picked[0]] if picked and type(picked[0]) is int and 0 <= picked[0] < len(rows) else None

    selected_rows = [rows.index(chosen)] if chosen in rows else []
    event = dataframe(trades[columns].head(2000), key=f'drill_drawer_trades-{epoch}', hide_index=True, use_container_width=True,
                      on_select='rerun', selection_mode='single-row', on_selection_change=choose, selected_rows=selected_rows,
                      sticky_header=True)
    if event.get('received'):
        choose(event)
    if len(trades) > 2000:
        st.caption(f'共 {len(trades):,} 筆，抽屜顯示前 2,000 筆；完整清單請在「回測結果分析」開啟。')


def render_drill_drawer(data, snapshot_path):
    target = current_drawer(data)
    if not target:
        return
    trades = drawer_records(data['Records'], target)
    with st.container(key='drill_drawer'):
        _header(data, target, trades)
        _drawer_body(data, target, snapshot_path)
        with st.container(key='drill_drawer_footer'):
            download, analyse = st.columns([1, 1.4], gap='small')
            download.download_button('下載 CSV', trades.drop(columns='交易編號').to_csv(index=False).encode('utf-8-sig'),
                                     'drill-trades.csv', 'text/csv', key='drill_drawer_csv', use_container_width=True)
            analyse.button('在「回測結果分析」開啟 ›', key='drill_drawer_open', type='primary', use_container_width=True,
                           on_click=_open_analysis, args=(data, target))
