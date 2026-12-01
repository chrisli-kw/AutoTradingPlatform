"""Independent performance panels; daily OHLC is opt-in and cached separately."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_controls import chart_controls
from filters import remembered_widget
from preferences import load_performance_order, save_performance_order
from result_statistics import prepare_records, daily_performance
from ui import style_figure

LABELS = dict(price='日 K 與均線', balance='累積損益', drawdown='每日回撤（百分點）',
              returns='每日標準化損益（%）', distribution='交易損益分布', monthly='每月損益', yearly='每年損益')
TIMELINES = {'price', 'balance', 'drawdown', 'returns'}


def daily_enabled():
    from preferences import load_filter_preferences
    import hashlib
    scope = 'view:'+hashlib.sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()
    return bool(st.session_state.get('performance_show_daily',
                st.session_state.get('_filter_widget_drafts', {}).get('performance_show_daily',
                    load_filter_preferences(scope).get('performance_show_daily', False))))


def _style(figure, appearance, color_scheme, height):
    figure.update_layout(height=height, margin=dict(l=55, r=35, t=18, b=35), hovermode='x unified')
    figure.update_xaxes(rangeslider_visible=False)
    return style_figure(figure, appearance, color_scheme=color_scheme).to_dict()


@st.cache_data(max_entries=40, show_spinner=False)
def record_panels(token, appearance, color_scheme, _records):
    frame = prepare_records(_records)
    daily = daily_performance(frame)
    figures = {key: go.Figure() for key in LABELS if key != 'price'}
    for kind, group in daily.groupby('trade_type') if not daily.empty else []:
        for key, column, mode in [('balance', 'balance', 'lines'), ('drawdown', 'drawdown', 'lines'), ('returns', 'return_pct', 'markers')]:
            figures[key].add_trace(go.Scatter(x=group.date, y=group[column], mode=mode, name=f'{kind} {column}'))
    figures['drawdown'].add_hline(y=-10, line_dash='dash', line_color='red')
    for threshold in (-10, 10):
        figures['returns'].add_hline(y=threshold, line_dash='dash', line_color='red')
    long = frame.loc[frame.trade_type.astype(str).str.lower() == 'long']
    distribution = long if not long.empty else frame
    figures['distribution'].add_trace(go.Histogram(x=distribution.profit, nbinsx=50,
                                                  name='Long 損益分布' if not long.empty else '全部損益分布'))
    for key, period, label in [('monthly', 'M', '月損益'), ('yearly', 'Y', '年損益')]:
        grouped = frame.groupby(frame.open_Time.dt.to_period(period)).profit.sum()
        figures[key].add_trace(go.Bar(x=grouped.index.astype(str), y=grouped, name=label))
    return {key: _style(figure, appearance, color_scheme, 280) for key, figure in figures.items()}


@st.cache_data(max_entries=20, show_spinner=False)
def price_panel(token, appearance, color_scheme, _prices):
    prices = _prices
    figure = go.Figure(go.Candlestick(x=prices.index, open=prices.open, high=prices.high,
                                     low=prices.low, close=prices.close, name='日K'))
    for window in (5, 20, 60):
        figure.add_trace(go.Scatter(x=prices.index, y=prices.close.rolling(window).mean(),
                                   name=f'MA{window}', mode='lines'))
    return _style(figure, appearance, color_scheme, 380)


def render_performance(records, data):
    required = {'profit', 'open_Time', 'entry_price', 'qty'}
    if not required.issubset(records):
        st.info('績效總覽缺少欄位：'+', '.join(sorted(required-set(records.columns))))
        return
    show_price = remembered_widget(st.toggle, '顯示日 K 與均線', key='performance_show_daily', value=False,
                                   help='預設關閉；開啟後才載入日 K、計算均線與繪圖。')
    appearance = st.session_state.get('studio_appearance', 'light')
    color_scheme = st.session_state.get('studio_color_scheme', 'warm')
    token = (data.get('created_at'), data.get('bars_file'), data.get('mode'))
    panels = record_panels(token, appearance, color_scheme, records)
    if show_price:
        from analytics import cached_daily_prices
        catalog = data.get('daily_catalog')
        if catalog is not None:
            names = catalog['names']
            name = st.selectbox('績效總覽價格商品', names) if len(names) > 1 else None
            prices = catalog['prices'].get(name, pd.DataFrame())
            price_token = (data.get('bars_file'), data.get('mode'), catalog['scale'], name)
        else:
            scales = data.get('KBars_'+data['mode'], {})
            scale = next(iter(scales), None)
            bars = scales.get(scale)
            names = bars.name.dropna().unique().tolist() if bars is not None and 'name' in bars else []
            name = st.selectbox('績效總覽價格商品', names) if len(names) > 1 else None
            price_token = (data.get('bars_file', data.get('created_at')), data.get('mode'), scale, name)
            prices = cached_daily_prices(price_token, bars, name) if bars is not None else pd.DataFrame()
        if prices.empty:
            st.info('目前資料沒有可繪製的日 K。')
        else:
            panels['price'] = price_panel(price_token, appearance, color_scheme, prices)
    st.session_state.setdefault('performance_order', load_performance_order())
    order = [key for key in st.session_state['performance_order'] if key in panels]

    for key in order:
        container_key = 'performance_'+key
        with st.container(key=container_key, border=True):
            st.markdown('##### '+LABELS[key])
            st.plotly_chart(panels[key], theme=None, use_container_width=True, key='performance-chart-'+key)
            event = chart_controls(container_key, str(token), sync_group='performance' if key in TIMELINES else None,
                                   reorder_keys=['performance_'+item for item in order])
            handled = st.session_state.setdefault('_chart_reorder_events', {})
            if (isinstance(event, dict) and event.get('action') == 'reorder' and event.get('source') == container_key
                    and event.get('id') and event['id'] != handled.get(container_key)):
                handled[container_key] = event['id']
                target = str(event.get('target', '')).removeprefix('performance_')
                if target in order and target != key:
                    updated = [item for item in st.session_state['performance_order'] if item != key]
                    position = updated.index(target)+(0 if event.get('before') else 1)
                    updated.insert(position, key)
                    try:
                        save_performance_order(updated)
                    except OSError as error:
                        st.error(f'圖表順序未儲存：{error}')
                    else:
                        st.session_state['performance_order'] = updated
                        st.rerun()
