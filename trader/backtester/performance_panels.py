"""Independent performance panels; daily OHLC is opt-in and cached separately."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_controls import chart_controls
from data import format_candle_hover
from filters import remembered_widget
from preferences import load_performance_order, save_performance_order, upgrade_performance_order
from result_statistics import prepare_records, daily_performance
from ui import pad_xaxes, palette, style_figure
from theme_options import ui_scale, UI_SCALE
from viewer_cache import run_analysis

LABELS = dict(price='日 K 與均線', balance='累積損益', drawdown='每日回撤（百分點）',
              returns='每日標準化損益（%）', distribution='交易損益分布', monthly='每月損益', yearly='每年損益',
              positions='每日持倉量', position_distribution='全期間持倉口數分布', equity='成本情境與逐日權益')
TIMELINES = {'price', 'balance', 'drawdown', 'returns', 'positions', 'equity'}
PERFORMANCE_LAYOUT_VERSION = 3


def daily_enabled():
    from preferences import load_filter_preferences
    import hashlib
    scope = 'view:'+hashlib.sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()
    return bool(st.session_state.get('performance_show_daily',
                st.session_state.get('_filter_widget_drafts', {}).get('performance_show_daily',
                    load_filter_preferences(scope).get('performance_show_daily', False))))


def _style(figure, appearance, color_scheme, height, colors=None, scale=UI_SCALE):
    # Keep the data area tall while separating the modebar from the top axis.
    figure.update_layout(height=height+46, margin=dict(l=55, r=35, t=64, b=35), hovermode='x unified')
    figure.update_xaxes(rangeslider_visible=False)
    return style_figure(figure, appearance, color_scheme=color_scheme, colors=colors, scale=scale).to_dict()


def record_panels(appearance, color_scheme, records, colors, scale):
    frame = prepare_records(records)
    daily = daily_performance(frame)
    figures = {key: go.Figure() for key in ('balance', 'drawdown', 'returns', 'distribution', 'monthly', 'yearly')}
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
    return {key: _style(figure, appearance, color_scheme, 280, colors, scale) for key, figure in figures.items()}


def benchmark_panels(panels, reference, colors):
    overlays = {}
    for key, column in [('balance', 'balance'), ('drawdown', 'drawdown')]:
        if key not in panels or reference.empty:
            continue
        chart = go.Figure(panels[key])
        for direction, group in reference.groupby('trade_type'):
            chart.add_scatter(x=group.date, y=group[column], name='Benchmark · '+str(direction),
                              mode='lines', line=dict(dash='dash', color=colors['accent']))
        overlays[key] = pad_xaxes(chart).to_dict()
    return overlays


@st.cache_data(max_entries=20, show_spinner=False)
def price_panel(token, appearance, color_scheme, _prices, layout_version=PERFORMANCE_LAYOUT_VERSION, colors=None, scale=UI_SCALE):
    prices = _prices
    figure = go.Figure(go.Candlestick(x=prices.index, open=prices.open, high=prices.high,
                                     low=prices.low, close=prices.close, name='日K'))
    for window in (5, 20, 60):
        figure.add_trace(go.Scatter(x=prices.index, y=prices.close.rolling(window).mean(),
                                   name=f'MA{window}', mode='lines'))
    return _style(format_candle_hover(figure), appearance, color_scheme, 380, colors, scale)


def render_performance(records, data):
    from exposure_ui import EXPOSURE_HELP, add_exposure_panels

    required = {'profit', 'open_Time', 'entry_price', 'qty'}
    if not records.empty and not required.issubset(records):
        st.info('績效總覽缺少欄位：'+', '.join(sorted(required-set(records.columns))))
        return
    baseline = data.get('_benchmark')
    with st.container(key='performance_switches'):
        price_control, benchmark_control, exposure_control = st.columns(3, gap='small', vertical_alignment='center')
        show_price = remembered_widget(price_control.toggle, '顯示日 K 與均線', key='performance_show_daily',
                                       value=False, help='開啟後載入日 K 並計算均線。')
        compare = remembered_widget(benchmark_control.toggle, '與 Benchmark 疊圖', key='performance_compare_benchmark',
                                    value=True, disabled=baseline is None,
                                    help='虛線保留 Benchmark 的原始日期與累計起點。沒有可比較的紀錄時暫停疊圖。')
        show_exposure = remembered_widget(exposure_control.toggle, '顯示持倉與權益', key='performance_show_exposure',
                                          value=True, help=EXPOSURE_HELP)
    if not compare:
        baseline = None
    appearance = st.session_state.get('studio_appearance', 'light')
    color_scheme = st.session_state.get('studio_color_scheme', 'warm')
    colors, scale = palette(appearance), ui_scale()
    token = (data.get('created_at'), data.get('bars_file'), data.get('mode'))
    panel_key = ('record-panels', appearance, color_scheme, tuple(sorted(colors.items())), scale)
    panels = (dict(run_analysis(data, panel_key,
                                lambda: record_panels(appearance, color_scheme, records, colors, scale)))
              if not records.empty else {})
    if baseline is not None and required.issubset(baseline['Records']) and not baseline['Records'].empty:
        reference = run_analysis(baseline, 'daily-performance', lambda: daily_performance(baseline['Records']))
        panels.update(run_analysis(data, (panel_key, 'benchmark', baseline['created_at']),
                                   lambda: benchmark_panels(panels, reference, colors)))
    if show_exposure:
        panels.update(add_exposure_panels(data, baseline, appearance))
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
            panels['price'] = price_panel(price_token, appearance, color_scheme, prices, layout_version=PERFORMANCE_LAYOUT_VERSION, colors=colors, scale=scale)
    st.session_state['performance_order'] = upgrade_performance_order(st.session_state.get('performance_order')) or load_performance_order()
    order = [key for key in st.session_state['performance_order'] if key in panels]

    for key in order:
        container_key = 'performance_'+key
        with st.container(key=container_key, border=True):
            st.markdown('##### '+LABELS[key], help=(
                '左圖顯示各口數出現的交易日數，右圖累計持倉不超過各口數的交易日數。0 口也納入統計。'
                '百分比以該商品全期間的總交易日數為分母。選擇日盤或夜盤時，若部分交易日沒有該時段資料，各口數的百分比合計可能低於 100%。'
                if key == 'position_distribution' else None))
            if callable(panels[key]):
                panels[key]()
            else:
                st.plotly_chart(panels[key], theme=None, use_container_width=True, key='performance-chart-'+key)
            event = chart_controls(container_key, str(token), sync_group='performance' if key in TIMELINES else None,
                                   paired_hover=key == 'position_distribution',
                                   allow_expand=False,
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
