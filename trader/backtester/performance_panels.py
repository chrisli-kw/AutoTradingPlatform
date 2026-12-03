"""Independent, lazy performance panels."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_controls import chart_controls
from chart_disclosure import ChartDisclosure
from data import format_candle_hover
from filters import remembered_widget
from preferences import load_performance_order, save_performance_order, upgrade_performance_order
from result_statistics import prepare_records, daily_performance
from ui import pad_xaxes, palette, style_figure
from theme_options import ui_scale, UI_SCALE
from viewer_cache import file_identity, read_bars, run_analysis
from pathlib import Path

LABELS = dict(price='日 K 與均線', balance='累積損益', drawdown='每日回撤（百分點）',
              returns='每日標準化損益（%）', distribution='交易損益分布', monthly='每月損益', yearly='每年損益',
              positions='每日持倉量', position_distribution='全期間持倉口數分布', equity='成本情境與逐日權益')
TIMELINES = {'price', 'balance', 'drawdown', 'returns', 'positions', 'equity'}
PERFORMANCE_LAYOUT_VERSION = 3
HOLDINGS = {'positions', 'position_distribution', 'equity'}
RECORD_CHARTS = {'balance', 'drawdown', 'returns', 'distribution', 'monthly', 'yearly'}


def _style(figure, appearance, color_scheme, height, colors=None, scale=UI_SCALE):
    # Keep the data area tall while separating the modebar from the top axis.
    figure.update_layout(height=height+46, margin=dict(l=55, r=35, t=64, b=35), hovermode='x unified')
    figure.update_xaxes(rangeslider_visible=False)
    return style_figure(figure, appearance, color_scheme=color_scheme, colors=colors, scale=scale).to_dict()


def record_panel(key, daily, records, appearance, color_scheme, colors, scale):
    figure = go.Figure()
    timeline = {'balance': ('balance', 'lines'), 'drawdown': ('drawdown', 'lines'), 'returns': ('return_pct', 'markers')}
    if key in timeline:
        column, mode = timeline[key]
        for kind, group in daily.groupby('trade_type') if not daily.empty else []:
            figure.add_scatter(x=group.date, y=group[column], mode=mode, name=f'{kind} {column}')
        thresholds = {'drawdown': (-10,), 'returns': (-10, 10)}.get(key, ())
        for threshold in thresholds:
            figure.add_hline(y=threshold, line_dash='dash', line_color='red')
    else:
        frame = prepare_records(records)
        if key == 'distribution':
            long = frame.loc[frame.trade_type.astype(str).str.lower() == 'long']
            distribution = long if not long.empty else frame
            figure.add_histogram(x=distribution.profit, nbinsx=50, name='Long 損益分布' if not long.empty else '全部損益分布')
        else:
            period, label = ('M', '月損益') if key == 'monthly' else ('Y', '年損益')
            grouped = frame.groupby(frame.open_Time.dt.to_period(period)).profit.sum()
            figure.add_bar(x=grouped.index.astype(str), y=grouped, name=label)
    return _style(figure, appearance, color_scheme, 280, colors, scale)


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
    from exposure_ui import add_exposure_panels

    required = {'profit', 'open_Time', 'entry_price', 'qty'}
    if not records.empty and not required.issubset(records):
        st.info('績效總覽缺少欄位：'+', '.join(sorted(required-set(records.columns))))
        return
    baseline = data.get('_benchmark')
    disclosure = ChartDisclosure('performance')
    with st.container(key='performance_switches'):
        compare_slot, bulk_slot = st.columns(2, vertical_alignment='center')
        compare = remembered_widget(compare_slot.toggle, '與 Benchmark 疊圖', key='performance_compare_benchmark',
                                    value=True, disabled=baseline is None)
        with bulk_slot:
            disclosure.bulk(LABELS.keys() | {'exposure_settings'})
    if not compare:
        baseline = None
    appearance = st.session_state.get('studio_appearance', 'light')
    color_scheme = st.session_state.get('studio_color_scheme', 'warm')
    colors, scale = palette(appearance), ui_scale()
    token = (data.get('created_at'), data.get('bars_file'), data.get('mode'))
    style_key = appearance, color_scheme, tuple(sorted(colors.items())), scale
    st.session_state['performance_order'] = upgrade_performance_order(st.session_state.get('performance_order')) or load_performance_order()
    order = st.session_state['performance_order']
    opened = disclosure.opened
    daily = (run_analysis(data, 'daily-performance', lambda: daily_performance(records))
             if opened.intersection(('balance', 'drawdown', 'returns')) and not records.empty else None)
    reference = None
    if opened.intersection(('balance', 'drawdown')) and baseline is not None and required.issubset(baseline['Records']):
        reference = run_analysis(baseline, 'daily-performance', lambda: daily_performance(baseline['Records']))
    exposure = None
    settings_rendered = False

    for key in order:
        if key in HOLDINGS and not settings_rendered:
            settings_rendered = True
            with st.container(key='performance_exposure_settings', border=True):
                if disclosure.heading('exposure_settings', '日夜盤統計與成本情境'):
                    controls = st.container(key='performance_exposure_controls')
                    settings = st.container()
                    exposure = add_exposure_panels(data, baseline, appearance, opened, controls, settings)
        container_key = 'performance_'+key
        with st.container(key=container_key, border=True):
            if not disclosure.heading(key, LABELS[key], help=(
                '左圖顯示各口數的日數，右圖累計持倉不超過各口數的日數。0 口也納入統計。百分比以該商品的全期間交易日數為分母。'
                if key == 'position_distribution' else None)):
                continue
            if key in RECORD_CHARTS and not records.empty:
                panel_key = ('record-panel', key, style_key)
                figure = run_analysis(data, panel_key,
                                      lambda: record_panel(key, daily, records, appearance, color_scheme, colors, scale))
                if reference is not None and not reference.empty and key in ('balance', 'drawdown'):
                    figure = run_analysis(data, (panel_key, 'benchmark', baseline['created_at']),
                                          lambda: benchmark_panels({key: figure}, reference, colors)[key])
            elif key == 'price':
                figure = render_daily_price(data, appearance, color_scheme, colors, scale)
            else:
                if key in HOLDINGS and exposure is None:
                    controls = st.container(key='performance_exposure_controls')
                    exposure = add_exposure_panels(data, baseline, appearance, opened, controls, None)
                figure = (exposure or {}).get(key)
            if figure is None:
                st.caption('此紀錄沒有對應的圖表資料。')
                continue
            if callable(figure):
                figure()
            else:
                st.plotly_chart(figure, theme=None, use_container_width=True, key='performance-chart-'+key)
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


def render_daily_price(data, appearance, color_scheme, colors, ui_size):
    from analytics import cached_daily_catalog, cached_daily_prices
    if data.get('bars_file'):
        identity = file_identity(Path(data['_snapshot_path']).parent / data['bars_file'])
        catalog = cached_daily_catalog(*identity[:3], data['mode'], lambda *_: read_bars(*identity), revision=identity[3])
        names = catalog['names']
        name = remembered_widget(st.selectbox, '績效總覽價格商品', names, key='performance_price_product') if len(names) > 1 else None
        prices = catalog['prices'].get(name, pd.DataFrame())
        token = identity, data['mode'], catalog['scale'], name
    else:
        scales = data.get('KBars_'+data['mode'], {})
        scale = next(iter(scales), None)
        bars = scales.get(scale)
        names = bars.name.dropna().unique().tolist() if bars is not None and 'name' in bars else []
        name = remembered_widget(st.selectbox, '績效總覽價格商品', names, key='performance_price_product') if len(names) > 1 else None
        token = data['created_at'], data['mode'], scale, name
        prices = cached_daily_prices(token, bars, name) if bars is not None else pd.DataFrame()
    if not prices.empty:
        return price_panel(token, appearance, color_scheme, prices, colors=colors, scale=ui_size)
