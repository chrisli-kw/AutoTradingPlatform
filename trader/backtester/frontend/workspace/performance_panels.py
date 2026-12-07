"""Independent, lazy performance panels."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import math

from chart_controls import chart_controls
from chart_disclosure import ChartDisclosure
from data import format_candle_hover
from filters import remembered_widget
from preferences import load_performance_order, save_performance_order, upgrade_performance_order
from result_statistics import prepare_records, daily_performance, holding_minutes
from ui import pad_xaxes, palette, style_figure
from theme_options import ui_scale, UI_SCALE
from viewer_cache import file_identity, live_market, read_bars, run_analysis
from pathlib import Path

LABELS = dict(price='日 K 與均線', balance='累積損益', drawdown='每日回撤（百分點）',
              returns='每日標準化損益（%）', distribution='交易損益分布', monthly='每月損益', yearly='每年損益',
              positions='每日持倉量', position_distribution='全期間持倉口數分布', equity='成本情境與逐日權益',
              duration_all='持倉期間分布',
              duration_reason='依進場條件統計持倉期間')
TIMELINES = {'price', 'balance', 'drawdown', 'returns', 'positions', 'equity'}
PERFORMANCE_LAYOUT_VERSION = 4
HOLDINGS = {'positions', 'position_distribution', 'equity'}
RECORD_CHARTS = {'balance', 'drawdown', 'returns', 'distribution', 'monthly', 'yearly'}
DURATION_STATISTICS = {'中位數': 'median', '平均數': 'mean', '最小值': 'min', '最大值': 'max'}
DURATION_DISTRIBUTIONS = {'duration_all': '全部交易', 'duration_profit': '獲利／虧損交易'}
DURATION_HELP = '持倉期間為每筆成交明細從進場到出場的經過分鐘，包含休市時間。'
PANEL_HELP = {
    'price': '日 K 線與均線，標出每筆進出場位置。用來對照策略在什麼行情進場、出場。',
    'balance': '平倉損益點數的逐日累計（未扣成本、未含未實現損益）。斜率代表賺錢速度，平台期或下彎代表策略失效的期間。',
    'drawdown': '舊版回撤指標：每筆交易報酬率（%）逐日累加後距前高的差，單位為百分點；不考慮口數與未實現虧損，'
                '只適合比較同一策略不同版本。實際資金風險請看「成本情境與逐日權益」或結果列的權益 MDD。',
    'returns': '每日已平倉損益除以進場金額的百分比。看單日報酬的波動與極端日。',
    'distribution': '每筆交易損益的分布。右尾長、左尾短較理想；左尾過長代表少數大虧吃掉獲利。',
    'monthly': '每月平倉損益點數。連續虧損月份多，代表策略只在特定行情有效。',
    'yearly': '每年平倉損益點數。各年差距很大時，需確認獲利不是只來自單一年度。',
    'positions': '每日收盤時的持倉口數。用來確認加碼後的最大曝險與持倉時間。',
    'equity': '依目前成本設定（每點金額、手續費、稅、滑價）換算的逐日權益與成本情境比較，看成本對淨損益的影響。',
    'position_distribution': '左圖顯示各口數的日數，右圖累計持倉不超過各口數的日數。0 口也納入統計。百分比以該商品的全期間交易日數為分母。',
    'duration_all': DURATION_HELP+'左圖為全部交易，右圖比較獲利與虧損。損益為零的交易計入左圖。',
    'duration_reason': DURATION_HELP+'依所選的建倉／加碼和獲利／虧損分組，損益為零不計入。',
}


def _style(figure, appearance, color_scheme, height, colors=None, scale=UI_SCALE, *, bottom=35):
    # Keep the data area tall while separating the modebar from the top axis.
    figure.update_layout(height=height+46, margin=dict(l=55, r=35, t=64, b=bottom), hovermode='x unified')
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


def duration_panel(key, records, minutes, statistic, appearance, color_scheme, colors, scale, *, add=False, loss=False):
    valid = minutes.notna()
    if not valid.any():
        return None
    figure = go.Figure()
    if key == 'duration_reason':
        if 'open_reason' not in records:
            return None
        reasons = records['open_reason'].astype('string').str.strip()
        profit = pd.to_numeric(records['profit'], errors='coerce')
        matches = valid & reasons.str.startswith('加碼' if add else '建倉', na=False)
        matches &= profit.lt(0) if loss else profit.gt(0)
        if not matches.any():
            return None
        grouped = minutes[matches].groupby(reasons[matches]).agg(DURATION_STATISTICS[statistic])
        summary = grouped.rename('minutes').reset_index()
        summary['condition'] = summary.open_reason.astype(str).str.extract(r'c(\d+)\s*$', expand=False).astype('Int64')
        summary = summary.sort_values(['condition', 'open_reason'])
        figure.add_bar(x=summary.open_reason, y=summary.minutes, marker_color=colors['accent'],
                       hovertemplate='%{x}<br>'+statistic+' %{y:,.5~f} 分鐘<extra></extra>')
        figure.update_layout(xaxis=dict(title='進場條件', automargin=True, tickangle=-35),
                             yaxis=dict(title='持倉期間（分鐘）', automargin=True))
    else:
        if key == 'duration_all':
            groups = [('全部交易', minutes[valid], colors['accent'])]
        else:
            profit = pd.to_numeric(records['profit'], errors='coerce')
            groups = [('獲利', minutes[valid & profit.gt(0)], colors['up']),
                      ('虧損', minutes[valid & profit.lt(0)], colors['down'])]
        ranges = [(group.min(), group.max()) for _, group, _ in groups if not group.empty]
        if not ranges:
            return None
        smallest, largest = min(low for low, _ in ranges), max(high for _, high in ranges)
        size = max(1, math.ceil((largest-smallest)/40))
        bins = dict(start=math.floor(smallest/size)*size, end=(math.floor(largest/size)+1)*size, size=size)
        for name, group, color in groups:
            figure.add_histogram(x=group, name=name, xbins=bins, opacity=.68,
                                 marker_color=color, hovertemplate='%{x}<br>%{y:,.0f} 筆<extra>%{fullData.name}</extra>')
        figure.update_layout(barmode='overlay', title=dict(text=DURATION_DISTRIBUTIONS[key], x=.5, xanchor='center'),
                             legend=dict(orientation='h', x=.5, xanchor='center', y=-.25, yanchor='top'),
                             xaxis=dict(title='持倉期間（分鐘）', automargin=True),
                             yaxis=dict(title='交易筆數', automargin=True))
    return _style(figure, appearance, color_scheme, 330, colors, scale,
                  bottom=84 if key in DURATION_DISTRIBUTIONS else 35)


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
    if 'duration_profit' in disclosure.opened:
        disclosure.opened.remove('duration_profit')
        disclosure.set_open(('duration_all',), True)
    with st.container(key='performance_switches'):
        compare_slot, bulk_slot = st.columns(2, vertical_alignment='center')
        compare = remembered_widget(compare_slot.toggle, '與 Benchmark 疊圖', key='performance_compare_benchmark',
                                    value=True, disabled=baseline is None)
        with bulk_slot:
            disclosure.bulk(LABELS.keys() | {'exposure_settings'})
    # Chips choose which charts exist; the per-chart headings stay for ordering and closing.
    names = {**LABELS, 'exposure_settings': '日夜盤統計與成本情境'}
    pill_key = 'performance_chart_pills'

    def choose_charts():
        chosen = set(st.session_state.get(pill_key) or [])
        removed, added = disclosure.opened-chosen, chosen-disclosure.opened
        if removed:
            disclosure.set_open(removed & names.keys(), False)
        if added:
            disclosure.set_open(added, True)

    st.session_state[pill_key] = [key for key in names if key in disclosure.opened]
    with st.container(key='performance_chart_picker'):
        st.pills('顯示圖表', list(names), selection_mode='multi', format_func=names.get, key=pill_key,
                 on_change=choose_charts, label_visibility='collapsed')
    hidden = [key for key in names if key not in disclosure.opened]
    if hidden:
        targets = ','.join(f'.st-key-performance_{key},[data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-performance_{key},>div>.st-key-performance_{key})'
                           for key in hidden)
        st.markdown('<style>'+targets+'{display:none!important}</style>', unsafe_allow_html=True)
    if not compare:
        baseline = None
    appearance = st.session_state.get('studio_appearance', 'light')
    color_scheme = st.session_state.get('studio_color_scheme', 'warm')
    colors, scale = palette(appearance), ui_scale()
    token = (data.get('created_at'), data.get('bars_file'), data.get('mode'))
    style_key = PERFORMANCE_LAYOUT_VERSION, appearance, color_scheme, tuple(sorted(colors.items())), scale
    st.session_state['performance_order'] = upgrade_performance_order(st.session_state.get('performance_order')) or load_performance_order()
    order = st.session_state['performance_order']
    opened = disclosure.opened

    def apply_reorder(event, key):
        source = 'performance_'+key
        handled = st.session_state.setdefault('_chart_reorder_events', {})
        if (not isinstance(event, dict) or event.get('action') != 'reorder' or event.get('source') != source
                or not event.get('id') or event['id'] == handled.get(source)):
            return
        handled[source] = event['id']
        target = str(event.get('target', '')).removeprefix('performance_')
        if target in order and target != key:
            updated = [item for item in order if item != key]
            position = updated.index(target)+(0 if event.get('before') else 1)
            updated.insert(position, key)
            try:
                save_performance_order(updated)
            except OSError as error:
                st.error(f'圖表順序未儲存：{error}')
            else:
                st.session_state['performance_order'] = updated
                st.rerun()

    def duration_figure(key, statistic=None, add=False, loss=False):
        minutes = run_analysis(data, 'holding-minutes', lambda: holding_minutes(records))
        return run_analysis(data, ('duration-panel', key, statistic, add, loss, style_key),
                            lambda: duration_panel(key, records, minutes, statistic, appearance, color_scheme,
                                                   colors, scale, add=add, loss=loss))

    def render_duration_distributions():
        for column, key in zip(st.columns(2, gap='small'), DURATION_DISTRIBUTIONS):
            slot = column.container(key='performance_duration_profit') if key == 'duration_profit' else column
            with slot:
                figure = duration_figure(key)
                if figure is None:
                    st.caption(f'{DURATION_DISTRIBUTIONS[key]}沒有可繪製的持倉期間資料。')
                else:
                    st.plotly_chart(figure, theme=None, use_container_width=True, key='performance-chart-'+key)
                    if key == 'duration_profit':
                        chart_controls('performance_duration_profit', str(token), allow_expand=False)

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
            if not disclosure.heading(key, LABELS[key], help=PANEL_HELP.get(key)):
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
            elif key == 'duration_all':
                figure = render_duration_distributions
            elif key == 'duration_reason':
                with st.container(key='duration_reason_controls'):
                    value_column, entry_column, outcome_column = st.columns([2, 1, 1], vertical_alignment='bottom')
                statistic = remembered_widget(value_column.selectbox, '持倉期間統計值', list(DURATION_STATISTICS),
                                              key='performance_duration_statistic')
                add = remembered_widget(entry_column.toggle, '建倉／加碼（開啟選加碼）', key='duration_reason_add')
                loss = remembered_widget(outcome_column.toggle, '獲利／虧損（開啟選虧損）', key='duration_reason_loss')
                figure = duration_figure(key, statistic, add, loss)
            else:
                if key in HOLDINGS and exposure is None:
                    controls = st.container(key='performance_exposure_controls')
                    exposure = add_exposure_panels(data, baseline, appearance, opened, controls, None)
                figure = (exposure or {}).get(key)
            if figure is None:
                st.caption('此紀錄沒有符合所選進場類型與損益結果的交易。' if key == 'duration_reason'
                           else '此紀錄沒有對應的圖表資料。')
                continue
            if callable(figure):
                figure()
            else:
                st.plotly_chart(figure, theme=None, use_container_width=True, key='performance-chart-'+key)
            event = chart_controls(container_key, str(token), sync_group='performance' if key in TIMELINES else None,
                                   paired_hover=key == 'position_distribution',
                                   allow_expand=False,
                                   reorder_keys=['performance_'+item for item in order])
            apply_reorder(event, key)


def render_daily_price(data, appearance, color_scheme, colors, ui_size):
    from analytics import cached_daily_catalog, cached_daily_prices
    market = live_market(data.get('_snapshot_path'), data)
    if data.get('bars_file'):
        bars_path = Path(data['_snapshot_path']).parent / data['bars_file']
        if 'catalog' in market:
            catalog = market['catalog']
            identity = (str(bars_path.resolve()),)
        else:
            identity = file_identity(bars_path)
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
