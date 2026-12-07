"""Independent KBar panels with linked dates and persistent presentation order."""
import hashlib
from copy import deepcopy

import plotly.graph_objects as go
import streamlit as st

from chart_controls import chart_controls
from data import build_chart, chart_rangebreaks, chart_trade_lines
from chart_disclosure import ChartDisclosure
from preferences import load_filter_preferences, save_filter_preferences
from ui import palette, style_figure
from theme_options import ui_scale
from viewer_cache import run_analysis


SMA_DEFAULTS = (120, 360, 7200)
SMA_COLORS = ('#d49338', '#4a91df', '#ad70dc')
SMA_FIELDS = tuple(f'__studio_price_sma_{slot}' for slot in range(1, 4))
KBAR_LAYOUT_VERSION = 3
INTRADAY_HOVER = '%Y %b %d %H:%M'
DATE_TICKS = [
    dict(dtickrange=[None, 60_000], value='%H:%M:%S<br>%Y-%m-%d'),
    dict(dtickrange=[60_000, 86_400_000], value='%H:%M<br>%Y-%m-%d'),
    dict(dtickrange=[86_400_000, 'M1'], value='%Y-%m-%d'),
    dict(dtickrange=['M1', 'M12'], value='%Y-%m'),
    dict(dtickrange=['M12', None], value='%Y'),
]


def add_price_smas(source, visible, periods):
    """Calculate over original bars, then pick only the bars in the chart window."""
    close = next((column for column in source if str(column).lower() == 'close'), None)
    if close is None:
        return visible
    positions = source.index.get_indexer(visible.index)
    end = int(positions[-1])+1
    lookback = max((period for period in periods if period <= end), default=1)
    start = max(0, int(positions[0])-lookback+1)
    close = source[close].iloc[start:end]
    return visible.assign(**{
        field: close.rolling(period).mean().to_numpy()[positions-start] if period <= len(close) else float('nan')
        for field, period in zip(SMA_FIELDS, periods)
    })


def build_kbar_panels(frame, indicators, selected, padding, compress_gaps, appearance, opened=None, sma_periods=()):
    if opened is None:
        opened = {'price', *('field:'+field for field in indicators)}
    figures = {}
    if 'price' in opened:
        overlays = [(field, f'SMA {period}', color)
                    for field, period, color in zip(SMA_FIELDS, sma_periods, SMA_COLORS) if field in frame]
        price = build_chart(frame, (), selected, price_padding=padding, compress_gaps=compress_gaps,
                            price_overlays=overlays)
        price.layout.annotations = ()
        figures['price'] = ('價格與成交量' if 'volume' in frame else '價格', price)
        xaxis, shapes = price.layout.xaxis.to_plotly_json(), [shape.to_plotly_json() for shape in price.layout.shapes]
    else:
        xaxis = dict(rangebreaks=chart_rangebreaks(frame.Time)) if compress_gaps else {}
        shapes = list(chart_trade_lines(selected))
    colors = ['#00bfa5', '#a855f7', '#e09b53', '#5695e7', '#da71ad', '#57bdce']
    for index, field in enumerate(indicators):
        if 'field:'+field not in opened:
            continue
        figure = go.Figure(go.Scatter(x=frame.Time, y=frame[field], name=field, mode='lines',
                                     connectgaps=False, line=dict(color=colors[index % len(colors)])))
        figure.update_layout(xaxis=deepcopy(xaxis), shapes=deepcopy(shapes),
                             showlegend=False)
        figures['field:'+field] = (field, figure)
    for key, (_, figure) in figures.items():
        figure.update_layout(height=546 if key == 'price' else 326,
                             margin=dict(l=55, r=35, t=64, b=35), hovermode='x unified')
        figure.update_xaxes(type='date', rangeslider_visible=False, showticklabels=True, ticks='outside',
                            automargin=True, tickformatstops=DATE_TICKS, hoverformat=INTRADAY_HOVER)
        figure.update_traces(xhoverformat=INTRADAY_HOVER, selector=dict(type='candlestick'))
        style_figure(figure, appearance)
    return figures


@st.cache_resource(max_entries=3, show_spinner=False)
def overview_panels(key, _build):
    return _build()


def render_kbar_panels(load_window, indicators, selected, padding, compress_gaps, context, revision,
                      result, window_key, has_volume, sma_periods):
    scope = 'kbar-panel-order:'+hashlib.sha256((str(st.session_state.get('workspace_path', ''))+':'+context).encode()).hexdigest()
    saved = load_filter_preferences(scope).get('order', [])
    saved = list(dict.fromkeys(item for item in saved if isinstance(item, str))) if isinstance(saved, list) else []
    appearance = st.session_state.get('studio_appearance', 'light')
    labels = {'price': '價格與成交量' if has_volume else '價格', **{'field:'+field: field for field in indicators}}
    disclosure = ChartDisclosure('kbar')
    disclosure.bulk(list(labels))
    opened = disclosure.opened.intersection(labels)
    panels = {}
    if opened:
        periods = sma_periods if 'price' in opened else ()
        frame = load_window([field for field in indicators if 'field:'+field in opened], periods)
        if frame is not None and not frame.empty:
            build = lambda: build_kbar_panels(frame, indicators, selected, padding, compress_gaps, appearance,
                                             opened, sma_periods=periods)
            key = ('kbar-panels', KBAR_LAYOUT_VERSION, result.get('_bars_identity', (result['created_at'],)), window_key, tuple(indicators),
                   tuple(sorted(opened)), periods, padding, compress_gaps, appearance,
                   tuple(sorted(palette(appearance).items())), ui_scale())
            if len(frame)*(len(opened)+5+len(periods)) > 150_000:
                panels = build()
            else:
                panels = overview_panels(key, build) if selected is None else run_analysis(result, key, build)
    order = [key for key in saved if key in labels]+[key for key in labels if key not in saved]
    containers = {key: 'kbar_figure' if key == 'price' else 'kbar_indicator_'+hashlib.sha256(key.encode()).hexdigest()[:16]
                  for key in order}
    for key in order:
        container = containers[key]
        with st.container(key=container, border=True):
            if not disclosure.heading(container, labels[key], state_key=key):
                continue
            if key not in panels:
                st.caption('選取範圍沒有可繪製的資料。')
                continue
            _, figure = panels[key]
            st.plotly_chart(figure, theme=None, use_container_width=True, key='chart_'+container)
            event = chart_controls(container, revision, sync_group='kbar-panels',
                                   reorder_keys=list(containers.values()), allow_expand=False)
        if not isinstance(event, dict) or event.get('action') != 'reorder' or event.get('source') != container:
            continue
        handled = st.session_state.setdefault('_chart_reorder_events', {})
        if not event.get('id') or handled.get(container) == event['id']:
            continue
        handled[container] = event['id']
        target = next((key for key, value in containers.items() if value == event.get('target')), None)
        if target is None or target == key:
            continue
        updated = [item for item in order if item != key]
        updated.insert(updated.index(target)+(0 if event.get('before') else 1), key)
        try:
            save_filter_preferences(scope, {'order': updated+[item for item in saved if item not in updated]})
        except OSError as error:
            st.error(f'圖表順序未儲存：{error}')
        else:
            st.rerun()
