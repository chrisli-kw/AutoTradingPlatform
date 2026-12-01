"""Independent KBar panels with linked dates and persistent presentation order."""
import hashlib
from copy import deepcopy

import plotly.graph_objects as go
import streamlit as st

from chart_controls import chart_controls
from data import build_chart
from preferences import load_filter_preferences, save_filter_preferences
from ui import style_figure


def build_kbar_panels(frame, indicators, selected, padding, compress_gaps, appearance):
    price = build_chart(frame, (), selected, price_padding=padding, compress_gaps=compress_gaps)
    price.layout.annotations = ()
    figures = {'price': ('價格與成交量' if 'volume' in frame else '價格', price)}
    colors = ['#00bfa5', '#a855f7', '#e09b53', '#5695e7', '#da71ad', '#57bdce']
    for index, field in enumerate(indicators):
        figure = go.Figure(go.Scatter(x=frame.Time, y=frame[field], name=field, mode='lines',
                                     connectgaps=False, line=dict(color=colors[index % len(colors)])))
        figure.update_layout(xaxis=deepcopy(price.layout.xaxis.to_plotly_json()),
                             shapes=[deepcopy(shape.to_plotly_json()) for shape in price.layout.shapes],
                             showlegend=False)
        figures['field:'+field] = (field, figure)
    for key, (_, figure) in figures.items():
        figure.update_layout(height=546 if key == 'price' else 326,
                             margin=dict(l=55, r=35, t=64, b=35), hovermode='x unified')
        figure.update_xaxes(rangeslider_visible=False, showticklabels=True, ticks='outside', automargin=True)
        style_figure(figure, appearance)
    return figures


def render_kbar_panels(frame, indicators, selected, padding, compress_gaps, context, revision):
    scope = 'kbar-panel-order:'+hashlib.sha256((str(st.session_state.get('workspace_path', ''))+':'+context).encode()).hexdigest()
    saved = load_filter_preferences(scope).get('order', [])
    saved = list(dict.fromkeys(item for item in saved if isinstance(item, str))) if isinstance(saved, list) else []
    panels = build_kbar_panels(frame, indicators, selected, padding, compress_gaps,
                               st.session_state.get('studio_appearance', 'light'))
    order = [key for key in saved if key in panels]+[key for key in panels if key not in saved]
    containers = {key: 'kbar_figure' if key == 'price' else 'kbar_indicator_'+hashlib.sha256(key.encode()).hexdigest()[:16]
                  for key in order}
    for key in order:
        title, figure = panels[key]
        container = containers[key]
        with st.container(key=container, border=True):
            st.markdown('##### '+title)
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
