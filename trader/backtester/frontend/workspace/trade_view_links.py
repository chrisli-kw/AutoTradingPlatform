"""Jumps between the trade chart and feature views, carrying the same field across."""
import hashlib

import streamlit as st

from preferences import load_filter_preferences, save_filter_preferences

VIEW_KEY = 'trade_analysis_view'


def _set(key, value):
    st.session_state[key] = value
    st.session_state.setdefault('_filter_widget_drafts', {})[key] = value


def _context():
    scope = 'view:'+hashlib.sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()
    return scope, st.session_state.setdefault('_saved_filter_context:'+scope, load_filter_preferences(scope))


def focus_feature(field):
    """Open the feature view with this field first in the plotted list."""
    from filters import remembered_value
    current = st.session_state.get('trade_feature_lines') or remembered_value('trade_feature_lines', []) or []
    _set('trade_feature_custom_lines', True)
    _set('trade_feature_lines', [field, *[item for item in current if item != field]][:8])
    _set(VIEW_KEY, '特徵關聯')


def plotted_indicators():
    return list(_context()[1].get('line_indicators') or [])


def plot_on_chart(field):
    """Add the field as a line indicator and go back to the chart."""
    scope, context = _context()
    lines = list(context.get('line_indicators') or [])
    if field not in lines:
        lines.append(field)
    context['line_indicators'] = lines
    st.session_state['kbar_line_indicators'] = lines
    try:
        save_filter_preferences(scope, context)
    except OSError as error:
        st.toast(f'指標保留於本次工作階段，但本機保存失敗：{error}')
    _set(VIEW_KEY, '走勢與進出場')


def link_row(key, caption, fields, action, label, done=()):
    if not fields:
        return
    with st.container(key=key):
        st.caption(caption)
        for field in fields:
            finished = field in done
            st.button(f'✓ {field}' if finished else label.format(field), key=f'{key}-{field}', disabled=finished,
                      on_click=action, args=(field,))
