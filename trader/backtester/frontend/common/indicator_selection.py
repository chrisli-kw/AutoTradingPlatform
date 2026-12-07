"""Stable indicator choices independent of widget cleanup and available schemas."""
import hashlib
import streamlit as st
from preferences import load_filter_preferences, save_filter_preferences


def render_indicators(numeric, legacy_key):
    scope = 'view:'+hashlib.sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()
    context = st.session_state.setdefault('_saved_filter_context:'+scope, load_filter_preferences(scope))
    if 'line_indicators' not in context:
        # Preserve existing choices when upgrading from the per-dataset widget.
        previous = context.get(legacy_key)
        if previous is None:
            previous = next((value for key, value in reversed(list(context.items())) if key.startswith('indicators-')), [])
        context['line_indicators'] = list(previous) if isinstance(previous, list) else []
    selected = list(dict.fromkeys(str(value) for value in context['line_indicators']))
    widget_key = 'kbar_line_indicators'

    def persist(values):
        context['line_indicators'] = list(values)
        try:
            save_filter_preferences(scope, context)
        except OSError as error:
            st.error(f'指標仍保留於本次工作階段，但本機保存失敗：{error}')

    def clear():
        st.session_state[widget_key] = []
        persist([])

    with st.container(key='line_indicator_heading'):
        title, action = st.columns([3, 1], gap='small', vertical_alignment='center')
    title.markdown('折線指標（各自使用獨立縱軸）')
    action.button('清除全部選取', key='clear_line_indicators', on_click=clear)
    # Assign before constructing the widget on every run: changing its options,
    # or Streamlit deleting its old widget ID, must not replace the saved list.
    st.session_state[widget_key] = selected
    options = list(dict.fromkeys([*numeric, *selected]))
    values = st.multiselect('折線指標（各自使用獨立縱軸）', options, key=widget_key,
                           label_visibility='collapsed', on_change=lambda: persist(st.session_state[widget_key]))
    unavailable = [value for value in values if value not in numeric]
    if unavailable:
        st.caption('目前資料沒有這些數值欄位，保留選取等待資料可用：'+', '.join(unavailable))
    return [value for value in values if value in numeric]
