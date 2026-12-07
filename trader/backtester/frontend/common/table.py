"""Theme-consistent local data table with source-row selection and pagination."""
import hashlib
from pathlib import Path
import pandas as pd
import streamlit.components.v1 as components
import streamlit as st
from theme_options import geometry, ui_scale, scale_css

_table = components.declare_component('backtest_data_table', path=Path(__file__).resolve().parents[1]/'static'/'table')


def themed_table(frame, colors, appearance, **options):
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if not options.get('hide_index', False):
        frame = frame.rename_axis(frame.index.name or '列').reset_index()
    datetime_columns = [column for column in frame if pd.api.types.is_datetime64_any_dtype(frame[column])]
    if datetime_columns:
        frame = frame.copy()
        for column in datetime_columns:
            frame[column] = frame[column].astype(str)
    for column in frame.select_dtypes(include='floating'):
        if frame[column].isin([float('inf'), float('-inf')]).any():
            frame = frame.copy()
            frame[column] = frame[column].replace({float('inf'): '∞', float('-inf'): '−∞'})
    payload = frame.to_json(orient='split', index=False, date_format='iso', force_ascii=False)
    revision = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    callback = options.get('on_selection_change')

    def selection_changed():
        event = st.session_state.get(options.get('key'))
        if isinstance(event, dict) and event.get('revision') == revision:
            callback(event)

    scale = ui_scale()
    result = _table(payload=payload, revision=revision, appearance=appearance,
                    state_key=str(st.session_state.get('workspace_path', ''))+':'+str(options.get('state_key', options.get('key', 'table'))),
                    palette={'fg': colors['foreground'], 'surface': colors['surface'],
                             'head': colors['tint'], 'border': colors['border'], 'line': colors['grid'],
                             'accent': colors['accent'], 'hover': colors['soft'], 'selected': colors['selected'],
                             **{key: scale_css(value, scale) for key, value in geometry(st.session_state.get('studio_ui_style', 'floating'), st.session_state.get('studio_roundness', 50)).items()}},
                    ui_scale=scale, density=st.session_state.get('studio_profile', {}).get('density', 'standard'),
                    selectable=options.get('on_select') == 'rerun', height=round(options.get('height', 500)*scale),
                    sticky_header=len(frame) > 15 or bool(options.get('sticky_header')),
                    multiple=options.get('selection_mode') == 'multi-row',
                    row_action=options.get('row_action'),
                    row_action_rows=options.get('row_action_rows', []),
                    extra_row_actions=options.get('extra_row_actions', []),
                    selected_rows=options.get('selected_rows', []),
                    selection_session=options.get('selection_session'),
                    key=options.get('key'), default=None, on_change=selection_changed if callback else None)
    if isinstance(result, dict) and result.get('revision') == revision:
        return {**result, 'received': True}
    return {'selection': {'rows': [], 'columns': []}, 'received': False}
