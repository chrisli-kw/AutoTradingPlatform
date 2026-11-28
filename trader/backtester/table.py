"""Theme-consistent local data table with source-row selection and pagination."""
import hashlib
from pathlib import Path
import pandas as pd
import streamlit.components.v1 as components
import streamlit as st
from theme_options import geometry

_table = components.declare_component('backtest_data_table', path=Path(__file__).with_name('table'))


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
    result = _table(payload=payload, revision=revision, appearance=appearance,
                    palette={'fg': colors['foreground'], 'surface': colors['surface'],
                             'head': colors['tint'], 'border': colors['border'], 'line': colors['grid'],
                             'accent': colors['accent'], 'hover': colors['soft'], 'selected': colors['selected'],
                             **geometry(st.session_state.get('studio_ui_style', 'floating'))},
                    selectable=options.get('on_select') == 'rerun', height=options.get('height', 500),
                    multiple=options.get('selection_mode') == 'multi-row',
                    key=options.get('key'), default=None)
    if isinstance(result, dict) and result.get('revision') == revision:
        return result
    return {'selection': {'rows': [], 'columns': []}}
