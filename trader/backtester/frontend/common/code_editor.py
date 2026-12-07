"""Offline Ace editor component; changes participate in Streamlit form submission."""
from pathlib import Path
import streamlit.components.v1 as components
import streamlit as st
from ui import palette
from theme_options import geometry, ui_scale, scale_css

_editor = components.declare_component('backtest_strategy_editor', path=Path(__file__).resolve().parents[1]/'static'/'editor')


def strategy_editor(name, source, revision, key, appearance=None, identity=None, saved_source=None, reset_token='',
                    *, formula=False, execution_mode=None, draft_preview=False, compact_formula=False):
    scale = ui_scale()
    colors = palette(appearance or 'light')
    editor_palette = {'bg': colors['surface'], 'panel': colors['soft'], 'fg': colors['foreground'],
                      'muted': colors['muted'], 'line': colors['border'], 'modeoff': colors['border'], 'accent': colors['accent']}
    style = st.session_state.get('studio_ui_style', 'floating')
    editor_palette.update({key: scale_css(value, scale) for key, value in geometry(style, st.session_state.get('studio_roundness', 50)).items()})
    height = (96 if compact_formula else 160) if formula else 500
    result = _editor(code=source, revision=revision, label=name, height=round(height*scale),
                     formula=formula, execution_mode=execution_mode, ui_scale=scale, key=key, draft_preview=draft_preview,
                     font_size=st.session_state.get('studio_profile', {}).get('editor_font', 15),
                     appearance=appearance, ui_style=style, editor_palette=editor_palette if appearance else None,
                     editor_id=identity or key, saved_source=source if saved_source is None else saved_source, reset_token=reset_token, default=None)
    if isinstance(result, dict) and result.get('revision') == revision and isinstance(result.get('value'), str):
        return result['value']
    return None if draft_preview else source
