"""Appearance controls and the local color preview component."""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from preferences import save_ui_appearance
from theme_options import COLOR_ROLES, geometry, normalize_profile
from ui import palette


_picker = components.declare_component('backtest_appearance', path=Path(__file__).resolve().parents[1]/'static'/'appearance')


def render_palette_controls(scheme, style, roundness):
    current = st.session_state['studio_profile']
    bases = {mode: palette(mode, scheme, {}) for mode in ('light', 'oled')}
    event = _picker(
        roles=COLOR_ROLES, bases=bases, profile=current,
        geometry=geometry(style, roundness), mode=st.session_state.get('studio_palette_mode', st.session_state['studio_appearance']),
        field=st.session_state.get('studio_palette_field', 'accent'),
        key='appearance_palette', default=None,
    )
    if not isinstance(event, dict) or not isinstance(event.get('id'), str):
        return
    if event['id'] == st.session_state.get('_last_appearance_event'):
        return
    st.session_state['_last_appearance_event'] = event['id']
    profile = normalize_profile(event.get('profile'))
    if event.get('save'):
        try:
            save_ui_appearance(scheme, style, roundness, profile)
        except OSError as error:
            st.error(f'外觀未儲存：{error}')
            return
        st.session_state['_appearance_saved'] = True
    st.session_state['studio_profile'] = profile
    st.session_state['studio_color_scheme'] = scheme
    st.session_state['studio_ui_style'] = style
    if event.get('mode') in bases:
        st.session_state['studio_palette_mode'] = event['mode']
    if event.get('field') in COLOR_ROLES:
        st.session_state['studio_palette_field'] = event['field']
    st.session_state['_reopen_settings'] = True
    st.rerun(scope='app')
