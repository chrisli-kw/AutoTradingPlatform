"""Local browser controls for native Streamlit Plotly charts."""
from pathlib import Path
import streamlit.components.v1 as components

_controls = components.declare_component('backtest_chart_controls', path=Path(__file__).resolve().parents[1]/'static'/'chart_controls')


def chart_controls(container_key, revision=None, sync_group=None, reorder_keys=None, allow_expand=True, paired_hover=False):
    import streamlit as st
    return _controls(container_key=container_key, revision=revision, sync_group=sync_group,
                     workspace=st.session_state.get('workspace_path', ''),
                     allow_expand=allow_expand, paired_hover=paired_hover,
                     reorder_keys=reorder_keys or [], key='controls_'+container_key, default=None)
