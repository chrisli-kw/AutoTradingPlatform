"""Keep the shared result header pinned and account for its measured height."""
from pathlib import Path
import streamlit.components.v1 as components

_shell = components.declare_component('backtest_layout_shell', path=Path(__file__).resolve().parents[1]/'static'/'shell')


def pinned_header(history=None, saved_sources=None, latest_summary=None, latest_label='', snapshot_context='', editor_workspace='', history_mode='short', history_writing=False):
    return _shell(key='layout_shell', history=history or [], saved_sources=saved_sources or {},
                  latest_summary=latest_summary or [], latest_label=latest_label,
                  snapshot_context=snapshot_context, editor_workspace=editor_workspace, history_mode=history_mode,
                  history_writing=history_writing, default=None)
