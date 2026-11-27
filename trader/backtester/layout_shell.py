"""Keep the shared result header pinned and account for its measured height."""
from pathlib import Path
import streamlit.components.v1 as components

_shell = components.declare_component('backtest_layout_shell', path=Path(__file__).with_name('shell'))


def pinned_header(history=None, saved_sources=None):
    _shell(key='layout_shell', history=history or [], saved_sources=saved_sources or {}, default=None)
