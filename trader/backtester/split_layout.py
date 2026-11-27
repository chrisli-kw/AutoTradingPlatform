"""Client-side resizable Streamlit panels; dragging never reruns a backtest."""
from pathlib import Path
import streamlit.components.v1 as components

_splitter = components.declare_component('backtest_split_layout', path=Path(__file__).with_name('splitter'))


def resizable_panels(name, left_key, right_key, ratio=.5, min_left=280, min_right=320):
    _splitter(layout_id=name, left_key=left_key, right_key=right_key, ratio=ratio,
              min_left=min_left, min_right=min_right, key='splitter_'+name, default=None)
