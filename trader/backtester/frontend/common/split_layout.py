"""Client-side resizable Streamlit panels; dragging never reruns a backtest."""
from pathlib import Path
import streamlit.components.v1 as components
import streamlit as st

_splitter = components.declare_component('backtest_split_layout', path=Path(__file__).resolve().parents[1]/'static'/'splitter')


def resizable_panels(name, left_key, right_key, ratio=.5, min_left=280, min_right=320):
    group = f'[data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"] .st-key-{left_key})'
    column = group+'>[data-testid="stColumn"]'
    track = f'clamp({min_left}px,calc((100% - 24px)*var(--studio-split-{name},{ratio})),calc(100% - {min_right+24}px))'
    # Sent before columns and expensive chart data; the bridge restores the
    # variable from localStorage before the panels' first visible paint.
    st.markdown(f'''<style>
.st-key-splitter_{name}{{display:none!important;height:0!important;min-height:0!important;line-height:0!important;padding:0!important;margin:0!important}}
html:not([data-studio-splits-ready]) {group}{{visibility:hidden}}
{group}{{display:grid!important;grid-template-columns:{track} minmax(0,1fr)!important;gap:24px!important;position:relative!important;width:100%;margin-left:0}}
{column}{{width:100%!important;min-width:0!important;max-width:none!important;box-sizing:border-box;padding-inline:12px;min-height:0;height:calc(100dvh - var(--studio-header-height,200px) - 24px);overflow-y:auto;overflow-x:hidden;overscroll-behavior-y:contain;scrollbar-gutter:stable;align-self:start}}
{group}:not(:has(>.studio-panel-resizer))::after{{content:"";position:absolute;top:0;bottom:0;left:calc({track} + 11px);width:2px;background:var(--studio-border,#94abc9);border-radius:3px;pointer-events:none}}
{group}[data-split-stacked="true"]{{grid-template-columns:minmax(0,1fr)!important}}
{group}[data-split-stacked="true"]>[data-testid="stColumn"]{{padding-inline:0;height:auto;overflow:visible;overscroll-behavior:auto;scrollbar-gutter:auto}}
{group}[data-split-stacked="true"]::after{{display:none}}
@media(max-width:779px){{{group}{{grid-template-columns:minmax(0,1fr)!important}}{column}{{padding-inline:0;height:auto;overflow:visible;overscroll-behavior:auto;scrollbar-gutter:auto}}{group}::after{{display:none}}}}
</style>''', unsafe_allow_html=True)
    _splitter(layout_id=name, left_key=left_key, right_key=right_key, ratio=ratio,
              min_left=min_left, min_right=min_right, key='splitter_'+name, default=None)
