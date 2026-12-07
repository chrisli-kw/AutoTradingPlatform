"""Appearance shared by the app, charts and embedded editor."""
from decimal import Decimal, InvalidOperation
from theme_options import ALTERNATE_COLORS, geometry, UI_STYLES, UI_FONT_STACK, scale_css, ui_scale, color_mix, contrast


def format_summary_value(value):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return str(value)
    try:
        number = Decimal(str(value).replace(',', ''))
        if not number.is_finite():
            return '—' if number.is_nan() else ('−∞' if number.is_signed() else '∞')
        result = format(number, ',f')
        return result.rstrip('0').rstrip('.') if '.' in result else result
    except (InvalidOperation, ValueError):
        return str(value)


PALETTES = {
    'light': dict(background='#f3f0e9', surface='#fffefa', soft='#ece7dd', foreground='#302c26',
                  muted='#665e52', border='#8d806d', grid='#d4cbbc', accent='#77654f', on_accent='#fffefa',
                  tint='#eee7da', selected='#e4dacb', up='#137b62', down='#c24955'),
    'oled': dict(background='#000000', surface='#0d0c09', soft='#1b1813', foreground='#f4efe6',
                 muted='#d0c5b4', border='#756b5b', grid='#363025', accent='#c9b393', on_accent='#211d16',
                 tint='#231f18', selected='#352e24', up='#79e3bd', down='#ff9ca7'),
}


def palette(appearance, color_scheme=None, overrides=None):
    import streamlit as st
    color_scheme = color_scheme or st.session_state.get('studio_color_scheme', 'warm')
    colors = dict(PALETTES.get(appearance, PALETTES['light']))
    if color_scheme in ALTERNATE_COLORS:
        keys = ('background','surface','soft','foreground','muted','border','grid','accent','on_accent','tint','selected')
        colors.update(zip(keys, ALTERNATE_COLORS[color_scheme].get(appearance, ALTERNATE_COLORS[color_scheme]['light'])))
    if overrides is None:
        overrides = st.session_state.get('studio_profile', {}).get('colors', {}).get(appearance, {})
    colors.update(overrides)
    if overrides:
        colors['soft'] = color_mix(colors['surface'], colors['foreground'], .07)
        colors['grid'] = color_mix(colors['surface'], colors['border'], .42)
        colors['tint'] = color_mix(colors['surface'], colors['accent'], .12)
        colors['selected'] = color_mix(colors['surface'], colors['accent'], .25)
        colors['on_accent'] = max(('#000000', '#ffffff'), key=lambda color: contrast(color, colors['accent']))
    return colors


def pad_xaxes(figure, fraction=.035):
    """Include edge breathing room in autorange, also after reset/linked zoom."""
    import re
    from datetime import date, datetime
    import pandas as pd

    axes = {key: figure.layout[key] for key in figure.layout if re.fullmatch(r'xaxis\d*', key)}
    parents = {key: key for key in axes}
    def root(key):
        while parents[key] != key:
            key = parents[key]
        return key
    for key, axis in axes.items():
        match = 'xaxis'+axis.matches[1:] if axis.matches else None
        if match in axes:
            parents[root(key)] = root(match)
    groups = {}
    for key in axes:
        groups.setdefault(root(key), {'axes': [], 'traces': []})['axes'].append(axes[key])
    for trace in figure.data:
        values = getattr(trace, 'x', None)
        key = 'xaxis'+(getattr(trace, 'xaxis', None) or 'x')[1:]
        if values is not None and len(values) and key in parents:
            groups[root(key)]['traces'].append(trace)
    for group in groups.values():
        values = [value for trace in group['traces'] for value in trace.x if pd.notna(value)]
        if not values:
            continue
        first = values[0]
        is_date = (any(axis.type == 'date' for axis in group['axes'])
                   or isinstance(first, (date, datetime, pd.Timestamp))
                   or pd.api.types.is_datetime64_any_dtype(pd.Series(values).dtype)
                   or isinstance(first, str) and re.match(r'^\d{4}-\d{2}', first))
        if is_date:
            dates = pd.DatetimeIndex(pd.to_datetime(values, errors='coerce', format='mixed')).dropna()
            if dates.empty:
                continue
            start, end = dates.min(), dates.max()
            padding = (end-start)*fraction
            for trace in group['traces']:
                if trace.type not in ('candlestick', 'bar'):
                    continue
                points = pd.DatetimeIndex(pd.to_datetime(trace.x, errors='coerce', format='mixed')).dropna().unique().sort_values()
                step = points.to_series().diff().median() if len(points)>1 else pd.Timedelta(days=1)
                padding = max(padding, step*.65)
            padding = max(padding, pd.Timedelta(seconds=1))
            bounds = [(start-padding).isoformat(), (end+padding).isoformat()]
        elif all(isinstance(value, str) for value in values):
            categories = list(dict.fromkeys(values))
            padding = max(.65, (len(categories)-1)*fraction)
            for axis in group['axes']:
                axis.update(type='category', categoryorder='array', categoryarray=categories,
                            range=[-padding, len(categories)-1+padding], autorange=False)
            continue
        else:
            numbers = pd.to_numeric(pd.Series(values), errors='coerce').replace([float('inf'), float('-inf')], float('nan')).dropna()
            if numbers.empty:
                continue
            start, end = float(numbers.min()), float(numbers.max())
            padding = (end-start)*fraction if end>start else max(abs(start)*.05, 1.)
            bounds = [start-padding, end+padding]
        for axis in group['axes']:
            axis.update(autorangeoptions=dict(include=bounds))
    return figure


def style_figure(figure, appearance='light', x_padding=.035, number_format=',.5~f', color_scheme=None, colors=None, scale=None):
    colors = colors if colors is not None else palette(appearance, color_scheme)
    scale = ui_scale() if scale is None else scale
    figure.update_layout(
        template='plotly_white' if appearance == 'light' else 'plotly_dark',
        paper_bgcolor=colors['surface'], plot_bgcolor=colors['surface'],
        font=dict(color=colors['foreground'], family=UI_FONT_STACK, size=14*scale),
        hoverlabel=dict(bgcolor=colors['surface'], bordercolor=colors['border'],
                        font=dict(color=colors['foreground'], family=UI_FONT_STACK, size=14*scale)),
        legend=dict(font=dict(color=colors['foreground'])))
    axes = dict(gridcolor=colors['grid'], zerolinecolor=colors['border'], linecolor=colors['border'],
                tickfont=dict(color=colors['muted'], size=14*scale*.7),
                title_font_size=14*scale*1.2*.7)
    figure.update_xaxes(**axes)
    figure.update_yaxes(**axes)
    figure.update_annotations(font=dict(color=colors['foreground'], size=14*scale))
    # Record the base height so re-styling the same chart never compounds scaling.
    meta = dict(figure.layout.meta) if isinstance(figure.layout.meta, dict) else {}
    if figure.layout.height:
        base_height = meta.setdefault('studio_base_height', figure.layout.height)
        figure.update_layout(height=round(base_height*scale), meta=meta)
    figure.update_traces(increasing_line_color=colors['up'], decreasing_line_color=colors['down'],
                         increasing_fillcolor=colors['up'], decreasing_fillcolor=colors['down'],
                         selector=dict(type='candlestick'))
    figure.update_layout(margin=dict(l=max(55, figure.layout.margin.l or 0), r=max(35, figure.layout.margin.r or 0)))
    pad_xaxes(figure, x_padding)
    figure.update_yaxes(tickformat=number_format, hoverformat=number_format, exponentformat='none', showexponent='none')
    for trace in figure.data:
        if 'yhoverformat' in trace._valid_props:
            trace.yhoverformat = number_format
        if getattr(trace, 'hovertemplate', None):
            trace.hovertemplate = trace.hovertemplate.replace('%{y:,.0f}', '%{y:'+number_format+'}')
        values = getattr(trace, 'x', None)
        if values is not None and len(values):
            import numbers
            if isinstance(values[0], numbers.Number):
                axis = 'xaxis'+(getattr(trace, 'xaxis', None) or 'x')[1:]
                figure.layout[axis].update(tickformat=number_format, hoverformat=number_format,
                                           exponentformat='none', showexponent='none')
                if 'xhoverformat' in trace._valid_props:
                    trace.xhoverformat = number_format
    return figure


def inject_theme(appearance):
    import streamlit as st
    colors = palette(appearance)
    variables = ';'.join(f'--studio-{key.replace("_", "-")}:{value}' for key, value in colors.items())
    scheme = 'light' if appearance == 'light' else 'dark'
    scale = ui_scale()
    st.markdown(f'<style>:root{{{variables};--studio-ui-font:{UI_FONT_STACK};--studio-ui-scale:{scale};color-scheme:{scheme};font-size:{16*scale}px}}</style>', unsafe_allow_html=True)
    st.markdown(scale_css(STYLES, scale), unsafe_allow_html=True)
    style = st.session_state.get('studio_ui_style', 'floating')
    if style not in UI_STYLES:
        style = 'floating'
    tokens = geometry(style, st.session_state.get('studio_roundness', 50))
    st.markdown(scale_css('<style>:root{' + ';'.join('--studio-'+key+':'+value.replace('var(--fg)', 'var(--studio-foreground)') for key, value in tokens.items()) + '}' + SHAPE_STYLES[style] + SHARED_SHAPE_STYLES + '</style>', scale), unsafe_allow_html=True)
    st.markdown(scale_css(LAYOUT_TYPOGRAPHY, scale), unsafe_allow_html=True)
    st.markdown(f'<span data-studio-appearance="{appearance}" data-studio-style="{style}" data-studio-color="{st.session_state.get("studio_color_scheme", "warm")}" hidden></span>', unsafe_allow_html=True)


SHARED_SHAPE_STYLES = """
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button,[data-testid="stPopoverButton"]{border-radius:var(--studio-button-radius)!important}
[data-testid="stPlotlyChart"],[data-testid="stForm"],[data-testid="stExpander"]{border-radius:var(--studio-radius)!important;box-shadow:var(--studio-shadow)}
:is(.st-key-history_records,.st-key-history_more_records) button{border-radius:var(--studio-radius)!important}
[data-editor-window],[data-chart-window]{border-radius:var(--studio-radius)!important}
[data-editor-window],[data-chart-expanded="true"]{border-bottom-right-radius:min(var(--studio-radius),5px)!important}
[data-floating-editor-tab]{border-radius:var(--studio-button-radius)!important}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stPopoverBody"],.studio-summary-preview,.st-key-global_summary{border-radius:var(--studio-radius)!important}
[data-testid="stTextInputRootElement"],.stNumberInput [data-baseweb="input"],.stSelectbox [data-baseweb="select"]>div,.stMultiSelect [data-baseweb="select"]>div{border-radius:var(--studio-button-radius)!important}
/* One geometry source wins over individual view and preset selectors. Keep
   switch tracks/thumbs, radio dots and chart drag rails in their native shapes. */
:root :is(.stApp,[role="dialog"]) :is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"]) button,
:root :is(.stApp,[role="dialog"]) [data-testid="stPopoverButton"],
:root :is(.stApp,[role="dialog"]) :is(.studio-history-action,.studio-stop-backtest,.studio-summary-trigger,.studio-summary-preview button,[data-floating-editor-tab]){border-radius:var(--studio-button-radius)!important}
:root :is(.stApp,[role="dialog"]) :is(.stSelectbox,.stMultiSelect) [data-baseweb="select"]>div,
:root :is(.stApp,[role="dialog"]) [data-baseweb="input"],:root :is(.stApp,[role="dialog"]) [data-testid="stTextInputRootElement"],
:root :is(.stApp,[role="dialog"]) [data-testid="stNumberInputContainer"],:root :is(.stApp,[role="dialog"]) textarea,
:root :is(.stApp,[role="dialog"]) [data-baseweb="textarea"]{border-radius:var(--studio-button-radius)!important}
:root :is(.stApp,[role="dialog"]) :is([data-testid="stForm"],[data-testid="stExpander"],[data-testid="stPlotlyChart"],[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stDataFrame"],[data-testid="stCode"],.st-key-editor_toolbar,[data-resizable-layout]){border-radius:var(--studio-radius)!important}
:root :is([data-testid="stPopoverBody"],.studio-summary-preview,.st-key-global_summary,[role="dialog"],[data-editor-window],[data-chart-window]){border-radius:var(--studio-radius)!important}
:root :is([data-editor-window],[data-chart-window]) button:not([role="switch"]),:root [data-editor-window] select{border-radius:var(--studio-button-radius)!important}
"""
# 層次面板: depth comes from surface layers and hairlines instead of bright outlines.
# Containers use a softened border; inputs keep --studio-border for >= 3:1 boundaries.
_STUDIO_CARDS = (':is(.st-key-research_preparation,.st-key-research_tool_settings,.st-key-research_actions,'
                 '.st-key-research_result_card,.st-key-research_tool_score,.st-key-workspace_strategy_card,'
                 '.st-key-statistics_left,.st-key-statistics_right,.st-key-performance_section,'
                 '.st-key-trade_details_card,.st-key-trade_kbar_card,.st-key-kbar_figure,[class*="st-key-kbar_indicator_"])')
STUDIO_STYLE = '''
:root{--studio-hairline:color-mix(in srgb,var(--studio-border) 42%,var(--studio-surface));--studio-raised:color-mix(in srgb,var(--studio-surface) 70%,var(--studio-soft))}
[data-testid="stAppViewContainer"]{background:radial-gradient(1100px 380px at 12% -160px,color-mix(in srgb,var(--studio-accent) 10%,transparent),transparent 72%),var(--studio-background)!important}
/* Header: brand mark, segmented navigation and KPI tiles */
.st-key-global_header{background:color-mix(in srgb,var(--studio-surface) 88%,transparent)!important;border-bottom:1px solid var(--studio-hairline)!important;padding:10px 16px 12px!important}
.st-key-topbar .studio-brand-inline::before{content:"";flex:0 0 14px;width:14px;height:14px;border-radius:4px;background:linear-gradient(135deg,var(--studio-accent) 0 45%,var(--studio-up) 46% 100%);transform:rotate(45deg) scale(.85);box-shadow:0 0 0 4px color-mix(in srgb,var(--studio-accent) 14%,transparent);margin-right:2px}
.st-key-topbar .studio-brand-inline{font-size:13px!important;letter-spacing:.02em}
.st-key-topbar .studio-brand-inline span{padding:2px 8px;border:1px solid var(--studio-hairline);border-radius:999px;background:var(--studio-soft);font-size:11px!important}
:root .stApp .st-key-top_navigation [role="radiogroup"]{display:inline-flex;gap:2px;padding:3px;background:var(--studio-soft);border:1px solid var(--studio-hairline);border-radius:calc(var(--studio-button-radius) + 3px)}
:root .stApp .st-key-top_navigation [data-baseweb="radio"]{border-bottom:0!important;border-radius:var(--studio-button-radius)!important;padding:6px 14px!important;transition:background .15s,box-shadow .15s}
:root .stApp .st-key-top_navigation [data-baseweb="radio"]:hover{background:color-mix(in srgb,var(--studio-surface) 55%,transparent)}
:root .stApp .st-key-top_navigation [data-baseweb="radio"]:has(input:checked){background:var(--studio-surface)!important;box-shadow:0 1px 3px #0000002e,inset 0 0 0 1px var(--studio-hairline)}
:root .stApp .st-key-top_navigation [data-baseweb="radio"] p{color:var(--studio-muted)}
:root .stApp .st-key-top_navigation [data-baseweb="radio"]:has(input:checked) p{color:var(--studio-accent)!important;font-weight:600}
.st-key-global_history{border-top:0!important}
/* Compact KPI strip: label, value and change share one line; the value keeps its weight. */
:root .stApp .st-key-global_summary{background:transparent!important;border:0!important;padding:0!important;margin-top:6px}
.st-key-global_summary [data-testid="stHorizontalBlock"]{gap:6px!important}
:root .stApp .st-key-global_header [class*="st-key-metric_"]{position:relative;overflow:hidden;padding:5px 12px 5px 14px!important;background:var(--studio-raised)!important;border:1px solid var(--studio-hairline)!important;border-radius:var(--studio-radius)!important}
:root .stApp .st-key-global_header [class*="st-key-metric_"]::before{content:"";position:absolute;left:0;top:7px;bottom:7px;width:3px;border-radius:0 3px 3px 0;background:color-mix(in srgb,var(--studio-accent) 70%,transparent)}
:root .stApp .st-key-global_header [data-testid="stMetric"]{display:flex!important;flex-wrap:nowrap;align-items:baseline;justify-content:flex-start;gap:8px;min-height:0!important;white-space:nowrap;overflow:hidden}
:root .stApp .st-key-global_header [data-testid="stMetricLabel"]{flex:0 1 auto;min-width:0;min-height:0!important;margin:0!important;overflow:hidden}
:root .stApp .st-key-global_header [data-testid="stMetricLabel"] p{font-size:11.5px;color:var(--studio-muted);overflow:hidden;text-overflow:ellipsis}
:root .stApp .st-key-global_header [data-testid="stMetricValue"]{flex:0 0 auto;font-size:19px;line-height:1.25;font-weight:650;letter-spacing:-.2px}
:root .stApp .st-key-global_header [data-testid="stMetricDelta"]{flex:0 0 auto;font-size:12px!important;color:var(--studio-muted)!important}
/* Compact history row and progress line */
:root .stApp .st-key-global_header{gap:2px!important;padding-bottom:8px!important}
:root .stApp .st-key-global_history{gap:4px!important;padding-top:2px}
:root .stApp .st-key-history_records>[data-testid="stHorizontalBlock"]{min-height:30px}
:root .stApp :is(.st-key-history_records,.st-key-history_more_list) .stButton button:not(.studio-history-action){min-height:30px!important;height:30px!important;max-height:30px!important;padding-block:4px!important}
:root .stApp .st-key-history_more [data-testid="stPopoverButton"]{height:30px;min-height:30px}
:root .stApp .studio-history-title{font-size:16px!important}
:root .stApp .st-key-backtest_progress{margin-top:2px}
:root .stApp :is(.st-key-backtest_progress_row,.st-key-backtest_progress_row [data-testid="stProgress"]){min-height:18px!important}
:root .stApp .st-key-backtest_progress [data-testid="stProgress"] p{font-size:11px!important;color:var(--studio-muted)}
:root .stApp .st-key-backtest_progress [role="progressbar"]>div{height:4px!important}
/* The workspace context row only repeated the active tab name. */
:root .stApp .st-key-global_header .st-key-workspace_context{display:none!important}
.st-key-backtest_progress:not(:has([data-testid="stProgress"] p)):not(:has(.st-key-stop_backtest button)){display:none!important}
/* History records: neutral chips; selection uses the accent ring */
:root .stApp :is(.st-key-history_records,.st-key-history_more_list) .stButton button[data-history-card]:not([data-history-record="true"]){background:var(--studio-soft)!important;border-color:var(--studio-hairline)!important}
:root .stApp :is(.st-key-history_records,.st-key-history_more_list) .stButton button[data-history-card]:not([data-history-record="true"])[kind="primary"]{background:var(--studio-tint)!important;border-color:var(--studio-accent)!important;box-shadow:inset 0 0 0 1px var(--studio-accent)}
:root .stApp :is(.st-key-history_records,.st-key-history_more_list) .stButton button[data-history-card]:not([data-history-record="true"])[kind="primary"] p{color:var(--studio-accent)!important}
/* Page context row and panels */
:root .stApp :is(.st-key-research_context,.st-key-workspace_context,.st-key-trades_context){border-top:0;padding-top:6px;margin-top:2px}
:root .stApp :is(.st-key-research_context,.st-key-workspace_context,.st-key-trades_context) h3{font-size:16px!important;font-weight:650;letter-spacing:.01em}
.studio-panel-resizer>span{background:var(--studio-hairline)!important;transition:background .15s}
.studio-panel-resizer:hover>span{background:var(--studio-accent)!important}
[data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"] :is(.st-key-workspace_left,.st-key-research_left,.st-key-trade_panel))::after{background:var(--studio-hairline)!important}
:root .stApp [data-testid="stVerticalBlockBorderWrapper"]:has(> CARDS){border:1px solid var(--studio-hairline)!important;background:var(--studio-surface);box-shadow:var(--studio-shadow)}
:root .stApp CARDS{border-color:var(--studio-hairline)!important}
:root .stApp CARDS [data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--studio-hairline)!important}
:root .stApp CARDS :is([data-testid="stExpander"],[data-testid="stForm"],[data-testid="stDataFrame"],[data-testid="stCode"]){border-color:var(--studio-hairline)!important;box-shadow:none}
:root .stApp :is(.st-key-workspace_strategy_card,.st-key-statistics_left,.st-key-statistics_right,.st-key-performance_section,.st-key-trade_details_card,.st-key-trade_kbar_card) h3,
:root .stApp .studio-research-step{display:flex;align-items:center;gap:8px}
:root .stApp :is(.st-key-workspace_strategy_card,.st-key-statistics_left,.st-key-statistics_right,.st-key-performance_section,.st-key-trade_details_card,.st-key-trade_kbar_card) h3::before{content:"";flex:0 0 3px;width:3px;height:14px;border-radius:2px;background:var(--studio-accent)}
:root .stApp .studio-research-step span{border:0;border-radius:999px;min-width:20px;height:20px;background:var(--studio-tint);color:var(--studio-accent);font-weight:700}
:root .stApp .st-key-research_actions{box-shadow:0 -10px 18px -8px color-mix(in srgb,var(--studio-background) 85%,transparent)}
/* Controls: recessed fields, quiet secondary buttons, solid primary */
:root .stApp :is([data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],.stSelectbox [data-baseweb="select"]>div,.stMultiSelect [data-baseweb="select"]>div,.stDateInput [data-baseweb="input"],.stTextArea [data-baseweb="textarea"]){background:var(--studio-raised)!important;transition:border-color .15s,box-shadow .15s}
:root .stApp :is([data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],[data-baseweb="select"]>div,.stTextArea [data-baseweb="textarea"]):focus-within{box-shadow:0 0 0 3px color-mix(in srgb,var(--studio-accent) 22%,transparent)}
:root .stApp :is([data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],.stSelectbox [data-baseweb="select"]) :is(input,div,button){background-color:transparent!important}
:root .stApp :is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"]) button:not([kind*="primary"]):not([data-history-card]):not(.studio-history-action){background:var(--studio-raised);transition:background .15s,border-color .15s,color .15s}
:root .stApp :is(button[kind="primary"],button[kind="primaryFormSubmit"]):not([data-history-card]){box-shadow:0 1px 2px #00000026,inset 0 1px 0 #ffffff26;font-weight:600}
:root .stApp :is(button[kind="primary"],button[kind="primaryFormSubmit"]):not([data-history-card]):hover{filter:brightness(1.08)}
:root .stApp .studio-analysis-jumps button{border:1px solid var(--studio-hairline)!important;border-radius:999px!important;background:var(--studio-soft);padding:4px 11px!important;color:var(--studio-muted)}
:root .stApp .studio-analysis-jumps button:is(:hover,:focus-visible){color:var(--studio-accent);border-color:var(--studio-accent)!important;background:var(--studio-tint)}
/* Research: folded settings summary and the scored tool list beside the result. */
.studio-research-summary{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 4px}
.studio-research-summary span{display:inline-flex;align-items:baseline;gap:6px;padding:4px 10px;border-radius:999px;background:var(--studio-soft);border:1px solid var(--studio-hairline);font-size:12px;color:var(--studio-foreground);max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.studio-research-summary small{font-size:10.5px;color:var(--studio-muted)}
:root .stApp .st-key-research_result_layout{container-type:inline-size}
:root .stApp .st-key-research_result_layout{flex-direction:row!important;flex-wrap:nowrap;gap:12px!important;align-items:flex-start}
:root .stApp .st-key-research_result_layout>*:has(.st-key-research_result_tabs){flex:0 0 148px!important;width:148px!important;min-width:0;position:sticky;top:8px}
:root .stApp .st-key-research_result_layout>*:has(.st-key-research_result_content){flex:1 1 0!important;width:auto!important;min-width:0}
:root .stApp .st-key-research_result_layout .st-key-research_result_tabs{border-bottom:0;padding:0}
:root .stApp .st-key-research_result_layout .st-key-research_result_tabs [role="radiogroup"]{flex-direction:column;align-items:stretch;flex-wrap:nowrap;gap:2px}
:root .stApp .st-key-research_result_layout .st-key-research_result_tabs [data-baseweb="radio"]{border-radius:6px!important;border:1px solid transparent;border-left:2px solid transparent;padding:6px 8px!important;width:100%}
:root .stApp .st-key-research_result_layout .st-key-research_result_tabs [data-baseweb="radio"] p{font-size:12px!important}
:root .stApp .st-key-research_result_layout .st-key-research_result_tabs [data-baseweb="radio"]:has(input:checked){border-color:var(--studio-hairline);border-left-color:var(--studio-accent);background:var(--studio-tint)}
@container (max-width:620px){
  :root .stApp .st-key-research_result_layout{flex-direction:column!important;align-items:stretch}
  :root .stApp .st-key-research_result_layout>*{flex:1 1 auto!important;width:100%!important;position:static!important}
  :root .stApp .st-key-research_result_layout .st-key-research_result_tabs [role="radiogroup"]{flex-direction:row;flex-wrap:wrap}
  :root .stApp .st-key-research_result_layout .st-key-research_result_tabs [data-baseweb="radio"]{width:auto;border-left-width:1px}
}
/* Workspace views: overview cards and the statistics pair sit side by side and wrap when narrow. */
:root .stApp .st-key-overview_tables{flex-direction:row!important;flex-wrap:wrap;gap:12px!important;align-items:flex-start}
:root .stApp .st-key-overview_tables>*{flex:1 1 300px;min-width:0}
:root .stApp :is(.st-key-overview_to_performance,.st-key-overview_to_statistics,.st-key-overview_to_conditions) button{justify-content:flex-end;background:transparent!important;border:0!important;box-shadow:none!important;min-height:26px;padding:0 4px!important}
:root .stApp :is(.st-key-overview_to_performance,.st-key-overview_to_statistics,.st-key-overview_to_conditions) button p{color:var(--studio-accent)!important;font-size:12px!important}
:root .stApp .st-key-performance_chart_picker [data-testid="stBaseButton-pillsActive"]{background:var(--studio-tint)!important;border-color:var(--studio-accent)!important}
:root .stApp .st-key-performance_chart_picker [data-testid="stBaseButton-pillsActive"] p{color:var(--studio-accent)!important}
:root .stApp .st-key-workspace_view_tabs{position:sticky;top:0;z-index:6;background:var(--studio-background);padding-top:2px}
:root .stApp .st-key-performance_chart_picker [data-testid="stButtonGroup"]{flex-wrap:wrap;gap:6px}
/* Research summary chips, recent analyses and the stale-result bar. */
:root .stApp :is(.st-key-research_summary_chips,[class*="st-key-research_recent_chips"]){flex-direction:row!important;flex-wrap:wrap;gap:6px!important;align-items:center}
:root .stApp :is(.st-key-research_summary_chips,[class*="st-key-research_recent_chips"])>*{width:auto!important;flex:0 1 auto;min-width:0;max-width:100%}
:root .stApp :is(.st-key-research_summary_chips,[class*="st-key-research_recent_chips"]) :is(.stButton button,[data-testid="stPopoverButton"]){min-height:28px!important;height:auto;padding:3px 12px!important;border-radius:999px!important;background:var(--studio-soft)!important;border:1px solid var(--studio-hairline)!important;max-width:100%}
:root .stApp :is(.st-key-research_summary_chips,[class*="st-key-research_recent_chips"]) :is(.stButton button,[data-testid="stPopoverButton"]) p{font-size:12px!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
:root .stApp .st-key-research_summary_chips [data-testid="stPopoverButton"]{border-color:var(--studio-accent)!important;background:var(--studio-tint)!important}
:root .stApp .st-key-research_summary_chips [data-testid="stPopoverButton"] p{color:var(--studio-accent)!important;font-family:var(--studio-mono-font,ui-monospace),monospace}
:root .stApp [class*="st-key-research_recent_chips"] .stButton button:disabled{opacity:1!important;border-color:var(--studio-accent)!important;background:var(--studio-tint)!important}
:root .stApp [class*="st-key-research_recent_chips"] .stButton button:disabled p{color:var(--studio-accent)!important}
:root .stApp :is(.st-key-research_recent,.st-key-research_recent_fresh){gap:2px!important;padding-top:4px;border-top:1px solid var(--studio-hairline)}
:root .stApp .st-key-research_stale_bar{padding:8px 12px;border-radius:var(--studio-radius,8px);background:color-mix(in srgb,#f7b267 14%,transparent);border:1px solid color-mix(in srgb,#f7b267 70%,transparent)}
:root .stApp .st-key-research_stale_bar p{margin:0;font-size:12.5px}
/* Cross-view links between the trade chart and the feature view. */
:root .stApp :is(.st-key-indicator_feature_links,.st-key-feature_plot_links){flex-direction:row!important;flex-wrap:wrap;gap:6px!important;align-items:center;margin-top:4px}
:root .stApp :is(.st-key-indicator_feature_links,.st-key-feature_plot_links)>*{width:auto!important;flex:0 1 auto;min-width:0}
:root .stApp :is(.st-key-indicator_feature_links,.st-key-feature_plot_links) [data-testid="stCaptionContainer"] p{margin:0}
:root .stApp :is(.st-key-indicator_feature_links,.st-key-feature_plot_links) .stButton button{min-height:26px!important;height:auto;padding:2px 10px!important;border-radius:999px!important;background:var(--studio-soft)!important;border:1px solid var(--studio-hairline)!important}
:root .stApp :is(.st-key-indicator_feature_links,.st-key-feature_plot_links) .stButton button p{font-size:11.5px!important;color:var(--studio-accent)!important;font-family:var(--studio-mono-font,ui-monospace),monospace}
:root .stApp :is(.st-key-indicator_feature_links,.st-key-feature_plot_links) .stButton button:disabled p{color:var(--studio-muted)!important}
/* Composite score */
:root .stApp .studio-score-value{font-size:22px;font-weight:700;margin-left:8px;color:var(--studio-foreground)}
/* Rolling evaluation: distribution chips */
:root .stApp .studio-rolling-stats{display:flex;flex-wrap:wrap;gap:4px 6px;align-items:center;margin:2px 0 6px}
:root .stApp .studio-rolling-title{font-size:12px;font-weight:600;color:var(--studio-foreground);margin-right:4px}
:root .stApp .studio-rolling-chip{font-size:12px;padding:1px 8px;border:1px solid var(--studio-border);border-radius:999px;color:var(--studio-muted);background:var(--studio-surface)}
:root .stApp .studio-rolling-chip b{font-weight:500;color:var(--studio-foreground);margin-right:3px}
/* Trades: the view switch reads as tabs; active filters show as removable chips. */
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [role="radiogroup"]{gap:2px!important;border-bottom:1px solid var(--studio-hairline);flex-wrap:nowrap}
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [data-baseweb="radio"]{margin:0!important;padding:7px 14px 8px!important;border-bottom:2px solid transparent;border-radius:0!important;background:transparent!important}
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [data-baseweb="radio"]>div:first-child{display:none}
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [data-baseweb="radio"] p{font-size:13px!important;color:var(--studio-muted)!important}
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [data-baseweb="radio"]:has(input:checked){border-bottom-color:var(--studio-accent)}
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [data-baseweb="radio"]:has(input:checked) p{color:var(--studio-accent)!important;font-weight:650}
:root .stApp :is(.st-key-trade_analysis_view,.st-key-workspace_analysis_view) [data-baseweb="radio"]:has(input:focus-visible){outline:2px solid var(--studio-accent);outline-offset:-2px}
:root .stApp [class*="st-key-filter_chips_"]{flex-direction:row!important;flex-wrap:wrap;gap:6px!important;margin:2px 0 4px}
:root .stApp [class*="st-key-filter_chips_"]:not(:has(button)){display:none!important}
:root .stApp [class*="st-key-filter_chips_"]>[data-testid="stElementContainer"]{width:auto!important;flex:0 1 auto;min-width:0;max-width:100%}
:root .stApp [class*="st-key-filter_chips_"] .stButton button{min-height:26px!important;height:auto;padding:3px 10px!important;border-radius:999px!important;background:var(--studio-tint)!important;border:1px solid color-mix(in srgb,var(--studio-accent) 45%,transparent)!important;max-width:100%}
:root .stApp [class*="st-key-filter_chips_"] .stButton button p{font-size:11.5px!important;color:var(--studio-accent)!important;font-family:var(--studio-mono-font,ui-monospace),monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
:root .stApp [class*="st-key-filter_chips_"] .stButton button:hover{border-color:var(--studio-accent)!important}
:root .stApp .st-key-research_result_tabs [data-baseweb="radio"]{border-radius:999px!important}
:root .stApp .st-key-research_result_tabs [data-baseweb="radio"]:has(input:checked){border-color:var(--studio-accent);color:var(--studio-accent)}
:root .stApp .st-key-research_result_tabs [data-baseweb="radio"]:has(input:checked) p{color:var(--studio-accent)!important;font-weight:600}
:root .stApp [data-testid="stAlert"]{background:var(--studio-tint)!important;border:1px solid color-mix(in srgb,var(--studio-accent) 35%,transparent)!important}
:root .stApp [data-chart-reorderable="true"] [data-testid="stPlotlyChart"]::after{border-color:var(--studio-hairline)}
:root .stApp [data-testid="stPlotlyChart"]{border-color:var(--studio-hairline)!important}
:root :is([data-testid="stPopoverBody"],[role="dialog"]){box-shadow:0 18px 48px -12px #00000080!important;border-color:var(--studio-hairline)!important}
*{scrollbar-width:thin;scrollbar-color:color-mix(in srgb,var(--studio-border) 60%,transparent) transparent}
'''.replace('CARDS', _STUDIO_CARDS)
SHAPE_STYLES = {
    'floating': '''[data-testid="stForm"],[data-testid="stExpander"],[data-testid="stPlotlyChart"]{border-color:var(--studio-grid)!important}
        .stTabs [data-baseweb="tab"]{border-radius:10px 10px 0 0}''',
    'crisp': '''[data-testid="stForm"],[data-testid="stExpander"],[data-testid="stPlotlyChart"]{border:1px solid var(--studio-border)!important}
        :is(.st-key-workspace_left,.st-key-workspace_right,.st-key-statistics_left,.st-key-statistics_right) h3{border-left:3px solid var(--studio-accent);padding-left:9px}''',
    'inset': '''[data-testid="stForm"]{background:var(--studio-soft)!important;border:1px solid var(--studio-border)!important}
        [data-testid="stPlotlyChart"]{border:1px solid var(--studio-border)!important;padding:12px!important;background:var(--studio-soft)!important}
        .st-key-editor_toolbar{padding:10px;background:var(--studio-soft)}
        [data-testid="stFormSubmitButton"] button{border-bottom-width:3px!important}''',
    'open': '''[data-testid="stForm"],[data-testid="stExpander"],[data-testid="stPlotlyChart"]{border:0!important;border-top:1px solid var(--studio-border)!important;border-bottom:1px solid var(--studio-grid)!important;background:transparent!important}
        .stTabs [data-baseweb="tab-list"]{background:transparent!important}
        .st-key-top_navigation [data-baseweb="radio"]:has(input:checked){background:transparent!important;border-bottom:2px solid var(--studio-accent);border-radius:0!important}''',
    'dock': '''[data-testid="stForm"]{border:1px solid var(--studio-border)!important;background:var(--studio-surface)}
        [data-resizable-layout]{border:1px solid var(--studio-border);border-radius:12px;background:var(--studio-surface)}
        :is(.st-key-workspace_left,.st-key-workspace_right,.st-key-statistics_left,.st-key-statistics_right,.st-key-trade_panel,.st-key-kbar_panel) h3{background:var(--studio-soft);border-bottom:1px solid var(--studio-border);padding:10px}
        .st-key-editor_toolbar,.stTabs [data-baseweb="tab-list"]{background:var(--studio-soft);padding:8px}
        .stTabs [data-baseweb="tab"][aria-selected="true"]{background:var(--studio-accent)!important;color:var(--studio-on-accent)!important;border-radius:5px}
        .stTabs [data-baseweb="tab"][aria-selected="true"] p{color:var(--studio-on-accent)!important}
        .st-key-top_navigation [role="radiogroup"]{background:var(--studio-soft);border:1px solid var(--studio-grid);border-radius:8px;padding:3px}''',
    'studio': STUDIO_STYLE,
}


def dataframe(data, **kwargs):
    """Render headers and cells in the same palette, independent of native canvas theme."""
    import streamlit as st
    from table import themed_table
    appearance = st.session_state.get('studio_appearance', 'light')
    return themed_table(data, palette(appearance), appearance, **kwargs)


STYLES = """<style>
.st-key-performance_switches>[data-testid="stHorizontalBlock"]{display:flex!important;flex-wrap:wrap!important;justify-content:flex-start;align-items:center;gap:6px 18px!important}
.st-key-performance_switches>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:0 0 auto!important;width:max-content!important;min-width:0!important;max-width:100%}
.st-key-performance_switches [data-testid="stColumn"]:has(.st-key-performance_chart_bulk){margin-left:auto}
:is(.st-key-performance_chart_bulk,.st-key-kbar_chart_bulk) .stButton{display:flex;justify-content:flex-end}
.st-key-performance_switches .stToggle label{margin-bottom:0}
.st-key-duration_reason_controls [data-testid="stCheckbox"]{display:flex;flex-direction:row;align-items:center;min-height:40px;margin:0!important}
.st-key-duration_reason_controls label[data-baseweb="checkbox"]{margin:0!important;align-items:center;white-space:nowrap}
.st-key-duration_reason_controls [data-testid="stWidgetLabel"] p{font-size:0!important}
.st-key-duration_reason_controls [data-testid="stWidgetLabel"] p::after{font-size:13px;color:var(--studio-foreground)}
.st-key-duration_reason_add [data-testid="stWidgetLabel"] p::after{content:"建倉"}
.st-key-duration_reason_add label:has(input:checked) [data-testid="stWidgetLabel"] p::after{content:"加碼"}
.st-key-duration_reason_loss [data-testid="stWidgetLabel"] p::after{content:"獲利"}
.st-key-duration_reason_loss label:has(input:checked) [data-testid="stWidgetLabel"] p::after{content:"虧損"}
.st-key-roundness_control{gap:4px!important}
.st-key-roundness_control .stMarkdown :is([data-testid="stMarkdownContainer"],p){margin:0!important}
.st-key-roundness_control .stMarkdown p{min-height:24px;display:flex;align-items:center;font-size:14px}
.st-key-clear_line_indicators,.st-key-clear_line_indicators .stButton{display:flex!important;align-items:center;justify-content:flex-end}
.st-key-line_indicator_heading [data-testid="stMarkdownContainer"]{margin:0!important}
.st-key-line_indicator_heading p{margin-block:0}
.st-key-history_clear_footer{display:flex!important;flex-direction:row!important;align-items:center!important;justify-content:flex-end!important;min-height:30px}
.st-key-history_clear_footer>[data-testid="stElementContainer"]{width:auto!important;flex:none!important;margin-left:auto}
.stApp .st-key-clear_line_indicators button,.st-key-history_clear_footer .stButton button{width:auto!important;min-height:26px!important;height:26px!important;padding:2px 9px!important;border-radius:5px!important;display:inline-flex!important;align-items:center;justify-content:center;white-space:nowrap}
.stApp .st-key-clear_line_indicators button p,.st-key-history_clear_footer .stButton button p{font-size:12px!important;line-height:18px!important;margin:0!important}
.studio-history-clear-tip{position:fixed;z-index:2147483647;pointer-events:none!important;box-sizing:border-box;max-width:min(224px,calc(100vw - 24px));padding:5.6px 8.4px;border:1px solid var(--studio-border);border-radius:5.6px;background:var(--studio-surface);color:var(--studio-foreground);font:9.8px/1.65 var(--studio-ui-font);box-shadow:0 2px 8px #0003;overflow-wrap:anywhere}
[class*="st-key-datetime_filter_"] [data-testid="stTextInputRootElement"]{position:relative}
[class*="st-key-datetime_filter_"] input:not([type="date"]){padding-right:40px!important}
[class*="st-key-datetime_study_"] [data-testid="stTextInputRootElement"]{position:relative}
[class*="st-key-datetime_study_"] input:not([type="datetime-local"]){padding-right:34px!important;font-variant-numeric:tabular-nums}
.studio-filter-calendar-button{position:absolute;right:5px;top:50%;transform:translateY(-50%);width:28px;height:28px;min-height:0!important;padding:4px!important;display:grid;place-items:center;border:0!important;border-radius:4px;background:transparent;color:var(--studio-foreground);cursor:pointer}
.studio-filter-calendar-button:hover{background:var(--studio-tint)}
.studio-filter-calendar-native{position:absolute!important;right:5px;bottom:0;width:1px!important;height:1px!important;min-height:0!important;padding:0!important;opacity:0;pointer-events:none}
.stDialog:has(.st-key-settings_dialog_content){z-index:1001!important}
.stDialog:has(.st-key-settings_dialog_content)>div,.stDialog:has(.st-key-settings_dialog_content) [role="dialog"]{opacity:1!important;transition:none!important;animation:none!important}
.stDialog:has(.st-key-settings_dialog_content) button[aria-label="Close"]{color:var(--studio-foreground)!important}
[role="dialog"]:has(.st-key-settings_dialog_content){position:fixed!important;left:25vw!important;top:max(12px,4dvh)!important;width:50vw!important;height:min(92dvh,calc(100dvh - 24px))!important;max-width:calc(100vw - 24px)!important;max-height:calc(100dvh - 24px)!important;min-width:0!important;margin:0!important;transform:none!important;box-sizing:border-box;overflow-x:hidden!important;overflow-y:auto!important;scrollbar-gutter:stable;overscroll-behavior:contain;background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border);border-radius:var(--studio-radius)}
.st-key-settings_dialog_content{container-type:inline-size;min-width:0}
.st-key-design_settings_row>[data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,1.15fr);align-items:start}
.st-key-design_settings_row>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:100%!important;min-width:0!important}
@container(max-width:570px){
  .st-key-design_settings_row>[data-testid="stHorizontalBlock"]{grid-template-columns:repeat(2,minmax(0,1fr))}
  .st-key-design_settings_row>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:last-child{grid-column:1/-1}
}
@container(max-width:345px){
  .st-key-design_settings_row>[data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr)}
}
.st-key-settings_footer [data-testid="stFormSubmitButton"] button,.st-key-settings_footer .stButton button{width:40%!important;margin-left:auto;display:block}
[role="dialog"]:has(.st-key-settings_dialog_content)>div{background:var(--studio-surface);color:var(--studio-foreground)}
.st-key-source_settings .stButton button{padding:0!important;min-height:36px;font-size:20px;border-radius:7px!important}
.studio-chart-toolbar{display:none!important}
[data-chart-expanded="true"]>.studio-chart-toolbar{display:flex!important}
[data-chart-expanded="false"]{padding-bottom:44px!important}
[data-chart-expanded="true"] .studio-chart-expanded-path{box-sizing:border-box!important;height:var(--studio-expanded-plot-height)!important;min-height:0!important;max-height:none!important;width:100%!important;max-width:none!important;flex-shrink:0!important}
.studio-chart-expand-zone{position:absolute;left:12px;bottom:6px;width:40px;height:36px;z-index:15;display:flex;align-items:center;justify-content:center}
.studio-chart-expand-zone button,.studio-chart-grip-zone button{opacity:0;transition:opacity .12s;background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);padding:0;border-radius:7px;min-width:28px;height:30px;font-size:20px;cursor:pointer}
.studio-chart-expand-zone:hover button,.studio-chart-expand-zone:focus-within button,.studio-chart-grip-zone:hover button,.studio-chart-grip-zone:focus-within button{opacity:1}
.studio-chart-grip-zone{position:absolute;left:0;top:0;bottom:0;width:34px;z-index:14;display:flex;align-items:center;justify-content:center}
.studio-chart-grip-zone button{display:grid;grid-template-columns:repeat(2,3px);grid-template-rows:repeat(3,3px);gap:3px;align-content:center;justify-content:center;min-width:24px;width:24px;height:34px;cursor:grab;touch-action:none}
.studio-chart-grip-zone button span{width:3px;height:3px;border-radius:50%;background:var(--studio-accent);pointer-events:none}
.studio-chart-reordering{opacity:.65}
.studio-chart-reordering .studio-chart-grip-zone button{opacity:1;cursor:grabbing}
[data-chart-expanded="true"]>.studio-chart-grip-zone,[data-chart-expanded="true"]>.studio-chart-expand-zone{display:none}
:is([data-chart-reorderable="true"][data-chart-custom-expand="false"],[data-testid="stVerticalBlock"]:has(>[data-testid="stVerticalBlockBorderWrapper"]>:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]))){padding:12px 10px 12px 20px!important;min-width:0;box-sizing:border-box}
[data-chart-reorderable="true"] [data-testid="stPlotlyChart"]{position:relative;box-sizing:border-box!important;width:100%!important;min-width:0!important;padding:0!important;overflow:hidden;isolation:isolate;background-clip:padding-box}
[data-chart-reorderable="true"] [data-testid="stPlotlyChart"]::after{content:"";position:absolute;inset:0;z-index:2;pointer-events:none;border:1.25px solid var(--studio-border);border-radius:inherit;box-sizing:border-box}
[data-chart-reorderable="true"]>.studio-chart-grip-zone{width:18px}
[data-chart-reorderable="true"]>.studio-chart-grip-zone button{opacity:0;width:100%;min-width:0;height:100%;border:0;border-right:1px solid var(--studio-grid);border-radius:0;background:var(--studio-tint)}
[data-chart-reorderable="true"]>.studio-chart-grip-zone:hover button,[data-chart-reorderable="true"]>.studio-chart-grip-zone:focus-within button{opacity:1}
@media(hover:none){.studio-chart-expand-zone button,.studio-chart-grip-zone button{opacity:1}}
[class*="st-key-filter_row_"] [data-testid="stHorizontalBlock"]{gap:6px!important}
[class*="st-key-filter_add_"] button,[class*="st-key-filter_remove_"] button{padding:0!important;min-width:0!important;font-size:19px!important}
.stApp,[data-testid="stAppViewContainer"],.main {background:var(--studio-background);color:var(--studio-foreground)}
.stApp {--background-color:var(--studio-background);--secondary-background-color:var(--studio-soft);--text-color:var(--studio-foreground);--primary-color:var(--studio-accent);font-family:var(--studio-ui-font)}
.st-key-execution_mode{gap:10px!important}
.st-key-execution_mode [data-testid="stCheckbox"]{margin:0!important}
.studio-mode-title{font-size:14px;color:var(--studio-foreground)}
.st-key-execution_mode label[data-baseweb="checkbox"]{display:flex;align-items:center;min-height:23.1px!important;margin:0!important;padding:0!important}
:is(.st-key-execution_mode,.st-key-history_mode) label[data-baseweb="checkbox"]>div:first-child{position:relative!important;flex:0 0 30.4px!important;width:30.4px!important;height:17.6px!important;min-width:30.4px!important;border:0!important;border-radius:999px!important;background:var(--studio-border)!important;margin:0 12.8px 0 0!important}
:is(.st-key-execution_mode,.st-key-history_mode) label[data-baseweb="checkbox"]:has(input:checked)>div:first-child{background:#35956b!important}
:is(.st-key-execution_mode,.st-key-history_mode) label[data-baseweb="checkbox"]>div:first-child>div{position:absolute!important;left:2.4px!important;top:50%!important;width:12.8px!important;height:12.8px!important;margin:0!important;border:0!important;border-radius:50%!important;background:#fff!important;transform:translateY(-50%)!important}
:is(.st-key-execution_mode,.st-key-history_mode) label[data-baseweb="checkbox"]:has(input:checked)>div:first-child>div{left:auto!important;right:2.4px!important}
.st-key-execution_mode [data-testid="stWidgetLabel"] p{font-size:0!important;line-height:16px!important;min-width:31px}
.st-key-execution_mode [data-testid="stWidgetLabel"]{display:flex;align-items:center;min-height:23.1px;margin:0!important;padding:0!important}
.st-key-execution_mode [data-testid="stWidgetLabel"] p{display:flex;align-items:center;margin:0!important}
.st-key-execution_mode [data-testid="stTooltipIcon"]{display:flex;align-items:center;align-self:center!important;margin-top:0!important;margin-bottom:0!important}
.st-key-execution_mode [data-testid="stWidgetLabel"] p::after{content:"short";font-size:12px;line-height:16px;color:var(--studio-foreground)}
.st-key-execution_mode label[data-baseweb="checkbox"]:has(input:checked) [data-testid="stWidgetLabel"] p::after{content:"long"}
[data-testid="stHeader"] {background:transparent;pointer-events:none}
[data-testid="stHeader"] button,[data-testid="stHeader"] [role="button"] {pointer-events:auto}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"] {display:none}
[data-testid="stMainBlockContainer"],.block-container {max-width:none!important;width:100%!important;padding-top:4rem!important;padding-bottom:3rem;padding-left:8px!important;padding-right:8px!important}
[data-testid="stSidebar"] {background:var(--studio-surface);border-right:1px solid var(--studio-border);min-width:245px;max-width:270px}
[data-testid="stSidebarContent"] {padding-top:1rem}
[data-testid="stSidebarUserContent"] {padding-top:1rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.8rem}
.studio-brand {display:flex;align-items:center;gap:10px;font-size:18px;font-weight:650;letter-spacing:-.7px;margin:0 0 3px}
.studio-brand-mark {display:grid;place-items:center;width:33px;height:33px;border-radius:9px;background:var(--studio-accent);color:var(--studio-on-accent);font-size:24px}
.studio-wordmark {font-size:11px;letter-spacing:1.8px;color:var(--studio-muted);margin:4px 0 25px}
.studio-rail-label {color:var(--studio-muted);font-size:11px;letter-spacing:1.6px;margin:0 0 3px}
.studio-footer {color:var(--studio-muted);font-size:12px;padding-top:16px;border-top:1px solid var(--studio-border);margin-top:24px}
.studio-breadcrumb {font-size:13px;color:var(--studio-muted);margin:7px 0 15px}
.studio-heading h1 {font-size:30px;font-weight:650;letter-spacing:-.8px;margin:0;padding:.1rem 0 .4rem;color:var(--studio-foreground)}
.studio-heading p {color:var(--studio-muted);font-size:14px;margin:0 0 18px}
h1,h2,h3,h4,h5,h6,p,label,[data-testid="stMarkdownContainer"] {color:var(--studio-foreground)}
h2 {font-size:21px;font-weight:600;letter-spacing:.01em} h3 {font-size:17px;font-weight:600;letter-spacing:.01em}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p {color:var(--studio-muted)!important;font-size:13px;opacity:1!important}
[data-testid="stWidgetLabel"] p {font-size:14px;color:var(--studio-foreground)}
.st-key-topic [role="radiogroup"] {gap:6px}
.st-key-topic [data-baseweb="radio"] {margin:0;padding:12px;border-radius:8px;width:100%;background:transparent}
.st-key-topic [data-baseweb="radio"]:has(input:checked) {background:var(--studio-tint)}
.st-key-topic [data-baseweb="radio"]:has(input:checked) p {color:var(--studio-accent);font-weight:600}
.st-key-topic [data-baseweb="radio"] > div:first-child {display:none}
.st-key-topic [data-baseweb="radio"] > div:last-child {padding-left:0}
.st-key-appearance_control {max-width:220px;margin-left:auto}
button:focus-visible,a:focus-visible,[data-baseweb="radio"]:has(input:focus-visible) {outline:2px solid var(--studio-accent)!important;outline-offset:3px}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button {background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:8px;min-height:40px}
.stButton button:hover,.stDownloadButton button:hover,[data-testid="stFormSubmitButton"] button:hover {border-color:var(--studio-accent);color:var(--studio-accent);background:var(--studio-tint)}
button[kind="primary"],[data-testid="stBaseButton-primary"] {background:var(--studio-accent)!important;border-color:var(--studio-accent)!important;color:var(--studio-on-accent)!important}
button[kind="primary"] p,[data-testid="stBaseButton-primary"] p {color:var(--studio-on-accent)!important}
button[kind="primaryFormSubmit"],[data-testid="stBaseButton-primaryFormSubmit"] {background:var(--studio-accent)!important;border-color:var(--studio-accent)!important;color:var(--studio-on-accent)!important}
button[kind="primaryFormSubmit"] p,[data-testid="stBaseButton-primaryFormSubmit"] p {color:var(--studio-on-accent)!important}
[data-testid="stTextInputRootElement"],[data-baseweb="select"] > div,[data-baseweb="input"],[data-baseweb="base-input"],.stNumberInput input {background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border-color:var(--studio-border)!important}
input,textarea {color:var(--studio-foreground)!important;caret-color:var(--studio-accent)!important}
[data-baseweb="popover"],[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"],[data-baseweb="calendar"] {background:var(--studio-surface)!important;color:var(--studio-foreground)!important}
:root:has([data-studio-appearance="light"]) [data-baseweb="tooltip"],
:root:has([data-studio-appearance="light"]) div:has(>[data-testid="stTooltipContent"]) {background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border);border-radius:7px;box-shadow:0 3px 12px #1823371a}
:root:has([data-studio-appearance="light"]) [data-testid="stTooltipContent"],
:root:has([data-studio-appearance="light"]) [data-testid="stTooltipContent"] * {background:transparent!important;color:var(--studio-foreground)!important}
.stSelectbox [data-baseweb="select"] > div,.stMultiSelect [data-baseweb="select"] > div,.stTextInput [data-baseweb="input"],.stNumberInput [data-baseweb="input"],.stDateInput [data-baseweb="input"] {border:1px solid var(--studio-border)!important;border-radius:7px!important;background:var(--studio-surface)!important}
.stSelectbox [data-baseweb="select"] div,.stSelectbox [data-baseweb="select"] input,.stNumberInput button {background:var(--studio-surface)!important;color:var(--studio-foreground)!important}
.stSelectbox svg,.stMultiSelect svg {fill:var(--studio-muted)!important;color:var(--studio-muted)!important}
[data-baseweb="tooltip"],div:has(>[data-testid="stTooltipContent"]){background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border);border-radius:8px;box-shadow:0 4px 16px #0003;backdrop-filter:none!important;filter:none!important}
[data-testid="stTooltipContent"],[data-testid="stTooltipContent"] *{color:var(--studio-foreground)!important;background:transparent!important;opacity:1!important;font-size:14px;line-height:1.65}
[data-baseweb="tooltip"],[data-baseweb="popover"]:has([data-testid="stTooltipContent"]),div:has(>[data-testid="stTooltipContent"]),div:has(>div>[data-testid="stTooltipContent"]){opacity:1!important;filter:none!important;backdrop-filter:none!important;transition:none!important;animation:none!important}
[data-testid="stTooltipHoverTarget"]{color:var(--studio-foreground)!important;opacity:1!important}
[data-testid="stTooltipHoverTarget"] svg,[data-testid="stTooltipHoverTarget"] [data-testid="stIconMaterial"]{color:var(--studio-foreground)!important;fill:var(--studio-foreground)!important;opacity:1!important}
:is([data-testid="stHeading"],[data-testid="stHeadingWithActionElements"]) [data-testid="stTooltipHoverTarget"]{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px}
:is([data-testid="stHeading"],[data-testid="stHeadingWithActionElements"]) [data-testid="stTooltipHoverTarget"] svg{display:none!important}
:is([data-testid="stHeading"],[data-testid="stHeadingWithActionElements"]) [data-testid="stTooltipHoverTarget"]::after{content:"?";display:grid;place-items:center;width:18px;height:18px;border:1.5px solid var(--studio-border);border-radius:50%;background:var(--studio-surface);color:var(--studio-foreground);font:700 12px/1 var(--studio-ui-font)}
[data-testid="stTooltipIcon"]{color:var(--studio-muted)!important;opacity:1!important}
[data-testid="stTooltipHoverTarget"]:has(>svg){display:inline-flex;align-items:center;justify-content:center}
[data-testid="stTooltipHoverTarget"]>svg{display:none!important}
[data-testid="stTooltipHoverTarget"]:has(>svg)::after{content:"?";display:grid;place-items:center;width:16px;height:16px;border:1px solid var(--studio-border);border-radius:50%;background:var(--studio-surface);color:var(--studio-foreground);font:600 11px/1 var(--studio-ui-font)}
[data-testid="stHeadingWithActionElements"]:has([data-testid="stTooltipIcon"]){align-items:center}
[data-testid="stHeadingWithActionElements"] [data-testid="stTooltipIcon"]{align-self:center;margin:0 0 0 8px}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button,[data-testid="stPopoverButton"],[data-testid="stForm"],[data-testid="stPlotlyChart"]{border-width:1.25px!important;border-style:solid!important;border-color:var(--studio-border)!important}
[data-baseweb="tag"] {background:var(--studio-tint)!important;color:var(--studio-accent)!important;border:1px solid var(--studio-border)!important}
[data-baseweb="tag"] span,[data-baseweb="tag"] svg {color:var(--studio-accent)!important;fill:var(--studio-accent)!important}
[data-baseweb="checkbox"] div,[data-baseweb="radio"] div {border-color:var(--studio-border)}
.stNumberInput button:hover {background:var(--studio-tint)!important}
.stNumberInput button svg {display:block!important;fill:currentColor!important;color:var(--studio-foreground)!important;opacity:1!important;width:16px;height:16px}
.stNumberInput button:disabled {opacity:.4!important}
[data-testid="stNumberInputContainer"] {border:1px solid var(--studio-border)!important;border-radius:7px;background:var(--studio-surface)!important}
label[data-baseweb="radio"] > div:first-child {background:var(--studio-surface)!important;border:1.5px solid var(--studio-border)!important}
label[data-baseweb="radio"]:has(input:checked) > div:first-child {background:var(--studio-accent)!important;border-color:var(--studio-accent)!important}
label[data-baseweb="radio"] > div:first-child > div {background:transparent!important}
label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {background:var(--studio-on-accent)!important}
label[data-baseweb="checkbox"] > span:first-child,label[data-baseweb="checkbox"] > div:first-child {background:var(--studio-surface)!important;border:1.5px solid var(--studio-border)!important}
label[data-baseweb="checkbox"]:has(input:checked) > span:first-child,label[data-baseweb="checkbox"]:has(input:checked) > div:first-child {background:var(--studio-accent)!important;border-color:var(--studio-accent)!important}
label[data-baseweb="checkbox"] svg {fill:var(--studio-on-accent)!important;color:var(--studio-on-accent)!important}
[data-testid="stPlotlyChart"] {background:var(--studio-surface);border:1px solid var(--studio-border);border-radius:12px;padding:8px;box-shadow:0 1px 3px color-mix(in srgb,var(--studio-border) 22%,transparent)}
[role="option"] {background:var(--studio-surface);color:var(--studio-foreground)}
[role="option"]:hover {background:var(--studio-tint)}
[role="option"][aria-selected="true"],[role="option"][data-studio-option-focus="true"],[role="option"]:focus-visible{background:var(--studio-selected)!important;background-color:var(--studio-selected)!important;color:var(--studio-foreground)!important;box-shadow:inset 3px 0 var(--studio-accent);outline:1px solid var(--studio-border);outline-offset:-1px;transition:none!important;animation:none!important}
[role="option"][aria-selected="true"] *,[role="option"][data-studio-option-focus="true"] *{color:var(--studio-foreground)!important;background:transparent!important}
[data-testid="stMetric"] [data-testid="stMetricLabel"] p {font-size:13px;color:var(--studio-muted)}
[data-testid="stMetricValue"] {font-size:30px;font-weight:600;color:var(--studio-foreground);font-variant-numeric:tabular-nums;letter-spacing:-.7px}
[class*="st-key-metric_"] {background:var(--studio-surface);border:1px solid var(--studio-border);border-radius:11px;padding:16px!important}
[class*="st-key-metric_"] [data-testid="stVerticalBlock"] {gap:4px}
[class*="st-key-metric_"] [data-testid="stCaptionContainer"] p {font-size:11px}
[data-testid="stForm"] {background:var(--studio-surface);border-color:var(--studio-border);border-radius:11px;padding:16px}
[data-testid="stTabs"] [role="tablist"] {gap:0;background:var(--studio-soft);border-bottom:1px solid var(--studio-border)}
[data-testid="stTabs"] button[role="tab"] {padding:10px 13px;font-size:13px;color:var(--studio-muted)}
[data-testid="stTabs"] button[aria-selected="true"] {color:var(--studio-accent)!important;background:var(--studio-surface)!important}
[data-testid="stTabs"] button[aria-selected="true"] p {color:var(--studio-accent)!important}
[data-testid="stTabs"] button[role="tab"] p {font-family:var(--studio-ui-font);font-size:12px}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background-color:var(--studio-accent)}
button[role="tab"] {background:var(--studio-soft)!important;color:var(--studio-muted)!important}
button[role="tab"][aria-selected="true"],button[role="tab"][aria-selected="true"]:hover {background:var(--studio-surface)!important;color:var(--studio-accent)!important}
button[role="tab"] p {color:inherit!important}
[data-testid="stExpander"] {background:var(--studio-surface);border:1px solid var(--studio-border)!important;border-radius:9px}
[data-testid="stExpander"] summary {color:var(--studio-foreground)}
[data-testid="stDataFrame"],[data-testid="stDataFrameResizable"] {border:1px solid var(--studio-border);border-radius:9px;overflow:hidden}
[data-testid="stCode"] {border:1px solid var(--studio-border);border-radius:8px}
.studio-cache {color:var(--studio-accent);background:var(--studio-tint);font-size:12px;border-radius:5px;padding:4px 8px;display:inline-block;margin:0 0 12px}
.st-key-editor_toolbar{position:sticky;bottom:0;z-index:8;background:var(--studio-surface);border-top:1px solid var(--studio-border);padding:10px 0 0;box-shadow:0 -5px 12px color-mix(in srgb,var(--studio-background) 80%,transparent);container-type:inline-size}
.st-key-editor_toolbar [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:minmax(100px,1fr) 1.3fr 1.5fr 1.1fr;gap:8px!important;align-items:center}
.st-key-editor_toolbar [data-testid="stColumn"]{width:100%!important;min-width:0!important}
.studio-action-status{display:flex;align-items:center;justify-content:space-between;gap:12px}
/* Save status sits on the button row (left), wrapping above the buttons only when the pane is narrow. */
.st-key-editor_toolbar{flex-direction:row!important;flex-wrap:wrap;align-items:center;justify-content:space-between;column-gap:12px!important;row-gap:6px!important}
.st-key-editor_toolbar>[data-testid="stElementContainer"]:has(.studio-action-status){flex:1 0 auto;width:auto!important;min-width:max-content}
.st-key-editor_toolbar>[data-testid="stHorizontalBlock"]{flex:0 0 auto;max-width:100%;width:auto!important;min-width:0;margin-left:auto}
@container (max-width:500px){
 .st-key-editor_toolbar [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(2,minmax(0,1fr))}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(1){grid-column:1;grid-row:1}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(4){grid-column:2;grid-row:1}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(2){grid-column:1;grid-row:2}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(3){grid-column:2;grid-row:2}
}
.st-key-editor_toolbar .studio-cache{margin:0;font-size:11px}
.st-key-strategy_tabs [role="tablist"]{display:none!important}
.studio-editor-status{font-size:12px;color:var(--studio-muted)}
.st-key-editor_toolbar [data-testid="stFormSubmitButton"] button{font-size:13px;white-space:nowrap}
.st-key-editor_toolbar [data-testid="stFormSubmitButton"] button,.st-key-editor_toolbar [data-testid="stPopoverButton"]{height:23.1px!important;min-height:23.1px!important;padding:0 10px!important;font-size:12px;white-space:nowrap;display:flex;align-items:center;justify-content:center}
.st-key-editor_toolbar [data-testid="stFormSubmitButton"] button p,.st-key-editor_toolbar [data-testid="stPopoverButton"] p{font-size:11.2px!important;line-height:1.2}
.st-key-editor_toolbar [data-testid="stHorizontalBlock"]{grid-template-columns:max-content repeat(3,max-content)!important;justify-content:end!important;gap:8px!important}
.st-key-editor_toolbar [data-testid="stColumn"],.st-key-editor_toolbar [data-testid="stElementContainer"]{width:fit-content!important;max-width:100%!important}
.st-key-editor_save button::after,.st-key-editor_run button::after{content:none!important;display:none!important}
.st-key-editor_save button{min-width:132.5px!important}
.st-key-editor_run button{min-width:97.5px!important}
.st-key-editor_toolbar [data-testid="stPopoverButton"]{min-width:117.5px!important}
[data-testid="stPopoverBody"]:has(button[kind="secondaryFormSubmit"]) [data-testid="stFormSubmitButton"] button{min-height:22px!important;height:22px!important;padding:0 12px!important;font-size:12px}
[data-testid="stPopoverBody"]:has(button[kind="secondaryFormSubmit"]) [data-testid="stFormSubmitButton"] button p{font-size:11.2px!important;line-height:1.2;white-space:nowrap}
[data-testid="stPopoverBody"]:has(button[kind="secondaryFormSubmit"]) [data-testid="stCaptionContainer"] p{font-size:12px}
[class*="st-key-filter_row_"] :is([data-baseweb="select"]>div,[data-testid="stTextInputRootElement"]){height:var(--studio-field-height)}
[class*="st-key-filter_row_"] [data-testid="stCaptionContainer"]{min-height:34px;display:flex;align-items:center;margin:0!important}
[class*="st-key-filter_row_"] [data-testid="stCaptionContainer"] p{margin:0}
[class*="st-key-filter_add_"] button,[class*="st-key-filter_remove_"] button{width:28px!important;min-width:28px!important;min-height:28px!important;height:28px!important;padding:0!important;font-size:15px!important}
[class*="st-key-filter_actions_"]{display:grid!important;grid-template-columns:28px 28px!important;min-width:62px;width:max-content!important;height:34px!important;min-height:34px!important;gap:6px!important;justify-content:start!important;align-items:center}
[class*="st-key-research_filter_formula_"] .stMarkdown :is([data-testid="stMarkdownContainer"],p){margin:0!important}
[data-studio-formula-box]{position:relative;width:var(--studio-formula-width,100%)!important;margin-left:var(--studio-formula-left,0%)}
[data-studio-formula-box][style*="--studio-formula-height"] iframe:not([data-formula-floating]){height:var(--studio-formula-height)!important}
[data-studio-formula-box] [data-formula-resize-edge]{position:absolute;z-index:2;touch-action:none}
[data-studio-formula-box] [data-formula-resize-edge]:hover,[data-studio-formula-box] [data-formula-resize-edge]:active{background:color-mix(in srgb,var(--studio-accent) 24%,transparent)}
[data-studio-formula-box] :is([data-formula-resize-edge="n"],[data-formula-resize-edge="s"]){left:16px;right:16px;height:6px;cursor:ns-resize}
[data-studio-formula-box] :is([data-formula-resize-edge="e"],[data-formula-resize-edge="w"]){top:16px;bottom:16px;width:6px;cursor:ew-resize}
[data-studio-formula-box] :is([data-formula-resize-edge="nw"],[data-formula-resize-edge="ne"],[data-formula-resize-edge="sw"],[data-formula-resize-edge="se"]){width:16px;height:16px}
[data-studio-formula-box] :is([data-formula-resize-edge="n"],[data-formula-resize-edge="nw"],[data-formula-resize-edge="ne"]){top:0}
[data-studio-formula-box] :is([data-formula-resize-edge="s"],[data-formula-resize-edge="sw"],[data-formula-resize-edge="se"]){bottom:0}
[data-studio-formula-box] :is([data-formula-resize-edge="w"],[data-formula-resize-edge="nw"],[data-formula-resize-edge="sw"]){left:0}
[data-studio-formula-box] :is([data-formula-resize-edge="e"],[data-formula-resize-edge="ne"],[data-formula-resize-edge="se"]){right:0}
[data-studio-formula-box] :is([data-formula-resize-edge="nw"],[data-formula-resize-edge="se"]){cursor:nwse-resize}
[data-studio-formula-box] :is([data-formula-resize-edge="ne"],[data-formula-resize-edge="sw"]){cursor:nesw-resize}
.st-key-chart_range_controls [role="radiogroup"]{min-height:40px;align-items:center;row-gap:0}
.st-key-chart_range_controls [role="radiogroup"] label{min-height:40px;margin-block:0!important;align-items:center}
.st-key-performance_exposure_controls [role="radiogroup"]{min-height:40px;align-items:center}
.st-key-chart_range_controls [data-testid="stRadio"]{margin:0!important}
.st-key-kbar_sma_controls .stMarkdown [data-testid="stMarkdownContainer"]{margin:0!important}
.st-key-kbar_sma_controls .stMarkdown p{margin-block:0}
.st-key-research_apply [data-testid="stFormSubmitButton"],.st-key-research_apply .stButton,[class*="st-key-filter_clear_"] .stButton{display:flex;justify-content:flex-end}
.st-key-research_apply button,[class*="st-key-filter_clear_"] button{width:75%!important;min-width:105px!important;max-width:180px!important;height:30px!important;min-height:30px!important;padding:0 8px!important;font-size:12px!important;white-space:nowrap}
.st-key-research_apply button{flex:0 0 auto;width:max-content!important;min-width:156px!important;max-width:none!important;padding:0 14px!important}
.st-key-research_apply button p{white-space:nowrap}
@container (max-width:500px){.st-key-editor_toolbar [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(2,max-content)!important}}
.st-key-workspace_left [data-testid="stElementContainer"],.st-key-workspace_right [data-testid="stElementContainer"]{width:100%!important;max-width:100%!important;min-width:0}
.st-key-workspace_left iframe[data-testid="stCustomComponentV1"]{width:100%!important;max-width:100%}
[data-testid="stPlotlyChart"]{max-width:100%!important}
[data-testid="stPlotlyChart"] .js-plotly-plot{width:100%!important;max-width:100%!important}
.st-key-backtest_progress [role="progressbar"]>div>div>div,[data-editor-progress] [role="progressbar"]>div>div>div{background-color:#35956b!important}
.st-key-backtest_progress{gap:3px!important}
body:has(.st-key-stop_backtest button) [data-strategy-editor-backdrop]{background:transparent!important;pointer-events:none}
body:has(.st-key-stop_backtest button) [data-testid="stElementContainer"][data-stale="true"]{opacity:1!important;pointer-events:auto!important}
:is(.st-key-backtest_progress_row,[data-editor-progress]){min-height:25px}
:is(.st-key-backtest_progress_row,[data-editor-progress]) [data-testid="stProgress"]{display:grid;grid-template-columns:minmax(0,max-content) minmax(48px,1fr);align-items:center;column-gap:12px;min-height:25px}
:is(.st-key-backtest_progress_row,[data-editor-progress]) [data-testid="stProgress"]:not(:has(p)){visibility:hidden}
:is(.st-key-backtest_progress_row,[data-editor-progress]) [data-testid="stProgress"]>:first-child:has(p){padding:0!important;margin:0!important;min-width:0}
.st-key-backtest_progress [data-testid="stProgress"] [data-testid="stMarkdownContainer"],[data-editor-progress] [data-testid="stMarkdownContainer"]{max-width:100%;min-width:0;overflow-x:auto;scrollbar-width:none}
.st-key-backtest_progress [data-testid="stProgress"] p,[data-editor-progress] [data-testid="stProgress"] p{white-space:nowrap!important;margin:0!important}
.st-key-backtest_progress [data-testid="stCaptionContainer"] p{font-size:11px;margin:0}
/* Toasts sit in the header row, just left of the appearance switch (10.8rem from the right edge at every UI scale), so they never cover the metrics or history. */
[data-testid="stToastContainer"]{top:.8rem!important;right:calc(10.8rem + 10px)!important;left:auto!important;padding:0!important;max-width:min(26rem,calc(100vw - 12rem))}
[data-testid="stToastContainer"]>*{margin-top:0!important}
[data-testid="stToast"]{width:auto!important;max-width:min(24rem,calc(100vw - 13rem))!important;min-height:0!important;padding:.3rem .55rem .3rem .8rem!important;align-items:center!important}
[data-testid="stToast"] p{font-size:13px!important;line-height:1.35!important;margin:0!important}
[data-testid="stToast"] [data-testid="stMarkdownContainer"]{margin-bottom:0!important}
[data-testid="stToast"] button{padding:0 2px!important;min-height:0!important}
[data-testid="stToast"]{background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border)}
[data-testid="stToast"] p{color:var(--studio-foreground)!important}
.studio-summary-preview{position:fixed;z-index:2147483644;width:min(380px,calc(100vw - 24px));max-height:calc(100dvh - 24px);overflow:auto;background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:9px;box-shadow:0 5px 22px #0003;padding:12px}
.studio-summary-preview header{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px;font-size:13px}
.studio-summary-preview table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
.studio-summary-preview td{padding:5px 7px;border-bottom:1px solid var(--studio-grid);text-align:center;vertical-align:middle}
.studio-summary-preview td:last-child{border-left:1px dashed var(--studio-grid)}
.studio-summary-preview button,.studio-summary-trigger{background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:5px;cursor:pointer}
.studio-summary-comparison{position:fixed;inset:0;z-index:2147483644;pointer-events:none}
.studio-summary-comparison .studio-summary-preview{position:fixed;width:min(380px,calc(100vw - 24px));max-width:380px;min-width:0;pointer-events:auto;padding:10px}
.studio-summary-comparison header{font-size:12px}
.studio-summary-comparison header button{flex-shrink:0}
.studio-summary-comparison td{padding:5px 4px;overflow-wrap:anywhere}
.studio-summary-trigger{position:absolute;right:5px;bottom:5px;font-size:11px;padding:1px 4px!important;min-height:18px!important;width:auto!important;opacity:0;z-index:2}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-card]{padding-right:10px!important}
:is(.st-key-history_records,.st-key-history_more_records) .stButton:hover button[data-history-card],:is(.st-key-history_records,.st-key-history_more_records) .stButton:focus-within button[data-history-card]{padding-right:66px!important}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-action{position:absolute;right:6px;top:50%;transform:translateY(-50%);width:24px!important;height:24px!important;min-height:24px!important;max-height:24px!important;padding:0!important;border:1px solid var(--studio-border);border-radius:5px;background:var(--studio-surface);color:var(--studio-muted);font:18px/1 var(--studio-ui-font);display:flex;align-items:center;justify-content:center;opacity:0;pointer-events:none;z-index:2;cursor:pointer}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-action{width:20.4px!important;height:20.4px!important;min-height:20.4px!important;max-height:20.4px!important;font-size:15.3px}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-action{color:var(--studio-foreground)!important;background:var(--studio-surface)!important}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-action svg{display:block!important;width:13.6px;height:13.6px;min-width:13.6px;flex-shrink:0;opacity:1!important;color:inherit!important}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-delete{right:58.8px}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-mark{right:32.4px}
:is(.st-key-history_records,.st-key-history_more_records) .stButton:hover button[data-history-card],:is(.st-key-history_records,.st-key-history_more_records) .stButton:focus-within button[data-history-card]{padding-right:86px!important}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-record="true"]{background:#d6a66d!important;color:#241b10!important;border-color:#b47e3c!important}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-record="true"] p{color:#241b10!important}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-card]:not([data-history-record="true"])[kind="primary"]{background:var(--studio-soft)!important;color:var(--studio-foreground)!important;border-color:var(--studio-foreground)!important}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-card]:not([data-history-record="true"])[kind="primary"] p{color:var(--studio-foreground)!important}
.studio-history-record[aria-pressed="true"] svg{fill:#d6a66d;color:#9d6c34}
:is(.st-key-history_records,.st-key-history_more_records) .stButton:hover .studio-history-action,:is(.st-key-history_records,.st-key-history_more_records) .stButton:focus-within .studio-history-action{opacity:1;pointer-events:auto}
.studio-history-action:hover{color:var(--studio-foreground);background:var(--studio-soft)}
:is(.st-key-history_records,.st-key-history_more_records) .studio-history-action:disabled{pointer-events:none;cursor:default}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-record="true"][kind="primary"]{box-shadow:inset 0 0 0 2px #5b3d1d}
:is(.st-key-history_records,.st-key-history_more_records) button[data-history-record="true"]~.studio-history-action{background:#d6a66d!important;color:#241b10!important;border-color:#9d6c34}
.studio-history-mark[aria-pressed="true"]{color:#d6a66d!important;border-color:#b47e3c!important}
.st-key-backtest_progress_row [data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:minmax(0,1fr) 20.4px!important;gap:8px!important;width:100%!important;align-items:center}
.st-key-backtest_progress_row [data-testid="stColumn"]{min-width:0!important;width:100%!important}
.st-key-backtest_progress_row [data-testid="stProgress"]{width:100%!important;max-width:100%!important}
.st-key-backtest_progress_row [data-testid="stProgress"]{padding-right:4px;box-sizing:border-box}
.st-key-stop_backtest button{width:20.4px!important;height:20.4px!important;min-height:20.4px!important;padding:0!important;border-radius:5px!important;display:flex;align-items:center;justify-content:center}
.st-key-stop_backtest button p{font-size:12px!important;line-height:1!important}
[data-editor-progress]{display:grid;grid-template-columns:minmax(0,1fr) 20.4px;align-items:center;gap:8px;width:100%;min-width:0;margin-top:8px}
[data-editor-progress]>[data-testid="stProgress"]{grid-column:1;grid-row:1;min-width:0;width:100%!important;max-width:100%!important}
[data-editor-stop]{grid-column:2;grid-row:1}
.studio-stop-backtest{flex:0 0 20.4px;width:20.4px;height:20.4px;padding:0;border:1px solid var(--studio-border);border-radius:5px;background:var(--studio-surface);color:var(--studio-foreground);font:12px/1 var(--studio-ui-font);cursor:pointer}
.st-key-history_records .stButton:hover .studio-summary-trigger,.studio-summary-trigger:focus-visible{opacity:1}
[data-testid="stAlert"] {background:var(--studio-tint);color:var(--studio-foreground);border-color:var(--studio-border)}
[data-testid="stAlert"] p {color:var(--studio-foreground)}
@media(max-width:760px) {.block-container,[data-testid="stMainBlockContainer"]{padding:1rem}.studio-heading h1{font-size:25px}[data-testid="stMetricValue"]{font-size:25px}.st-key-appearance [data-baseweb="radio"]{padding:5px 8px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
/* Shared compact header: navigation, metrics and history stay above all topics. */
[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
[data-testid="stMainBlockContainer"],.block-container{padding-top:0!important;padding-bottom:0!important}
.st-key-global_header{padding:8px 12px 10px;background:var(--studio-surface);border-bottom:1px solid color-mix(in srgb,var(--studio-border) 40%,transparent);gap:4px}
.st-key-layout_shell{height:0!important;min-height:0!important;line-height:0!important;padding:0!important;margin:0!important}
.st-key-splitter_workspace,.st-key-splitter_statistics,.st-key-splitter_trades{height:0!important;min-height:0!important;line-height:0!important;padding:0!important;margin:0!important}
[data-testid="stElementContainer"]:has(style),[data-testid="stElementContainer"]:has([data-studio-appearance]){display:none}
.st-key-global_header [data-testid="stVerticalBlock"]{gap:4px}
.st-key-global_header [data-testid="stColumn"]{width:100%!important;min-width:0!important}
.st-key-topbar [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:max-content minmax(0,1fr) 112.5px 30px;gap:6px!important;align-items:center}
.st-key-topbar .st-key-appearance_control [data-baseweb="select"]>div{height:var(--studio-field-height);border-radius:5.25px!important}
.st-key-topbar .st-key-appearance_control [data-baseweb="select"] svg{width:15px;height:15px}
.st-key-topbar .st-key-open_settings_dialog button{width:100%!important;height:30px!important;min-height:30px!important;padding:0!important;font-size:15px;border-radius:5.25px!important}
.st-key-topbar .st-key-open_settings_dialog button p{font-size:15px!important;line-height:1}
.studio-brand-inline{display:flex;align-items:center;gap:12px;white-space:nowrap;font-size:14px;font-weight:500;min-height:36px}
.st-key-topbar [data-testid="stMarkdownContainer"]:has(.studio-brand-inline){margin:0!important}
.studio-brand-inline span{font-size:12px;font-weight:400;color:var(--studio-muted);overflow:hidden;text-overflow:ellipsis;max-width:160px}
.st-key-top_navigation [role="radiogroup"]{gap:4px;flex-wrap:wrap;flex-direction:row}
.st-key-top_navigation label[data-baseweb="radio"]{margin:0!important;padding:8px 10px;border-radius:6px;width:auto!important}
.st-key-top_navigation label[data-baseweb="radio"]>div:first-child{display:none}
.st-key-top_navigation label[data-baseweb="radio"] p{font-size:13px;white-space:nowrap}
.st-key-top_navigation label[data-baseweb="radio"]:has(input:checked){background:var(--studio-tint)}
.st-key-top_navigation label[data-baseweb="radio"]:has(input:checked) p{color:var(--studio-accent)}
.st-key-workspace_right [data-testid="stElementContainer"]:has(.studio-analysis-jumps){position:sticky;top:0;z-index:9;background:var(--studio-background)}
.studio-validation-window-actions{display:flex;justify-content:flex-end;align-items:center}
.studio-validation-window-actions button{display:grid;place-items:center;width:29px;height:29px;padding:0;border:1px solid var(--studio-border);border-radius:var(--studio-button-radius);background:var(--studio-surface);color:var(--studio-foreground);font:16px/1 var(--studio-ui-font);cursor:pointer}
.studio-validation-window-actions button:is(:hover,:focus-visible){background:var(--studio-tint);color:var(--studio-accent)}
:not([data-validation-window]) .studio-validation-window-actions [data-validation-close],[data-validation-window] .studio-validation-window-actions [data-validation-expand]{display:none}
.studio-validation-window-backdrop{position:fixed;inset:0;z-index:910;background:#0007}
/* Drill drawer: trades for one condition or period, beside the workspace. */
.studio-drill-drawer-backdrop{position:fixed;inset:0;z-index:904;background:#0006}
:root .stApp .st-key-drill_drawer{position:fixed!important;top:0;right:0;bottom:0;z-index:905;width:min(640px,100vw)!important;max-width:100vw;box-sizing:border-box;padding:16px 18px 0!important;gap:10px!important;background:var(--studio-surface)!important;border-left:1px solid var(--studio-border);box-shadow:-24px 0 48px #0007;overflow-y:auto;overscroll-behavior:contain;animation:studio-drawer-in .18s ease-out}
@keyframes studio-drawer-in{from{translate:28px 0;opacity:.3}}
.st-key-drill_drawer_header [data-testid="stHorizontalBlock"]{align-items:flex-start}
.st-key-drill_drawer_header [data-testid="stColumn"]:last-child{display:flex;justify-content:flex-end}
.st-key-drill_drawer_close button{width:30px;min-height:28px!important;height:28px;padding:0!important}
.studio-drawer-crumbs{font-size:11px;color:var(--studio-muted)}
.studio-drawer-title{margin:2px 0 6px;font:650 18px var(--studio-mono-font,var(--studio-ui-font));color:var(--studio-foreground);word-break:break-all}
.studio-drawer-chips{display:flex;flex-wrap:wrap;gap:6px}
.studio-drawer-chips span{padding:2px 9px;border:1px solid var(--studio-grid);border-radius:999px;font-size:11px;color:var(--studio-muted);background:var(--studio-soft)}
.studio-drawer-chips span:first-child{color:var(--studio-accent);background:var(--studio-tint);border-color:transparent}
.studio-drawer-metrics{display:flex;flex-wrap:wrap;gap:6px 18px;padding:8px 12px;border:1px solid var(--studio-grid);border-radius:var(--studio-radius);background:var(--studio-soft);font-variant-numeric:tabular-nums}
.studio-drawer-metrics span{display:inline-flex;align-items:baseline;gap:6px;white-space:nowrap}
.studio-drawer-metrics small{font-size:11px;color:var(--studio-muted)}
.studio-drawer-metrics b{font-size:15px;font-weight:650}
:root .stApp .st-key-drill_drawer_footer{position:sticky;bottom:0;z-index:4;margin-top:auto;padding:10px 0 14px;background:var(--studio-surface);border-top:1px solid var(--studio-grid)}
/* Strategy editor window: the editor card itself is lifted above a frame that owns the header. */
.st-key-workspace_strategy_card{position:relative}
.st-key-workspace_strategy_card>[data-testid="stElementContainer"]:has(.studio-strategy-window-open){position:absolute;top:2px;right:0;width:auto!important;z-index:3}
.studio-strategy-window-open{display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 10px;border:1px solid var(--studio-border);border-radius:var(--studio-button-radius);background:var(--studio-surface);color:var(--studio-foreground);font:12px var(--studio-ui-font);cursor:pointer;white-space:nowrap}
.studio-strategy-window-open:is(:hover,:focus-visible){background:var(--studio-tint);color:var(--studio-accent);border-color:var(--studio-accent)}
.studio-strategy-window-open kbd{font:10.5px var(--studio-mono-font,monospace);color:var(--studio-muted);border:1px solid var(--studio-grid);border-radius:4px;padding:0 4px}
[data-strategy-window] .studio-strategy-window-open{display:none}
.studio-strategy-window-backdrop{position:fixed;inset:0;z-index:918;background:#000a}
.studio-strategy-window{position:fixed;z-index:919;left:max(12px,3vw);top:max(12px,3dvh);width:min(94vw,calc(100vw - 24px));height:min(94dvh,calc(100dvh - 24px));display:flex;flex-direction:column;box-sizing:border-box;background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:var(--studio-radius);box-shadow:0 24px 64px #000a;overflow:hidden;font-family:var(--studio-ui-font)}
.studio-strategy-window[data-maximized="true"]{left:6px;top:6px;width:calc(100vw - 12px);height:calc(100dvh - 12px)}
.studio-strategy-window-header{display:flex;align-items:center;gap:12px;padding:8px 12px 8px 16px;border-bottom:1px solid var(--studio-grid);cursor:move;user-select:none}
.studio-strategy-window-title{font-size:15px;font-weight:650}
.studio-strategy-window-actions{margin-left:auto;display:flex;gap:6px}
.studio-strategy-window-actions button{height:28px;min-width:30px;padding:0 9px;border:1px solid var(--studio-border);border-radius:var(--studio-button-radius);background:var(--studio-surface);color:var(--studio-foreground);font:12px var(--studio-ui-font);cursor:pointer}
.studio-strategy-window-actions button:is(:hover,:focus-visible),.studio-strategy-window-actions button[aria-pressed="true"]{background:var(--studio-tint);color:var(--studio-accent)}
.studio-strategy-window-strip{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;padding:7px 16px;border-bottom:1px solid var(--studio-grid);background:var(--studio-soft)}
.studio-strategy-window-metrics{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 18px;font-variant-numeric:tabular-nums}
.studio-strategy-window-caption{font-size:11px;color:var(--studio-muted);flex-basis:100%}
.studio-strategy-window-metric{display:inline-flex;align-items:baseline;gap:6px;white-space:nowrap}
.studio-strategy-window-metric-label{font-size:11px;color:var(--studio-muted)}
.studio-strategy-window-metric b{font-size:17px;font-weight:650}
.studio-strategy-window-delta{font-size:12px}
.studio-strategy-window-progress{flex:1 1 260px;display:flex;align-items:center;gap:8px;min-width:200px}
.studio-strategy-window-progress-label{font-size:11px;color:var(--studio-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:60%}
.studio-strategy-window-track{flex:1;height:4px;border-radius:4px;background:var(--studio-grid);overflow:hidden}
.studio-strategy-window-track>span{display:block;height:100%;background:#35956b;transition:width .2s}
.studio-strategy-window-progress .studio-stop-backtest{width:24px;height:22px;padding:0;border:1px solid var(--studio-border);border-radius:var(--studio-button-radius);background:var(--studio-surface);color:var(--studio-foreground);font-size:10px;cursor:pointer}
.studio-strategy-window-body{flex:1;min-height:0;display:flex}
.studio-strategy-window-slot{flex:1;min-width:0}
.studio-strategy-window-side{display:none;flex:0 0 min(340px,34%);box-sizing:border-box;overflow:auto;padding:12px 14px;border-left:1px solid var(--studio-grid);background:var(--studio-soft);font-size:12px}
.studio-strategy-window[data-side="true"] .studio-strategy-window-side{display:block}
.studio-strategy-window-side h4{margin:4px 0 8px;font-size:12px;font-weight:650}
.studio-strategy-window-diff{max-height:52%;overflow:auto;margin-bottom:14px;padding:6px 8px;border:1px solid var(--studio-grid);border-radius:var(--studio-radius);background:var(--studio-surface);font:11px/1.6 var(--studio-mono-font,monospace);white-space:pre}
.studio-strategy-window-diff p{margin:0;font-family:var(--studio-ui-font);color:var(--studio-muted);white-space:normal}
.studio-strategy-window-diff [data-kind="same"]{color:var(--studio-muted)}
.studio-strategy-window-diff [data-kind="add"]{color:var(--studio-down);background:color-mix(in srgb,var(--studio-down) 10%,transparent)}
.studio-strategy-window-diff [data-kind="remove"]{color:var(--studio-up);background:color-mix(in srgb,var(--studio-up) 10%,transparent)}
.studio-strategy-window-queue{list-style:none;margin:0 0 14px;padding:0;display:flex;flex-direction:column;gap:6px}
.studio-strategy-window-queue li{display:flex;justify-content:space-between;gap:10px;padding:7px 10px;border:1px solid var(--studio-grid);border-radius:var(--studio-radius);background:var(--studio-surface)}
.studio-strategy-window-queue span{color:var(--studio-muted);text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.studio-strategy-window-note{margin:0;color:var(--studio-muted);line-height:1.6}
.st-key-workspace_strategy_card[data-strategy-window]{position:fixed!important;z-index:920;left:var(--sw-left)!important;top:var(--sw-top)!important;width:var(--sw-width)!important;height:var(--sw-height)!important;max-width:none!important;box-sizing:border-box;overflow:auto;overscroll-behavior:contain;padding:8px 14px 10px!important;margin:0!important;background:var(--studio-surface)}
[data-strategy-window]>[data-testid="stElementContainer"]:has([data-testid="stHeading"]){display:none!important}
[data-strategy-window-active] [data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-workspace_strategy_card){min-height:120px}
.st-key-parameter_validation_content[data-validation-window]{position:fixed;z-index:911;left:max(12px,7vw);top:max(12px,6dvh);width:min(86vw,calc(100vw - 24px));height:min(88dvh,calc(100dvh - 24px));max-width:calc(100vw - 24px);max-height:calc(100dvh - 24px);display:flex;align-items:stretch;overflow:auto;overscroll-behavior:contain;scrollbar-gutter:stable;box-sizing:border-box;padding:0 16px 16px;background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:var(--studio-radius);box-shadow:0 12px 36px #0006}
[data-validation-window] .st-key-parameter_validation_title{position:sticky;top:0;z-index:8;padding:10px 0;background:var(--studio-surface);border-bottom:1px solid var(--studio-grid)}
[data-resizable-layout="workspace"]>[data-testid="stColumn"]:has(.st-key-workspace_right){scroll-padding-top:44px}
.studio-analysis-jumps{display:flex;gap:7px;flex-wrap:wrap;padding:4px 0 7px}
.studio-analysis-jumps button{padding:4px 9px;border:1px solid var(--studio-border);border-radius:var(--studio-button-radius);color:var(--studio-foreground);background:var(--studio-surface);cursor:pointer;font:inherit;font-size:12px}
.studio-analysis-jumps button:hover,.studio-analysis-jumps button:focus-visible{color:var(--studio-accent);background:var(--studio-soft)}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]){position:relative;box-sizing:border-box;width:100%;min-height:32px;padding:0 30px;justify-content:center;gap:0}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"])>[data-testid="stElementContainer"]:has(h5){flex:none}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"],.st-key-statistics_period_heading,.st-key-statistics_reasons_heading) .stMarkdown [data-testid="stMarkdownContainer"]:has(:is(h3,h5)){margin:0!important}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stMarkdown>div:has(>label):has(h5){display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:6px}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stMarkdown>div:has(>label):has(h5)>[data-testid="stMarkdownContainer"]{grid-column:2}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stMarkdown>div:has(h5)>label{grid-column:3;justify-self:start;margin:0}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) [data-testid="stMarkdownContainer"] h5{margin:0;padding:0;text-align:center;font:600 16px/1.3 var(--studio-ui-font);overflow-wrap:anywhere}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) > [data-testid="stElementContainer"]:has(.stButton){position:absolute;inset:0;width:100%!important;z-index:1}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) :is(.stButton,button){width:100%;height:100%}
:root .stApp :is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stButton button{border:0!important;background:transparent!important;min-height:0;padding:0;position:relative}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stButton button:hover{box-shadow:inset 0 0 0 1px var(--studio-border)}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stButton button [data-testid="stMarkdownContainer"]{opacity:0}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stButton button::after{content:"";position:absolute;right:8px;top:50%;width:9px;height:6px;background:var(--studio-foreground);clip-path:polygon(0 0,50% 65%,100% 0,100% 35%,50% 100%,0 35%);transform:translateY(-50%);pointer-events:none}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) .stButton button[aria-expanded="true"]::after{transform:translateY(-50%) scaleY(-1)}
:is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) [data-testid="stTooltipHoverTarget"]{position:relative;z-index:2}
.st-key-return_to_trade_condition .stButton{display:flex;justify-content:flex-end}
:is(.st-key-statistics_period_heading,.st-key-statistics_reasons_heading){display:flex;flex-flow:row wrap;align-items:center;gap:6px 9px;padding-bottom:5pt}
:is(.st-key-statistics_period_heading,.st-key-statistics_reasons_heading)>[data-testid="stElementContainer"]{display:flex;align-items:center;width:auto!important;flex:0 1 auto}
:is(.st-key-statistics_period_heading,.st-key-statistics_reasons_heading) .stMarkdown>div:has(>label):has(h3){display:flex;align-items:center}
:is(.st-key-statistics_period_heading,.st-key-statistics_reasons_heading) .stMarkdown>div:has(h3)>label{display:flex;align-items:center;align-self:center}
:is(.st-key-statistics_period_heading,.st-key-statistics_reasons_heading) :is(h3,[data-testid="stCaptionContainer"] p){margin:0!important;padding-block:0!important}
.st-key-statistics_reasons_heading [data-testid="stCaptionContainer"],.st-key-statistics_period_heading [data-testid="stCaptionContainer"]{margin:0!important;padding:0!important}
.st-key-reason_controls>[data-testid="stHorizontalBlock"]{display:flex!important;flex-wrap:wrap;gap:8px 14px!important;align-items:center}
.st-key-reason_controls>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:auto!important;min-width:0!important;flex:0 1 auto}
.st-key-reason_controls>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:has(.st-key-reason_guidance){flex:1 1 220px;margin-left:auto}
.st-key-reason_guidance{text-align:right}
.st-key-reason_guidance :is([data-testid="stCaptionContainer"],p){margin:0!important;padding:0!important}
.st-key-reason_controls [role="radiogroup"]{flex-wrap:wrap;gap:4px 12px;align-items:center}
.st-key-reason_controls :is([role="radiogroup"],.stToggle) label{margin:0!important}
.st-key-reason_controls [role="radiogroup"] label{align-items:center}
.st-key-reason_show_exit [data-testid="stCheckbox"]{margin:0!important}
.st-key-reason_show_exit label[data-baseweb="checkbox"]{white-space:nowrap;align-items:center}
.st-key-reason_show_exit [data-testid="stWidgetLabel"] p{font-size:0!important}
.st-key-reason_show_exit [data-testid="stWidgetLabel"] p::after{content:"進場";font-size:13px;color:var(--studio-foreground)}
.st-key-reason_show_exit label:has(input:checked) [data-testid="stWidgetLabel"] p::after{content:"出場"}
.st-key-source_settings [data-testid="stPopover"] button[data-testid="stPopoverButton"]{padding:0!important;min-height:36px;font-size:20px;background:var(--studio-surface)!important;border:1px solid var(--studio-border)!important;color:var(--studio-foreground)!important}
.st-key-source_settings [data-testid="stPopover"] button[data-testid="stPopoverButton"] svg{display:none}
[data-testid="stPopoverBody"]{background:var(--studio-surface);color:var(--studio-foreground);min-width:min(340px,calc(100vw - 32px));max-height:calc(100dvh - 80px);overflow-y:auto}
[data-testid="stPopoverBody"]>div,[data-testid="stPopoverBody"] [data-testid="stVerticalBlockBorderWrapper"],[data-testid="stPopoverBody"] [data-testid="stVerticalBlock"]{background:var(--studio-surface)!important;color:var(--studio-foreground)!important}
[data-testid="stPopoverBody"] h3{font-size:18px}
.st-key-research_weights_heading{display:grid!important;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px!important}
.st-key-research_weights_heading .stMarkdown p{margin:0}
.st-key-overview_score_heading{display:grid!important;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px!important}
.st-key-overview_score_heading .stMarkdown p{margin:0}
[data-testid="stPopoverBody"]:has([class*="_weights_panel"]){width:min(350px,calc(100dvw - 28px))!important;min-width:0!important;max-width:min(350px,calc(100dvw - 28px))!important;max-height:min(640px,calc(100dvh - 44px));padding:12px 14px!important}
[class*="_weights_panel"]{gap:7px!important}
[class*="_weight_actions"]>[data-testid="stHorizontalBlock"]{justify-content:flex-end!important;flex-wrap:nowrap!important;gap:8px!important;margin-top:4px}
[class*="_weight_actions"] [data-testid="stColumn"]{flex:0 0 auto!important;width:auto!important;min-width:0!important}
[class*="_weight_help"] [data-testid="stMarkdownContainer"]{margin-block-end:0!important}
[class*="_weight_help"] p{font-size:12px;line-height:1.45;white-space:normal;margin:0}
[class*="_weight_help"] p+p{margin-top:3px}

[class*="st-key-slider_controls_"]>[data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:18px minmax(0,1fr) 18px minmax(42px,64px);gap:5px!important;align-items:center}
.st-key-research_distribution_sliders{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));align-items:end}
[class*="st-key-slider_controls_"] [data-testid="stColumn"]{width:100%!important;min-width:0!important}
:is([class*="st-key-slider_controls_"],[class*="_weight_row_"]) :is([data-testid="stSliderTickBar"],[data-testid="stSliderThumbValue"],.stNumberInput button){display:none!important}
:is([class*="st-key-slider_controls_"],[class*="_weight_row_"]) [data-baseweb="slider"]>div:first-child{transform:translateY(-9.4px)}
:root :is([class*="st-key-slider_controls_"],[class*="_weight_row_"]) .stButton button{width:18px!important;min-width:18px!important;height:28px!important;min-height:28px!important;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important;display:flex;align-items:center;justify-content:center}
:is([class*="st-key-slider_controls_"],[class*="_weight_row_"]) .stButton button p{font-size:16px!important;line-height:1;margin:0}
:is([class*="st-key-slider_controls_"],[class*="_weight_row_"]) :is(.stNumberInput,.stTextInput) input{padding-inline:5px!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(> :is(.st-key-research_preparation,.st-key-research_tool_settings,.st-key-research_actions,.st-key-research_result_card,.st-key-research_tool_score,.st-key-workspace_strategy_card,.st-key-statistics_left,.st-key-statistics_right,.st-key-performance_section,.st-key-trade_details_card,.st-key-trade_kbar_card,.st-key-kbar_figure,[class*="st-key-kbar_indicator_"])){border:1px solid var(--studio-border)!important}
[class*="_weight_row_"]>[data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:minmax(54px,.95fr) 18px minmax(38px,1.6fr) 18px 58px;gap:5px!important;align-items:center}
[class*="_weight_row_"] [data-testid="stColumn"]{width:100%!important;min-width:0!important;flex:none!important}
[class*="_weight_row_"] .stMarkdown p{margin:0;font-size:12px;white-space:nowrap}
[class*="st-key-score_weight_row_"] .stMarkdown p{white-space:normal;line-height:1.25}
[class*="_weight_row_"] [data-testid="stSliderTickBar"],[class*="_weight_row_"] [data-testid="stSliderThumbValue"],[class*="_weight_row_"] .stNumberInput button{display:none!important}
[class*="_weight_row_"] .stNumberInput div:has(>svg[aria-label="Clear value"]){display:none!important}
[class*="_weight_row_"] [data-baseweb="slider"]>div:first-child{transform:translateY(-9.4px)}
:root [class*="_weight_row_"] .stButton button{width:18px!important;min-width:18px!important;height:28px!important;min-height:28px!important;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important;display:flex;align-items:center;justify-content:center}
[class*="_weight_row_"] .stButton button p{font-size:16px!important;line-height:1;margin:0}
[class*="_weight_row_"] .stNumberInput :is([data-baseweb="input"],[data-baseweb="base-input"]){border:0!important;box-shadow:none!important;min-height:28px!important}
[class*="_weight_row_"] .stNumberInput [data-testid="stNumberInputContainer"]:focus-within{border-color:var(--studio-accent)!important}
[class*="_weight_row_"] .stNumberInput input{padding:4px 5px!important}
.st-key-settings_footer{position:sticky;bottom:0;z-index:4;background:var(--studio-surface);padding:8px 0 0;margin-top:4px;border-top:1px solid var(--studio-grid)}
.st-key-global_summary [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0!important}
@media(min-width:2100px){.st-key-global_summary [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(8,minmax(0,1fr))}}
.st-key-history_heading>[data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:max-content minmax(0,1fr) 34px 106px;gap:8px!important;column-gap:10pt!important;align-items:center}
.st-key-history_heading{padding-bottom:0;min-width:0}.st-key-history_heading>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:100%!important;min-width:0!important}
.st-key-history_heading>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:first-child [data-testid="stElementContainer"]{min-height:26px!important;margin:0!important;display:flex;align-items:center}
.st-key-history_mode label[data-baseweb="checkbox"]{align-items:center;min-height:30px}
.st-key-history_mode [data-testid="stWidgetLabel"] p{font-size:0!important;line-height:16px!important;min-width:31px}
.st-key-history_mode [data-testid="stWidgetLabel"] p::after{content:"short";font-size:12px;line-height:16px;color:var(--studio-foreground)}
.st-key-history_mode label[data-baseweb="checkbox"]:has(input:checked) [data-testid="stWidgetLabel"] p::after{content:"long"}
.st-key-global_history{display:grid;grid-template-columns:minmax(0,1fr);gap:8px!important;border-top:1px solid color-mix(in srgb,var(--studio-border) 30%,transparent);padding-top:5px;min-height:0}
.st-key-global_history>[data-testid="stElementContainer"]{min-height:26px;position:relative;z-index:1;background:var(--studio-surface)}
.st-key-global_history>[data-testid="stVerticalBlockBorderWrapper"]{min-height:0;flex-shrink:0}
.st-key-history_records{box-sizing:border-box;padding:2px;gap:0!important;overflow-x:auto;overflow-y:hidden;position:relative;isolation:isolate;min-width:0;scrollbar-width:thin}
.st-key-history_records>[data-testid="stHorizontalBlock"]{min-height:36px;flex-shrink:0}
.st-key-global_summary{border:1px solid color-mix(in srgb,var(--studio-border) 35%,transparent);background:color-mix(in srgb,var(--studio-surface) 85%,var(--studio-soft));border-radius:8px;padding:10px 12px;margin-top:10px;position:relative;isolation:isolate;flex-shrink:0}
:root .stApp .st-key-global_result_bar{display:flex;flex-direction:row;flex-wrap:wrap;align-items:center;gap:6px 14px!important}
:root .stApp .st-key-global_result_bar>*{min-width:0}
:root .stApp .st-key-global_result_bar>:has(.st-key-global_history){flex:0 1 540px;min-width:320px}
:root .stApp .st-key-global_result_bar>:has(.st-key-global_summary){flex:1 1 640px;min-width:0}
:root .stApp .st-key-global_result_bar :is(.st-key-global_history,.st-key-global_summary){margin-top:0!important;padding-top:0!important;border-top:0!important}
:root .stApp .st-key-global_result_bar .st-key-history_records{overflow:visible}
:root .stApp .st-key-global_result_bar>:has(.st-key-global_history){flex:0 1 470px;min-width:300px}
:root .stApp .st-key-global_result_bar .st-key-history_heading>[data-testid="stHorizontalBlock"]{grid-template-columns:0 minmax(0,1fr) 34px 96px;column-gap:8px!important}
:root .stApp .st-key-global_result_bar .studio-history-title{position:absolute!important;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
:root .stApp .st-key-global_header .st-key-global_result_bar [data-testid="stMetric"]{display:grid!important;grid-template-columns:max-content minmax(0,1fr);align-items:baseline;row-gap:0!important;column-gap:6px!important}
:root .stApp .st-key-global_header .st-key-global_result_bar [data-testid="stMetricLabel"]{grid-column:1/-1}
:root .stApp .st-key-global_header .st-key-global_result_bar [data-testid="stMetricDelta"]{font-size:11px!important;overflow:hidden;white-space:nowrap}
:root .stApp .st-key-global_result_bar .st-key-history_heading{margin-left:-8px}
:root .stApp .st-key-global_header .st-key-global_result_bar [data-testid="stMetricLabel"] p{font-size:11px!important;line-height:14px!important}
:root .stApp .st-key-global_header .st-key-global_result_bar [data-testid="stMetricValue"]{font-size:18px!important;line-height:22px!important}
:root .stApp .st-key-global_result_bar [class*="st-key-metric_"],:root .stApp .st-key-global_result_bar [class*="st-key-preview_metric_"]{padding:4px 10px 4px 12px!important}
.st-key-global_header [class*="st-key-metric_"]{padding:0 12px!important;background:transparent;border:0;border-right:1px solid var(--studio-border);border-radius:0}
.st-key-global_header [data-testid="stColumn"]:first-child [class*="st-key-metric_"]{padding-left:0!important}
.st-key-global_header [data-testid="stColumn"]:last-child [class*="st-key-metric_"]{border-right:0}
.st-key-global_header [data-testid="stMetric"]{display:flex;align-items:center;justify-content:center;gap:8px;flex-wrap:wrap;min-height:30px}
.st-key-global_header [data-testid="stMetricLabel"]{width:auto;min-height:0}
.st-key-global_header [data-testid="stMetricLabel"] p{font-size:12px;white-space:nowrap}
.st-key-global_header [data-testid="stMetricValue"]{font-size:20px;font-weight:500;letter-spacing:-.3px}
.st-key-global_header [data-testid="stMetricDelta"]{display:inline-flex;align-items:baseline;gap:0;width:auto;min-height:0;margin:0;font-size:17px!important;line-height:1.2;white-space:nowrap}
.st-key-global_header [data-testid="stMetricDelta"] *{font-size:inherit!important;line-height:inherit}
.st-key-global_header [data-testid="stMetricDelta"] svg{display:none!important}
.studio-history-title{font-size:18px!important;font-weight:500!important;line-height:1.3!important;padding:0!important;margin:0!important}
.studio-history-title{white-space:nowrap}
.st-key-history_heading .stMarkdown:has(.studio-history-title){min-height:26px;height:auto!important;margin:0!important;display:flex;align-items:center;flex-shrink:0}
.st-key-history_heading [data-testid="stMarkdownContainer"]:has(.studio-history-title){margin:0!important}
.st-key-history_more [data-testid="stPopoverButton"]{height:36px;min-height:36px;padding:0!important;display:flex;align-items:center;justify-content:center;line-height:1}
.st-key-history_more [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"],.st-key-history_more [data-testid="stPopoverButton"] svg:not(.studio-history-chevron){display:none}
.st-key-history_more [data-testid="stPopoverButton"]{position:relative}
.st-key-history_more [data-testid="stPopoverButton"] svg.studio-history-chevron{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);display:block!important;width:16px;height:16px;flex:none;color:var(--studio-foreground);stroke:currentColor;fill:none}
[data-testid="stPopoverBody"]:has(.st-key-history_more_records){width:min(560px,calc(100vw - 24px))!important;max-width:calc(100vw - 24px)!important;min-width:0!important}
.st-key-history_more_records{min-width:0;gap:8px!important}
.st-key-history_more_list{max-height:min(55dvh,520px);overflow-y:auto;overflow-x:hidden;padding:2px;gap:6px!important;overscroll-behavior:contain}
.st-key-history_more_records .st-key-history_clear_footer{border-top:1px solid var(--studio-grid);padding-top:8px}
.st-key-history_more_records .st-key-history_clear_footer .stButton button{width:auto!important;height:26px!important;min-height:26px!important;padding:2px 9px!important}
@media(max-width:900px){
 .st-key-history_heading>[data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr) 34px 106px}
 .st-key-history_heading>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(1){grid-column:1;grid-row:1}
 .st-key-history_heading>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(2){grid-column:1/-1;grid-row:2}
 .st-key-history_heading>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3){grid-column:2;grid-row:1}
 .st-key-history_heading>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(4){grid-column:3;grid-row:1}
}
.st-key-history_records>[data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:repeat(5,minmax(160px,1fr));gap:6px!important}
:is(.st-key-history_records,.st-key-history_more_list) .stButton button:not(.studio-history-action){min-height:36px!important;height:36px;max-height:36px!important;padding:8px 10px!important;border-radius:var(--studio-button-radius)}
:is(.st-key-history_records,.st-key-history_more_list) .stButton button:not(.studio-history-action) [data-testid="stMarkdownContainer"]{display:flex;flex-direction:column;align-items:center;gap:0;width:100%}
:is(.st-key-history_records,.st-key-history_more_list) .stButton button:not(.studio-history-action) p{font-size:12px!important;line-height:18px!important;margin:0!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}
.st-key-global_history .studio-summary-trigger{min-height:18px!important;max-height:22px!important;width:auto!important;padding:1px 4px!important;display:block!important}
[data-testid="stPopoverButton"]{background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border)!important;border-radius:7px}
@media(max-width:1000px){
 .st-key-global_summary [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(3,minmax(0,1fr))}
 .st-key-topbar [data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr) 101.25px 30px}
 .st-key-topbar [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(2){grid-column:1/-1;grid-row:2}
 .st-key-topbar [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3){grid-column:2;grid-row:1}
 .st-key-topbar [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(4){grid-column:3;grid-row:1}
}
@media(max-width:600px){
 .st-key-global_header{padding:6px}
 .studio-brand-inline{font-size:12px;gap:5px}.studio-brand-inline span{font-size:11px;max-width:75px}
 .st-key-topbar [data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr) 82.5px 25.5px;gap:4px!important}
 .st-key-top_navigation label[data-baseweb="radio"]{padding:6px!important}
 .st-key-top_navigation label[data-baseweb="radio"] p{font-size:12px}
 .st-key-global_summary [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(2,minmax(0,1fr))}
 .st-key-global_header [data-testid="stMetric"]{gap:4px}.st-key-global_header [data-testid="stMetricValue"]{font-size:18px}
 .st-key-global_history [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"]:nth-child(5)){grid-template-columns:repeat(2,minmax(0,1fr))}
}
</style>"""


LAYOUT_TYPOGRAPHY = """<style>
:root{--studio-code-font:"Cascadia Code",Consolas,monospace;--studio-field-height:40px}
:root :is(.stApp,[role="dialog"],[data-testid="stPopoverBody"]) :is(h1,h2,h3,h4,h5,h6,p,label,input,button,select,summary,[data-baseweb="select"]>div,[role="option"]){font-family:var(--studio-ui-font)}
:root :is(.stApp,[role="dialog"],[data-testid="stPopoverBody"]) :is([data-testid="stMarkdownContainer"] p,[data-testid="stWidgetLabel"] p,.stButton button p,.stDownloadButton button p){font-size:12px;line-height:1.5}
:root :is(.stApp,[role="dialog"],[data-testid="stPopoverBody"]) :is([data-testid="stWidgetLabel"] p,[data-testid="stCaptionContainer"] p){font-size:11px}
:root :is(.stApp,[role="dialog"],[data-testid="stPopoverBody"]) [data-testid="stCaptionContainer"] p{margin-block:0}
:root :is(.stApp,[role="dialog"]) [data-testid="stHeading"] h2{font-size:21px;line-height:1.25}
:root :is(.stApp,[role="dialog"]) [data-testid="stHeading"] h3{font-size:16px;line-height:1.3}
/* Match the selected value in the research population field, 12px in a 40px control. */
.st-key-topbar .st-key-appearance_control{--studio-field-height:30px}
[class*="st-key-filter_row_"]{--studio-field-height:34px}
:is([data-baseweb="select"]>div,[data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],:is(.stDateInput,.stTimeInput) [data-baseweb="input"]){min-height:var(--studio-field-height)}
:is(.stTextInput,.stNumberInput,.stDateInput,.stTimeInput) input:not([aria-hidden="true"]),
[data-baseweb="select"]>div>div:first-child,
[data-baseweb="select"] :is(div[value],[role="combobox"],[data-baseweb="tag"] span),
:is(.stDateInput,.stTimeInput) [data-baseweb="input"] div[value]{font-size:calc(var(--studio-field-height) * .3)!important;line-height:1.4!important}
[data-baseweb="menu"] [role="option"],.stTextArea textarea{font-size:calc(var(--studio-field-height) * .3)!important;line-height:1.4!important}
/* Dropdowns render in a body-level popover that inherits the root (UI-scaled) font size:
   size their options like the field text instead of the root. */
[data-baseweb="popover"] :is([data-testid="stSelectboxVirtualDropdown"],[role="listbox"],[data-baseweb="menu"]),
[data-baseweb="popover"] :is([data-testid="stSelectboxVirtualDropdown"],[role="listbox"],[data-baseweb="menu"]) :is([role="option"],[role="option"] *){font-size:calc(var(--studio-field-height) * .3)!important;line-height:1.4!important}
[data-baseweb="popover"] [data-baseweb="calendar"],[data-baseweb="popover"] [data-baseweb="calendar"] :is(button,div[role="gridcell"],div[aria-label]){font-size:calc(var(--studio-field-height) * .3)!important}
:root :is(.stApp,[role="dialog"]) :is(.stButton,.stDownloadButton) button{min-height:30px;padding-block:4px}
.st-key-topbar .studio-brand-inline{font-size:12px;font-weight:700;gap:8px;min-height:32px}
.st-key-topbar .studio-brand-inline span{font-size:11px}
/* The compact layout supplies its own row gap for standalone text. */
[data-testid="stElementContainer"]>:is(.stMarkdown,[data-testid="stHeading"])>:is([data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"]){margin-block-end:0!important}
:is(.stTextInput,.stNumberInput,.stDateInput,.stTimeInput) input:not([aria-hidden="true"]),.stTextArea textarea{text-align:left!important}
[data-baseweb="select"]>div{align-items:center}
[data-baseweb="select"]>div>div:first-child{align-items:center;justify-content:flex-start;text-align:left}
[data-baseweb="select"] [role="combobox"]{text-align:left}
[data-baseweb="menu"] [role="option"]{justify-content:flex-start;text-align:left}
:is(.stTextInput,.stNumberInput,.stDateInput,.stTimeInput,.stTextArea) [data-baseweb="base-input"],
.stNumberInput [data-baseweb="input"],
:is(.stTextInput,.stNumberInput,.stDateInput,.stTimeInput,.stTextArea) :is(input,textarea),
[data-baseweb="select"] [role="combobox"]{border:0!important;box-shadow:none!important}
:is([data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],[data-baseweb="select"]>div,:is(.stDateInput,.stTimeInput) [data-baseweb="input"],.stTextArea [data-baseweb="textarea"]):focus-within{border-color:var(--studio-accent)!important}
:is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"],[data-testid="stPopover"]) button,
:is([role="radiogroup"],.stCheckbox,.stToggle) label{align-items:center}
:is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"]) button p{text-align:center;margin-block:0}
:root .st-key-top_navigation [data-baseweb="radio"]{border-radius:0;padding:7px 11px;border-bottom:2px solid transparent}
:root .st-key-top_navigation [data-baseweb="radio"]:has(input:checked){border-bottom-color:var(--studio-accent)}
:root .st-key-top_navigation [data-baseweb="radio"] p{font-size:12px}
.st-key-global_header:has(.st-key-research_context) :is(.st-key-global_history,.st-key-global_summary):not(:has([data-testid="stElementContainer"])){display:none!important}
:is(.st-key-research_context,.st-key-workspace_context,.st-key-trades_context){border-top:1px solid var(--studio-border);padding:12px 5px 2px;margin-top:4px}
:is(.st-key-research_context,.st-key-trades_context)>[data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:max-content minmax(185px,1.15fr) minmax(118px,.85fr) minmax(110px,.75fr);width:min(100%,670px);align-items:center;gap:12px!important}
.st-key-research_context>[data-testid="stHorizontalBlock"]{grid-template-columns:max-content minmax(185px,1.15fr) minmax(118px,.85fr) minmax(110px,.75fr) minmax(168px,1.8fr);width:min(100%,920px)}
:is(.st-key-research_context,.st-key-trades_context)>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:100%!important;min-width:0!important}
:is(.st-key-research_context,.st-key-workspace_context,.st-key-trades_context) h3{margin:0;padding:0;white-space:nowrap;font-size:18px!important}
:is(.st-key-research_context,.st-key-trades_context) [data-testid="stSelectbox"]{display:flex;align-items:center;gap:6px;min-width:0}
:is(.st-key-research_context,.st-key-trades_context) [data-testid="stSelectbox"] [data-testid="stWidgetLabel"]{min-width:max-content;max-width:none;margin:0}
:is(.st-key-research_context,.st-key-trades_context) [data-testid="stSelectbox"] [data-baseweb="select"]{flex:1;min-width:0}
:is(.st-key-research_context,.st-key-trades_context) [data-testid="stSelectbox"] p{margin:0}
:is(.st-key-research_left,.st-key-research_right,.st-key-workspace_left,.st-key-workspace_right,.st-key-trade_panel,.st-key-kbar_panel){gap:11px!important;padding-top:12px;min-width:0}
:is(.st-key-research_preparation,.st-key-research_tool_settings,.st-key-research_actions,.st-key-research_result_card,.st-key-research_tool_score,.st-key-workspace_strategy_card,.st-key-statistics_left,.st-key-statistics_right,.st-key-performance_section,.st-key-trade_details_card,.st-key-trade_kbar_card){gap:8px!important;padding:12px!important;border-color:var(--studio-border)!important;border-radius:var(--studio-radius);background:var(--studio-surface)}
:is(.st-key-workspace_strategy_card,.st-key-statistics_left,.st-key-statistics_right,.st-key-performance_section,.st-key-trade_details_card,.st-key-trade_kbar_card) h3{font-family:var(--studio-ui-font);font-size:13px!important;font-weight:650;line-height:1.4;padding-block:0;margin-block:0}
.st-key-workspace_strategy_card [data-testid="stForm"]{padding:0;border:0!important;background:transparent;min-width:0}
.st-key-workspace_strategy_card .st-key-editor_toolbar{position:sticky;bottom:0;z-index:8;background:var(--studio-surface);border-top:1px solid var(--studio-border);padding-top:8px}
:is(.st-key-trade_details_card,.st-key-trade_kbar_card,.st-key-research_left,.st-key-workspace_left) .stExpander summary{padding-block:6px;min-height:30px}
.st-key-trade_action_row [data-testid="stHorizontalBlock"]{flex-wrap:wrap;align-items:center}
.st-key-trade_action_row [data-testid="stColumn"]{min-width:max-content;flex:1 0 auto;width:auto!important}
:is(.st-key-trade_action_row .stButton,.st-key-trade_details_card .stDownloadButton){display:flex;justify-content:flex-end}
.studio-research-step{display:flex;align-items:center;gap:8px;font:650 13px/1.4 var(--studio-ui-font)!important;margin:0!important;padding:0}
.studio-research-step span{display:grid;place-items:center;min-width:19px;height:17px;border:1px solid var(--studio-border);border-radius:5px;font:600 11px var(--studio-ui-font);color:var(--studio-accent)}
.st-key-research_preparation textarea{font-family:var(--studio-code-font)!important;padding:7px 8px!important}
.st-key-research_preparation [data-testid="stWidgetLabel"]{margin-bottom:2px}
.st-key-research_left .st-key-research_actions,.st-key-research_left>[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-research_actions){position:sticky;bottom:0;z-index:8}
.st-key-research_actions{background:var(--studio-surface);box-shadow:0 -5px 9px color-mix(in srgb,var(--studio-background) 60%,transparent)}
.st-key-research_actions>[data-testid="stHorizontalBlock"]{justify-content:end}
/* Narrow left panes wrap the export/apply buttons instead of overlapping them. */
.st-key-research_actions>[data-testid="stHorizontalBlock"]{flex-wrap:wrap;row-gap:8px!important}
.st-key-research_actions>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:first-child{flex:1 1 180px!important;width:auto!important}
.st-key-research_actions>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:not(:first-child){flex:0 0 auto!important;width:max-content!important;min-width:max-content!important}
.st-key-research_actions .stButton{display:flex;justify-content:flex-end}
.st-key-research_actions .stButton button{white-space:nowrap}
.st-key-research_result_heading{display:flex!important;flex-direction:row!important;justify-content:space-between;align-items:center;gap:8px!important;flex-wrap:wrap}
.st-key-research_result_heading code{font:600 12px var(--studio-code-font);color:var(--studio-accent);background:transparent}
.st-key-research_result_tabs,.studio-analysis-jumps{padding-bottom:6px;border-bottom:1px solid var(--studio-border)}
.st-key-research_result_tabs [role="radiogroup"]{align-items:center;flex-wrap:wrap;gap:4px}
.st-key-research_result_tabs [data-baseweb="radio"],.studio-analysis-jumps button{margin:0!important;border:1px solid transparent;border-radius:6px;padding:4px 7px!important;white-space:nowrap}
.studio-analysis-jumps button{font-family:var(--studio-ui-font);font-size:11px;background:transparent}
.studio-analysis-jumps button:is(:hover,:focus-visible){border-color:var(--studio-border);background:var(--studio-tint)}
.st-key-research_result_tabs [data-baseweb="radio"]>div:first-child{display:none}
.st-key-research_result_tabs [data-baseweb="radio"]:has(input:checked){border-color:var(--studio-border);background:var(--studio-tint)}
.st-key-research_result_tabs [data-baseweb="radio"] p{font-size:11px;margin:0!important}
.st-key-research_result_card [data-testid="stPlotlyChart"]{border-width:0!important;box-shadow:none;padding:0}
.st-key-research_right{container-type:inline-size}
@container(max-width:430px){
  .st-key-research_result_pair>[data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:minmax(0,1fr)}
  .st-key-research_result_pair [data-testid="stColumn"]{width:100%!important}
}
.st-key-research_tool_score [data-testid="stMetricValue"]{font:600 23px var(--studio-ui-font);color:var(--studio-accent);letter-spacing:0}
.st-key-research_tool_score [data-testid="stVerticalBlock"]{gap:4px}
.studio-research-stats{width:100%;border-collapse:collapse;font:11px/1.5 var(--studio-ui-font);font-variant-numeric:tabular-nums}
.studio-research-stats th,.studio-research-stats td{padding:5px 4px;border:0;border-bottom:1px solid var(--studio-grid);text-align:center;vertical-align:middle}
.studio-research-stats th{font-weight:550;color:var(--studio-muted)}
.studio-research-stats tr:last-child td{border-bottom:0}
@media(max-width:779px){
  :is(.st-key-research_context,.st-key-trades_context)>[data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1.4fr) minmax(0,1fr)}
  :is(.st-key-research_context,.st-key-trades_context) [data-testid="stSelectbox"]{display:grid;gap:3px}
  :is(.st-key-research_context,.st-key-trades_context)>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:first-child,.st-key-research_context>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:last-child{grid-column:1/-1}
}
@media(max-width:410px){
  :is(.st-key-research_context,.st-key-trades_context)>[data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr)}
}
</style>"""
