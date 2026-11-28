"""Appearance shared by the app, charts and embedded editor."""
from decimal import Decimal, InvalidOperation
from theme_options import ALTERNATE_COLORS, geometry, UI_STYLES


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


def palette(appearance, color_scheme=None):
    import streamlit as st
    color_scheme = color_scheme or st.session_state.get('studio_color_scheme', 'warm')
    colors = dict(PALETTES.get(appearance, PALETTES['light']))
    if color_scheme in ALTERNATE_COLORS:
        keys = ('background','surface','soft','foreground','muted','border','grid','accent','on_accent','tint','selected')
        colors.update(zip(keys, ALTERNATE_COLORS[color_scheme].get(appearance, ALTERNATE_COLORS[color_scheme]['light'])))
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


def style_figure(figure, appearance='light', x_padding=.035, number_format=',.5~f', color_scheme=None):
    colors = palette(appearance, color_scheme)
    figure.update_layout(
        template='plotly_white' if appearance == 'light' else 'plotly_dark',
        paper_bgcolor=colors['surface'], plot_bgcolor=colors['surface'],
        font=dict(color=colors['foreground'], family='Inter, Noto Sans TC, system-ui, sans-serif', size=14),
        hoverlabel=dict(bgcolor=colors['surface'], bordercolor=colors['border'],
                        font=dict(color=colors['foreground'], size=14)),
        legend=dict(font=dict(color=colors['foreground'])))
    figure.update_xaxes(gridcolor=colors['grid'], zerolinecolor=colors['border'],
                        linecolor=colors['border'], tickfont=dict(color=colors['muted']))
    figure.update_yaxes(gridcolor=colors['grid'], zerolinecolor=colors['border'],
                        linecolor=colors['border'], tickfont=dict(color=colors['muted']))
    figure.update_annotations(font=dict(color=colors['foreground'], size=14))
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
    st.markdown(f'<style>:root{{{variables};color-scheme:{scheme}}}</style>', unsafe_allow_html=True)
    st.markdown(STYLES, unsafe_allow_html=True)
    style = st.session_state.get('studio_ui_style', 'floating')
    if style not in UI_STYLES:
        style = 'floating'
    tokens = geometry(style)
    st.markdown('<style>:root{' + ';'.join('--studio-'+key+':'+value.replace('var(--fg)', 'var(--studio-foreground)') for key, value in tokens.items()) + '}' + SHAPE_STYLES[style] + SHARED_SHAPE_STYLES + '</style>', unsafe_allow_html=True)
    st.markdown(f'<span data-studio-appearance="{appearance}" data-studio-style="{style}" data-studio-color="{st.session_state.get("studio_color_scheme", "warm")}" hidden></span>', unsafe_allow_html=True)


SHARED_SHAPE_STYLES = """
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button,[data-testid="stPopoverButton"]{border-radius:var(--studio-button-radius)!important}
[data-testid="stPlotlyChart"],[data-testid="stForm"],[data-testid="stExpander"]{border-radius:var(--studio-radius)!important;box-shadow:var(--studio-shadow)}
.st-key-global_history .st-key-history_records button{border-radius:var(--studio-radius)!important}
[data-editor-window],[data-chart-window]{border-radius:var(--studio-radius)!important}
[data-editor-window],[data-chart-expanded="true"]{border-bottom-right-radius:min(var(--studio-radius),5px)!important}
[data-floating-editor-tab]{border-radius:var(--studio-button-radius)!important}
.st-key-source_settings [data-testid="stPopoverButton"]{border-radius:7px!important}
"""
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
        .st-key-top_navigation [role="radiogroup"]{background:var(--studio-soft);border:1px solid var(--studio-grid);border-radius:8px;padding:3px}'''
}


def dataframe(data, **kwargs):
    """Render headers and cells in the same palette, independent of native canvas theme."""
    import streamlit as st
    from table import themed_table
    appearance = st.session_state.get('studio_appearance', 'light')
    return themed_table(data, palette(appearance), appearance, **kwargs)


STYLES = """<style>
.stApp,[data-testid="stAppViewContainer"],.main {background:var(--studio-background);color:var(--studio-foreground)}
.stApp {--background-color:var(--studio-background);--secondary-background-color:var(--studio-soft);--text-color:var(--studio-foreground);--primary-color:var(--studio-accent);font-family:Inter,"Noto Sans TC",system-ui,sans-serif}
.st-key-execution_mode{gap:10px!important}
.studio-mode-title{font-size:14px;color:var(--studio-foreground)}
.st-key-execution_mode label[data-baseweb="checkbox"]{align-items:center;min-height:30px}
.st-key-execution_mode label[data-baseweb="checkbox"]>div:first-child{position:relative!important;flex:0 0 38px!important;width:38px!important;height:22px!important;min-width:38px!important;border-radius:11px!important;background:var(--studio-border)!important;margin:0 16px 0 0!important}
.st-key-execution_mode label[data-baseweb="checkbox"]:has(input:checked)>div:first-child{background:#35956b!important}
.st-key-execution_mode label[data-baseweb="checkbox"]>div:first-child>div{position:absolute!important;left:3px!important;top:3px!important;width:16px!important;height:16px!important;margin:0!important;border-radius:50%!important;background:#fff!important;transform:translateX(0)!important}
.st-key-execution_mode label[data-baseweb="checkbox"]:has(input:checked)>div:first-child>div{transform:translateX(16px)!important}
.st-key-execution_mode [data-testid="stWidgetLabel"] p{font-size:0!important;line-height:16px!important;min-width:31px}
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
:is([data-testid="stHeading"],[data-testid="stHeadingWithActionElements"]) [data-testid="stTooltipHoverTarget"]::after{content:"?";display:grid;place-items:center;width:18px;height:18px;border:1.5px solid var(--studio-border);border-radius:50%;background:var(--studio-surface);color:var(--studio-foreground);font:700 12px/1 system-ui}
[data-testid="stTooltipIcon"]{color:var(--studio-muted)!important;opacity:1!important}
[data-testid="stHeadingWithActionElements"] [data-testid="stTooltipIcon"]{align-self:flex-end;margin-left:8px;margin-bottom:4px}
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
[data-testid="stTabs"] button[role="tab"] p {font-family:Consolas,"Noto Sans TC",monospace;font-size:12px}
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
@container (max-width:620px){
 .st-key-editor_toolbar [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(2,minmax(0,1fr))}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(1){grid-column:1;grid-row:1}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(4){grid-column:2;grid-row:1}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(2){grid-column:1;grid-row:2}
 .st-key-editor_toolbar [data-testid="stColumn"]:nth-child(3){grid-column:2;grid-row:2}
}
.st-key-editor_toolbar .studio-cache{margin:0;font-size:11px}
.studio-editor-status{font-size:12px;color:var(--studio-muted)}
.st-key-editor_toolbar [data-testid="stFormSubmitButton"] button{font-size:13px;white-space:nowrap}
.st-key-editor_toolbar [data-testid="stFormSubmitButton"] button,.st-key-editor_toolbar [data-testid="stPopoverButton"]{height:50px!important;min-height:50px!important}
.st-key-editor_save button,.st-key-editor_run button{flex-direction:column;gap:0!important;padding:3px 8px!important}
.st-key-editor_save button::after{content:'Ctrl+S';font-size:10px;opacity:.8}
.st-key-editor_run button::after{content:'Ctrl+Enter';font-size:10px;opacity:.8}
.st-key-workspace_left [data-testid="stElementContainer"],.st-key-workspace_right [data-testid="stElementContainer"]{width:100%!important;max-width:100%!important;min-width:0}
.st-key-workspace_left iframe[data-testid="stCustomComponentV1"]{width:100%!important;max-width:100%}
[data-testid="stPlotlyChart"]{max-width:100%!important}
[data-testid="stPlotlyChart"] .js-plotly-plot{width:100%!important;max-width:100%!important}
.st-key-backtest_progress [role="progressbar"]>div>div{background-color:#35956b!important}
.st-key-backtest_progress [role="progressbar"]>div>div>div,[data-editor-progress] [role="progressbar"]>div>div>div{background-color:#35956b!important}
.st-key-backtest_progress{gap:3px!important}
.st-key-backtest_progress [data-testid="stCaptionContainer"] p{font-size:11px;margin:0}
.st-key-backtest_progress [data-testid="stProgressBar"]>div{background-color:#35956b!important}
.st-key-backtest_progress [data-testid="stProgressBar"],[data-editor-progress] [data-testid="stProgressBar"]{background-color:#35956b!important}
[data-testid="stToast"]{background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border)}
[data-testid="stToast"] p{color:var(--studio-foreground)!important}
.studio-summary-preview{position:fixed;z-index:2147483644;width:min(380px,calc(100vw - 24px));max-height:calc(100dvh - 24px);overflow:auto;background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:9px;box-shadow:0 5px 22px #0003;padding:12px}
.studio-summary-preview header{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px;font-size:13px}
.studio-summary-preview table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
.studio-summary-preview td{padding:5px 7px;border-bottom:1px solid var(--studio-grid)}
.studio-summary-preview td:last-child{text-align:right;border-left:1px dashed var(--studio-grid)}
.studio-summary-preview button,.studio-summary-trigger{background:var(--studio-surface);color:var(--studio-foreground);border:1px solid var(--studio-border);border-radius:5px;cursor:pointer}
.studio-summary-comparison{position:fixed;left:12px;right:12px;z-index:2147483644;display:grid;gap:8px;align-items:start;pointer-events:none}
.studio-summary-comparison .studio-summary-preview{position:relative;grid-row:1;width:100%;max-width:380px;min-width:0;pointer-events:auto;padding:10px}
.studio-summary-comparison header{font-size:12px;align-items:flex-start}
.studio-summary-comparison header button{flex-shrink:0}
.studio-summary-comparison td{padding:5px 4px;overflow-wrap:anywhere}
.studio-summary-trigger{position:absolute;right:5px;bottom:5px;font-size:11px;padding:1px 4px!important;min-height:18px!important;width:auto!important;opacity:0;z-index:2}
.st-key-global_history .st-key-history_records button[data-history-card]{padding-right:66px!important}
.st-key-global_history .st-key-history_records .studio-history-action{position:absolute;right:6px;top:50%;transform:translateY(-50%);width:24px!important;height:24px!important;min-height:24px!important;max-height:24px!important;padding:0!important;border:1px solid var(--studio-border);border-radius:5px;background:var(--studio-surface);color:var(--studio-muted);font:18px/1 system-ui;display:flex;align-items:center;justify-content:center;opacity:0;pointer-events:none;z-index:2;cursor:pointer}
.st-key-global_history .st-key-history_records .studio-history-delete{right:36px}
.st-key-global_history .st-key-history_records .stButton:hover .studio-history-action,.st-key-global_history .st-key-history_records .stButton:focus-within .studio-history-action{opacity:1;pointer-events:auto}
.studio-history-action:hover{color:var(--studio-foreground);background:var(--studio-soft)}
.st-key-global_history .st-key-history_records .studio-history-action:disabled{pointer-events:none;cursor:default}
.st-key-global_history .st-key-history_records button[data-history-marked="true"]{background:#d6a66d!important;color:#241b10!important;border-color:#b47e3c!important}
.st-key-global_history .st-key-history_records button[data-history-marked="true"] p{color:#241b10!important}
.st-key-global_history .st-key-history_records button[data-history-marked="true"][kind="primary"]{box-shadow:inset 0 0 0 2px #5b3d1d}
.st-key-global_history .st-key-history_records button[data-history-marked="true"]~.studio-history-action{background:#d6a66d;color:#241b10;border-color:#9d6c34}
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
.st-key-topbar [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:max-content minmax(0,1fr) 150px 40px;gap:8px!important;align-items:center}
.studio-brand-inline{display:flex;align-items:center;gap:12px;white-space:nowrap;font-size:14px;font-weight:500;min-height:36px}
.studio-brand-inline span{font-size:12px;font-weight:400;color:var(--studio-muted);overflow:hidden;text-overflow:ellipsis;max-width:160px}
.st-key-top_navigation [role="radiogroup"]{gap:4px;flex-wrap:wrap;flex-direction:row}
.st-key-top_navigation label[data-baseweb="radio"]{margin:0!important;padding:8px 10px;border-radius:6px;width:auto!important}
.st-key-top_navigation label[data-baseweb="radio"]>div:first-child{display:none}
.st-key-top_navigation label[data-baseweb="radio"] p{font-size:13px;white-space:nowrap}
.st-key-top_navigation label[data-baseweb="radio"]:has(input:checked){background:var(--studio-tint)}
.st-key-top_navigation label[data-baseweb="radio"]:has(input:checked) p{color:var(--studio-accent)}
.st-key-source_settings [data-testid="stPopover"] button[data-testid="stPopoverButton"]{padding:0!important;min-height:36px;font-size:20px;background:var(--studio-surface)!important;border:1px solid var(--studio-border)!important;color:var(--studio-foreground)!important}
.st-key-source_settings [data-testid="stPopover"] button[data-testid="stPopoverButton"] svg{display:none}
[data-testid="stPopoverBody"]{background:var(--studio-surface);color:var(--studio-foreground);min-width:min(340px,calc(100vw - 32px));max-height:calc(100dvh - 80px);overflow-y:auto}
[data-testid="stPopoverBody"]>div,[data-testid="stPopoverBody"] [data-testid="stVerticalBlockBorderWrapper"],[data-testid="stPopoverBody"] [data-testid="stVerticalBlock"]{background:var(--studio-surface)!important;color:var(--studio-foreground)!important}
[data-testid="stPopoverBody"] h3{font-size:18px}
.st-key-settings_footer{position:sticky;bottom:0;z-index:4;background:var(--studio-surface);padding:8px 0 0;margin-top:4px;border-top:1px solid var(--studio-grid)}
.st-key-global_summary [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:0!important}
.st-key-history_heading [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:minmax(0,1fr) max-content;gap:12px!important;align-items:center}
.st-key-history_heading{padding-bottom:6px}
.st-key-history_mode label[data-baseweb="checkbox"]{align-items:center;min-height:30px}
.st-key-history_mode label[data-baseweb="checkbox"]>div:first-child{position:relative!important;flex:0 0 38px!important;width:38px!important;height:22px!important;min-width:38px!important;border-radius:11px!important;background:var(--studio-border)!important;margin:0 16px 0 0!important}
.st-key-history_mode label[data-baseweb="checkbox"]:has(input:checked)>div:first-child{background:#35956b!important}
.st-key-history_mode label[data-baseweb="checkbox"]>div:first-child>div{position:absolute!important;left:3px!important;top:3px!important;width:16px!important;height:16px!important;margin:0!important;border-radius:50%!important;background:#fff!important;transform:translateX(0)!important}
.st-key-history_mode label[data-baseweb="checkbox"]:has(input:checked)>div:first-child>div{transform:translateX(16px)!important}
.st-key-history_mode [data-testid="stWidgetLabel"] p{font-size:0!important;line-height:16px!important;min-width:31px}
.st-key-history_mode [data-testid="stWidgetLabel"] p::after{content:"short";font-size:12px;line-height:16px;color:var(--studio-foreground)}
.st-key-history_mode label[data-baseweb="checkbox"]:has(input:checked) [data-testid="stWidgetLabel"] p::after{content:"long"}
.st-key-global_history{display:grid;grid-template-columns:minmax(0,1fr);gap:8px!important;border-top:1px solid color-mix(in srgb,var(--studio-border) 30%,transparent);padding-top:5px;min-height:0}
.st-key-global_history>[data-testid="stElementContainer"]{min-height:26px;position:relative;z-index:1;background:var(--studio-surface)}
.st-key-global_history>[data-testid="stVerticalBlockBorderWrapper"]{min-height:0;flex-shrink:0}
.st-key-history_records{max-height:92px;overflow-y:auto;overflow-x:hidden;overscroll-behavior-y:contain;scrollbar-gutter:stable;position:relative;isolation:isolate;flex-shrink:0}
.st-key-global_summary{border-top:1px solid color-mix(in srgb,var(--studio-border) 30%,transparent);padding-top:7px;margin-top:2px}
.st-key-global_header [class*="st-key-metric_"]{padding:0 12px!important;background:transparent;border:0;border-right:1px solid var(--studio-border);border-radius:0}
.st-key-global_header [data-testid="stColumn"]:first-child [class*="st-key-metric_"]{padding-left:0!important}
.st-key-global_header [data-testid="stColumn"]:last-child [class*="st-key-metric_"]{border-right:0}
.st-key-global_header [data-testid="stMetric"]{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;min-height:30px}
.st-key-global_header [data-testid="stMetricLabel"]{width:auto;min-height:0}
.st-key-global_header [data-testid="stMetricLabel"] p{font-size:12px;white-space:nowrap}
.st-key-global_header [data-testid="stMetricValue"]{font-size:20px;font-weight:500;letter-spacing:-.3px}
.studio-history-title{font-size:18px!important;font-weight:500!important;line-height:1.3!important;padding:0!important;margin:0!important}
.st-key-global_history [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"]:nth-child(5)){display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px!important}
.st-key-global_history [class*="st-key-history_"] button{min-height:44px!important;padding:4px 8px!important;border-radius:6px}
.st-key-global_history [class*="st-key-history_"] [data-testid="stMarkdownContainer"]{display:flex;flex-direction:column;align-items:flex-start;gap:0;width:100%}
.st-key-global_history [class*="st-key-history_"] button p{font-size:12px;line-height:1.25;margin:0!important;white-space:nowrap}
.st-key-global_history [class*="st-key-history_"] button p:last-child{font-size:11px;opacity:.85}
.st-key-global_history .studio-summary-trigger{min-height:18px!important;max-height:22px!important;width:auto!important;padding:1px 4px!important;display:block!important}
[data-testid="stPopoverButton"]{background:var(--studio-surface)!important;color:var(--studio-foreground)!important;border:1px solid var(--studio-border)!important;border-radius:7px}
@media(max-width:1000px){
 .st-key-global_summary [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(3,minmax(0,1fr))}
 .st-key-topbar [data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr) 135px 40px}
 .st-key-topbar [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(2){grid-column:1/-1;grid-row:2}
 .st-key-topbar [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(3){grid-column:2;grid-row:1}
 .st-key-topbar [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:nth-child(4){grid-column:3;grid-row:1}
}
@media(max-width:600px){
 .st-key-global_header{padding:6px}
 .studio-brand-inline{font-size:12px;gap:5px}.studio-brand-inline span{font-size:11px;max-width:75px}
 .st-key-topbar [data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr) 110px 34px;gap:5px!important}
 .st-key-top_navigation label[data-baseweb="radio"]{padding:6px!important}
 .st-key-top_navigation label[data-baseweb="radio"] p{font-size:12px}
 .st-key-global_summary [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(2,minmax(0,1fr))}
 .st-key-global_header [data-testid="stMetric"]{gap:4px}.st-key-global_header [data-testid="stMetricValue"]{font-size:18px}
 .st-key-global_history [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"]:nth-child(5)){grid-template-columns:repeat(2,minmax(0,1fr))}
}
</style>"""
