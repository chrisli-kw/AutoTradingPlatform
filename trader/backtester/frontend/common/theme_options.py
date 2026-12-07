"""Stable identifiers for independently saved color and geometry choices."""
import re

DEFAULT_SCALE_PERCENT = 100
SCALE_BASE_PERCENT = 126.5
UI_SCALE = SCALE_BASE_PERCENT / 100
UI_FONT_STACK = 'Bahnschrift, "Noto Sans TC", "Microsoft JhengHei", system-ui, sans-serif'


def scale_css(css, scale=UI_SCALE):
    """Scale fixed UI dimensions while retaining native browser coordinates."""
    return re.sub(r'(?<![\w#])(-?\d*\.?\d+)px\b',
                  lambda match: f'{float(match[1])*scale:g}px', css)


COLOR_ROLES = {
    'background': '頁面背景', 'surface': '區塊底色', 'foreground': '主要文字',
    'muted': '次要文字', 'border': '邊界', 'accent': '強調色',
}
DENSITIES = ('compact', 'standard', 'comfortable')


def normalize_profile(value):
    value = value if isinstance(value, dict) else {}
    colors = value.get('colors')
    colors = colors if isinstance(colors, dict) else {}
    profile = {'colors': {}}
    for mode in ('light', 'oled'):
        entries = colors.get(mode)
        profile['colors'][mode] = {
            key: entries[key].lower() for key in COLOR_ROLES
            if isinstance(entries, dict) and isinstance(entries.get(key), str)
            and re.fullmatch(r'#[0-9a-fA-F]{6}', entries[key])
        }
    scale = value.get('scale')
    version = value.get('scale_version')
    # Earlier profiles stored absolute sizing. Keep that size as the new 100% reference.
    if version == 3:
        base = value.get('scale_base')
    else:
        base = scale if version == 2 else (
            round(scale * 1.15, 2) if type(scale) is int and 90 <= scale <= 130 else None)
        scale = DEFAULT_SCALE_PERCENT
    profile['scale_base'] = base if type(base) in (int, float) and 90 <= base <= 150 else SCALE_BASE_PERCENT
    profile['scale'] = scale if type(scale) in (int, float) and 75 <= scale <= 125 else DEFAULT_SCALE_PERCENT
    profile['scale_version'] = 3
    editor_font = value.get('editor_font')
    profile['editor_font'] = editor_font if type(editor_font) is int and 11 <= editor_font <= 24 else 15
    density = value.get('density')
    profile['density'] = density if density in DENSITIES else 'standard'
    return profile


def ui_scale():
    import streamlit as st
    profile = st.session_state.get('studio_profile', {})
    return round(profile.get('scale_base', SCALE_BASE_PERCENT) * profile.get('scale', DEFAULT_SCALE_PERCENT) / 10000, 6)


def color_mix(first, second, fraction):
    channels = [round(int(first[i:i+2], 16) * (1-fraction) + int(second[i:i+2], 16) * fraction)
                for i in (1, 3, 5)]
    return '#' + ''.join(f'{channel:02x}' for channel in channels)


def contrast(first, second):
    def luminance(value):
        rgb = [int(value[i:i+2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in rgb]
        return sum(c*w for c, w in zip(linear, (.2126, .7152, .0722)))
    low, high = sorted((luminance(first), luminance(second)))
    return (high+.05)/(low+.05)


COLOR_SCHEMES = {'warm': '暖白石墨', 'slate': '清晰藍灰', 'terminal': '精密終端', 'indigo': '柔和紫灰', 'midnight': '深夜交易台'}
UI_STYLES = {'floating': '柔圓浮層', 'crisp': '精準細框', 'inset': '內嵌工作台', 'open': '留白分隔', 'dock': '整合停靠',
             'studio': '層次面板'}

# background, surface, soft, foreground, muted, border, grid, accent, on_accent, tint, selected
ALTERNATE_COLORS = {
    'slate': {
        'light': ['#f2f5f9','#ffffff','#edf2f8','#203148','#52647b','#879ab4','#d4deeb','#526f94','#ffffff','#edf2f8','#dce7f4'],
        'oled': ['#000000','#080c12','#101923','#edf2fb','#becbdc','#52657d','#263648','#a4b6ce','#101a29','#101923','#28384f']},
    'terminal': {
        'light': ['#eaf0f2','#ffffff','#e7eff1','#173039','#4d6670','#748f99','#cfdee3','#286f73','#ffffff','#e7eff1','#cfe5e5'],
        'oled': ['#000000','#060b0d','#101c20','#eaf6f8','#acc5ce','#456772','#203c46','#7ec1c4','#071b1e','#101c20','#203b3f']},
    'indigo': {
        'light': ['#f1f0f7','#ffffff','#eeebf6','#2d2844','#625b79','#9b90b6','#ded8eb','#6c6293','#ffffff','#eeebf6','#e2dbee'],
        'oled': ['#000000','#0c0a12','#1a1528','#f0ecfc','#c6bddc','#6b5f86','#332b43','#c0afd9','#22172f','#1a1528','#352a49']},
    # Layered blue-black surfaces with a single signal-blue accent; borders stay >= 3:1 for inputs.
    'midnight': {
        'light': ['#f3f5f8','#ffffff','#eef1f5','#131a24','#556275','#8592a5','#e2e7ee','#1d63d8','#ffffff','#ebf2fd','#d7e5fb'],
        'oled': ['#05080d','#0b1017','#121924','#e6ecf4','#95a3b6','#56667e','#1c2532','#5cb2ff','#03111f','#0e1f30','#15304b']}}

def geometry(style, roundness=None):
    radius, button = {'floating': (18, 22), 'crisp': (5, 5), 'inset': (9, 6),
                      'open': (0, 3), 'dock': (12, 6), 'studio': (12, 8)}.get(style, (18, 22))
    def corner(base, maximum):
        if roundness is None:
            return f'{base}px'
        level = max(0, min(100, int(roundness)))
        if level == 100:
            return f'{maximum}px'
        value = base*level/50 if level <= 50 else base+(48-base)*(level-50)/50
        return f'{value:g}px'
    return {'radius': corner(radius, 48), 'button-radius': corner(button, 999),
            'shadow': {'floating': '0 4px 14px color-mix(in srgb,var(--fg) 9%,transparent)',
                       'studio': '0 1px 2px #0000001a,0 12px 28px -18px #00000066'}.get(style, 'none')}
