"""Stable identifiers for independently saved color and geometry choices."""
import re

UI_SCALE = 1.1


def scale_css(css):
    """Scale fixed UI dimensions while retaining native browser coordinates."""
    return re.sub(r'(?<![\w#])(-?\d*\.?\d+)px\b',
                  lambda match: f'{float(match[1])*UI_SCALE:g}px', css)


COLOR_SCHEMES = {'warm': '暖白石墨', 'slate': '清晰藍灰', 'terminal': '精密終端', 'indigo': '柔和紫灰'}
UI_STYLES = {'floating': '柔圓浮層', 'crisp': '精準細框', 'inset': '內嵌工作台', 'open': '留白分隔', 'dock': '整合停靠'}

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
        'oled': ['#000000','#0c0a12','#1a1528','#f0ecfc','#c6bddc','#6b5f86','#332b43','#c0afd9','#22172f','#1a1528','#352a49']}}

def geometry(style):
    radius, button = {'floating': (18, 22), 'crisp': (5, 5), 'inset': (9, 6),
                      'open': (0, 3), 'dock': (12, 6)}.get(style, (18, 22))
    return {'radius': f'{radius}px', 'button-radius': f'{button}px',
            'shadow': '0 4px 14px color-mix(in srgb,var(--fg) 9%,transparent)' if style == 'floating' else 'none'}
