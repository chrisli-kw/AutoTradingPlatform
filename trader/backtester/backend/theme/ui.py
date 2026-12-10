"""Base color palettes shared by the website settings and saved appearance profiles."""
from theme_options import ALTERNATE_COLORS, color_mix, contrast


PALETTES = {
    'light': dict(background='#f3f0e9', surface='#fffefa', soft='#ece7dd', foreground='#302c26',
                  muted='#665e52', border='#8d806d', grid='#d4cbbc', accent='#77654f', on_accent='#fffefa',
                  tint='#eee7da', selected='#e4dacb', up='#137b62', down='#c24955'),
    'oled': dict(background='#000000', surface='#0d0c09', soft='#1b1813', foreground='#f4efe6',
                 muted='#d0c5b4', border='#756b5b', grid='#363025', accent='#c9b393', on_accent='#211d16',
                 tint='#231f18', selected='#352e24', up='#79e3bd', down='#ff9ca7'),
}


def palette(appearance, color_scheme='warm', overrides=None):
    colors = dict(PALETTES.get(appearance, PALETTES['light']))
    if color_scheme in ALTERNATE_COLORS:
        keys = ('background','surface','soft','foreground','muted','border','grid','accent','on_accent','tint','selected')
        colors.update(zip(keys, ALTERNATE_COLORS[color_scheme].get(appearance, ALTERNATE_COLORS[color_scheme]['light'])))
    overrides = dict(overrides or {})
    colors.update(overrides)
    if overrides:
        colors['soft'] = color_mix(colors['surface'], colors['foreground'], .07)
        colors['grid'] = color_mix(colors['surface'], colors['border'], .42)
        colors['tint'] = color_mix(colors['surface'], colors['accent'], .12)
        colors['selected'] = color_mix(colors['surface'], colors['accent'], .25)
        colors['on_accent'] = max(('#000000', '#ffffff'), key=lambda color: contrast(color, colors['accent']))
    return colors
