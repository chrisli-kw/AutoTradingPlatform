"""Build five warm-graphite geometry proposals without changing the live app."""
from pathlib import Path

folder = Path(__file__).resolve().parent
base = (folder / 'ui-directions.html').read_text(encoding='utf-8')
variants = [('精準細框', 'crisp'), ('柔圓浮層', 'floating'), ('內嵌工作台', 'inset'),
            ('留白分隔', 'open'), ('整合停靠', 'dock')]
header = '<div id="backtest-shape-directions" class="viz-carousel" aria-label="暖白石墨五種形狀與邊界設計" data-previous-label="上一款" data-next-label="下一款">\n'
for index, (label, slug) in enumerate(variants):
    hidden = ' hidden' if index else ''
    header += f'<section data-variant="{label}" aria-label="{label}設計"{hidden}><div class="bt-product bt-warm bt-{slug}" data-theme="light"></div></section>\n'
header += '</div>\n'
body = base[base.index('<style>'):].replace('backtest-design-directions', 'backtest-shape-directions')
extra = (folder / 'shape-directions.css').read_text(encoding='utf-8')
body = body.replace('</style>', extra + '\n</style>', 1)
(folder / 'shape-directions.html').write_text(header + body, encoding='utf-8')
print('Built five geometry proposals')
