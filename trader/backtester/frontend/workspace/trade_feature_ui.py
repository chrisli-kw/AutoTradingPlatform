"""Feature ranking and event-aligned charts in transaction analysis."""
from collections import OrderedDict
from threading import Lock
import hashlib
import json

import plotly.io as pio
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import build_chart
from exposure import local_times
from filters import apply_filters, remembered_widget
from research import finite
from trade_features import (FeatureBars, best_lag_columns, declared_features, feature_columns,
                            rank_features, strongest_lag, trade_target)
from ui import dataframe, palette, style_figure
from views import overview_bars


TARGETS = {'每口損益': 'profit', '交易報酬率（％）': 'return', '獲利／虧損': 'win', '指定出場條件': 'exit'}
CORRELATION_HELP = (
    '依上方「特徵取樣」為每筆交易取一個特徵值，與「分析目標」計算 Spearman 排名相關。'
    'ρ 為正表示特徵值越高，目標通常也越高；ρ 為負表示方向相反。'
    '｜ρ｜越接近 1，單調關聯越強；接近 0 表示單調關聯較弱。'
    '有效交易是該特徵與分析目標都有效的配對筆數。\n\n'
    '例如 close_diff360 的 ρ = 0.626、有效交易 370。若目標為每口損益，表示在這 370 筆配對中，'
    '取樣時 close_diff360 較高的交易，每口損益通常也較高。可點該列查看整段持倉中的特徵走勢。'
    '排名的 ρ 使用畫面選定的取樣棒。最有效 K 棒數另在搜尋範圍內比較每根的 |ρ|；'
    '同強度優先採用有效交易較多、再採用較靠近對齊點的棒。'
    '可把該棒數當作 shift 的候選值，連同原有位移與資料可用時間一起檢查。'
    '出場前的棒數是以已知的歷史出場回推。若要用於策略，須改以當下決策時點回看，再用樣本外資料驗證。'
)
PATH_HELP = (
    '**X 軸**　出場對齊時，0 是出場對齊的 K 棒，−30 是各筆各自出場前第 30 根 K 棒。'
    '進場對齊時，0 是進場對齊的 K 棒，+30 是進場後第 30 根。'
    '棒數依選定週期計算，休市不補棒。持倉進度模式把每筆的進場到出場對齊成 0～100%。\n\n'
    '**Y 軸**　顯示該特徵的原始數值，單位沿用特徵定義。'
    '實線是該位置的中位數，色帶是第 25～75 百分位。'
    '每個位置只納入有有效特徵值的交易。出場前及進場後的走勢限於持倉期間，因此各棒有效筆數可能不同。'
    '滑鼠移到線上可查看該位置的有效交易筆數。\n\n'
    '**一起讀**　例如出場對齊 −30 的 close_diff360 中位數約為 −30，'
    '表示把各筆交易出場前第 30 根的 close_diff360 放在一起後，中間值約為 −30 點。'
    '接近出場時若中位數靠近 0，描述的是這批交易的特徵分布。'
    '虛線用右側縱軸顯示各棒的 Spearman ρ，菱形是搜尋範圍內 |ρ| 最大的棒數。'
    '相關係數使用所選統計母體與目標，持倉走勢則可聚焦在左側選取的交易。'
)


@st.cache_resource(max_entries=1, show_spinner=False)
def indexed_bars(token, source, scale, name, _raw):
    if name is not None and 'name' in _raw and not _raw.name.eq(name).all():
        _raw = _raw.loc[_raw.name == name]
    return FeatureBars(_raw)


@st.cache_data(max_entries=5, show_spinner=False)
def cached_lag_profiles(token, source, scale, name, trades, fields, event, outcome, count, _bars):
    return _bars.lag_correlations(trades, fields, event, outcome, count)


def focus_instrument(trades, name):
    return trades.loc[trades.name == name] if name is not None and 'name' in trades else trades


def exit_comparison(all_trades, cohort, reason, specification):
    if specification['match'] != 'AND' or 'close_reason' not in all_trades or 'open_reason' not in cohort:
        return cohort
    conditions = [item for item in specification['conditions']
                  if item.get('field') not in ('close_reason', 'profit')]
    reference = apply_filters(all_trades, conditions)
    fields = [key for key in ('open_reason', 'trade_type', 'name') if key in cohort and key in reference]
    match = pd.MultiIndex.from_frame(reference[fields]).isin(pd.MultiIndex.from_frame(cohort[fields]))
    comparison = reference.loc[match & reference.close_reason.ne(reason)]
    return pd.concat([cohort, comparison.loc[~comparison.index.isin(cohort.index)]])


def render_ranked_pair(frame, metric, limit, titles, key, *, help=None):
    """Render both ends of the same ranking and return the strongest group."""
    columns = st.columns(2, gap='small')
    for slot, title, ascending in zip(columns, titles, (False, True)):
        table = (frame.sort_values([metric, '特徵'], ascending=[ascending, True], kind='stable')
                 .head(limit))
        if not ascending:
            first = table['特徵'].tolist()
        with slot:
            st.markdown(f'**{title} {len(table)} 個特徵**', help=help)
            result = dataframe(table, key=f'{key}_{title}', hide_index=True,
                               on_select='rerun', selection_mode='single-row')
            event = result.get('event_id')
            rows = result['selection']['rows']
            if event and rows and 0 <= rows[0] < len(table) and event != st.session_state.get('_trade_feature_click'):
                st.session_state['_trade_feature_click'] = event
                drafts = st.session_state.setdefault('_filter_widget_drafts', {})
                drafts.update(trade_feature_custom_lines=True, trade_feature_lines=[table.iloc[rows[0]]['特徵']])
    return first


_STYLED_CHARTS = OrderedDict()
_STYLED_LOCK = Lock()


def styled_chart(figure, key, colors, height=None):
    if height:
        figure.update_layout(height=height)
    figure.update_layout(margin=dict(t=62, l=55, r=28, b=45))
    appearance = st.session_state.get('studio_appearance', 'light')
    # Reruns rebuild identical figures; reuse the themed copy instead of re-validating every property.
    from ui import ui_scale
    token = hashlib.sha1('|'.join((pio.to_json(figure, validate=False), appearance, json.dumps(colors, sort_keys=True),
                                     str(ui_scale()))).encode()).hexdigest()
    with _STYLED_LOCK:
        styled = _STYLED_CHARTS.get(token)
        if styled is not None:
            _STYLED_CHARTS.move_to_end(token)
    if styled is None:
        styled = style_figure(figure, appearance, colors=colors)
        with _STYLED_LOCK:
            _STYLED_CHARTS[token] = styled
            while len(_STYLED_CHARTS) > 48:
                _STYLED_CHARTS.popitem(last=False)
    st.plotly_chart(styled, use_container_width=True, theme=None, key=key)


def trade_percentiles(bars, selected, cohort, fields, event, lag):
    if len(selected) != 1 or not fields or event not in selected or event not in cohort:
        return pd.DataFrame()
    sample = bars.snapshots(selected, fields, event, lag)
    if sample.empty:
        return pd.DataFrame()
    reference = bars.snapshots(cohort, fields, event, lag)
    rows = []
    for field in fields:
        value = sample.iloc[0][field]
        values = finite(reference[field]).dropna()
        if pd.notna(value) and len(values):
            percentile = 100*(values.lt(value).sum()+values.eq(value).sum()/2)/len(values)
            rows.append({'特徵': field, '所選交易特徵值': value,
                         '篩選結果百分位（％）': percentile, '對照筆數': len(values)})
    return pd.DataFrame(rows)


def chosen_features(ranking, percentiles, fields, limit, order):
    scored = ranking.dropna(subset=['Spearman ρ']) if not ranking.empty else pd.DataFrame()
    automatic = []
    if scored.empty:
        st.info('目前樣本不足以計算關聯排名，或可用特徵／分析目標的數值固定。')
    else:
        automatic = render_ranked_pair(scored, order, limit, ('最高', '最低'), 'trade_feature_rank',
                                       help=CORRELATION_HELP)
    if not ranking.empty:
        with st.expander('全部特徵與有效樣本'):
            dataframe(ranking, key='trade_feature_all', hide_index=True)
    if not percentiles.empty:
        with st.expander('單筆交易與同批篩選結果比較', expanded=scored.empty):
            st.caption('百分位是這筆特徵值在左側篩選結果中的相對位置。同值取中間名次，對照筆數包含這筆交易。')
            comparison = percentiles.merge(scored[['特徵', 'Spearman ρ', '|ρ|']], on='特徵') if not scored.empty else pd.DataFrame()
            if not comparison.empty:
                render_ranked_pair(comparison, order, limit, ('最高', '最低'), 'trade_feature_percentiles',
                                   help=CORRELATION_HELP)
            else:
                deviation = '距第 50 百分位（百分點）'
                comparison = percentiles.assign(**{deviation: percentiles['篩選結果百分位（％）'].sub(50).abs()})
                st.caption('按距第 50 百分位的遠近排列。這裡顯示特徵值在同批交易中多突出。')
                unusual = render_ranked_pair(comparison, deviation, limit, ('最偏離', '最接近'), 'trade_feature_percentiles')
                automatic = automatic or unusual
    defaults = automatic or fields[:limit]
    if remembered_widget(st.toggle, '自行選擇繪圖特徵', value=False, key='trade_feature_custom_lines'):
        return remembered_widget(st.multiselect, '繪圖特徵', fields, default=defaults, key='trade_feature_lines',
                                 help='此設定只影響圖表，排名仍會分析候選範圍內的全部特徵。')
    st.caption('自動繪圖 · '+('、'.join(defaults)))
    return defaults


def comparison_distribution(samples, outcome, fields, target, reason, colors):
    if samples.empty or not fields or target not in ('win', 'exit'):
        return
    with st.expander('目標組與對照組分布'):
        field = remembered_widget(st.selectbox, '分布欄位', fields, key='trade_feature_distribution')
        values = finite(samples[field])
        outcome = outcome.reindex(values.index)
        first, second = values[outcome.eq(1)].dropna(), values[outcome.eq(0)].dropna()
        if first.empty or second.empty:
            st.caption('此特徵需要兩組都有有效資料才能比較分布。')
            return
        labels = ('獲利', '虧損') if target == 'win' else (str(reason), '其他出場')
        figure = go.Figure()
        figure.add_box(y=first, name=f'{labels[0]}（{len(first):,} 筆）', marker_color=colors['accent'])
        figure.add_box(y=second, name=f'{labels[1]}（{len(second):,} 筆）', marker_color=colors['muted'])
        styled_chart(figure, 'trade_feature_group_distribution', colors, 300)


def add_lag_trace(figure, profile, colors, *, overlay=False):
    if profile is None or (best := strongest_lag(profile)) is None:
        return False
    axis = 'y2' if overlay else 'y'
    figure.add_scatter(x=-profile.lag, y=profile['ρ'], yaxis=axis, mode='lines',
                       line=dict(color=colors['down'], dash='dash'), name='Spearman ρ',
                       customdata=profile['count'], connectgaps=False,
                       hovertemplate='相對棒數 %{x}<br>Spearman ρ %{y:+.4f}<br>有效交易 %{customdata}<extra></extra>')
    figure.add_scatter(x=[-int(best.lag)], y=[best['ρ']], yaxis=axis, name='最強相關棒',
                       mode='markers', marker=dict(symbol='diamond', size=8, color=colors['down']),
                       customdata=[int(best['count'])],
                       hovertemplate='最強相關棒 %{x}<br>Spearman ρ %{y:+.4f}<br>有效交易 %{customdata}<extra></extra>')
    if overlay:
        figure.update_layout(yaxis2=dict(title='Spearman ρ', range=[-1, 1], side='right',
                                         overlaying='y', showgrid=False, automargin=True))
    else:
        figure.update_yaxes(title='Spearman ρ', range=[-1, 1])
    return True


def separate_lag_chart(profiles, fields, ranking_event, colors):
    options = [field for field in fields if field in profiles and profiles[field]['ρ'].notna().any()]
    if not options:
        return
    with st.expander('逐棒相關係數', expanded=True):
        field = remembered_widget(st.selectbox, '逐棒相關圖的特徵', options, key='trade_feature_lag_field')
        figure = go.Figure()
        add_lag_trace(figure, profiles[field], colors)
        axis = '相對進場 K 棒' if ranking_event == 'open_Time' else '相對出場 K 棒'
        figure.update_layout(title=field, xaxis_title=axis, hovermode='x unified', showlegend=False)
        styled_chart(figure, 'trade_feature_lag_chart', colors, 260)


def show_paths(bars, trades, fields, colors, profiles, ranking_event, count):
    required = {'open_Time', 'close_Time'}
    if trades.empty or not fields or not required.issubset(trades):
        return
    if len(trades) == 1:
        moments = pd.to_datetime([trades.iloc[0].open_Time, trades.iloc[0].close_Time], errors='coerce')
        moments = local_times(moments)
        if moments.isna().any() or moments[1] < moments[0] or bars.times.empty:
            st.info('這筆交易缺少可用進出場時間。')
            return
        if moments[0] > bars.times[-1] or moments[1] < bars.times[0]:
            st.info('所選 KBar 無法涵蓋這筆交易。')
            return
        start = bars.times.searchsorted(moments[0], 'left')
        stop = bars.times.searchsorted(moments[1], 'right')
        frame, frequency = overview_bars(bars.frame.iloc[max(0, start-1):stop+1], fields)
        frame['Time'] = local_times(frame.Time)
        markers = trades.assign(open_Time=moments[:1], close_Time=moments[1:])
        if not {'entry_price', 'exit_price'}.issubset(markers) or markers[['entry_price', 'exit_price']].isna().any().any():
            markers = None
        if frequency:
            st.caption(f'此筆持倉較長，圖表以 {frequency} 彙整。')
        figure = build_chart(frame, fields, markers, compress_gaps=True)
        if markers is None:
            for moment in moments:
                figure.add_vline(x=moment, line_dash='dot')
        styled_chart(figure, 'trade_feature_single_path', colors)
        separate_lag_chart(profiles, fields, ranking_event, colors)
        return
    st.markdown('**整批交易特徵走勢**', help=PATH_HELP)
    anchors = {'以出場對齊': 'close_Time', '以進場對齊': 'open_Time', '依持倉進度對齊': 'holding'}
    default_index = 1 if ranking_event == 'open_Time' else 0
    mode = remembered_widget(st.selectbox, '對齊方式', list(anchors), index=default_index, key='trade_feature_align')
    event = anchors[mode]
    full = event == 'holding'
    overlay = event == ranking_event
    include_before = event == 'open_Time' and overlay
    x_label = '持倉進度（％）' if full else '相對 K 棒'
    axis_hint = ('以 0% 代表進場、100% 代表出場。' if full else
                 '第 0 棒為對齊點。負值是對齊點之前，正值是之後。')
    st.caption(f'共 {len(trades):,} 筆交易。線為中位數，色帶為第 25～75 百分位。{axis_hint}')
    for index, field in enumerate(fields):
        path = bars.aligned(trades, field, event, count, include_before=include_before)
        if path.empty or not path['count'].any():
            st.caption(f'{field} 缺少可對齊的資料。')
            continue
        figure = go.Figure()
        figure.add_scatter(x=path.offset, y=path.q25, mode='lines', line_width=0, hoverinfo='skip', showlegend=False)
        figure.add_scatter(x=path.offset, y=path.q75, mode='lines', line_width=0, fill='tonexty',
                           fillcolor=colors['selected'], hoverinfo='skip', showlegend=False)
        figure.add_scatter(x=path.offset, y=path['median'], mode='lines', line_color=colors['accent'],
                           name='中位數', customdata=path['count'],
                           hovertemplate=x_label+' %{x}<br>%{y:,.5~f}<br>有效交易 %{customdata}<extra></extra>')
        figure.add_vline(x=0, line_dash='dot', line_color=colors['border'])
        has_rho = overlay and add_lag_trace(figure, profiles.get(field), colors, overlay=True)
        figure.update_layout(title=field, xaxis_title=x_label, yaxis_title='特徵值',
                             showlegend=has_rho, hovermode='x unified')
        styled_chart(figure, f'trade_feature_aligned_{index}', colors, 300)
    if not overlay:
        separate_lag_chart(profiles, fields, ranking_event, colors)


def render_trade_features(data, filtered, selected, specification, market_controls):
    st.subheader('特徵關聯', help='依選定的進場或出場前取樣方式計算排名。出場前取樣適合回顧交易，若用來設計新規則，須用當下可取得的資料重新回測。')
    source = 'KBars_'+data['mode']
    scales = data.get(source, {})
    if not scales:
        st.info('此回測快照缺少同一模式的 KBar，無法分析特徵。')
        return
    source_column, scale_column, product_column = market_controls or st.columns(3, vertical_alignment='bottom')
    source_column.selectbox('資料集', [source], disabled=True, key='trade_feature_source')
    metadata = data.get('metadata') or {}
    primary = (metadata.get('positions') or {}).get('primary_scale')
    # Same widget keys as the chart view, so period and product carry across both tabs.
    scale = remembered_widget(scale_column.selectbox, 'K 線週期', list(scales), key=f'kbar_scale-{source}',
                              index=list(scales).index(primary) if primary in scales else 0)
    raw = scales[scale]
    products = list(raw.name.dropna().unique()) if 'name' in raw else []
    if 'name' in filtered and not filtered.empty:
        in_trades = set(filtered.name.dropna())
        products = [product for product in products if product in in_trades]
    name = remembered_widget(product_column.selectbox, '商品', products, key=f'kbar_product-{source}-{scale}') if products else None
    if 'name' in raw and name is None:
        st.info('目前資料沒有與篩選交易對應的商品。')
        return
    filtered = focus_instrument(filtered, name)
    selected = focus_instrument(selected, name) if selected is not None else filtered.iloc[:0]
    if filtered.empty:
        st.info('目前交易篩選條件沒有符合的紀錄。')
        return
    fields = feature_columns(raw)
    if not fields:
        st.info('這個 KBar 週期沒有可分析的數值特徵。')
        return
    token = data.get('_bars_identity') or data['created_at']
    try:
        bars = indexed_bars(token, source, scale, name, raw)
    except ValueError as error:
        st.error(str(error))
        return
    a, b, c = st.columns(3, gap='small', vertical_alignment='bottom')
    scope = remembered_widget(a.selectbox, '統計母體', ['全部篩選結果', '僅左側選取交易'], key='trade_feature_scope')
    target = TARGETS[remembered_widget(b.selectbox, '分析目標', list(TARGETS), key='trade_feature_target')]
    timing = remembered_widget(c.selectbox, '特徵取樣', ['進場時已知', '出場前'], key='trade_feature_time')
    declared = declared_features((metadata.get('strategy_version') or {}).get('source'))
    declarations = [field for field in fields if field in declared]
    a, b, c = st.columns(3, gap='small', vertical_alignment='bottom')
    range_options = ['全部數值特徵', '策略 Features'] if declarations else ['全部數值特徵']
    field_scope = remembered_widget(a.selectbox, '特徵欄位範圍', range_options, key='trade_feature_fields')
    fields = declarations if field_scope == '策略 Features' else fields
    limit = remembered_widget(b.number_input, '各顯示幾個特徵', 1, len(fields), min(5, len(fields)),
                              key='trade_feature_limit', help='最高／最低各顯示這個數量，上限為可用特徵欄位數。')
    order = remembered_widget(c.selectbox, '排名依據', ['|ρ|', 'Spearman ρ'], key='trade_feature_order',
                              help='|ρ| 排關聯強弱，保留 ρ 正負。改用 Spearman ρ 可看最正與最負。')
    shift_slot, count_slot = st.columns(2, gap='small', vertical_alignment='bottom')
    lag = (remembered_widget(shift_slot.number_input, '出場前幾根 K 棒', 1, 500, 1, key='trade_feature_lag')
           if timing == '出場前' else 0)
    event = 'close_Time' if lag else 'open_Time'
    search_bars = remembered_widget(count_slot.number_input, '逐棒搜尋範圍（K 棒）', 1, 500, 30,
                                    key='trade_feature_bars',
                                    help='進場時已知從第 0 棒起算，包含以前的棒；出場前從前 1 棒起算，限在持倉期間。')
    cohort = filtered if scope == '全部篩選結果' else selected
    display_trades = selected if not selected.empty else cohort
    reason = None
    if target == 'exit' and 'close_reason' in cohort and not cohort.empty:
        reasons = cohort.close_reason.dropna().unique().tolist()
        if reasons:
            reason = remembered_widget(st.selectbox, '目標出場條件', reasons, key='trade_feature_exit')
            reference = focus_instrument(data['Records'].reset_index(drop=True), name)
            cohort = exit_comparison(reference, cohort, reason, specification)
            st.caption('目標組為指定出場條件。對照組沿用同商品、方向、進場原因及左側其他 AND 篩選條件；OR 篩選時以目前母體內的其他出場作對照。')
    if not bars.exact:
        st.caption('此快照缺少 tTime，取樣採用嚴格早於該事件的 Time。')
    ranking, samples, outcome, profiles = pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), {}
    if event in cohort and not cohort.empty:
        samples = bars.snapshots(cohort, fields, event, lag)
        st.caption(f'{len(samples):,}／{len(cohort):,} 筆交易已對齊特徵列。各欄的有效筆數另列於表中。')
        outcome = trade_target(cohort, target, reason)
        ranking = rank_features(samples, outcome, binary=target in ('win', 'exit'))
        timestamps = cohort[[column for column in ('open_Time', 'close_Time') if column in cohort]]
        profiles = cached_lag_profiles(token, source, scale, name, timestamps, tuple(fields), event,
                                       outcome, search_bars, bars)
        if not ranking.empty:
            label = '出場前最有效K棒數' if event == 'close_Time' else '進場前最有效K棒數'
            ranking = ranking.merge(best_lag_columns(profiles, label), on='特徵', how='left')
    percentiles = trade_percentiles(bars, display_trades, filtered, fields, event, lag)
    lines = chosen_features(ranking, percentiles, fields, limit, order)
    from trade_view_links import link_row, plot_on_chart, plotted_indicators
    link_row('feature_plot_links', '畫到 K 線副圖：', lines, plot_on_chart, '＋ {}', done=plotted_indicators())
    colors = palette(st.session_state.get('studio_appearance', 'light'))
    show_paths(bars, display_trades, lines, colors, profiles, event, search_bars)
    comparison_distribution(samples, outcome, lines, target, reason, colors)
