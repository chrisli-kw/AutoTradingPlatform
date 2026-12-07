"""Result navigation, per-tool score evidence, and persistent aggregate weights."""
from hashlib import sha256
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from filters import remembered_widget
from research_scores import AXES, DEFAULT_WEIGHTS, aggregate_scores
from ui import dataframe, palette, style_figure
from weight_editor import saved_weights, weight_editor


def score_lines(score):
    return [score['evidence'], *(f'{label} {points:.1f}／{maximum:g}' for label, points, maximum in score['parts'])]


def radar_figure(scores, appearance):
    colors = palette(appearance)
    angles = np.arange(len(AXES))*2*np.pi/len(AXES)
    horizontal, vertical = np.sin(angles), np.cos(angles)
    figure = go.Figure()
    for level in (25, 50, 75, 100):
        figure.add_trace(go.Scatter(x=np.r_[horizontal, horizontal[0]]*level, y=np.r_[vertical, vertical[0]]*level,
                                    mode='lines', line=dict(color=colors['border'], width=1), hoverinfo='skip'))
        figure.add_annotation(x=3, y=level, text=str(level), showarrow=False, xanchor='left',
                              yanchor='bottom', font=dict(size=10, color=colors['muted']))
    for x, y in zip(horizontal, vertical):
        figure.add_shape(type='line', x0=0, y0=0, x1=x*100, y1=y*100, layer='below',
                         line=dict(color=colors['border'], width=1))
    scores_array = np.array([np.nan if score['value'] is None else score['value'] for score in scores])
    available = np.flatnonzero(np.isfinite(scores_array))
    figure.add_trace(go.Scatter(x=np.r_[horizontal*scores_array, horizontal[0]*scores_array[0]],
                                y=np.r_[vertical*scores_array, vertical[0]*scores_array[0]],
                                mode='lines+markers' if len(available) >= 3 else 'markers',
                                line=dict(color=colors['accent'], width=2),
                                marker=dict(size=6), fill='toself' if np.isfinite(scores_array).all() else 'none',
                                hoverinfo='skip'))
    if len(available) >= 3:
        bridge_x, bridge_y = [], []
        for current, following in zip(available, np.roll(available, -1)):
            if (following-current) % len(AXES) > 1:
                bridge_x.extend([horizontal[i]*scores_array[i] for i in (current, following)]+[None])
                bridge_y.extend([vertical[i]*scores_array[i] for i in (current, following)]+[None])
        if bridge_x:
            figure.add_trace(go.Scatter(x=bridge_x, y=bridge_y, mode='lines',
                                        line=dict(color=colors['muted'], width=1.5, dash='dash'),
                                        hoverinfo='skip'))
    descriptions = []
    for axis, score in zip(AXES, scores):
        value = f'{score["value"]:.1f}／100' if score['value'] is not None else 'N/A'
        descriptions.append('<b>'+escape(axis)+' · '+value+'</b><br>'+'<br>'.join(map(escape, score_lines(score))))
    labels = [axis if score['value'] is not None else axis+'<br>N/A' for axis, score in zip(AXES, scores)]
    label_colors = [colors['foreground'] if score['value'] is not None else colors['muted'] for score in scores]
    figure.add_trace(go.Scatter(x=horizontal*120, y=vertical*120, mode='markers+text', text=labels,
                                textposition='middle center', marker=dict(size=55, opacity=.001),
                                customdata=descriptions, hovertemplate='%{customdata}<extra></extra>',
                                textfont=dict(color=label_colors, size=13)))
    figure.update_layout(height=425, showlegend=False, margin=dict(t=20, b=20, l=16, r=16),
                         dragmode=False, hovermode='closest', hoverdistance=28)
    figure.update_xaxes(visible=False, range=[-150, 150], fixedrange=True)
    figure.update_yaxes(visible=False, range=[-133, 133], fixedrange=True, scaleanchor='x', scaleratio=1)
    return style_figure(figure, appearance)


def render_score(score):
    with st.container(key='research_tool_score', border=True):
        if score['value'] is None:
            st.markdown('**工具評分**')
            st.info('N/A · '+score['evidence'])
        else:
            headline, evidence = st.columns([1.25, 7], gap='small', vertical_alignment='center')
            headline.metric('得分', f'{score["value"]:.1f}／100', label_visibility='collapsed')
            evidence.markdown('**工具評分**')
            evidence.caption(score['evidence'])
            evidence.caption(' · '.join(score_lines(score)[1:]))


def _weight_scope():
    return 'field-research-weights:'+sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()


def _saved_weights():
    """Current weights without rendering the weight controls."""
    return saved_weights(_weight_scope(), DEFAULT_WEIGHTS)


def _weights():
    return weight_editor(_weight_scope(), AXES, DEFAULT_WEIGHTS, 'research')


def render_aggregate(scores, appearance):
    with st.container(key='research_weights_heading'):
        st.markdown('**綜合評估結果**')
        weights = _weights()
    value, coverage, normalized = aggregate_scores(scores, weights)
    total, covered, state = st.columns(3)
    total.metric('綜合評分', f'{value:.1f}／100' if value is not None else 'N/A')
    covered.metric('原始權重覆蓋', f'{coverage:.1f}%')
    state.metric('樣本外驗證', '探索' if scores[6]['value'] is None else f'{scores[6]["value"]:.1f}／100')
    if scores[6]['value'] is None:
        st.caption('樣本外證據不足，本批綜合結果適合用於探索。')
    st.caption('解讀：綜合評分是八項工具得分依權重加權平均（N/A 項目不計入，原始權重覆蓋為有分數項目的權重比例）。'
               '分數高代表這個欄位與後續報酬的關係在分位、時間與樣本外都較一致，值得做成進出場條件；'
               '「樣本外驗證」低而其他項高時，多半是過擬合，請以樣本外與時間穩定為主要依據。')
    table = pd.DataFrame({'工具': AXES, '得分': [f'{item["value"]:.1f}' if item['value'] is not None else 'N/A' for item in scores],
                          '權重': [f'{weight:.2f}%' for weight in normalized]})
    from research_ui import result_pair, table_min_width
    chart_column, table_column = result_pair(table_min_width([table]))
    with chart_column:
        st.plotly_chart(radar_figure(scores, appearance), key='field-research-radar', theme=None, use_container_width=True,
                        config={'displayModeBar': False})
        count = sum(score['value'] is not None for score in scores)
        if 3 <= count < len(scores):
            st.caption('虛線跨過未評分的軸，供閱讀輪廓。N/A 不納入評分。')
        elif count < 3:
            st.caption('有效評分少於三項，雷達圖僅標出可用數值。')
    with table_column:
        dataframe(table, key='field-research-weights-summary', use_container_width=True, hide_index=True)

def render_batch_results(expected_identity, status_slot):
    from research_ui import TOOLS, render_tool_result

    batch = st.session_state.get('_research_batch_result')
    if batch is None:
        with status_slot.container():
            st.subheader('分析結果')
            st.info('完成左側設定後，點「套用區間並分析」執行全部工具。')
        return
    status_slot.empty()
    config, identity, key = (batch[name] for name in ('config', 'identity', 'key'))
    with st.container(key='research_result_heading'):
        st.markdown('**分析結果** <code>'+escape(config['field'])+'</code>', unsafe_allow_html=True)
        status = '同一批八項分析' if identity == expected_identity else '上次完成的分析 · 套用設定後更新'
        st.caption(f'{config["start"]} ～ {config["end"]} · {status}')
    if identity != expected_identity:
        # Settings moved on since this batch ran: say so above the result and offer the re-run here.
        with st.container(key='research_stale_bar'):
            text, action = st.columns([4, 1.2], vertical_alignment='center')
            text.markdown(f'設定已變更，下方仍是上次（<code>{escape(config["field"])}</code>）的結果。', unsafe_allow_html=True)
            action.button('重新分析', key='research_stale_rerun', type='primary', use_container_width=True,
                          on_click=lambda: st.session_state.update({'_study_apply:'+key: True}))
        st.markdown('<style>.st-key-research_result_content{opacity:.55}</style>', unsafe_allow_html=True)
    summary = '綜合評估結果'
    labels = {name: label for name, label in zip(AXES, ('欄位分布', '分位與報酬', '進場比較', '時間穩定性',
                                                '相關與落後', 'MAE／MFE', '樣本外驗證', '條件與報酬'))}
    scores = {name: score.get('value') for name, score in zip(AXES, batch['scores'])}
    weights_value = aggregate_scores(batch['scores'], _saved_weights())[0]

    def tab_label(value):
        # Each tab carries its score, so a weak tool stands out before it is opened.
        score = weights_value if value == summary else scores.get(value)
        return labels.get(value, value)+(f' · {score:.0f}' if isinstance(score, (int, float)) else ' · N/A')

    # Tools form a scored list beside the result; a narrow pane folds the list back into a row of pills.
    with st.container(key='research_result_layout'):
        # Containers, not columns: the result itself already uses one level of nested columns.
        with st.container(key='research_result_tabs'):
            section = remembered_widget(st.radio, '分析結果分頁', [summary, *AXES], horizontal=False,
                                        format_func=tab_label,
                                        label_visibility='collapsed', key='field-research-result-section')
        with st.container(key='research_result_content'):
            _render_section(section, summary, batch, config, identity, key, expected_identity)


def _render_section(section, summary, batch, config, identity, key, expected_identity):
    from research_ui import TOOLS, render_tool_result
    if section == summary:
        with st.container(key='research_result_card', border=True):
            render_aggregate(batch['scores'], st.session_state.get('studio_appearance', 'light'))
        return
    index = AXES.index(section)
    result = batch['results'][index]
    detail_identity = f'{identity}-{index}'
    stale = identity != expected_identity
    with st.container(key='research_result_card', border=True):
        render_tool_result(result, batch['bars'], dict(config, tool=TOOLS[index]), detail_identity, key,
                           show_timeline=index == 0 and not stale, compact=True)
    if index == 0:
        with st.expander('取出本次篩選的原始欄位資料'):
            if st.button('產生完整篩選資料 CSV', key='batch-research-csv'):
                csv_data = batch['bars'].loc[batch['included']].to_csv(index=False).encode('utf-8-sig')
                st.session_state['_research_batch_csv'] = (identity, csv_data)
            download = st.session_state.get('_research_batch_csv')
            if download and download[0] == identity:
                st.download_button('下載篩選資料 CSV', download[1], 'research-observations.csv', 'text/csv')
    render_score(batch['scores'][index])
