"""Result navigation, per-tool score evidence, and persistent aggregate weights."""
from hashlib import sha256
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from filters import remembered_widget
from preferences import load_filter_preferences, save_filter_preferences
from research_scores import AXES, DEFAULT_WEIGHTS, aggregate_scores, balance_weights
from ui import dataframe, palette, style_figure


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


def _weights():
    scope = 'field-research-weights:'+sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()
    draft_key = '_' + scope + ':balanced'
    if draft_key not in st.session_state:
        saved = load_filter_preferences(scope).get('weights', [])
        valid = isinstance(saved, list) and len(saved) == len(AXES) and all(
            type(value) in (int, float) and 0 <= value <= 100 for value in saved)
        st.session_state[draft_key] = balance_weights(saved if valid else DEFAULT_WEIGHTS)
    draft = st.session_state[draft_key]
    number_keys = [scope+':balanced:number:'+str(index) for index in range(len(AXES))]
    slider_keys = [scope+':balanced:slider:'+str(index) for index in range(len(AXES))]

    def set_weights(weights):
        draft[:] = weights
        for number, slider, value in zip(number_keys, slider_keys, draft):
            st.session_state[number] = float(value)
            st.session_state[slider] = float(value)

    def set_weight(index, value):
        if value is None:
            set_weights(draft)
        else:
            set_weights(balance_weights(draft, index, value))

    def change(index, source):
        set_weight(index, st.session_state[source])

    def step(index, amount):
        set_weight(index, draft[index]+amount)

    def reset():
        set_weights(DEFAULT_WEIGHTS)

    with st.popover('評分權重'), st.container(key='research_weights_panel'):
        with st.container(key='research_weight_help'):
            st.markdown('**權重總和 100.00%**\n\n調整一項，其餘權重會按比例分配。')
        for index, name in enumerate(AXES):
            numeric, sliding = number_keys[index], slider_keys[index]
            st.session_state.setdefault(numeric, float(draft[index]))
            st.session_state.setdefault(sliding, float(draft[index]))
            with st.container(key=f'research_weight_row_{index}'):
                label, less, track, more, entry = st.columns([1.3, .35, 2, .35, 1], gap='small',
                                                             vertical_alignment='center')
                label.markdown(name)
                less.button('−', key=scope+f':less:{index}', on_click=step, args=(index, -1),
                            disabled=draft[index] <= 0, help=f'{name}權重減少 1')
                track.slider(name+'權重滑桿', 0., 100., step=.01, format='%.2f', key=sliding,
                             label_visibility='collapsed', on_change=change, args=(index, sliding))
                more.button(r'\+', key=scope+f':more:{index}', on_click=step, args=(index, 1),
                            disabled=draft[index] >= 100, help=f'{name}權重增加 1')
                entry.number_input(name, min_value=0., max_value=100., step=.01, format='%.2f',
                                   value=None, key=numeric, label_visibility='collapsed',
                                   on_change=change, args=(index, numeric))
        reset_column, save_column = st.columns(2, gap='small', vertical_alignment='center')
        reset_column.button('恢復預設', on_click=reset, key=scope+':reset')
        if save_column.button('儲存權重', key=scope+':save', type='primary'):
            try:
                save_filter_preferences(scope, {'weights': list(draft)})
                st.toast('評分權重已儲存')
            except OSError as error:
                st.error(f'權重儲存失敗：{error}')
    return draft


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
    table = pd.DataFrame({'工具': AXES, '得分': [f'{item["value"]:.1f}' if item['value'] is not None else 'N/A' for item in scores],
                          '權重': [f'{weight:.2f}%' for weight in normalized]})
    with st.container(key='research_result_pair'):
        chart_column, table_column = st.columns([5.5, 4.5], gap='small')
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
    summary = '綜合評估結果'
    labels = {name: label for name, label in zip(AXES, ('欄位分布', '分位與報酬', '進場比較', '時間穩定性',
                                                '相關與落後', 'MAE／MFE', '樣本外驗證', '條件與報酬'))}
    with st.container(key='research_result_tabs'):
        section = remembered_widget(st.radio, '分析結果分頁', [summary, *AXES], horizontal=True,
                                    format_func=lambda value: labels.get(value, value),
                                    label_visibility='collapsed', key='field-research-result-section')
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
