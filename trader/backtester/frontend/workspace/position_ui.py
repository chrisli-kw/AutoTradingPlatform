"""Trades view: position episodes, excursions and what made one position win or lose."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import dataframe, palette


def _costs(data):
    from result_statistics import record_equity
    equity = record_equity(data)
    if equity:
        return dict(equity['costs']), True
    from preferences import load_evaluation
    costs = dict(load_evaluation()['costs'])
    costs['point_value'] = costs['point_value'] or 1.
    return costs, False


def _primary_bars(data):
    frames = data.get('KBars_'+data.get('mode', 'short')) or {}
    scale = ((data.get('metadata') or {}).get('positions') or {}).get('primary_scale')
    return frames.get(scale) if scale in frames else next(iter(frames.values()), None)


def _path_chart(path, episode, rows, colors):
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=path.time, y=path.best, mode='lines', line=dict(width=0), showlegend=False,
                                hoverinfo='skip'))
    figure.add_trace(go.Scatter(x=path.time, y=path.worst, mode='lines', line=dict(width=0), fill='tonexty',
                                fillcolor='rgba(127,127,127,.18)', name='K 棒高低區間', hoverinfo='skip'))
    figure.add_trace(go.Scatter(x=path.time, y=path.close, mode='lines', name='持倉損益（收盤計價）',
                                line=dict(color=colors['accent'], width=2), hovertemplate='%{y:,.0f}<extra>損益</extra>'))
    figure.add_hline(y=0, line=dict(color=colors['border'], width=1))
    for label, column, symbol, color in (('進場／加碼', 'open_Time', 'triangle-up', '#06b6d4'),
                                          ('出場', 'close_Time', 'triangle-down', '#f59e0b')):
        times = pd.to_datetime(rows[column]).drop_duplicates()
        values = path.set_index('time').close.reindex(times, method='nearest') if len(path) else []
        figure.add_trace(go.Scatter(x=times, y=values, mode='markers', name=label,
                                    marker=dict(symbol=symbol, size=10, color=color)))
    figure.add_hline(y=episode['可達MFE'], line=dict(color=colors['up'], dash='dot', width=1),
                     annotation_text=f"可達 MFE {episode['可達MFE']:,.0f}", annotation_position='top left')
    figure.add_hline(y=episode['MAE'], line=dict(color=colors['down'], dash='dot', width=1),
                     annotation_text=f"MAE {episode['MAE']:,.0f}", annotation_position='bottom left')
    figure.update_layout(height=280, margin=dict(l=56, r=12, t=8, b=28), paper_bgcolor=colors['surface'],
                         plot_bgcolor=colors['surface'], font=dict(color=colors['muted'], size=11), hovermode='x unified',
                         legend=dict(orientation='h', x=0, y=1.12, bgcolor='rgba(0,0,0,0)'))
    figure.update_xaxes(gridcolor=colors['grid'])
    figure.update_yaxes(gridcolor=colors['grid'], tickformat=',.0f')
    return figure


def _decomposition(episode, colors):
    parts = [('基礎倉', episode['基礎倉損益']), ('加碼', episode['加碼損益']), ('成本', -episode['成本'])]
    figure = go.Figure(go.Waterfall(x=[label for label, _ in parts]+['淨損益'], y=[value for _, value in parts]+[0],
                                    measure=['relative']*len(parts)+['total'], texttemplate='%{y:,.0f}',
                                    increasing=dict(marker=dict(color=colors['up'])),
                                    decreasing=dict(marker=dict(color=colors['down'])),
                                    totals=dict(marker=dict(color=colors['accent']))))
    figure.update_layout(height=220, margin=dict(l=48, r=8, t=8, b=28), paper_bgcolor=colors['surface'],
                         plot_bgcolor=colors['surface'], font=dict(color=colors['muted'], size=11), showlegend=False)
    figure.update_yaxes(gridcolor=colors['grid'], tickformat=',.0f')
    return figure


def render_positions(data, filtered_trades, selected):
    from episodes import assign_episodes, build_episodes, condition_summary
    from filters import remembered_widget
    from viewer_cache import run_analysis
    colors = palette(st.session_state.get('studio_appearance', 'light'))
    records, bars = data.get('Records'), _primary_bars(data)
    if records is None or records.empty:
        st.caption('這筆紀錄沒有交易。')
        return
    if bars is None:
        st.info('這筆紀錄沒有可用的 KBar，無法計算持倉期間的 MFE／MAE。')
        return
    costs, stored = _costs(data)
    key = ('position-episodes', tuple(sorted((name, value) for name, value in costs.items() if isinstance(value, (int, float)))))
    episodes, ids = run_analysis(data, key, lambda: (build_episodes(records, bars, costs)[0], assign_episodes(records)[0]))
    st.caption('以「空手 → 建倉 → 加碼 → 分批出場 → 空手」為一筆持倉。損益含成本（'
               + (f"每點 {costs['point_value']:,.0f}，手續費 {costs.get('fee', 0):,.0f}/口，滑價 {costs.get('slippage', 0):,.1f} 點"
                  if stored else '此紀錄未保存成本設定，沿用目前設定') + '）。MFE 用 K 棒高點，'
               '「可達 MFE」用收盤價計價：策略只在每根 K 棒開盤決策，拿不到盤中最高點。')
    visible = set(ids.loc[filtered_trades.index.intersection(ids.index)]+1) if filtered_trades is not None else set(episodes['持倉'])
    shown = episodes.loc[episodes['持倉'].isin(visible)]
    with st.container(key='position_conditions', border=True):
        st.markdown('**進場條件 · 持倉層級**')
        st.caption('「回吐」是可達 MFE 減實際淨損益；「曾獲利卻虧損」是持倉期間收盤計價曾為正、最後卻虧損出場的比例。')
        dataframe(condition_summary(shown), key='position_condition_table', hide_index=True, use_container_width=True)
    with st.container(key='position_list', border=True):
        st.markdown(f'**持倉列表** · {len(shown):,} 筆')
        dataframe(shown.drop(columns=['name']).sort_values('開始', ascending=False), key='position_table',
                  hide_index=True, use_container_width=True, sticky_header=True, height=260)
    if shown.empty:
        return
    labels = {int(row['持倉']): f"#{int(row['持倉'])} · {pd.Timestamp(row['開始']):%Y-%m-%d %H:%M} · {row['進場條件']} · {row['淨損益']:,.0f}"
              for _, row in shown.sort_values('開始', ascending=False).iterrows()}
    choices = list(labels)
    if selected is not None and not selected.empty:
        linked = ids.loc[selected.index.intersection(ids.index)]
        if len(linked):
            st.session_state.setdefault('_filter_widget_drafts', {})['position_selected'] = int(linked.iloc[0])+1
    number = remembered_widget(st.selectbox, '檢視持倉', choices, format_func=labels.get, key='position_selected')
    episode = shown.loc[shown['持倉'] == number].iloc[0]
    rows = records.loc[ids == number-1]
    with st.container(key='position_detail', border=True):
        efficiency = lambda name: '—' if pd.isna(episode[name]) else f"{episode[name]:.2f}"
        metrics = st.columns(6, gap='small')
        for column, (label, value, note) in zip(metrics, (
                ('淨損益', f"{episode['淨損益']:,.0f}", '扣成本後的實現損益。'),
                ('可達 MFE', f"{episode['可達MFE']:,.0f}", '持倉期間以收盤價計價的最大帳面獲利（含已實現部分）。'),
                ('MAE', f"{episode['MAE']:,.0f}", '持倉期間以 K 棒低點（空單為高點）計價的最大帳面虧損。'),
                ('回吐', f"{episode['回吐']:,.0f}", '可達 MFE 減淨損益：曾經有、最後沒拿到的獲利。'),
                ('進場效率', efficiency('進場效率'), '(期間高點−首筆進場價)/(高−低)。1 代表買在持倉期間的最低點。'),
                ('出場效率', efficiency('出場效率'), '(平均出場價−低點)/(高−低)。1 代表賣在持倉期間的最高點。'))):
            column.metric(label, value, help=note)
        path = run_analysis(data, key+('path', number),
                            lambda: build_episodes(rows, bars, costs, paths=True)[1].get(1, pd.DataFrame()))
        chart, waterfall = st.columns([2.2, 1], gap='small')
        if not path.empty:
            chart.plotly_chart(_path_chart(path, episode, rows, colors), theme=None, use_container_width=True,
                               key='position_path_chart', config={'displayModeBar': False})
        waterfall.plotly_chart(_decomposition(episode, colors), theme=None, use_container_width=True,
                               key='position_waterfall', config={'displayModeBar': False})
        st.caption(f"加碼 {episode['加碼次數']} 次 · 最大 {episode['最大口數']:,.0f} 口 · 到 MFE {episode['到MFE分鐘']:,.0f} 分鐘 · "
                   f"到 MAE {episode['到MAE分鐘']:,.0f} 分鐘 · 持倉 {episode['持倉分鐘']:,.0f} 分鐘 · 出場：{episode['出場條件']}")
        st.caption('解讀：回吐大、出場效率低，代表出場條件太慢；MAE 深但最後獲利，代表靠加碼或扛單撐過來，'
                   '實盤要確認資金撐得住；到 MAE 的時間很短，代表進場時機偏早。右側瀑布圖拆出基礎倉、加碼與成本各貢獻多少。')
        _peer_section(data, episodes, ids, records, episode, bars)


def _peer_section(data, episodes, ids, records, episode, bars):
    from episodes import entry_snapshot, feature_fields, peer_differences
    from trade_features import declared_features
    from viewer_cache import run_analysis
    peers = episodes.loc[episodes['進場條件'] == episode['進場條件']]
    with st.expander(f"與同條件（{episode['進場條件']}）的持倉比較 · {len(peers):,} 筆", expanded=False):
        st.caption('列出本筆進場時的特徵落在同條件獲利組的哪裡，並依獲利組與虧損組的差異排序。'
                   '這只是假設的線索：特徵多、同條件筆數少時，極端值常是巧合。要把它變成條件前，'
                   '請在全部交易與滾動評估上驗證，不要只為了排除這一筆而加條件。')
        if len(peers) < 10:
            st.caption('同條件持倉少於 10 筆，不做比較。')
            return
        source = ((data.get('metadata') or {}).get('strategy_version') or {}).get('source')
        fields = feature_fields(bars, declared_features(source))
        snapshots = run_analysis(data, ('position-snapshots',), lambda: entry_snapshot(
            bars, episodes['開始'], episodes['name'].tolist() if 'name' in episodes else None))
        frame = snapshots.loc[peers.index] if len(snapshots) == len(episodes) else snapshots.iloc[0:0]
        current = snapshots.loc[episode.name] if episode.name in snapshots.index else pd.Series(dtype=float)
        table = peer_differences(current, frame.reset_index(drop=True), peers['淨損益'].reset_index(drop=True), fields)
        if table.empty:
            st.caption('同條件的獲利或虧損組各少於 5 筆，或沒有可比較的特徵。')
            return
        dataframe(table, key='position_peer_table', hide_index=True, use_container_width=True)
