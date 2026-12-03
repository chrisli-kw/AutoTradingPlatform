"""On-demand, bounded-memory research views for the existing KBar workspace."""
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from research import (research_frame, local_times, finite, selection_mask, describe, density,
                      entry_samples, forward_samples, quantile_report, time_stability,
                      lag_relationship, excursions, walk_forward, conditional_returns)
from ui import dataframe, palette, style_figure
from chart_controls import chart_controls

TOOLS = ['欄位分布與 describe', '分位數與後續報酬', '進場樣本比較', '時間穩定性',
         '相關性與落後分析', 'MAE／MFE 與持倉時間', '滾動樣本外驗證', '多欄位條件與後續報酬']
SCOPES = {'區間內全部 K 棒': 'all', '進場訊號 K 棒（去重）': 'entry', '選取交易時段（聯集）': 'trades'}
TOOL_HELP = dict(zip(TOOLS, [
    '觀察單一欄位的分布、集中與離散程度。describe 使用全部有效資料；KDE 是平滑後的密度估計，箱型圖可辨識離群值，ECDF 回答低於某門檻的資料比例。',
    '把研究欄位依分位數分組，比較每組在後續 N 根原始 K 棒後的平均報酬、勝率與樣本數。屬探索結果，不代表樣本外獲利。',
    '比較全部母體、進場與獲利／虧損進場時的欄位分布。同一訊號先去重；依指標實際可取得時間對齊，避免使用未來資料。',
    '按年、月或盤中時段比較欄位分位數，以及每月後續報酬。可觀察指標的分布漂移與規則是否只在特定時期有效。',
    'Spearman 衡量單調關係，範圍為 -1 到 1。配對筆數表顯示可靠度；正落後棒數代表用較早的主欄位對照現在的另一欄位。相關不等於因果。',
    'MAE 為持倉期間最大不利變動，MFE 為最大有利變動。僅使用完整落在持倉中的 K 棒，不假定同一根內高低價的先後。',
    '每輪只用訓練區間選分位規則，再驗證下一段未見資料；跨入測試區的訓練標籤會剔除。對照測試基準與成本敏感度，判斷是否過度擬合。',
    '用下拉條件或手動算式選出訊號，再比較 5／60／120 等根數的後續報酬與同母體基準。N 根依原始時間序列計數；樣本可能重疊。',
]))
RESULT_HELP = {
    'describe': 'count 為有效筆數；mean／std 為平均／標準差；25%、50%、75% 為四分位數。與缺失／非有限筆數一起判讀，避免只看平均值。',
    '直方圖＋KDE': '柱高與曲線都是密度，不是交易筆數或勝率。多個峰可能代表不同市場狀態；頻寬越大曲線越平滑。',
    '箱型圖 · 1.5 × IQR': '箱體是第 25～75 百分位，中線是中位數；鬚線延伸至 1.5 倍四分位距內的最遠資料。鬚外為離群值，不一定是錯誤資料。',
    'ECDF 累積分布': 'X 為指標數值、Y 為小於等於該數值的比例。可用 ECDF 查詢門檻讀取百分比，不必靠密度圖猜比例。',
    '組合條件後續報酬': '每個棒數分別列出母體基準與符合條件的樣本。平均／中位淨報酬與 P05～P95 都是百分比；勝率為扣成本後報酬大於零的比例。樣本數不同時須謹慎比較。',
    '符合條件的前瞻樣本': 'Time 為訊號 K 棒時間，available 為訊號可取得時間，target_Time 為目標棒可取得時間。gross_pct／net_pct 分別為扣成本前／後的方向性百分比報酬。',
}


@st.cache_resource(max_entries=3, show_spinner=False)
def prepared(token, fields, _frame, preserve=()):
    # The immutable feature batch is identified by bars_file, not each backtest ID.
    return research_frame(_frame, fields, preserve)


def thin(frame, limit=5000):
    return frame.iloc[np.unique(np.linspace(0, len(frame)-1, min(len(frame), limit), dtype=int))] if len(frame) else frame


def themed_chart(figure, appearance, original):
    """Switch palettes without recomputing full-data statistics."""
    chart = go.Figure(figure)
    before = original if isinstance(original, dict) else palette(original)
    after = palette(appearance)
    replacements = {before[key]: after[key] for key in ('accent', 'surface', 'down', 'up')}
    for trace in chart.data:
        for component in ('marker', 'line'):
            item = getattr(trace, component, None)
            value = getattr(item, 'color', None)
            if isinstance(value, str) and value in replacements:
                item.color = replacements[value]
        if getattr(trace, 'colorscale', None):
            trace.colorscale = [(position, replacements.get(color, color)) for position, color in trace.colorscale]
    for shape in chart.layout.shapes or []:
        if shape.fillcolor in replacements:
            shape.fillcolor = replacements[shape.fillcolor]
    return style_figure(chart, appearance)


def compute(bars, records, selected, config):
    """Compute only the chosen tool. Outputs are small; retain one result per session."""
    field, tool = config['field'], config['tool']
    mask = selection_mask(bars, records, field, config['start'], config['end'], config['scope'], selected)
    population_mask = mask.copy()
    if tool == TOOLS[7]:
        from filters import apply_filters
        matching = apply_filters(bars, config.get('conditions', []), config.get('match', 'AND'))
        mask &= bars.index.isin(matching.index)
    values = bars.loc[mask, field]
    description, quality = describe(values)
    result = {'tables': [], 'figures': [], 'notes': [], 'quality': quality, 'appearance': config['appearance']}
    table = lambda title, data: result['tables'].append((title, data))
    figure = lambda title, data: result['figures'].append((title, data))
    colors = palette(config['appearance'])
    result['appearance'] = colors
    color = colors['accent']
    line = go.Figure(go.Scattergl(x=thin(bars).Time, y=finite(thin(bars)[field]), name=field,
                                 mode='lines', connectgaps=False, line=dict(color=color)))
    line.update_layout(height=280, title=f'{field} · 全時段走勢', dragmode='select',
                       selectdirection='h', uirevision=config['bars_token'])
    # Do not shade the gaps between multiple selected trade intervals.
    edges = np.diff(np.r_[False, mask, False].astype(int))
    spans = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    if len(spans) <= 50:
        for a, b in spans:
            line.add_vrect(x0=bars.Time.iloc[a], x1=bars.Time.iloc[b-1], fillcolor=color,
                           opacity=.12, line_width=0, layer='below')
    elif spans:
        result['notes'].append('所選區間超過 50 段，走勢省略區間底色；統計仍精確使用全部區間聯集。')
    result['timeline'] = line
    if not quality['有效'] and tool not in (TOOLS[5], TOOLS[7]):
        result['notes'].append('目前範圍沒有有效數值，請調整欄位、日期或統計母體。')
        return result
    sample = finite(values).dropna()
    if tool == TOOLS[0]:
        dist = density(values, config['bins'], config['bandwidth'])
        plot = go.Figure()
        if len(dist['edges']):
            edges = dist['edges']
            plot.add_trace(go.Bar(x=(edges[1:]+edges[:-1])/2, y=dist['counts'], width=np.diff(edges)*.94,
                                 name='直方圖密度', marker_color=color, opacity=.35))
        if len(dist['x']):
            plot.add_trace(go.Scatter(x=dist['x'], y=dist['y'], name='KDE', line=dict(color=color)))
        plot.update_layout(height=330, barmode='overlay', xaxis_title=field, yaxis_title='密度')
        figure('直方圖＋KDE', plot)
        q1, med, q3 = sample.quantile([.25, .5, .75])
        iqr = q3-q1
        inside = sample.loc[sample.between(q1-1.5*iqr, q3+1.5*iqr)]
        # Precomputed quartiles use the full sample; only displayed outlier dots are capped.
        box = go.Figure(go.Box(q1=[q1], median=[med], q3=[q3], lowerfence=[inside.min()],
                               upperfence=[inside.max()], y=[field], name=field, orientation='h',
                               marker_color=color, boxpoints=False))
        outside = sample.loc[~sample.between(inside.min(), inside.max())]
        dots = thin(outside.to_frame('value'), 1000).value
        if len(dots):
            box.add_trace(go.Scatter(x=dots, y=[field]*len(dots), mode='markers', name='離群值', marker=dict(color=color, size=4)))
        box.update_layout(height=230, xaxis_title=field)
        figure('箱型圖 · 1.5 × IQR', box)
        ordered = np.sort(sample.to_numpy())
        indexes = np.unique(np.linspace(0, len(ordered)-1, min(5000, len(ordered)), dtype=int))
        ecdf = go.Figure(go.Scatter(x=ordered[indexes], y=100*(indexes+1)/len(ordered),
                                   mode='lines', line=dict(color=color, shape='hv'), name='累積比例'))
        ecdf.update_layout(height=300, xaxis_title=field, yaxis_title='累積比例（%）')
        figure('ECDF 累積分布', ecdf)
        table('describe', description.reset_index(names='統計量'))
        result['ecdf'] = float(sample.le(config['threshold']).mean()*100)
        result['notes'] += [f"箱型圖離群值共 {len(outside):,} 筆，最多顯示 1,000 個點。",
                            'ECDF 曲線最多顯示 5,000 個轉折點；查詢門檻的累積比例使用全部有效資料。',
                            f"KDE 使用 {dist['sample']:,} 個分位取樣值；describe、直方圖及分位數使用全部 {len(sample):,} 筆有效資料。"]
        if dist['bandwidth'] is None:
            result['notes'].append('樣本不足兩筆或數值皆相同，不繪製 KDE。')
    elif tool == TOOLS[1]:
        reports = []
        for horizon in config['horizons']:
            observations = forward_samples(bars, field, horizon, mask, config['end'], config['side'], config['cost'])
            report = quantile_report(observations, config['quantiles'])
            report.insert(0, '後續棒數', horizon)
            reports.append(report)
        report = pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()
        table('分位數條件表現', report)
        if not report.empty:
            plot = go.Figure()
            for horizon, group in report.groupby('後續棒數'):
                plot.add_trace(go.Bar(x=group['分組'], y=group['平均淨報酬_pct'], name=f'{horizon} 根'))
            plot.update_layout(height=380, barmode='group', xaxis_title=field+' 分位區間', yaxis_title='平均淨報酬（%）')
            figure('分位數 vs 後續報酬', plot)
        result['notes'].append('分位切點使用本次範圍，屬探索分析；樣本外驗證請使用「滾動樣本外驗證」。')
    elif tool == TOOLS[2]:
        entries = entry_samples(bars, records, field)
        entries = entries.loc[entries.bar_id.astype(int).isin(bars.index[mask])] if not entries.empty else entries
        if not entries.empty:
            entries = entries.loc[entries.open_Time.between(pd.Timestamp(config['start']), pd.Timestamp(config['end']))]
        groups = {'全部 K 棒' if config['scope'] == 'all' else '所選母體 K 棒': sample}
        if not entries.empty:
            groups['進場訊號（去重）'] = entries.drop_duplicates('bar_id').indicator.dropna()
            if 'profit' in entries:
                profit = pd.to_numeric(entries.profit, errors='coerce')
                groups['獲利進場（去重）'] = entries.loc[profit.gt(0)].drop_duplicates('bar_id').indicator.dropna()
                groups['虧損進場（去重）'] = entries.loc[profit.lt(0)].drop_duplicates('bar_id').indicator.dropna()
                groups['損益兩平進場（去重）'] = entries.loc[profit.eq(0)].drop_duplicates('bar_id').indicator.dropna()
        stats, plot = [], go.Figure()
        for label, group in groups.items():
            stat, _ = describe(group)
            row = stat['值'].to_dict(); row['樣本'] = label; stats.append(row)
            if len(group):
                d = density(group, config['bins'], config['bandwidth'])
                if len(d['x']):
                    plot.add_trace(go.Scatter(x=d['x'], y=d['y'], name=label, mode='lines'))
                else:
                    plot.add_trace(go.Scatter(x=[group.iloc[0]], y=[0], name=label+'（常數）', mode='markers'))
        table('進場分布統計', pd.DataFrame(stats))
        table('進場指標對齊明細', entries)
        plot.update_layout(height=380, xaxis_title=field, yaxis_title='密度')
        figure('全部／進場／獲利／虧損分布', plot)
        result['notes'].append('同一訊號的加碼／分批交易在各群組內去重；若結果有賺有賠，該訊號可能同時出現在獲利與虧損群組。')
    elif tool == TOOLS[3]:
        report = time_stability(bars, field, mask, config['period'])
        table('時間穩定性', report)
        if not report.empty:
            key = report.columns[0]
            plot = go.Figure()
            for column in ['P05', 'Q1', '中位數', 'Q3', 'P95']:
                plot.add_trace(go.Scatter(x=report[key], y=report[column], name=column, mode='lines+markers'))
            plot.update_layout(height=380, yaxis_title=field)
            figure('分位數隨時間變化', plot)
        observations = forward_samples(bars, field, config['horizon'], mask, config['end'], config['side'], config['cost'])
        if not observations.empty:
            observations['月份'] = observations.Time.dt.to_period('M').astype(str)
            table('每月後續報酬基準', observations.groupby('月份').agg(樣本數=('net_pct', 'count'),
                  平均淨報酬_pct=('net_pct', 'mean'), 勝率_pct=('net_pct', lambda v: 100*v.gt(0).mean())).reset_index())
    elif tool == TOOLS[4]:
        columns = list(dict.fromkeys([field, *config['others']]))
        clean = bars.loc[mask, columns].apply(finite)
        correlation = clean.corr(method='spearman', min_periods=3)
        table('Spearman 相關係數', correlation.reset_index(names='欄位'))
        table('有效配對筆數', clean.notna().astype(np.int64).T.dot(clean.notna().astype(np.int64)).reset_index(names='欄位'))
        plot = go.Figure(go.Heatmap(z=correlation.to_numpy(), x=columns, y=columns,
                                  zmin=-1, zmax=1, colorscale=[[0, colors['down']], [.5, colors['surface']], [1, colors['accent']]],
                                  hovertemplate='%{y} / %{x}<br>Spearman %{z:,.5f}<extra></extra>'))
        plot.update_layout(height=350)
        figure('指標相關性', plot)
        if config['others']:
            other = config['others'][0]
            table('落後相關性', lag_relationship(bars, field, other, mask, config['lags']))
            points = thin(clean[[field, other]].dropna(), 5000)
            scatter = go.Figure(go.Scattergl(x=points[field], y=points[other], mode='markers',
                                            marker=dict(color=color, size=4, opacity=.45)))
            scatter.update_layout(height=350, xaxis_title=field, yaxis_title=other)
            figure('雙欄位散佈圖', scatter)
        result['notes'].append('正落後棒數表示使用較早的主欄位值，對照目前另一欄位；相關係數採全部有效配對，散佈圖最多顯示 5,000 筆。')
    elif tool == TOOLS[5]:
        trades = selected if config['selected_only'] else records
        if not trades.empty and 'open_Time' in trades:
            times = local_times(trades.open_Time)
            trades = trades.loc[times.between(pd.Timestamp(config['start']), pd.Timestamp(config['end']))]
        report = excursions(bars, trades)
        table('逐筆 MAE／MFE', report)
        if not report.empty:
            table('MAE／MFE 描述統計', report[['MAE_pct', 'MFE_pct', '持倉分鐘']].describe().reset_index(names='統計量'))
            points = thin(report.dropna(subset=['MAE_pct', 'MFE_pct']), 5000)
            plot = go.Figure(go.Scattergl(x=points.MAE_pct, y=points.MFE_pct, mode='markers',
                                         text=points['交易編號'].astype(str), marker=dict(color=color, size=5),
                                         hovertemplate='交易 %{text}<br>MAE %{x:,.5f}%<br>MFE %{y:,.5f}%<extra></extra>'))
            plot.update_layout(height=380, xaxis_title='MAE（%，不利）', yaxis_title='MFE（%，有利）')
            figure('交易最大不利／有利走勢', plot)
        result['notes'].append('依交易進場時間篩選，走勢涵蓋完整持倉期間；僅使用完整落在持倉內的 K 棒。無完整 K 棒時顯示缺失，不填零；不推斷同根 K 棒內高低價先後。')
    elif tool == TOOLS[6]:
        observations = forward_samples(bars, field, config['horizon'], mask, config['end'], config['side'], config['cost'])
        report, costs = walk_forward(observations, config['folds'], config['quantiles'], config['cost'])
        table('滾動樣本外驗證', report)
        table('樣本外成本敏感度', costs)
        if not report.empty:
            plot = go.Figure()
            for column in ['訓練淨報酬_pct', '測試淨報酬_pct', '測試基準_pct']:
                plot.add_trace(go.Bar(x=report['輪次'], y=report[column], name=column))
            plot.update_layout(height=360, barmode='group', xaxis_title='驗證輪次', yaxis_title='平均淨報酬（%）')
            figure('訓練與樣本外表現', plot)
        else:
            result['notes'].append('樣本不足或指標無變化，無法建立滾動驗證。至少需要 30 筆有效的完整前瞻樣本。')
        result['notes'].append('前半段先訓練，再逐段擴大訓練窗；每輪僅用訓練資料選平均淨報酬最佳的分位區間，固定切點後檢驗下一段。訓練目標期間跨入測試區的樣本會排除。')
    elif tool == TOOLS[7]:
        report, details, _ = conditional_returns(bars, field, population_mask,
            config.get('conditions', []), config.get('match', 'AND'), config['horizons'],
            config['end'], config['side'], config['cost'])
        table('組合條件後續報酬', report)
        table('符合條件的前瞻樣本', details)
        plot = go.Figure()
        for label, group in report.groupby('樣本', sort=False):
            plot.add_trace(go.Bar(x=group['後續棒數'].astype(str), y=group['平均淨報酬_pct'], name=label))
        plot.update_layout(height=360, barmode='group', xaxis_title='後續原始 K 棒數', yaxis_title='平均淨報酬（%）')
        figure('組合條件 vs 母體報酬', plot)
        result['notes'].append('條件值只使用訊號棒的欄位；確認自行建立的指標沒有引用未來資料。不同棒數各自排除統計終點以後才完成的目標樣本。')
    if tool in (TOOLS[1], TOOLS[3], TOOLS[6], TOOLS[7]):
        result['notes'].append('報酬為訊號棒收盤至後續 N 根收盤的方向性變化，扣除設定的來回成本；只保留目標時間不超過統計終點的樣本。樣本可能重疊，並非原策略重跑或可直接加總的資金曲線。')
    return result


def render_research(frame, numeric, data, selected, source, scale, name):
    if not numeric:
        st.info('此資料集沒有數值欄位。')
        return
    key = hashlib.sha256(f'{source}:{scale}:{name}'.encode()).hexdigest()[:12]
    from filters import remembered_widget
    def control(widget, label, *args, name, **kwargs):
        return remembered_widget(widget, label, *args, key='study-'+name+'-'+key, **kwargs)
    a, b = st.columns([1, 2], vertical_alignment='bottom')
    field = control(a.selectbox, '研究欄位', numeric, index=numeric.index('ATR') if 'ATR' in numeric else 0, name='field',
                        help='要觀察分布或分位表現的主數值欄位。組合條件工具的篩選可另外使用其他數值、文字與時間欄位。')
    tool = control(b.selectbox, '分析工具', TOOLS, name='tool', help='\n\n'.join(name+'：'+text for name, text in TOOL_HELP.items()))
    st.markdown('**使用與判讀**', help=TOOL_HELP[tool])
    conditions, match = [], 'AND'
    if tool == TOOLS[7]:
        from filter_ui import render_filters, current_filter_spec
        canonical = {column: str(column).lower() for column in frame if str(column).lower() in ('open', 'high', 'low', 'close', 'volume')}
        frame = frame.rename(columns=canonical, copy=False)
        condition_key = 'study-combination-'+key
        render_filters(frame, condition_key, preview_only=True, allow_formula=True)
        spec = current_filter_spec(condition_key)
        conditions, match = spec['conditions'], spec['match']
    bounds = local_times(frame.Time.iloc[[0, -1]])
    pending = st.session_state.pop('_research_pending_range', None)
    brushed = pending is not None and pending[0] == key
    if brushed:
        _, x0, x1 = pending
        st.session_state['study-start-'+key] = x0.strftime('%Y/%m/%d %H:%M:%S')
        st.session_state['study-end-'+key] = x1.strftime('%Y/%m/%d %H:%M:%S')
    # Migrate the former time-only widget values without dropping their dates.
    for suffix, boundary in [('start', bounds.iloc[0]), ('end', bounds.iloc[-1])]:
        state_key = 'study-'+suffix+'-'+key
        value = st.session_state.get(state_key)
        if value is not None and not isinstance(value, str):
            old_dates = st.session_state.get('study-dates-'+key, (bounds.iloc[0].date(), bounds.iloc[-1].date()))
            date_value = old_dates[0 if suffix == 'start' else -1]
            st.session_state[state_key] = datetime.combine(date_value, value).strftime('%Y/%m/%d %H:%M:%S')
    with st.container(key='research-settings-'+key):
        c1, c2, c3 = st.columns([1.2, 1, 1], vertical_alignment='bottom')
        scope = control(c1.selectbox, '統計母體', list(SCOPES), name='scope',
                            help='多筆交易時段取聯集；進場訊號依當次回測全部交易對齊並去重。')
        for column, suffix, boundary, label in [(c2, 'start', bounds.iloc[0], '起始時間'), (c3, 'end', bounds.iloc[-1], '結束時間')]:
            with column, st.container(key='datetime_study_'+key+'_'+suffix):
                value = control(st.text_input, label, value=boundary.strftime('%Y/%m/%d %H:%M:%S'), name=suffix,
                    placeholder='YYYY/MM/DD HH:mm:ss', help='台北時間，包含該秒。可直接輸入完整日期時間，或點右側日曆一次選擇日期與時間。')
            if suffix == 'start':
                start_text = value
            else:
                end_text = value
        bins, bandwidth, threshold = 30, 1., 35.
        horizons, horizon, quantiles, side, cost, folds = [5, 60, 120], 20, 5, 1, 0., 4
        others, lags, period, selected_only = [], [0, 1, 5, 20], 'month', False
        if tool in (TOOLS[0], TOOLS[2]):
            p, q = st.columns(2, vertical_alignment='bottom')
            bins = control(p.slider, '直方圖分箱數', 5, 100, 30, name='bins', help='分箱越多越細，樣本較少時容易顯得鋸齒；此設定只影響直方圖顯示，不改變 describe。')
            bandwidth = control(q.slider, 'KDE 頻寬倍率（Scott）', .25, 3., 1., .05, name='bandwidth', help='以 Scott 頻寬乘上此倍率；小於 1 顯示更多局部起伏，大於 1 更平滑，不代表統計顯著性。')
            if tool == TOOLS[0]:
                threshold = control(st.number_input, 'ECDF 查詢門檻', value=35., format='%.5f', name='threshold', help='計算所選母體中，欄位值小於等於此門檻的比例。')
        if tool in (TOOLS[1], TOOLS[3], TOOLS[6], TOOLS[7]):
            p, q = st.columns(2, vertical_alignment='bottom')
            side = 1 if control(p.selectbox, '報酬方向', ['多方', '空方'], name='side', help='與 short／long 資料集模式獨立。') == '多方' else -1
            cost = control(q.number_input, '來回總成本（bps）', min_value=0., max_value=10000., value=0., step=1., name='cost', help='1 bps = 0.01%；手續費、稅與滑價的合計估計。')
            if tool in (TOOLS[1], TOOLS[7]):
                horizons = control(st.multiselect, '後續 K 棒數', [1, 3, 5, 10, 20, 30, 60, 120, 240], default=[5, 60, 120],
                    accept_new_options=True, placeholder='選擇或輸入正整數，按 Enter 加入',
                    name='horizons', help='可直接輸入自訂棒數（如 360、720），按 Enter 加入，並同時比較多個期間。以原始 K 棒列數計算；1T 的 60 根是 60 根交易分鐘棒，休市跳空不補棒。')
            else:
                horizon = int(control(st.number_input, '後續 K 棒數', 1, 10000, 20, name='horizon', help='以原始 K 棒順序計算，目標棒完成時間不可超過結束時間。'))
            if tool in (TOOLS[1], TOOLS[6]):
                quantiles = control(st.slider, '分位組數', 2, 10, 5, name='quantiles', help='依欄位數值把樣本近似等量分組；重複值多時實際組數可能減少。')
            if tool == TOOLS[6]:
                folds = control(st.slider, '樣本外驗證輪數', 2, 8, 4, name='folds', help='逐步擴大訓練窗，每輪驗證下一段資料；輪數多時每輪測試樣本較少。')
        if tool == TOOLS[3]:
            period = {'每月': 'month', '每年': 'year', '盤中時段': 'session'}[control(st.selectbox, '時間分組', ['每月', '每年', '盤中時段'], name='period', help='比較不同期間的分位數；盤中分為 08:45–13:45 與其餘時段。')]
        if tool == TOOLS[4]:
            choices = [c for c in numeric if c != field]
            others = control(st.multiselect, '比較欄位（最多 7 個）', choices, default=choices[:1], max_selections=7, name='others', help='與主欄位一起計算 Spearman 矩陣；散佈圖與落後分析使用第一個比較欄位。')
            lags = control(st.multiselect, '主欄位落後棒數', [0, 1, 2, 3, 5, 10, 20, 60, 120], default=[0, 1, 5, 20], name='lags', help='0 是同期，正數是較早的主欄位值與現在的比較欄位。棒數依未篩選的原始序列計算。')
        if tool == TOOLS[5]:
            selected_only = control(st.checkbox, '只分析左側已選取交易', value=selected is not None, disabled=selected is None, name='selected-only', help='未勾選時分析當次回測中進場時間位於所選範圍的全部交易；勾選時再限制為左側已選取交易。')
            st.caption('MAE／MFE 依交易進場時間與上方區間篩選，涵蓋完整持倉；不使用「統計母體」限制交易內 K 棒。')
        with st.container(key='research_apply'):
            _, footer = st.columns([3, 1], gap='small')
            with footer:
                apply = st.button('套用區間並分析', type='primary', use_container_width=True,
                                               help='套用目前時間、統計母體與工具設定。完整原始資料參與統計；圖表抽點不影響計算。')
    if tool in (TOOLS[1], TOOLS[7]):
        try:
            if any(not str(value).strip().isdecimal() for value in horizons):
                raise ValueError
            horizons = list(dict.fromkeys(int(str(value).strip()) for value in horizons))
            if any(value <= 0 or value > np.iinfo(np.int64).max for value in horizons):
                raise ValueError
        except (ValueError, TypeError):
            st.error('後續 K 棒數請輸入正整數，例如 360、720。')
            return
        if not horizons:
            st.info('請至少選擇或輸入一個後續 K 棒數。')
            return
    try:
        start, end = pd.Timestamp(start_text), pd.Timestamp(end_text)
        if pd.isna(start) or pd.isna(end) or start.tzinfo is not None or end.tzinfo is not None:
            raise ValueError('請使用台北本地時間')
    except (ValueError, TypeError):
        st.error('請輸入完整起訖時間：YYYY/MM/DD HH:mm:ss（台北時間）。')
        return
    if start > end:
        st.error('起始時間不可晚於結束時間。')
        return
    chosen = selected if selected is not None else pd.DataFrame()
    if SCOPES[scope] == 'trades' and chosen.empty and tool != TOOLS[5]:
        st.info('請先在左側選取交易。')
        return
    appearance = st.session_state.get('studio_appearance', 'light')
    token = str(data.get('bars_file', data['created_at']))+f':{source}:{scale}:{name}'
    config = dict(field=field, tool=tool, start=str(start), end=str(end), scope=SCOPES[scope],
                  bins=bins, bandwidth=bandwidth, threshold=threshold, horizons=horizons, horizon=horizon,
                  quantiles=quantiles, side=side, cost=cost, folds=folds, others=others, lags=lags,
                  period=period, selected_only=selected_only, appearance=appearance, bars_token=token,
                  conditions=conditions, match=match)
    selection = chosen.get('交易編號', chosen.index.to_series()).astype(str).tolist()
    identity_config = {k: v for k, v in config.items() if k != 'appearance'}
    identity = hashlib.sha256((json.dumps(identity_config, sort_keys=True)+str(data['created_at'])+str(selection)).encode()).hexdigest()
    required = [field, *others]
    filter_fields = [condition['field'] for condition in conditions if 'field' in condition]
    for condition in conditions:
        if 'expression' in condition:
            from filter_expression import parse_expression
            try:
                _, referenced = parse_expression(condition['expression'], frame.columns)
            except ValueError:
                return  # The filter preview already reports the invalid formula.
            filter_fields.extend(referenced.values())
    preserved = tuple(dict.fromkeys(filter_fields))
    required.extend(preserved)
    if tool == TOOLS[5]:
        required += ['high', 'low']
    bars = prepared(token, tuple(dict.fromkeys(required)), _frame=frame, preserve=preserved)
    records = data['Records']
    if name is not None and 'name' in records:
        records = records.loc[records.name == name]
    cached = st.session_state.get('_research_result')
    if apply or brushed or cached is None and tool == TOOLS[0]:
        try:
            with st.spinner('分析原始資料…'):
                result = compute(bars, records, chosen, config)
            cached = st.session_state['_research_result'] = (identity, result)
        except (ValueError, KeyError, TypeError) as error:
            st.error(f'無法分析：{error}')
            return
    if cached is None or cached[0] != identity:
        st.info('請按「套用區間並分析」更新結果。切換回測、欄位或時間範圍後會重新計算。')
        return
    result = cached[1]
    st.caption(f'{start:%Y/%m/%d %H:%M:%S} → {end:%Y/%m/%d %H:%M:%S} · {scope} · 統計使用完整原始資料')
    st.caption(f'全時段走勢共 {len(bars):,} 根，圖上最多顯示 5,000 筆；框選後可按「以框選區間更新統計」。抽點不影響統計。')
    st.markdown(' ｜ '.join(f'**{label}** {value:,}' for label, value in result['quality'].items()))
    if 'tTime' not in bars:
        st.caption('此資料集沒有 tTime：進場比較採嚴格早於成交時間的上一列；請確認所選週期的指標於當時已可取得。')
    chart_key = 'research_timeline'
    st.markdown('**欄位全時段走勢**', help='顯示完整時間區間的主欄位，底色標示本次統計範圍；可水平框選後套用。圖表最多顯示 5,000 個點，但所有統計使用完整原始樣本。')
    with st.container(key=chart_key, border=True):
        timeline = themed_chart(result['timeline'], appearance, result['appearance'])
        event = st.plotly_chart(timeline, use_container_width=True, theme=None, key='study-timeline-'+identity,
                               on_select='rerun', selection_mode='box')
        chart_controls(chart_key, identity)
    selection_box = event.get('selection', {}).get('box', [])
    if selection_box and len(selection_box[0].get('x', [])) == 2:
        x0, x1 = sorted(pd.Timestamp(t) for t in selection_box[0]['x'])
        if st.button('以框選區間更新統計'):
            # Widget values can only be changed before their next instantiation.
            st.session_state['_research_pending_range'] = (key, x0, x1)
            st.rerun()
    view = '全部'
    if tool == TOOLS[0]:
        view = control(st.radio, '統計檢視', ['總覽', 'describe', '箱型圖', '直方圖＋KDE', 'ECDF'], horizontal=True, name='result-view')
        st.caption(f"{field} ≤ {threshold:,.5f}：{result.get('ecdf', 0):,.5f}%")
    plot_column, table_column = st.columns([3, 2]) if view == '總覽' else (st.container(), st.container())
    for i, (title, figure) in enumerate(result['figures']):
        if view == '總覽' and title.startswith('ECDF'):
            continue
        if view not in ('全部', '總覽') and not title.startswith(view):
            continue
        with plot_column:
            st.markdown(f'**{title}**', help=RESULT_HELP.get(title, TOOL_HELP[tool]))
            with st.container(key=f'research_plot_{i}', border=True):
                st.plotly_chart(themed_chart(figure, appearance, result['appearance']), theme=None, use_container_width=True,
                                key=f'study-{identity}-{i}')
                chart_controls(f'research_plot_{i}', identity)
    for i, (title, table) in enumerate(result['tables']):
        if view not in ('全部', '總覽', 'describe'):
            continue
        with table_column:
            st.markdown(f'**{title}**', help=RESULT_HELP.get(title, TOOL_HELP[tool]))
            if table.empty:
                st.info('目前沒有可用樣本。')
            else:
                if len(table) > 5000:
                    dataframe(table.head(1000), key=f'research_table_{i}', use_container_width=True, hide_index=True)
                    st.caption(f'共 {len(table):,} 筆，畫面僅預覽前 1,000 筆；統計使用全部樣本。')
                    if st.button('產生完整 '+title+' CSV', key='study-build-export-'+str(i)):
                        st.session_state['_research_table_csv'] = (identity, i, table.to_csv(index=False).encode('utf-8-sig'))
                    export = st.session_state.get('_research_table_csv')
                    if export and export[:2] == (identity, i):
                        st.download_button('下載 '+title+' CSV', export[2],
                                           f'research-{i}.csv', 'text/csv', key=f'study-export-{i}')
                else:
                    dataframe(table, key=f'research_table_{i}', use_container_width=True, hide_index=True)
                    st.download_button('下載 '+title+' CSV', table.to_csv(index=False).encode('utf-8-sig'),
                                       f'research-{i}.csv', 'text/csv', key=f'study-export-{i}')
    for note in result['notes']:
        st.caption(note)
    with st.expander('取出本次篩選的原始欄位資料'):
        if st.button('產生完整篩選資料 CSV'):
            mask = selection_mask(bars, records, field, start, end, SCOPES[scope], chosen)
            st.session_state['_research_csv'] = (identity, bars.loc[mask].to_csv(index=False).encode('utf-8-sig'))
        export = st.session_state.get('_research_csv')
        if export and export[0] == identity:
            st.download_button('下載篩選資料 CSV', export[1], 'research-observations.csv', 'text/csv')
