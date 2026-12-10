'''① 資料研究 & 分析：八項欄位研究工具的計算

欄位研究八項工具的統計，
圖表改成可直接傳給網頁的資料 (數列、分組長條、熱圖…)，不 import streamlit 或 plotly。
'''
import math

import numpy as np
import pandas as pd

from . import service  # noqa: F401  把回測平台的模組資料夾放上 sys.path
from research import (local_times, finite, selection_mask, describe, density, period_labels, matched_excursions,  # noqa: E402
                      entry_samples, forward_samples, quantile_report, time_stability,
                      lag_relationship, excursions, walk_forward, conditional_returns)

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


# ------------------------------------------------------------------ JSON 小工具
def num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def nums(values):
    return [num(v) for v in np.asarray(values, dtype=float).tolist()] if len(values) else []


def seconds(times):
    '''台北時間 (naive) → 圖表用的 UTC 秒數 (數值本身就是台北時間)'''
    times = pd.to_datetime(pd.Series(times), errors='coerce')
    out = (times - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
    return [None if pd.isna(v) else int(v) for v in out]


def text(value):
    return '' if value is None else str(value)


def matching_mask(bars, conditions, match):
    from filters import apply_filters
    return bars.index.isin(apply_filters(bars, conditions, match).index)


def thin(frame, limit=5000):
    return frame.iloc[np.unique(np.linspace(0, len(frame)-1, min(len(frame), limit), dtype=int))] if len(frame) else frame


def _grouped(frame, category, series, value, *, series_label=None, sort=False):
    '''plotly 分組長條：每個 series 一組，x 為類別 (依出現順序合併)'''
    categories = list(dict.fromkeys(frame[category].astype(str)))
    out = []
    for name, group in frame.groupby(series, sort=sort):
        mapping = dict(zip(group[category].astype(str), group[value]))
        out.append({'name': series_label(name) if series_label else str(name),
                    'values': [num(mapping.get(c)) for c in categories]})
    return categories, out


# ------------------------------------------------------------------ 共用的母體與前瞻樣本
def shared_analysis(bars, records, selected, config, reuse_forward=False):
    field = config['field']
    population = selection_mask(bars, records, field, config['start'], config['end'], config['scope'], selected)
    conditions = config.get('conditions', [])
    hits = matching_mask(bars, conditions, config.get('match', 'AND')) if conditions else None
    mask = population & hits if hits is not None else population
    values = bars.loc[mask, field]
    description, quality = describe(values)
    shared = dict(population=population, hits=hits, mask=mask, values=values, description=description,
                  quality=quality, sample=finite(values).dropna())
    if reuse_forward:
        work = bars.assign(_condition_signal_=1.)
        cache = {}
        scoped_cache = {}

        def forward(horizon):
            if horizon not in cache:
                cache[horizon] = forward_samples(work, '_condition_signal_', horizon, population,
                                                 config['end'], config['side'], config['cost'])
            return cache[horizon]
        shared['forward'] = forward
        shared['scoped_forward'] = scoped_cache
    return shared


def _timeline(bars, field, mask):
    chart = thin(bars)
    edges = np.diff(np.r_[False, mask, False].astype(int))
    spans = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    shaded = []
    if len(spans) <= 50:
        times = seconds(bars.Time)
        shaded = [[times[a], times[b-1]] for a, b in spans]
    return {'field': field, 't': seconds(chart.Time), 'v': nums(finite(chart[field])), 'spans': shaded,
            'total': int(len(bars))}, len(spans) > 50


def compute(bars, records, selected, config, shared=None):
    field, tool = config['field'], config['tool']
    shared = shared if shared is not None else shared_analysis(bars, records, selected, config)
    population_mask, condition_hits, mask = (shared[key] for key in ('population', 'hits', 'mask'))
    values, description, quality, sample = (shared[key] for key in ('values', 'description', 'quality', 'sample'))
    result = {'tables': [], 'figures': [], 'notes': [], 'quality': quality, 'score_data': {}}
    table = lambda title, data: result['tables'].append((title, data))  # noqa: E731
    figure = lambda title, data: result['figures'].append((title, data))  # noqa: E731

    def forward(horizon):
        if 'forward' not in shared:
            return forward_samples(bars, field, horizon, mask, config['end'], config['side'], config['cost'])
        scoped_cache = shared['scoped_forward']
        if horizon not in scoped_cache:
            base = shared['forward'](horizon)
            scoped = base.loc[mask[base.index.to_numpy()]]
            scoped_cache[horizon] = scoped.assign(feature=finite(bars.loc[scoped.index, field])).dropna(subset=['feature'])
        return scoped_cache[horizon]

    if 'timeline' not in shared:
        shared['timeline'], shared['many_spans'] = _timeline(bars, field, mask)
    if shared['many_spans']:
        result['notes'].append('所選區間超過 50 段，走勢省略區間底色；統計仍精確使用全部區間聯集。')
    result['timeline'] = shared['timeline']
    if not quality['有效'] and tool not in (TOOLS[5], TOOLS[7]):
        result['notes'].append('目前範圍沒有有效數值，請調整欄位、日期或統計母體。')
        return result
    if tool == TOOLS[0]:
        result['score_data']['distinct'] = sample.nunique()
        dist = density(values, config['bins'], config['bandwidth'])
        hist = {'kind': 'histkde', 'x_title': field, 'y_title': '密度', 'bars': [], 'line': None}
        if len(dist['edges']):
            edges = np.asarray(dist['edges'], dtype=float)
            hist['bars'] = [[num(a), num(b), num(c)] for a, b, c in zip(edges[:-1], edges[1:], dist['counts'])]
        if len(dist['x']):
            hist['line'] = {'x': nums(dist['x']), 'y': nums(dist['y'])}
        figure('直方圖＋KDE', hist)
        q1, med, q3 = sample.quantile([.25, .5, .75])
        iqr = q3-q1
        inside = sample.loc[sample.between(q1-1.5*iqr, q3+1.5*iqr)]
        outside = sample.loc[~sample.between(inside.min(), inside.max())]
        dots = thin(outside.to_frame('value'), 1000).value
        figure('箱型圖 · 1.5 × IQR', {'kind': 'box', 'label': field, 'x_title': field, 'q1': num(q1), 'median': num(med),
                                     'q3': num(q3), 'lower': num(inside.min()), 'upper': num(inside.max()),
                                     'dots': nums(dots)})
        ordered = np.sort(sample.to_numpy())
        indexes = np.unique(np.linspace(0, len(ordered)-1, min(5000, len(ordered)), dtype=int))
        figure('ECDF 累積分布', {'kind': 'lines', 'x_title': field, 'y_title': '累積比例（%）', 'x_type': 'number',
                                'series': [{'name': '累積比例', 'x': nums(ordered[indexes]),
                                            'y': nums(100*(indexes+1)/len(ordered)), 'step': True}]})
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
            observations = forward(horizon)
            report = quantile_report(observations, config['quantiles'])
            report.insert(0, '後續棒數', horizon)
            reports.append(report)
        report = pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()
        table('分位數條件表現', report)
        if not report.empty:
            categories, series = _grouped(report, '分組', '後續棒數', '平均淨報酬_pct', series_label=lambda h: f'{h} 根', sort=True)
            figure('分位數 vs 後續報酬', {'kind': 'grouped', 'categories': categories, 'series': series,
                                        'x_title': field+' 分位區間', 'y_title': '平均淨報酬（%）'})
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
                winners, losers = groups['獲利進場（去重）'], groups['虧損進場（去重）']
                pooled = pd.concat([winners, losers])
                bounds = local_times(records.open_Time).between(pd.Timestamp(config['start']), pd.Timestamp(config['end']))
                result['score_data']['entry_groups'] = (
                    winners, losers, pooled.quantile(.75)-pooled.quantile(.25),
                    int(entries.indicator.notna().sum()), int(bounds.sum()))
        stats, series = [], []
        for label, group in groups.items():
            stat, _ = describe(group)
            row = stat['值'].to_dict()
            row['樣本'] = label
            stats.append(row)
            if len(group):
                d = density(group, config['bins'], config['bandwidth'])
                if len(d['x']):
                    series.append({'name': label, 'x': nums(d['x']), 'y': nums(d['y'])})
                else:
                    series.append({'name': label+'（常數）', 'x': [num(group.iloc[0])], 'y': [0.], 'markers': True,
                                   'only_markers': True})
        table('進場分布統計', pd.DataFrame(stats))
        table('進場指標對齊明細', entries)
        figure('全部／進場／獲利／虧損分布', {'kind': 'lines', 'x_title': field, 'y_title': '密度', 'x_type': 'number',
                                         'series': series})
        result['notes'].append('同一訊號的加碼／分批交易在各群組內去重；若結果有賺有賠，該訊號可能同時出現在獲利與虧損群組。')
    elif tool == TOOLS[3]:
        report = time_stability(bars, field, mask, config['period'])
        table('時間穩定性', report)
        if not report.empty:
            key = report.columns[0]
            labels = report[key].astype(str).tolist()
            figure('分位數隨時間變化', {'kind': 'lines', 'y_title': field, 'x_type': 'category', 'categories': labels,
                                     'series': [{'name': column, 'x': labels, 'y': nums(report[column]), 'markers': True}
                                                for column in ['P05', 'Q1', '中位數', 'Q3', 'P95']]})
        observations = forward(config['horizon'])
        if not observations.empty:
            period, labels = period_labels(observations.Time, config['period'])
            grouped = observations.assign(**{period: labels}).groupby(period)
            comparison = grouped.agg(樣本數=('net_pct', 'count'), 平均淨報酬_pct=('net_pct', 'mean'),
                                     勝率_pct=('net_pct', lambda v: 100*v.gt(0).mean()))
            comparison['基準_pct'] = 0.
            if config.get('conditions') and 'forward' in shared:
                base = shared['forward'](config['horizon'])
                _, base_labels = period_labels(base.Time, config['period'])
                comparison['基準_pct'] = base.groupby(base_labels).net_pct.mean()
            comparison['淨報酬差_pct'] = comparison['平均淨報酬_pct']-comparison['基準_pct']
            table('分期淨報酬評估', comparison.reset_index())
    elif tool == TOOLS[4]:
        columns = list(dict.fromkeys([field, *config['others']]))
        clean = bars.loc[mask, columns].apply(finite)
        correlation = clean.corr(method='spearman', min_periods=3)
        table('Spearman 相關係數', correlation.reset_index(names='欄位'))
        present = clean.notna().astype(np.int64)
        counts = present.T.dot(present)
        table('有效配對筆數', counts.reset_index(names='欄位'))
        figure('指標相關性', {'kind': 'heatmap', 'labels': [str(c) for c in columns],
                             'z': [nums(row) for row in correlation.to_numpy()]})
        if config['others']:
            other = config['others'][0]
            reports = [lag_relationship(bars, field, item, mask, config['lags']).assign(比較欄位=item)
                       for item in config['others']] if config['lags'] else []
            pairs = [(item, 0, correlation.loc[field, item], int(counts.loc[field, item])) for item in config['others']]
            if reports:
                lag_report = pd.concat(reports, ignore_index=True)
                table('落後相關性', lag_report)
                pairs.extend((row['比較欄位'], row['落後棒數'], row['Spearman'], row['樣本數'])
                             for row in lag_report.loc[lag_report['落後棒數'].ne(0)].to_dict('records'))
            result['score_data']['correlation_pairs'] = pairs
            points = thin(clean[[field, other]].dropna(), 5000)
            figure('雙欄位散佈圖', {'kind': 'scatter', 'x_title': field, 'y_title': other,
                                  'x': nums(points[field]), 'y': nums(points[other])})
        result['notes'].append('正落後棒數表示使用較早的主欄位值，對照目前另一欄位；相關係數採全部有效配對，散佈圖最多顯示 5,000 筆。')
    elif tool == TOOLS[5]:
        trades = selected if config['selected_only'] else records
        if not trades.empty and 'open_Time' in trades:
            times = local_times(trades.open_Time)
            trades = trades.loc[times.between(pd.Timestamp(config['start']), pd.Timestamp(config['end']))]
        if condition_hits is not None and not trades.empty:
            entries = entry_samples(bars, trades.assign(_research_trade_row=np.arange(len(trades))), field)
            eligible = entries.bar_id.astype(int).isin(bars.index[condition_hits]) if not entries.empty else []
            valid_rows = np.zeros(len(trades), dtype=bool)
            hit_rows = valid_rows.copy()
            if not entries.empty:
                valid_rows[entries['_research_trade_row'].to_numpy(dtype=int)] = True
                hit_rows[entries.loc[eligible, '_research_trade_row'].to_numpy(dtype=int)] = True
            trades = trades.assign(_research_match=hit_rows).iloc[valid_rows]
        report = excursions(bars, trades) if not trades.empty else pd.DataFrame()
        comparison = matched_excursions(report, config.get('score_minimum', 30))
        if not comparison.empty:
            table('MAE／MFE 條件與基準配對', comparison)
        if '_research_match' in report:
            report = report.loc[report['_research_match']].drop(columns='_research_match')
        table('逐筆 MAE／MFE', report)
        if not report.empty:
            complete = report.dropna(subset=['MAE_pct', 'MFE_pct'])
            if not complete.empty:
                metrics = ({label: np.average(comparison[label], weights=comparison['條件筆數'])
                            for label in ('基準 MAE 中位數', '條件 MAE 中位數', '基準 MFE 中位數', '條件 MFE 中位數')}
                           if not comparison.empty else
                           {'MAE 中位數': complete.MAE_pct.median(), 'MFE 中位數': complete.MFE_pct.median()})
                result['highlight'] = {
                    'figure': {'kind': 'bars', 'suffix': '%',
                               'items': [{'label': label, 'value': num(value), 'color': 'down' if 'MAE' in label else 'accent'}
                                         for label, value in metrics.items()]},
                    'stats': [[label, f'{value:+.3f}%'] for label, value in metrics.items()] + [
                        ['持倉中位數', f'{complete["持倉分鐘"].median():,.1f} 分鐘'], ['有效交易', f'{len(complete):,}']]}
            table('MAE／MFE 描述統計', report[['MAE_pct', 'MFE_pct', '持倉分鐘']].describe().reset_index(names='統計量'))
            points = thin(report.dropna(subset=['MAE_pct', 'MFE_pct']), 5000)
            figure('交易最大不利／有利走勢', {'kind': 'scatter', 'x_title': 'MAE（%，不利）', 'y_title': 'MFE（%，有利）',
                                         'x': nums(points.MAE_pct), 'y': nums(points.MFE_pct),
                                         'text': points['交易編號'].astype(str).tolist(), 'tip': 'mae'})
        result['notes'].append('依交易進場時間篩選，走勢涵蓋完整持倉期間；僅使用完整落在持倉內的 K 棒。無完整 K 棒時顯示缺失，不填零；不推斷同根 K 棒內高低價先後。')
    elif tool == TOOLS[6]:
        observations = forward(config['horizon'])
        report, costs = walk_forward(observations, config['folds'], config['quantiles'], config['cost'])
        table('滾動樣本外驗證', report)
        table('樣本外成本敏感度', costs)
        if not report.empty:
            categories = report['輪次'].astype(str).tolist()
            figure('訓練與樣本外表現', {'kind': 'grouped', 'categories': categories, 'x_title': '驗證輪次',
                                     'y_title': '平均淨報酬（%）',
                                     'series': [{'name': column, 'values': nums(report[column])}
                                                for column in ['訓練淨報酬_pct', '測試淨報酬_pct', '測試基準_pct']]})
        else:
            result['notes'].append('樣本不足或指標無變化，無法建立滾動驗證。至少需要 30 筆有效的完整前瞻樣本。')
        result['notes'].append('前半段先訓練，再逐段擴大訓練窗；每輪僅用訓練資料選平均淨報酬最佳的分位區間，固定切點後檢驗下一段。訓練目標期間跨入測試區的樣本會排除。')
    elif tool == TOOLS[7]:
        report, details, _ = conditional_returns(bars, field, population_mask,
            config.get('conditions', []), config.get('match', 'AND'), config['horizons'],
            config['end'], config['side'], config['cost'], matches=condition_hits, forward=shared.get('forward'))
        table('組合條件後續報酬', report)
        table('符合條件的前瞻樣本', details)
        if not report.empty:
            categories, series = _grouped(report.assign(後續棒數=report['後續棒數'].astype(str)), '後續棒數', '樣本',
                                          '平均淨報酬_pct')
            figure('組合條件 vs 母體報酬', {'kind': 'grouped', 'categories': categories, 'series': series,
                                        'x_title': '後續原始 K 棒數', 'y_title': '平均淨報酬（%）'})
        result['notes'].append('條件值只使用訊號棒的欄位；確認自行建立的指標沒有引用未來資料。不同棒數各自排除統計終點以後才完成的目標樣本。')
    if tool in (TOOLS[1], TOOLS[3], TOOLS[6], TOOLS[7]):
        result['notes'].append('報酬為訊號棒收盤至後續 N 根收盤的方向性變化，扣除設定的來回成本；只保留目標時間不超過統計終點的樣本。樣本可能重疊，並非原策略重跑或可直接加總的資金曲線。')
    return result


def compute_batch(bars, records, selected, config, report=None):
    from research_scores import score_tool

    shared = shared_analysis(bars, records, selected, config, reuse_forward=True)
    results, scores = [], []
    for index, tool in enumerate(TOOLS):
        if report is not None:
            report(index+1, tool)
        current = dict(config, tool=tool)
        reason = None
        if index in (2, 5) and records.empty:
            reason = '缺少所選商品的回測交易紀錄。'
        elif index == 5 and not {'high', 'low'}.issubset(bars):
            reason = '所選資料缺少 high 或 low。'
        elif index in (1, 3, 6, 7) and 'close' not in bars:
            reason = '所選資料缺少 close。'
        elif index == 7 and not config['conditions']:
            reason = '此批分析未使用組合條件。'
        if reason is None:
            try:
                result = compute(bars, records, selected, current, shared)
            except (ValueError, KeyError, TypeError) as error:
                reason = f'此工具無法分析：{error}'
        if reason:
            result = dict(tables=[], figures=[], notes=[], quality=shared['quality'], unavailable=reason)
        scores.append(score_tool(index, result, current))
        result.pop('score_data', None)
        results.append(result)
    return results, scores, shared['mask'], shared.get('timeline')


# ------------------------------------------------------------------ 表格序列化
def cell(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime('%Y-%m-%d %H:%M:%S') if not pd.isna(value) else None
    if isinstance(value, pd.Timedelta):
        return str(value)
    if isinstance(value, pd.Interval):
        return str(value)
    if hasattr(value, 'item'):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return '∞' if value > 0 else '−∞'
        return value
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime('%Y-%m-%d %H:%M:%S')
    try:
        import datetime
        if isinstance(value, datetime.datetime):
            return value.strftime('%Y-%m-%d %H:%M:%S')
    except Exception:
        pass
    return str(value)


def table_payload(frame, limit=1000, preview_over=5000):
    '''與 Streamlit 版相同：超過 5,000 筆只預覽前 1,000 筆'''
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    total = int(len(frame))
    shown = frame.head(limit) if total > preview_over else frame
    columns = [str(c) for c in shown.columns]
    numeric = [bool(pd.api.types.is_numeric_dtype(shown[c]) and not pd.api.types.is_bool_dtype(shown[c]))
               for c in shown.columns]
    rows = [[cell(v) for v in row] for row in shown.itertuples(index=False, name=None)]
    return {'columns': columns, 'numeric': numeric, 'rows': rows, 'total': total, 'truncated': total > preview_over}
