"""Scoring rules for one completed batch of field research."""
import numpy as np
import pandas as pd


AXES = ('欄位分布', '分位報酬', '進場比較', '時間穩定', '特徵獨立性', '持倉風險', '樣本外驗證', '條件效應')
DEFAULT_WEIGHTS = (5, 15, 10, 15, 5, 10, 25, 15)


def balance_weights(weights, index=None, value=None):
    """Allocate exactly 100 percentage points, keeping the edited weight fixed."""
    units = [round(weight*100) for weight in weights]
    remaining = [position for position in range(len(units)) if position != index]
    budget = 10_000
    if index is not None:
        units[index] = round(min(100., max(0., value))*100)
        budget -= units[index]
    proportions = [units[position] for position in remaining]
    if not any(proportions):
        proportions = [DEFAULT_WEIGHTS[position] for position in remaining]
    total = sum(proportions)
    allocations = [divmod(budget*weight, total) for weight in proportions]
    spare = budget - sum(points for points, _ in allocations)
    priority = sorted(range(len(allocations)), key=lambda position: -allocations[position][1])
    for i, position in enumerate(remaining):
        units[position] = allocations[i][0] + (i in priority[:spare])
    return [unit/100 for unit in units]


def _fraction(value):
    return float(np.clip(value, 0., 1.))


def _signed(value, reference):
    return _fraction(.5+.5*value/reference)


def _score(evidence, *parts):
    return {'value': sum(points for _, points, _ in parts), 'evidence': evidence, 'parts': parts}


def _unavailable(reason):
    return {'value': None, 'evidence': reason, 'parts': ()}


def _consistency(values):
    return float((np.sign(values)+1).mean()/2)


def _effect_score(values, minimum, reference, evidence, label):
    if len(values) < minimum or not np.isfinite(values).all():
        return _unavailable('可比較的期間或足夠樣本不足。')
    effect = float(np.median(values))
    consistency = _consistency(values)
    return _score(evidence,
                  (label, 60*_signed(effect, reference), 60),
                  ('正向期間比例（持平半分）', 40*consistency, 40))


def score_tool(index, result, config):
    """Use the batch's statistics and explicit prerequisites rather than guessing a score."""
    if result.get('unavailable'):
        return _unavailable(result['unavailable'])
    tables = dict(result['tables'])
    minimum, reference = config['score_minimum'], config['score_reference']
    empty = pd.DataFrame()
    if index == 0:
        info = result['quality']
        n = info['有效']
        stats = tables.get('describe', empty)
        if n < minimum or stats.empty:
            return _unavailable(f'有效 K 棒 {n:,} 根，最低需 {minimum} 根。')
        q1, q3 = stats.set_index('統計量')['值'].loc[['25%', '75%']]
        distinct = result['score_data']['distinct']
        return _score(f'有效 {n:,}／{info["總筆數"]:,} 根；P25–P75：{q1:,.5f} ～ {q3:,.5f}；相異值 {distinct:,} 個。',
                      ('有效資料比例', 50*n/info['總筆數'], 50),
                      ('分布可辨識度（相異值與四分位距）', 25*_fraction((distinct-1)/4)+25*float(q3 > q1), 50))
    if index == 1:
        report = tables.get('分位數條件表現', empty)
        effects = []
        for _, part in report.groupby('後續棒數') if not report.empty else ():
            part = part.sort_values('指標最小')
            if len(part) >= 2 and min(part['樣本數'].iloc[[0, -1]]) >= minimum:
                effects.append(part['平均淨報酬_pct'].iloc[-1]-part['平均淨報酬_pct'].iloc[0])
        return _effect_score(np.array(effects), 1, reference,
                             f'{len(effects)}／{len(config["horizons"])} 組棒數可比較；高分位減低分位，中位差 {np.median(effects) if effects else np.nan:+.4f}%。',
                             '高低分位淨報酬差')
    if index == 2:
        comparison = result.get('score_data', {}).get('entry_groups')
        if comparison is None:
            return _unavailable('缺少可對齊的獲利或虧損進場資料。')
        winners, losers, scale, aligned, total = comparison
        if min(len(winners), len(losers)) < minimum or not scale or not total:
            return _unavailable(f'去重後獲利組 {len(winners):,} 筆、虧損組 {len(losers):,} 筆，或合併四分位距為零。')
        gap = abs(float(winners.median()-losers.median()))/scale
        return _score(f'獲利／虧損 {len(winners):,}／{len(losers):,} 筆；中位數絕對差為合併 IQR 的 {gap:.3f} 倍；進場對齊 {aligned:,}／{total:,} 筆。',
                      ('分布差異（達 1 個合併 IQR 滿分）', 60*_fraction(gap), 60),
                      ('進場對齊覆蓋', 40*_fraction(aligned/total), 40))
    if index == 3:
        report = tables.get('分期淨報酬評估', empty)
        if report.empty:
            return _unavailable('沒有可比較的時間區段。')
        qualified = report.loc[report['樣本數'] >= minimum, '淨報酬差_pct'].dropna()
        if len(qualified) < 2:
            return _unavailable(f'只有 {len(qualified)} 個期間達最低樣本量。')
        tail = float(qualified.quantile(.25))
        return _score(f'{len(qualified)} 個有效期間；正向 {qualified.gt(0).sum()} 期；期間淨報酬差第 25 百分位 {tail:+.4f}%。',
                      ('跨期方向一致性（持平半分）', 60*_consistency(qualified), 60),
                      ('弱勢期間表現（第 25 百分位）', 40*_signed(tail, reference), 40))
    if index == 4:
        pairs = result.get('score_data', {}).get('correlation_pairs', [])
        valid = [(other, lag, corr, count) for other, lag, corr, count in pairs if count >= minimum and np.isfinite(corr)]
        if not valid:
            return _unavailable('未選擇比較欄位，或有效配對不足。')
        other, lag, corr, count = max(valid, key=lambda item: abs(item[2]))
        return _score(f'最高絕對 Spearman：{other}、落後 {lag} 棒，ρ={corr:+.3f}（{count:,} 筆）；有效配對組 {len(valid)}／{len(pairs)}。',
                      ('特徵獨立性（1 − 最大絕對相關）', 65*(1-abs(corr)), 65),
                      ('有效配對組比例', 35*len(valid)/len(pairs), 35))
    if index == 5:
        matched = tables.get('MAE／MFE 條件與基準配對', empty)
        if matched.empty or matched['條件筆數'].sum() < minimum:
            return _unavailable('需有條件組與同商品、方向、持倉長度的基準交易，並有足夠完整 K 棒。')
        mae, tail, mfe = [float(np.average(matched[column], weights=matched['條件筆數']))
                          for column in ('MAE 中位數改善', 'MAE 下尾改善', 'MFE 中位數差')]
        return _score(f'{int(matched["條件筆數"].sum()):,} 筆條件交易可比較；MAE 中位數改善 {mae:+.4f}%、下尾改善 {tail:+.4f}%；MFE 差 {mfe:+.4f}%。',
                      ('MAE 中位數與第 25 百分位改善', 30*_signed(mae, reference)+30*_signed(tail, reference), 60),
                      ('MFE 保留', 40*_signed(mfe, reference), 40))
    if index == 6:
        report = tables.get('滾動樣本外驗證', empty)
        qualified = report.loc[report['觸發筆數'] >= minimum] if not report.empty else empty
        deltas = ((qualified['測試淨報酬_pct']-qualified['測試基準_pct']).dropna()
                  if not qualified.empty else pd.Series(dtype=float))
        if len(deltas) < 2:
            return _unavailable(f'{len(deltas)}／{config["folds"]} 輪達最低觸發量，至少需要兩個有效測試輪。')
        middle, tail = deltas.median(), deltas.quantile(.25)
        return _score(f'{len(deltas)}／{config["folds"]} 輪達最低觸發量；正向 {deltas.gt(0).sum()} 輪；'
                      f'相對基準中位差 {middle:+.4f}%，下尾 {tail:+.4f}%。',
                      ('樣本外淨報酬相對基準', 60*_signed(middle, reference), 60),
                      ('正向測試輪比例（持平半分）', 25*_consistency(deltas), 25),
                      ('弱勢測試輪表現（第 25 百分位）', 15*_signed(tail, reference), 15))
    if not config.get('conditions'):
        return _unavailable('尚未設定手動或下拉條件。')
    report = tables.get('組合條件後續報酬', empty)
    detail = tables.get('符合條件的前瞻樣本', empty)
    if report.empty or detail.empty:
        return _unavailable('缺少符合條件的前瞻樣本。')
    returns = report.pivot(index='後續棒數', columns='樣本', values='平均淨報酬_pct')
    counts = report.pivot(index='後續棒數', columns='樣本', values='樣本數')
    days = detail.groupby('後續棒數').Time.agg(lambda times: times.dt.normalize().nunique())
    qualified = counts['符合組合條件'].ge(minimum) & counts['母體基準'].gt(counts['符合組合條件'])
    qualified &= days.reindex(counts.index).fillna(0).ge(2)
    delta = (returns['符合組合條件']-returns['母體基準']).loc[qualified].dropna()
    if delta.empty:
        return _unavailable('條件樣本未達最低筆數，未跨至少兩天，或條件組涵蓋整個母體。')
    min_days = int(days.loc[delta.index].min())
    signals = counts.loc[delta.index, '符合組合條件'].min()
    return _score(f'{len(delta)} 組棒數可比較；每組至少 {signals:,} 個訊號，涵蓋 {min_days} 天以上；'
                  f'相對母體淨報酬中位差 {delta.median():+.4f}%。',
                  ('條件淨報酬增益', 60*_signed(delta.median(), reference), 60),
                  ('跨棒數方向一致性（持平半分）', 25*_consistency(delta), 25),
                  ('訊號日期覆蓋（20 天滿分）', 15*_fraction(min_days/20), 15))


def aggregate_scores(scores, weights):
    weights = np.array(weights, dtype=float)
    total = float(weights.sum())
    included = [(score['value'], weight) for score, weight in zip(scores, weights)
                if score['value'] is not None and weight > 0]
    coverage = sum(weight for _, weight in included)
    value = sum(score*weight for score, weight in included)/coverage if coverage else None
    return value, 100*coverage/total if total else 0., 100*weights/total if total else weights
