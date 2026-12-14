"""Counterfactual exit rules replayed on each episode's per-bar book path.

Every rule is checked on the bar close of the book P&L (the strategy decides at bar
open, so a close-based trigger filled at about that close is the reachable version;
no intra-bar ordering is assumed).  Thresholds are price points per lot: book points
divided by the largest position held so far, so adds and partial exits do not inflate
the trigger.  If a rule never fires, the episode keeps its actual result.  Exiting
early also drops every add-on that happened after the trigger; no new adds are made.
"""
import numpy as np
import pandas as pd

RULES = ('固定停利', '固定停損', '移動停利', '保本', '時間停損')
PARAM_LABEL = {'固定停利': '停利（點/口）', '固定停損': '停損（點/口）', '移動停利': '自高點回落（點/口）',
               '保本': '啟動獲利（點/口）', '時間停損': '持倉 K 棒數'}
QUANTILES = np.r_[np.linspace(.1, .9, 9), .95, .98]


def _close_cost(qty, price, costs):
    fee, tax, slip = costs.get('fee', 0.), costs.get('tax_pct', 0.)/100, costs.get('slippage', 0.)
    point = float(costs.get('point_value') or 1.)
    return np.abs(qty)*(fee+point*(slip+np.abs(price)*tax))


def prepare(points_paths, unit_paths, episodes, unit_costs):
    """Per episode arrays: per-lot points (trigger), unit value if exited at that bar, actual result."""
    out = []
    for _, row in episodes.iterrows():
        number = int(row['持倉'])
        pts, val = points_paths.get(number), unit_paths.get(number)
        if pts is None or val is None or pts.empty:
            continue
        held = (pts.qty.to_numpy(float) != 0) & (pts.time.to_numpy() < np.datetime64(pd.Timestamp(row['結束'])))
        if not held.any():
            continue
        qty = np.abs(pts.qty.to_numpy(float))[held]
        scale = np.maximum.accumulate(qty)
        per_lot = pts.close.to_numpy(float)[held]/np.where(scale > 0, scale, 1.)
        value = val.close.to_numpy(float)[held]-_close_cost(val.qty.to_numpy(float)[held], val.price.to_numpy(float)[held], unit_costs)
        out.append({'持倉': number, '開始': row['開始'], 'per_lot': per_lot, 'value': value,
                    'reach': np.maximum.accumulate(val.close.to_numpy(float)[held]),
                    'actual': float(row['淨損益']), 'actual_reach': float(row['可達MFE'])})
    return out


def _nice(values):
    out = []
    for v in values:
        if not np.isfinite(v) or v <= 0:
            continue
        digits = max(0, int(np.floor(np.log10(v)))-1)
        rounded = float(round(v/10**digits)*10**digits)
        if rounded > 0 and rounded not in out:
            out.append(rounded)
    return out


def grids(prepared):
    mfe = np.array([p['per_lot'].max() for p in prepared]) if prepared else np.array([])
    mae = np.array([-p['per_lot'].min() for p in prepared]) if prepared else np.array([])
    bars = np.array([len(p['per_lot']) for p in prepared]) if prepared else np.array([])
    favourable = mfe[mfe > 0]
    adverse = mae[mae > 0]
    return {'固定停利': _nice(np.quantile(favourable, QUANTILES)) if len(favourable) else [],
            '固定停損': _nice(np.quantile(adverse, QUANTILES)) if len(adverse) else [],
            '移動停利': _nice(np.quantile(favourable, QUANTILES)) if len(favourable) else [],
            '保本': _nice(np.quantile(favourable, QUANTILES)) if len(favourable) else [],
            '時間停損': sorted({int(max(1, round(v))) for v in np.quantile(bars, QUANTILES)}) if len(bars) else []}


def _trigger(rule, per_lot, param):
    """Index of the first bar (close) where the rule fires, or -1."""
    if rule == '固定停利':
        hit = per_lot >= param
    elif rule == '固定停損':
        hit = per_lot <= -param
    elif rule == '移動停利':
        hit = per_lot <= np.maximum.accumulate(per_lot)-param
    elif rule == '保本':
        armed = np.maximum.accumulate(per_lot) >= param
        hit = armed & (per_lot <= 0)
    else:  # 時間停損：第 param 根收盤仍未獲利就出場
        index = int(param)-1
        return index if index < len(per_lot) and per_lot[index] <= 0 else -1
    return int(np.argmax(hit)) if hit.any() else -1


def simulate(prepared, grid, split=.7):
    """One row per (rule, parameter): totals for all / in-sample / out-of-sample vs the actual exits."""
    if not prepared:
        return pd.DataFrame()
    order = np.argsort([pd.Timestamp(p['開始']).value for p in prepared], kind='stable')
    cut = int(np.ceil(len(order)*split))
    sample = np.zeros(len(prepared), bool)
    sample[order[:cut]] = True
    actual = np.array([p['actual'] for p in prepared])
    actual_giveback = np.array([p['actual_reach']-p['actual'] for p in prepared])
    rows = []
    for rule in RULES:
        for param in grid.get(rule, []):
            result, giveback, fired = actual.copy(), actual_giveback.copy(), np.zeros(len(prepared), bool)
            for k, p in enumerate(prepared):
                index = _trigger(rule, p['per_lot'], param)
                if index >= 0:
                    fired[k] = True
                    result[k] = p['value'][index]
                    giveback[k] = max(0., p['reach'][index]-result[k])
            delta = result-actual
            rows.append({'規則': rule, '參數': param, '觸發%': round(100*fired.mean(), 1),
                         '淨損益': round(float(result.sum())), '差異（全期）': round(float(delta.sum())),
                         '差異（樣本內）': round(float(delta[sample].sum())), '差異（樣本外）': round(float(delta[~sample].sum())),
                         '勝率%': round(100*float((result > 0).mean()), 1), '平均回吐': round(float(giveback.mean())),
                         '改善筆數%': round(100*float((delta > 0).mean()), 1)})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    best = table.groupby('規則')['差異（樣本內）'].transform('max')
    table['樣本內最佳'] = table['差異（樣本內）'].eq(best) & best.gt(0)
    return table


def actual_summary(prepared, split=.7):
    actual = np.array([p['actual'] for p in prepared])
    order = np.argsort([pd.Timestamp(p['開始']).value for p in prepared], kind='stable')
    cut = int(np.ceil(len(order)*split))
    cutoff = pd.Timestamp(prepared[order[cut]]['開始']) if cut < len(order) else None
    return {'淨損益': round(float(actual.sum())), '勝率%': round(100*float((actual > 0).mean()), 1),
            '平均回吐': round(float(np.mean([p['actual_reach']-p['actual'] for p in prepared]))),
            '筆數': len(prepared), '樣本內筆數': cut, '樣本外起點': None if cutoff is None else cutoff.strftime('%Y-%m-%d')}
