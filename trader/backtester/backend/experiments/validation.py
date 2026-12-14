"""Run a frozen strategy in disjoint, chronological simulation windows."""
import math
import sys
from types import ModuleType

import pandas as pd

from exposure import label_sessions, local_times


def validation_windows(settings, *, max_windows=12):
    start, end = (pd.Timestamp(settings[key]).normalize() for key in ('start', 'end'))
    train, test = settings['train_months'], settings['test_months']
    if any(type(value) is not int or not 1 <= value <= 60 for value in (train, test)):
        raise ValueError('樣本內與樣本外月數須介於 1 到 60')
    periods = []
    turn = start + pd.DateOffset(months=train)
    while True:
        stop = turn + pd.DateOffset(months=test)
        if stop > end + pd.Timedelta(days=1):
            break
        periods.append((start, turn, stop))
        if max_windows is not None and len(periods) > max_windows:
            raise ValueError(f'每次最多執行 {max_windows} 組驗證，請縮短日期或增加樣本外月數')
        turn = stop
        start = turn - pd.DateOffset(months=train)
    if not periods:
        raise ValueError('日期範圍不足以容納一組完整的樣本內與樣本外區間')
    return periods


def truncate_source(source, stop):
    if isinstance(source, dict):
        return {key: truncate_source(frame, stop) for key, frame in source.items()}
    if source is None:
        raise ValueError('引擎未提供原始 KBar，無法隔離驗證區間')
    times = local_times(source.Time)
    return source.loc[times <= stop].copy()


def run_validation(workspace, version, mode, settings, engine_factory, engine_settings, report):
    from runner import strategy_package, simulation_progress, attach_equity
    from preferences import load_evaluation
    costs = load_evaluation().get('costs')

    periods = validation_windows(settings)
    package, root = strategy_package(workspace)
    for folder in (workspace.parent, root):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    code = compile(version['source'], str(workspace), 'exec')

    def strategy_config():
        # Register the module for decorators that resolve the defining namespace.
        module = ModuleType('__backtest_validation__')
        module.__dict__.update(__file__=str(workspace), __package__=package)
        sys.modules[module.__name__] = module
        exec(code, module.__dict__)
        return module.StrategyConfig

    report(stage='讀取驗證資料')
    engine = engine_factory(engine_settings)
    initial_config = strategy_config()
    engine._ensure_datasets(initial_config)
    raw_short, raw_long = engine.data_short, engine.data_long
    if raw_short is None or raw_long is None:
        raise ValueError('驗證資料不足')
    selected = engine._normalize_kbars(raw_short if mode == 'short' else raw_long)
    primary = selected[engine._get_primary_scale(initial_config, selected)]
    times = local_times(primary.Time)
    initial_dates = label_sessions(times, ())
    dates = initial_dates.loc[initial_dates.session.eq('日盤'), 'date'].dropna()
    sessions = label_sessions(times, dates).assign(time=times).dropna(subset=['date'])
    trading_bounds = sessions.groupby('date').time.agg(['min', 'max'])
    total = 2*len(periods)
    rows = []
    try:
        for fold, (start, turn, stop) in enumerate(periods, 1):
            for phase, left, right in [('樣本內', start, turn), ('樣本外', turn, stop)]:
                report(stage=f'第 {fold} 組 · {phase}準備特徵')
                end = right - pd.Timedelta(days=1)
                coverage = trading_bounds.loc[(trading_bounds.index >= left) & (trading_bounds.index < right)]
                window = {'組別': fold, '區間': phase, '起日': left.date().isoformat(), '迄日': end.date().isoformat()}
                if coverage.empty or dates.min() > left + pd.Timedelta(days=7) or dates.max() < end - pd.Timedelta(days=7):
                    raise ValueError(f'第 {fold} 組 {phase}缺少覆蓋該區間的日盤資料')
                first_bar, cutoff = coverage['min'].min(), coverage['max'].max()
                # Exclude all future bars from feature preparation. Earlier bars
                # warm up indicators, only the declared window can place trades.
                isolated = type(engine)(account_name=engine.account_name,
                                        data_short=truncate_source(raw_short, cutoff),
                                        data_long=truncate_source(raw_long, cutoff),
                                        data_path=engine.data_path)
                config = strategy_config()
                isolated._prepare_features(config)
                report(stage=f'第 {fold} 組 · {phase}策略模擬')
                def pulse(**event):
                    report(**{**event, 'stage': f'第 {fold} 組 · {phase}策略模擬'})
                with simulation_progress(isolated, pulse):
                    result = isolated.run(config, mode=mode, window=(first_bar, cutoff))
                records = result['Records']
                # 回撤用全站統一的權益 MDD 定義：窗內逐根 K 棒計價、含持倉中的浮動虧損、扣成本，% 以資金為分母
                try:
                    attach_equity(result, isolated, mode, config, costs, (pd.Timestamp(first_bar).isoformat(), pd.Timestamp(cutoff).isoformat()))
                except Exception:  # 權益計算失敗不影響驗證本身
                    pass
                summary = result['Summary']
                rows.append({**window, '資料交易日': len(coverage),
                             '交易筆數': len(records), '總損益': finite(summary.get('TotalProfit', 0)),
                             '勝率': finite(summary.get('WinRate')), '盈虧比': finite(summary.get('ProfitRatio')),
                             '權益 MDD': finite(summary.get('EquityMDD')),
                             '權益 MDD（% 資金）': finite(summary.get('EquityMDDPct'))})
                del isolated, result, records
                report(stage='樣本外驗證', current=len(rows), total=total)
    finally:
        sys.modules.pop('__backtest_validation__', None)
    return {'validation': rows, 'strategy_sha256': version['sha256'], 'mode': mode}


def finite(value):
    if value is None:
        return None
    return float(value) if math.isfinite(float(value)) else None
