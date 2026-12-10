"""Synthetic-only research tests: python -m unittest discover -s trader/backtester -p check_research.py."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import sys
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research import (research_frame, entry_samples, selection_mask, describe, density,
                      forward_samples, quantile_report, time_stability, lag_relationship,
                      excursions, walk_forward, conditional_returns)
from research_features import (calculate_features, calculate_python_features, feature_program,
                               python_features, strategy_feature_preview)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch('preferences.FILTERS_PATH', Path(directory.name)/'filters.json'))
        n = 600
        times = pd.date_range('2026-01-01 09:00', periods=n, freq='min')
        x = np.arange(n)
        self.bars = pd.DataFrame({'Time': times, 'tTime': times+pd.Timedelta(minutes=1),
            'close': 100+np.sin(x/10)+x*.01, 'high': 102+np.sin(x/10)+x*.01,
            'low': 98+np.sin(x/10)+x*.01, 'ATR': 10+np.sin(x/20), 'other': x.astype(float)})
        self.records = pd.DataFrame({'open_Time': times[[2, 2, 10, 200]],
            'close_Time': times[[6, 8, 14, 230]], 'entry_price': [100.]*4,
            'profit': [10., -5., 0., 30.], 'trade_type': ['long', 'short', 'long', 'long']})

    def config(self, tool):
        return dict(field='ATR', tool=tool, start=str(self.bars.Time.min()), end=str(self.bars.tTime.max()),
            scope='all', bins=20, bandwidth=1., threshold=10., horizons=[5, 20], horizon=5,
            quantiles=5, side=1, cost=2., folds=3, others=['other'], lags=[0, 2],
            period='month', selected_only=False, appearance='light', bars_token='synthetic')

    def test_schema_aliases_timezone_and_input_immutability(self):
        original = self.bars.rename(columns={'Time': 'time', 'close': 'Close', 'high': 'High'})
        original['time'] = original.time.dt.tz_localize('Asia/Taipei')
        expected = original.copy(deep=True)
        result = research_frame(original, ['ATR', 'high', 'close'])
        self.assertIn('high', result)
        self.assertIn('close', result)
        self.assertIsNone(result.Time.dt.tz)
        pd.testing.assert_frame_equal(original, expected)

    def test_describe_and_kde_handle_invalid_and_constant_values(self):
        stat, quality = describe(pd.Series([1., 2., 3., 4., np.nan, np.inf, -np.inf]))
        self.assertEqual(quality, {'總筆數': 7, '有效': 4, '缺失': 1, '非有限': 2})
        self.assertEqual(stat.loc['50%', '值'], 2.5)
        self.assertEqual(stat.loc['25%', '值'], 1.75)
        self.assertFalse(len(density(pd.Series([3.]*10))['x']))
        dist = density(pd.Series(np.linspace(-3, 3, 20001)), max_sample=500)
        self.assertEqual(dist['sample'], 500)
        self.assertTrue(np.isfinite(dist['y']).all())
        self.assertGreater(np.trapezoid(dist['y'], dist['x']), .98)

    def test_trade_intervals_use_union_not_enclosing_range(self):
        selected = self.records.iloc[[0, 2]]
        mask = selection_mask(self.bars, self.records, 'ATR', self.bars.Time.min(), self.bars.Time.max(), 'trades', selected)
        self.assertEqual(np.flatnonzero(mask).tolist(), list(range(2, 7))+list(range(10, 15)))
        empty = selection_mask(self.bars, self.records, 'ATR', self.bars.Time.min(), self.bars.Time.max(), 'trades', pd.DataFrame())
        self.assertFalse(empty.any())

    def test_entry_alignment_never_uses_future_signal_and_deduplicates(self):
        entries = entry_samples(self.bars, self.records, 'ATR')
        self.assertEqual(entries.bar_id.astype(int).tolist(), [1, 1, 9, 199])
        self.assertTrue(entries.available.le(entries.open_Time).all())
        self.assertTrue(entries.signal_Time.lt(entries.open_Time).all())
        mask = selection_mask(self.bars, self.records, 'ATR', self.bars.Time.min(), self.bars.Time.max(), 'entry')
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 9, 199])
        fallback = entry_samples(self.bars.drop(columns='tTime'), self.records, 'ATR')
        self.assertEqual(fallback.bar_id.astype(int).tolist(), [1, 1, 9, 199])

    def test_forward_horizons_respect_end_direction_cost_and_full_bars(self):
        bars = self.bars.iloc[:5].copy()
        bars['close'] = [100., 110., 121., 133.1, 146.41]
        mask = np.ones(5, dtype=bool)
        samples = forward_samples(bars, 'ATR', 1, mask, bars.Time.iloc[3], side=-1, cost_bps=10)
        self.assertEqual(len(samples), 2)  # Target availability is tTime, not bar start.
        np.testing.assert_allclose(samples.net_pct, [-10.1, -10.1])
        self.assertTrue(samples.target_Time.le(bars.Time.iloc[3]).all())
        self.assertEqual(quantile_report(samples, 5)['樣本數'].sum(), 2)

    def test_mae_mfe_exclude_partial_entry_and_exit_bars(self):
        bars = self.bars.iloc[:4].copy()
        bars['high'] = [1000., 110., 1000., 1000.]
        bars['low'] = [1., 95., 1., 1.]
        records = pd.DataFrame({'open_Time': [bars.Time.iloc[0]+pd.Timedelta(seconds=30)]*2,
            'close_Time': [bars.Time.iloc[2]+pd.Timedelta(seconds=30)]*2,
            'entry_price': [100., 100.], 'trade_type': ['long', 'short']})
        result = excursions(bars, records)
        self.assertEqual(result['完整K棒數'].tolist(), [1, 1])
        np.testing.assert_allclose(result.MFE_pct, [10., 5.])
        np.testing.assert_allclose(result.MAE_pct, [-5., -10.])
        records['close_Time'] = records.open_Time+pd.Timedelta(seconds=1)
        result = excursions(bars, records)
        self.assertTrue(result.MFE_pct.isna().all())

    def test_walk_forward_purges_labels_and_freezes_training_cutpoints(self):
        samples = forward_samples(self.bars, 'ATR', 20, np.ones(len(self.bars), dtype=bool), self.bars.tTime.max())
        report, costs = walk_forward(samples, 3, 5, 2.)
        self.assertEqual(len(report), 3)
        self.assertTrue(report['訓練最晚目標'].lt(report['測試起始']).all())
        changed = samples.copy()
        changed.loc[changed.Time.ge(report['測試起始'].iloc[0]), ['feature', 'net_pct']] = 1e6
        altered, _ = walk_forward(changed, 3, 5, 2.)
        columns = ['規則下界_不含', '規則上界_含', '訓練淨報酬_pct']
        pd.testing.assert_series_equal(report[columns].iloc[0], altered[columns].iloc[0])
        self.assertTrue(costs['平均淨報酬_pct'].diff().dropna().le(0).all())

    def test_combined_conditions_count_forward_bars_before_filtering(self):
        bars = self.bars.copy()
        bars['tag'] = np.where(np.arange(len(bars)) % 10 == 0, 'signal', 'other')
        bars['ATR'] = np.nan  # An unrelated missing main field must not remove returns.
        conditions = [dict(field='tag', op='等於', value='signal'), dict(field='other', op='小於', value='25')]
        expected = bars.copy(deep=True)
        report, details, mask = conditional_returns(bars, 'ATR', np.ones(len(bars), bool), conditions,
            'AND', [5, 60, 120], bars.tTime.max(), cost_bps=10.)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 10, 20])
        self.assertEqual(report.loc[report['樣本'].eq('符合組合條件'), '樣本數'].tolist(), [3, 3, 3])
        for horizon in [5, 60, 120]:
            observed = details.loc[details['後續棒數'].eq(horizon)]
            returns = (bars.close.iloc[np.array([0,10,20])+horizon].to_numpy()/bars.close.iloc[[0,10,20]].to_numpy()-1)*100-.1
            np.testing.assert_allclose(observed.net_pct, returns)
        pd.testing.assert_frame_equal(bars, expected)
        empty, _, _ = conditional_returns(bars, 'ATR', np.ones(len(bars), bool),
            [dict(field='tag', op='等於', value='missing')], 'AND', [5], bars.tTime.max())
        self.assertEqual(empty.loc[empty['樣本'].eq('符合組合條件'), '樣本數'].iloc[0], 0)

    def test_combined_datetime_or_conditions_and_endpoint_use_exact_seconds(self):
        conditions = [dict(field='Time', op='介於', value='2026-01-01 09:02:30', upper='2026-01-01 09:04:30'),
                      dict(field='other', op='等於', value='10')]
        end = self.bars.tTime.iloc[12]
        report, details, mask = conditional_returns(self.bars, 'ATR', np.ones(len(self.bars), bool),
            conditions, 'OR', [5], end, side=-1)
        self.assertEqual(np.flatnonzero(mask).tolist(), [3, 4, 10])
        self.assertEqual(details.Time.tolist(), self.bars.Time.iloc[[3,4]].tolist())
        self.assertTrue(details.target_Time.le(end).all())
        self.assertEqual(report.loc[report['樣本'].eq('符合組合條件'), '樣本數'].iloc[0], 2)

    def test_formula_uses_original_bars_and_supports_typed_filter_rows(self):
        bars = self.bars.assign(std15=11., cum_high=self.bars.close + np.where(self.bars.other < 3, 40, 0))
        conditions = [dict(field='other', op='大於', value='0'),
                      dict(expression='atr < std15 and (atr * 3 < cum_high - price)')]
        _, details, mask = conditional_returns(bars, 'ATR', np.ones(len(bars), bool), conditions,
                                               'AND', [5], bars.tTime.max())
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 2])
        self.assertEqual(details.target_Time.tolist(), bars.tTime.iloc[[6, 7]].tolist())

    def test_formula_reports_unknown_fields_and_rejects_calls(self):
        from filters import apply_filters
        for expression in ('missing > 3', 'ATR.shift(-1) > 3', 'ATR + 3', 'ATR ** 4 > 3'):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                apply_filters(self.bars, [dict(expression=expression)])
        data = pd.DataFrame({'x': [0., 2., np.nan], 'tag': ['A', 'B', 'B']})
        matched = apply_filters(data, [dict(expression='not (5 / x > 3) or tag == "A"')])
        self.assertEqual(matched.index.tolist(), [0, 1])

    def test_monthly_stats_and_positive_lag_are_exact(self):
        bars = pd.DataFrame({'Time': pd.to_datetime(['2025-12-31', '2026-01-01', '2026-01-02']),
                             'x': [1., 2., 9.], 'y': [0., 1., 2.]})
        report = time_stability(bars, 'x', [True]*3)
        self.assertEqual(report['樣本數'].tolist(), [1, 2])
        self.assertEqual(report['中位數'].tolist(), [1., 5.5])
        lag = lag_relationship(self.bars, 'other', 'other', np.ones(len(self.bars), dtype=bool), [0, 5])
        np.testing.assert_allclose(lag.Spearman, [1., 1.])
        self.assertEqual(lag['樣本數'].tolist(), [600, 595])

    def test_export_preserves_python_source_and_matches_research(self):
        from workspace import STRATEGY_CLASSES, read_workspace, save_workspace

        function = """def rolling_zscore(df: pd.DataFrame, target_col):
    mean = df[target_col].shift().rolling(120).mean()
    std = df[target_col].shift().rolling(120).std()
    return (df[target_col] - mean) / std"""
        assignment = "df['z_atr'] = rolling_zscore(df, 'ATR')"
        program = python_features(function, assignment)
        expected = calculate_python_features(self.bars, program, '1T')
        self.assertNotIn('z_atr', self.bars)
        draft = """class StrategyConfig:
    Features = ['ATR']

    @staticmethod
    def add_features(df, scale='1T'):
        return df
"""
        updated, diff = strategy_feature_preview(draft, program.names, program, '1T')
        self.assertIn(function.splitlines()[0], diff)
        self.assertIn(assignment, diff)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'configured_strategy.py'
            prefix = ''.join(f'class {name}:\n    pass\n\n' for name in STRATEGY_CLASSES[:-1])
            path.write_text(prefix+draft, encoding='utf-8')
            _, _, digest, blocks = read_workspace(path)
            with patch('workspace.ROOT', Path(folder)):
                save_workspace(path, {**blocks, 'StrategyConfig': updated}, digest)
            saved = path.read_text(encoding='utf-8')
        self.assertTrue(saved.startswith(prefix))
        namespace = {}
        exec(saved, namespace)
        config = namespace['StrategyConfig']
        self.assertEqual(config.Features, ['ATR', 'z_atr'])
        pd.testing.assert_frame_equal(config.add_features(self.bars.copy())[['z_atr']], expected)
        self.assertTrue(config.add_features(self.bars.copy(), scale='5T').z_atr.isna().all())


    def test_custom_functions_round_trip_to_strategy(self):
        from workspace import STRATEGY_CLASSES, read_workspace, save_workspace

        bars = self.bars.assign(name=np.where(np.arange(len(self.bars)) % 2, 'TX', 'MTX')).iloc[::-1]
        definitions = [('spread', 'max(ATR, sqrt(other))'), ('z_spread', 'normalize(spread)'), ('unused', 'ATR')]
        program, names = feature_program(bars.columns, definitions, 'normalize(x) = rolling_zscore(x, 5)', target='z_spread')
        research_values = calculate_features(bars, program)
        draft = """class StrategyConfig:
    Features = ['ATR']

    @staticmethod
    def add_features(df, scale='1T'):
        return df
"""
        updated, diff = strategy_feature_preview(draft, names, program, '1T')
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'configured_strategy.py'
            prefix = ''.join(f'class {name}:\n    pass\n\n' for name in STRATEGY_CLASSES[:-1])
            path.write_text(prefix+draft, encoding='utf-8')
            _, _, digest, blocks = read_workspace(path)
            with patch('workspace.ROOT', Path(folder)):
                save_workspace(path, {**blocks, 'StrategyConfig': updated}, digest)
            saved = path.read_text(encoding='utf-8')
        self.assertTrue(saved.startswith(prefix))
        namespace = {}
        exec(saved, namespace)
        strategy_config = namespace['StrategyConfig']
        self.assertEqual(strategy_config.Features, ['ATR', 'spread', 'z_spread'])
        self.assertIn('def custom_normalize', diff)
        actual = strategy_config.add_features(bars.copy())
        pd.testing.assert_frame_equal(actual[['spread', 'z_spread']], research_values)
        for _, group in actual.sort_values('Time').groupby('name'):
            past = group.spread.shift(1).rolling(5)
            expected = (group.spread - past.mean()) / past.std(ddof=0).replace(0, np.nan)
            pd.testing.assert_series_equal(group.z_spread, expected, check_names=False)
        self.assertTrue(strategy_config.add_features(bars.copy(), scale='5T').z_spread.isna().all())
        repeated, _ = strategy_feature_preview(updated, names, program, '1T')
        exec(repeated, namespace)
        self.assertEqual(namespace['StrategyConfig'].Features, ['ATR', 'spread', 'z_spread'])
        self.assertEqual(repeated.count('def _research_z_spread('), 1)
        self.assertEqual(repeated.count("df['z_spread'] = _research_z_spread_values['z_spread']"), 1)

    def test_update_python_feature_keeps_sibling_and_replaces_only_matching_assignments(self):
        draft = """class StrategyConfig:
    Features = ['ATR', 'early']

    @staticmethod
    def add_features(df, scale='1T'):
        if scale == '1T':
            df['early'] = df.ATR - 100
        df['unchanged'] = df.ATR + 1
        return df
"""
        original = python_features('def transform(df):\n    return df.ATR * 2',
                                   "df['derived'] = transform(df)\ndf['sibling'] = df['derived'] + 5")
        first, _ = strategy_feature_preview(draft, original.names, original, '1T')
        latest = python_features('def transform(df):\n    return df.ATR * 3',
                                 "df['derived'] = transform(df)")
        updated, diff = strategy_feature_preview(first, latest.names, latest, '1T')
        self.assertIn("-                df['derived'] = transform(df)", diff)
        manual = python_features('', "df['early'] = df.ATR * 4")
        updated, _ = strategy_feature_preview(updated, manual.names, manual, '1T')
        namespace = {}
        exec(updated, namespace)
        config = namespace['StrategyConfig']
        self.assertEqual(config.Features, ['ATR', 'early', 'derived', 'sibling'])
        result = config.add_features(self.bars.copy())
        np.testing.assert_allclose(result.derived, result.ATR * 3)
        np.testing.assert_allclose(result.sibling, result.ATR * 3 + 5)
        np.testing.assert_allclose(result.early, result.ATR * 4)
        np.testing.assert_allclose(result.unchanged, result.ATR + 1)

    def test_update_rapid_formula_dependency_used_by_unmodified_feature(self):
        draft = """class StrategyConfig:
    Features = ['ATR']

    @staticmethod
    def add_features(df, scale='1T'):
        return df
"""
        program, names = feature_program(self.bars.columns, [('first', 'ATR * 2'), ('second', 'first + 1')], '')
        original, _ = strategy_feature_preview(draft, names, program, '1T')
        latest, names = feature_program(self.bars.columns, [('first', 'ATR * 3')], '')
        updated, _ = strategy_feature_preview(original, names, latest, '1T')
        namespace = {}
        exec(updated, namespace)
        config = namespace['StrategyConfig']
        self.assertEqual(config.Features, ['ATR', 'first', 'second'])
        result = config.add_features(self.bars.copy())
        np.testing.assert_allclose(result['first'], result.ATR * 3)
        np.testing.assert_allclose(result['second'], result.ATR * 3 + 1)

    def test_balance_weights_preserves_requested_value_and_exact_total(self):
        from research_scores import DEFAULT_WEIGHTS, balance_weights

        raised = balance_weights(DEFAULT_WEIGHTS, 6, 40)
        self.assertEqual(raised, [4., 12., 8., 12., 4., 8., 40., 12.])
        concentrated = balance_weights(raised, 6, 100)
        self.assertEqual(concentrated[6], 100.)
        self.assertTrue(all(value == 0 for index, value in enumerate(concentrated) if index != 6))
        redistributed = balance_weights(concentrated, 6, 99.99)
        self.assertEqual(redistributed[6], 99.99)
        self.assertEqual(sum(round(value*100) for value in redistributed), 10_000)
        self.assertEqual(balance_weights([100]*8), [12.5]*8)
        self.assertEqual(balance_weights([0]*8), list(DEFAULT_WEIGHTS))


if __name__ == '__main__':
    unittest.main()
