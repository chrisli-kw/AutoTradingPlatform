"""Marked equity, run periods, rolling windows, position episodes and the composite score."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import preferences
from episodes import assign_episodes, build_episodes, classify_exits, condition_summary, exit_legs, exit_summary, peer_differences, add_legs, add_summary
import exit_rules
from equity import evaluate, resolve_costs, window_metrics, peak_quantity
from result_statistics import risk_counts
from rolling import rolling_windows, slice_continuous, window_statistics
from runner import run_period
from summary_score import raw_values, score, window_scores


def market():
    times = pd.date_range('2024-01-02 09:00', periods=10, freq='min')
    bars = pd.DataFrame({'Time': times, 'name': 'TX',
                         'Open': [100, 101, 102, 103, 99, 98, 97, 105, 106, 107],
                         'High': [101, 102, 103, 104, 100, 99, 98, 106, 107, 108],
                         'Low': [99, 100, 101, 98, 95, 96, 96, 104, 105, 106],
                         'Close': [101, 102, 103, 99, 98, 97, 97, 106, 107, 108]})
    bars['tTime'] = bars.Time.shift(-1).fillna(bars.Time.iloc[-1])
    # One base lot at bar 1 and one raise at bar 2; FIFO exits at bars 7 and 9.
    records = pd.DataFrame({'name': 'TX', 'entry_price': [101, 102], 'exit_price': [105, 107], 'qty': [1, 1],
                            'profit': [4, 5], 'open_Time': [times[1], times[2]], 'close_Time': [times[7], times[9]],
                            'open_reason': ['建倉 - c1', '加碼 - c3'], 'close_reason': ['停利 - c2', '停利 - c5'],
                            'trade_type': 'long'})
    return times, bars, records


COSTS = resolve_costs({'point_value': 10, 'fee': 1, 'tax_pct': 0, 'slippage': 0, 'capital': 1000})


class EquityTests(unittest.TestCase):
    def test_marks_unrealized_loss_at_bar_low_and_charges_costs(self):
        _, bars, records = market()
        summary, detail = evaluate(records, bars, COSTS)
        self.assertEqual(summary['NetProfit'], 90-4)
        self.assertEqual(summary['TradingCost'], 4)
        # Peak at bar 2 close 103: (103-101)+(103-102) = 3 points (=30) less 2 opening costs;
        # trough at bar 4 low 95: (95-101)+(95-102) = -13 points.
        self.assertEqual(summary['EquityMDD'], (1000-2-130)-(1000-2+30))
        self.assertAlmostEqual(summary['EquityMDDPct'], 100*summary['EquityMDD']/1000, places=2)
        self.assertEqual(detail['mdd_trough'], '2024-01-02T09:04:00')
        self.assertEqual(len(detail['episode_lows']), 1)

    def test_episode_counts_follow_threshold(self):
        _, bars, records = market()
        _, detail = evaluate(records, bars, COSTS)
        self.assertEqual(risk_counts(records, 1.5, -10., equity=detail)['DrawdownEpisodes'], 1)
        self.assertEqual(risk_counts(records, 1.5, -20., equity=detail)['DrawdownEpisodes'], 0)

    def test_automatic_costs_use_strategy_settings(self):
        config = type('Config', (), {'multipler': 50, 'margin': 18000})
        resolved = resolve_costs({'point_value': 0, 'capital': 0}, config, peak_quantity({'events': [(1, 'TX', 3), (2, 'TX', 2)]}))
        self.assertEqual((resolved['point_value'], resolved['capital']), (50., 90000.))
        self.assertTrue(resolved['auto_point_value'] and resolved['auto_capital'])

    def test_window_metrics_on_hourly_curve(self):
        _, bars, records = market()
        _, detail = evaluate(records, bars, COSTS)
        metrics = window_metrics(detail['curve'], pd.Timestamp('2024-01-02'), pd.Timestamp('2024-01-03'), 1000)
        self.assertEqual(round(metrics['profit']), 86)
        self.assertIsNone(window_metrics(detail['curve'], pd.Timestamp('2024-02-01'), pd.Timestamp('2024-03-01'), 1000))


class PeriodTests(unittest.TestCase):
    def test_run_period_slices_and_restores_prepared_bars(self):
        times = pd.date_range('2024-01-01', periods=6, freq='D')
        trades = np.array([{'Time': time} for time in times])
        engine = type('Engine', (), {})()
        engine.trades_by_mode = {'long': trades}
        engine.kbar_context = {'long': list(range(6))}
        with run_period(engine, 'long', ['2024-01-02', '2024-01-04']) as bounds:
            self.assertEqual([trade['Time'].day for trade in engine.trades_by_mode['long']], [2, 3, 4])
            self.assertEqual(engine.kbar_context['long'], [1, 2, 3])
            self.assertEqual(bounds[0][:10], '2024-01-02')
        self.assertIs(engine.trades_by_mode['long'], trades)
        with run_period(engine, 'long', ['', '']) as bounds:
            self.assertIsNone(bounds)
        with self.assertRaises(ValueError):
            with run_period(engine, 'long', ['2025-01-01', '']):
                pass

    def test_run_period_keeps_slices_in_memory(self):
        import runner
        times = pd.date_range('2024-01-01', periods=6, freq='D')
        trades = np.array([{'Time': time} for time in times])
        engine = type('Engine', (), {})()
        engine.trades_by_mode = {'long': trades}
        engine.kbar_context = {'long': list(range(6))}
        runner._PERIOD_SLICES.clear()
        with run_period(engine, 'long', ['2024-01-02', '2024-01-04']):
            first = engine.trades_by_mode['long']
        with run_period(engine, 'long', ['2024-01-02', '2024-01-04']):
            self.assertIs(engine.trades_by_mode['long'], first)   # 同一組起訖日直接取用記憶體中的切片
        self.assertIs(engine.trades_by_mode['long'], trades)
        for day in range(2, 7):
            with run_period(engine, 'long', [f'2024-01-0{day}', '']):
                pass
        self.assertLessEqual(len(runner._PERIOD_SLICES), runner._PERIOD_SLICE_LIMIT)
        engine.trades_by_mode['long'] = renewed = np.array([{'Time': time} for time in times])   # 重新初始化
        with run_period(engine, 'long', ['2024-01-02', '2024-01-04']):
            self.assertIsNot(engine.trades_by_mode['long'], first)
        self.assertTrue(all(value[0] is renewed for value in runner._PERIOD_SLICES.values()))

    def test_custom_period_replaces_run_period(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(preferences, 'PREFERENCES_PATH', Path(folder)/'p.json'):
            preferences.save_evaluation({'periods': {'long': ['2019-01-01', '']}, 'holdout': {'long': '2025-12-01'}})
            custom = preferences.run_evaluation('long', period=['2022/1/1', '2026-03-31'])
            self.assertEqual(custom['custom'], ['2022-01-01', '2026-03-31'])
            self.assertEqual(custom['period'], ['2022-01-01', '2025-11-30'])   # 保留期規則照樣套用
            self.assertNotIn('custom', preferences.run_evaluation('long'))
            self.assertNotIn('custom', preferences.run_evaluation('long', holdout_run=True, period=['2022-01-01', '']))
            with self.assertRaises(ValueError):
                preferences.run_evaluation('long', period=['2023-01-01', '2022-01-01'])
            with self.assertRaises(ValueError):
                preferences.run_evaluation('long', period=['2026-01-01', ''])   # 全部落在保留期

    def test_development_runs_stop_before_holdout(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(preferences, 'PREFERENCES_PATH', Path(folder)/'p.json'):
            preferences.save_evaluation({'periods': {'long': ['2019-01-01', '']}, 'holdout': {'long': '2025-12-01'}})
            self.assertEqual(preferences.run_evaluation('long')['period'], ['2019-01-01', '2025-11-30'])
            holdout = preferences.run_evaluation('long', holdout_run=True)
            self.assertEqual(holdout['period'], ['2025-12-01', ''])
            self.assertTrue(holdout['holdout']['run'])
            self.assertEqual(preferences.count_holdout_use('long'), 1)
            self.assertEqual(preferences.load_evaluation()['holdout_uses'], {'long': 1})
            with self.assertRaises(ValueError):
                preferences.run_evaluation('short', holdout_run=True)
            with self.assertRaises(ValueError):
                preferences.save_evaluation({'periods': {'long': ['2024-05-01', '2024-01-01']}})
            saved = json.loads((Path(folder)/'p.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['evaluation']['periods']['long'], ['2019-01-01', ''])


class RollingTests(unittest.TestCase):
    def test_overlapping_windows_drop_partial_tail(self):
        windows = rolling_windows('2019-01-01', '2019-12-31', 3, 1)
        self.assertEqual(len(windows), 10)
        self.assertEqual(windows[0], (pd.Timestamp('2019-01-01'), pd.Timestamp('2019-04-01')))
        self.assertEqual(windows[-1][1], pd.Timestamp('2020-01-01'))
        with self.assertRaises(ValueError):
            rolling_windows('2019-01-01', '2019-02-01', 3, 1)

    def test_slices_use_the_stored_curve(self):
        _, bars, records = market()
        _, detail = evaluate(records, bars, COSTS)
        record = {'Records': records, 'metadata': {'equity': detail}}
        rows = slice_continuous(record, [(pd.Timestamp('2024-01-01'), pd.Timestamp('2024-02-01'))])
        self.assertEqual(rows.loc[0, '淨損益'], 86)
        self.assertEqual(rows.loc[0, '平倉筆數'], 2)
        stats = window_statistics(rows)
        self.assertEqual((stats['窗數'], stats['獲利窗比例%']), (1, 100.))


class EpisodeTests(unittest.TestCase):
    def test_raise_and_partial_exits_form_one_episode(self):
        _, bars, records = market()
        ids, bounds = assign_episodes(records)
        self.assertEqual(ids.tolist(), [0, 0])
        self.assertEqual(len(bounds), 1)
        episodes, paths = build_episodes(records, bars, COSTS, paths=True)
        row = episodes.iloc[0]
        self.assertEqual((row['淨損益'], row['成本'], row['基礎倉損益'], row['加碼損益'], row['加碼次數']), (86, 4, 40, 50, 1))
        self.assertEqual(row['MAE'], -132)
        self.assertGreaterEqual(row['可達MFE'], row['淨損益'])
        self.assertEqual(row['回吐'], row['可達MFE']-row['淨損益'])
        self.assertTrue(0 <= row['出場效率'] <= 1)
        self.assertIn(1, paths)
        self.assertEqual(condition_summary(episodes).iloc[0]['持倉數'], 1)

    def test_flat_book_starts_a_new_episode(self):
        times, _, records = market()
        later = records.assign(open_Time=records.open_Time+pd.Timedelta(hours=1),
                               close_Time=records.close_Time+pd.Timedelta(hours=1))
        ids, _ = assign_episodes(pd.concat([records, later], ignore_index=True))
        self.assertEqual(ids.tolist(), [0, 0, 1, 1])

    def test_peer_differences_need_both_groups(self):
        peers = pd.DataFrame({'x': list(range(20))})
        outcome = pd.Series([1]*10+[-1]*10)
        table = peer_differences(pd.Series({'x': 30}), peers, outcome, ['x'])
        self.assertTrue(table.iloc[0]['偏離獲利組'])
        self.assertTrue(peer_differences(pd.Series({'x': 1}), peers.head(6), outcome.head(6), ['x']).empty)


class ExitTests(unittest.TestCase):
    def test_exit_legs_measure_before_and_after(self):
        t = pd.date_range('2026-01-05 09:00', periods=12, freq='min')
        close = [100, 102, 106, 110, 104, 103, 105, 112, 115, 113, 111, 109]
        bars = pd.DataFrame({'time': t, 'high': np.array(close)+1, 'low': np.array(close)-1, 'close': close})
        records = pd.DataFrame({'open_Time': [t[0], t[0]], 'close_Time': [t[5], t[9]], 'qty': [1, 1], 'entry_price': [100, 100],
                                'exit_price': [103, 113], 'profit': [3, 13], 'close_reason': ['停損 - c8', '停利 - c8'],
                                'trade_type': ['long', 'long']})
        ids, _ = assign_episodes(records)
        legs = exit_legs(records, bars, {'point_value': 10, 'fee': 0, 'tax_pct': 0, 'slippage': 0}, ids, horizon=3)
        first, second = legs.iloc[0], legs.iloc[1]
        self.assertEqual((first['出場前最佳價'], first['回吐/口'], first['回吐比例%']), (110, 70, 70))
        self.assertEqual((first['出場後順向/口'], first['出場後逆向/口']), (90, 0))
        self.assertEqual((second['出場後順向/口'], second['出場後逆向/口'], second['出場損益']), (0, 40, 130))
        labels = classify_exits(legs, 10, .5, 50)
        self.assertEqual(labels.tolist(), ['吐回後續行', '適時'])
        self.assertEqual(exit_summary(legs.assign(出場時機=labels))['出場次數'].tolist(), [1, 1])
        # 停利與停損各自編號：同編號不可合併
        summary = exit_summary(legs.assign(出場時機=labels))
        self.assertEqual(sorted(zip(summary['出場類型'], summary['出場條件'])), [('停利', '停利 c8'), ('停損', '停損 c8')])

    def test_add_legs_follow_added_lots(self):
        t = pd.date_range('2026-01-05 09:00', periods=8, freq='min')
        close = [100, 102, 98, 105, 110, 108, 112, 106]
        bars = pd.DataFrame({'time': t, 'high': np.array(close)+1, 'low': np.array(close)-1, 'close': close})
        records = pd.DataFrame({'open_Time': [t[0], t[4]], 'close_Time': [t[5], t[7]], 'qty': [1, 1], 'entry_price': [100, 110],
                                'exit_price': [102, 106], 'profit': [2, -4], 'open_reason': ['建倉 - c1', '加碼 - c3'],
                                'close_reason': ['停利 - c2', '停損 - c8'], 'trade_type': ['long', 'long']})
        ids, _ = assign_episodes(records)
        legs = add_legs(records, bars, {'point_value': 10, 'fee': 0, 'tax_pct': 0, 'slippage': 0}, ids)
        self.assertEqual(len(legs), 1)
        leg = legs.iloc[0]
        self.assertEqual((leg['加碼條件'], leg['加碼前口數'], leg['加碼前均價'], leg['加碼前浮盈/口']), ('c3', 1, 100, 100))
        self.assertEqual((leg['加碼損益'], leg['加碼後MAE/口'], leg['加碼後可達MFE/口'], leg['回吐/口']), (-40, -30, 20, 60))
        self.assertEqual((leg['持倉淨損益'], leg['拿掉後持倉淨損益'], leg['對持倉的影響']), (-20, 20, '由盈轉虧'))
        self.assertEqual(leg['出場條件'], '停損 c8')
        summary = add_summary(legs)
        self.assertEqual((summary['加碼次數'].iloc[0], summary['由盈轉虧%'].iloc[0]), (1, 100.))

    def test_rules_replay_book_path(self):
        t = pd.date_range('2026-01-05 09:00', periods=6, freq='min')
        path = pd.DataFrame({'time': t, 'qty': [1, 1, 1, 1, 1, 0], 'price': [100, 110, 120, 105, 104, 104], 'close': [0, 10, 20, 5, 4, 4.]})
        episode = pd.DataFrame([{'持倉': 1, '開始': t[0], '結束': t[5], '淨損益': 4., '可達MFE': 20.}])
        prepared = exit_rules.prepare({1: path}, {1: path}, episode, {'point_value': 1, 'fee': 0, 'tax_pct': 0, 'slippage': 0})
        grid = {'固定停利': [15, 50], '固定停損': [3], '移動停利': [8], '保本': [15], '時間停損': [2]}
        result = exit_rules.simulate(prepared, grid, split=1.)
        delta = dict(zip(zip(result['規則'], result['參數']), result['差異（全期）']))
        self.assertEqual(delta[('固定停利', 15)], 16)
        self.assertEqual(delta[('固定停利', 50)], 0)
        self.assertEqual(delta[('移動停利', 8)], 1)
        self.assertEqual(delta[('保本', 15)], 0)
        self.assertEqual(delta[('時間停損', 2)], 0)


class ScoreTests(unittest.TestCase):
    def test_fixed_anchors_and_reweighting(self):
        values = {'calmar': 3., 'drawdown': -25., 'stability': None, 'tail': None, 'concentration': .7,
                  'sample': np.log(300), 'cost': 0.}
        composite, coverage, rows = score(values)
        self.assertAlmostEqual(coverage, 70.)
        self.assertAlmostEqual(composite, (100*25+50*20+100*10+100*5+100*10)/70)
        self.assertIsNone(next(row for row in rows if row['key'] == 'stability')['分數'])
        only, _, _ = score(values, {'calmar': 100, 'drawdown': 0, 'concentration': 0, 'sample': 0, 'cost': 0})
        self.assertEqual(only, 100.)

    def test_raw_values_from_record(self):
        _, bars, records = market()
        summary, detail = evaluate(records, bars, COSTS)
        values = raw_values(summary, detail, records)
        self.assertGreater(values['calmar'], 0)
        self.assertAlmostEqual(values['cost'], 100*4/90)
        rows = pd.DataFrame({'起日': ['2024-01-01'], '迄日': ['2024-03-31'], '淨損益': [100.], '權益MDD': [-50.], 'MDD%': [-5.]})
        self.assertGreater(window_scores(rows, 1000).iloc[0], 50)


if __name__ == '__main__':
    unittest.main()
