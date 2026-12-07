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
from episodes import assign_episodes, build_episodes, condition_summary, peer_differences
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
