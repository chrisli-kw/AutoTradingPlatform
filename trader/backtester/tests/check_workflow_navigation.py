"""Synthetic history and statistics checks; no trading accounts, real strategy runs or user settings."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import save_snapshot


class NavigationChecks(unittest.TestCase):
    def test_entry_duration_median_supports_legacy_records(self):
        from result_statistics import reason_statistics
        records = pd.DataFrame({'open_reason': ['建倉 - c1', '建倉 - c1', '加碼 - c1', '加碼 - c1'],
                                'close_reason': ['停利']*4, 'profit': [1, -1, 0, 2],
                                'duration': [10, None, 0, -1], 'open_Time': ['2026-01-01 09:00']*4,
                                'close_Time': ['2026-01-01 10:00', '2026-01-01 09:30',
                                               '2026-01-01 09:02', '2026-01-01 08:00']})
        entry = reason_statistics(records, 'open_reason').set_index('open_reason')
        self.assertEqual(entry.median_duration.to_dict(), {'建倉 - c1': 20., '加碼 - c1': 0.})
        self.assertNotIn('median_duration', reason_statistics(records, 'close_reason'))

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        for attr, filename in [('PREFERENCES_PATH', 'preferences.json'), ('FILTERS_PATH', 'filters.json')]:
            self.enterContext(patch('preferences.'+attr, self.folder/filename))
        settings = self.folder/'engine.json'
        settings.write_bytes((Path(__file__).resolve().parents[1]/'backend'/'engine'/'engine_settings.json').read_bytes())
        self.enterContext(patch('engine_runtime.SETTINGS_PATH', settings))
        self.frame = pd.DataFrame({'Time': pd.date_range('2025-01-01', periods=800, freq='D'), 'name': 'TX',
                                   'open': 100., 'high': 102., 'low': 99., 'close': 101., 'volume': 10,
                                   'ATR': [float(i % 5) for i in range(800)]})

    def test_bulk_history_clear_keeps_best_and_other_mode_with_atomic_failure_safety(self):
        from data import clear_history_except_best, load_snapshot, history_for_mode, set_history_mark
        path = self.folder/'prune.pkl'
        tester = SimpleNamespace(KBars_short={'1T':self.frame}, KBars_long={'1T':self.frame})
        for index, (mode, profit) in enumerate([('short',100), ('short',500), ('long',1000), ('long',600), ('short',500), ('short',50)]):
            save_snapshot(tester, {'Summary': {'TotalProfit':profit}, 'Records':pd.DataFrame({'profit':[profit]})},
                          path, mode=mode, bars_key='batch'+str(index), history_limit=100)
        payload = load_snapshot(path, include_bars=False)
        current = history_for_mode(payload,'short')[0]
        set_history_mark(path, current['created_at'], True)
        payload = load_snapshot(path, include_bars=False)
        best = next(item for item in history_for_mode(payload,'short') if item['Summary']['TotalProfit']==500)
        long_ids = [item['created_at'] for item in history_for_mode(payload,'long')]
        original = path.read_bytes()
        original_bars = {item.name for item in path.with_suffix('.kbars').glob('*.pkl')}
        with patch('data._atomic_pickle', side_effect=OSError('fixture write failure')):
            with self.assertRaises(OSError):
                clear_history_except_best(path,'short')
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual({item.name for item in path.with_suffix('.kbars').glob('*.pkl')}, original_bars)
        result = clear_history_except_best(path,'short')
        self.assertEqual(result, {'removed':3,'retained_id':best['created_at']})
        after = load_snapshot(path, include_bars=False)
        remaining = history_for_mode(after,'short')
        self.assertEqual(len(remaining),1)
        self.assertEqual(remaining[0]['Summary']['TotalProfit'],500)
        self.assertTrue(remaining[0]['marked'])
        self.assertEqual(remaining[0]['Records'].profit.tolist(),[500])
        self.assertEqual([item['created_at'] for item in history_for_mode(after,'long')],long_ids)
        self.assertEqual(after['created_at'],best['created_at'])
        self.assertTrue(after['marked'])
        self.assertTrue((path.parent/best['bars_file']).is_file())
        self.assertEqual(len(list(path.with_suffix('.kbars').glob('*.pkl'))),3)

    def test_bulk_clear_keeps_manual_benchmark_even_when_profit_is_lower(self):
        from data import clear_history_except_best, load_snapshot, history_for_mode, set_history_record
        from result_statistics import record_baseline
        tester = SimpleNamespace(KBars_short={'1T':self.frame}, KBars_long={'1T':self.frame})
        for mode, other in [('short', 'long'), ('long', 'short')]:
            with self.subTest(mode=mode):
                path = self.folder/(mode+'-manual.pkl')
                for index, (run_mode, profit) in enumerate([(mode, 500), (mode, 100), (other, 900), (mode, 600)]):
                    save_snapshot(tester, {'Summary': {'TotalProfit': profit}, 'Records':pd.DataFrame({'profit':[profit]})},
                                  path, mode=run_mode, bars_key='manual'+str(index), history_limit=100)
                before = load_snapshot(path, include_bars=False)
                benchmark = next(item for item in history_for_mode(before, mode) if item['Summary']['TotalProfit']==100)
                other_ids = [item['created_at'] for item in history_for_mode(before, other)]
                set_history_record(path, benchmark['created_at'])
                result = clear_history_except_best(path, mode)
                self.assertEqual(result, {'removed':2, 'retained_id':benchmark['created_at']})
                after = load_snapshot(path, include_bars=False)
                kept = history_for_mode(after, mode)
                self.assertEqual(len(kept), 1)
                self.assertEqual(kept[0]['created_at'], benchmark['created_at'])
                self.assertEqual(kept[0]['Records'].profit.tolist(), [100])
                self.assertTrue(kept[0]['new_record'])
                self.assertEqual(record_baseline(kept)['created_at'], benchmark['created_at'])
                self.assertTrue((path.parent/kept[0]['bars_file']).is_file())
                self.assertEqual([item['created_at'] for item in history_for_mode(after, other)], other_ids)

if __name__ == '__main__':
    unittest.main()
