"""Synthetic-only checks for independent KBar panels."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kbar_panels import SMA_FIELDS, build_kbar_panels
from views import overview_bars


class KBarPanelsChecks(unittest.TestCase):
    def test_sma_uses_unfiltered_source_and_precedes_overview_aggregation(self):
        times = pd.date_range('2026-01-01 09:00', periods=18, freq='min')
        closes = pd.Series(range(100, 118))
        source = pd.DataFrame({'Time': times, 'Close': closes, 'volume': 1})
        visible = source.iloc[[4, 7, 11, 13, 15, 17]]
        periods = (3, 5, 30)
        bars, frequency = overview_bars(visible, limit=3, sma_periods=periods, sma_source=source)
        self.assertIsNotNone(frequency)
        expected = closes.rolling(3).mean().loc[visible.index]
        expected.index = visible.Time
        self.assertEqual(bars[SMA_FIELDS[0]].tolist(), expected.resample(frequency).last().dropna().tolist())
        self.assertTrue(bars[SMA_FIELDS[2]].isna().all())
        figure = build_kbar_panels(bars, (), None, 0, False, 'light', sma_periods=periods)['price'][1]
        lines = [trace for trace in figure.data if trace.showlegend]
        self.assertEqual([trace.name for trace in lines], ['SMA 3', 'SMA 5', 'SMA 30'])
        self.assertTrue(all(trace.yaxis == 'y' for trace in lines))
        self.assertLess(figure.layout.yaxis.range[0], bars.close.min())

    def test_independent_panels_keep_price_volume_markers_and_shared_dates(self):
        times = pd.to_datetime(['2026-01-01 09:00','2026-01-01 09:01','2026-01-02 09:00'])
        bars = pd.DataFrame(dict(Time=times, open=[100,101,102], high=[102,103,104],
                                 low=[99,100,101], close=[101,102,103], volume=[10,20,30],
                                 ATR=[1.,None,3.], sma360=[100.,101.,102.]))
        trade = dict(open_Time=times[0], close_Time=times[-1], entry_price=100, exit_price=103)
        panels = build_kbar_panels(bars, ['ATR','sma360'], trade, 30., True, 'oled')
        self.assertEqual(list(panels), ['price','field:ATR','field:sma360'])
        price = panels['price'][1]
        self.assertEqual([trace.type for trace in price.data[:2]], ['candlestick','bar'])
        for trace in price.data[:2]:
            self.assertEqual(list(trace.x), list(times))
        self.assertEqual(price.layout.yaxis.range[0], 69.)
        self.assertEqual(price.layout.yaxis2.overlaying, 'y')
        for key, (_, figure) in panels.items():
            self.assertEqual(figure.layout.margin.t, 64)
            self.assertTrue(figure.layout.xaxis.showticklabels)
            self.assertEqual(len(figure.layout.xaxis.rangebreaks), 1)
            self.assertEqual(len(figure.layout.shapes), 2)
            self.assertFalse(figure.layout.annotations)
            if key != 'price':
                self.assertEqual(len(figure.data), 1)
                self.assertEqual(figure.data[0].name, key.removeprefix('field:'))
                self.assertNotIn('xaxis2', figure.layout)
                self.assertEqual(list(figure.data[0].x), list(times))


if __name__ == '__main__':
    unittest.main()
