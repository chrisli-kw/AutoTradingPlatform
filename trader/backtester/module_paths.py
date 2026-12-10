"""Put every backtester module folder on sys.path.

Modules live in grouped folders but keep flat import names (``import runner``,
``from filters import apply_filters``), so saved snapshots, worker messages and
``mock.patch('runner.x')`` keep working.  Import this once before any other
backtester module: the gui website, the worker process and the tests do.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = (
    'backend/engine',       # backtest execution: runner, worker process, engine settings, queue
    'backend/storage',      # snapshots, workspace, preferences, prepared feature cache
    'backend/experiments',  # parameter sweeps and out-of-sample validation runs
    'backend/theme',        # saved appearance options and base color palettes
    'analysis/results',     # equity, rolling windows, position episodes, score, statistics, filters
    'analysis/research',    # field research and trade feature analysis
)


def install():
    paths = [str(ROOT), *(str(ROOT/name) for name in FOLDERS)]
    sys.path[:0] = [path for path in paths if path not in sys.path]


install()
