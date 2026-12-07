"""Put every backtester module folder on sys.path.

Modules live in grouped folders but keep flat import names (``import runner``,
``from ui import dataframe``), so saved snapshots, worker messages and
``mock.patch('runner.x')`` keep working.  Import this once before any other
backtester module: app.py, the worker process and the tests do.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = (
    'backend/engine',       # backtest execution: runner, worker process, engine settings, queue
    'backend/storage',      # snapshots, workspace, preferences, prepared feature cache
    'backend/experiments',  # parameter sweeps and out-of-sample validation runs
    'analysis/results',     # equity, rolling windows, position episodes, score, statistics
    'analysis/research',    # field research and trade feature analysis
    'frontend/common',      # shared Streamlit widgets, theme, tables, remembered values
    'frontend/workspace',   # workspace views: overview, statistics, charts, trades, validation
    'frontend/research',    # field research page
)
STATIC = ROOT/'frontend'/'static'


def install():
    paths = [str(ROOT), *(str(ROOT/name) for name in FOLDERS)]
    sys.path[:0] = [path for path in paths if path not in sys.path]


install()
