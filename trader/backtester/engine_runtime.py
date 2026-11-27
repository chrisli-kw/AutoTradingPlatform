"""Website-owned FuturesBackTester configuration, initialization and run entry."""
from datetime import date
import json
import os
from pathlib import Path
import tempfile

from data import ROOT

SETTINGS_PATH = Path(__file__).with_name('engine_settings.json')


def validate_settings(values):
    if not isinstance(values, dict):
        raise ValueError('回測設定必須是 JSON 物件')
    account = str(values.get('account_name') or '').strip()
    if not account:
        raise ValueError('回測帳號不可空白')
    settings = {'account_name': account}
    for name in ('start_date', 'end_date'):
        value = values.get(name)
        value = str(value).strip() if value else None
        if value and value != 'today':
            date.fromisoformat(value)
        settings[name] = value
    start = date.today() if settings['start_date'] == 'today' else date.fromisoformat(settings['start_date']) if settings['start_date'] else None
    end = date.today() if settings['end_date'] == 'today' else date.fromisoformat(settings['end_date']) if settings['end_date'] else None
    if start and end and start > end:
        raise ValueError('起始日期不可晚於結束日期')
    settings['data_path'] = str(values['data_path']).strip() if values.get('data_path') else None
    return settings


def load_settings():
    return validate_settings(json.loads(SETTINGS_PATH.read_text(encoding='utf-8')))


def save_settings(values):
    settings = validate_settings(values)
    _write_settings_bytes((json.dumps(settings, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))


def _write_settings_bytes(content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=SETTINGS_PATH.parent, delete=False) as handle:
            temporary = handle.name
            handle.write(content)
        os.replace(temporary, SETTINGS_PATH)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def create_engine(settings):
    from trader.performance.backtest import FuturesBackTester
    values = dict(settings)
    for name in ('start_date', 'end_date'):
        if values[name] == 'today':
            values[name] = date.today().isoformat()
    if values['data_path']:
        path = Path(values['data_path']).expanduser()
        values['data_path'] = str((ROOT/path).resolve() if not path.is_absolute() else path.resolve())
    return FuturesBackTester(**values)


def run_strategy(engine, strategy_config, mode):
    if mode not in ('short', 'long'):
        raise ValueError('mode must be short or long')
    return engine.run(strategy_config, mode=mode)
