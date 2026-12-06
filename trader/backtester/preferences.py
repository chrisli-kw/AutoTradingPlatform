"""Persist applied source paths and appearance across browser sessions."""
import json
import os
from pathlib import Path
import tempfile
import math
import hashlib
from threading import RLock

from data import ROOT
from theme_options import COLOR_SCHEMES, UI_STYLES, normalize_profile

PREFERENCES_PATH = ROOT/'runtime'/'backtester'/'preferences.json'
FILTERS_PATH = ROOT/'runtime'/'backtester'/'filter_preferences.json'
_LOCK = RLock()
DURATION_PANELS = ('duration_all', 'duration_reason')
PERFORMANCE_PANELS = ('price', 'balance', 'drawdown', 'positions', 'position_distribution', *DURATION_PANELS, 'equity',
                      'returns', 'distribution', 'monthly', 'yearly')


def upgrade_performance_order(order):
    if not isinstance(order, list) or not all(isinstance(item, str) for item in order):
        return None
    legacy = set(PERFORMANCE_PANELS) - set(DURATION_PANELS)
    old = legacy - {'position_distribution'}
    keys = set(order)
    if len(keys) != len(order):
        return None
    order = list(order)
    if keys == set(PERFORMANCE_PANELS) | {'duration_profit'}:
        order.remove('duration_profit')
        return order
    if keys == old - {'positions', 'equity'}:
        after = order.index('drawdown') + 1
        order[after:after] = ['positions', 'equity']
        keys = set(order)
    if keys == old:
        order.insert(order.index('positions') + 1, 'position_distribution')
    if set(order) == legacy:
        after = order.index('position_distribution') + 1
        order[after:after] = DURATION_PANELS
    return order if set(order) == set(PERFORMANCE_PANELS) else None


def _load_preferences():
    try:
        values = json.loads(PREFERENCES_PATH.read_text(encoding='utf-8'))
        result = {key: value for key, value in values.items()
                if key in ('workspace_path', 'snapshot_path', 'appearance', 'color_scheme', 'ui_style', 'topic') and isinstance(value, str) and value.strip()}
        limit = values.get('history_limit')
        if 'ui_profile' in values:
            result['ui_profile'] = normalize_profile(values['ui_profile'])
        roundness = values.get('roundness')
        if type(roundness) is int and 0 <= roundness <= 100:
            result['roundness'] = roundness
        order = upgrade_performance_order(values.get('performance_order'))
        if order is not None:
            result['performance_order'] = order
        if isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 100:
            result['history_limit'] = limit
        workers = values.get('validation_workers')
        if type(workers) is int and 1 <= workers <= 10:
            result['validation_workers'] = workers
        for key, default in (('loss_threshold_pct', 1.5), ('drawdown_threshold_pct', -10.)):
            value = values.get(key, default)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                if (key == 'loss_threshold_pct' and 0 < value <= 100) or (key == 'drawdown_threshold_pct' and value < 0):
                    result[key] = float(value)
        return result
    except (OSError, ValueError, AttributeError):
        return {}


def load_source_paths():
    return {key: value for key, value in _load_preferences().items() if key in ('workspace_path', 'snapshot_path')}


def load_topic():
    topic = _load_preferences().get('topic')
    return topic if topic in ('workspace', 'statistics', 'trades', 'research') else 'workspace'


def save_topic(topic):
    if topic not in ('workspace', 'statistics', 'trades', 'research'):
        raise ValueError('無效的功能分頁')
    _update_preferences(topic=topic)


def load_performance_order():
    return _load_preferences().get('performance_order', list(PERFORMANCE_PANELS))


def save_performance_order(order):
    if len(order) != len(PERFORMANCE_PANELS) or set(order) != set(PERFORMANCE_PANELS):
        raise ValueError('績效圖表順序不完整')
    _update_preferences(performance_order=list(order))


def load_history_limit(default=None):
    return _load_preferences().get('history_limit', default)


def load_validation_workers():
    return _load_preferences().get('validation_workers', 10)


def save_validation_workers(workers):
    if type(workers) is not int or not 1 <= workers <= 10:
        raise ValueError('並行 worker 數須介於 1 到 10')
    _update_preferences(validation_workers=workers)


def load_risk_thresholds():
    values = _load_preferences()
    return dict(loss_threshold_pct=values.get('loss_threshold_pct', 1.5),
                drawdown_threshold_pct=values.get('drawdown_threshold_pct', -10.))


def save_application_settings(workspace, snapshot, history_limit, engine_settings, appearance,
                              loss_threshold_pct=1.5, drawdown_threshold_pct=-10., color_scheme=None, ui_style=None, roundness=None):
    """Save the settings form together; restore engine settings if preferences fail."""
    import engine_runtime
    if isinstance(history_limit, bool) or not isinstance(history_limit, int) or not 1 <= history_limit <= 100:
        raise ValueError('保存回測次數必須是 1–100 的整數')
    if appearance not in ('light', 'oled'):
        raise ValueError('appearance must be light or oled')
    design = load_design_preferences()
    color_scheme = design['color_scheme'] if color_scheme is None else color_scheme
    ui_style = design['ui_style'] if ui_style is None else ui_style
    roundness = design['roundness'] if roundness is None else roundness
    if type(roundness) is not int or not 0 <= roundness <= 100:
        raise ValueError('圓角程度必須是 0–100 的整數')
    if color_scheme not in COLOR_SCHEMES or ui_style not in UI_STYLES:
        raise ValueError('無效的配色或按鈕／邊界風格')
    if (isinstance(loss_threshold_pct, bool) or not isinstance(loss_threshold_pct, (int, float))
            or not math.isfinite(loss_threshold_pct) or not 0 < loss_threshold_pct <= 100):
        raise ValueError('虧損門檻必須大於 0 且不超過 100%')
    if (isinstance(drawdown_threshold_pct, bool) or not isinstance(drawdown_threshold_pct, (int, float))
            or not math.isfinite(drawdown_threshold_pct) or drawdown_threshold_pct >= 0):
        raise ValueError('MDD 門檻必須是負數')
    engine_settings = engine_runtime.validate_settings(engine_settings)
    with _LOCK:
        path = engine_runtime.SETTINGS_PATH
        previous = path.read_bytes() if path.exists() else None
        try:
            changed = engine_runtime.validate_settings(json.loads(previous.decode('utf-8'))) != engine_settings
        except (ValueError, AttributeError):
            changed = True
        if previous is None:
            changed = True
        if changed:
            engine_runtime.save_settings(engine_settings)
        try:
            _write_preferences({**_load_preferences(), 'workspace_path': str(workspace), 'snapshot_path': str(snapshot),
                                'history_limit': history_limit, 'appearance': appearance,
                                'color_scheme': color_scheme, 'ui_style': ui_style,
                                'roundness': roundness,
                                'loss_threshold_pct': float(loss_threshold_pct), 'drawdown_threshold_pct': float(drawdown_threshold_pct)})
        except Exception:
            if changed:
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    engine_runtime._write_settings_bytes(previous)
            raise
        return changed


def load_appearance():
    appearance = _load_preferences().get('appearance')
    return appearance if appearance in ('light', 'oled') else 'light'


def load_design_preferences():
    values = _load_preferences()
    return {'color_scheme': values.get('color_scheme') if values.get('color_scheme') in COLOR_SCHEMES else 'warm',
            'ui_style': values.get('ui_style') if values.get('ui_style') in UI_STYLES else 'floating',
            'roundness': values.get('roundness', 50)}


def save_appearance(appearance):
    if appearance not in ('light', 'oled'):
        raise ValueError('appearance must be light or oled')
    _update_preferences(appearance=appearance)


def save_roundness(value):
    """Save geometry independently of uncommitted source/engine settings."""
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError('roundness must be an integer from 0 to 100')
    _update_preferences(roundness=value)


def load_ui_profile():
    return normalize_profile(_load_preferences().get('ui_profile'))


def save_ui_appearance(color_scheme, ui_style, roundness, profile):
    if color_scheme not in COLOR_SCHEMES or ui_style not in UI_STYLES:
        raise ValueError('無效的外觀設定')
    if type(roundness) is not int or not 0 <= roundness <= 100:
        raise ValueError('無效的圓角程度')
    _update_preferences(color_scheme=color_scheme, ui_style=ui_style,
                        roundness=roundness, ui_profile=normalize_profile(profile))


def save_source_paths(workspace, snapshot):
    _update_preferences(workspace_path=str(workspace), snapshot_path=str(snapshot))


def _update_preferences(**updates):
    with _LOCK:
        values = {**_load_preferences(), **updates}
        _write_preferences(values)


def load_filter_preferences(scope):
    try:
        values = json.loads(Path(FILTERS_PATH).read_text(encoding='utf-8'))
        result = values.get(scope, {})
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _result_selection_scope(workspace, snapshot):
    identity = '\0'.join(str(Path(value).expanduser().resolve()) for value in (workspace, snapshot))
    return 'result-selection:'+hashlib.sha256(identity.encode()).hexdigest()


def load_result_selections(workspace, snapshot):
    values = load_filter_preferences(_result_selection_scope(workspace, snapshot))
    return {mode: value for mode, value in values.items()
            if mode in ('short', 'long') and isinstance(value, str) and value}


def save_result_selection(workspace, snapshot, mode, created_at):
    if mode not in ('short', 'long') or created_at is not None and not isinstance(created_at, str):
        raise ValueError('無效的回測選取')
    with _LOCK:
        values = load_result_selections(workspace, snapshot)
        if created_at:
            values[mode] = created_at
        else:
            values.pop(mode, None)
        save_filter_preferences(_result_selection_scope(workspace, snapshot), values)


def save_filter_preferences(scope, value):
    with _LOCK:
        try:
            values = json.loads(Path(FILTERS_PATH).read_text(encoding='utf-8'))
            if not isinstance(values, dict):
                values = {}
        except (OSError, ValueError):
            values = {}
        values[scope] = value
        _write_preferences(values, FILTERS_PATH)


def _write_preferences(values, path=None):
    path = Path(PREFERENCES_PATH if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
            temporary = handle.name
            json.dump(values, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
