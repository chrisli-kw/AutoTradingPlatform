'''回測設定：資料來源與快取、交易成本、初始化設定與外觀 (Streamlit 版的「設定」對話框)

所有寫入都經過回測平台的 preferences / engine_runtime 函式 (模組層級的路徑)，
舊版 Streamlit 介面讀到的設定與網站一致。不可 import streamlit。

其他模組若有自己的記憶體快取 (例如 K 棒)，在模組載入時呼叫
`register_cache_release(fn)`；按下「釋放回測快取」且釋放成功時會呼叫 fn()。
'''
import logging
import math
import threading
from datetime import date
from pathlib import Path

from .service import bt_data, bt_prefs, bt_workspace  # 匯入 service 時已把回測平台模組放上 sys.path

import engine_runtime  # noqa: E402
from theme_options import COLOR_ROLES, COLOR_SCHEMES, UI_STYLES, geometry, normalize_profile  # noqa: E402

log = logging.getLogger(__name__)

_releasers = []
_releasers_lock = threading.Lock()


def register_cache_release(fn):
    '''登記「釋放回測快取」時要呼叫的函式 (無參數)。重複登記同一個函式只算一次。回傳 fn，可當裝飾器用。'''
    with _releasers_lock:
        if fn not in _releasers:
            _releasers.append(fn)
    return fn


def _bench():
    from .service import workbench
    return workbench()


# ------------------------------------------------------------ 讀取
def _engine_settings():
    try:
        return engine_runtime.load_settings()
    except (OSError, ValueError, TypeError):
        return dict(account_name='', start_date=None, end_date='today', data_path=None)


_PALETTE_KEYS = ('background', 'surface', 'soft', 'foreground', 'muted', 'border', 'grid', 'accent', 'on_accent', 'tint', 'selected')


def _palette(appearance, scheme, overrides):
    '''ui.palette 的純計算版 (ui.palette 一進函式就 import streamlit，網站不能呼叫)'''
    from theme_options import ALTERNATE_COLORS, color_mix, contrast
    from ui import PALETTES  # 模組層級只有常數，不會載入 streamlit
    colors = dict(PALETTES.get(appearance, PALETTES['light']))
    if scheme in ALTERNATE_COLORS:
        colors.update(zip(_PALETTE_KEYS, ALTERNATE_COLORS[scheme].get(appearance, ALTERNATE_COLORS[scheme]['light'])))
    overrides = dict(overrides or {})
    colors.update(overrides)
    if overrides:
        colors['soft'] = color_mix(colors['surface'], colors['foreground'], .07)
        colors['grid'] = color_mix(colors['surface'], colors['border'], .42)
        colors['tint'] = color_mix(colors['surface'], colors['accent'], .12)
        colors['selected'] = color_mix(colors['surface'], colors['accent'], .25)
        colors['on_accent'] = max(('#000000', '#ffffff'), key=lambda color: contrast(color, colors['accent']))
    return colors


def design():
    '''目前儲存的外觀：配色、按鈕與邊界風格、圓角、調色盤設定'''
    values = bt_prefs.load_design_preferences()
    roundness = values['roundness']
    return {'color_scheme': values['color_scheme'], 'ui_style': values['ui_style'],
            'roundness': roundness if type(roundness) is int and 0 <= roundness <= 100 else 50,
            'profile': bt_prefs.load_ui_profile()}


def theme():
    '''網站套用外觀所需的資料：儲存的外觀、各配色的基本色、各風格的圓角基準'''
    return {**design(),
            'bases': {scheme: {mode: _palette(mode, scheme, {}) for mode in ('light', 'oled')} for scheme in COLOR_SCHEMES},
            'geometry': {style: geometry(style, 50) for style in UI_STYLES}}


def load():
    workspace, snapshot = _bench().paths()
    loss, drawdown = _bench().thresholds()
    costs = bt_prefs.load_evaluation()['costs']
    return {
        'workspace_path': str(workspace), 'snapshot_path': str(snapshot),
        'history_limit': _bench().history_limit(),
        'loss_threshold_pct': loss, 'drawdown_threshold_pct': drawdown,
        'costs': {key: float(costs[key]) for key in ('fee', 'tax_pct', 'slippage')},
        'engine': _engine_settings(),
        'schemes': COLOR_SCHEMES, 'styles': UI_STYLES, 'roles': COLOR_ROLES,
        **theme(),
    }


# ------------------------------------------------------------ 資料來源與快取
def _validate_workspace(path):
    '''讀得到工作區且策略可解析'''
    from strategy_loader import strategy_tree
    source, _, _, _ = bt_workspace.read_workspace(path)
    strategy_tree(path, source)


def _read_header(snapshot):
    '''檔案存在就讀標頭 (讀不了就報錯)'''
    bench = _bench()
    if snapshot == bench.paths()[1]:
        return bench.header()
    if bt_data.snapshot_identity(snapshot) is None:
        return None
    return bt_data.load_snapshot(snapshot, include_bars=False)


COST_LABELS = {'fee': '單邊每口手續費', 'tax_pct': '交易稅率（%）', 'slippage': '單邊滑價（點）'}
COST_LIMITS = {'tax_pct': 5.}


class SettingsError(ValueError):
    '''設定未儲存；field 為造成錯誤的表單欄位 (前端跳到該欄位)，沒有對應欄位時為 None'''
    def __init__(self, message, field=None):
        super().__init__(message)
        self.field = field


def _stage(field, function, *args):
    '''執行一段檢查；失敗時標上對應的欄位'''
    try:
        return function(*args)
    except SettingsError:
        raise
    except Exception as error:
        raise SettingsError(str(error), field) from None


def _number(values, key, default):
    value = values.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            or value > COST_LIMITS.get(key, math.inf)):
        limit = COST_LIMITS.get(key)
        raise SettingsError(f'{COST_LABELS[key]}必須是大於或等於 0' + (f'、不超過 {limit:g}' if limit else '') + ' 的數字', key)
    return value


def _check_numbers(values):
    '''與 preferences.save_application_settings 相同的檢查，先做以便標出欄位'''
    limit = values.get('history_limit')
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise SettingsError('保存回測次數必須是 1–100 的整數', 'history_limit')
    loss = values.get('loss_threshold_pct')
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or not 0 < loss <= 100:
        raise SettingsError('虧損門檻必須大於 0 且不超過 100%', 'loss_threshold_pct')
    drawdown = values.get('drawdown_threshold_pct')
    if isinstance(drawdown, bool) or not isinstance(drawdown, (int, float)) or not math.isfinite(drawdown) or drawdown >= 0:
        raise SettingsError('MDD 門檻必須是負數', 'drawdown_threshold_pct')


def _check_engine(engine):
    '''engine_runtime.validate_settings 的逐欄版本：錯誤訊息標出欄位'''
    if not str(engine.get('account_name') or '').strip():
        raise SettingsError('回測帳號不可空白', 'account_name')
    days = {}
    for key, label in (('start_date', '起始日期'), ('end_date', '結束日期')):
        value = str(engine.get(key) or '').strip()
        if not value:
            continue
        if value == 'today':
            days[key] = date.today()
            continue
        try:
            days[key] = date.fromisoformat(value)
        except ValueError:
            hint = '，或 today 代表執行當日' if key == 'end_date' else '；空白代表不限制'
            raise SettingsError(f'{label}格式錯誤：「{value}」，請輸入 YYYY-MM-DD{hint}', key) from None
    if len(days) == 2 and days['start_date'] > days['end_date']:
        raise SettingsError('起始日期不可晚於結束日期', 'start_date')


def save(values, appearance):
    '''驗證整張表單後一起儲存 ；失敗時不改任何設定。
    錯誤為 SettingsError，field 指出要修改的欄位'''
    bench = _bench()
    before_workspace, before_snapshot = bench.paths()
    try:
        workspace_value = str(values.get('workspace_path') or '').strip()
        snapshot_value = str(values.get('snapshot_path') or '').strip()
        if not workspace_value or not snapshot_value:
            raise SettingsError('策略工作區與本地快照路徑都不可空白', 'workspace_path' if not workspace_value else 'snapshot_path')
        workspace = Path(workspace_value).expanduser().resolve()
        snapshot = Path(snapshot_value).expanduser().resolve()
        if not workspace.is_file():
            raise SettingsError(f'找不到策略工作區檔案：{workspace}', 'workspace_path')
        _stage('workspace_path', _validate_workspace, workspace)
        if snapshot.exists() and not snapshot.is_file():
            raise SettingsError('本地快照必須是檔案路徑', 'snapshot_path')
        _stage('snapshot_path', _read_header, snapshot)
        _check_numbers(values)
        limit = values.get('history_limit')
        # 期間與保留期在「滾動評估 → 保留期檢驗」設定，這裡沿用已儲存的值
        evaluation = bt_prefs.normalize_evaluation({
            **bt_prefs.load_evaluation(),
            'costs': {'point_value': 0., 'capital': 0.,
                      **{key: float(_number(values, key, default)) for key, default in
                         (('fee', 0.), ('tax_pct', .002), ('slippage', 0.))}}})
        engine = values.get('engine') or {}
        _check_engine(engine)
        engine_changed = bt_prefs.save_application_settings(
            workspace, snapshot, limit,
            dict(account_name=engine.get('account_name'), start_date=engine.get('start_date'),
                 end_date=engine.get('end_date'), data_path=engine.get('data_path')),
            appearance,
            loss_threshold_pct=values.get('loss_threshold_pct'), drawdown_threshold_pct=values.get('drawdown_threshold_pct'))
        bt_prefs.save_evaluation(evaluation)
    except Exception as error:
        raise SettingsError(f'設定未儲存，保留目前設定：{error}', getattr(error, 'field', None)) from None
    snapshot_changed = snapshot != before_snapshot
    # 門檻、保存次數或快照改變後，統計快取重新計算
    bench.__dict__.pop('_analysis', None)
    if snapshot_changed:
        bench._snapshot_cache = (None, None)
    return {'notice': ('所有設定已儲存。初始化設定已變更，請手動「重新初始化並回測」以更新資料快取。'
                       if engine_changed else '所有設定已儲存；尚未執行回測。'),
            'engine_changed': bool(engine_changed),
            'workspace_changed': workspace != before_workspace, 'snapshot_changed': snapshot_changed}


def reload_snapshot():
    '''重新讀取快照：丟掉快照標頭與統計快取，下次讀取時重新載入'''
    bench = _bench()
    bench._snapshot_cache = (None, None)
    bench.__dict__.pop('_analysis', None)


def release_caches():
    '''釋放回測快取：沒有回測在跑時關閉共用 worker，並清掉網站各處的記憶體快取。回傳是否已釋放'''
    bench = _bench()
    if bench.queue.busy():
        return False
    if not bench._lock.acquire(blocking=False):
        return False
    try:
        if bench.queue.busy():
            return False
        if bench._worker is not None:
            bench._worker.close()
            bench._worker = None
    finally:
        bench._lock.release()
    for key in ('_analysis', '_catalogs'):
        bench.__dict__.pop(key, None)
    bench._snapshot_cache = (None, None)
    with _releasers_lock:
        releasers = list(_releasers)
    for fn in releasers:
        try:
            fn()
        except Exception:
            log.exception('釋放快取失敗：%r', fn)
    return True


# ------------------------------------------------------------ 外觀
def save_roundness(value):
    try:
        bt_prefs.save_roundness(value)
    except (OSError, ValueError) as error:
        raise SettingsError(f'圓角未儲存：{error}', 'roundness') from None


def save_appearance(color_scheme, ui_style, roundness, profile):
    try:
        bt_prefs.save_ui_appearance(color_scheme, ui_style, roundness, normalize_profile(profile))
    except (OSError, ValueError) as error:
        raise ValueError(f'外觀未儲存：{error}') from None
    return design()
