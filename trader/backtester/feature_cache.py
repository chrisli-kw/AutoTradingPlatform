"""Persist prepared data only; never pickle a strategy, account or worker object."""
import hashlib
import pickle
import sys
from pathlib import Path

from data import ROOT, _atomic_pickle

FIELDS = (
    'account_name', 'start_date', 'end_date', 'data_path', 'default_freq', 'loaded_scales',
    '_data_short_provided', '_data_long_provided', 'data_short', 'data_long',
    'KBars_short', 'KBars_long', 'trades_by_mode', 'kbar_context', 'primary_scale_by_mode',
    'trades_short', 'trades_long', 'created_features', 'created_feature_key',
)


class PreparedFeatureCache:
    version = 1

    def __init__(self, path, engine_class=None):
        self.path = Path(path)
        self.engine_class = engine_class

    @classmethod
    def for_runtime(cls, signature):
        key = hashlib.sha256(signature.encode()).hexdigest()[:24]
        return cls(ROOT/'runtime'/'backtester'/'features'/(key+'.pkl'))

    def load(self, signature):
        if not self.path.is_file():
            return None
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        try:
            with self.path.open('rb') as handle:
                payload = pickle.load(handle)
            if payload.get('version') != self.version or payload.get('signature') != signature:
                raise ValueError('快取格式或來源不同')
            state = payload['state']
            if not isinstance(state, dict) or set(state)-set(FIELDS) or not {'KBars_short', 'KBars_long'}.issubset(state):
                raise ValueError('特徵狀態不完整')
            engine_class = self.engine_class
            if engine_class is None:
                if set(FIELDS)-set(state):
                    raise ValueError('特徵狀態缺少必要欄位')
                from trader.performance.backtest import FuturesBackTester
                engine_class = FuturesBackTester
            # Bypass __init__: opening a new page must not reload the datasets.
            engine = engine_class.__new__(engine_class)
            vars(engine).update(state)
            return engine, payload['bars_key'], payload.get('settings')
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError, EOFError, pickle.UnpicklingError) as error:
            raise ValueError('本機特徵快取無法讀取；請手動「重新初始化並回測」。'+str(error)) from error

    def save(self, engine, signature, bars_key, settings):
        if self.engine_class is None and (type(engine).__module__, type(engine).__name__) != ('trader.performance.backtest', 'FuturesBackTester'):
            raise ValueError('僅保存 FuturesBackTester 的資料／特徵狀態')
        state = {key: vars(engine)[key] for key in FIELDS if key in vars(engine)}
        _atomic_pickle(dict(version=self.version, signature=signature, bars_key=bars_key,
                            settings=settings, state=state), self.path)
