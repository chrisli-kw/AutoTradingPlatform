"""Offline Ace editor component; changes participate in Streamlit form submission."""
from pathlib import Path
import streamlit.components.v1 as components

_editor = components.declare_component('backtest_strategy_editor', path=Path(__file__).with_name('editor'))


def strategy_editor(name, source, revision, key, appearance=None, identity=None, saved_source=None, reset_token=''):
    result = _editor(code=source, revision=revision, label=name, height=500, key=key,
                     appearance=appearance, editor_id=identity or key, saved_source=source if saved_source is None else saved_source, reset_token=reset_token, default=None)
    if isinstance(result, dict) and result.get('revision') == revision and isinstance(result.get('value'), str):
        return result['value']
    return source
