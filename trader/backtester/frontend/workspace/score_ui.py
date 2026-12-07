"""Overview card: composite score of the selected record with adjustable weights."""
import pandas as pd
import streamlit as st

from summary_score import DIMENSIONS, DEFAULT_WEIGHTS, KEYS, raw_values, score
from ui import dataframe


LABELS = [item[1] for item in DIMENSIONS]
DEFAULTS = [float(DEFAULT_WEIGHTS[key]) for key in KEYS]


def _scope():
    import hashlib
    return 'summary-score-weights:'+hashlib.sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()


def _legacy_weights():
    """Weights saved by the earlier per-item number inputs, if any were changed."""
    from filters import remembered_value
    values = [float(remembered_value('score_weight_'+key, DEFAULT_WEIGHTS[key])) for key in KEYS]
    return values if values != DEFAULTS and sum(values) > 0 else None


def current_weights():
    from weight_editor import saved_weights
    return dict(zip(KEYS, saved_weights(_scope(), DEFAULTS, _legacy_weights())))


def _weight_editor():
    from weight_editor import weight_editor
    weight_editor(_scope(), LABELS, DEFAULTS, 'score', _legacy_weights())


def record_score(data, weights=None):
    """Composite of one record; rolling inputs use 3-month windows moved monthly."""
    from result_statistics import record_equity
    from rolling import rolling_windows, slice_continuous
    from viewer_cache import run_analysis
    equity = record_equity(data)
    rolling = None
    if equity:
        try:
            windows = rolling_windows(equity['start'], equity['stop'], 3, 1)
            rolling = run_analysis(data, ('rolling-slices-score',), lambda: slice_continuous(data, windows))
        except ValueError:
            rolling = None
    values = raw_values(data.get('Summary'), equity, data.get('Records'), rolling)
    return score(values, weights or current_weights())


def render_score(data):
    composite, coverage, rows = record_score(data)
    with st.container(key='overview_score', border=True):
        heading = st.container(key='overview_score_heading')
        value = '—' if composite is None else f'{composite:.0f}'
        heading.markdown(f'**綜合評估** <span class="studio-score-value">{value}</span>'
                      f'<span style="color:var(--studio-muted);font-size:12px"> / 100 · 權重覆蓋 {coverage:.0f}%</span>',
                      unsafe_allow_html=True)
        with heading:
            _weight_editor()
        table = pd.DataFrame(rows).drop(columns=['key'])
        table['原始值'] = pd.to_numeric(table['原始值'], errors='coerce').round(2)
        table['分數'] = pd.to_numeric(table['分數'], errors='coerce').round()
        table['權重%'] = table['權重%'].round(1)
        dataframe(table, key='overview_score_table', hide_index=True, use_container_width=True,
                  column_config={'分數': st.column_config.ProgressColumn('分數', min_value=0, max_value=100, format='%d'),
                                 '說明': st.column_config.TextColumn('說明', width='large')})
        if composite is not None and coverage < 100:
            st.caption('有項目為 N/A（缺少權益曲線、滾動窗不足或沒有交易），綜合分數只按有資料的項目重新加權。')
        st.caption('分數用固定門檻計算，不隨歷史紀錄增減而改變。多次修改後挑最高分的版本，分數會被運氣抬高；'
                   '請搭配滾動評估與保留期確認。')
