"""Review the immutable strategy version saved with a run."""
from difflib import unified_diff
from pathlib import Path

import streamlit as st

from workspace import STRATEGY_CLASSES


def show_strategy_version(data, baseline, load_draft):
    with st.expander('本次策略版本與 Benchmark 差異'):
        metadata = data.get('metadata') or {}
        version = metadata.get('strategy_version') or {}
        if not version:
            st.caption('這筆舊回測未保存策略來源，無法還原當時版本。')
            return
        positions = metadata.get('positions') or {}
        period = metadata.get('effective_period') or {}
        st.caption(f"策略 SHA-256 {version['sha256']} · 資料版本 {Path(data['bars_file']).stem if data.get('bars_file') else '未知'}")
        st.json({
            '資料模式': data['mode'], '模擬週期': positions.get('primary_scale'), '初始化期間': period,
            '資料目錄': (metadata.get('engine_settings') or {}).get('data_path'),
            '策略參數': positions.get('parameters', {}), '商品口數上限': positions.get('max_qty', {}),
        }, expanded=False)
        reference = ((baseline or {}).get('metadata') or {}).get('strategy_version') or {}
        if reference.get('source'):
            diff = ''.join(unified_diff(reference['source'].splitlines(keepends=True),
                                        version['source'].splitlines(keepends=True),
                                        fromfile='Benchmark', tofile='目前紀錄'))
            st.code(diff, language='diff') if diff else st.caption('兩次回測保存的策略定義相同。')
        else:
            st.caption('目前沒有含完整策略版本的比較基準。')
        st.caption('草稿只載入五個策略區塊。比對與下載包含同檔輔助定義，外部匯入的模組仍由目前環境提供。')
        left, right = st.columns(2)
        left.download_button('下載本次策略定義', version['source'], f"strategy-{version['sha256'][:12]}.py",
                             'text/x-python', key='strategy_version_download')
        classes = version.get('classes') or {}
        right.button('載入為編輯草稿', key='strategy_version_draft', disabled=set(classes) != set(STRATEGY_CLASSES),
                     on_click=load_draft, args=(classes,), help='將五區塊載入目前編輯器，可用復原返回。儲存時才寫入腳本。')
