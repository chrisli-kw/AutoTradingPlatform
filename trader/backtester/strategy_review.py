"""Review immutable run metadata and run validation separately from history."""
from concurrent.futures import CancelledError
from datetime import date
from difflib import unified_diff
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from ui import dataframe
from validation import validation_windows
from worker import BacktestWorker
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


def show_validation(workspace, snapshot_path, mode):
    def stop():
        worker = st.session_state.get('_validation_worker')
        if worker is not None:
            worker.cancel()
        st.session_state['_validation_stopped'] = True

    with st.expander('完整策略樣本外驗證'):
        st.caption('固定使用目前已儲存的策略。每組依序跑樣本內與後續樣本外，重置部位，並只使用各段結束前的資料產生特徵。請以未參與策略調整的期間作為樣本外，並確認自訂特徵未使用當下尚不可取得的資料。')
        with st.form('validation_form'):
            first, last = st.columns(2)
            start = first.date_input('驗證期間開始', date(date.today().year-1, 1, 1))
            end = last.date_input('驗證期間結束', date.today())
            left, right = st.columns(2)
            train = left.number_input('樣本內月數', min_value=1, max_value=60, value=6)
            test = right.number_input('樣本外月數', min_value=1, max_value=60, value=3)
            run = st.form_submit_button(f'執行 {mode} 樣本外驗證')
        if st.session_state.pop('_validation_stopped', False):
            st.info('已停止驗證，先前結果仍可查看。')
        if run:
            settings = dict(start=start.isoformat(), end=end.isoformat(), train_months=train, test_months=test)
            try:
                validation_windows(settings)
            except ValueError as error:
                st.error(str(error))
            else:
                progress_bar = st.progress(0., text='準備驗證')
                stop_slot = st.empty()
                stop_slot.button('停止驗證', key='stop_validation', on_click=stop)
                pulse = st.empty()
                worker = BacktestWorker()
                st.session_state['_validation_worker'] = worker
                completed = 0.

                def progress(stage, current=None, total=None, elapsed=0):
                    nonlocal completed
                    if stage == 'heartbeat':
                        pulse.empty()
                        return
                    if stage == '樣本外驗證' and total:
                        completed = current/total
                    detail = f' · {current:,}/{total:,}' if total and current is not None else ''
                    progress_bar.progress(completed, text=stage+detail)

                try:
                    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
                        result = worker.execute(workspace, snapshot_path, mode, Path(directory)/'validation.log',
                                                progress=progress, validation=settings)
                    st.session_state['_validation_result'] = (str(workspace), result)
                    progress_bar.progress(1., text='樣本外驗證完成')
                except (OSError, RuntimeError, TimeoutError, CancelledError, ValueError) as error:
                    st.error(f'驗證未完成：{error}')
                finally:
                    worker.close()
                    st.session_state.pop('_validation_worker', None)
                    stop_slot.empty()
        saved = st.session_state.get('_validation_result')
        if saved is not None and saved[0] == str(workspace):
            result = saved[1]
            rows = pd.DataFrame(result['validation'])
            st.caption(f"{result['mode']} · 策略版本 {result['strategy_sha256'][:12]}")
            dataframe(rows, hide_index=True, key='validation_result_table')
            st.download_button('下載驗證結果 CSV', rows.to_csv(index=False).encode('utf-8-sig'),
                               'walk-forward.csv', 'text/csv', key='validation_download')
