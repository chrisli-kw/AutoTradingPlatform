"""Year-to-month drilldown and reason-to-trade navigation."""
import pandas as pd
import streamlit as st

from result_statistics import period_statistics, reason_statistics
from ui import dataframe
from filters import remembered_widget
from preferences import load_filter_preferences, save_filter_preferences
from viewer_cache import run_analysis
import hashlib


def render_period(frame, data):
    identity = (data.get('created_at'), data.get('mode'))
    scope = 'statistics-period:'+hashlib.sha256((str(st.session_state.get('workspace_path', ''))+str(identity)).encode()).hexdigest()
    def save_period():
        save_filter_preferences(scope, {'year': st.session_state.get('_period_year'),
                                        'period': st.session_state.get('_condition_period')})
    if st.session_state.get('_period_identity') != identity:
        saved = load_filter_preferences(scope)
        year, period = saved.get('year'), saved.get('period')
        year = year if type(year) is int else None
        period = tuple(period) if isinstance(period, list) and len(period) == 2 and period[0] == year else ((year, None) if year else None)
        st.session_state.update(_period_identity=identity, _period_year=year, _condition_period=period,
                                _period_epoch=st.session_state.get('_period_epoch', 0)+1)
    year = st.session_state.get('_period_year')
    epoch = st.session_state.get('_period_epoch', 0)
    if year is None:
        yearly = run_analysis(data, ('period', 'year'), lambda: period_statistics(frame, 'year'))
        event = dataframe(yearly, hide_index=True, use_container_width=True, key=f'annual_statistics-{epoch}',
                          on_select='rerun', selection_mode='single-row')
        rows = event['selection']['rows']
        if rows and 0 <= rows[0] < len(yearly) and pd.notna(yearly.iloc[rows[0]]['year']):
            year = int(yearly.iloc[rows[0]]['year'])
            st.session_state.update(_period_year=year, _condition_period=(year, None))
            save_period()
            st.rerun()
    else:
        if st.button('← 返回年度統計', key='back_to_years'):
            st.session_state.update(_period_year=None, _condition_period=None, _period_epoch=epoch+1)
            save_period()
            st.rerun()
        st.caption(f'{year} 年每月統計；點選月份可篩選右側，取消選取則恢復全年。')
        monthly = run_analysis(data, ('period', 'month'), lambda: period_statistics(frame, 'month'))
        monthly = monthly.loc[monthly.year == year].sort_values(['month', 'trade_type'])
        event = dataframe(monthly, hide_index=True, use_container_width=True, key=f'monthly_statistics-{year}-{epoch}',
                          selected_rows=[i for i, month in enumerate(monthly.month) if st.session_state.get('_condition_period') == (year, int(month))],
                          on_select='rerun', selection_mode='single-row')
        rows = event['selection']['rows']
        if rows or event.get('received', False):
            month = int(monthly.iloc[rows[0]]['month']) if rows and 0 <= rows[0] < len(monthly) else None
            st.session_state['_condition_period'] = (year, month)
            save_period()
    return st.session_state.get('_condition_period')


def render_reasons(frame, data):
    direction = remembered_widget(st.radio, '進出場', ['進場', '出場'], horizontal=True, key='reason_direction')
    subsets = ['全部進場', '建倉', '加碼'] if direction == '進場' else ['全部出場', '停損', '停利']
    subset = remembered_widget(st.radio, '條件類型', subsets, horizontal=True, key='reason_subset-'+direction)
    column = 'open_reason' if direction == '進場' else 'close_reason'
    period = st.session_state.get('_condition_period')
    table = run_analysis(data, ('reason', column, period), lambda: reason_statistics(frame, column))
    if not subset.startswith('全部') and not table.empty:
        table = table.loc[table[column].str.strip().str.startswith(subset)]
    if table.empty:
        st.info('沒有對應條件紀錄。')
        return
    table = table.sort_values(column, kind='stable')
    key = f"reason_statistics-{direction}-{subset}-{period}-{st.session_state.get('_period_epoch', 0)}"
    st.caption('點選一筆條件可前往交易明細，並套用該條件與目前的年度／月份範圍。')
    def choose_reason(event):
        rows = event.get('selection', {}).get('rows', [])
        if not rows or type(rows[0]) is not int or not 0 <= rows[0] < len(table):
            return False
        event_id = event.get('event_id')
        seen = st.session_state.setdefault('_reason_drill_events', [])
        if not event_id or event_id in seen:
            return False
        conditions = [dict(field=column, op='等於', value=str(table.iloc[rows[0]][column]))]
        if period:
            year, month = period
            start = pd.Timestamp(year=year, month=month or 1, day=1)
            end = start+(pd.DateOffset(months=1) if month else pd.DateOffset(years=1))-pd.Timedelta(days=1)
            conditions.append(dict(field='close_Time', op='介於', value=str(start.date()), upper=str(end.date())))
        seen.append(event_id)
        del seen[:-64]
        st.session_state['_statistics_drill'] = conditions
        st.session_state['_requested_topic'] = '交易與 KBar 分析'
        # Change the component key when returning, without another statistics render.
        st.session_state['_period_epoch'] = st.session_state.get('_period_epoch', 0)+1
        return True

    event = dataframe(table, hide_index=True, use_container_width=True, key=key,
                      on_select='rerun', selection_mode='single-row', on_selection_change=choose_reason)
    # Fallback for offline runners that inject component state without callbacks.
    if event.get('received') and choose_reason(event):
        st.rerun()
