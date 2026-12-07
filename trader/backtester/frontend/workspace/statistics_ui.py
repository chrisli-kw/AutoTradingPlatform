"""Year-to-month drilldown and reason-to-trade navigation."""
import pandas as pd
import streamlit as st
from pathlib import Path

from result_statistics import period_statistics, reason_statistics
from ui import dataframe
from filters import remembered_value, remembered_widget
from preferences import load_filter_preferences, save_filter_preferences
from viewer_cache import run_analysis
import hashlib


def drill_origin_scope(data):
    workspace = str(st.session_state.get('workspace_path', ''))
    snapshot = str(Path(data.get('_snapshot_path', st.session_state.get('snapshot_path', ''))).expanduser().resolve())
    return 'statistics-origin:'+hashlib.sha256((workspace+'\0'+snapshot).encode()).hexdigest()


def statistics_heading(key, title, help, status=None):
    with st.container(key=key):
        st.markdown('### '+title, help=help)
        if status:
            st.caption(f'({status})')


def period_filter(period):
    if period is None:
        return [], '全部年度'
    year, month = period
    start = pd.Timestamp(year=year, month=month or 1, day=1)
    stop = start+(pd.DateOffset(months=1) if month else pd.DateOffset(years=1))-pd.Timedelta(days=1)
    label = f'{year}/{month:02d}' if month else str(year)
    return [dict(field='close_Time', op='介於', value=str(start.date()), upper=str(stop.date()))], label


def open_trade_analysis(data, conditions, period, reason='', *, features=False, section='reason'):
    dates, label = period_filter(period)
    st.session_state['_statistics_drill'] = [*conditions, *dates]
    st.session_state.pop('_parameter_trade', None)
    st.session_state['_trade_feature_from_stats'] = features
    origin = {'run': data.get('created_at'), 'mode': data.get('mode'), 'period': label,
              'reason': reason, 'section': section}
    key = drill_origin_scope(data)
    st.session_state[key] = origin
    try:
        save_filter_preferences(key, origin)
    except OSError as error:
        st.warning(f'來源仍保留於本次工作階段，但本機保存失敗：{error}')
    st.session_state['_requested_topic'] = '交易與 KBar 分析'
    st.session_state['_period_epoch'] = st.session_state.get('_period_epoch', 0)+1


def period_table(frame, data, key, *, monthly=False, selected_rows=()):
    action_rows = [i for i, year in enumerate(frame['year']) if pd.notna(year)] if 'year' in frame else []

    def choose(event):
        row, token = event.get('row_action'), event.get('event_id')
        if (event.get('row_action_id') != 'features' or type(row) is not int or row not in action_rows
                or not token or token == st.session_state.get('_period_feature_event')):
            return False
        st.session_state['_period_feature_event'] = token
        item = frame.iloc[row]
        side = item.get('trade_type')
        conditions = [dict(field='trade_type', op='等於', value=str(side))] if (
            pd.notna(side) and 'trade_type' in data['Records']) else []
        open_trade_analysis(data, conditions, (int(item.year), int(item.month) if monthly else None),
                            features=True, section='period')
        return True

    event = dataframe(frame, hide_index=True, use_container_width=True, key=key, selected_rows=list(selected_rows),
                      on_select='rerun', selection_mode='single-row', on_selection_change=choose,
                      extra_row_actions=[{'id': 'features', 'label': '特徵關聯', 'rows': action_rows}] if action_rows else [])
    if event.get('received') and choose(event):
        st.rerun()
    return event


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
    statistics_heading('statistics_period_heading', '年度／月份統計', '按平倉日期分組，損益為點數 × 口數（未扣成本）。\n\n'
                       'profit：損益合計；total_trades：平倉筆數；mean_profits／mean_losses：平均獲利／平均虧損；'
                       'win_rate：勝率%；profit_ratio：盈虧比（平均獲利 ÷ |平均虧損|）。點選年度可展開月份。',
                       f'{year} 年每月統計' if year is not None else None)
    if frame.empty:
        st.info('本次沒有交易，尚無年度／月份統計。')
        return None
    if year is None:
        yearly = run_analysis(data, ('period', 'year'), lambda: period_statistics(frame, 'year'))
        event = period_table(yearly, data, f'annual_statistics-{epoch}')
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
        monthly = run_analysis(data, ('period', 'month'), lambda: period_statistics(frame, 'month'))
        monthly = monthly.loc[monthly.year == year].sort_values(['month', 'trade_type'])
        event = period_table(monthly, data, f'monthly_statistics-{year}-{epoch}', monthly=True,
                             selected_rows=[i for i, month in enumerate(monthly.month) if st.session_state.get('_condition_period') == (year, int(month))])
        rows = event['selection']['rows']
        if rows or event.get('received', False):
            month = int(monthly.iloc[rows[0]]['month']) if rows and 0 <= rows[0] < len(monthly) else None
            st.session_state['_condition_period'] = (year, month)
            save_period()
    return st.session_state.get('_condition_period')


def render_reasons(frame, data):
    period = st.session_state.get('_condition_period')
    status = '全部年度'
    if period:
        year, month = period
        status = f'目前統計月份：{year}/{month:02d}' if month is not None else f'目前統計年度：{year}'
    statistics_heading('statistics_reasons_heading', '進出場條件統計',
                       '依進場、加碼及出場原因統計次數、損益與勝率（點數，未扣成本）。\n\n'
                       'count：成交明細筆數；wins／loss：獲利／非獲利筆數；profit：損益合計；avg_profit：平均每筆損益；'
                       'win_rate：勝率%；median_duration：建倉／加碼明細的持倉時間中位數（分鐘）。'
                       '同一筆持倉的多個 FIFO 明細會分別計數；看持倉層級請到「持倉拆解」。', status)
    with st.container(key='reason_controls'):
        switch, choices, guidance = st.columns([1, 4, 4], gap='small', vertical_alignment='center')
        show_exit = remembered_widget(switch.toggle, '切換出場條件', key='reason_show_exit',
                                      value=remembered_value('reason_direction', '進場') == '出場')
        direction = '出場' if show_exit else '進場'
        subsets = ['全部出場', '停損', '停利'] if show_exit else ['全部進場', '建倉', '加碼']
        subset = remembered_widget(choices.radio, '條件類型', subsets, horizontal=True,
                                   label_visibility='collapsed', key='reason_subset-'+direction)
        with guidance, st.container(key='reason_guidance'):
            st.caption('點選一筆條件會從右側滑出交易抽屜；抽屜內可再帶著條件前往「回測結果分析」。')
    column = 'open_reason' if direction == '進場' else 'close_reason'
    table = run_analysis(data, ('reason', column, period), lambda: reason_statistics(frame, column))
    if not subset.startswith('全部') and not table.empty:
        table = table.loc[table[column].str.strip().str.startswith(subset)]
    if table.empty:
        st.info('沒有對應條件紀錄。')
        return
    table = table.sort_values('condition', kind='stable', na_position='last')
    key = f"reason_statistics-{direction}-{subset}-{period}-{st.session_state.get('_period_epoch', 0)}"
    from parameter_grid import REASON_CLASS
    reasons = {}
    for value in table[column].dropna().astype(str):
        kind, separator, code = value.partition(' - ')
        if separator and kind.strip() in REASON_CLASS and code.strip():
            reasons[value] = (kind.strip(), code.strip())
    action_rows = [row for row, reason in enumerate(table[column]) if isinstance(reason, str) and reason in reasons]
    feature_rows = [row for row, reason in enumerate(table[column]) if isinstance(reason, str) and reason.strip()]

    def choose_reason(event):
        row = event.get('row_action')
        feature_action = event.get('row_action_id') == 'features'
        if not feature_action and type(row) is int and row in action_rows:
            token = event.get('event_id')
            if not token or st.session_state.get('_last_parameter_reason_event') == token:
                return False
            st.session_state['_last_parameter_reason_event'] = token
            st.session_state['_parameter_reason_seed'] = reasons[table.iloc[row][column]]
            st.session_state['_scroll_to_validation'] = True
            return True
        rows = ([row] if type(row) is int and row in feature_rows else []) if feature_action else event.get('selection', {}).get('rows', [])
        if not rows or type(rows[0]) is not int or not 0 <= rows[0] < len(table):
            return False
        event_id = event.get('event_id')
        seen = st.session_state.setdefault('_reason_drill_events', [])
        if not event_id or event_id in seen:
            return False
        reason = str(table.iloc[rows[0]][column])
        conditions = [dict(field=column, op='等於', value=reason)]
        seen.append(event_id)
        del seen[:-64]
        if feature_action:
            open_trade_analysis(data, conditions, period, reason, features=True)
        else:
            # A row opens the drill drawer in place; the drawer links on to the full trade analysis.
            from drill_drawer import open_drawer
            open_drawer(data, column, reason, period, period_filter(period)[1])
        return True

    event = dataframe(table, hide_index=True, use_container_width=True, key=key,
                      sticky_header=True, on_select='rerun', selection_mode='single-row', on_selection_change=choose_reason,
                      row_action='參數測試' if action_rows else None, row_action_rows=action_rows,
                      extra_row_actions=[{'id': 'features', 'label': '特徵關聯', 'rows': feature_rows}] if feature_rows else [])
    # Fallback for offline runners that inject component state without callbacks.
    if event.get('received') and choose_reason(event):
        st.rerun()
