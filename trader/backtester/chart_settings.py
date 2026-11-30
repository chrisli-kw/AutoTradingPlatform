"""Chart preferences independent of widget lifetime, trade selection and reruns."""
import hashlib
import math

import pandas as pd
import streamlit as st

from preferences import load_filter_preferences, save_filter_preferences


class ChartSettings:
    def __init__(self):
        identity = hashlib.sha256(str(st.session_state.get('workspace_path', '')).encode()).hexdigest()
        self.scope = 'chart-settings:'+identity
        self.prefix = 'kbar_chart_'+identity+':'
        self.values = st.session_state.setdefault('_'+self.scope, load_filter_preferences(self.scope))

    def save(self):
        try:
            save_filter_preferences(self.scope, self.values)
        except OSError as error:
            st.warning(f'圖表設定仍保留於本次工作階段，但本機保存失敗：{error}')

    def widget(self, widget, label, name, default, **kwargs):
        value = self.values.get(name, default)
        if isinstance(default, bool):
            value = value if isinstance(value, bool) else default
        else:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                value = default
            value = type(default)(max(kwargs.get('min_value', value), min(kwargs.get('max_value', value), value)))
        key = self.prefix+name
        st.session_state[key] = value

        def remember():
            self.values[name] = st.session_state[key]
            self.save()

        return widget(label, key=key, on_change=remember, **kwargs)

    def dates(self, source, scale, name, first_day, last_day):
        identity = hashlib.sha256(f'{source}\0{scale}\0{name}'.encode()).hexdigest()[:20]
        ranges = self.values.setdefault('ranges', {})
        if not isinstance(ranges, dict):
            ranges = self.values['ranges'] = {}
        saved = ranges.get(identity, {})
        if not isinstance(saved, dict):
            saved = {}
        choices = ['近1個月', '近3個月', '近6個月', '近12個月', '全部期間']
        period = saved.get('period', '全部期間')
        period = period if period in choices else '全部期間'

        def preset(period):
            start = first_day if period == '全部期間' else max(first_day, (pd.Timestamp(last_day)-pd.DateOffset(months=int(period.replace('近', '').replace('個月', '')))).date())
            return (start, last_day)

        dates = preset(period)
        if saved.get('custom'):
            try:
                dates = tuple(max(first_day, min(last_day, pd.Timestamp(value).date())) for value in saved['dates'][:2])
            except (ValueError, TypeError, KeyError, OverflowError):
                dates = preset(period)
        range_key, date_key = self.prefix+'range:'+identity, self.prefix+'dates:'+identity
        st.session_state[range_key] = period
        st.session_state[date_key] = dates

        def store(custom):
            ranges[identity] = dict(period=st.session_state[range_key], custom=custom,
                                    dates=[value.isoformat() for value in st.session_state[date_key]])
            self.save()

        def choose_range():
            st.session_state[date_key] = preset(st.session_state[range_key])
            store(False)

        with st.container(key='chart_range_controls'):
            range_column, calendar_column = st.columns([1.15, 1], gap='small', vertical_alignment='bottom')
        with range_column:
            st.radio('瀏覽期間', choices, horizontal=True, key=range_key, on_change=choose_range)
        with calendar_column:
            return st.date_input('自訂起訖日', min_value=first_day, max_value=last_day,
                                 key=date_key, on_change=lambda: store(True))
