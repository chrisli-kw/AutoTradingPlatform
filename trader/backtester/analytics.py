"""Performance charts and statistics rendering for the local viewer."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data import normalize_bars
from result_statistics import prepare_records, period_statistics, reason_statistics, daily_performance
from ui import style_figure, dataframe
from chart_controls import chart_controls










def daily_prices(bars):
    """Aggregate only OHLC columns, avoiding copies of all technical features."""
    if bars is None or bars.empty:
        return pd.DataFrame()
    columns = [column for column in bars if str(column).lower() in ('time', 'open', 'high', 'low', 'close')]
    prices = normalize_bars(bars[columns])
    if not {'open', 'high', 'low', 'close'}.issubset(prices):
        return pd.DataFrame()
    return prices.set_index('Time').resample('D').agg(
        {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()


@st.cache_data(max_entries=20, show_spinner=False)
def cached_daily_prices(token, _bars, name=None):
    columns = [column for column in _bars if str(column).lower() in ('time', 'open', 'high', 'low', 'close')]
    prices = _bars[columns]
    if name is not None:
        prices = prices.loc[_bars.name == name]
    return daily_prices(prices)


@st.cache_data(max_entries=40, show_spinner=False)
def cached_performance_specs(token, appearance, _records, _prices, color_scheme='warm'):
    timeline, details = split_performance_chart(performance_chart(_records, prices=_prices))
    return tuple(style_figure(chart, appearance, x_padding=.035, number_format=',.5~f', color_scheme=color_scheme).to_dict() for chart in (timeline, details))


@st.cache_data(max_entries=20, show_spinner=False)
def cached_daily_catalog(filename, modified, size, mode, _loader):
    """Load a large feature batch once, retain only its small daily-price view."""
    scales = _loader(filename, modified, size).get('KBars_'+mode, {})
    scale = next(iter(scales), None)
    bars = scales.get(scale)
    if bars is None:
        return {'scale': scale, 'names': [], 'prices': {None: pd.DataFrame()}}
    names = bars.name.dropna().unique().tolist() if 'name' in bars else []
    columns = [column for column in bars if str(column).lower() in ('time', 'open', 'high', 'low', 'close')]
    minimal = bars[columns]
    prices = ({name: daily_prices(minimal.loc[bars.name == name]) for name in names}
              if len(names) > 1 else {None: daily_prices(minimal)})
    return {'scale': scale, 'names': names, 'prices': prices}


def performance_chart(records, bars=None, prices=None):
    frame = prepare_records(records)
    daily = daily_performance(frame)
    figure = make_subplots(
        rows=5, cols=3, vertical_spacing=.06,
        specs=[[{'colspan': 3}, None, None]]*4 + [[{}, {}, {}]],
        subplot_titles=['日 K 線與均線', '累積損益', '每日回撤（百分點）',
                        '每日標準化損益（%）', '交易損益分布', '每月損益', '每年損益'],
        row_heights=[.3, .2, .15, .15, .2])
    if prices is None:
        prices = daily_prices(bars)
    if not prices.empty:
        if {'open', 'high', 'low', 'close'}.issubset(prices):
            figure.add_trace(go.Candlestick(x=prices.index, open=prices.open, high=prices.high,
                                           low=prices.low, close=prices.close, name='日K',
                                           yhoverformat=',.0f'), row=1, col=1)
            figure.update_yaxes(tickformat=',.0f', hoverformat=',.0f', row=1, col=1)
            for window in [5, 20, 60]:
                figure.add_trace(go.Scatter(x=prices.index, y=prices.close.rolling(window).mean(),
                                           name=f'MA{window}', mode='lines'), row=1, col=1)
    for kind, group in daily.groupby('trade_type') if not daily.empty else []:
        for row, column, mode in [(2, 'balance', 'lines'), (3, 'drawdown', 'lines'), (4, 'return_pct', 'markers')]:
            figure.add_trace(go.Scatter(x=group.date, y=group[column], mode=mode,
                                       name=f'{kind} {column}'), row=row, col=1)
    long = frame.loc[frame.trade_type.astype(str).str.lower() == 'long']
    distribution = long if not long.empty else frame
    figure.add_trace(go.Histogram(x=distribution.profit, nbinsx=50,
                                 name='Long 損益分布' if not long.empty else '全部損益分布'), row=5, col=1)
    ts = frame.open_Time
    for column, period, label in [(2, 'M', '月損益'), (3, 'Y', '年損益')]:
        grouped = frame.groupby(ts.dt.to_period(period)).profit.sum()
        figure.add_trace(go.Bar(x=grouped.index.astype(str), y=grouped, name=label), row=5, col=column)
    figure.add_hline(y=-10, line_dash='dash', line_color='red', row=3, col=1)
    for threshold in [-10, 10]:
        figure.add_hline(y=threshold, line_dash='dash', line_color='red', row=4, col=1)
    figure.update_xaxes(rangeslider_visible=False)
    figure.update_layout(height=1450, template='plotly_dark', hovermode='x unified',
                         margin=dict(l=30, r=30, t=50, b=30))
    return figure


def split_performance_chart(figure):
    """Separate linked daily timelines from distributions and monthly/yearly bars."""
    from copy import deepcopy
    timeline = make_subplots(rows=3, cols=1, shared_xaxes=True,
                             row_heights=[.5, .28, .22], vertical_spacing=.08,
                             subplot_titles=['日 K 線與均線', '累積損益', '每日回撤（百分點）'])
    details = make_subplots(rows=2, cols=3, vertical_spacing=.18,
                            specs=[[{'colspan': 3}, None, None], [{}, {}, {}]],
                            subplot_titles=['每日標準化損益（%）', '交易損益分布', '每月損益', '每年損益'])
    for trace in figure.data:
        index = int((trace.xaxis or 'x')[1:] or 1)
        copied = deepcopy(trace)
        copied.xaxis = copied.yaxis = None
        if index <= 3:
            timeline.add_trace(copied, row=index, col=1)
        else:
            details.add_trace(copied, row=1 if index == 4 else 2, col=1 if index == 4 else index-4)
    timeline.add_hline(y=-10, line_dash='dash', line_color='red', row=3, col=1)
    for threshold in [-10, 10]:
        details.add_hline(y=threshold, line_dash='dash', line_color='red', row=1, col=1)
    timeline.update_yaxes(tickformat=',.0f', hoverformat=',.0f', row=1, col=1)
    for chart, height in [(timeline, 1000), (details, 650)]:
        chart.update_layout(height=height, hovermode='x unified', margin=dict(l=35, r=25, t=45, b=30))
        chart.update_xaxes(rangeslider_visible=False, showspikes=False)
    return timeline, details


def render_analytics(records, data, section='performance'):
    import streamlit as st

    if section == 'performance':
        if records.empty:
            st.info('本次沒有成交明細。持倉分析仍可顯示有資料的時段。')
        from performance_panels import render_performance
        return render_performance(records, data)
    if records.empty:
        st.info('本次沒有交易，尚無績效統計。')
        return
    frame = prepare_records(records)
    if section in ('period', 'reason'):
        from statistics_ui import render_period, render_reasons
        return render_period(frame, data) if section == 'period' else render_reasons(frame)
