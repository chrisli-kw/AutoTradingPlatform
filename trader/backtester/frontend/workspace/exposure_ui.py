"""Optional performance panels that share the existing chart date controls."""
from pathlib import Path
import pickle

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from exposure import daily_exposure, equity_at_marks, label_sessions, local_times, session_prices
from filters import remembered_value, remembered_widget
from ui import dataframe, palette, style_figure
from viewer_cache import file_identity, live_market, read_bars, run_analysis


EXPOSURE_HELP = (
    '台北時間 08:45–13:45 為日盤；15:00–翌日 05:00 的同一段夜盤歸入下一個有日盤資料的交易日。'
    '月概覽顯示各月最高持倉與平均時段末持倉；逐日明細略過 0 口圖示。'
    '舊紀錄以已平倉明細重建，同一時間戳使用淨變動。'
)


SESSION_CACHE_VERSION = 1


def _session_cache_path(identity, mode, scale):
    bars = Path(identity[0])
    safe_scale = ''.join(ch if ch.isalnum() else '_' for ch in str(scale or 'default'))
    return bars.parent/'sessions'/f'{bars.stem}.{mode}.{safe_scale}.pkl'


def _read_session_cache(identity, mode, scale):
    # Session prices are tiny; reading them avoids unpickling the full KBar file on a cold start.
    try:
        with open(_session_cache_path(identity, mode, scale), 'rb') as stream:
            cached = pickle.load(stream)
    except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError):
        return None
    if not isinstance(cached, dict) or cached.get('version') != SESSION_CACHE_VERSION or tuple(cached.get('identity', ())) != tuple(identity):
        return None
    return cached.get('sessions') if isinstance(cached.get('sessions'), pd.DataFrame) else None


def _write_session_cache(identity, mode, scale, sessions):
    target = _session_cache_path(identity, mode, scale)
    try:
        target.parent.mkdir(exist_ok=True)
        temporary = target.with_name(target.name+'.tmp')
        with open(temporary, 'wb') as stream:
            pickle.dump({'version': SESSION_CACHE_VERSION, 'identity': tuple(identity), 'sessions': sessions}, stream,
                        protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(target)
        # Drop caches whose KBar generation has been removed by history cleanup.
        for stale in target.parent.glob('*.pkl'):
            if not (target.parent.parent/(stale.name.split('.', 1)[0]+'.pkl')).exists():
                stale.unlink(missing_ok=True)
    except OSError:
        pass


@st.cache_resource(max_entries=8, show_spinner=False)
def market_sessions(identity, mode, scale):
    sessions = _read_session_cache(identity, mode, scale)
    if sessions is None:
        sessions = sessions_from_scales(read_bars(*identity).get('KBars_'+mode, {}), scale)
        _write_session_cache(identity, mode, scale, sessions)
    sessions.attrs['file_identity'] = identity
    return sessions


def sessions_from_scales(scales, scale):
    if not scales:
        return pd.DataFrame()
    return session_prices(scales[scale if scale in scales else next(iter(scales))])


def load_sessions(data):
    metadata = data.get('metadata', {}).get('positions') or {}
    scale = metadata.get('primary_scale')
    market = live_market(data.get('_snapshot_path'), data)
    if 'sessions' in market:
        return market['sessions']
    if data.get('bars_file') and data.get('_snapshot_path'):
        path = (Path(data['_snapshot_path']).parent / data['bars_file']).resolve()
        return market_sessions(file_identity(path), data['mode'], scale)
    return sessions_from_scales(data.get('KBars_'+data['mode'], {}), scale)


def product_records(data, name, market):
    records = data['Records']
    if 'name' in records and name:
        return records.loc[records.name.astype(str).eq(name)]
    if len(market.name.unique()) == 1:
        return records
    return records.iloc[:0]


def position_distribution(rows, scope, colors, total_days, show_percent=False, *, cumulative=False):
    """Group lots by exact count or cumulative threshold over the trading calendar."""
    chart = go.Figure()
    if rows.empty:
        return chart
    end_name = '日終持倉' if scope == '整日' else '時段末持倉'
    counts = {field: rows[field].value_counts() for field in ('end_qty', 'peak_qty')}
    levels = counts['end_qty'].index.union(counts['peak_qty'].index).sort_values()
    lots = [f'{level:g}' for level in levels]
    peak_frequency = 0
    for field, label, color in [('end_qty', end_name, colors['muted']),
                                ('peak_qty', '最高持倉', colors['accent'])]:
        values = counts[field].reindex(levels, fill_value=0)
        if cumulative:
            values = values.cumsum()
        if not values.empty:
            peak_frequency = max(peak_frequency, values.max())
        share = values / total_days
        trace = dict(x=lots, y=share if show_percent else values, name=label,
                     customdata=list(zip(values, share)),
                     hovertemplate='%{customdata[0]:,.0f} 天（%{customdata[1]:.2~%}）')
        if cumulative:
            chart.add_scatter(**trace, mode='lines+markers', line=dict(color=color, shape='hv'))
        else:
            chart.add_bar(**trace, marker_color=color)
    chart.update_layout(barmode='group', xaxis=dict(type='category', title='持倉上限（口）' if cumulative else '口數'),
                        yaxis=dict(rangemode='tozero', dtick=1 if not show_percent and peak_frequency <= 10 else None))
    return chart


def add_exposure_panels(data, baseline, appearance, opened, controls, settings):
    try:
        market = load_sessions(data)
    except (OSError, ValueError, TypeError, pickle.UnpicklingError) as error:
        st.warning(f'無法讀取持倉用 KBar：{error}')
        return {}
    if market.empty:
        st.info('此紀錄缺少可辨識日夜盤的 KBar，無法計算完整的逐日持倉與權益。')
        return {}
    names = [str(name) for name in market.name.unique()]
    product_control, scope_control = controls.columns([1, 2])
    name = remembered_widget(product_control.selectbox, '持倉商品', names, key='exposure_product')
    position = data.get('metadata', {}).get('positions') or {}
    cap = position.get('max_qty', {}).get(name)
    notes = [EXPOSURE_HELP]
    if cap is None:
        notes.append('此紀錄未保存商品口數上限。')
    if market.attrs.get('unassigned_night_bars'):
        notes.append('資料尾端缺少下一個日盤，無法確定歸屬的夜盤未列入統計。')
    scope = remembered_widget(scope_control.radio, '交易時段', ['整日', '日盤', '夜盤'], key='exposure_session',
                              horizontal=True, help='\n\n'.join(notes))
    selected = product_records(data, name, market)
    fields = {'open_Time', 'close_Time', 'qty'}
    if not selected.empty and not fields.issubset(selected):
        st.warning('此紀錄缺少進出場時間或成交口數。')
        return {}
    market_key = market.attrs.get('file_identity')
    daily, sessions = run_analysis(data, ('daily-exposure', market_key, name),
                                   lambda: daily_exposure(market, selected, position, name))
    if not data.get('history_available', True) or daily.empty:
        return {}
    active = daily if scope == '整日' else sessions.loc[sessions.session.eq(scope)]
    if active.empty:
        st.caption('此商品在所選時段沒有 KBar。')
    if position.get('open_at_end'):
        st.warning('回測結束仍有未平倉部位。持倉依實際事件顯示，此紀錄缺少完整配對資料，無法可靠估算權益。')
    if settings is not None:
        with settings:
            first, second, third = st.columns(3)
            capital = remembered_widget(first.number_input, '初始資金', min_value=1., value=1_000_000., key='exposure_capital',
                                        help='權益以所選時段最後一根 K 棒的收價估值，沿用引擎損益方向。費、稅與滑價只套用於此情境。')
            point = remembered_widget(second.number_input, '每點金額', min_value=.01, value=1., key='exposure_point_value')
            fee = remembered_widget(third.number_input, '單邊每口手續費', min_value=0., value=0., key='exposure_fee')
            first, second = st.columns(2)
            tax = remembered_widget(first.number_input, '單邊交易稅率（%）', min_value=0., max_value=100., value=0., format='%.5f', step=.001, key='exposure_tax')
            slip = remembered_widget(second.number_input, '單邊滑價（點）', min_value=0., value=0., key='exposure_slippage')
    else:
        capital, point, fee, tax, slip = [remembered_value('exposure_'+key, default) for key, default in
                                         [('capital', 1_000_000.), ('point_value', 1.), ('fee', 0.), ('tax', 0.), ('slippage', 0.)]]
    costs = dict(point_value=point, fee=fee, tax_rate=tax/100, slippage=slip, capital=capital)
    if settings is not None:
        totals = sessions.groupby('session').agg(
            場次=('date', 'size'), 進場口數=('entries_qty', 'sum'), 出場口數=('exits_qty', 'sum'),
            最高持倉=('peak_qty', 'max'), 平均收盤持倉=('end_qty', 'mean'))
        if not selected.empty and {'profit', 'close_Time'}.issubset(selected):
            exits = label_sessions(selected.close_Time, market.date.unique()).assign(profit=selected.profit.to_numpy())
            exits = exits.dropna(subset=['date']).groupby('session').profit
            totals['平倉損益（原始單位）'] = exits.sum()
            totals['獲利明細比例（%）'] = exits.apply(lambda values: 100*values.gt(0).mean())
        equity_fields = fields | {'entry_price', 'exit_price', 'profit'}
        if not position.get('open_at_end') and (selected.empty or equity_fields.issubset(selected)):
            session_equity = run_analysis(data, ('session-equity', market_key, name, tuple(costs.values())),
                                          lambda: equity_at_marks(sessions, selected, **costs))
            changes = session_equity.equity.diff()
            changes.iloc[0] = session_equity.equity.iloc[0] - capital
            totals['權益變動（扣成本）'] = changes.groupby(sessions.session.to_numpy()).sum(min_count=1)
        with settings:
            dataframe(totals.reset_index(names='時段'), hide_index=True, key='exposure_sessions_summary')
    equity_chart = go.Figure() if 'equity' in opened else None
    position_series = []
    rows = active[['date', 'end_qty', 'peak_qty', 'entries_qty', 'exits_qty']].copy()
    colors = palette(appearance)

    def add_positions(chart, rows, limit, label, dash, monthly, matches, show_zero):
        end_title = '時段末持倉' if scope != '整日' else '日終持倉'
        display = rows
        if monthly:
            display = rows.assign(date=rows.date.dt.to_period('M').dt.to_timestamp()).groupby('date', as_index=False).agg(
                end_qty=('end_qty', 'mean'), peak_qty=('peak_qty', 'max'))
            end_title = '月均'+end_title
        peak_title = '月內最高持倉' if monthly else '最高持倉'
        # Keep timestamps on the common date axis. Nulls also skip hover rows.
        peak_qty, end_qty = display.peak_qty, display.end_qty
        if not monthly and not show_zero:
            peak_qty = peak_qty.mask(peak_qty.eq(0))
            end_qty = end_qty.mask(end_qty.eq(0))
        if matches is not None:
            peak_qty = peak_qty.where(matches)
            end_qty = end_qty.where(matches)
        if label:
            chart.add_scatter(x=display.date, y=peak_qty, name=label+peak_title,
                                       mode='lines+markers' if monthly else 'markers', line=dict(dash='dot', color=colors['muted']),
                                       marker=dict(symbol='diamond-open', size=6, color=colors['muted']))
        else:
            chart.add_bar(x=display.date, y=peak_qty, name=peak_title, opacity=.40,
                                   marker_color=colors['accent'], width=(20 if monthly else .72)*86_400_000)
        chart.add_scatter(x=display.date, y=end_qty, name=label+end_title,
                                   mode='lines+markers' if monthly else 'markers', line=dict(dash=dash),
                                   marker=dict(symbol='circle-open' if label else 'circle', size=6,
                                               color=colors['muted'] if label else colors['foreground']))
        if limit is not None:
            chart.add_scatter(x=rows.date, y=[limit]*len(rows), name=label+'max_qty', mode='lines',
                                       line=dict(dash='dash' if not label else 'dot'))
        over = rows.peak_qty.gt(limit) if limit is not None else pd.Series(False, index=rows.index)
        abnormal = over | rows.min_qty.lt(0)
        excess = rows.loc[abnormal if matches is None else abnormal & matches]
        if not excess.empty:
            chart.add_scatter(x=excess.date, y=excess.peak_qty.where(over, excess.min_qty),
                                       name=label+'口數異常', mode='markers', marker=dict(color='#e05a67', size=8))

    def add_curves(result_data, generation, rows, trades, limit, label='', dash='solid', incomplete=False):
        if rows.empty:
            return None
        if 'positions' in opened:
            position_series.append((rows, limit, label, dash))
        if equity_chart is None and (settings is None or label):
            return None
        if incomplete or (not trades.empty and not {'qty', 'entry_price', 'exit_price', 'profit', 'open_Time', 'close_Time'}.issubset(trades)):
            return None
        result = run_analysis(result_data, ('exposure-equity', generation, name, scope, tuple(costs.values())),
                              lambda: equity_at_marks(rows, trades, **costs))
        curves = [
            (result.equity, '扣成本權益'),
            (result.equity + result.cost, '零成本權益'),
            (capital + result.net_realized, '扣成本累計已實現損益＋初始資金'),
        ]
        if equity_chart is not None:
            for values, title in curves:
                equity_chart.add_scatter(x=rows.date, y=values, name=label+title, mode='lines',
                                         line=dict(dash=dash), visible='legendonly' if label and title != '扣成本權益' else True)
        return result

    equity = add_curves(data, market_key, active, selected, cap, incomplete=position.get('open_at_end', False))
    if baseline is not None and opened.intersection(('positions', 'equity')):
        try:
            reference_market = load_sessions(baseline)
            if not reference_market.empty and name in reference_market.name.unique():
                other = baseline.get('metadata', {}).get('positions') or {}
                other_records = product_records(baseline, name, reference_market)
                if other_records.empty or fields.issubset(other_records):
                    reference_key = reference_market.attrs.get('file_identity')
                    reference_day, reference_night = run_analysis(
                        baseline, ('daily-exposure', reference_key, name),
                        lambda: daily_exposure(reference_market, other_records, other, name))
                    reference = reference_day if scope == '整日' else reference_night.loc[reference_night.session.eq(scope)]
                    add_curves(baseline, reference_key, reference, other_records, other.get('max_qty', {}).get(name),
                               'Benchmark · ', 'dash', other.get('open_at_end', False))
        except (OSError, TypeError, ValueError, pickle.UnpicklingError):
            st.caption('Benchmark 的 KBar 無法讀取，仍可查看目前紀錄。')
    if equity is not None:
        rows = rows.assign(收價=equity.mark.to_numpy(), 累計成本=equity.cost.to_numpy(), 未實現損益=equity.unrealized.to_numpy(),
                           淨權益=equity.equity.to_numpy(), 權益回撤_pct=equity.drawdown_pct.to_numpy())
    if settings is not None:
        settings.download_button('下載持倉與權益 CSV', rows.to_csv(index=False).encode('utf-8-sig'), 'exposure.csv', 'text/csv',
                                 key='performance_exposure_csv',
                                 help=(f'逐日資料。所選時段最後一次估值的累計成本為 {equity.cost.iloc[-1]:,.2f}，'
                                       f'權益最大回撤為 {equity.drawdown_pct.min():,.2f}%。' if equity is not None else '匯出逐日持倉資料。'))
    extra = {}
    if position_series:
        def render_positions():
            granularity = remembered_widget(st.radio, '持倉圖尺度', ['月概覽', '逐日明細'], key='exposure_granularity',
                                            horizontal=True, help='逐日圖略過 0 口圖示；統計和 CSV 仍計入 0 口。')
            end_title = '日終持倉' if scope == '整日' else '時段末持倉'
            fields = {'end': ('end_qty',), 'peak': ('peak_qty',), 'either': ('end_qty', 'peak_qty')}
            labels = {'end': end_title, 'peak': '最高持倉', 'either': '任一符合'}
            matching = remembered_widget(st.selectbox, '篩選依據', list(fields), key='position_filter_field',
                                          index=2, format_func=labels.get)
            observed = active[list(fields[matching])].stack().dropna()
            minimum = min(0, int(observed.min())) if not observed.empty else 0
            maximum = max(0, int(observed.max())) if not observed.empty else 0
            options = ['全部', *range(minimum, maximum+1)]
            from slider_ui import position_slider
            with st.container(key='position_qty_adjust'):
                amount = position_slider('持倉口數', options, key='position_filter_qty',
                                         help='輸入或滑到「全部」可清除篩選，選定口數後顯示符合的交易日。')
            lots = [] if amount == '全部' else [amount]
            monthly = granularity == '月概覽' and not lots
            chart = go.Figure()
            matched_rows = active.iloc[:0]
            for source, limit, label, dash in position_series:
                mask = source[list(fields[matching])].isin(lots).any(axis=1) if lots else None
                add_positions(chart, source, limit, label, dash, monthly, mask, 0 in lots)
                if not label and mask is not None:
                    matched_rows = source.loc[mask]
            chart.update_layout(height=326, margin=dict(t=64, b=35), hovermode='x unified', yaxis_title='口')
            chart.update_xaxes(hoverformat='%Y-%m' if monthly else '%Y-%m-%d')
            st.plotly_chart(style_figure(chart, appearance), theme=None, use_container_width=True,
                            key='performance-chart-positions')
            if lots:
                if matched_rows.empty:
                    st.info('目前回測沒有符合的交易日。')
                else:
                    with st.expander(f'符合條件的交易日（{len(matched_rows):,} 日）', expanded=True):
                        details = matched_rows.sort_values('date', ascending=False)
                        dataframe(pd.DataFrame({'交易日': details.date.dt.strftime('%Y-%m-%d'),
                                                end_title: details.end_qty, '最高持倉': details.peak_qty}),
                                  hide_index=True, key='position_filter_dates')

        extra['positions'] = render_positions
    if 'position_distribution' in opened and not active.empty:
        def render_position_distribution():
            show_percent = remembered_widget(st.toggle, '顯示交易日百分比', key='position_distribution_percent',
                                             value=False)
            frequency, cumulative = st.columns(2, gap='small')
            for column, key, title, is_cumulative in [
                (frequency, 'position_distribution', '各口數分布', False),
                (cumulative, 'position_cumulative', '累積分布', True),
            ]:
                chart = position_distribution(active, scope, colors, len(daily), show_percent, cumulative=is_cumulative)
                unit = '占總交易日數（%）' if show_percent else '交易日數'
                chart.update_layout(height=365, margin=dict(t=64, b=84), hovermode='x unified',
                                    title=dict(text=title, x=.5, xanchor='center'),
                                    legend=dict(orientation='h', x=.5, xanchor='center', y=-.26, yanchor='top'),
                                    yaxis_title='累計'+unit if is_cumulative else unit)
                column.plotly_chart(style_figure(chart, appearance, number_format='.2~%' if show_percent else ',.0f'),
                                    theme=None, use_container_width=True, key='performance-chart-'+key)

        extra['position_distribution'] = render_position_distribution
    if equity_chart is not None and equity_chart.data:
        equity_chart.update_layout(height=326, margin=dict(t=64, b=35), hovermode='x unified', yaxis_title='金額')
        extra['equity'] = style_figure(equity_chart, appearance).to_dict()
    return extra
