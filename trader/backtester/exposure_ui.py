"""Optional performance panels that share the existing chart date controls."""
from pathlib import Path
import pickle

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from exposure import daily_exposure, equity_at_marks, label_sessions, local_times, session_prices
from filters import remembered_widget
from ui import dataframe, palette, style_figure


EXPOSURE_HELP = (
    '台北時間 08:45–13:45 為日盤；15:00–翌日 05:00 的同一段夜盤歸入下一個有日盤資料的交易日。'
    '月概覽顯示各月最高持倉與平均時段末持倉；逐日明細略過 0 口圖示。'
    '舊紀錄以已平倉明細重建，同一時間戳使用淨變動。'
)


@st.cache_data(max_entries=12, show_spinner=False)
def market_sessions(filename, modified, size, mode, scale):
    with Path(filename).open('rb') as stream:
        return sessions_from_scales(pickle.load(stream).get('KBars_'+mode, {}), scale)


def sessions_from_scales(scales, scale):
    if not scales:
        return pd.DataFrame()
    return session_prices(scales[scale if scale in scales else next(iter(scales))])


def load_sessions(data):
    metadata = data.get('metadata', {}).get('positions') or {}
    scale = metadata.get('primary_scale')
    if data.get('bars_file') and data.get('_snapshot_path'):
        path = (Path(data['_snapshot_path']).parent / data['bars_file']).resolve()
        details = path.stat()
        return market_sessions(str(path), details.st_mtime_ns, details.st_size, data['mode'], scale)
    return sessions_from_scales(data.get('KBars_'+data['mode'], {}), scale)


def product_records(data, name, market):
    records = data['Records']
    if 'name' in records and name:
        return records.loc[records.name.astype(str).eq(name)]
    if len(market.name.unique()) == 1:
        return records
    return records.iloc[:0]


def add_exposure_panels(data, baseline, appearance):
    try:
        market = load_sessions(data)
    except (OSError, ValueError, TypeError, pickle.UnpicklingError) as error:
        st.warning(f'無法讀取持倉用 KBar：{error}')
        return {}
    if market.empty:
        st.info('此紀錄缺少可辨識日夜盤的 KBar，無法計算完整的逐日持倉與權益。')
        return {}
    names = [str(name) for name in market.name.unique()]
    name = remembered_widget(st.selectbox, '持倉商品', names, key='exposure_product')
    position = data.get('metadata', {}).get('positions') or {}
    cap = position.get('max_qty', {}).get(name)
    notes = [EXPOSURE_HELP]
    if cap is None:
        notes.append('此紀錄未保存商品口數上限。')
    if market.attrs.get('unassigned_night_bars'):
        notes.append('資料尾端缺少下一個日盤，無法確定歸屬的夜盤未列入統計。')
    scope_control, view_control = st.columns(2)
    scope = remembered_widget(scope_control.radio, '交易時段', ['整日', '日盤', '夜盤'], key='exposure_session',
                              horizontal=True, help='\n\n'.join(notes))
    granularity = remembered_widget(view_control.radio, '持倉圖尺度', ['月概覽', '逐日明細'], key='exposure_granularity',
                                    horizontal=True,
                                    help='柱形是最高持倉，點是時段末持倉。逐日圖省略 0 口柱形與散點；月概覽統計及 CSV 仍計入 0 口。')
    selected = product_records(data, name, market)
    fields = {'open_Time', 'close_Time', 'qty'}
    if not selected.empty and not fields.issubset(selected):
        st.warning('此紀錄缺少進出場時間或成交口數。')
        return {}
    daily, sessions = daily_exposure(market, selected, position, name)
    if not data.get('history_available', True) or daily.empty:
        return {}
    active = daily if scope == '整日' else sessions.loc[sessions.session.eq(scope)]
    if active.empty:
        st.caption('此商品在所選時段沒有 KBar。')
    if position.get('open_at_end'):
        st.warning('回測結束仍有未平倉部位。持倉依實際事件顯示，此紀錄缺少完整配對資料，無法可靠估算權益。')
    with st.expander('日夜盤統計與成本情境'):
        first, second, third = st.columns(3)
        capital = remembered_widget(first.number_input, '初始資金', min_value=1., value=1_000_000., key='exposure_capital',
                                    help='權益以所選時段最後一根 K 棒的收價估值，沿用引擎損益方向。費、稅與滑價只套用於此情境。')
        point = remembered_widget(second.number_input, '每點金額', min_value=.01, value=1., key='exposure_point_value')
        fee = remembered_widget(third.number_input, '單邊每口手續費', min_value=0., value=0., key='exposure_fee')
        first, second = st.columns(2)
        tax = remembered_widget(first.number_input, '單邊交易稅率（%）', min_value=0., max_value=100., value=0., format='%.5f', step=.001, key='exposure_tax')
        slip = remembered_widget(second.number_input, '單邊滑價（點）', min_value=0., value=0., key='exposure_slippage')
        totals = sessions.groupby('session').agg(
            場次=('date', 'size'), 進場口數=('entries_qty', 'sum'), 出場口數=('exits_qty', 'sum'),
            最高持倉=('peak_qty', 'max'), 平均收盤持倉=('end_qty', 'mean'))
        if not selected.empty and {'profit', 'close_Time'}.issubset(selected):
            exits = label_sessions(selected.close_Time, market.date.unique()).assign(profit=selected.profit.to_numpy())
            exits = exits.dropna(subset=['date']).groupby('session').profit
            totals['平倉損益（原始單位）'] = exits.sum()
            totals['獲利明細比例（%）'] = exits.apply(lambda values: 100*values.gt(0).mean())
        costs = dict(point_value=point, fee=fee, tax_rate=tax/100, slippage=slip, capital=capital)
        equity_fields = fields | {'entry_price', 'exit_price', 'profit'}
        if not position.get('open_at_end') and (selected.empty or equity_fields.issubset(selected)):
            session_equity = equity_at_marks(sessions, selected, **costs)
            changes = session_equity.equity.diff()
            changes.iloc[0] = session_equity.equity.iloc[0] - capital
            totals['權益變動（扣成本）'] = changes.groupby(sessions.session.to_numpy()).sum(min_count=1)
        dataframe(totals.reset_index(names='時段'), hide_index=True, key='exposure_sessions_summary')
    position_chart = go.Figure()
    equity_chart = go.Figure()
    rows = active[['date', 'end_qty', 'peak_qty', 'entries_qty', 'exits_qty']].copy()
    monthly = granularity == '月概覽'
    colors = palette(appearance)

    def add_curves(rows, trades, limit, label='', dash='solid', incomplete=False):
        if rows.empty:
            return None
        end_title = '時段末持倉' if scope != '整日' else '日終持倉'
        display = rows
        if monthly:
            display = rows.assign(date=rows.date.dt.to_period('M').dt.to_timestamp()).groupby('date', as_index=False).agg(
                end_qty=('end_qty', 'mean'), peak_qty=('peak_qty', 'max'))
            end_title = '月均'+end_title
        peak_title = '月內最高持倉' if monthly else '最高持倉'
        # Keep timestamps on the common date axis. Nulls also skip hover rows.
        peak_qty = display.peak_qty if monthly else display.peak_qty.mask(display.peak_qty.eq(0))
        end_qty = display.end_qty if monthly else display.end_qty.mask(display.end_qty.eq(0))
        if label:
            position_chart.add_scatter(x=display.date, y=peak_qty, name=label+peak_title,
                                       mode='lines+markers' if monthly else 'markers', line=dict(dash='dot', color=colors['muted']),
                                       marker=dict(symbol='diamond-open', size=6, color=colors['muted']))
        else:
            position_chart.add_bar(x=display.date, y=peak_qty, name=peak_title, opacity=.40,
                                   marker_color=colors['accent'], width=(20 if monthly else .72)*86_400_000)
        position_chart.add_scatter(x=display.date, y=end_qty, name=label+end_title,
                                   mode='lines+markers' if monthly else 'markers', line=dict(dash=dash),
                                   marker=dict(symbol='circle-open' if label else 'circle', size=6,
                                               color=colors['muted'] if label else colors['foreground']))
        if limit is not None:
            position_chart.add_scatter(x=rows.date, y=[limit]*len(rows), name=label+'max_qty', mode='lines',
                                       line=dict(dash='dash' if not label else 'dot'))
        over = rows.peak_qty.gt(limit) if limit is not None else pd.Series(False, index=rows.index)
        excess = rows.loc[over | rows.min_qty.lt(0)]
        if not excess.empty:
            position_chart.add_scatter(x=excess.date, y=excess.peak_qty.where(over, excess.min_qty),
                                       name=label+'口數異常', mode='markers', marker=dict(color='#e05a67', size=8))
        if incomplete or (not trades.empty and not {'qty', 'entry_price', 'exit_price', 'profit', 'open_Time', 'close_Time'}.issubset(trades)):
            return None
        result = equity_at_marks(rows, trades, **costs)
        for values, title in [
            (result.equity, '扣成本權益'),
            (result.equity + result.cost, '零成本權益'),
            (capital + result.net_realized, '扣成本累計已實現損益＋初始資金'),
        ]:
            equity_chart.add_scatter(x=rows.date, y=values, name=label+title, mode='lines',
                                     line=dict(dash=dash), visible='legendonly' if label and title != '扣成本權益' else True)
        return result

    equity = add_curves(active, selected, cap, incomplete=position.get('open_at_end', False))
    if baseline is not None:
        try:
            reference_market = load_sessions(baseline)
            if not reference_market.empty and name in reference_market.name.unique():
                other = baseline.get('metadata', {}).get('positions') or {}
                other_records = product_records(baseline, name, reference_market)
                if other_records.empty or fields.issubset(other_records):
                    reference_day, reference_night = daily_exposure(reference_market, other_records, other, name)
                    reference = reference_day if scope == '整日' else reference_night.loc[reference_night.session.eq(scope)]
                    add_curves(reference, other_records, other.get('max_qty', {}).get(name), 'Benchmark · ', 'dash', other.get('open_at_end', False))
        except (OSError, TypeError, ValueError, pickle.UnpicklingError):
            st.caption('Benchmark 的 KBar 無法讀取，仍可查看目前紀錄。')
    if equity is not None:
        rows = rows.assign(收價=equity.mark.to_numpy(), 累計成本=equity.cost.to_numpy(), 未實現損益=equity.unrealized.to_numpy(),
                           淨權益=equity.equity.to_numpy(), 權益回撤_pct=equity.drawdown_pct.to_numpy())
    st.download_button('下載持倉與權益 CSV', rows.to_csv(index=False).encode('utf-8-sig'), 'exposure.csv', 'text/csv',
                       key='performance_exposure_csv',
                       help=(f'逐日資料。所選時段最後一次估值的累計成本為 {equity.cost.iloc[-1]:,.2f}，'
                             f'權益最大回撤為 {equity.drawdown_pct.min():,.2f}%。' if equity is not None else '匯出逐日持倉資料。'))
    position_chart.update_xaxes(hoverformat='%Y-%m' if monthly else '%Y-%m-%d')
    extra = {}
    for key, chart, unit in [('positions', position_chart, '口'), ('equity', equity_chart, '金額')]:
        if chart.data:
            chart.update_layout(height=326, margin=dict(t=64, b=35), hovermode='x unified', yaxis_title=unit)
            extra[key] = style_figure(chart, appearance).to_dict()
    return extra
