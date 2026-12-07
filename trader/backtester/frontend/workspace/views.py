"""Transaction and KBar views shared by the topic tabs."""
import pandas as pd
import streamlit as st
import hashlib
import uuid
from data import indicator_snapshot, normalize_bars, trade_window, trade_records
from ui import dataframe
from filters import remember_value, remembered_value, render_filters, remembered_widget
from preferences import load_filter_preferences, save_filter_preferences, save_result_selection


def persisted_trade_rows(data, path):
    records = data['Records']
    selection_identity = hashlib.sha256((str(st.session_state.get('workspace_path', ''))+'\0'+str(path.resolve())+'\0'+str(data['created_at'])).encode()).hexdigest()
    selection_state = '_trade_selected_ids:'+selection_identity
    selection_scope = 'trade-selection:'+selection_identity
    if selection_state not in st.session_state:
        saved = [] if data.get('_validation_trial') else load_filter_preferences(selection_scope).get('rows', [])
        st.session_state[selection_state] = list(dict.fromkeys(
            value for value in saved if type(value) is int and 0 <= value < len(records))) if isinstance(saved, list) else []
    return selection_identity, selection_state, selection_scope, st.session_state[selection_state]


def render_transactions(data, path, *, include_cohort=False):
    records = data['Records'].reset_index(drop=True)
    filtered = records
    selected = None
    selection_identity, selection_state, selection_scope, saved_ids = persisted_trade_rows(data, path)
    trial = bool(data.get('_validation_trial'))
    filter_scope = 'validation_trade_filters' if trial else 'trade_filters'

    def persist_selection(identifiers, force=False):
        changed = identifiers != st.session_state[selection_state]
        st.session_state[selection_state] = identifiers
        if not trial and (changed or force):
            try:
                save_filter_preferences(selection_scope, {'rows': identifiers})
                mode = data.get('mode', 'short')
                if (st.session_state.get('history_mode', mode) == mode
                        and st.session_state.get('history_selection') in (None, data['created_at'])):
                    st.session_state.setdefault('history_selections', {})[mode] = data['created_at']
                    save_result_selection(st.session_state.get('workspace_path', ''), path, mode, data['created_at'])
            except OSError as error:
                st.warning(f'交易勾選仍保留於本次工作階段，但本機保存失敗：{error}')

    drill = None if trial else st.session_state.pop('_statistics_drill', None)
    if drill:
        persist_selection([])
        saved_ids = []
        from filter_ui import seed_filters
        seed_filters('trade_filters', drill)
        st.session_state['trade_profit_filter'] = '全部'
        st.session_state.setdefault('_filter_widget_drafts', {})['trade_profit_filter'] = '全部'
        st.session_state['trade_selection_epoch'] = st.session_state.get('trade_selection_epoch', 0)+1
    st.subheader('回測交易明細', help='點交易列會單選該筆。用左側核取方塊可複選，右圖會疊加各筆進出場。「顯示全部 K 線／清除選取」會恢復完整走勢。')
    from statistics_ui import drill_origin_scope
    origin_scope = drill_origin_scope(data)
    if origin_scope not in st.session_state:
        st.session_state[origin_scope] = load_filter_preferences(origin_scope)
    origin = st.session_state[origin_scope]
    if origin.get('run') == data.get('created_at') and origin.get('mode') == data.get('mode'):
        label, back = st.columns([2, 1], vertical_alignment='center')
        reason = origin.get('reason', '').replace('\n', ' ')
        label.text(' · '.join(part for part in (origin.get('period', ''), reason) if part))
        def return_to_statistics():
            st.session_state['_requested_topic'] = '回測工作區與績效'
            if origin.get('section') == 'period':
                st.session_state['_return_to_period_origin'] = True
            else:
                st.session_state['_return_to_condition_origin'] = True
        title = '← 回到年度／月份統計' if origin.get('section') == 'period' else '← 回到來源條件'
        back.button(title, key='return_to_trade_condition', on_click=return_to_statistics)
    if records.empty:
        st.info('本次沒有交易，仍可瀏覽 KBar 與技術指標。')
    else:
        def clear_trade():
            persist_selection([], force=True)
            from chart_disclosure import ChartDisclosure
            ChartDisclosure('kbar').set_open(['price'], True)
            st.session_state['trade_selection_epoch'] = st.session_state.get('trade_selection_epoch', 0)+1
            for key in list(st.session_state):
                if key.startswith('dates-'):
                    del st.session_state[key]
        with st.container(key='trade_action_row'):
            filter_slot, clear_slot = st.columns([1.4, 1], gap='small', vertical_alignment='center')
            profit_filter = remembered_widget(filter_slot.radio, '交易篩選', ['全部', '獲利', '虧損'],
                                               horizontal=True, key='validation_trade_profit_filter' if trial else 'trade_profit_filter')
            clear_slot.button('顯示全部 K 線／清除選取', on_click=clear_trade)
        filtered = records.copy()
        filtered.insert(0, '交易編號', range(len(records)))
        if profit_filter != '全部' and 'profit' in filtered:
            filtered = filtered.loc[filtered.profit > 0] if profit_filter == '獲利' else filtered.loc[filtered.profit < 0]
        filtered, filter_token = render_filters(filtered, filter_scope, chips=True)
        if not trial:
            st.session_state['_nav_status_trades'] = f'{len(filtered):,} 筆交易'
        with st.expander('交易欄位'):
            columns = remembered_widget(st.multiselect, '明細欄位', filtered.columns.tolist(), key='trade_display_fields',
                                     default=[c for c in ['open_Time', 'close_Time', 'profit'] if c in filtered])
        epoch = st.session_state.get('trade_selection_epoch', 0)
        view_key = f"trades-{selection_identity}-{profit_filter}-{filter_token}-{epoch}"
        session = st.session_state.setdefault('_trade_selection_session', uuid.uuid4().hex)+':'+str(epoch)
        identifiers = filtered['交易編號'].tolist()

        def selection_changed(event):
            if event.get('selection_session') != session or st.session_state.get('trade_selection_epoch', 0) != epoch:
                return
            event_id = event.get('event_id')
            seen = st.session_state.setdefault('_trade_selection_events', {})
            events = seen.setdefault(view_key, [])
            if not isinstance(event_id, str) or not event_id or event_id in events:
                return
            selection = event.get('selection')
            rows = selection.get('rows') if isinstance(selection, dict) else None
            if not isinstance(rows, list) or not all(type(row) is int and 0 <= row < len(identifiers) for row in rows):
                return
            events.append(event_id)
            del events[:-64]
            if rows and not st.session_state[selection_state]:
                from chart_disclosure import ChartDisclosure
                ChartDisclosure('kbar').set_open(['price'], True)
                st.session_state['_filter_widget_drafts'] = {
                    **st.session_state.get('_filter_widget_drafts', {}), 'kbar_view': '走勢與進出場'}
            persist_selection([identifiers[row] for row in rows])

        event = dataframe(filtered[columns], on_select='rerun', selection_mode='multi-row', height=720,
                             state_key='trades:'+selection_identity,
                             on_selection_change=selection_changed, selection_session=session,
                             selected_rows=[index for index, identifier in enumerate(filtered['交易編號']) if identifier in saved_ids],
                             hide_index=True, use_container_width=True,
                             key=view_key)
        st.download_button('下載交易 CSV', filtered.to_csv(index=False).encode('utf-8-sig'),
                           'backtest-records.csv', 'text/csv')
        if event.get('received', False):
            selection_changed(event)
        selected_rows = [index for index, identifier in enumerate(filtered['交易編號']) if identifier in st.session_state[selection_state]]
        if selected_rows and all(0 <= row < len(filtered) for row in selected_rows):
            selected = filtered.iloc[selected_rows].copy()
            st.caption(f"已選取 {len(selected)} 筆交易："+', '.join(selected['交易編號'].astype(str)))

    if include_cohort:
        from filter_ui import current_filter_spec
        return selected, filtered, current_filter_spec(filter_scope)
    return selected


def overview_bars(frame, indicators=(), limit=5000, sma_periods=(), sma_source=None):
    """Cover the entire time range; aggregate OHLCV only when it is too large to draw."""
    columns = [c for c in frame if str(c).lower() in ['time', 'open', 'high', 'low', 'close', 'volume'] or c in indicators]
    if sma_periods:
        from kbar_panels import add_price_smas
        frame = add_price_smas(sma_source, frame[columns], sma_periods)
    else:
        frame = frame[columns]
    frame = normalize_bars(frame)
    if len(frame) <= limit:
        return frame, None
    minutes = max(1, int((frame.Time.iloc[-1]-frame.Time.iloc[0]).total_seconds()/60/limit)+1)
    frequency = f'{minutes}min'
    aggregations = {c: {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}.get(c, 'last')
                    for c in frame if c != 'Time'}
    reduced = frame.set_index('Time').resample(frequency).agg(aggregations)
    price = next((c for c in ['close', 'open'] if c in reduced), None)
    reduced = reduced.dropna(subset=[price]) if price else reduced.dropna(how='all')
    return reduced.reset_index(), frequency


@st.cache_resource(max_entries=4, show_spinner=False)
def cached_overview(token, source, scale, name, indicators, limit, _frame, sma_periods=(), _sma_source=None):
    return overview_bars(_frame, indicators, limit, sma_periods, _sma_source)


def render_kbars(data, selected, strategy_export=None, *, batch_research=False, allow_research=True,
                 market_controls=None, report_research=None):
    selected_frame = pd.DataFrame(trade_records(selected))
    selected = selected_frame if not selected_frame.empty else None
    sources = [key for key in ['KBars_short', 'KBars_long'] if data.get(key)]
    if not sources:
        st.warning('快照沒有 KBar 資料')
        return
    if not batch_research:
        st.subheader('KBar 與技術指標', help='選擇資料集、週期、商品與技術指標；交易選取會同步標示進出場。\n\n走勢圖支援同步游標、縮放與放大檢視。原始資料可依選定時間區間分析。')
    prefix = 'research_' if batch_research else ''
    if market_controls is not None:
        source_column, scale_column, product_column = market_controls
    else:
        source_column, scale_column, product_column = st.columns(3, vertical_alignment='bottom')
    with source_column:
        source = remembered_widget(st.selectbox, '資料集', sources, key=prefix+'kbar_source', index=sources.index('KBars_'+data['mode']) if 'KBars_'+data['mode'] in sources else 0)
    if not batch_research and selected is not None and source != 'KBars_'+data['mode']:
        st.info('目前檢視另一資料集；交易標記來自原回測，該資料集可能不包含成交期間。')
    scales = data[source]
    with scale_column:
        scale = remembered_widget(st.selectbox, 'K 線週期', list(scales), key=f'{prefix}kbar_scale-{source}')
    frame = scales[scale]
    name = None
    if 'name' in frame:
        names = frame.name.dropna().unique().tolist()
        if not batch_research and selected is not None and 'name' in selected:
            selected_names = selected['name'].dropna().unique().tolist()
            with product_column:
                name = remembered_widget(st.selectbox, '商品', selected_names, key=f'kbar_trade_product-{source}-{scale}')
            selected = selected.loc[selected.name == name]
            if len(names) != 1 or names[0] != name:
                frame = frame.loc[frame.name == name]
            st.caption(f"交易商品：{name} ｜ 疊加 {len(selected)} 筆交易")
        elif names:
            with product_column:
                name = remembered_widget(st.selectbox, '商品', names, key=f'{prefix}kbar_product-{source}-{scale}')
            if len(names) > 1:
                frame = frame.loc[frame.name == name]
            if batch_research and selected is not None and 'name' in selected:
                selected = selected.loc[selected.name == name]
    if frame.empty:
        st.info('此資料集沒有對應商品資料。')
        return
    try:
        # Standard engine frames are already datetime-sorted. Normalize only the displayed
        # slice rather than copying/sorting every indicator across the entire dataset.
        if ('Time' not in frame or not pd.api.types.is_datetime64_any_dtype(frame.Time)
                or not frame.Time.is_monotonic_increasing):
            frame = normalize_bars(frame)
        schema = normalize_bars(frame.iloc[:0])
    except ValueError as error:
        st.error(str(error))
        return

    topic = (remembered_widget(st.radio, 'KBar 檢視', ['走勢與進出場', '欄位研究'],
                              horizontal=True, key='kbar_view') if allow_research and not batch_research else None)
    if batch_research or topic == '欄位研究':
        from research_ui import render_research
        research_fields = [c for c in schema if c not in ('Time', 'tTime', 'name')
                           and pd.api.types.is_numeric_dtype(schema[c])]
        return render_research(frame, research_fields, data, selected, source, scale, name,
                               strategy_export, batch=batch_research, report=report_research)

    # Keep row identity through filtering so an SMA can use every source bar,
    # including earlier bars hidden by the date range or the field conditions.
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.copy(deep=False)
        frame.index = pd.RangeIndex(len(frame))
    indicator_frame = frame
    frame, filter_token = render_filters(frame, f'kbar_filters-{source}-{scale}-{name}')
    if frame.empty:
        st.info('目前條件沒有符合的 KBar，請調整或清除條件。')
        return
    fields = [c for c in schema if c not in ['open', 'high', 'low', 'close', 'volume', 'Time', 'name']]
    numeric = [c for c in fields if pd.api.types.is_numeric_dtype(schema[c])]
    from indicator_selection import render_indicators
    indicators = render_indicators(numeric, f'indicators-{source}-{scale}')
    settings = st.expander('圖表設定')
    settings.caption('X 軸使用所選週期的 Time 欄位。放大盤中範圍可看分鐘刻度，滑鼠移到資料點可看完整日期與時間。')
    from chart_settings import ChartSettings
    chart_settings = ChartSettings()
    identifiers = selected['交易編號'].astype(str).tolist() if selected is not None and '交易編號' in selected else []
    selection_key = hashlib.sha256(','.join(identifiers).encode()).hexdigest()[:12] if selected is not None else 'all'
    follow = (chart_settings.widget(settings.checkbox, '依選取交易定位', 'follow', True,
                              help='勾選後縮放到所選交易的進出場期間與前後 K 棒；取消後可自行選擇日期，交易標記仍保留。')
              if selected is not None else False)
    if selected is None:
        settings.caption('在左側選取交易後，可啟用「依選取交易定位」。')
    trade = selected if follow else None
    if trade is not None:
        context = chart_settings.widget(settings.number_input, '進出場前後 K 棒數', 'context', 100,
                                        min_value=1, max_value=10000, step=1)
        visible = trade_window(frame, trade, context=int(context))
    else:
        first_day, last_day = indicator_frame.Time.iloc[0].date(), indicator_frame.Time.iloc[-1].date()
        with settings:
            dates = chart_settings.dates(source, scale, name, first_day, last_day)
        if len(dates) != 2:
            st.info('請選擇完整起訖日期')
            return
        visible = trade_window(frame, start=dates[0], end=dates[1])
    if visible.empty:
        st.info('選取範圍沒有 KBar。')
        return
    with settings:
        limit_column, padding_column = st.columns(2, vertical_alignment='bottom')
    limit = int(chart_settings.widget(limit_column.number_input, '最多顯示 K 棒數', 'limit', 5000,
                                      min_value=100, max_value=100000, step=100))
    start, end = visible.Time.iloc[0], visible.Time.iloc[-1]

    def load_chart_window(active_indicators, sma_periods):
        if trade is not None and len(visible) > limit:
            st.warning(f'範圍有 {len(visible):,} 根 K 棒，請縮小日期／前後棒數或提高上限，避免省略成交與指標資料。')
            return None
        sampled, frequency = cached_overview(
            (data.get('_bars_identity', data['created_at']), selection_key, filter_token, start, end, len(visible)),
            source, scale, name, tuple(active_indicators), limit, _frame=visible,
            sma_periods=sma_periods, _sma_source=indicator_frame)
        if frequency:
            st.caption(f'所選區間共 {len(visible):,} 根 K 棒；概覽以 {frequency} 彙整，指標取區間末值。')
        return sampled

    default_padding = 1000.
    price_columns = {str(c).lower(): c for c in visible}
    if trade is not None and {'high', 'low'}.issubset(price_columns):
        default_padding = max(5., float(visible[price_columns['high']].max()-visible[price_columns['low']].min())*.08)
    padding = chart_settings.widget(padding_column.number_input, '價格 Y 軸下方留白（點）', 'padding',
                                     default_padding, min_value=0.)
    compress_gaps = chart_settings.widget(settings.checkbox, '壓縮休市時間', 'compress_gaps', True)
    from kbar_panels import SMA_DEFAULTS, render_kbar_panels
    with settings, st.container(key='kbar_sma_controls'):
        st.markdown('**價格圖 SMA**', help='以所選週期的原始 K 棒收盤價計算。篩選和縮放只改變顯示範圍；歷史資料不足時，均線等累積到指定棒數才開始繪製。')
        columns = st.columns(3, gap='small', vertical_alignment='bottom')
        sma_periods = tuple(chart_settings.widget(column.number_input, f'SMA {slot}（棒）', f'sma_{slot}',
                                                 default, min_value=1, step=1)
                            for slot, (column, default) in enumerate(zip(columns, SMA_DEFAULTS), start=1))
    render_kbar_panels(load_chart_window, indicators, selected, padding, compress_gaps,
                       context=f'{source}:{scale}:{name}',
                       revision=f"{data['created_at']}:{source}:{scale}:{selection_key}:{filter_token}:{start}:{end}:{compress_gaps}",
                       result=data, window_key=(source, scale, name, selection_key, filter_token, start, end, len(visible), limit),
                       has_volume='volume' in schema, sma_periods=sma_periods)
    if selected is not None:
        with st.expander('進出場指標對照', expanded=True):
            st.caption('策略以 tOpen／tTime 成交。訊號列與成交所在列分開呈現；跨週期資料需依原回測可用時間解讀。')
            parts = []
            for index, item in selected.iterrows():
                part = indicator_snapshot(indicator_frame, item)
                part.insert(0, '交易編號', item.get('交易編號', index))
                if len(selected) > 1:
                    part.index = [f"交易 {item.get('交易編號', index)} · {label}" for label in part.index]
                parts.append(part)
            comparison = pd.concat(parts) if parts else pd.DataFrame()
            columns = [c for c in ['交易編號', 'Time', 'tTime', 'open', 'close', *indicators] if c in comparison]
            dataframe(comparison[columns], use_container_width=True, key='indicator_compare')
            if not allow_research:
                from trade_view_links import focus_feature, link_row
                link_row('indicator_feature_links', '在特徵關聯查看：', [c for c in indicators if c in comparison],
                         focus_feature, '{} ›')
    with st.expander('KBar 原始欄位'):
        # Follow the line indicators: whenever they change, the table shows Time plus
        # those indicators. Clearing the field afterwards shows every column.
        fields_key = f'fields-{source}-{scale}'
        synced = [column for column in ['Time', *indicators] if column in schema.columns]
        if remembered_value(fields_key+':synced', None) != synced:
            remember_value(fields_key+':synced', synced)
            st.session_state.setdefault('_filter_widget_drafts', {})[fields_key] = synced
        columns = remembered_widget(st.multiselect, '表格欄位（空白代表全部欄位）', schema.columns.tolist(),
                                    default=synced, key=fields_key, placeholder='全部欄位',
                                    help='預設與上方「折線指標」同步（Time＋所選指標），改指標時自動更新。'
                                         '可再加入或移除欄位；清空代表顯示全部欄位，包含非數值欄位。')
        columns = columns or schema.columns.tolist()
        raw = visible
        preview = normalize_bars(raw.head(1000))[columns]
        st.caption('原始資料前 1,000 列；圖表的概覽彙整不會修改原始資料。')
        dataframe(preview, use_container_width=True, key=f'raw_preview_{source}_{scale}')
        st.download_button('下載原始預覽 CSV', preview.to_csv(index=False).encode('utf-8-sig'),
                           'kbars-preview.csv', 'text/csv')
        csv_token = (data['created_at'], source, scale, filter_token, str(raw.Time.iloc[0]), str(raw.Time.iloc[-1]), tuple(columns))
        if st.button('產生完整區間 CSV'):
            export = normalize_bars(raw)[columns].to_csv(index=False).encode('utf-8-sig')
            st.session_state['kbar_csv'] = (csv_token, export)
        export = st.session_state.get('kbar_csv')
        if export and export[0] == csv_token:
            st.download_button('下載完整區間 CSV', export[1], 'kbars.csv', 'text/csv')
