// ③ 走勢與進出場
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api, toast } = G;
const PERIODS = ['近1個月', '近3個月', '近6個月', '近12個月', '全部期間'];
const SOURCE_LABEL = { KBars_short: 'KBars_short', KBars_long: 'KBars_long' };

function chartSettings() { return TR.get('chart', {}) || {}; }
function setChart(name, value) { TR.set('chart', { ...chartSettings(), [name]: value }); }

TR.marketControls = (r, { lockSource = false } = {}) => {
  // 頁首的 資料集／K 線週期／商品
  const box = TR.market;
  box.replaceChildren();
  const sources = lockSource ? [r.source] : (r.sources || []);
  if (sources.length) box.append(TR.select('資料集', sources, r.source, v => { TR.set('source', v); TR.refreshView(); }, { disabled: lockSource, format: v => SOURCE_LABEL[v] || v }));
  if (r.scales?.length) box.append(TR.select('K 線週期', r.scales, r.scale, v => { TR.patch('scales', r.source, v); TR.refreshView(); }));
  if (r.products?.length) box.append(TR.select('商品', r.products, r.product, v => { TR.patch('products', r.product_key, v); TR.refreshView(); }, { attr: 'product' }));
};

function render(host, ctx) {
  host.innerHTML = '<p class="tr-info">讀取 K 棒中…（第一次載入約需數秒）</p>';
  let panels = null;
  const state = { removed: false };
  const body = () => TR.body({ source: TR.get('source', null), kbar_models: TR.get('kbarFilter', {}), indicators: TR.get('indicators', []),
    chart: chartSettings(),
    // 價格圖與指標疊在同一張圖：圖展開時一併要所有指標的資料
    opened: TR.get('kbarOpen', ['price']).includes('price') ? ['price', ...TR.get('indicators', []).map(f => 'field:' + f)] : [] });
  api('/api/trades/kbars', { method: 'POST', body: body() }).then(r => {
    if (!ctx.alive() || state.removed) return;
    TR.marketControls(r);
    host.replaceChildren();
    host.append(TR.el(`<div class="head"><h2 title="選擇資料集、週期、商品與技術指標；交易選取會同步標示進出場。走勢圖支援同步游標、縮放與放大檢視。原始資料可依選定時間區間分析。">KBar 與技術指標</h2></div>`));
    if (r.warning && !r.sources) { host.append(TR.el(`<p class="tr-warn">${esc(r.warning)}</p>`)); return; }
    if (r.note) host.append(TR.el(`<p class="tr-info">${esc(r.note)}</p>`));
    if (r.product_caption) host.append(TR.el(`<p class="tr-cap">${esc(r.product_caption)}</p>`));
    if (r.filter) host.append(TR.filterBuilder({ result: r.filter, key: 'kbar:' + r.context,
      onChange: model => { TR.patch('kbarFilter', r.context, model); TR.refreshView(); } }));
    if (r.error) { host.append(TR.el(`<p class="tr-err">${esc(r.error)}</p>`)); return; }
    if (r.info && !r.numeric) { host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`)); blockFor(host, r); return; }
    // 折線指標 (各自使用獨立縱軸)
    const chosen = TR.get('indicators', []);
    const options = [...new Set([...(r.numeric || []), ...chosen])];
    host.append(TR.multi('折線指標（疊在價格圖上，各自使用獨立縱軸）', options, chosen, v => { TR.set('indicators', v); TR.refreshView(); }, { clear: '清除全部選取', placeholder: '搜尋數值欄位' }));
    if (r.unavailable?.length) host.append(TR.el(`<p class="tr-cap">目前資料沒有這些數值欄位，保留選取等待資料可用：${esc(r.unavailable.join(', '))}</p>`));
    host.append(settingsBlock(r));
    if (r.info) { host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`)); blockFor(host, r); return; }
    if (r.frequency_caption) host.append(TR.el(`<p class="tr-cap">${esc(r.frequency_caption)}</p>`));
    if (r.warning) host.append(TR.el(`<p class="tr-warn">${esc(r.warning)}</p>`));
    panels = panelsBlock(host, r);
    if (r.compare) host.append(compareBlock(r));
    host.append(rawBlock(r, body));
    blockFor(host, r);
  }).catch(error => { if (ctx.alive()) host.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
  return { remove() { state.removed = true; panels?.remove(); } };
}

// 阻擋訊息 → 跳到對應欄位：K 棒過多／選取範圍沒有 KBar (前後棒數或日期)、K 棒條件沒有結果、沒有對應商品
function blockFor(host, r) {
  const message = r.focus ? (r.focus === 'context' && r.warning ? r.warning : r.info || r.warning) : '';
  TR.block('kbar', message ? r.focus + '|' + message : '', () => {
    if (r.focus === 'product') return TR.market.querySelector('[data-attr=product]');
    if (r.focus === 'kbar-filter') return host.querySelector('.tr-filter details');
    if (r.focus === 'context') return host.querySelector('[data-attr=context]') || host.querySelector('[data-attr=limit]');
    if (r.focus === 'range') return host.querySelector('[data-attr=start]');
    return null;
  }, message);
}

// 圖表設定 (chart_settings.ChartSettings)
function settingsBlock(r) {
  const exp = TR.details('kbarSettings', '圖表設定', false);
  const b = exp.body;
  b.append(TR.el('<p class="tr-cap">X 軸使用所選週期的 Time 欄位。放大盤中範圍可看分鐘刻度，滑鼠移到資料點可看完整日期與時間。</p>'));
  const s = chartSettings();
  if (r.follow_available) {
    b.append(TR.check('依選取交易定位', s.follow !== false, v => { setChart('follow', v); TR.refreshView(); }, '勾選後縮放到所選交易的進出場期間與前後 K 棒；取消後可自行選擇日期，交易標記仍保留。'));
  } else b.append(TR.el('<p class="tr-cap">在左側選取交易後，可啟用「依選取交易定位」。</p>'));
  const row = TR.el('<div class="tr-grid3"></div>');
  if (r.follow) row.append(TR.number('進出場前後 K 棒數', r.context_bars ?? 100, v => { setChart('context', v); TR.refreshView(); }, { min: 1, max: 10000, attr: 'context' }));
  else if (r.range_key) {
    const ranges = { ...(s.ranges || {}) };
    const range = TR.el('<div class="tr-range"><span class="tr-label">瀏覽期間</span></div>');
    range.append(TR.radio(PERIODS, r.period, v => { ranges[r.range_key] = { period: v, custom: false, dates: r.dates }; setChart('ranges', ranges); TR.refreshView(); }, '瀏覽期間'));
    const dates = TR.el(`<div class="tr-dates"><span class="tr-label">自訂起訖日</span><span><input type="date" min="${esc(r.first_day)}" max="${esc(r.last_day)}" value="${esc(r.dates[0])}" aria-label="起始日" data-attr="start"> ～ <input type="date" min="${esc(r.first_day)}" max="${esc(r.last_day)}" value="${esc(r.dates[1])}" aria-label="結束日" data-attr="end"></span></div>`);
    const [start, end] = dates.querySelectorAll('input');
    const store = () => {
      if (!start.value || !end.value) { G.focusField(start.value ? end : start, '請選擇完整起訖日期'); return; }
      const pair = start.value <= end.value ? [start.value, end.value] : [end.value, start.value];
      ranges[r.range_key] = { period: r.period, custom: true, dates: pair }; setChart('ranges', ranges); TR.refreshView();
    };
    start.onchange = store; end.onchange = store;
    b.append(range, dates);
  }
  row.append(TR.number('最多顯示 K 棒數', r.limit ?? 5000, v => { setChart('limit', v); TR.refreshView(); }, { min: 100, max: 100000, step: 100, attr: 'limit' }));
  row.append(TR.number('價格 Y 軸下方留白（點）', r.padding ?? 1000, v => { setChart('padding', v); TR.refreshView(); }, { min: 0, step: 'any' }));
  b.append(row);
  b.append(TR.check('壓縮休市時間', s.compress !== false, v => { setChart('compress', v); TR.refreshView(); }));
  const sma = TR.el('<div class="tr-sma"><p class="tr-label" title="以所選週期的原始 K 棒收盤價計算。篩選和縮放只改變顯示範圍；歷史資料不足時，均線等累積到指定棒數才開始繪製。">價格圖 SMA</p><div class="tr-grid3"></div></div>');
  (r.sma || [120, 360, 7200]).forEach((value, slot) => sma.lastElementChild.append(TR.number(`SMA ${slot + 1}（棒）`, value, v => {
    const list = [...(chartSettings().sma || r.sma || [120, 360, 7200])]; list[slot] = v; setChart('sma', list); TR.refreshView(); }, { min: 1 })));
  b.append(sma);
  return exp;
}

// 價格與指標：比照即時監控的 K 線圖，K 棒、成交量、SMA 與所有折線指標疊在同一張圖 (指標各自使用獨立縱軸)；
// 滑鼠移到圖上，浮動提示列出該根 K 棒的時間、OHLC、量、SMA 與各指標值。右上角箭頭展開／關閉
const CHEVRON = up => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${up ? 'M6 15l6-6 6 6' : 'M6 9l6 6 6-6'}"/></svg>`;
function panelsBlock(host, r) {
  const indicators = r.indicators || [];
  const title = indicators.length ? `${r.price_label} ＋ ${indicators.length} 個指標` : r.price_label;
  const open = new Set(TR.get('kbarOpen', ['price'])).has('price');
  const card = TR.el(`<section class="tr-panel" data-k="price">
    <div class="tr-panel-head"><h3>${esc(title)}</h3>
      <button type="button" class="icon-btn tr-mini tr-toggle" title="${open ? '關閉' : '展開'}圖表" aria-label="${open ? '關閉' : '展開'} ${esc(title)}" aria-expanded="${open}">${CHEVRON(open)}</button></div>
    <div class="tr-panel-body"></div></section>`);
  card.querySelector('.tr-toggle').onclick = () => {
    const set = new Set(TR.get('kbarOpen', ['price'])); if (open) set.delete('price'); else set.add('price');
    TR.set('kbarOpen', [...set]); TR.refreshView();
  };
  const box = TR.el('<div class="tr-panels"></div>');
  box.append(card); host.append(box);
  if (!open) return null;
  const bodyEl = card.querySelector('.tr-panel-body');
  if (!r.chart) { bodyEl.innerHTML = '<p class="tr-cap">選取範圍沒有可繪製的資料。</p>'; return null; }
  // 指標顏色避開 SMA 已用的顏色，疊在同一張圖才分得出來
  const used = new Set((r.chart.sma || []).map(x => String(x.color).toLowerCase()));
  const palette = TR.IND_COLORS.filter(x => !used.has(x.toLowerCase()));
  const colors = palette.length ? palette : TR.IND_COLORS;
  const overlay = indicators.filter(f => (r.chart.fields || {})[f]).map(f => ({ field: f, color: colors[indicators.indexOf(f) % colors.length] }));
  const kp = TR.kpanels(box, { chart: r.chart, panels: [{ key: 'price', host: bodyEl, overlay }], trades: r.trades || [], padding: r.padding, compress: r.compress, heights: { price: 520 } });
  const items = [...(r.chart.sma || []).map(s => ({ name: s.label, color: s.color })), ...overlay.map(o => ({ name: o.field, color: o.color }))];
  if (items.length) {
    // 圖例點一下顯示／隱藏該線 (記住選擇)
    const legendEl = TR.el(`<div class="legend">${G.legendButtons(items)}</div>`);
    G.legendBind(legendEl, 'trades.kbarLegend', (name, visible) => kp?.lines?.get(name)?.applyOptions({ visible }));
    bodyEl.append(legendEl);
  }
  const missing = indicators.filter(f => !(r.chart.fields || {})[f]);
  if (missing.length) bodyEl.insertAdjacentHTML('beforeend', `<p class="tr-cap">選取範圍沒有這些指標的資料：${esc(missing.join(', '))}</p>`);
  return kp;
}

// 進出場指標對照 + 「在特徵關聯查看」
function compareBlock(r) {
  const exp = TR.details('kbarCompare', '進出場指標對照', true);
  exp.body.append(TR.el('<p class="tr-cap">策略以 tOpen／tTime 成交。訊號列與成交所在列分開呈現；跨週期資料需依原回測可用時間解讀。</p>'));
  const t = document.createElement('div'); exp.body.append(t);
  TR.simpleTable(t, r.compare, 'compare', { maxHeight: 360 });
  if (r.compare_links?.length) {
    const links = TR.el('<div class="tr-links"><span class="tr-cap">在特徵關聯查看：</span></div>');
    for (const field of r.compare_links) {
      const b = TR.el(`<button type="button" class="chip">${esc(field)} ›</button>`);
      b.onclick = () => {
        const feat = TR.get('feat', {}) || {};
        const current = Array.isArray(feat.lines) ? feat.lines : [];
        TR.set('feat', { ...feat, custom: true, lines: [field, ...current.filter(v => v !== field)].slice(0, 8) });
        TR.setView('特徵關聯');
      };
      links.append(b);
    }
    exp.body.append(links);
  }
  return exp;
}

// KBar 原始欄位：表格欄位與折線指標同步；預覽前 1,000 列、下載
function rawBlock(r, body) {
  const exp = TR.details('kbarRaw', 'KBar 原始欄位', false);
  const key = `${r.source}-${r.scale}`;
  const synced = ['Time', ...(r.indicators || [])].filter(c => r.schema.includes(c));
  const all = { ...(TR.get('raw', {}) || {}) };
  let entry = all[key] || {};
  if (JSON.stringify(entry.synced) !== JSON.stringify(synced)) { entry = { synced, fields: synced }; all[key] = entry; TR.set('raw', all); }
  const fields = (entry.fields || []).filter(c => r.schema.includes(c));
  exp.body.append(TR.multi('表格欄位（空白代表全部欄位）', r.schema, fields, v => { TR.patch('raw', key, { synced, fields: v }); load(); }, {
    placeholder: '全部欄位', help: '預設與上方「折線指標」同步（Time＋所選指標），改指標時自動更新。可再加入或移除欄位；清空代表顯示全部欄位，包含非數值欄位。' }));
  exp.body.append(TR.el('<p class="tr-cap">原始資料前 1,000 列；圖表的概覽彙整不會修改原始資料。</p>'));
  const tableEl = document.createElement('div'); exp.body.append(tableEl);
  const actions = TR.el('<div class="tr-actions"><button type="button" class="btn small" data-a="preview">下載原始預覽 CSV</button><button type="button" class="btn small" data-a="full">產生完整區間 CSV</button><a class="btn small" hidden download="kbars.csv">下載完整區間 CSV</a></div>');
  exp.body.append(actions);
  let preview = null;
  const columns = () => ((TR.get('raw', {}) || {})[key]?.fields || []).filter(c => r.schema.includes(c));
  const load = async () => {
    if (!exp.open) return;
    actions.querySelector('a').hidden = true;
    tableEl.innerHTML = '<p class="tr-info">讀取中…</p>';
    try {
      const out = await api('/api/trades/raw', { method: 'POST', body: { ...body(), columns: columns() } });
      if (out.info) { tableEl.innerHTML = `<p class="tr-info">${esc(out.info)}</p>`; return; }
      preview = out.table; TR.simpleTable(tableEl, out.table, 'raw', { maxHeight: 420 });
    } catch (error) { tableEl.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; }
  };
  exp.addEventListener('toggle', load);
  actions.onclick = async e => {
    const a = e.target.closest('[data-a]'); if (!a) return;
    if (a.dataset.a === 'preview') {
      if (!preview) { await load(); }
      if (preview) G.csvDownload('kbars-preview.csv', preview.rows.map(row => Object.fromEntries(preview.columns.map((c, i) => [c, row[i]]))), preview.columns.map(c => [c, c]));
    } else {
      a.disabled = true; a.textContent = '產生中…';
      try {
        const out = await api('/api/trades/raw-csv', { method: 'POST', body: { ...body(), columns: columns() } });
        const link = actions.querySelector('a'); link.href = `/api/trades/raw-csv/${out.token}`; link.hidden = false;
        link.textContent = `下載完整區間 CSV（${out.rows.toLocaleString('en-US')} 列）`;
      } catch (error) { toast(error.message, true); }
      a.disabled = false; a.textContent = '產生完整區間 CSV';
    }
  };
  load();
  return exp;
}

TR.views['走勢與進出場'] = { render };
})();
