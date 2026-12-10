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
    chart: chartSettings(), opened: TR.get('kbarOpen', ['price']) });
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
    host.append(TR.multi('折線指標（各自使用獨立縱軸）', options, chosen, v => { TR.set('indicators', v); TR.refreshView(); }, { clear: '清除全部選取', placeholder: '搜尋數值欄位' }));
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

// 價格與指標面板：可展開／關閉、拖曳排序 (ChartDisclosure + chart_controls 的 reorder)
function panelsBlock(host, r) {
  const labels = { price: r.price_label, ...Object.fromEntries((r.indicators || []).map(f => ['field:' + f, f])) };
  const keys = Object.keys(labels);
  const saved = ((TR.get('kbarOrder', {}) || {})[r.context] || []).filter(k => typeof k === 'string');
  const order = [...saved.filter(k => keys.includes(k)), ...keys.filter(k => !saved.includes(k))];
  const opened = new Set(TR.get('kbarOpen', ['price']));
  const all = keys.every(k => opened.has(k));
  const bulk = TR.el(`<div class="tr-bulk"><button type="button" class="btn small">${all ? '關閉全部' : '展開全部'}</button></div>`);
  bulk.querySelector('button').onclick = () => { const set = new Set(TR.get('kbarOpen', ['price'])); keys.forEach(k => all ? set.delete(k) : set.add(k)); TR.set('kbarOpen', [...set]); TR.refreshView(); };
  host.append(bulk);
  const box = TR.el('<div class="tr-panels"></div>');
  host.append(box);
  const saveOrder = list => { TR.patch('kbarOrder', r.context, [...list, ...saved.filter(k => !list.includes(k))]); TR.refreshView(); };
  const specPanels = [];
  order.forEach((key, i) => {
    const open = opened.has(key);
    const card = TR.el(`<section class="tr-panel" data-k="${esc(key)}">
      <div class="tr-panel-head"><span class="tr-grip" draggable="true" title="拖曳調整順序" aria-hidden="true">⋮⋮</span><h3>${esc(labels[key])}</h3>
        <span class="tr-move"><button type="button" class="icon-btn tr-mini" data-m="-1" title="上移" aria-label="上移 ${esc(labels[key])}"${i === 0 ? ' disabled' : ''}>↑</button><button type="button" class="icon-btn tr-mini" data-m="1" title="下移" aria-label="下移 ${esc(labels[key])}"${i === order.length - 1 ? ' disabled' : ''}>↓</button></span>
        <button type="button" class="btn small tr-toggle">${open ? '⌃ 關閉' : '⌄ 展開'} ${esc(labels[key])}</button></div><div class="tr-panel-body"></div></section>`);
    card.querySelector('.tr-toggle').onclick = () => { const set = new Set(TR.get('kbarOpen', ['price'])); if (open) set.delete(key); else set.add(key); TR.set('kbarOpen', [...set]); TR.refreshView(); };
    card.querySelector('.tr-move').onclick = e => { const m = e.target.closest('[data-m]'); if (!m) return; const list = order.slice(); const j = i + +m.dataset.m; [list[i], list[j]] = [list[j], list[i]]; saveOrder(list); };
    const grip = card.querySelector('.tr-grip');
    grip.addEventListener('dragstart', e => { e.dataTransfer.setData('text/plain', key); card.classList.add('dragging'); });
    grip.addEventListener('dragend', () => card.classList.remove('dragging'));
    card.addEventListener('dragover', e => { e.preventDefault(); card.classList.add('drop'); });
    card.addEventListener('dragleave', () => card.classList.remove('drop'));
    card.addEventListener('drop', e => {
      e.preventDefault(); card.classList.remove('drop');
      const from = e.dataTransfer.getData('text/plain'); if (!from || from === key) return;
      const before = e.clientY < card.getBoundingClientRect().top + card.offsetHeight / 2;
      const list = order.filter(k => k !== from); list.splice(list.indexOf(key) + (before ? 0 : 1), 0, from); saveOrder(list);
    });
    box.append(card);
    if (!open) return;
    const bodyEl = card.querySelector('.tr-panel-body');
    if (!r.chart) { bodyEl.innerHTML = '<p class="tr-cap">選取範圍沒有可繪製的資料。</p>'; return; }
    if (key !== 'price' && !(r.chart.fields || {})[key.slice(6)]) { bodyEl.innerHTML = '<p class="tr-cap">選取範圍沒有可繪製的資料。</p>'; return; }
    const field = key.slice(6), color = TR.IND_COLORS[(r.indicators || []).indexOf(field) % TR.IND_COLORS.length];
    specPanels.push({ key: key === 'price' ? 'price' : 'field', field, color, host: bodyEl });
  });
  if (!specPanels.length || !r.chart) return null;
  const legend = (r.chart.sma || []).length ? `<div class="legend">${r.chart.sma.map(s => `<span><i class="sw" style="--c:${s.color}"></i>${esc(s.label)}</span>`).join('')}</div>` : '';
  const kp = TR.kpanels(box, { chart: r.chart, panels: specPanels, trades: r.trades || [], padding: r.padding, compress: r.compress });
  const priceCard = box.querySelector('[data-k="price"] .tr-panel-body');
  if (legend && priceCard && priceCard.childElementCount) priceCard.insertAdjacentHTML('beforeend', legend);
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
