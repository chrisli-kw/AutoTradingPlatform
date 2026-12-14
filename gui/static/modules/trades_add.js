// ⑤ 加碼分析：以「加碼」為單位，看哪些加碼條件賺錢、加碼後的 MAE 多深、是否把整筆持倉拖成虧損
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api } = G;

const HELP = {
  conditions: '每個加碼條件（或「第幾次加碼」）一列，彙總由它開出的加碼口數，從加碼到各自出場。跟著左側「全部／獲利／虧損」與欄位條件篩選，依加碼損益由小到大排序（最虧在上）。\n\n'
    + '欄位：加碼次數、口數、勝率%（該次加碼損益 > 0）、加碼損益（加總）；以下皆為「每口」的中位數：\n'
    + '・加碼前浮盈/口：加碼價相對加碼前持倉均價的距離。正 = 在獲利中加碼（順勢加碼），負 = 攤平。\n'
    + '・加碼後MAE/口：加碼到出場前，K 棒低點（空單為高點）相對加碼價最多虧多少。\n'
    + '・加碼後可達MFE/口：同期間以收盤價計相對加碼價最多賺多少。\n'
    + '・回吐/口：可達 MFE 減實際每口獲利。\n'
    + '・由盈轉虧%：沒有這次加碼整筆持倉原本會賺、加了之後整筆虧的比例；由虧轉盈% 相反。\n\n'
    + '解讀：\n・加碼損益為負、由盈轉虧% 高 → 這個加碼條件在扣分，考慮拿掉或加嚴。\n'
    + '・加碼後MAE 很深但最後仍賺 → 可以考慮等回檔再加，或加碼口數減少。\n'
    + '・切到「第幾次加碼」：若越後面的加碼越虧，代表加到後段已接近行情尾端，可考慮限制加碼次數。\n'
    + '・點選某一列，下方列表與特徵比較只看該列。加碼次數少的列只能參考。',
  list: '一筆加碼一列：同一持倉、同一時間、同一加碼條件開的口數合成一筆。點欄位標題可排序，點任一列在下方檢視該筆。\n\n'
    + '「拿掉後持倉淨損益」= 整筆持倉淨損益 − 這次加碼損益，假設其他口數的進出場不變。實際上策略的出場口數常依持倉口數計算，'
    + '拿掉加碼後真正的出場會不同，所以這只是近似值。\n\n'
    + '下方圖表：灰帶為 K 棒高低，線為收盤；▲ 為同持倉的其他進場，◆ 為這次加碼，▼ 為這次加碼口數的出場；'
    + '虛線為加碼價與加碼前持倉均價（滑鼠移到虛線上顯示名稱與價格），垂直虛線為加碼時間。',
  features: '比較「虧損加碼」與「獲利加碼」在加碼決策那根 K 棒（加碼時已知的最後一根）的特徵差異，用來找加碼的過濾條件。\n'
    + '範圍：跟著左側篩選；在上方彙總表點某一列就只看該列。\n\n'
    + '欄位：兩組中位數、獲利加碼組 P10／P90、組間差異（(虧損組中位數 − 獲利組中位數) ÷ 合併標準差，絕對值越大越能區分）、'
    + '虧損組落在獲利組 P10～P90 的比例（越低代表越容易分辨）。依組間差異絕對值排序，最多 15 個。\n\n'
    + '解讀：某個特徵在虧損加碼明顯偏離，就可以假設「該特徵超過某值時不加碼」。這只是線索，要先寫成條件，在完整回測與滾動評估上驗證。',
};

function render(host, ctx) {
  TR.market.replaceChildren();
  host.innerHTML = '<p class="tr-info">計算加碼中…（第一次載入 K 棒約需數秒）</p>';
  const state = { removed: false };
  const group = TR.get('addGroup', '加碼條件');
  const params = { add: TR.get('add', null), unit: TR.get('posUnit', '金額'), group, condition: TR.get('addCond', null) };
  api('/api/trades/adds', { method: 'POST', body: TR.body(params) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    host.replaceChildren();
    if (r.caption_only) { host.append(TR.el(`<p class="tr-cap">${esc(r.caption_only)}</p>`)); return; }
    if (r.info) { host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`)); return; }
    host.append(TR.el(`<p class="tr-cap">${esc(r.caption)}</p>`));
    const controls = TR.el('<div class="tr-exitctl"></div>');
    const unit = TR.el('<div class="tr-range"><span class="tr-label">損益單位</span></div>');
    unit.append(TR.radio(['金額', '點數'], r.unit, v => { TR.set('posUnit', v); TR.refreshView(); }, '損益單位'));
    const by = TR.el('<div class="tr-range"><span class="tr-label">彙總依</span></div>');
    by.append(TR.radio(r.groups, r.group, v => { TR.set('addGroup', v); TR.set('addCond', null); TR.refreshView(); }, '彙總依'));
    controls.append(unit, by);
    host.append(controls);
    const cond = TR.el(`<section class="tr-box"><h3>${esc(r.group)} · 加碼層級${G.ddHelp(HELP.conditions, '加碼彙總說明')}</h3><div></div></section>`);
    const condCol = r.conditions.columns ? r.conditions.columns.indexOf(r.group) : -1;
    // 「第幾次加碼」顯示為「第 n 次」，回傳給後端的是數字
    const keyOf = value => (r.group === '第幾次加碼' ? String(value).replace(/\D/g, '') : String(value));
    const condKeys = condCol < 0 ? [] : r.conditions.rows.map(row => keyOf(row[condCol]));
    const current = r.condition === null || r.condition === undefined ? -1 : condKeys.indexOf(String(r.condition));
    if (current < 0 && TR.get('addCond', null) !== null) TR.set('addCond', null);
    TR.simpleTable(cond.lastElementChild, r.conditions, 'addConditions', { maxHeight: 360, selectable: condCol >= 0,
      selected: current >= 0 ? [current] : [],
      onSelect: picked => { TR.set('addCond', picked.length ? condKeys[picked[0]] : null); TR.refreshView(); } });
    if (condCol >= 0) cond.querySelector('h3').insertAdjacentHTML('beforeend', ' <span class="tr-cap">· 點選一列可限定下方列表與特徵比較（再點一次取消）</span>');
    const scope = current >= 0 ? `（${esc(r.group)} ${esc(r.conditions.rows[current][condCol])}，共 ${G.fmt(r.total)} 筆中的）` : '';
    const list = TR.el(`<section class="tr-box"><h3>加碼列表 · ${scope}${G.fmt(r.count)} 筆${G.ddHelp(HELP.list, '加碼列表說明')}</h3><div></div></section>`);
    const idCol = r.list.columns ? r.list.columns.indexOf('加碼編號') : -1;
    const picked = idCol < 0 ? -1 : r.list.rows.findIndex(row => row[idCol] === r.add);
    if (r.add) list.querySelector('h3').insertAdjacentHTML('beforeend', ` <span class="tr-cap">· 點選列即在下方檢視該筆加碼（目前 #${esc(r.add)}）</span>`);
    TR.simpleTable(list.lastElementChild, r.list, 'addList', { maxHeight: 300, selectable: idCol >= 0, selected: picked >= 0 ? [picked] : [],
      onSelect: rows => { TR.set('add', rows.length ? r.list.rows[rows[0]][idCol] : r.add); TR.refreshView(); } });
    host.append(cond, list);
    const features = TR.details('addFeatures', '加碼當下特徵比較', false);
    lazy(features, () => featureSection(features, params, ctx, state));
    if (!r.add) { host.append(features); return; }
    if (r.add !== TR.get('add', null)) TR.set('add', r.add);
    requestAnimationFrame(() => { const on = list.querySelector('tr.pick.on'), sc = list.querySelector('.tr-scroll');
      if (on && sc) sc.scrollTop = on.offsetTop - sc.clientHeight / 2; });
    const detail = TR.el('<section class="tr-box"></section>');
    const metrics = TR.el('<div class="tr-metrics"></div>');
    metrics.innerHTML = r.metrics.map(m => `<div class="metric" title="${esc(m.help)}"><small>${esc(m.label)}</small><b class="${m.sign === null || m.sign === undefined ? '' : G.cls(m.sign)}"${m.label === '對持倉的影響' ? ' style="font-size:1rem;white-space:nowrap"' : ''}>${esc(m.value)}</b></div>`).join('');
    const chart = TR.el('<div class="tr-svg"></div>');
    detail.append(metrics, chart, TR.el(`<p class="tr-cap">${esc(r.detail_caption)}</p>`));
    host.append(detail, features);
    requestAnimationFrame(() => { if (r.path) priceChart(chart, r.path); else chart.remove(); });
  }).catch(error => { if (ctx.alive()) host.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
  return { remove() { state.removed = true; } };
}

// 展開時才載入 (計算較重)；已展開則立即載入
function lazy(exp, load) {
  let loaded = false;
  const go = () => { if (exp.open && !loaded) { loaded = true; load(); } };
  exp.addEventListener('toggle', go); requestAnimationFrame(go);
}

function featureSection(exp, params, ctx, state) {
  const body = exp.body;
  body.innerHTML = '<p class="tr-info">計算加碼當下特徵中…</p>';
  api('/api/trades/add_features', { method: 'POST', body: TR.body(params) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    body.replaceChildren();
    if (r.caption_only || r.info && !r.title) { body.append(TR.el(`<p class="tr-cap">${esc(r.caption_only || r.info)}</p>`)); return; }
    const counts = Object.entries(r.counts).map(([k, v]) => `${k} ${G.fmt(v)} 筆`).join(' · ');
    body.append(TR.el(`<p class="tr-cap">${esc(r.title)} · ${esc(counts)}${G.ddHelp(HELP.features, '加碼當下特徵比較說明')}</p>`));
    if (r.info) { body.append(TR.el(`<p class="tr-cap">${esc(r.info)}</p>`)); return; }
    const t = document.createElement('div'); body.append(t); TR.simpleTable(t, r.table, 'addFeatures');
  }).catch(error => { if (ctx.alive()) body.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
}

// 加碼前後的價格：K 棒高低 (色帶)、收盤、其他進場、這次加碼與它的出場；加碼價與加碼前均價
//   虛線的文字在滑鼠移到線上時才顯示 (畫在圖上會被收盤線擋住)
function priceChart(el, p) {
  const c = G.colors(), grey = G.alpha(c.muted, .22), IN = '#06b6d4', ADD = '#a855f7', OUT = '#f59e0b';
  const hlines = [{ y: p.add_price, color: ADD, dash: true, label: `加碼價 ${G.fmt(p.add_price, 0)}` }];
  if (p.average !== null) hlines.push({ y: p.average, color: IN, dash: true, label: `加碼前均價 ${G.fmt(p.average, 0)}` });
  TR.xy(el, { height: 300, xFormat: v => TR.when(v).slice(5), yFormat: v => G.fmt(v, 0), tipTitle: x => `<b>${esc(TR.when(x))}</b>`,
    series: [
      { type: 'band', name: 'K 棒高低', x: p.t, y0: p.low, y1: p.high, color: grey, tip: i => p.high[i] === null ? '' : `<br>高低 ${G.fmt(p.low[i], 0)} ～ ${G.fmt(p.high[i], 0)}` },
      { type: 'line', name: '收盤', x: p.t, y: p.close, color: c.accent, tip: i => p.close[i] === null ? '' : `<br><span style="color:${c.accent}">收盤</span> ${G.fmt(p.close[i], 0)}` },
      { type: 'points', name: '其他進場', shape: p.side > 0 ? 'up' : 'down', x: p.entries.t, y: p.entries.y, color: IN, tip: () => '' },
      { type: 'points', name: '這次加碼', shape: 'diamond', x: [p.add_t], y: [p.add_price], color: ADD, tip: () => '' },
      { type: 'points', name: '加碼口數出場', shape: p.side > 0 ? 'down' : 'up', x: p.exits.t, y: p.exits.y, color: OUT, tip: () => '' }],
    vlines: [p.add_t], hlines });
}

TR.views['加碼分析'] = { render };
})();
