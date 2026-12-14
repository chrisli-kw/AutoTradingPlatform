// ③ 回測結果分析 (Streamlit 版「交易與 KBar 分析」)：左側交易明細與篩選，右側三種檢視
//   走勢與進出場 (trades_kbar.js)、特徵關聯 (trades_feature.js)、持倉拆解 (trades_position.js)、出場分析 (trades_exit.js)、加碼分析 (trades_add.js)；共用元件在 trades_lib.js
const tradesBoot = () => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api, toast } = G;
const VIEWS = ['走勢與進出場', '特徵關聯', '持倉拆解', '出場分析', '加碼分析'];
const MODE_LABEL = { short: '短線', long: '長線' };
const $ = id => document.getElementById(id);
const S = TR.state = { visible: false, mode: null, snapshot: null, rec: null, flt: null, trial: null, drill: null,
  results: null, timer: 0, seq: 0, viewSeq: 0, trialSel: {}, sel: {}, selTimers: {}, view: null };

// ------------------------------------------------------------ 版面
const root = $('pg-trades');
root.innerHTML = `
  <section class="card tr-recbar" aria-label="回測績效與回測紀錄">
    <div class="metrics" id="trMetrics"></div>
    <select id="trHistory" aria-label="回測紀錄" hidden></select>
    <div class="pop tr-recpop" id="trRecPop" role="dialog" aria-label="回測紀錄列表" hidden>
      <b id="trRecTitle">回測紀錄</b><div class="tr-reclist" id="trRecList"></div>
    </div>
    <span class="note" id="trRecNote"></span>
  </section>
  <div class="tr-titlebar"><div class="tr-market" id="trMarket"></div></div>
  <div class="tr-split" id="trSplit">
    <section class="card tr-pane tr-left" id="trLeft" aria-label="回測交易明細"></section>
    <div class="tr-gutter" id="trGutter" role="separator" aria-orientation="vertical" aria-label="中間分隔線（可拖曳或使用方向鍵，雙擊重設）" tabindex="0"></div>
    <section class="card tr-pane tr-right" aria-label="交易分析">
      <div class="tr-viewbar"><div class="tabs" id="trViews" role="tablist" aria-label="交易分析檢視"></div></div>
      <div id="trView" class="tr-view"></div>
    </section>
  </div>`;

// 左右寬度 (split_layout.resizable_panels：預設 39%：61%，左欄至少 240px、右欄至少 300px；
//   拖曳或方向鍵調整 (每次 12px)，雙擊或 Home 重設；寬度記在偏好)
const split = $('trSplit');
const SPLIT_DEFAULT = .39, MIN_LEFT = 240, MIN_RIGHT = 300, GUTTER = 14;
const usable = () => Math.max(1, split.getBoundingClientRect().width - GUTTER);
const clampSplit = ratio => { const w = usable(); return w < MIN_LEFT + MIN_RIGHT ? ratio : Math.max(MIN_LEFT / w, Math.min(1 - MIN_RIGHT / w, ratio)); };
const applySplit = ratio => { ratio = Number.isFinite(ratio) ? ratio : SPLIT_DEFAULT; split.style.setProperty('--tr-split', String(ratio)); $('trGutter').setAttribute('aria-valuenow', String(Math.round(ratio * 100))); return ratio; };
const saveSplit = () => TR.set('split', +split.style.getPropertyValue('--tr-split'));
applySplit(TR.get('split', SPLIT_DEFAULT));
(() => {
  const gutter = $('trGutter');
  gutter.setAttribute('aria-valuemin', '0'); gutter.setAttribute('aria-valuemax', '100');
  gutter.title = '中間分隔線（可拖曳或使用方向鍵，雙擊重設）';
  let drag = null;
  gutter.addEventListener('pointerdown', e => {
    if (e.button !== 0) return; e.preventDefault();
    drag = { x: e.clientX, left: $('trLeft').getBoundingClientRect().width };
    gutter.setPointerCapture(e.pointerId); split.classList.add('dragging');
  });
  gutter.addEventListener('pointermove', e => { if (drag) applySplit(clampSplit((drag.left + e.clientX - drag.x) / usable())); });
  const end = () => { if (!drag) return; drag = null; split.classList.remove('dragging'); saveSplit(); window.dispatchEvent(new Event('resize')); };
  gutter.addEventListener('pointerup', end); gutter.addEventListener('pointercancel', end);
  const reset = () => { applySplit(clampSplit(SPLIT_DEFAULT)); saveSplit(); };
  gutter.addEventListener('dblclick', reset);
  gutter.addEventListener('keydown', e => {
    if (e.key === 'Home') { e.preventDefault(); reset(); return; }
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    applySplit(clampSplit(+split.style.getPropertyValue('--tr-split') + (e.key === 'ArrowRight' ? 12 : -12) / usable())); saveSplit();
  });
})();

// ------------------------------------------------------------ 共用狀態
TR.recKey = () => S.rec ? (S.rec.trial ? 'trial:' + S.rec.created_at : `${S.rec.mode}|${S.rec.created_at}`) : '';
TR.filterKey = () => S.rec?.trial ? 'filterTrial' : 'filter';
TR.profitKey = () => S.rec?.trial ? 'profitTrial' : 'profit';
TR.model = () => TR.get(TR.filterKey(), { rows: [], match: 'AND' }) || { rows: [], match: 'AND' };
TR.profit = () => TR.get(TR.profitKey(), '全部');
// 勾選的交易存在 Streamlit 版相同的偏好設定 'trade-selection:…' ({rows:[交易編號]})，① 欄位研究也讀這份；
// 策略驗證試驗只留在這次瀏覽 (與 Streamlit 版相同，不保存)
TR.selection = () => {
  if (!S.rec) return [];
  if (S.rec.trial) return S.trialSel[TR.recKey()] || [];
  return S.sel[TR.recKey()] || [];
};
TR.setSelection = ids => {
  if (!S.rec) return;
  const key = TR.recKey();
  if (S.rec.trial) { S.trialSel[key] = ids; return; }
  const same = JSON.stringify(S.sel[key] || []) === JSON.stringify(ids);
  S.sel[key] = ids;
  if (same) return;
  const body = { mode: S.rec.mode, created_at: S.rec.created_at, ids };
  clearTimeout(S.selTimers[key]);
  S.selTimers[key] = setTimeout(() => api('/api/trades/selection', { method: 'POST', body })
    .catch(error => toast(`交易勾選仍保留於本次瀏覽，但本機保存失敗：${error.message}`, true)), 300);
};
// 勾選的交易只算目前篩選結果內的 (Streamlit 版以篩選後的表格列號記選取)
TR.selected = () => { const ids = new Set(S.flt?.ids || []); return TR.selection().filter(v => ids.has(v)).sort((a, b) => a - b); };
TR.body = (extra = {}) => ({ mode: S.mode, trial: S.trial, profit: TR.profit(), model: TR.model(), ids: TR.selected(),
  scales: TR.get('scales', {}), products: TR.get('products', {}), ...extra });
TR.openPanel = key => { const open = new Set(TR.get('kbarOpen', ['price'])); open.add(key); TR.set('kbarOpen', [...open]); };
TR.setView = view => { TR.set('view', view); renderViews(); renderView(); };
TR.refreshView = () => renderView();
TR.market = $('trMarket');

// ------------------------------------------------------------ 回測紀錄列 (全站共用的紀錄選取與績效)
// 長短線開關放在「回測交易明細」的「全部」左邊；左欄每次重畫都把同一個開關放回去 (沒有交易時放在標題列)
const modeSwitch = document.createElement('div'); modeSwitch.innerHTML = '<label class="switch mode-switch" id="trMode" title="切換 short／long 回測紀錄。關閉為短線，開啟為長線。"><input type="checkbox" id="trModeLong" role="switch" aria-label="長線模式（關閉為短線）"><span aria-hidden="true"></span>長線</label>';
const modeInput = modeSwitch.querySelector('input');
// trades_lib.js 可能還沒載入，不用 TR.el；取出 label 本身
const modeLabel = modeSwitch.firstElementChild;
const modeRange = document.createElement('span'); modeRange.className = 'note ws-range';
modeLabel.after(modeRange);
modeInput.onchange = async () => {
  const mode = modeInput.checked ? 'long' : 'short'; if (mode === S.mode) return;
  S.mode = mode; S.trial = null;
  try { await api('/api/bt/mode', { method: 'PUT', body: { mode: S.mode } }); } catch (error) { toast(error.message, true); }
  G.refreshResults(); loadAll();
};
$('trHistory').onchange = async () => {
  S.trial = null;
  try { await api('/api/bt/select', { method: 'POST', body: { mode: S.mode, id: $('trHistory').value } }); } catch (error) { toast(error.message, true); }
  G.refreshResults(); loadAll();
};
// 回測紀錄列表 (點「回測總損益」開關；驗證試驗期間不能切換紀錄)
function recPop(open) {
  const pop = $('trRecPop');
  if (open && $('trHistory').disabled) { if (S.rec?.trial) toast('目前顯示策略驗證試驗；請先回到策略驗證', true); return; }
  pop.hidden = !open;
  $('trMetrics').querySelector('[data-rec]')?.setAttribute('aria-expanded', String(open));
  if (open) pop.querySelector('.tr-recitem.on')?.scrollIntoView({ block: 'nearest' });
}
$('trMetrics').addEventListener('click', e => { if (e.target.closest('[data-rec]')) recPop($('trRecPop').hidden); });
$('trMetrics').addEventListener('keydown', e => {
  if ((e.key === 'Enter' || e.key === ' ') && e.target.closest('[data-rec]')) { e.preventDefault(); recPop($('trRecPop').hidden); }
});
$('trRecList').addEventListener('click', e => {
  const item = e.target.closest('.tr-recitem');
  if (!item) return;
  recPop(false);
  const select = $('trHistory');
  if (select.value !== item.dataset.id) { select.value = item.dataset.id; select.dispatchEvent(new Event('change')); }
});
document.addEventListener('click', e => {
  if (!$('trRecPop').hidden && !e.target.closest('#trRecPop,#trMetrics [data-rec]')) recPop(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('trRecPop').hidden) { recPop(false); $('trMetrics').querySelector('[data-rec]')?.focus(); }
});
function renderResults() {
  const r = S.results || { history: { cards: [] }, summary: { items: [] } };
  modeInput.checked = S.mode === 'long';
  G.showDataRange?.(modeRange, S.mode);
  const cards = r.history?.cards || [];
  $('trHistory').innerHTML = cards.length ? cards.map(c => `<option value="${esc(c.id)}"${c.id === r.history.current ? ' selected' : ''}>${c.benchmark ? '★ ' : ''}${c.marked ? '◆ ' : ''}${esc(c.title)} · ${esc(c.time)} · ${esc(c.profit)}${c.holdout ? ' · 🔒保留期' : ''}</option>`).join('') : '<option value="">尚無回測紀錄</option>';
  $('trHistory').disabled = !cards.length || !!S.rec?.trial;
  $('trRecNote').textContent = S.rec?.trial ? '目前顯示策略驗證試驗；回到策略驗證或切換紀錄即可恢復' : '';
  $('trRecNote').hidden = !S.rec?.trial;
  $('trRecTitle').textContent = `回測紀錄 · ${S.mode || ''}`;
  $('trRecList').innerHTML = cards.length ? cards.map(c => `<button type="button" class="tr-recitem${c.id === r.history.current ? ' on' : ''}" data-id="${esc(c.id)}" aria-pressed="${c.id === r.history.current}"><b>${c.benchmark ? '★ ' : ''}${c.marked ? '◆ ' : ''}${esc(c.title)}</b><span>${esc(c.time)}</span><span class="num">${esc(c.profit)}</span>${c.holdout ? '<span>🔒保留期</span>' : ''}</button>`).join('') : '<p class="empty">尚無回測紀錄</p>';
  const items = r.summary?.items || [];
  $('trMetrics').innerHTML = items.length ? items.map(item => {
    const value = item.record_high ? 'gold' : item.change > 0 ? 'inc' : item.change < 0 ? 'dec' : '';
    const delta = item.key === 'TotalProfit' && item.record_high ? 'gold' : item.delta_change > 0 ? 'inc' : item.delta_change < 0 ? 'dec' : 'mut';
    // 回測總損益：點一下展開回測紀錄列表
    const open = item.key === 'TotalProfit' ? ` data-rec tabindex="0" role="button" aria-haspopup="dialog" aria-expanded="${!$('trRecPop').hidden}"` : '';
    return `<div class="metric" data-key="${esc(item.key)}"${open} title="${esc(item.help)}${open ? '\n點一下展開回測紀錄' : ''}"><small><span class="lbl">${esc(item.label)}</span>${['EquityMDD', 'DrawdownEpisodes'].includes(item.key) ? '<i class="dd-q" aria-hidden="true">?</i>' : ''}</small><b class="${value}">${esc(item.value)}</b><span class="${delta}">${esc(item.delta)}</span></div>`;
  }).join('') : '';
  $('trMetrics').hidden = !items.length;
  if (!items.length) recPop(false);
}

// ------------------------------------------------------------ 讀取
async function loadState() {
  const state = await api('/api/bt/state');
  const changed = state.mode !== S.mode || state.snapshot !== S.snapshot;
  S.mode = state.mode; S.snapshot = state.snapshot;
  return changed;
}
async function loadAll() {
  const seq = ++S.seq;
  try {
    if (!S.mode) await loadState();
    const [results, rec] = await Promise.all([
      api(`/api/bt/results?mode=${S.mode}`).catch(() => null),
      api('/api/trades/record', { method: 'POST', body: { mode: S.mode, trial: S.trial } })]);
    if (seq !== S.seq) return;
    S.results = results; S.rec = rec.none ? null : rec; S.recNone = rec.none ? rec.message : '';
    if (S.rec && !S.rec.trial) S.sel[TR.recKey()] = (rec.selection || []).filter(v => Number.isInteger(v));
    if (S.rec && S.rec.trial_missing) { S.trial = null; toast('這次驗證結果已不存在（實驗已重新執行或換了配置），改顯示目前的回測紀錄。', true); }
    if (S.drill && S.rec && !S.rec.trial) applyDrill();
    renderResults();
    await loadFilter(seq);
  } catch (error) {
    if (seq === S.seq) { $('trLeft').innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; $('trLeft').prepend(modeLabel, modeRange); $('trView').innerHTML = ''; }
  }
}
// 統計／交易抽屜帶來的條件 (_statistics_drill)：取代交易篩選、清除勾選、交易篩選設為「全部」
function applyDrill() {
  const drill = S.drill; S.drill = null;
  TR.set('filter', { match: 'AND', rows: (drill.conditions || []).map((c, i) => ({ id: `drill${Date.now().toString(16)}${i}`, ...c })) });
  TR.set('profit', '全部');
  TR.setSelection([]);
  if (VIEWS.includes(drill.view)) TR.set('view', drill.view);
  if (drill.scope) TR.set('feat', { ...(TR.get('feat', {}) || {}), scope: drill.scope });
}
async function loadFilter(seq = ++S.seq) {
  if (!S.rec) { S.flt = null; renderLeft(); renderView(); return; }
  try {
    const flt = await api('/api/trades/filter', { method: 'POST', body: { mode: S.mode, trial: S.trial, profit: TR.profit(), model: TR.model() } });
    if (seq !== S.seq) return;
    S.flt = flt;
    // 後端整理過的條件 (補上預設欄位、運算子) 寫回記憶
    if (flt.rows && !flt.warning) TR.set(TR.filterKey(), { match: flt.match, rows: flt.rows.map(r => { const o = { id: r.id, field: r.field, op: r.op, value: r.value, upper: r.upper }; if (r.choice !== undefined) o.choice = r.choice; return o; }) });
    if (!S.rec.trial) $('navTrades').textContent = `${(flt.ids || []).length.toLocaleString('en-US')} 筆交易`;
  } catch (error) { toast(error.message, true); }
  renderLeft(); renderView();
}

// ------------------------------------------------------------ 左側：回測交易明細
function renderLeft() {
  const left = $('trLeft');
  left.replaceChildren();
  if (!S.rec) { left.append(TR.el('<div class="head"><h2>回測交易明細</h2></div>')); left.lastChild.append(modeLabel, modeRange); left.append(TR.el(`<p class="tr-info">${esc(S.recNone || '讀取中…')}</p>`)); return; }
  const rec = S.rec;
  if (rec.trial) {
    const row = TR.el(`<div class="tr-trial"><span>策略驗證 · ${esc(rec.trial_label || S.trial?.label || '')}</span><button type="button" class="btn small">← 回到策略驗證</button></div>`);
    row.querySelector('button').onclick = () => { S.trial = null; G.go('workspace:validation', { returnFromTrial: true }); };
    left.append(row);
  }
  if (!rec.history_available) left.append(TR.el('<p class="tr-warn">此舊紀錄只保存 Summary，沒有交易與 KBar，無法還原該次圖表。之後的新回測會保存完整分析資料。</p>'));
  left.append(TR.el(`<div class="head"><h2 title="點交易列會單選該筆。用左側核取方塊可複選，右圖會疊加各筆進出場。「顯示全部 K 線／清除選取」會恢復完整走勢。">回測交易明細</h2></div>`));
  const origin = TR.get('origin', null);
  if (!rec.trial && origin && origin.run === rec.created_at && origin.mode === rec.mode) {
    const text = [origin.period || '', String(origin.reason || '').replace(/\n/g, ' ')].filter(Boolean).join(' · ');
    const period = origin.section === 'period';
    const row = TR.el(`<div class="tr-origin"><span>${esc(text)}</span><button type="button" class="btn small">${period ? '← 回到年度／月份統計' : '← 回到來源條件'}</button></div>`);
    row.querySelector('button').onclick = () => G.go('workspace:statistics', { returnFrom: 'trades', section: origin.section || 'reason', origin });
    left.append(row);
  }
  if (!rec.rows.length) { left.querySelector('.head').append(modeLabel, modeRange); left.append(TR.el('<p class="tr-info">本次沒有交易，仍可瀏覽 KBar 與技術指標。</p>')); return; }
  const actions = TR.el('<div class="tr-actions"></div>');
  actions.append(modeLabel, modeRange);
  actions.append(TR.radio(['全部', '獲利', '虧損'], TR.profit(), v => { TR.set(TR.profitKey(), v); loadFilter(); }, '交易篩選'));
  const clear = TR.el('<button type="button" class="btn small">顯示全部 K 線／清除選取</button>');
  clear.onclick = () => { TR.setSelection([]); TR.openPanel('price'); renderLeft(); renderView(); };
  actions.append(clear);
  left.append(actions);
  const flt = S.flt;
  if (!flt) { left.append(TR.el('<p class="tr-info">讀取中…</p>')); return; }
  left.append(TR.filterBuilder({ result: flt, key: TR.filterKey(), chips: true,
    onChange: model => { TR.set(TR.filterKey(), model); loadFilter(); } }));
  // 篩選後的表格 (第一欄 交易編號)
  const columns = rec.columns, idCol = 0;
  const byId = new Map(rec.rows.map(r => [r[idCol], r]));
  const ids = flt.ids || [];
  const filteredRows = ids.map(id => byId.get(id)).filter(Boolean);
  const fieldsExp = TR.details('tradeFields', '交易欄位', false);
  const display = (TR.get('fields', null) || ['open_Time', 'close_Time', 'profit']).filter(c => columns.includes(c));
  fieldsExp.body.append(TR.multi('明細欄位', columns, display, v => { TR.set('fields', v); renderLeft(); }));
  left.append(fieldsExp);
  const shown = display.map(c => columns.indexOf(c));
  const selected = new Set(TR.selected());
  const tableHost = document.createElement('div');
  left.append(tableHost);
  TR.table(tableHost, { key: 'trades', columns: display, rows: filteredRows.map(r => shown.map(i => r[i])), selectable: true, multiple: true,
    selected: new Set(filteredRows.map((r, i) => selected.has(r[idCol]) ? i : -1).filter(i => i >= 0)), maxHeight: 720,
    onSelect: rows => {
      const next = rows.map(i => filteredRows[i][idCol]);
      if (next.length && !TR.selection().length) TR.openPanel('price');
      TR.setSelection(next); renderCaption(); renderView();
    } });
  const foot = TR.el('<div class="tr-foot"><button type="button" class="btn small">下載交易 CSV</button><p class="tr-cap" id="trSelCaption"></p></div>');
  foot.querySelector('button').onclick = () => G.csvDownload('backtest-records.csv', filteredRows.map(r => Object.fromEntries(columns.map((c, i) => [c, r[i]]))), columns.map(c => [c, c]));
  left.append(foot);
  renderCaption();
}
function renderCaption() {
  const el = $('trSelCaption'); if (!el) return;
  const ids = TR.selected();
  el.textContent = ids.length ? `已選取 ${ids.length} 筆交易：${ids.join(', ')}` : '';
}

// ------------------------------------------------------------ 右側：交易分析檢視
function renderViews() {
  const view = VIEWS.includes(TR.get('view')) ? TR.get('view') : VIEWS[0];
  $('trViews').innerHTML = VIEWS.map(v => `<button type="button" role="tab" class="tab" data-v="${esc(v)}" aria-selected="${v === view}">${esc(v)}</button>`).join('');
  return view;
}
$('trViews').onclick = e => { const b = e.target.closest('[data-v]'); if (b) TR.setView(b.dataset.v); };
let current = null;
function renderView() {
  const view = renderViews();
  if (current?.remove) try { current.remove(); } catch (_) {}
  current = null;
  G.hideTip();
  const host = $('trView');
  if (!S.rec) { host.innerHTML = ''; TR.market.innerHTML = ''; return; }
  if (!S.flt) { host.innerHTML = '<p class="tr-info">讀取中…</p>'; return; }
  const module = TR.views[view];
  if (!module) { host.innerHTML = '<p class="tr-info">載入中…</p>'; return; }
  const seq = ++S.viewSeq;
  current = module.render(host, { seq, alive: () => seq === S.viewSeq && S.visible }) || null;
}

// ------------------------------------------------------------ 頁面註冊、跨頁導覽、輪詢
async function poll() {
  clearTimeout(S.timer);
  if (!S.visible) return;
  try { if (await loadState()) loadAll(); } catch (_) {}
  S.timer = setTimeout(poll, 3000);
}
function show(payload) {
  S.visible = true;
  TR.resetBlocks();
  applySplit(TR.get('split', SPLIT_DEFAULT));   // 偏好在網站啟動後才讀進來：每次顯示時套用記住的寬度
  if (payload?.trial) { S.trial = payload.trial; S.drill = null; }
  if (payload?.conditions) {
    S.trial = null; S.drill = payload;
    if (payload.origin) TR.set('origin', payload.origin);
  }
  loadState().catch(() => {}).finally(() => { loadAll(); clearTimeout(S.timer); S.timer = setTimeout(poll, 3000); });
}
function hide() { S.visible = false; clearTimeout(S.timer); G.hideTip(); }
G.onResults(() => { if (S.visible) { S.mode = G.mode; loadAll(); } });
G.onTheme(() => { if (S.visible) renderView(); });
function register() {
  G.registerPage('trades', { el: root, show, hide });
  // 側邊選單的「N 筆交易」(_nav_status_trades)：一進網站就算好
  if (G.page !== 'trades') (async () => {
    try {
      await loadState();
      const rec = await api('/api/trades/record', { method: 'POST', body: { mode: S.mode } });
      if (rec.none || S.rec) return;
      S.rec = rec;
      const flt = await api('/api/trades/filter', { method: 'POST', body: { mode: S.mode, profit: TR.profit(), model: TR.model() } });
      if (!S.visible) $('navTrades').textContent = `${(flt.ids || []).length.toLocaleString('en-US')} 筆交易`;
      if (!S.visible) S.rec = null;
    } catch (_) {}
  })();
}
register();
};
// trades_lib.js 等檔案在這個檔案之後載入：等全部載入後再建立頁面
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', tradesBoot); else tradesBoot();
