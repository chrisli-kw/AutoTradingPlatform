// ③ 持倉拆解
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api } = G;

function render(host, ctx) {
  TR.market.replaceChildren();
  host.innerHTML = '<p class="tr-info">計算持倉中…（第一次載入 K 棒約需數秒）</p>';
  const state = { removed: false };
  api('/api/trades/positions', { method: 'POST', body: TR.body({ position: TR.get('position', null) }) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    host.replaceChildren();
    if (r.caption_only) { host.append(TR.el(`<p class="tr-cap">${esc(r.caption_only)}</p>`)); return; }
    if (r.info) { host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`)); return; }
    host.append(TR.el(`<p class="tr-cap">${esc(r.caption)}</p>`));
    const cond = TR.el('<section class="tr-box"><h3>進場條件 · 持倉層級</h3><p class="tr-cap">「回吐」是可達 MFE 減實際淨損益；「曾獲利卻虧損」是持倉期間收盤計價曾為正、最後卻虧損出場的比例。</p><div></div></section>');
    TR.simpleTable(cond.lastElementChild, r.conditions, 'posConditions', { maxHeight: 360 });
    const list = TR.el(`<section class="tr-box"><h3>持倉列表 · ${G.fmt(r.count)} 筆</h3><div></div></section>`);
    TR.simpleTable(list.lastElementChild, r.list, 'posList', { maxHeight: 260 });
    host.append(cond, list);
    if (!r.choices) return;
    if (r.position !== TR.get('position', null)) TR.set('position', r.position);
    host.append(TR.select('檢視持倉', r.choices.map(c => c.value), r.position, v => { TR.set('position', +v); TR.refreshView(); },
      { format: v => r.choices.find(c => c.value === +v)?.label || v, cls: 'tr-wide' }));
    const detail = TR.el('<section class="tr-box"></section>');
    const metrics = TR.el('<div class="tr-metrics"></div>');
    metrics.innerHTML = r.metrics.map(m => `<div class="metric" title="${esc(m.help)}"><small>${esc(m.label)}</small><b class="${m.sign === null || m.sign === undefined ? '' : G.cls(m.sign)}">${esc(m.value)}</b></div>`).join('');
    detail.append(metrics);
    const charts = TR.el('<div class="tr-poscharts"><div class="tr-svg"></div><div class="tr-svg"></div></div>');
    detail.append(charts);
    detail.append(TR.el(`<p class="tr-cap">${esc(r.detail_caption)}</p>`));
    detail.append(TR.el('<p class="tr-cap">解讀：回吐大、出場效率低，代表出場條件太慢；MAE 深但最後獲利，代表靠加碼或扛單撐過來，實盤要確認資金撐得住；到 MAE 的時間很短，代表進場時機偏早。右側瀑布圖拆出基礎倉、加碼與成本各貢獻多少。</p>'));
    host.append(detail);
    const [pathEl, waterEl] = charts.children;
    requestAnimationFrame(() => {
      if (r.path) pathChart(pathEl, r.path); else pathEl.remove();
      TR.waterfall(waterEl, r.waterfall);
    });
    const peers = r.peers, exp = TR.details('posPeers', peers.title, false);
    exp.querySelector('summary').textContent = peers.title;
    exp.body.append(TR.el('<p class="tr-cap">列出本筆進場時的特徵落在同條件獲利組的哪裡，並依獲利組與虧損組的差異排序。這只是假設的線索：特徵多、同條件筆數少時，極端值常是巧合。要把它變成條件前，請在全部交易與滾動評估上驗證，不要只為了排除這一筆而加條件。</p>'));
    if (peers.info) exp.body.append(TR.el(`<p class="tr-cap">${esc(peers.info)}</p>`));
    else { const t = document.createElement('div'); exp.body.append(t); TR.simpleTable(t, peers.table, 'posPeers'); }
    detail.append(exp);
  }).catch(error => { if (ctx.alive()) host.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
  return { remove() { state.removed = true; } };
}

// 持倉損益路徑：K 棒高低區間 (色帶)、收盤計價損益、進出場點、可達 MFE／MAE 虛線
function pathChart(el, p) {
  const c = G.colors(), grey = G.alpha(c.muted, .22);
  const marks = p.marks.map((m, k) => ({ type: 'points', name: m.label, shape: k === 0 ? 'up' : 'down', x: m.t, y: m.y, color: k === 0 ? '#06b6d4' : '#f59e0b',
    tip: i => `<br><span style="color:${k === 0 ? '#06b6d4' : '#f59e0b'}">${esc(m.label)}</span> ${esc(m.text[i] || '')}` }));
  const markTip = x => { let h = ''; for (const m of p.marks) m.t.forEach((t, i) => { if (t === x) h += `<br>${esc(m.label)} ${esc(m.text[i] || '')}`; }); return h; };
  TR.xy(el, { height: 280, xFormat: v => TR.when(v).slice(5), yFormat: v => G.fmt(v, 0), tipTitle: x => `<b>${esc(TR.when(x))}</b>`,
    series: [{ type: 'band', name: 'K 棒高低區間', x: p.t, y0: p.worst, y1: p.best, color: grey, tip: i => p.best[i] === null ? '' : `<br>K 棒高低區間 ${G.fmt(p.worst[i], 0)} ～ ${G.fmt(p.best[i], 0)}` },
      { type: 'line', name: '持倉損益（收盤計價）', x: p.t, y: p.close, color: c.accent, tip: i => p.close[i] === null ? '' : `<br><span style="color:${c.accent}">損益</span> ${G.fmt(p.close[i], 0)}${markTip(p.t[i])}` },
      ...marks.map(m => ({ ...m, tip: () => '' }))],
    hlines: [{ y: 0, color: c.muted }, { y: p.mfe, color: c.up, dash: true, label: `可達 MFE ${G.fmt(p.mfe, 0)}` }, { y: p.mae, color: c.down, dash: true, label: `MAE ${G.fmt(p.mae, 0)}`, below: true }] });
}

TR.views['持倉拆解'] = { render };
})();
