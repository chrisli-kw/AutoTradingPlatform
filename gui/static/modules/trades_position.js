// ③ 持倉拆解
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api } = G;

const HELP = {
  dist: '每個點是一筆持倉，縱軸都是最後的淨損益；紅點獲利、綠點虧損，空心圈是目前檢視的持倉。點一下圓點就在下方檢視該筆。\n'
    + '預設畫全部持倉；在上方「進場條件 · 持倉層級」表點某個條件，就只畫該條件（再點一次取消）。\n\n'
    + '虛線的名稱與數值在滑鼠移到虛線上時顯示。\n・MAE 分布：橫軸是持倉期間最大逆向幅度（MAE 取正值）。垂直虛線是「獲利持倉中 90% 的 MAE 都在此以內」的位置：'
    + '超過這條線之後還能獲利的持倉很少，是停損的參考位置；線右側若大多是綠點，代表扛單很少翻正。\n'
    + '・MFE 分布：橫軸是可達 MFE（收盤計價曾有的最大帳面獲利）。斜虛線是「淨損益 = 可達 MFE」的零回吐線，'
    + '點到斜線的垂直距離（淡色線段）就是「回吐」：越貼近斜線，出場越接近高點；遠在斜線下方，代表曾經大賺卻吐回。'
    + '右下方（MFE 大、淨損益低甚至虧損）的點越多，越需要移動停利或更早的出場條件。\n\n'
    + '・到 MFE 的時間：持倉期間的最大帳面獲利（K 棒高點計價）出現在持倉期間的哪個位置（0% = 一進場就是高點、100% = 出場前才到）。'
    + '集中在前段代表高點多半很早出現，之後一路回吐，適合加時間停利或移動停利；集中在後段代表出場前仍在創高，出場條件可能太早。\n\n'
    + '解讀：先看 MFE 圖的回吐是否集中在某些條件，再用 MAE 圖找停損距離；實際調整前請到「出場分析」看是出太早還是太晚。',
  conditions: '每個進場條件一列，彙總以該條件「開頭」的持倉；不是每筆進場紀錄。\n'
    + '・歸類只看每筆持倉第一筆建倉的進場原因，之後的加碼算在同一列的「加碼損益」，只用來加碼的條件不會單獨成列。\n'
    + '・跟著左側「全部／獲利／虧損」與欄位條件篩選：持倉內有任一筆交易符合即納入。依淨損益由小到大排序（最虧在上）。\n\n'
    + '欄位：持倉數、勝率%（淨損益 > 0 的比例）、淨損益（加總）、MFE中位數（收盤計價曾有的最大帳面獲利）、MAE中位數（K 棒低點計價的最深帳面虧損）、'
    + '回吐中位數（可達 MFE − 淨損益）、出場效率中位數（1 = 賣在期間最高點）、曾獲利卻虧損%、加碼損益與成本（加總）。\n\n'
    + '解讀：\n・回吐大、出場效率低 → 進場沒問題，出場太慢。\n・曾獲利卻虧損% 高 → 停利／出場條件該更早。\n'
    + '・MAE 深但最後獲利 → 靠扛單或加碼撐過，實盤要確認資金撐得住。\n・加碼損益為負 → 加碼反而拖累。\n・持倉數很少的列只能參考。',
  list: '一筆持倉一列（空手 → 建倉 → 加碼 → 分批出場 → 空手），點欄位標題可排序，點任一列在下方檢視該筆。\n\n'
    + '下方分析：\n・指標卡：淨損益、可達 MFE、MAE、回吐、進出場效率。\n'
    + '・損益路徑圖：灰帶為 K 棒高低點計價範圍，線為收盤計價損益，標記為進場／加碼與出場；看是「先大賺再吐回」還是「一進場就被套」。\n'
    + '・瀑布圖：淨損益拆成基礎倉、加碼、成本，看虧損主要來自哪一塊。\n\n'
    + '解讀：先在上表找出有問題的條件，再在這裡依淨損益或回吐排序，挑最差的幾筆點開，判斷問題出在進場、出場還是加碼。',
  peers: '比較「本筆進場當下的特徵」與同進場條件的其他持倉。\n'
    + '・比較對象：同條件的全部持倉（不受左側篩選影響），依淨損益（金額）分成獲利組與虧損組；同條件少於 10 筆不比較，任一組少於 5 筆的特徵略過。\n'
    + '・特徵取第一筆建倉時決策那根 K 棒的值（進場時已知的資訊）；策略有宣告特徵時只用宣告的。\n\n'
    + '欄位：本筆、獲利組中位數／P10／P90、虧損組中位數、本筆在獲利組百分位（接近 0 或 100 = 少見）、'
    + '組間差異（(獲利組中位數 − 虧損組中位數) ÷ 標準差，絕對值越大越能區分賺賠）、偏離獲利組（本筆在 P10～P90 之外）。'
    + '依組間差異絕對值排序，偏離者優先，最多 10 個。\n\n'
    + '解讀：排在前面且偏離獲利組的特徵，是「這筆為何虧」的線索。這只是假設：特徵多、樣本少時極端值常是巧合；'
    + '要變成條件前，先用欄位條件篩選在全部交易與滾動評估上驗證，不要只為排除這一筆而加條件。',
};

function render(host, ctx) {
  TR.market.replaceChildren();
  host.innerHTML = '<p class="tr-info">計算持倉中…（第一次載入 K 棒約需數秒）</p>';
  const state = { removed: false };
  api('/api/trades/positions', { method: 'POST', body: TR.body({ position: TR.get('position', null), unit: TR.get('posUnit', '金額') }) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    host.replaceChildren();
    if (r.caption_only) { host.append(TR.el(`<p class="tr-cap">${esc(r.caption_only)}</p>`)); return; }
    if (r.info) { host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`)); return; }
    host.append(TR.el(`<p class="tr-cap">${esc(r.caption)}</p>`));
    const unit = TR.el('<div class="tr-range"><span class="tr-label">損益單位</span></div>');
    unit.append(TR.radio(['金額', '點數'], r.unit || '金額', v => { TR.set('posUnit', v); TR.refreshView(); }, '損益單位'));
    host.append(unit);
    const cond = TR.el(`<section class="tr-box"><h3>進場條件 · 持倉層級${G.ddHelp(HELP.conditions, '進場條件 · 持倉層級說明')}</h3><p class="tr-cap">「回吐」是可達 MFE 減實際淨損益；「曾獲利卻虧損」是持倉期間收盤計價曾為正、最後卻虧損出場的比例。</p><div></div></section>`);
    const condCol = r.conditions.columns ? r.conditions.columns.indexOf('進場條件') : -1;
    const condNames = condCol < 0 ? [] : r.conditions.rows.map(row => row[condCol]);
    let condition = condNames.includes(TR.get('posCond', null)) ? TR.get('posCond', null) : null;
    const dist = TR.el(`<section class="tr-box"><h3>MAE／MFE 分布 <span class="tr-cap" data-scope></span>${G.ddHelp(HELP.dist, 'MAE／MFE 分布說明')}</h3>
      <div class="tr-range"><span class="tr-label">顯示範圍</span></div><div class="tr-dist"><div class="tr-svg"></div><div class="tr-svg"></div></div><p class="tr-cap" data-stats></p>
      <h4 class="tr-sub">到 MFE 的時間（佔持倉期間 %）</h4><div class="tr-svg" data-timing></div><p class="tr-cap" data-timing-stats></p></section>`);
    dist.querySelector('.tr-range').append(TR.radio(['全部', '中間 96%'], TR.get('posDistRange', '全部'), v => { TR.set('posDistRange', v); drawDist(); }, '顯示範圍'));
    const drawDist = () => drawDistribution(dist, r, condition, id => { TR.set('position', id); TR.refreshView(); });
    TR.simpleTable(cond.lastElementChild, r.conditions, 'posConditions', { maxHeight: 360, selectable: condCol >= 0,
      selected: condition === null ? [] : [condNames.indexOf(condition)],
      onSelect: picked => { condition = picked.length ? condNames[picked[0]] : null; TR.set('posCond', condition); drawDist(); } });
    if (condCol >= 0) cond.querySelector('h3').insertAdjacentHTML('beforeend', ' <span class="tr-cap">· 點選條件只畫該條件的 MAE／MFE 分布</span>');
    const list = TR.el(`<section class="tr-box"><h3>持倉列表 · ${G.fmt(r.count)} 筆${G.ddHelp(HELP.list, '持倉列表說明')}</h3><div></div></section>`);
    const idCol = r.list.columns ? r.list.columns.indexOf('持倉') : -1;
    const current = idCol < 0 ? -1 : r.list.rows.findIndex(row => row[idCol] === r.position);
    if (r.position) list.querySelector('h3').insertAdjacentHTML('beforeend', ` <span class="tr-cap">· 點選列即在下方檢視該筆持倉（目前 #${esc(r.position)}）</span>`);
    TR.simpleTable(list.lastElementChild, r.list, 'posList', { maxHeight: 260, selectable: idCol >= 0, selected: current >= 0 ? [current] : [],
      onSelect: picked => { const id = picked.length ? r.list.rows[picked[0]][idCol] : r.position; TR.set('position', id); TR.refreshView(); } });
    host.append(cond, dist, list);
    if (r.scatter) requestAnimationFrame(drawDist); else dist.remove();
    if (!r.position) return;
    if (r.position !== TR.get('position', null)) TR.set('position', r.position);
    requestAnimationFrame(() => { const on = list.querySelector('tr.pick.on'), sc = list.querySelector('.tr-scroll');
      if (on && sc) sc.scrollTop = on.offsetTop - sc.clientHeight / 2; });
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
    exp.querySelector('summary').innerHTML = esc(peers.title) + G.ddHelp(HELP.peers, '同條件持倉比較說明');
    exp.querySelector('summary .dd-help').onclick = e => e.preventDefault();
    exp.body.append(TR.el('<p class="tr-cap">列出本筆進場時的特徵落在同條件獲利組的哪裡，並依獲利組與虧損組的差異排序。這只是假設的線索：特徵多、同條件筆數少時，極端值常是巧合。要把它變成條件前，請在全部交易與滾動評估上驗證，不要只為了排除這一筆而加條件。</p>'));
    if (peers.info) exp.body.append(TR.el(`<p class="tr-cap">${esc(peers.info)}</p>`));
    else { const t = document.createElement('div'); exp.body.append(t); TR.simpleTable(t, peers.table, 'posPeers'); }
    detail.append(exp);
  }).catch(error => { if (ctx.alive()) host.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
  return { remove() { state.removed = true; } };
}

// MAE／MFE 分布：兩張散點圖 (縱軸淨損益)，可依進場條件篩選
function drawDistribution(box, r, condition, onPick) {
  const s = r.scatter;
  const idx = s.id.map((_, i) => i).filter(i => condition === null || s.cond[i] === condition);
  box.querySelector('[data-scope]').textContent = condition === null ? `· 全部進場條件（${G.fmt(idx.length)} 筆）` : `· 進場條件 ${condition}（${G.fmt(idx.length)} 筆）`;
  const pick = key => idx.map(i => s[key][i]);
  const net = pick('net'), ids = pick('id'), gb = pick('giveback'), mfe = pick('mfe');
  const adverse = pick('mae').map(v => v === null ? null : Math.max(0, -v));
  const quantile = (arr, q) => { const a = arr.filter(v => v !== null).sort((x, y) => x - y); if (!a.length) return null; const k = (a.length - 1) * q, lo = Math.floor(k); return a[lo] + (a[Math.ceil(k)] - a[lo]) * (k - lo); };
  const winAdverse = adverse.filter((v, i) => net[i] > 0), p90 = quantile(winAdverse, .9);
  const unit = r.unit === '點數' ? '點' : '元';
  const tip = i => `<b>持倉 #${ids[i]}</b>${condition === null ? ` · ${esc(s.cond[idx[i]])}` : ''}<br>淨損益 ${G.fmt(net[i], 0)}<br>MAE ${G.fmt(-adverse[i], 0)}<br>可達 MFE ${G.fmt(mfe[i], 0)}<br>回吐 ${G.fmt(gb[i], 0)}`;
  const [maeEl, mfeEl] = box.querySelectorAll('.tr-svg');
  const trim = TR.get('posDistRange', '全部') !== '全部' ? quantile : null;
  scatter(maeEl, { x: adverse, y: net, ids, selected: r.position, tip, onPick, trim, xLabel: `MAE（最大逆向幅度，${unit}）`, yLabel: `淨損益（${unit}）`,
    vline: p90 === null ? null : { x: p90, label: `獲利持倉 90% 的 MAE ≤ ${G.fmt(p90, 0)}` } });
  scatter(mfeEl, { x: mfe, y: net, ids, selected: r.position, tip, onPick, trim, diag: true, xLabel: `可達 MFE（${unit}）`, yLabel: `淨損益（${unit}）` });
  timing(box.querySelector('[data-timing]'), idx.map(i => s.held[i] > 0 && s.to_mfe[i] !== null ? Math.min(100, Math.max(0, 100 * s.to_mfe[i] / s.held[i])) : null), net);
  const minutes = pick('to_mfe'), ratio = idx.map(i => s.held[i] > 0 && s.to_mfe[i] !== null ? 100 * s.to_mfe[i] / s.held[i] : null);
  box.querySelector('[data-timing-stats]').textContent = idx.length ? `到 MFE 中位數 ${G.fmt(quantile(minutes, .5), 0)} 分鐘 · 佔持倉期間中位數 ${G.fmt(quantile(ratio, .5), 0)}% · `
    + `獲利持倉 ${G.fmt(quantile(ratio.filter((_, k) => net[k] > 0), .5), 0)}% · 虧損持倉 ${G.fmt(quantile(ratio.filter((_, k) => net[k] <= 0), .5), 0)}%` : '';
  const wins = net.filter(v => v > 0).length, turned = idx.filter((_, k) => mfe[k] > 0 && net[k] < 0).length;
  box.querySelector('[data-stats]').textContent = idx.length ? `單位：${unit} · 勝率 ${G.fmt(100 * wins / idx.length, 1)}% · MAE 中位數 ${G.fmt(quantile(adverse, .5), 0)} · 獲利持倉 MAE P90 ${p90 === null ? '—' : G.fmt(p90, 0)} · `
    + `可達 MFE 中位數 ${G.fmt(quantile(mfe, .5), 0)} · 回吐中位數 ${G.fmt(quantile(gb, .5), 0)} · 回吐 P90 ${G.fmt(quantile(gb, .9), 0)} · 曾獲利卻虧損 ${G.fmt(turned)} 筆${trim ? ' · 範圍外的點以空心圓貼齊邊界' : ''}` : '';
}

// 到 MFE 時間的直方圖：10 個區間，獲利 (紅) 與虧損 (綠) 疊加
function timing(el, ratio, net) {
  const c = G.colors(), width = Math.max(280, el.clientWidth || 600), height = 200, pad = { l: 48, r: 10, t: 10, b: 30 };
  const win = new Array(10).fill(0), loss = new Array(10).fill(0);
  ratio.forEach((v, i) => { if (v === null) return; const k = Math.min(9, Math.floor(v / 10)); (net[i] > 0 ? win : loss)[k]++; });
  const top = Math.max(1, ...win.map((v, k) => v + loss[k])), W = width - pad.l - pad.r, H = height - pad.t - pad.b, step = W / 10;
  const Y = v => pad.t + H - v / top * H;
  let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="到 MFE 時間分布">`;
  for (const v of G.niceTicks(0, top, 4)) svg += `<line x1="${pad.l}" x2="${width - pad.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${esc(G.fmt(v, 0))}</text>`;
  for (let k = 0; k < 10; k++) {
    const x = pad.l + step * k + 2, w = step - 4, lossH = loss[k] / top * H, winH = win[k] / top * H;
    svg += `<g class="bar" data-k="${k}"><rect class="hit" x="${pad.l + step * k}" y="${pad.t}" width="${step}" height="${H}"/>`
      + `<rect x="${x}" y="${Y(loss[k])}" width="${w}" height="${lossH}" fill="${c.down}" fill-opacity=".8"/>`
      + `<rect x="${x}" y="${Y(loss[k] + win[k])}" width="${w}" height="${winH}" fill="${c.up}" fill-opacity=".8"/></g>`
      + `<text x="${pad.l + step * (k + .5)}" y="${height - 10}" text-anchor="middle" class="tick">${k * 10}～${k * 10 + 10}%</text>`;
  }
  el.innerHTML = svg + '</svg>';
  el.querySelectorAll('g.bar').forEach(node => { const k = +node.dataset.k;
    const html = `<b>到 MFE 在持倉期間 ${k * 10}～${k * 10 + 10}%</b><br>獲利 ${win[k]} 筆<br>虧損 ${loss[k]} 筆`;
    node.addEventListener('mouseenter', e => G.showTip(html, e)); node.addEventListener('mousemove', G.moveTip); node.addEventListener('mouseleave', G.hideTip); });
}

// 散點圖：紅點獲利、綠點虧損；diag 畫零回吐線與每點到線的回吐線段；滑鼠找最近的點顯示提示，點一下選取
function scatter(el, { x, y, ids, selected, tip, onPick, xLabel, yLabel, diag = false, vline = null, trim = null, height = 320 }) {
  const draw = () => {
    const c = G.colors(), width = Math.max(260, el.clientWidth || 400), pad = { l: 64, r: 14, t: 12, b: 44 };
    const pts = x.map((v, i) => [v, y[i], i]).filter(p => p[0] !== null && p[1] !== null);
    if (!pts.length) { el.innerHTML = '<p class="empty">沒有可繪製的資料。</p>'; return; }
    // trim：用 2%～98% 分位數決定範圍，範圍外的點貼齊邊界
    const xv = pts.map(p => p[0]), yv = pts.map(p => p[1]);
    let xmin = Math.min(0, trim ? trim(xv, .02) : Math.min(...xv)), xmax = trim ? trim(xv, .98) : Math.max(...xv);
    let ymin = Math.min(0, trim ? trim(yv, .02) : Math.min(...yv)), ymax = Math.max(0, trim ? trim(yv, .98) : Math.max(...yv));
    if (xmin === xmax) xmax = xmin + 1; if (ymin === ymax) ymax = ymin + 1;
    const xp = (xmax - xmin) * .04, yp = (ymax - ymin) * .06; xmin -= xp; xmax += xp; ymin -= yp; ymax += yp;
    const W = width - pad.l - pad.r, H = height - pad.t - pad.b;
    const clampX = v => Math.min(xmax, Math.max(xmin, v)), clampY = v => Math.min(ymax, Math.max(ymin, v));
    const X = v => pad.l + (clampX(v) - xmin) / (xmax - xmin) * W, Y = v => pad.t + (ymax - clampY(v)) / (ymax - ymin) * H;
    const outside = p => p[0] < xmin || p[0] > xmax || p[1] < ymin || p[1] > ymax;
    let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="${esc(xLabel)}">`;
    const refs = [];
    for (const v of G.niceTicks(ymin, ymax, 5)) svg += `<line x1="${pad.l}" x2="${width - pad.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${esc(G.fmt(v, 0))}</text>`;
    for (const v of G.niceTicks(xmin, xmax, Math.max(3, Math.floor(W / 90)))) if (v >= xmin && v <= xmax) svg += `<text x="${X(v)}" y="${height - pad.b + 16}" text-anchor="middle" class="tick">${esc(G.fmt(v, 0))}</text>`;
    svg += `<text x="${pad.l + W / 2}" y="${height - 6}" text-anchor="middle" class="tick">${esc(xLabel)}</text><text transform="translate(12 ${pad.t + H / 2}) rotate(-90)" text-anchor="middle" class="tick">${esc(yLabel)}</text>`;
    svg += `<line x1="${pad.l}" x2="${width - pad.r}" y1="${Y(0)}" y2="${Y(0)}" stroke="${c.muted}"/><line x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${pad.t + H}" class="axis"/>`;
    svg += `<clipPath id="${el._clip || (el._clip = 'sc' + Math.random().toString(36).slice(2))}"><rect x="${pad.l}" y="${pad.t}" width="${W}" height="${H}"/></clipPath><g clip-path="url(#${el._clip})">`;
    if (diag) {
      const lo = Math.max(xmin, ymin), hi = Math.min(xmax, ymax);
      for (const p of pts) { const [px, py] = p; if (px > py && !outside(p)) svg += `<line x1="${X(px)}" x2="${X(px)}" y1="${Y(py)}" y2="${Y(px)}" stroke="${py > 0 ? c.up : c.down}" stroke-opacity=".16"/>`; }
      svg += `<line data-ref="diag" x1="${X(lo)}" x2="${X(hi)}" y1="${Y(lo)}" y2="${Y(hi)}" stroke="${c.muted}" stroke-dasharray="5 4"/>`;
      refs.push({ key: 'diag', label: '零回吐線（淨損益 = 可達 MFE）', dist: (mx, my) => {
        const ax = X(lo), ay = Y(lo), bx = X(hi), by = Y(hi), dx = bx - ax, dy = by - ay, t = Math.max(0, Math.min(1, ((mx - ax) * dx + (my - ay) * dy) / (dx * dx + dy * dy || 1)));
        return Math.hypot(mx - ax - t * dx, my - ay - t * dy); } });
    }
    // 參考線的文字不畫在圖上 (會被點擋住)：滑鼠移到線附近才加粗並在提示中顯示
    if (vline && vline.x >= xmin && vline.x <= xmax) {
      svg += `<line data-ref="vline" x1="${X(vline.x)}" x2="${X(vline.x)}" y1="${pad.t}" y2="${pad.t + H}" stroke="${c.muted}" stroke-dasharray="5 4"/>`;
      refs.push({ key: 'vline', label: vline.label, dist: mx => Math.abs(mx - X(vline.x)) });
    }
    for (const p of pts) { const [px, py] = p, color = py > 0 ? c.up : c.down;
      svg += outside(p) ? `<circle cx="${X(px)}" cy="${Y(py)}" r="3" fill="none" stroke="${color}"/>` : `<circle cx="${X(px)}" cy="${Y(py)}" r="3" fill="${color}" fill-opacity=".7"/>`; }
    const sel = pts.find(p => ids[p[2]] === selected);
    if (sel) svg += `<circle cx="${X(sel[0])}" cy="${Y(sel[1])}" r="7" fill="none" stroke="${c.accent}" stroke-width="2"/>`;
    svg += `</g><circle class="tr-hover" r="6" fill="none" stroke="${c.text || c.muted}" stroke-width="1.5" visibility="hidden"/><rect class="hit" x="${pad.l}" y="${pad.t}" width="${W}" height="${H}" fill="transparent" style="cursor:pointer"/></svg>`;
    el.innerHTML = svg;
    const hit = el.querySelector('.hit'), ring = el.querySelector('.tr-hover');
    const at = e => { const box = hit.getBoundingClientRect(), sx = W / box.width; return [pad.l + (e.clientX - box.left) * sx, pad.t + (e.clientY - box.top) * sx, sx]; };
    const nearest = e => {
      const [mx, my, sx] = at(e);
      let best = null, dist = 144 * sx * sx;
      for (const p of pts) { const d = (X(p[0]) - mx) ** 2 + (Y(p[1]) - my) ** 2; if (d < dist) { dist = d; best = p; } }
      return best;
    };
    const mark = on => { for (const r of refs) el.querySelector(`line[data-ref="${r.key}"]`)?.setAttribute('stroke-width', on.includes(r) ? 2.5 : 1); };
    hit.addEventListener('mousemove', e => {
      const p = nearest(e), [mx, my] = at(e), on = refs.filter(r => r.dist(mx, my) <= 6);
      mark(on);
      const head = on.map(r => `<b>${esc(r.label)}</b>`).join('<br>');
      if (!p) { ring.setAttribute('visibility', 'hidden'); if (head) G.showTip(head, e); else G.hideTip(); return; }
      ring.setAttribute('cx', X(p[0])); ring.setAttribute('cy', Y(p[1])); ring.setAttribute('visibility', 'visible'); G.showTip((head ? head + '<br>' : '') + tip(p[2]), e); });
    hit.addEventListener('mouseleave', () => { ring.setAttribute('visibility', 'hidden'); mark([]); G.hideTip(); });
    hit.addEventListener('click', e => { const p = nearest(e); if (p) { G.hideTip(); onPick(ids[p[2]]); } });
  };
  draw();
  if (!el._observer) {
    el._observer = new ResizeObserver(() => { if (!el.isConnected) { el._observer.disconnect(); return; } if (Math.abs((el._w || 0) - el.clientWidth) > 4) { el._w = el.clientWidth; el._draw(); } });
    el._observer.observe(el);
  }
  el._draw = draw; el._w = el.clientWidth;
}

// 持倉損益路徑：K 棒高低區間 (色帶)、收盤計價損益、進出場點、可達 MFE／MAE 虛線 (文字在滑鼠移到虛線上時顯示)
function pathChart(el, p) {
  const c = G.colors(), grey = G.alpha(c.muted, .22);
  const marks = p.marks.map((m, k) => ({ type: 'points', name: m.label, shape: k === 0 ? 'up' : 'down', x: m.t, y: m.y, color: k === 0 ? '#06b6d4' : '#f59e0b',
    tip: i => `<br><span style="color:${k === 0 ? '#06b6d4' : '#f59e0b'}">${esc(m.label)}</span> ${esc(m.text[i] || '')}` }));
  const markTip = x => { let h = ''; for (const m of p.marks) m.t.forEach((t, i) => { if (t === x) h += `<br>${esc(m.label)} ${esc(m.text[i] || '')}`; }); return h; };
  TR.xy(el, { height: 280, xFormat: v => TR.when(v).slice(5), yFormat: v => G.fmt(v, 0), tipTitle: x => `<b>${esc(TR.when(x))}</b>`,
    series: [{ type: 'band', name: 'K 棒高低區間', x: p.t, y0: p.worst, y1: p.best, color: grey, tip: i => p.best[i] === null ? '' : `<br>K 棒高低區間 ${G.fmt(p.worst[i], 0)} ～ ${G.fmt(p.best[i], 0)}` },
      { type: 'line', name: `持倉損益（收盤計價${p.unit === '點數' ? '，點' : ''}）`, x: p.t, y: p.close, color: c.accent, tip: i => p.close[i] === null ? '' : `<br><span style="color:${c.accent}">損益</span> ${G.fmt(p.close[i], 0)}${markTip(p.t[i])}` },
      ...marks.map(m => ({ ...m, tip: () => '' }))],
    hlines: [{ y: 0, color: c.muted }, { y: p.mfe, color: c.up, dash: true, label: `可達 MFE ${G.fmt(p.mfe, 0)}` }, { y: p.mae, color: c.down, dash: true, label: `MAE ${G.fmt(p.mae, 0)}`, below: true }] });
}

TR.views['持倉拆解'] = { render };
})();
