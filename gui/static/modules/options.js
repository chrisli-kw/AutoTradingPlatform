// 市場資訊 › 選擇權：期交所每日 Delta 值 + 各履約價未平倉量 (流動性資訊) + DB 的 P/C Ratio
//   Delta 一天公布兩次，所以 Delta 版本與未平倉／P/C 日期分開選；選未平倉／P/C 日期時，Delta 跳到該天最新一版
//   表格 | 買權未平倉 | 買權 Delta | 履約價 | 賣權 Delta | 賣權未平倉 |，旁邊兩張左右對稱長條圖 (中間為履約價)
//   下方：P/C Ratio 折線 + 每日買賣權未平倉長條 (買權在 0 以上、賣權在 0 以下)；同履約價各到期的買賣權 Delta 折線
const optionsBoot = () => {
'use strict';
const G = window.GUI;
if (!G) return;
const { esc, api, toast } = G;
const $ = id => document.getElementById(id);
const fmt = (v, d = 0) => Number.isFinite(+v) && v !== null ? Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—';
const md = s => String(s || '').slice(5, 10).replace('-', '/');
const kfmt = v => Math.abs(v) >= 1e6 ? fmt(v / 1e6, 1) + 'M' : Math.abs(v) >= 1e3 ? fmt(v / 1e3, 0) + 'K' : fmt(v);

// 買權／賣權配色 (深色、淺色各一組，已驗證一般與色盲視覺都分得開)；每張圖各自選，預設各用不同組；長條與線條 70% 不透明
const PALS = [
  { name: '藍／橘', dark: ['#5b9cf5', '#f08a3c'], light: ['#2563c9', '#b0520f'] },
  { name: '青／金', dark: ['#2ec4c4', '#e8b04a'], light: ['#0b7d86', '#b06c00'] },
  { name: '靛／琥珀', dark: ['#8088f7', '#e3b23c'], light: ['#4b52d1', '#9c7000'] },
  { name: '天藍／珊瑚', dark: ['#4fb3e8', '#f07b6b'], light: ['#1b7fb8', '#c4483a'] },
  { name: '藍綠／紫', dark: ['#3fbf9f', '#b07cf0'], light: ['#16866b', '#7b4fd0'] },
];
const OPA = .7;
const DEF = { delta: '', oi: '', exp: '', span: 6, strike: null, days: 60, pal: { delta: 0, oi: 1, pcr: 2, term: 3 } };
const st = { ...DEF, pal: { ...DEF.pal } };
const palIndex = k => ((st.pal?.[k] ?? DEF.pal[k]) % PALS.length + PALS.length) % PALS.length;
const palOf = k => PALS[palIndex(k)][document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'];
const palBtn = k => `<button type="button" class="op-pal" data-pal="${k}" aria-label="切換配色"><i></i><i></i></button>`;
let prefsLoaded = false, saveTimer = 0, visible = false, data = null, loading = '', pcr = [];
let dates = { delta: [], oi: [] };
const save = () => { if (!prefsLoaded) return; clearTimeout(saveTimer); saveTimer = setTimeout(() => G.setUi('options', st), 400); };

const root = $('pg-options');
root.innerHTML = `
  <section class="card" aria-label="篩選">
    <div class="head">
      <h2>臺指選擇權每日 Delta 與未平倉量</h2>
      <span class="note">Delta／未平倉圖：滾輪或上下拖曳捲動履約價，Ctrl+滾輪 (觸控板雙指) 縮放，雙擊回到價平；點「最大未平倉」卡片可跳到該履約價；圖表右上角的色塊可切換配色</span>
    </div>
    <div class="op-filter">
      <label class="op-field">到期日<select id="opExp" aria-label="到期日"></select></label>
      <label class="op-field">圖表範圍 (價平 ±%)<span class="op-range"><input type="range" id="opSpan" min="1" max="30"><output id="opSpanOut"></output></span></label>
      <div class="op-sum" id="opSum"></div>
    </div>
  </section>
  <div class="op-grid">
    <div class="op-left"><div class="op-leftin">
      <section class="card op-tablecard" aria-label="Delta 與未平倉量表">
        <div class="op-table" id="opTable"></div>
      </section>
      <section class="card op-termcard" aria-label="同履約價各到期 Delta" data-pal-card="term">
        <div class="head"><h2>同履約價各到期 Delta</h2><select id="opStrike" class="op-mini" aria-label="履約價"></select>
          <span class="legend push"><span><i class="op-sw call"></i>買權</span><span><i class="op-sw put"></i>賣權</span></span>${palBtn('term')}</div>
        <div class="note op-termnote" id="opTermNote"></div>
        <div class="op-chart2" id="opTermChart"></div>
      </section>
    </div></div>
    <section class="card" aria-label="Delta 長條圖" data-pal-card="delta">
      <div class="head"><h2>Delta</h2><select id="opDelta" class="op-mini" aria-label="Delta 版本" title="Delta 版本 (一天公布兩次：盤前、收盤後)"></select><span class="push"></span>${palBtn('delta')}</div>
      <div class="op-chart op-pan" id="opDeltaChart"></div>
    </section>
    <section class="card" aria-label="未平倉量長條圖" data-pal-card="oi">
      <div class="head"><h2>未平倉量</h2><span class="note">單位：口</span><select id="opOi" class="op-mini" aria-label="未平倉與 P/C Ratio 日期" title="未平倉／P/C Ratio 日期 (選了之後 Delta 跳到該天最新一版)"></select><span class="push"></span>${palBtn('oi')}</div>
      <div class="op-chart op-pan" id="opOiChart"></div>
    </section>
  </div>
  <div class="op-grid2">
    <section class="card" aria-label="P/C Ratio 與每日未平倉量" data-pal-card="pcr">
      <div class="head"><h2>P/C Ratio 與每日未平倉量</h2><span class="note" title="點一下切換日期；Ctrl+滾輪 (觸控板雙指) 縮放、左右拖曳平移、雙擊回到最新">左軸 口、右軸 P/C · 點選切換日期 · Ctrl+滾輪縮放</span>
        <span class="legend push"><span><i class="op-sw call"></i>買權未平倉</span><span><i class="op-sw put"></i>賣權未平倉</span><span><i class="op-sw line"></i>P/C Ratio</span></span>
        <select id="opDays" class="op-mini" aria-label="期間"><option value="20">20 天</option><option value="60">60 天</option><option value="120">120 天</option><option value="250">250 天</option><option value="0">全部</option></select>${palBtn('pcr')}</div>
      <div class="op-chart2 op-panx" id="opPcrChart"></div>
    </section>
  </div>`;

const latestDeltaOf = date => dates.delta.find(v => v.date === date)?.version || '';
function fillDates() {
  const dv = dates.delta, od = dates.oi;
  $('opDelta').innerHTML = dv.length ? dv.map(v => `<option value="${esc(v.version)}">${esc(v.date)} ${esc(v.time)}</option>`).join('') : '<option value="">尚無資料</option>';
  $('opDelta').value = dv.some(v => v.version === st.delta) ? st.delta : (dv[0]?.version || '');
  $('opDelta').disabled = !dv.length;
  $('opOi').innerHTML = od.length ? od.map(d => `<option value="${esc(d.date)}">${esc(d.date)}${d.oi ? '' : ' (無資料)'}</option>`).join('') : '<option value="">尚無資料</option>';
  $('opOi').value = od.some(d => d.date === st.oi) ? st.oi : (od[0]?.date || '');
  $('opOi').disabled = !od.length;
  const d = dv[0], o = od.find(x => x.oi);
  $('navOptions').textContent = d || o ? `${md(d?.date || o?.date)} · Δ ${d ? d.time : '—'} · 未平倉 ${o ? md(o.date) : '—'}` : '尚無資料';
}
async function loadDates() {
  try { const r = await api('/api/market/options/dates'); dates = { delta: r.delta || [], oi: r.oi || [] }; } catch (_) { dates = { delta: [], oi: [] }; }
  fillDates();
  await loadData();
}
async function loadPcr() {
  try { pcr = (await api('/api/market/pcr/history')).rows || []; } catch (_) { pcr = []; }
  renderPcr();
}
async function loadData() {
  const delta = $('opDelta').value, oi = $('opOi').value, key = delta + '|' + oi;
  if (!delta && !oi) { data = null; render(); return; }
  if (data && data.delta + '|' + data.oi === key && !loadData.force) { render(); return; }
  loadData.force = false;
  loading = key;
  try { const r = await api(`/api/market/options?delta=${encodeURIComponent(delta)}&oi=${encodeURIComponent(oi)}`); if (loading === key) data = r; }
  catch (error) { if (loading === key) { data = null; toast(error.message, true); } }
  render();
}
function fillExp() {
  const exps = data?.expiries || [];
  $('opExp').innerHTML = exps.length ? exps.map(e => `<option value="${esc(e.code)}">${esc(e.code)}${e.expiry ? ` (${md(e.expiry)} 到期)` : ''}</option>`).join('') : '<option value="">—</option>';
  const first = exps.find(e => !e.expiry || e.expiry >= data.date)?.code || exps[0]?.code || '';
  $('opExp').value = exps.some(e => e.code === st.exp) ? st.exp : first;
}
const current = () => (data?.expiries || []).find(e => e.code === $('opExp').value) || null;
// 價平：買權 Δ = 0.5 的履約價 (內插)；沒有 Δ 時用買賣權未平倉合計最大的履約價
function atmOf(e) {
  const rows = e.rows.filter(r => r[2] != null);
  for (let i = 1; i < rows.length; i++) {
    const [k0, , c0] = rows[i - 1], [k1, , c1] = rows[i];
    if ((c0 - .5) * (c1 - .5) <= 0 && c0 !== c1) return k0 + (k1 - k0) * (c0 - .5) / (c0 - c1);
  }
  let best = null;
  for (const r of e.rows) if ((r[1] || 0) + (r[4] || 0) > ((best?.[1] || 0) + (best?.[4] || 0))) best = r;
  return best?.[0] ?? null;
}
const nearest = (rows, x) => rows.reduce((b, r) => Math.abs(r[0] - x) < Math.abs(b[0] - x) ? r : b, rows[0])[0];

function renderSummary(e, atm) {
  if (!data) { $('opSum').innerHTML = ''; return; }
  // 每一格：小標題 + 數值 + 說明 (滑鼠停留顯示完整解釋)
  const tile = (label, value, sub, title, k) => `<div class="op-stat${k != null ? ' go' : ''}"${k != null ? ` data-k="${k}"` : ''} title="${esc(title)}"><small>${label}</small><b>${value}</b>${sub ? `<em>${sub}</em>` : ''}</div>`;
  const parts = [];
  if (e && atm) parts.push(tile('價平', fmt(atm), '買權 Δ = 0.5', '此到期買權 Delta 剛好 0.5 的履約價 (內插)，約等於市場預期的結算價'));
  const day = dates.oi.find(d => d.date === data.oi);
  if (day?.pcr != null) parts.push(tile('全市場 P/C Ratio', fmt(day.pcr, 2), md(day.date), '所有到期的賣權未平倉 ÷ 買權未平倉 × 100 (期交所公布)；> 100 表示賣權較多'));
  if (e && data.oi_published) {
    const maxOf = i => e.rows.reduce((b, r) => (r[i] || 0) > (b?.[i] || 0) ? r : b, null);
    const mc = maxOf(1), mp = maxOf(4);
    parts.push(tile('此到期 P/C', e.call_oi ? fmt(e.put_oi / e.call_oi * 100, 2) : '—', `<span class="op-c">買 ${fmt(e.call_oi)}</span> / <span class="op-p">賣 ${fmt(e.put_oi)}</span> 口`, '只算上方所選到期：賣權未平倉合計 ÷ 買權未平倉合計 × 100'));
    if (mc?.[1]) parts.push(tile('買權最大未平倉', `<span class="op-c">${fmt(mc[0])}</span>`, `${fmt(mc[1])} 口 · 常視為壓力`, '此到期買權未平倉最多的履約價 (賣方多集中在這裡，常被視為上方壓力)；點一下把圖表捲到這個履約價', mc[0]));
    if (mp?.[4]) parts.push(tile('賣權最大未平倉', `<span class="op-p">${fmt(mp[0])}</span>`, `${fmt(mp[4])} 口 · 常視為支撐`, '此到期賣權未平倉最多的履約價 (常被視為下方支撐)；點一下把圖表捲到這個履約價', mp[0]));
  }
  $('opSum').innerHTML = parts.join('');
}
function renderTable(e, atmK) {
  if (!e) { $('opTable').innerHTML = `<p class="op-empty">${dates.delta.length || dates.oi.length ? '所選日期沒有臺指選擇權資料' : '尚無資料：排程每個交易日 08:40／16:45 下載 Delta、17:05 下載未平倉量。'}</p>`; return; }
  const d4 = v => v == null ? '—' : v.toFixed(4);
  const max = Math.max(1, ...e.rows.map(r => Math.max(r[1] || 0, r[4] || 0)));
  const bar = (v, side) => v ? `style="background:linear-gradient(to ${side},color-mix(in srgb,var(--op-${side === 'left' ? 'call' : 'put'}) 22%,transparent) ${Math.round(v / max * 100)}%,transparent 0)"` : '';
  $('opTable').innerHTML = `<table><thead><tr><th>買權未平倉</th><th>買權 Delta</th><th>履約價</th><th>賣權 Delta</th><th>賣權未平倉</th></tr></thead><tbody>${e.rows.map(r =>
    `<tr class="${r[0] === atmK ? 'atm' : ''}${r[0] === st.strike ? ' sel' : ''}" data-k="${r[0]}" title="點一下：下方「同履約價各到期 Delta」改看 ${fmt(r[0])}"><td ${bar(r[1], 'left')}>${r[1] == null ? '—' : fmt(r[1])}</td><td>${d4(r[2])}</td><td>${fmt(r[0])}</td><td>${d4(r[3])}</td><td ${bar(r[4], 'right')}>${r[4] == null ? '—' : fmt(r[4])}</td></tr>`).join('')}</tbody></table>`;
}
function scrollAtm() { const box = $('opTable'), row = box.querySelector('tr.atm'); if (row) box.scrollTop = row.offsetTop - box.clientHeight / 2; }

// 左右對稱長條圖：中間為履約價，左側買權、右側賣權，數值由中間往外增加
function niceMax(v) { if (!(v > 0)) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(f => f * p >= v) * p; }
const emptySvg = (el, W, H, C, text = '沒有資料') => { el.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${C.muted}" font-size="13">${text}</text></svg>`; };
function butterfly(el, rows, { left, right, max, ticks, fmtTick, tip, atm, colors: [call, put] }) {
  const W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return;
  const C = G.colors();
  if (!rows.length) { emptySvg(el, W, H, C); return; }
  const m = { t: 24, b: 26 }, mid = 62, half = (W - mid) / 2 - 24, ih = H - m.t - m.b, n = rows.length, rh = ih / n;
  const cx = W / 2, L = v => cx - mid / 2 - (v / max) * half, R = v => cx + mid / 2 + (v / max) * half, Y = i => m.t + i * rh;
  // 履約價標籤每 every 檔標一次，並對齊價平那一檔 (價平一定有標籤、不會和旁邊重疊)
  const gap = rh > 6 ? Math.min(2, rh * .2) : 0, every = Math.max(1, Math.ceil(13 / rh)), ai = Math.max(0, rows.findIndex(r => r[0] === atm));
  // 最上方直接標示左右兩側：Call | Put
  let g = `<text x="${(L(max) + L(0)) / 2}" y="15" text-anchor="middle" fill="${call}" font-size="13" font-weight="700">Call</text><text x="${(R(0) + R(max)) / 2}" y="15" text-anchor="middle" fill="${put}" font-size="13" font-weight="700">Put</text>`;
  for (const t of ticks) {
    for (const x of t === 0 ? [cx - mid / 2, cx + mid / 2] : [L(t), R(t)]) g += `<line x1="${x}" x2="${x}" y1="${m.t}" y2="${m.t + ih}" stroke="${C.line}"/>`;
    g += `<text x="${L(t)}" y="${H - 8}" text-anchor="middle" fill="${C.muted}" font-size="11">${fmtTick(t)}</text><text x="${R(t)}" y="${H - 8}" text-anchor="middle" fill="${C.muted}" font-size="11">${fmtTick(t)}</text>`;
  }
  rows.forEach((r, i) => {
    const y = Y(i), lv = left(r), rv = right(r), isAtm = r[0] === atm;
    if (isAtm) g += `<rect x="0" y="${y}" width="${W}" height="${rh}" fill="${C.accent}" opacity=".12"/>`;
    // 表格點選的履約價 (左下「同履約價各到期 Delta」正在看的那一檔)：虛線框
    if (r[0] === st.strike) g += `<rect x="1" y="${y}" width="${W - 2}" height="${Math.max(2, rh)}" fill="none" stroke="${C.accent}" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    if (lv) g += `<rect x="${L(lv)}" y="${y + gap / 2}" width="${Math.max(.5, L(0) - L(lv))}" height="${Math.max(.5, rh - gap)}" rx="${Math.min(2, rh / 4)}" fill="${call}" fill-opacity="${OPA}"/>`;
    if (rv) g += `<rect x="${R(0)}" y="${y + gap / 2}" width="${Math.max(.5, R(rv) - R(0))}" height="${Math.max(.5, rh - gap)}" rx="${Math.min(2, rh / 4)}" fill="${put}" fill-opacity="${OPA}"/>`;
    if ((i - ai) % every === 0) g += `<text x="${cx}" y="${y + rh / 2 + 4}" text-anchor="middle" fill="${isAtm ? C.accent : C.ink}" font-size="11" font-weight="${isAtm ? 700 : 400}">${fmt(r[0])}</text>`;
    g += `<rect class="op-hit" data-i="${i}" data-s="c" x="0" y="${y}" width="${cx}" height="${rh}" fill="transparent"/><rect class="op-hit" data-i="${i}" data-s="p" x="${cx}" y="${y}" width="${cx}" height="${rh}" fill="transparent"/>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${g}</svg>`;
  const svg = el.firstChild;
  svg.onmousemove = e => { if (drag) return; const t = e.target.closest('.op-hit'); if (!t) { G.hideTip(); return; } const r = rows[+t.dataset.i]; G.showTip(tip(r, t.dataset.s), e); };
  svg.onmouseleave = () => G.hideTip();
}
// 兩張蝴蝶圖一起捲動：視窗大小 = 中心 ±span%，中心預設為價平；換日期／到期就回到價平
let pan = { key: '', center: null }, drag = null, panFrame = 0;
const panKey = () => [$('opDelta').value, $('opOi').value, $('opExp').value].join('|');
function windowOf(e, atmX) {
  if (pan.key !== panKey()) pan = { key: panKey(), center: null };
  const ks = e.rows.map(r => r[0]), lo = ks[0], hi = ks[ks.length - 1];
  const base = atmX || nearest(e.rows, ks[Math.floor(ks.length / 2)]);
  const center = Math.min(hi, Math.max(lo, pan.center ?? base));
  if (pan.center != null) pan.center = center;
  return { center, half: base * st.span / 100, lo, hi };
}
function panTo(center) {
  const e = current(); if (!e) return;
  pan.key = panKey(); pan.center = center;
  cancelAnimationFrame(panFrame); panFrame = requestAnimationFrame(() => renderCharts(current(), atmOf(current())));
}
function renderCharts(e, atmX) {
  if (!e) { $('opDeltaChart').innerHTML = ''; $('opOiChart').innerHTML = ''; return; }
  const { center, half } = windowOf(e, atmX);
  // 由上而下履約價從低到高 (與左側表格相同)
  const rows = e.rows.filter(r => r[0] >= center - half && r[0] <= center + half);
  const atmK = rows.length && atmX ? nearest(e.rows, atmX) : null;
  butterfly($('opDeltaChart'), rows, {
    colors: palOf('delta'),
    left: r => r[2] ?? 0, right: r => Math.abs(r[3] ?? 0), max: 1, ticks: [0, .25, .5, .75, 1], fmtTick: v => String(v), atm: atmK,
    tip: (r, s) => `<b>${fmt(r[0])} ${s === 'c' ? '買權 (Call)' : '賣權 (Put)'}</b><br>Delta ${s === 'c' ? (r[2] == null ? '—' : r[2].toFixed(4)) : (r[3] == null ? '—' : r[3].toFixed(4))}<br><span class="mut">未平倉 ${fmt(s === 'c' ? r[1] : r[4])} 口</span>`,
  });
  const rawOi = Math.max(0, ...rows.map(r => Math.max(r[1] || 0, r[4] || 0))), maxOi = niceMax(rawOi);
  if (!rawOi) { const el = $('opOiChart'); emptySvg(el, el.clientWidth, el.clientHeight, G.colors(), data?.oi_published ? '這個範圍沒有未平倉資料' : '所選日期尚未下載未平倉量'); return; }
  butterfly($('opOiChart'), rows, {
    colors: palOf('oi'),
    left: r => r[1] || 0, right: r => r[4] || 0, max: maxOi, ticks: [0, maxOi / 2, maxOi], fmtTick: v => fmt(v), atm: atmK,
    tip: (r, s) => `<b>${fmt(r[0])} ${s === 'c' ? '買權 (Call)' : '賣權 (Put)'}</b><br>未平倉 ${fmt(s === 'c' ? r[1] : r[4])} 口<br><span class="mut">Delta ${s === 'c' ? (r[2] == null ? '—' : r[2].toFixed(4)) : (r[3] == null ? '—' : r[3].toFixed(4))}</span>`,
  });
}

// P/C Ratio 折線 (右軸) + 每日買權未平倉 (0 以上)／賣權未平倉 (0 以下) 長條 (左軸)；點一下切換未平倉／P/C 日期
let pcrEnd = 0, pcrGeom = null, pcrDrag = null, pcrDragged = false;
// 期間選單：縮放後的天數不在預設選項裡時，加一個自訂選項
function syncDays() {
  const s = $('opDays'), v = String(st.days);
  s.querySelector('option[data-custom]')?.remove();
  if (![...s.options].some(o => o.value === v)) s.insertAdjacentHTML('beforeend', `<option value="${v}" data-custom>${v} 天</option>`);
  s.value = v;
}
function renderPcr() {
  const el = $('opPcrChart');
  if (!visible || !el) return;
  const W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return;
  const C = G.colors(), [call, put] = palOf('pcr');
  // 可視區間：最後 pcrEnd 天之前的 st.days 天 (Ctrl+滾輪縮放、拖曳平移)
  const total = pcr.length, span = st.days ? Math.min(st.days, total) : total;
  pcrEnd = Math.min(Math.max(0, pcrEnd), Math.max(0, total - span));
  const start = Math.max(0, total - pcrEnd - span), rows = pcr.slice(start, total - pcrEnd);
  syncDays();
  if (!rows.length) { emptySvg(el, W, H, C, 'DB 沒有 P/C Ratio 資料'); return; }
  const m = { l: 52, r: 46, t: 10, b: 24 }, iw = W - m.l - m.r, ih = H - m.t - m.b, n = rows.length, bw = iw / n;
  pcrGeom = { l: m.l, iw, bw, n, start, total };
  const oiMax = niceMax(Math.max(1, ...rows.map(r => Math.max(r[1], r[2]))));
  const ratios = rows.map(r => r[3]).filter(v => v != null);
  let lo = Math.min(...ratios), hi = Math.max(...ratios);
  const pad = Math.max(2, (hi - lo) * .1), step = [5, 10, 20, 25, 50, 100].find(s => s * 4 >= hi - lo + 2 * pad) || 100;
  lo = Math.max(0, Math.floor((lo - pad) / step) * step); hi = lo + step * Math.max(4, Math.ceil((hi + pad - lo) / step));
  const X = i => m.l + (i + .5) * bw, Yo = v => m.t + ih / 2 - (v / oiMax) * (ih / 2), Yr = v => m.t + ih - (v - lo) / (hi - lo) * ih;
  const sel = $('opOi').value;
  let g = '';
  for (const v of [-oiMax, -oiMax / 2, 0, oiMax / 2, oiMax]) {
    g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${Yo(v)}" y2="${Yo(v)}" stroke="${C.line}" ${v === 0 ? '' : 'stroke-dasharray="2 4"'}/>`;
    g += `<text x="${m.l - 6}" y="${Yo(v) + 4}" text-anchor="end" fill="${C.muted}" font-size="11">${kfmt(Math.abs(v))}</text>`;
  }
  for (let v = lo; v <= hi + 1e-9; v += step) { g +=`<text x="${m.l + iw + 6}" y="${Yr(v) + 4}" fill="${C.muted}" font-size="11">${fmt(v, 0)}</text>`; }
  const every = Math.max(1, Math.ceil(46 / bw)), bar = Math.max(1, Math.min(18, bw * .62)), rx = Math.min(3, bar / 3);
  rows.forEach((r, i) => {
    const x = X(i);
    if (r[0] === sel) g += `<rect x="${x - bw / 2}" y="${m.t}" width="${bw}" height="${ih}" fill="${C.accent}" opacity=".16"/>`;
    if (r[1]) g += `<rect x="${x - bar / 2}" y="${Yo(r[1])}" width="${bar}" height="${Math.max(.5, Yo(0) - Yo(r[1]) - 1)}" rx="${rx}" fill="${call}" fill-opacity="${OPA}"/>`;
    if (r[2]) g += `<rect x="${x - bar / 2}" y="${Yo(0) + 1}" width="${bar}" height="${Math.max(.5, Yo(-r[2]) - Yo(0) - 1)}" rx="${rx}" fill="${put}" fill-opacity="${OPA}"/>`;
    if ((n - 1 - i) % every === 0) g += `<text x="${x}" y="${H - 6}" text-anchor="middle" fill="${C.muted}" font-size="11">${md(r[0])}</text>`;
  });
  const pts = rows.map((r, i) => r[3] == null ? null : [X(i), Yr(r[3])]);
  let d = '', pen = false;
  for (const p of pts) { if (!p) { pen = false; continue; } d += `${pen ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`; pen = true; }
  g += `<path d="${d}" fill="none" stroke="${C.ink}" stroke-width="2" stroke-linejoin="round"/>`;
  if (bw >= 10) pts.forEach(p => { if (p) g += `<circle cx="${p[0]}" cy="${p[1]}" r="2.5" fill="${C.ink}"/>`; });
  const si = rows.findIndex(r => r[0] === sel);
  if (si >= 0 && pts[si]) g += `<circle cx="${pts[si][0]}" cy="${pts[si][1]}" r="4.5" fill="${C.ink}" stroke="${C.surface}" stroke-width="2"/>`;
  g += `<line class="op-cross" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" stroke="${C.muted}" stroke-dasharray="3 3" visibility="hidden"/>`;
  g += `<rect class="op-hitall" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${g}</svg>`;
  const svg = el.firstChild, cross = svg.querySelector('.op-cross');
  const at = e => { const b = svg.getBoundingClientRect(); return Math.min(n - 1, Math.max(0, Math.floor((e.clientX - b.left - m.l) / bw))); };
  svg.onmousemove = e => {
    if (!e.target.closest('.op-hitall')) { cross.setAttribute('visibility', 'hidden'); G.hideTip(); return; }
    const i = at(e), r = rows[i], x = X(i);
    cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
    const has = dates.oi.find(o => o.date === r[0]);
    G.showTip(`<b>${esc(r[0])}</b><br>P/C Ratio <b>${r[3] == null ? '—' : fmt(r[3], 2)}</b><br><span class="op-c">買權未平倉</span> ${fmt(r[1])} 口<br><span class="op-p">賣權未平倉</span> ${fmt(r[2])} 口${has ? '<br><span class="mut">點一下切換到這一天</span>' : ''}`, e);
  };
  svg.onmouseleave = () => { cross.setAttribute('visibility', 'hidden'); G.hideTip(); };
  svg.onclick = e => { if (pcrDragged || !e.target.closest('.op-hitall')) return; const r = rows[at(e)]; if (dates.oi.some(o => o.date === r[0])) { $('opOi').value = r[0]; $('opOi').onchange(); } };
}

// 同一天 (所選 Delta 版本)、同履約價的買權／賣權 Delta 在各到期的變化
function strikesOf() {
  const set = new Set();
  for (const e of data?.expiries || []) for (const r of e.rows) if (r[2] != null || r[3] != null) set.add(r[0]);
  return [...set].sort((a, b) => a - b);
}
function fillStrike(e, atmX) {
  const ks = strikesOf();
  if (!ks.length) { $('opStrike').innerHTML = '<option value="">—</option>'; return null; }
  let k = ks.includes(st.strike) ? st.strike : null;
  if (k == null) { const base = e && atmX ? nearest(e.rows.filter(r => r[2] != null), atmX) : null; k = base ?? ks[Math.floor(ks.length / 2)]; }
  if (fillStrike.key !== ks.join() ) { $('opStrike').innerHTML = ks.map(v => `<option value="${v}">${fmt(v)}</option>`).join(''); fillStrike.key = ks.join(); }
  $('opStrike').value = String(k);
  return k;
}
function renderTerm(k) {
  const el = $('opTermChart');
  if (!visible || !el) return;
  const W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return;
  const C = G.colors(), [call, put] = palOf('term');
  const pts = [];
  for (const e of data?.expiries || []) {
    const r = e.rows.find(x => x[0] === k);
    if (r && (r[2] != null || r[3] != null)) pts.push({ e, c: r[2], p: r[3] });
  }
  $('opTermNote').textContent = data?.delta ? `Delta ${data.delta} 公布 · ${pts.length} 個到期有 ${fmt(k)}` : '';
  if (!pts.length) { emptySvg(el, W, H, C, data?.delta ? '這個履約價沒有 Delta 資料' : '請先選 Delta 版本'); return; }
  const m = { l: 44, r: 16, t: 12, b: 34 }, iw = W - m.l - m.r, ih = H - m.t - m.b, n = pts.length, bw = iw / n;
  const X = i => m.l + (i + .5) * bw, Y = v => m.t + (1 - v) / 2 * ih;
  const exp = $('opExp').value;
  let g = '';
  for (const v of [-1, -.5, 0, .5, 1]) {
    g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.line}" ${v === 0 ? '' : 'stroke-dasharray="2 4"'}/>`;
    g += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" fill="${C.muted}" font-size="11">${v}</text>`;
  }
  const every = Math.max(1, Math.ceil(40 / bw));
  pts.forEach((p, i) => {
    if (p.e.code === exp) g += `<rect x="${X(i) - bw / 2}" y="${m.t}" width="${bw}" height="${ih}" fill="${C.accent}" opacity=".14"/>`;
    if (i % every === 0) g += `<text x="${X(i)}" y="${H - 18}" text-anchor="middle" fill="${C.muted}" font-size="11">${md(p.e.expiry) || esc(p.e.code.slice(4))}</text><text x="${X(i)}" y="${H - 5}" text-anchor="middle" fill="${C.muted}" font-size="10">${esc(p.e.code.slice(6) || '月')}</text>`;
  });
  for (const [key, color] of [['c', call], ['p', put]]) {
    let d = '', pen = false;
    pts.forEach((p, i) => { const v = p[key]; if (v == null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; });
    g += `<path d="${d}" fill="none" stroke="${color}" stroke-opacity="${OPA}" stroke-width="2" stroke-linejoin="round"/>`;
    pts.forEach((p, i) => { if (p[key] != null) g += `<circle cx="${X(i)}" cy="${Y(p[key])}" r="4" fill="${color}" fill-opacity="${OPA}" stroke="${C.surface}" stroke-width="2"/>`; });
  }
  g += `<line class="op-cross" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" stroke="${C.muted}" stroke-dasharray="3 3" visibility="hidden"/>`;
  g += `<rect class="op-hitall" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${g}</svg>`;
  const svg = el.firstChild, cross = svg.querySelector('.op-cross');
  const at = e => { const b = svg.getBoundingClientRect(); return Math.min(n - 1, Math.max(0, Math.floor((e.clientX - b.left - m.l) / bw))); };
  const base = data?.delta ? new Date(data.delta.slice(0, 10)) : null;
  svg.onmousemove = e => {
    if (!e.target.closest('.op-hitall')) { cross.setAttribute('visibility', 'hidden'); G.hideTip(); return; }
    const i = at(e), p = pts[i], x = X(i);
    cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
    const left = base && p.e.expiry ? Math.round((new Date(p.e.expiry) - base) / 864e5) : null;
    G.showTip(`<b>${fmt(k)} · ${esc(p.e.code)}</b>${p.e.expiry ? `<br><span class="mut">${esc(p.e.expiry)} 到期${left != null ? `，剩 ${left} 天` : ''}</span>` : ''}<br><span class="op-c">買權 Δ</span> ${p.c == null ? '—' : p.c.toFixed(4)}<br><span class="op-p">賣權 Δ</span> ${p.p == null ? '—' : p.p.toFixed(4)}<br><span class="mut">點一下：上方改看這個到期日</span>`, e);
  };
  svg.onmouseleave = () => { cross.setAttribute('visibility', 'hidden'); G.hideTip(); };
  svg.onclick = e => { if (!e.target.closest('.op-hitall')) return; const p = pts[at(e)]; $('opExp').value = p.e.code; $('opExp').onchange(); };
}

function render() {
  if (!visible) return;
  if (data && !(data.expiries || []).some(e => e.code === $('opExp').value)) fillExp();
  if (!data) $('opExp').innerHTML = '<option value="">—</option>';
  $('opSpanOut').textContent = '±' + st.span + '%';
  $('opDays').value = String(st.days);
  const e = current(), atmX = e ? atmOf(e) : null, atmK = e && atmX ? nearest(e.rows, atmX) : null;
  const k = fillStrike(e, atmX);
  renderSummary(e, atmX); renderTable(e, atmK); renderCharts(e, atmX); renderPcr(); renderTerm(k);
  const key = $('opDelta').value + $('opOi').value + $('opExp').value;
  if (render.scroll !== key) { render.scroll = key; requestAnimationFrame(scrollAtm); }
}

$('opOi').onchange = () => {
  const date = $('opOi').value;
  st.oi = date === dates.oi[0]?.date ? '' : date;
  // 未平倉／P/C 選某一天：Delta 跟著跳到該天最新一版 (該天沒有 Delta 就維持原本的版本)
  const v = latestDeltaOf(date);
  if (v) { $('opDelta').value = v; st.delta = v === dates.delta[0]?.version ? '' : v; }
  save(); loadData();
};
$('opDelta').onchange = () => { const v = $('opDelta').value; st.delta = v === dates.delta[0]?.version ? '' : v; save(); loadData(); };
$('opExp').onchange = () => { st.exp = $('opExp').value; save(); render(); };
$('opSpan').addEventListener('input', () => { st.span = +$('opSpan').value; save(); render(); });
$('opDays').onchange = () => { st.days = +$('opDays').value; save(); renderPcr(); };
$('opStrike').onchange = () => { st.strike = +$('opStrike').value; save(); render(); };
$('opTable').addEventListener('click', e => { const tr = e.target.closest('tr[data-k]'); if (!tr) return; st.strike = +tr.dataset.k; save(); render(); });
// 最大未平倉卡片：把蝴蝶圖捲到該履約價，表格也捲過去
$('opSum').addEventListener('click', e => {
  const t = e.target.closest('.op-stat[data-k]'); if (!t) return;
  const k = +t.dataset.k; panTo(k);
  const box = $('opTable'), row = box.querySelector(`tr[data-k="${k}"]`); if (row) box.scrollTop = row.offsetTop - box.clientHeight / 2;
});
// 配色：每張圖右上角的色塊，點一下換下一組 (記住選擇)
function applyPal() {
  for (const card of root.querySelectorAll('[data-pal-card]')) {
    const k = card.dataset.palCard, [c, p] = palOf(k);
    card.style.setProperty('--c', c); card.style.setProperty('--p', p);
    const b = card.querySelector('.op-pal'); if (b) b.title = `配色：${PALS[palIndex(k)].name} (點一下換下一組，共 ${PALS.length} 組)`;
  }
  // 表格與數字卡片的買賣權文字色跟著未平倉圖
  const [c, p] = palOf('oi'); root.style.setProperty('--op-call', c); root.style.setProperty('--op-put', p);
}
root.addEventListener('click', e => {
  const b = e.target.closest('.op-pal'); if (!b) return;
  const k = b.dataset.pal; st.pal = { ...DEF.pal, ...(st.pal || {}), [k]: (palIndex(k) + 1) % PALS.length }; save();
  applyPal(); render();
});
// 蝴蝶圖捲動：滾輪、上下拖曳；雙擊回到價平
for (const id of ['opDeltaChart', 'opOiChart']) {
  const el = $(id);
  const step = () => { const e = current(); return e ? windowOf(e, atmOf(e)) : null; };
  el.addEventListener('wheel', ev => {
    const w = step(); if (!w) return;
    ev.preventDefault(); G.hideTip();
    if (ev.ctrlKey) {
      // Ctrl+滾輪 (觸控板雙指縮放)：縮放顯示的履約價範圍 = 價平 ±%，和上方滑桿同步
      const next = Math.min(30, Math.max(1, st.span + (ev.deltaY > 0 ? 1 : -1) * (st.span >= 10 ? 2 : 1)));
      if (next === st.span) return;
      st.span = next; $('opSpan').value = next; $('opSpanOut').textContent = '±' + next + '%'; save();
      panTo(w.center);
      return;
    }
    panTo(w.center + Math.sign(ev.deltaY) * w.half * .15);
  }, { passive: false });
  el.addEventListener('pointerdown', ev => {
    const w = step(); if (!w || ev.button !== 0) return;
    drag = { y: ev.clientY, center: w.center, perPx: (2 * w.half) / Math.max(1, el.clientHeight - 50), moved: false };
    el.setPointerCapture(ev.pointerId);
  });
  el.addEventListener('pointermove', ev => {
    if (!drag) return;
    const dy = ev.clientY - drag.y; if (Math.abs(dy) > 3) { drag.moved = true; el.classList.add('dragging'); G.hideTip(); }
    if (drag.moved) panTo(drag.center - dy * drag.perPx);
  });
  const end = () => { drag = null; el.classList.remove('dragging'); };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  el.addEventListener('dblclick', () => { pan.center = null; renderCharts(current(), current() ? atmOf(current()) : null); });
}
// P/C Ratio 圖：Ctrl+滾輪 (觸控板雙指縮放) 以游標所在日期為中心縮放天數，左右拖曳平移，雙擊回到最新
{
  const el = $('opPcrChart');
  el.addEventListener('wheel', ev => {
    const g = pcrGeom; if (!ev.ctrlKey || !g || !g.total) return;
    ev.preventDefault(); G.hideTip();
    const f = Math.min(1, Math.max(0, (ev.clientX - el.getBoundingClientRect().left - g.l) / g.iw));
    let n = Math.round(g.n * (ev.deltaY > 0 ? 1.25 : 0.8));
    if (n === g.n) n += ev.deltaY > 0 ? 1 : -1;
    n = Math.min(g.total, Math.max(5, n));
    if (n === g.n) return;
    const anchor = g.start + f * g.n, start = Math.round(anchor - f * n);
    st.days = n >= g.total ? 0 : n; pcrEnd = g.total - Math.max(0, start) - n; save();
    renderPcr();
  }, { passive: false });
  el.addEventListener('pointerdown', ev => {
    if (!pcrGeom || ev.button !== 0) return;
    pcrDrag = { x: ev.clientX, end: pcrEnd, moved: false, id: ev.pointerId }; pcrDragged = false;
  });
  el.addEventListener('pointermove', ev => {
    if (!pcrDrag) return;
    const dx = ev.clientX - pcrDrag.x;
    if (Math.abs(dx) > 3 && !pcrDrag.moved) { pcrDrag.moved = true; el.setPointerCapture(pcrDrag.id); }
    if (pcrDrag.moved) { el.classList.add('dragging'); G.hideTip(); }
    if (pcrDrag.moved) { const next = pcrDrag.end + Math.round(dx / pcrGeom.bw); if (next !== pcrEnd) { pcrEnd = next; renderPcr(); } }
  });
  const end = () => { pcrDragged = !!pcrDrag?.moved; pcrDrag = null; el.classList.remove('dragging'); setTimeout(() => { pcrDragged = false; }, 0); };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  el.addEventListener('dblclick', () => { pcrEnd = 0; renderPcr(); });
}
G.onTheme(() => { applyPal(); render(); });
const ro = new ResizeObserver(() => {
  if (!visible) return;
  if (data) renderCharts(current(), current() ? atmOf(current()) : null);
  renderPcr(); if (data) renderTerm(+$('opStrike').value);
});
for (const id of ['opDeltaChart', 'opOiChart', 'opPcrChart', 'opTermChart']) ro.observe($(id));

function show() {
  if (!prefsLoaded) {
    prefsLoaded = true;
    const saved = G.ui('options', {}) || {};
    // 舊版只有一個 date 設定：當成未平倉／P/C 日期
    if (saved.date && !saved.oi) saved.oi = saved.date;
    delete saved.date;
    Object.assign(st, DEF, saved, { pal: { ...DEF.pal, ...(saved.pal || {}) } });
    $('opSpan').value = st.span;
  }
  applyPal();
  visible = true;
  loadData.force = true;
  loadDates();
  loadPcr();
}
function hide() { visible = false; G.hideTip(); }
G.registerPage('options', { el: root, show, hide });
// 側邊選單的資料日期：一進網站就讀
if (G.page !== 'options') api('/api/market/options/dates').then(r => { dates = { delta: r.delta || [], oi: r.oi || [] }; fillDates(); }).catch(() => {});
};
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', optionsBoot); else optionsBoot();
