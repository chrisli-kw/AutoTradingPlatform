// 期權獲利曲線模擬：按「查詢庫存」才登入 API 查詢 (另開程序，查完登出)；期貨、選擇權以 BS 模型 + put-call parity
//   推算到期前每日損益曲線；期交所每日 Delta 值 (排程 08:40／16:45 下載) 可反推各部位 IV，也可手動輸入
const payoffBoot = () => {
'use strict';
const G = window.GUI;
if (!G) return;
const { esc, api, toast } = G;
const $ = id => document.getElementById(id);
const DAY = 86400000, WEEK = '日一二三四五六';
const fmt = (v, d = 0) => Number.isFinite(+v) ? Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—';
const sgn = (v, d = 0) => (v > 0 ? '+' : '') + fmt(v, d);
const cls = v => v > 0 ? 'up' : v < 0 ? 'down' : '';
const parseDay = s => new Date(String(s).slice(0, 10) + 'T00:00:00');
const isoDay = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
const md = d => `${d.getMonth() + 1}/${d.getDate()}`;
const today = () => { const d = new Date(); d.setHours(0, 0, 0, 0); return d; };
const KIND = { fut: ['fut', '期貨'], call: ['call', '買權'], put: ['put', '賣權'], stk: ['stk', '股票'] };
const REFRESH = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.3-5.7M20 4v5h-5"/></svg>';

// ------------------------------------------------------------ 偏好 (所有畫面選擇都記住)
const DEF = { S: 0, spotSrc: 'index', vol: 18, rate: 1.6, divy: 0, span: 8, useDelta: true, deltaDate: '', daily: true,
  tab: 'all', scope: 'all', evalDate: '', day: 0, modelOpen: false,
  ov: {}, manual: {}, combos: {}, split: {} };
// 偏好在網站讀完 /api/bootstrap 後才有：第一次進入這頁時才讀 (loadPrefs)，之前不寫回
const st = { ...DEF };
let saveTimer = 0, prefsLoaded = false;
function loadPrefs() {
  if (prefsLoaded) return;
  prefsLoaded = true;
  Object.assign(st, DEF, G.ui('payoff', {}) || {});
  for (const k of ['ov', 'manual', 'combos', 'split']) if (!st[k] || typeof st[k] !== 'object' || Array.isArray(st[k])) st[k] = {};
  tab = st.tab; scope = st.scope;
  initControls();
}
const save = () => { if (!prefsLoaded) return; clearTimeout(saveTimer); saveTimer = setTimeout(() => G.setUi('payoff', st), 400); };
const acctOf = (bucket, empty) => (st[bucket][G.account] ??= empty);

// ------------------------------------------------------------ 版面
const root = $('pg-payoff');
root.innerHTML = `
  <section class="card" aria-label="模擬參數">
    <div class="head">
      <h2>模擬參數</h2>
      <span class="note">BS 模型缺少的參數手動輸入；個別部位的 Δ、IV 可在庫存表覆寫</span>
      <span class="push note" id="poLast">尚未查詢</span>
      <button type="button" class="btn primary po-query" id="poQuery" title="登入 API 查詢這個帳號的股票、期貨、選擇權庫存 (另開程序，查完即登出；約 10–30 秒)">${REFRESH}查詢庫存</button>
    </div>
    <div class="po-params">
      <label class="po-field po-src">標的價 S (曲線中心與現值)
        <span class="po-src-row"><input type="number" id="poSpot" step="10" aria-label="標的價 S">
          <select id="poSpotSrc" aria-label="標的價來源"></select></span>
        <span class="sub" id="poPcp">查詢庫存後可選加權指數、近月台指期或 put-call parity 推算</span>
      </label>
      <label class="po-field">估價日 (T+0)<input type="date" id="poEval"><span class="sub">預設今天，可改成未來日期</span></label>
      <label class="po-field">波動率 σ (年化 %)<input type="number" id="poVol" step="0.5" min="1"><span class="sub">預設值；部位可個別覆寫</span></label>
      <label class="po-field">無風險利率 r (%)<input type="number" id="poRate" step="0.1"><span class="sub">年化，連續複利</span></label>
      <label class="po-field">股利率 q (%)<input type="number" id="poDivy" step="0.1"><span class="sub">指數現金股利殖利率</span></label>
      <div class="po-field">Delta 資料 (期交所)<select id="poDeltaDate" aria-label="Delta 資料日期"></select>
        <label class="switch po-sw"><input type="checkbox" id="poUseDelta" role="switch"><span aria-hidden="true"></span>由 Δ 反推各部位 IV</label></div>
      <label class="po-field">X 軸範圍 (S ±%)<span class="po-range"><input type="range" id="poSpan" min="3" max="20"><output id="poSpanOut"></output></span><span class="sub">曲線的標的價範圍</span></label>
    </div>
  </section>
  <div class="po-grid">
    <section class="card" aria-label="庫存清單">
      <div class="head">
        <h2>庫存清單</h2>
        <span class="chips" id="poTabs" role="group" aria-label="商品類別"></span>
        <button type="button" class="btn push" id="poAdd" title="加入假設部位 (不在庫存中，只用來模擬)">＋ 假設部位</button>
      </div>
      <div class="po-legs" id="poLegs"></div>
      <p class="note po-foot">進場價：期貨 = 成交價 (視為履約價)；選擇權 = 權利金。勾選的臺指期貨、選擇權才納入曲線；股票只列出、不畫。</p>
    </section>
    <section class="card" aria-label="獲利曲線">
      <div class="head">
        <h2>獲利曲線</h2>
        <span class="chips" id="poScope" role="group" aria-label="要畫的部位" title="選擇要畫的部位：全部庫存、單一組合或未分組"></span>
        <div class="legend push" id="poLegend"></div>
      </div>
      <div class="po-day">
        <span class="mut">模擬日期</span>
        <input type="range" id="poDay" min="0" max="30" aria-label="模擬日期">
        <b id="poDayLabel">—</b>
        <label class="switch"><input type="checkbox" id="poDaily" role="switch"><span aria-hidden="true"></span>每日曲線</label>
      </div>
      <div class="po-chart" id="poChartBox"><svg id="poChart"></svg><div class="po-tip" id="poTip" hidden></div></div>
      <div class="po-stats" id="poStats"></div>
    </section>
  </div>
  <section class="card" aria-label="每日損益推算">
    <div class="head"><h2>每日損益推算</h2><span class="note">列 = 日期 (交易日，到最後一個到期日)；欄 = 標的價相對 S 的變動。紅色獲利、綠色虧損，外框為目前價位。點一列可把模擬日期切到那天。</span></div>
    <div class="po-matrix" id="poMatrix"></div>
  </section>
  <section class="card">
    <details class="po-model" id="poModelBox">
      <summary>模型與假設</summary>
      <ul>
        <li>選擇權：Black-Scholes (含股利率 q)。<code>C = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)</code>，賣權以 put-call parity 求得 <code>P = C − S·e^(−qT) + K·e^(−rT)</code>；T = 距到期日的日曆天 / 365。</li>
        <li>期貨：以理論價 <code>F = S·e^((r−q)T)</code> 計價，到期時收斂到 S。損益 = (F − 成交價) × 口數 × 契約乘數 (大台 200、小台 50、微台 10；臺指選擇權 50)。</li>
        <li>Put-Call Parity 推算標的：用最近到期、最接近價平的買賣權報價 (有委買委賣時取中價)，<code>F̂ = K + e^(rT)·(C − P)</code>，再折回 <code>Ŝ = F̂·e^(−(r−q)T)</code>，可降低用現貨指數時的基差誤差。</li>
        <li>到期日已過的部位：以模擬價位的內含價值結算 (假設到期時標的就在該價位)，標示「已到期」。</li>
        <li>Delta：期交所每日公布各履約價的 Delta 值 (早上約 06:45 公布開盤前版本、收盤後約 16:30 更新；完整表格見「市場資訊 › 選擇權」)。選定資料日期後，每個部位帶入同到期日、同履約價的 Δ (可手動改)；以買權 Δ = 0.5 的履約價估計當日遠期價，再由 <code>N(d1) = Δ</code> 解出 IV 給 BS 使用。IV 欄有填則以手填為準。</li>
        <li>每條曲線是「該日收盤時，標的在 X 軸價位」的組合損益；未考慮手續費、交易稅與保證金變動。</li>
        <li>組合單：券商 API 的庫存 (<code>list_positions</code>) 只按合約、買賣別彙總，沒有組合單編號；同一合約在不同組合會被合併。分組依序採用：① 平台下單時寫進 <code>SecurityInfo.combo_tag</code> 的標籤 (最可靠)；② 沒有標籤時依「同到期、同買賣權、一買一賣、口數相同」推測，需手動確認；③ 其餘列為未分組。</li>
        <li>查詢庫存另開一個程序：每次從 DB 讀金鑰登入 API、查完就登出；網站不保留 API 連線；查詢結果存在 runtime 暫存，重開網站、切換頁面、重新整理都直接讀取，只有按「重新查詢」才會再登入 API。金鑰不寫入任何檔案。</li>
      </ul>
    </details>
  </section>`;

// ------------------------------------------------------------ 狀態
let data = null, dataAcct = '', legs = [], tab = 'all', scope = 'all', hover = null, visible = false, querying = false;
let dates = [], datesLoaded = false, lastPending = '';
const DT = {}, loadingDT = {};
const P = {};

function readParams() {
  P.S = +$('poSpot').value || 0; P.sig = (+$('poVol').value || 18) / 100; P.r = (+$('poRate').value || 0) / 100; P.q = (+$('poDivy').value || 0) / 100;
  const ev = $('poEval').value;
  P.t0 = ev ? parseDay(ev) : today(); P.span = +$('poSpan').value / 100;
  P.ddate = $('poDeltaDate').value; P.useDelta = $('poUseDelta').checked;
  $('poSpanOut').textContent = $('poSpan').value + '%';
}

// ------------------------------------------------------------ 定價
function N(x) { const t = 1 / (1 + .2316419 * Math.abs(x)), d = .3989423 * Math.exp(-x * x / 2); const p = d * t * (.3193815 + t * (-.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x > 0 ? 1 - p : p; }
function Ninv(p) {
  if (!(p > 0 && p < 1)) return NaN;
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239],
    b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572],
    c = [-.007784894002430293, -.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
    d = [.007784695709041462, .3224671290700398, 2.445134137142996, 3.754408661907416];
  const q = Math.min(p, 1 - p);
  if (q < .02425) { const t = Math.sqrt(-2 * Math.log(q)), x = (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1); return p < .5 ? x : -x; }
  const t = p - .5, u = t * t;
  return (((((a[0] * u + a[1]) * u + a[2]) * u + a[3]) * u + a[4]) * u + a[5]) * t / (((((b[0] * u + b[1]) * u + b[2]) * u + b[3]) * u + b[4]) * u + 1);
}
function bsCall(S, K, T, r, q, s) { if (T <= 0) return Math.max(S - K, 0); const v = s * Math.sqrt(T), d1 = (Math.log(S / K) + (r - q + s * s / 2) * T) / v, d2 = d1 - v; return S * Math.exp(-q * T) * N(d1) - K * Math.exp(-r * T) * N(d2); }
// put-call parity：P = C − S·e^(−qT) + K·e^(−rT)
function bsPut(S, K, T, r, q, s) { if (T <= 0) return Math.max(K - S, 0); return bsCall(S, K, T, r, q, s) - S * Math.exp(-q * T) + K * Math.exp(-r * T); }
const isOpt = l => l.kind === 'call' || l.kind === 'put';
function yearsTo(l, date) { return Math.max(0, (parseDay(l.expiry) - date) / DAY) / 365; }

// ------------------------------------------------------------ Delta
const deltaExp = (l, date) => DT[date]?.expiries.find(e => e.expiry === l.expiry) || null;
function tableDelta(l, date) {
  if (!isOpt(l)) return null;
  const row = deltaExp(l, date)?.rows.find(r => r[0] === +l.strike);
  return row ? (l.kind === 'call' ? row[1] : row[2]) ?? null : null;
}
// 買權 Δ = 0.5 的履約價 (內插)
function strike50(e) {
  if (e.k50 !== undefined) return e.k50;
  const rows = e.rows.filter(r => r[1] != null);
  e.k50 = null;
  for (let i = 1; i < rows.length; i++) {
    const [k0, c0] = rows[i - 1], [k1, c1] = rows[i];
    if ((c0 - .5) * (c1 - .5) <= 0 && c0 !== c1) { e.k50 = k0 + (k1 - k0) * (c0 - .5) / (c0 - c1); break; }
  }
  return e.k50;
}
// 反推 IV：遠期 F ≈ K50·e^(−σ²T/2)；N(d1) = Δ (賣權換成 Δ+1)，解 (T/2)σ² − d1√T·σ + ln(F/K) = 0，取接近預設 σ 的根
function ivFromDelta(l, delta, date) {
  const e = deltaExp(l, date);
  if (delta == null || !e || !isOpt(l)) return null;
  const T = Math.max(.5, (parseDay(e.expiry) - parseDay(date)) / DAY) / 365, k50 = strike50(e);
  if (!k50) return null;
  const F = k50 * Math.exp(-P.sig * P.sig * T / 2), d1 = Ninv(l.kind === 'call' ? delta : delta + 1);
  const L = Math.log(F / l.strike), disc = d1 * d1 * T - 2 * T * L;
  if (!Number.isFinite(d1) || disc < 0) return null;
  const roots = [(d1 * Math.sqrt(T) + Math.sqrt(disc)) / T, (d1 * Math.sqrt(T) - Math.sqrt(disc)) / T].filter(v => v > .01 && v < 3);
  return roots.length ? roots.sort((a, b) => Math.abs(a - P.sig) - Math.abs(b - P.sig))[0] : null;
}
const legDelta = l => l.delta ?? tableDelta(l, P.ddate);
function legSigma(l) {
  if (l.iv) return l.iv / 100;
  if (P.useDelta) { const v = ivFromDelta(l, legDelta(l), P.ddate); if (v) return v; }
  return P.sig;
}
function legValue(l, S, date, sig) {
  const T = yearsTo(l, date);
  if (l.kind === 'fut') return S * Math.exp((P.r - P.q) * T);
  const s = sig ?? legSigma(l);
  return l.kind === 'call' ? bsCall(S, +l.strike, T, P.r, P.q, s) : bsPut(S, +l.strike, T, P.r, P.q, s);
}
const dir = l => l.side === 'Buy' ? 1 : -1;
// sigShift：Vega 用，所有部位的 σ 同時 +1%
function legPnl(l, S, date, sigShift = 0) { return dir(l) * l.qty * l.mult * (legValue(l, S, date, sigShift ? legSigma(l) + sigShift : undefined) - l.entry); }
const inScope = l => scope === 'all' || (scope === 'single' ? !l.combo : l.combo === scope);
const active = () => legs.filter(l => l.on && l.plot && inScope(l));
function pnl(S, date, sigShift) { let v = 0; for (const l of active()) v += legPnl(l, S, date, sigShift); return v; }

// ------------------------------------------------------------ 日期
function lastExpiry() { const e = active().map(l => parseDay(l.expiry)); return e.length ? new Date(Math.max(...e)) : new Date(P.t0.getTime() + 30 * DAY); }
function expiries() { return [...new Set(active().map(l => l.expiry))].sort().map(parseDay).filter(d => d >= P.t0); }
function tradingDays() { const out = [], end = lastExpiry(); for (let d = new Date(P.t0); d <= end; d = new Date(d.getTime() + DAY)) if (d.getDay() % 6) out.push(d); return out; }
const selDate = () => new Date(P.t0.getTime() + (+$('poDay').value) * DAY);

// ------------------------------------------------------------ 部位 (API 庫存 + 假設部位；覆寫值、組合確認／拆開記在偏好)
function buildLegs() {
  const acct = G.account, ov = st.ov[acct] || {};
  const src = (dataAcct === acct && data?.legs || []).map((l, i) => ({ ...l, id: 'a' + i, key: `${l.code}|${l.side}` }));
  const man = (st.manual[acct] || []).map((l, i) => ({ ...l, id: 'm' + i, key: 'm' + i, manual: true, index: true,
    code: '假設部位', name: '手動輸入，不在庫存中', strike: l.kind === 'fut' ? +l.entry : +l.strike }));
  legs = [...src, ...man].map(l => {
    const o = ov[l.key] || {}, plot = l.kind !== 'stk' && l.index !== false && !!l.expiry;
    return { ...l, plot, on: plot && (o.on ?? true), iv: o.iv ?? null, delta: o.delta ?? null };
  });
  const user = st.combos[acct] || {}, split = new Set(st.split[acct] || []);
  for (const l of legs) {
    if (l.src === 'tag') continue;
    l.combo = null; l.src = null;
    if (split.has(l.key)) continue;
    const name = Object.keys(user).find(n => user[n].includes(l.key));
    if (name) { l.combo = name; l.src = 'user'; }
  }
  // 推測：同到期、同買賣權、一買一賣、口數相同，履約價最接近的配成一組
  let n = 0;
  const groups = {};
  for (const l of legs) if (!l.combo && isOpt(l) && l.plot && !l.manual && !split.has(l.key)) (groups[l.expiry + '|' + l.kind] ??= []).push(l);
  for (const g of Object.values(groups)) {
    for (const b of g.filter(l => l.side === 'Buy')) {
      const s = g.filter(l => l.side === 'Sell' && !l.combo && l.qty === b.qty).sort((x, y) => Math.abs(x.strike - b.strike) - Math.abs(y.strike - b.strike))[0];
      if (s) { const name = '推測 ' + (++n); b.combo = s.combo = name; b.src = s.src = 'guess'; }
    }
  }
  const names = new Set(legs.filter(l => l.combo).map(l => l.combo));
  if (!['all', 'single'].includes(scope) && !names.has(scope)) scope = 'all';
}
function setOv(key, patch) {
  const ov = acctOf('ov', {});
  const o = { ...(ov[key] || {}), ...patch };
  for (const k of Object.keys(o)) if (o[k] === null || o[k] === undefined) delete o[k];
  if (Object.keys(o).length) ov[key] = o; else delete ov[key];
  save();
}

// ------------------------------------------------------------ 查詢
async function query() {
  const acct = G.account;
  if (!acct) { toast('請先在頁首選擇交易帳號', true); return; }
  if (querying) return;
  querying = true;
  const b = $('poQuery'), t0 = Date.now();
  b.disabled = true;
  const tick = () => { b.innerHTML = `<span class="po-spin"></span>登入 API 查詢中… ${Math.round((Date.now() - t0) / 1000)} 秒`; };
  tick(); const timer = setInterval(tick, 1000);
  try {
    const result = await api('/api/payoff/positions', { method: 'POST', body: { account: acct } });
    if (G.account === acct) { data = result; dataAcct = acct; applyQuotes(true); toast(`已查詢 ${acct} 庫存：${result.legs.length} 筆`); }
  } catch (error) { toast(error.message, true); }
  finally { clearInterval(timer); querying = false; b.disabled = false; b.innerHTML = `${REFRESH}${data && dataAcct === G.account ? '重新查詢' : '查詢庫存'}`; render(); }
}
async function loadLast() {
  const acct = G.account;
  if (!acct || dataAcct === acct || lastPending === acct) return;
  lastPending = acct;
  try {
    const result = await api('/api/payoff/positions?account=' + encodeURIComponent(acct));
    if (G.account !== acct) return;
    data = result.none ? null : result; dataAcct = acct;
    if (data) applyQuotes(false);
  } catch (_) { data = null; dataAcct = acct; }
  finally { lastPending = ''; }
  $('poQuery').innerHTML = `${REFRESH}${data ? '重新查詢' : '查詢庫存'}`;
  render();
}

// ------------------------------------------------------------ 標的價來源
const quotes = () => (dataAcct === G.account && data?.quotes) || {};
function pcpSpot() {
  const q = quotes().pcp;
  if (!q || !(q.call > 0) || !(q.put > 0)) return null;
  const T = Math.max(0, (parseDay(q.expiry) - P.t0) / DAY) / 365, F = q.strike + Math.exp(P.r * T) * (q.call - q.put);
  return { F, S: F * Math.exp(-(P.r - P.q) * T), q };
}
function spotFrom(src) {
  const q = quotes();
  if (src === 'index') return q.index || null;
  if (src === 'fut') return q.futures?.price || null;
  if (src === 'pcp') { readParams(); return pcpSpot()?.S || null; }
  return null;
}
function renderSpotSrc() {
  const q = quotes(), opt = (v, t, ok) => `<option value="${v}"${ok ? '' : ' disabled'}>${t}</option>`;
  readParams();
  const p = pcpSpot();
  $('poSpotSrc').innerHTML = opt('index', `加權指數現價${q.index ? ' ' + fmt(q.index) : ' (需查詢)'}`, !!q.index)
    + opt('fut', `近月台指期${q.futures?.price ? ` ${esc(q.futures.code || '')} ${fmt(q.futures.price)}` : ' (需查詢)'}`, !!q.futures?.price)
    + opt('pcp', `Put-Call Parity 推算${p ? ' ' + fmt(p.S, 0) : ' (需查詢)'}`, !!p)
    + opt('manual', '手動輸入', true);
  const avail = { index: !!q.index, fut: !!q.futures?.price, pcp: !!p, manual: true };
  $('poSpotSrc').value = avail[st.spotSrc] ? st.spotSrc : 'manual';
  $('poPcp').textContent = p ? `PCP：${p.q.expiry.slice(5).replace('-', '/')} 到期 K ${fmt(p.q.strike)}，C ${fmt(p.q.call, 1)} − P ${fmt(p.q.put, 1)} → 遠期 ${fmt(p.F, 1)}、推算 S ${fmt(p.S, 1)}`
    : (q.error ? '報價：' + q.error : '查詢庫存後可選加權指數、近月台指期或 put-call parity 推算');
}
function applyQuotes(fresh) {
  const v = st.spotSrc !== 'manual' ? spotFrom(st.spotSrc) : null;
  if (v) $('poSpot').value = Math.round(v);
  else if (fresh && !(+$('poSpot').value) && quotes().index) $('poSpot').value = Math.round(quotes().index);
  st.S = +$('poSpot').value || 0; save();
}

// ------------------------------------------------------------ Delta 資料
async function loadDates(force) {
  if (datesLoaded && !force) return;
  try { dates = (await api('/api/payoff/delta/dates')).dates || []; } catch (_) { dates = []; }
  datesLoaded = true;
  fillDeltaSelects();
  render();
}
async function ensureDT(date) {
  if (!date || DT[date] || loadingDT[date]) return;
  loadingDT[date] = true;
  try { DT[date] = await api('/api/payoff/delta?date=' + encodeURIComponent(date)); }
  catch (error) { toast(error.message, true); }
  finally { delete loadingDT[date]; }
  if (visible) render();
}
const pubLabel = p => { const m = String(p || '').match(/(\d{1,2}:\d{2})(?::\d{2})?\s*(AM|PM)?/i); if (!m) return ''; let [h, mi] = m[1].split(':').map(Number); if (/pm/i.test(m[2] || '') && h < 12) h += 12; if (/am/i.test(m[2] || '') && h === 12) h = 0; return `${h < 12 ? '盤前' : '盤後'} ${String(h).padStart(2, '0')}:${String(mi).padStart(2, '0')}`; };
function fillDeltaSelects() {
  const opts = dates.map(d => `<option value="${esc(d.date)}">${esc(d.date)}${d.published ? ` ${esc(pubLabel(d.published))}` : ''}</option>`).join('');
  const none = '<option value="">尚無資料</option>';
  for (const [id, key] of [['poDeltaDate', 'deltaDate']]) {
    $(id).innerHTML = opts || none;
    $(id).value = dates.some(d => d.date === st[key]) ? st[key] : (dates[0]?.date || '');
  }
  $('poDeltaDate').disabled = !dates.length;
}

// ------------------------------------------------------------ 庫存表
function renderTabs() {
  const loaded = !!legs.length;
  const n = k => legs.filter(l => k === 'all' || (k === 'opt' ? isOpt(l) : l.kind === k)).length;
  $('poTabs').innerHTML = [['all', '全部'], ['fut', '期貨'], ['opt', '選擇權'], ['stk', '股票']].map(([k, t]) => `<button type="button" class="chip" data-k="${k}" aria-pressed="${tab === k}">${t}<small>${loaded ? n(k) : '–'}</small></button>`).join('');
}
function comboKind(g) {
  const o = g.filter(isOpt);
  if (o.length === 2 && g.length === 2 && o[0].kind === o[1].kind && o[0].expiry === o[1].expiry && o[0].side !== o[1].side) {
    const buy = o.find(l => l.side === 'Buy'), sell = o.find(l => l.side === 'Sell'), t = o[0].kind === 'put' ? '賣權' : '買權';
    return `${t}${buy.strike < sell.strike ? '多頭' : '空頭'}價差 ${fmt(Math.max(buy.strike, sell.strike))}/${fmt(Math.min(buy.strike, sell.strike))}`;
  }
  return `${g.length} 腳組合`;
}
function groupRows(rows) {
  const out = [], seen = new Set();
  for (const l of rows) {
    if (!l.combo || seen.has(l.combo)) continue;
    seen.add(l.combo);
    const g = rows.filter(x => x.combo === l.combo), fin = new Date(Math.max(...g.map(x => parseDay(x.expiry))));
    const xs = Array.from({ length: 401 }, (_, i) => P.S * .7 + P.S * .6 * i / 400), ys = xs.map(x => g.reduce((a, y) => a + legPnl(y, x, fin), 0));
    const net = g.reduce((a, x) => a + (isOpt(x) ? dir(x) * x.entry * x.qty : 0), 0);
    const kind = { tag: ['', '組合單', '<span class="po-acts mut">來源：SecurityInfo.combo_tag</span>'],
      user: ['', '組合', `<span class="po-acts"><button type="button" class="po-mini" data-split="${esc(l.combo)}">拆開</button></span>`],
      guess: ['guess', '推測組合', `<span class="po-acts"><button type="button" class="po-mini" data-ok="${esc(l.combo)}">確認為組合</button><button type="button" class="po-mini" data-split="${esc(l.combo)}">拆開</button></span>`] }[l.src] || ['', '組合', ''];
    out.push({ header: `<tr class="po-combo ${kind[0]}"><td colspan="12"><span class="po-cb ${kind[0] ? 'g' : ''}">${kind[1]} · ${esc(l.combo)}</span> ${comboKind(g)}
      <span class="mut">· 淨權利金${net > 0 ? '支出' : '收入'} ${fmt(Math.abs(net))} 點 · 到期最大獲利 <b class="up">${sgn(Math.max(...ys))}</b> / 最大損失 <b class="down">${sgn(Math.min(...ys))}</b></span>${kind[2]}</td></tr>` });
    out.push(...g);
  }
  const single = rows.filter(l => !l.combo);
  if (single.length && seen.size) out.push({ header: '<tr class="po-combo"><td colspan="12"><span class="po-cb s">未分組</span> <span class="mut">單腳部位，或 API 庫存對不到組合標籤</span></td></tr>' });
  return out.concat(single);
}
function renderScope() {
  const groups = [...new Set(legs.filter(l => l.combo).map(l => l.combo))];
  $('poScope').innerHTML = legs.some(l => l.plot) ? [['all', '全部庫存'], ...groups.map(g => [g, g]), ...(groups.length ? [['single', '未分組']] : [])].map(([k, t]) => `<button type="button" class="chip" data-s="${esc(k)}" aria-pressed="${scope === k}">${esc(t)}</button>`).join('') : '';
}
function manualRow(l) {
  const i = +l.id.slice(1), sel = (f, opts, v) => `<select data-m="${i}" data-f="${f}">${opts.map(([k, t]) => `<option value="${k}"${String(v) === k ? ' selected' : ''}>${t}</option>`).join('')}</select>`;
  const inp = (f, v, step, w) => `<input type="${f === 'expiry' ? 'date' : 'number'}" data-m="${i}" data-f="${f}" value="${esc(v ?? '')}" ${step ? `step="${step}"` : ''} style="width:${w}px">`;
  const days = Math.round((parseDay(l.expiry) - P.t0) / DAY), pl = legPnl(l, P.S, P.t0);
  return `<tr class="po-manual ${l.on ? '' : 'off'}"><td><input type="checkbox" data-on="${esc(l.key)}" ${l.on ? 'checked' : ''} aria-label="納入曲線"></td>
    <td class="po-code"><b>假設部位 <button type="button" class="po-mini" data-del="${i}" title="刪除這個假設部位">刪除</button></b><small>乘數 ${inp('mult', l.mult, 1, 56)}</small></td>
    <td>${sel('kind', [['call', '買權'], ['put', '賣權'], ['fut', '期貨']], l.kind)}</td>
    <td>${sel('side', [['Buy', '買進'], ['Sell', '賣出']], l.side)}</td><td class="n">${inp('qty', l.qty, 1, 54)}</td>
    <td class="n">${l.kind === 'fut' ? '<span class="mut">—</span>' : inp('strike', l.strike, 100, 84)}</td>
    <td class="po-exp">${inp('expiry', l.expiry, 0, 136)}<small>${days >= 0 ? days + ' 天' : ''}</small></td>
    <td class="n">${inp('entry', l.entry, l.kind === 'fut' ? 1 : .5, 80)}</td><td class="n">${fmt(legValue(l, P.S, P.t0), l.kind === 'fut' ? 0 : 1)}</td>
    ${greekCells(l)}<td class="n ${cls(pl)}">${sgn(pl)}</td></tr>`;
}
function greekCells(l) {
  if (!isOpt(l)) return '<td class="n"><span class="mut">1</span></td><td class="n"><span class="mut">—</span></td>';
  const td = tableDelta(l, P.ddate);
  return `<td class="n"><input class="po-in" type="number" step="0.01" data-delta="${esc(l.key)}" value="${l.delta ?? ''}" placeholder="${td == null ? '—' : td.toFixed(4)}" title="期交所 Delta (${esc(P.ddate || '無資料')})；可手動覆寫，清空即恢復"></td>
    <td class="n"><input class="po-in" type="number" step="0.5" data-iv="${esc(l.key)}" value="${l.iv ?? ''}" placeholder="${(legSigma({ ...l, iv: null }) * 100).toFixed(1)}" title="空白時用 Δ 反推的 IV，再空白用預設 σ"></td>`;
}
function renderLegs() {
  renderTabs(); renderScope();
  if (!legs.length) {
    $('poLegs').innerHTML = `<div class="po-empty"><b>${data && dataAcct === G.account ? '這個帳號目前沒有庫存' : '尚未查詢庫存'}</b>按右上角「查詢庫存」才會登入 API (另開程序，查完即登出)：<br>取得股票、期貨、選擇權庫存，再用 Contracts 帶出名稱、履約價、到期日。</div>`;
    return;
  }
  const rows = legs.filter(l => tab === 'all' || (tab === 'opt' ? isOpt(l) : l.kind === tab));
  $('poLegs').innerHTML = `<table><thead><tr><th></th><th>商品</th><th>類別</th><th>買賣</th><th class="n">口數</th><th class="n">履約價</th><th>到期日</th><th class="n">進場價</th><th class="n" title="BS 理論價 (估價日、標的價 S)；期貨為理論價">理論價</th><th class="n" title="期交所 Delta 值 (所選資料日期)，可手動覆寫">Δ</th><th class="n" title="空白時用 Δ 反推的 IV，再空白用預設 σ">IV %</th><th class="n" title="估價日、標的價 S 的模型損益 (股票為 API 未實現損益)">損益</th></tr></thead><tbody>${groupRows(rows).map(l => {
    if (l.header) return l.header;
    if (l.manual) return manualRow(l);
    const [kc, kt] = KIND[l.kind] || ['stk', l.kind];
    if (l.kind === 'stk') return `<tr><td></td><td class="po-code"><b>${esc(l.code)}</b><small>${esc(l.name || '')}</small></td><td><span class="po-kind stk">${kt}</span></td><td class="${l.side === 'Buy' ? 'up' : 'down'}">${l.side === 'Buy' ? '買進' : '賣出'}</td><td class="n">${fmt(l.qty)} 股</td><td class="n mut">—</td><td class="mut">—</td><td class="n">${fmt(l.entry, 2)}</td><td class="n" title="API 現價">${fmt(l.last, 2)}</td><td class="n mut">—</td><td class="n mut">—</td><td class="n ${cls(l.pnl)}">${sgn(l.pnl)}</td></tr>`;
    const days = Math.round((parseDay(l.expiry) - P.t0) / DAY);
    const val = l.plot ? legValue(l, P.S, P.t0) : null, pl = l.plot ? legPnl(l, P.S, P.t0) : l.pnl;
    const note = l.plot ? '' : '<span class="po-expired" title="標的不是加權指數，不納入曲線">非臺指</span>';
    return `<tr class="${l.on ? '' : 'off'}"><td><input type="checkbox" data-on="${esc(l.key)}" ${l.on ? 'checked' : ''} ${l.plot ? '' : 'disabled'} aria-label="納入曲線"></td>
      <td class="po-code"><b>${esc(l.code)}${note}</b><small>${esc(l.name || '')} · 乘數 ${fmt(l.mult)}${l.last ? ` · 現價 ${fmt(l.last, isOpt(l) ? 1 : 0)}` : ''}</small></td><td><span class="po-kind ${kc}">${kt}</span></td>
      <td class="${l.side === 'Buy' ? 'up' : 'down'}">${l.side === 'Buy' ? '買進' : '賣出'}</td><td class="n">${fmt(l.qty)}</td>
      <td class="n">${fmt(l.strike)}</td><td class="po-exp">${esc(String(l.expiry).slice(5).replace('-', '/'))}<small>${days >= 0 ? days + ' 天' : ''}</small>${days < 0 ? '<span class="po-expired">已到期</span>' : ''}</td>
      <td class="n">${fmt(l.entry, isOpt(l) ? 1 : 0)}</td><td class="n">${val == null ? '—' : fmt(val, l.kind === 'fut' ? 0 : 1)}</td>
      ${l.plot ? greekCells(l) : '<td class="n mut">—</td><td class="n mut">—</td>'}<td class="n ${cls(pl)}">${pl == null ? '—' : sgn(pl)}</td></tr>`;
  }).join('')}</tbody></table>`;
}
function renderLast() {
  if (!(data && dataAcct === G.account)) { $('poLast').textContent = G.account ? `${G.account} 尚未查詢` : '尚未選擇交易帳號'; $('navPayoff').textContent = '手動查詢庫存 · BS 模型'; return; }
  const c = k => data.legs.filter(l => k === 'opt' ? isOpt(l) : l.kind === k).length;
  const groups = kind => new Set(legs.filter(l => l.src === kind).map(l => l.combo)).size;
  const parts = [`最後查詢 ${esc(data.queried_at || '')}`, `${data.seconds ?? '—'} 秒`, `期貨 ${c('fut')}、選擇權 ${c('opt')}、股票 ${c('stk')}`];
  const g = [groups('tag') && `組合單 ${groups('tag')} 組`, groups('user') && `已確認 ${groups('user')} 組`, groups('guess') && `推測 ${groups('guess')} 組`].filter(Boolean);
  if (g.length) parts.push(g.join('、'));
  $('poLast').innerHTML = parts.join(' · ') + (data.notes?.length ? ` <span class="warn" title="${esc(data.notes.join('\n'))}">· ${data.notes.length} 則提醒</span>` : '');
  $('navPayoff').textContent = `${data.legs.length} 筆庫存 · ${String(data.queried_at || '').slice(11, 16)}`;
}

// ------------------------------------------------------------ 圖
function curves() {
  const lo = P.S * (1 - P.span), hi = P.S * (1 + P.span), n = 240, xs = Array.from({ length: n + 1 }, (_, i) => lo + (hi - lo) * i / n);
  const out = [], sel = selDate();
  if ($('poDaily').checked) { const days = tradingDays(); days.forEach((d, i) => out.push({ date: d, ys: xs.map(x => pnl(x, d)), kind: 'daily', t: i / (days.length || 1) })); }
  const ex = expiries();
  ex.forEach((d, i) => out.push({ date: d, ys: xs.map(x => pnl(x, d)), kind: i === ex.length - 1 ? 'final' : 'expiry', label: `到期 ${md(d)}` }));
  out.push({ date: P.t0, ys: xs.map(x => pnl(x, P.t0)), kind: 't0', label: `T+0 ${md(P.t0)}` });
  out.push({ date: sel, ys: xs.map(x => pnl(x, sel)), kind: 'sel', label: `模擬日 ${md(sel)}` });
  return { xs, out };
}
function niceStep(a, b, k) { const st0 = Math.pow(10, Math.floor(Math.log10((b - a) / k))); return [1, 2, 2.5, 5, 10].find(f => (b - a) / (st0 * f) <= k) * st0; }
function ticks(a, b, k) { const f = niceStep(a, b, k), o = []; for (let v = Math.ceil(a / f) * f; v <= b; v += f) o.push(v); return o; }
let geo = null;
function drawChart() {
  const svg = $('poChart'), box = $('poChartBox'), W = box.clientWidth, H = box.clientHeight;
  if (!W || !H) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const C = G.colors();
  if (!active().length || !(P.S > 0)) {
    geo = null;
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${C.muted}" font-size="14">${!(P.S > 0) && legs.length ? '請輸入標的價 S' : legs.some(l => l.plot) ? '沒有勾選的期貨或選擇權部位' : '查詢庫存後顯示獲利曲線'}</text>`;
    $('poLegend').innerHTML = ''; return;
  }
  const { xs, out } = curves(), m = { l: 72, r: 16, t: 14, b: 34 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
  let ymin = Infinity, ymax = -Infinity;
  for (const c of out) for (const y of c.ys) { if (y < ymin) ymin = y; if (y > ymax) ymax = y; }
  const pad = (ymax - ymin) * .08 || 1; ymin -= pad; ymax += pad;
  const X = x => m.l + (x - xs[0]) / (xs.at(-1) - xs[0]) * iw, Y = y => m.t + (ymax - y) / (ymax - ymin) * ih;
  const color = c => c.kind === 'sel' ? C.warn : c.kind === 't0' ? C.accent : c.kind === 'final' ? C.ink : C.muted;
  let g = '';
  for (const v of ticks(ymin, ymax, 6)) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.line}"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" fill="${C.muted}" font-size="11.5">${fmt(v)}</text>`;
  for (const v of ticks(xs[0], xs.at(-1), 8)) g += `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${m.t + ih}" stroke="${C.line}" opacity=".6"/><text x="${X(v)}" y="${H - 12}" text-anchor="middle" fill="${C.muted}" font-size="11.5">${fmt(v)}</text>`;
  if (ymin < 0 && ymax > 0) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(0)}" y2="${Y(0)}" stroke="${C.muted}" stroke-width="1.2"/>`;
  g += `<line x1="${X(P.S)}" x2="${X(P.S)}" y1="${m.t}" y2="${m.t + ih}" stroke="${C.accent}" stroke-dasharray="3 4"/><text x="${X(P.S) + 5}" y="${m.t + 12}" fill="${C.accent}" font-size="11.5">S ${fmt(P.S)}</text>`;
  const path = ys => 'M' + ys.map((y, i) => `${X(xs[i]).toFixed(1)},${Y(y).toFixed(1)}`).join('L');
  const style = { daily: c => `stroke="${C.accent}" stroke-width="1" opacity="${(.12 + .25 * (1 - c.t)).toFixed(2)}"`, expiry: () => `stroke="${C.muted}" stroke-width="1.6" stroke-dasharray="6 4"`, final: () => `stroke="${C.ink}" stroke-width="2.4"`, t0: () => `stroke="${C.accent}" stroke-width="2.2"`, sel: () => `stroke="${C.warn}" stroke-width="2.4"` };
  for (const c of out) g += `<path d="${path(c.ys)}" fill="none" ${style[c.kind](c)}/>`;
  const sel = out.find(c => c.kind === 'sel');
  for (let i = 1; i < xs.length; i++) { const a = sel.ys[i - 1], b = sel.ys[i]; if (a * b < 0) { const x = xs[i - 1] + (xs[i] - xs[i - 1]) * (-a / (b - a)); g += `<circle cx="${X(x)}" cy="${Y(0)}" r="4.5" fill="${C.warn}" stroke="${C.surface}" stroke-width="2"/><text x="${X(x)}" y="${Y(0) + 18}" text-anchor="middle" fill="${C.warn}" font-size="11.5">${fmt(x)}</text>`; } }
  if (hover !== null && hover < xs.length) { const i = hover; g += `<line x1="${X(xs[i])}" x2="${X(xs[i])}" y1="${m.t}" y2="${m.t + ih}" stroke="${C.muted}"/>`; for (const c of out.filter(c => c.kind !== 'daily')) g += `<circle cx="${X(xs[i])}" cy="${Y(c.ys[i])}" r="4" fill="${color(c)}" stroke="${C.surface}" stroke-width="2"/>`; }
  svg.innerHTML = g;
  geo = { xs, out, m, iw, W };
  $('poLegend').innerHTML = out.filter(c => c.kind !== 'daily').map(c => `<span><i class="${c.kind === 'expiry' ? 'dash' : ''}" style="border-color:${color(c)}"></i>${c.label}</span>`).join('') + ($('poDaily').checked ? `<span><i style="border-color:${C.accent};opacity:.35"></i>每日 (交易日)</span>` : '');
}
$('poChart').addEventListener('mousemove', e => {
  if (!geo) return;
  const r = $('poChart').getBoundingClientRect(), x = e.clientX - r.left, { xs, out, m, iw, W } = geo;
  if (x < m.l || x > W - m.r) { hideTip(); return; }
  const i = Math.round((x - m.l) / iw * (xs.length - 1));
  if (i !== hover) { hover = i; drawChart(); }
  const t = $('poTip'); t.hidden = false;
  t.innerHTML = `<strong>S ${fmt(xs[i])} (${sgn((xs[i] / P.S - 1) * 100, 1)}%)</strong>` + geo.out.filter(c => c.kind !== 'daily').map(c => `<div><span class="mut">${c.label}</span><b class="${cls(c.ys[i])}">${sgn(c.ys[i])}</b></div>`).join('');
  t.style.left = Math.min(x + 14, W - t.offsetWidth - 6) + 'px'; t.style.top = Math.max(6, e.clientY - r.top - t.offsetHeight - 10) + 'px';
});
function hideTip() { $('poTip').hidden = true; if (hover !== null) { hover = null; drawChart(); } }
$('poChart').addEventListener('mouseleave', hideTip);

// ------------------------------------------------------------ 統計與 Greeks (數值微分)
function renderStats() {
  if (!active().length || !(P.S > 0)) { $('poStats').innerHTML = ''; return; }
  const S = P.S, d = selDate(), h = S * .001, v0 = pnl(S, d);
  const delta = (pnl(S + h, d) - pnl(S - h, d)) / (2 * h), gamma = (pnl(S + h, d) - 2 * v0 + pnl(S - h, d)) / (h * h);
  const theta = pnl(S, new Date(d.getTime() + DAY)) - v0, vega = pnl(S, d, .01) - v0;
  const fin = lastExpiry(), xs = Array.from({ length: 401 }, (_, i) => S * (1 - P.span) + S * 2 * P.span * i / 400), ys = xs.map(x => pnl(x, fin));
  const mi = ys.indexOf(Math.min(...ys)), ma = ys.indexOf(Math.max(...ys));
  const tDelta = active().reduce((a, l) => a + dir(l) * l.qty * l.mult * (l.kind === 'fut' ? 1 : (legDelta(l) ?? 0)), 0);
  const items = [['模擬日損益 @S', sgn(v0), cls(v0)], ['到期最大損失', sgn(ys[mi]), cls(ys[mi]), `@ ${fmt(xs[mi])}`], ['到期最大獲利', sgn(ys[ma]), cls(ys[ma]), `@ ${fmt(xs[ma])}`],
    ['Delta (元/點)', fmt(delta, 1), '', 'BS 模型'], ['Δ 期交所 (元/點)', P.ddate ? fmt(tDelta, 1) : '—', '', P.ddate ? `${P.ddate.slice(5).replace('-', '/')} 資料` : '尚無資料'],
    ['Gamma (元/點²)', fmt(gamma, 3), ''], ['Theta (元/日)', sgn(theta), cls(theta)], ['Vega (元/1% σ)', sgn(vega), cls(vega)]];
  $('poStats').innerHTML = items.map(([k, v, c, s]) => `<div><small>${k}</small><b class="${c}">${v}</b>${s ? `<small>${s}</small>` : ''}</div>`).join('');
}

// ------------------------------------------------------------ 每日矩陣
function renderMatrix() {
  if (!active().length || !(P.S > 0)) { $('poMatrix').innerHTML = '<p class="po-empty">查詢庫存後顯示</p>'; return; }
  const steps = [-6, -4, -2, -1, 0, 1, 2, 4, 6], days = tradingDays(), ex = new Set(active().map(l => l.expiry)), sel = selDate().toDateString();
  const vals = days.map(d => steps.map(s => pnl(P.S * (1 + s / 100), d))), mx = Math.max(1, ...vals.flat().map(Math.abs));
  const C = G.colors();
  $('poMatrix').innerHTML = `<table><thead><tr><th>日期</th>${steps.map(s => `<th>${s > 0 ? '+' : ''}${s}%<br><span class="mut">${fmt(P.S * (1 + s / 100))}</span></th>`).join('')}</tr></thead><tbody>${days.map((d, r) =>
    `<tr data-d="${Math.round((d - P.t0) / DAY)}" class="${d.toDateString() === sel ? 'sel' : ''} ${ex.has(isoDay(d)) ? 'exp' : ''}"><td>${md(d)} (${WEEK[d.getDay()]})</td>${vals[r].map((v, c) => `<td class="${steps[c] === 0 ? 'cur' : ''} ${cls(v)}" style="background:color-mix(in srgb,${v >= 0 ? C.up : C.down} ${Math.round(Math.abs(v) / mx * 28)}%,transparent)">${sgn(Math.round(v))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

// ------------------------------------------------------------ 繪製
function render() {
  if (!visible) return;
  if (G.account !== dataAcct) loadLast();
  ensureDT($('poDeltaDate').value);
  buildLegs(); renderSpotSrc(); readParams();
  const maxDay = Math.max(1, Math.round((lastExpiry() - P.t0) / DAY));
  $('poDay').max = maxDay;
  if (+$('poDay').value > maxDay) $('poDay').value = maxDay;
  const d = selDate(), toNext = expiries().find(e => e >= d);
  $('poDayLabel').textContent = `${md(d)} (${WEEK[d.getDay()]}) T+${$('poDay').value}` + (toNext ? ` · 距 ${md(toNext)} 到期 ${Math.round((toNext - d) / DAY)} 天` : '');
  renderLegs(); renderLast(); drawChart(); renderStats(); renderMatrix();
}

// ------------------------------------------------------------ 事件
$('poQuery').onclick = query;
$('poAdd').onclick = () => {
  const list = acctOf('manual', []);
  readParams();
  const exp = (legs.find(isOpt) || {}).expiry || DT[P.ddate]?.expiries.find(e => e.expiry >= isoDay(P.t0))?.expiry || isoDay(new Date(P.t0.getTime() + 7 * DAY));
  list.push({ kind: 'call', side: 'Buy', qty: 1, strike: Math.round((P.S || 20000) / 100) * 100 + 500, expiry: exp, entry: 100, mult: 50 });
  save(); render();
};
$('poTabs').onclick = e => { const b = e.target.closest('[data-k]'); if (b) { tab = st.tab = b.dataset.k; save(); render(); } };
$('poScope').onclick = e => { const b = e.target.closest('[data-s]'); if (b) { scope = st.scope = b.dataset.s; save(); render(); } };
$('poLegs').onclick = e => {
  const t = e.target, ok = t.dataset.ok, split = t.dataset.split, del = t.dataset.del;
  if (ok) {
    const user = acctOf('combos', {});
    let i = Object.keys(user).length + 1; while (user['組合 ' + i]) i++;
    const name = '組合 ' + i;
    user[name] = legs.filter(l => l.combo === ok).map(l => l.key);
    if (scope === ok) scope = st.scope = name;
    save(); render();
  }
  if (split) {
    const user = acctOf('combos', {}), list = acctOf('split', []);
    for (const l of legs.filter(l => l.combo === split)) if (!list.includes(l.key)) list.push(l.key);
    delete user[split];
    if (scope === split) scope = st.scope = 'all';
    save(); render();
  }
  if (del !== undefined) {
    const list = acctOf('manual', []), ov = acctOf('ov', {});
    list.splice(+del, 1);
    // 假設部位的覆寫值以順序為鍵：刪除後往前移
    const next = {};
    for (const [k, v] of Object.entries(ov)) { const m = /^m(\d+)$/.exec(k); if (!m) next[k] = v; else if (+m[1] < +del) next[k] = v; else if (+m[1] > +del) next['m' + (+m[1] - 1)] = v; }
    st.ov[G.account] = next;
    save(); render();
  }
};
$('poLegs').onchange = e => {
  const t = e.target, d = t.dataset;
  if (d.on !== undefined) setOv(d.on, { on: t.checked ? null : false });
  else if (d.delta !== undefined) { const v = parseFloat(t.value); setOv(d.delta, { delta: Number.isFinite(v) && Math.abs(v) <= 1 ? v : null }); }
  else if (d.iv !== undefined) { const v = parseFloat(t.value); setOv(d.iv, { iv: v > 0 ? v : null }); }
  else if (d.m !== undefined) {
    const leg = acctOf('manual', [])[+d.m];
    if (!leg) return;
    leg[d.f] = ['qty', 'strike', 'entry', 'mult'].includes(d.f) ? (+t.value || 0) : t.value;
    save();
  } else return;
  render();
};
$('poSpotSrc').onchange = () => { st.spotSrc = $('poSpotSrc').value; const v = spotFrom(st.spotSrc); if (v) $('poSpot').value = Math.round(v); st.S = +$('poSpot').value || 0; save(); render(); };
$('poSpot').oninput = () => { st.spotSrc = 'manual'; st.S = +$('poSpot').value || 0; $('poSpotSrc').value = 'manual'; save(); render(); };
const bindNum = (id, key) => $(id).addEventListener('input', () => { st[key] = +$(id).value; save(); render(); });
bindNum('poVol', 'vol'); bindNum('poRate', 'rate'); bindNum('poDivy', 'divy'); bindNum('poSpan', 'span'); bindNum('poDay', 'day');
$('poEval').addEventListener('input', () => { st.evalDate = $('poEval').value; save(); render(); });
$('poDaily').onchange = () => { st.daily = $('poDaily').checked; save(); render(); };
$('poUseDelta').onchange = () => { st.useDelta = $('poUseDelta').checked; save(); render(); };
$('poDeltaDate').onchange = () => { st.deltaDate = $('poDeltaDate').value === dates[0]?.date ? '' : $('poDeltaDate').value; save(); render(); };
$('poModelBox').addEventListener('toggle', () => { st.modelOpen = $('poModelBox').open; save(); });
$('accounts').addEventListener('change', () => { data = null; dataAcct = ''; hover = null; if (visible) render(); else renderLast(); });
G.onTheme(() => { if (visible) render(); });
new ResizeObserver(() => { if (visible) drawChart(); }).observe($('poChartBox'));

// ------------------------------------------------------------ 初始值
function initControls() {
  $('poSpot').value = st.S || '';
  $('poVol').value = st.vol; $('poRate').value = st.rate; $('poDivy').value = st.divy; $('poSpan').value = st.span;
  $('poDaily').checked = st.daily !== false; $('poUseDelta').checked = st.useDelta !== false;
  $('poEval').value = st.evalDate && st.evalDate >= isoDay(today()) ? st.evalDate : isoDay(today());
  $('poDay').value = st.day || 0;
  $('poModelBox').open = !!st.modelOpen;
}
$('navPayoff').textContent = '手動查詢庫存 · BS 模型';

function show() { loadPrefs(); visible = true; loadDates(true); loadLast(); render(); }
function hide() { visible = false; $('poTip').hidden = true; }
G.registerPage('payoff', { el: root, show, hide });
};
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', payoffBoot); else payoffBoot();
