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
const KIND = { fut: ['fut', 'Futures'], call: ['call', 'Call'], put: ['put', 'Put'], stk: ['stk', '股票'] };
const REFRESH = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.3-5.7M20 4v5h-5"/></svg>';

// ------------------------------------------------------------ 偏好 (所有畫面選擇都記住)
const DEF = { S: 0, spotSrc: 'index', vol: 18, rate: 1.6, divy: 0, span: 10, useDelta: true, deltaDate: '', daily: true,
  tab: 'all', scope: 'all', evalDate: '', dayDate: '', modelOpen: false, matrixOpen: false, kind: 'all',
  ov: {}, manual: {}, combos: {}, split: {} };
// 偏好在網站讀完 /api/bootstrap 後才有：第一次進入這頁時才讀 (loadPrefs)，之前不寫回
const st = { ...DEF };
let saveTimer = 0, prefsLoaded = false;
function loadPrefs() {
  if (prefsLoaded) return;
  prefsLoaded = true;
  Object.assign(st, DEF, G.ui('payoff', {}) || {});
  for (const k of ['ov', 'manual', 'combos', 'split']) if (!st[k] || typeof st[k] !== 'object' || Array.isArray(st[k])) st[k] = {};
  delete st.day;   // 舊版以 T+N 天數記錄，改為記錄日期 (dayDate)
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
      <label class="po-field po-datefield">估價日 (T+0)<input type="date" id="poEval"><span class="sub">預設今天，可改成未來日期</span></label>
      <label class="po-field">波動率 σ (年化 %)<input type="number" id="poVol" step="0.5" min="1"><span class="sub">預設值；部位可個別覆寫</span></label>
      <label class="po-field">無風險利率 r (%)<input type="number" id="poRate" step="0.1"><span class="sub">年化，連續複利</span></label>
      <label class="po-field">股利率 q (%)<input type="number" id="poDivy" step="0.1"><span class="sub">指數現金股利殖利率</span></label>
      <div class="po-field po-deltafield">Delta 資料 (期交所)<span class="po-inline"><select id="poDeltaDate" aria-label="Delta 資料日期"></select>
        <label class="switch po-sw" title="由期交所 Δ 反推各部位 IV"><input type="checkbox" id="poUseDelta" role="switch"><span aria-hidden="true"></span>Δ 反推 IV</label></span><span class="sub">開啟時由 Δ 反推各部位 IV</span></div>
      <label class="po-field po-spanfield">X 軸範圍 (S ±%)<span class="po-range"><input type="range" id="poSpan" min="1" max="100" aria-label="X 軸範圍"><input type="number" id="poSpanNum" class="po-spannum" min="1" max="100" step="1" aria-label="X 軸範圍 (%)">%</span><span class="sub">曲線的標的價範圍</span></label>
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
        <select id="poKind" class="po-kindsel" aria-label="商品類型" title="只畫某一類商品 (統計與每日矩陣也跟著)">
          <option value="all">全部商品</option><option value="fut">期貨</option><option value="opt">選擇權 (Call + Put)</option><option value="call">Call</option><option value="put">Put</option>
        </select>
      </div>
      <div class="po-chart" id="poChartBox"><svg id="poChart"></svg><div class="po-tip" id="poTip" hidden></div></div>
      <div class="po-stats" id="poStats"></div>
    </section>
  </div>
  <section class="card" aria-label="每日損益推算">
    <details class="po-matbox" id="poMatBox">
      <summary class="head"><h2>每日損益推算</h2><span class="note">列 = 日期 (交易日，到最後一個到期日)；欄 = 標的價相對 S 的變動。紅色獲利、綠色虧損，外框為目前價位。點一列可把模擬日期切到那天。</span></summary>
      <div class="po-matrix" id="poMatrix"></div>
    </details>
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
// 商品名稱拆成 { head: '202612W4 39000P', prod: '台指選擇權' }，到期用期交所的「到期月份(週別)」命名：
// 月選 202612、週選 202612W4 (從 Delta 表找同一到期日)。API 名稱像「臺指選擇權F512月 40000P」，其中 F5 月選也有、不是週別
// Delta 表找不到該到期日時，用到期日的年份 + 名稱裡的月份 (只能當月選顯示)；沒有月份的 (期貨「微型臺指期貨12」) 整個當 head
function splitName(l) {
  const s = String(l.name || '').replace(/臺/g, '台').trim();
  const m = s.match(/^(\D*?)\s*(?:[FW]\d)?\s*(\d{1,2})月\s*(?:[FW]\d)?\s*(.*)$/);
  if (!m || !m[1]) return { head: s, prod: '' };
  const e = isOpt(l) ? deltaExp(l, P.ddate) : null;
  const code = /^\d{6}/.test(String(e?.code || '')) ? e.code : String(l.expiry || '').slice(0, 4) + m[2].padStart(2, '0');
  return { head: [code, m[3]].filter(Boolean).join(' '), prod: m[1] };
}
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
const KINDS = { all: '全部商品', fut: '期貨', opt: '選擇權', call: 'Call', put: 'Put' };
const inKind = l => !st.kind || st.kind === 'all' || (st.kind === 'opt' ? isOpt(l) : l.kind === st.kind);
// 庫存清單目前的分頁 (全部／期貨／選擇權／股票)：曲線只畫這個分頁裡有勾選的部位
const inTab = l => tab === 'all' || (tab === 'opt' ? isOpt(l) : l.kind === tab);
const active = () => legs.filter(l => l.on && l.plot && inTab(l) && inScope(l) && inKind(l));
// 部位在 at 這天還沒到期 (到期日當天仍算在內，之後就不畫)
const alive = (l, at) => parseDay(l.expiry).getTime() + DAY > at.getTime();
// at：用哪一天判斷哪些部位還在 (預設同 date；Theta 用前一天的部位組合，避免到期那天跳一格)
function pnl(S, date, sigShift, at = date) { let v = 0; for (const l of active()) if (alive(l, at)) v += legPnl(l, S, date, sigShift); return v; }

// ------------------------------------------------------------ 日期
function lastExpiry() { const e = active().map(l => parseDay(l.expiry)); return e.length ? new Date(Math.max(...e)) : new Date(P.t0.getTime() + 30 * DAY); }
function expiries() { return [...new Set(active().map(l => l.expiry))].sort().map(parseDay).filter(d => d >= P.t0); }
// 模擬日期滑桿：預設停在第一個到期日 (沒有部位時為最後一天)；手動拖曳後記住所選日期，
// 該日期已過或超出最後到期日時回到預設
function firstExpiryDay(maxDay) { const e = expiries()[0] || lastExpiry(); return Math.min(maxDay, Math.max(0, Math.round((e - P.t0) / DAY))); }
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
// 到期日表頭 = 依到期日勾選的下拉面板：各到期日可複選 (勾 = 那天到期的商品全勾、取消 = 全取消)，另有全部勾選／全部取消
const expCan = () => legs.filter(l => l.plot && inTab(l));
function expHeadHtml() {
  const can = expCan(), on = can.filter(l => l.on).length;
  return `<button type="button" class="po-exphead" data-exphead="1" ${can.length ? '' : 'disabled'} aria-haspopup="true" title="依到期日勾選 (可複選)">到期日${can.length && on < can.length ? `<small>${new Set(can.filter(l => l.on).map(l => l.expiry)).size}/${new Set(can.map(l => l.expiry)).size}</small>` : ''}<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg></button>`;
}
const expPop = document.createElement('div');
expPop.className = 'po-exppop'; expPop.hidden = true;
document.body.appendChild(expPop);
function drawExpPop() {
  const can = expCan();
  if (!can.length) { expPop.hidden = true; return; }
  const days = [...new Set(can.map(l => l.expiry))].sort();
  expPop.innerHTML = `<div class="po-exppop-act"><button type="button" data-expall="1">全部勾選</button><button type="button" data-expall="0">全部取消</button></div>`
    + days.map(d => {
      const g = can.filter(l => l.expiry === d), n = g.filter(l => l.on).length;
      return `<label><input type="checkbox" data-expday="${d}" ${n === g.length ? 'checked' : ''} data-ind="${n > 0 && n < g.length ? 1 : ''}"><span>${d.replace(/-/g, '')} (${WEEK[parseDay(d).getDay()]})</span><small>${n < g.length && n ? `${n}/` : ''}${g.length} 筆</small></label>`;
    }).join('');
  for (const b of expPop.querySelectorAll('[data-ind="1"]')) b.indeterminate = true;
}
function openExpPop(btn) {
  if (!expPop.hidden) { expPop.hidden = true; return; }
  drawExpPop(); expPop.hidden = false;
  const r = btn.getBoundingClientRect(), w = expPop.offsetWidth;
  expPop.style.left = Math.max(8, Math.min(r.left, innerWidth - w - 8)) + 'px';
  expPop.style.top = r.bottom + 6 + 'px';
}
expPop.addEventListener('click', e => e.stopPropagation());
expPop.addEventListener('change', e => {
  const d = e.target.dataset.expday;
  if (d) for (const l of expCan()) if (l.expiry === d) setOv(l.key, { on: e.target.checked ? null : false });
  hover = null; render(); drawExpPop();
});
expPop.addEventListener('click', e => {
  const b = e.target.closest('[data-expall]');
  if (!b) return;
  for (const l of expCan()) setOv(l.key, { on: b.dataset.expall === '1' ? null : false });
  hover = null; render(); drawExpPop();
});
document.addEventListener('click', () => { expPop.hidden = true; });
document.addEventListener('keydown', e => { if (e.key === 'Escape') expPop.hidden = true; });
addEventListener('scroll', e => { if (!expPop.contains(e.target)) expPop.hidden = true; }, true);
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
      <span class="mut">· 淨權利金${net > 0 ? '支出' : '收入'} ${fmt(Math.abs(net))} 點 · 到期最大獲利 <b class="${cls(Math.max(...ys))}">${sgn(Math.max(...ys))}</b> / 最大損失 <b class="${cls(Math.min(...ys))}">${sgn(Math.min(...ys))}</b></span>${kind[2]}</td></tr>` });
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
  const inp = (f, v, step, w) => f === 'expiry'
    // 到期日：可手動輸入任何日期 (國定假日、連假順延時用)；旁邊的月曆按鈕只能選商品的到期日
    ? `<span class="po-dateinp" style="width:${w}px"><input type="text" data-m="${i}" data-f="expiry" value="${esc(v ?? '')}" placeholder="YYYY-MM-DD" maxlength="10" title="可直接輸入日期 (YYYY-MM-DD)"><button type="button" class="po-datebtn" data-cal="${i}" title="從到期日月曆選擇" aria-label="開啟到期日月曆"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/></svg></button></span>`
    : `<input type="number" data-m="${i}" data-f="${f}" value="${esc(v ?? '')}" ${step ? `step="${step}"` : ''} style="width:${w}px">`;
  const days = Math.round((parseDay(l.expiry) - P.t0) / DAY), pl = legPnl(l, P.S, P.t0);
  return `<tr class="po-manual ${l.on ? '' : 'off'}"><td><input type="checkbox" data-on="${esc(l.key)}" ${l.on ? 'checked' : ''} aria-label="納入曲線"></td>
    <td class="po-code"><b>假設部位 <button type="button" class="po-mini" data-del="${i}" title="刪除這個假設部位">刪除</button></b><small>乘數 ${inp('mult', l.mult, 1, 56)}</small></td>
    <td>${sel('kind', [['call', 'Call'], ['put', 'Put'], ['fut', 'Futures']], l.kind)}</td>
    <td>${sel('side', [['Buy', 'Buy'], ['Sell', 'Sell']], l.side)}</td><td class="n">${inp('qty', l.qty, 1, 54)}</td>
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
  const rows = legs.filter(inTab);
  // 表頭核取方塊：全選／取消全選目前分頁裡可以畫的部位 (股票等不能畫的略過)
  const can = rows.filter(l => l.plot), on = can.filter(l => l.on).length;
  $('poLegs').innerHTML = `<table><thead><tr><th><input type="checkbox" id="poAll" data-all="1" ${can.length && on === can.length ? 'checked' : ''} ${can.length ? '' : 'disabled'} aria-label="全選／取消全選" title="全選／取消全選 (目前分頁)"></th><th>商品</th><th>類別</th><th>買賣</th><th class="n">口數</th><th class="n">履約價</th><th>${expHeadHtml()}</th><th class="n">進場價</th><th class="n" title="BS 理論價 (估價日、標的價 S)；期貨為理論價">理論價</th><th class="n" title="期交所 Delta 值 (所選資料日期)，可手動覆寫">Δ</th><th class="n" title="空白時用 Δ 反推的 IV，再空白用預設 σ">IV %</th><th class="n" title="估價日、標的價 S 的模型損益 (股票為 API 未實現損益)">損益</th></tr></thead><tbody>${groupRows(rows).map(l => {
    if (l.header) return l.header;
    if (l.manual) return manualRow(l);
    const [kc, kt] = KIND[l.kind] || ['stk', l.kind];
    if (l.kind === 'stk') return `<tr><td></td><td class="po-code"><b>${esc(l.code)}</b><small>${esc(l.name || '')}</small></td><td><span class="po-kind stk">${kt}</span></td><td class="${l.side === 'Buy' ? 'up' : 'down'}">${l.side === 'Buy' ? 'Buy' : 'Sell'}</td><td class="n">${fmt(l.qty)} 股</td><td class="n mut">—</td><td class="mut">—</td><td class="n">${fmt(l.entry, 2)}</td><td class="n" title="API 現價">${fmt(l.last, 2)}</td><td class="n mut">—</td><td class="n mut">—</td><td class="n ${cls(l.pnl)}">${sgn(l.pnl)}</td></tr>`;
    const days = Math.round((parseDay(l.expiry) - P.t0) / DAY), nm = splitName(l);
    const val = l.plot ? legValue(l, P.S, P.t0) : null, pl = l.plot ? legPnl(l, P.S, P.t0) : l.pnl;
    const note = l.plot ? '' : '<span class="po-expired" title="標的不是加權指數，不納入曲線">非臺指</span>';
    return `<tr class="${l.on ? '' : 'off'}"><td><input type="checkbox" data-on="${esc(l.key)}" ${l.on ? 'checked' : ''} ${l.plot ? '' : 'disabled'} aria-label="納入曲線"></td>
      <td class="po-code"><b>${esc(nm.head || l.code)}${note}</b><small>${[nm.prod, l.code, l.last ? `現價 ${fmt(l.last, isOpt(l) ? 1 : 0)}` : ''].filter(Boolean).map(esc).join(' ')}</small></td><td><span class="po-kind ${kc}">${kt}</span></td>
      <td class="${l.side === 'Buy' ? 'up' : 'down'}">${l.side === 'Buy' ? 'Buy' : 'Sell'}</td><td class="n">${fmt(l.qty)}</td>
      <td class="n">${fmt(l.strike)}</td><td class="po-exp">${esc(String(l.expiry).slice(5).replace('-', '/'))}<small>${days >= 0 ? days + ' 天' : ''}</small>${days < 0 ? '<span class="po-expired">已到期</span>' : ''}</td>
      <td class="n">${fmt(l.entry, isOpt(l) ? 1 : 0)}</td><td class="n">${val == null ? '—' : fmt(val, l.kind === 'fut' ? 0 : 1)}</td>
      ${l.plot ? greekCells(l) : '<td class="n mut">—</td><td class="n mut">—</td>'}<td class="n ${cls(pl)}">${pl == null ? '—' : sgn(pl)}</td></tr>`;
  }).join('')}</tbody></table>`;
  $('poAll').indeterminate = on > 0 && on < can.length;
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
  const lo = P.S * Math.max(.01, 1 - P.span), hi = P.S * (1 + P.span), n = 240, xs = Array.from({ length: n + 1 }, (_, i) => lo + (hi - lo) * i / n);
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
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${C.muted}" font-size="14">${!(P.S > 0) && legs.length ? '請輸入標的價 S' : legs.some(l => l.plot) ? (tab === 'stk' ? '股票分頁不畫獲利曲線 (切到全部、期貨或選擇權)' : st.kind && st.kind !== 'all' ? `沒有勾選的「${KINDS[st.kind]}」部位` : '沒有勾選的期貨或選擇權部位') : '查詢庫存後顯示獲利曲線'}</text>`;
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
  // 標的價 S 與損益兩平點的文字不畫在圖上 (會被曲線擋住)：滑鼠移到線或點上時才顯示在提示中
  const nearS = hover !== null && hover < xs.length && Math.abs(X(xs[hover]) - X(P.S)) <= 6;
  g += `<line x1="${X(P.S)}" x2="${X(P.S)}" y1="${m.t}" y2="${m.t + ih}" stroke="${C.accent}" stroke-width="${nearS ? 2.5 : 1}" stroke-dasharray="3 4"/>`;
  const path = ys => 'M' + ys.map((y, i) => `${X(xs[i]).toFixed(1)},${Y(y).toFixed(1)}`).join('L');
  const style = { daily: c => `stroke="${C.accent}" stroke-width="1" opacity="${(.12 + .25 * (1 - c.t)).toFixed(2)}"`, expiry: () => `stroke="${C.muted}" stroke-width="1.6" stroke-dasharray="6 4"`, final: () => `stroke="${C.ink}" stroke-width="2.4"`, t0: () => `stroke="${C.accent}" stroke-width="2.2"`, sel: () => `stroke="${C.warn}" stroke-width="2.4"` };
  for (const c of out) g += `<path d="${path(c.ys)}" fill="none" ${style[c.kind](c)}/>`;
  const sel = out.find(c => c.kind === 'sel');
  const be = [];
  for (let i = 1; i < xs.length; i++) { const a = sel.ys[i - 1], b = sel.ys[i]; if (a * b < 0) { const x = xs[i - 1] + (xs[i] - xs[i - 1]) * (-a / (b - a)); be.push(x); g += `<circle cx="${X(x)}" cy="${Y(0)}" r="4.5" fill="${C.warn}" stroke="${C.surface}" stroke-width="2"/>`; } }
  if (hover !== null && hover < xs.length) { const i = hover; g += `<line x1="${X(xs[i])}" x2="${X(xs[i])}" y1="${m.t}" y2="${m.t + ih}" stroke="${C.muted}"/>`; g += `<circle cx="${X(xs[i])}" cy="${Y(sel.ys[i])}" r="4" fill="${C.warn}" stroke="${C.surface}" stroke-width="2"/>`; }
  svg.innerHTML = g;
  geo = { xs, out, m, iw, W, X, be };
  $('poLegend').innerHTML = out.filter(c => c.kind !== 'daily').map(c => `<span><i class="${c.kind === 'expiry' ? 'dash' : ''}" style="border-color:${color(c)}"></i>${c.label}</span>`).join('') + ($('poDaily').checked ? `<span><i style="border-color:${C.accent};opacity:.35"></i>每日 (交易日)</span>` : '');
}
$('poChart').addEventListener('mousemove', e => {
  if (!geo) return;
  const r = $('poChart').getBoundingClientRect(), x = e.clientX - r.left, { xs, out, m, iw, W, X, be } = geo;
  if (x < m.l || x > W - m.r) { hideTip(); return; }
  const i = Math.round((x - m.l) / iw * (xs.length - 1));
  if (i !== hover) { hover = i; drawChart(); }
  const t = $('poTip'); t.hidden = false;
  // 模擬日當天：每個勾選、還沒到期的商品各自的預期損益 + 合計 (各到期日的曲線由每日曲線呈現，不另列)
  const d = selDate(), rows = active().filter(l => alive(l, d)).map(l => ({ l, v: legPnl(l, xs[i], d) }));
  const tot = rows.reduce((a, r) => a + r.v, 0);
  const refs = (Math.abs(x - X(P.S)) <= 6 ? `<div style="color:${G.colors().accent}"><b>標的價 S ${fmt(P.S)}</b></div>` : '')
    + be.filter(v => Math.abs(x - X(v)) <= 6).map(v => `<div style="color:${G.colors().warn}"><b>損益兩平點 ${fmt(v)}</b></div>`).join('');
  t.innerHTML = refs + `<strong>結算價 ${fmt(xs[i])} (${sgn((xs[i] / P.S - 1) * 100, 1)}%) · 模擬日 ${md(d)}</strong>`
    + rows.map(({ l, v }) => `<div><span>${esc(tipName(l))} <small class="mut">${l.side === 'Buy' ? 'Buy' : 'Sell'} ${fmt(l.qty)}</small></span><b class="${cls(v)}">${sgn(v)}</b></div>`).join('')
    + `<div class="po-tip-tot"><span>合計</span><b class="${cls(tot)}">${sgn(tot)}</b></div>`;
  t.style.left = Math.min(x + 14, W - t.offsetWidth - 6) + 'px'; t.style.top = Math.max(6, e.clientY - r.top - t.offsetHeight - 10) + 'px';
});
// 浮動提示的商品名稱：API 部位用交易所命名 (202701 40000C、小型台指12)；假設部位用到期日 + 履約價
function tipName(l) {
  if (!l.manual) return splitName(l).head || l.code;
  const ex = String(l.expiry).slice(5).replace('-', '/');
  return l.kind === 'fut' ? `假設 期貨 ${ex}` : `假設 ${ex} ${+l.strike}${l.kind === 'call' ? 'C' : 'P'}`;
}
function hideTip() { $('poTip').hidden = true; if (hover !== null) { hover = null; drawChart(); } }
$('poChart').addEventListener('mouseleave', hideTip);

// ------------------------------------------------------------ 統計與 Greeks (數值微分)
function renderStats() {
  if (!active().length || !(P.S > 0)) { $('poStats').innerHTML = ''; return; }
  const S = P.S, d = selDate(), h = S * .001, v0 = pnl(S, d);
  const delta = (pnl(S + h, d) - pnl(S - h, d)) / (2 * h), gamma = (pnl(S + h, d) - 2 * v0 + pnl(S - h, d)) / (h * h);
  const theta = pnl(S, new Date(d.getTime() + DAY), 0, d) - v0, vega = pnl(S, d, .01) - v0;
  const fin = lastExpiry(), lo = S * Math.max(.01, 1 - P.span), xs = Array.from({ length: 401 }, (_, i) => lo + (S * (1 + P.span) - lo) * i / 400), ys = xs.map(x => pnl(x, fin));
  const mi = ys.indexOf(Math.min(...ys)), ma = ys.indexOf(Math.max(...ys));
  const tDelta = active().reduce((a, l) => a + dir(l) * l.qty * l.mult * (l.kind === 'fut' ? 1 : (legDelta(l) ?? 0)), 0);
  const items = [['模擬日損益 @S', sgn(v0), cls(v0)], ['到期最大損失', sgn(ys[mi]), cls(ys[mi]), `@ ${fmt(xs[mi])} · ${md(fin)} 到期`], ['到期最大獲利', sgn(ys[ma]), cls(ys[ma]), `@ ${fmt(xs[ma])} · ${md(fin)} 到期`],
    ['Delta (元/點)', fmt(delta, 1), '', 'BS 模型'], ['Δ 期交所 (元/點)', P.ddate ? fmt(tDelta, 1) : '—', '', P.ddate ? `${P.ddate.slice(5).replace('-', '/')} 資料` : '尚無資料'],
    ['Gamma (元/點²)', fmt(gamma, 3), ''], ['Theta (元/日)', sgn(theta), cls(theta)], ['Vega (元/1% σ)', sgn(vega), cls(vega)]];
  // 損益兩平點：模擬日曲線 (圖上黃線) 穿過 0 的標的價，多個用「/」隔開
  //   取樣點與圖相同 (curves() 的 241 點，同一個範圍)，數字才會跟圖上標的一致
  const bx = Array.from({ length: 241 }, (_, i) => lo + (S * (1 + P.span) - lo) * i / 240), by = bx.map(x => pnl(x, d)), be = [];
  for (let i = 1; i < bx.length; i++) { const a = by[i - 1], b = by[i]; if (a * b < 0) be.push(bx[i - 1] + (bx[i] - bx[i - 1]) * (-a / (b - a))); }
  items.push(['損益兩平點', be.length ? be.map(x => fmt(x)).join(' / ') : '—', 'po-be', `模擬日 ${md(d)}${be.length ? '' : ' · 無'}`]);
  $('poStats').innerHTML = items.map(([k, v, c, s]) => `<div><small>${k}</small><b class="${c}">${v}</b>${s ? `<small>${s}</small>` : ''}</div>`).join('');
  fitStats();
}
// 數值太長 (例如多個損益兩平點) 時等比例縮小字級，不超出小卡
function fitStats() {
  for (const b of $('poStats').querySelectorAll('b')) {
    b.style.fontSize = '';
    if (b.scrollWidth > b.clientWidth + 1) b.style.fontSize = Math.max(9, 17 * b.clientWidth / b.scrollWidth).toFixed(1) + 'px';
  }
}
new ResizeObserver(() => fitStats()).observe($('poStats'));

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
  let day = firstExpiryDay(maxDay);
  if (st.dayDate) { const n = Math.round((parseDay(st.dayDate) - P.t0) / DAY); if (n >= 0 && n <= maxDay) day = n; }
  $('poDay').value = day;
  const d = selDate(), toNext = expiries().find(e => e >= d);
  // 模擬日當天還沒到期、會畫進曲線的部位數 (已到期的不算)
  const left = active().filter(l => alive(l, d)).length;
  $('poDayLabel').textContent = `${md(d)} (${WEEK[d.getDay()]}) T+${$('poDay').value}` + (toNext ? ` · 距 ${isoDay(toNext)} ${Math.round((toNext - d) / DAY)} 天` : '') + (active().length ? ` · 共 ${left} 筆` : '');
  renderLegs(); renderLast(); drawChart(); renderStats(); renderMatrix();
}

// ------------------------------------------------------------ 假設部位到期日月曆 (只能選商品到期日)
// 期貨：每月第三個星期三；選擇權：每週三、週五。另把期交所 Delta 表列出的實際到期日 (遇假日順延) 也算合法
//   (月選 = 期貨同日，所以 6 碼月份代號的到期日也給期貨用)
function tableExpDays(kind) {
  const out = new Set();
  for (const d of Object.values(DT)) for (const e of d?.expiries || []) if (kind !== 'fut' || /^\d{6}$/.test(String(e.code || ''))) out.add(e.expiry);
  return out;
}
function isExpDay(kind, iso) {
  const d = parseDay(iso), w = d.getDay();
  if (Number.isNaN(w)) return false;
  if (tableExpDays(kind).has(iso)) return true;
  return kind === 'fut' ? w === 3 && d.getDate() >= 15 && d.getDate() <= 21 : w === 3 || w === 5;
}
function nextExpDay(kind, iso) {
  let d = parseDay(iso);
  if (Number.isNaN(d.getTime())) d = new Date(P.t0);
  for (let i = 0; i < 62; i++, d = new Date(d.getTime() + DAY)) if (isExpDay(kind, isoDay(d))) return isoDay(d);
  return iso;
}
const cal = document.createElement('div');
cal.className = 'po-cal'; cal.hidden = true;
document.body.appendChild(cal);
let calLeg = -1, calMonth = null;
function openCal(btn) {
  const i = +btn.dataset.cal, leg = acctOf('manual', [])[i];
  if (!leg) return;
  if (!cal.hidden && calLeg === i) { closeCal(); return; }
  calLeg = i;
  const cur = leg.expiry ? parseDay(leg.expiry) : new Date(P.t0);
  calMonth = new Date(cur.getFullYear(), cur.getMonth(), 1);
  drawCal();
  cal.hidden = false;
  const r = btn.getBoundingClientRect(), w = cal.offsetWidth, h = cal.offsetHeight;
  cal.style.left = Math.max(8, Math.min(r.left, innerWidth - w - 8)) + 'px';
  cal.style.top = (r.bottom + 6 + h > innerHeight && r.top - 6 - h > 0 ? r.top - 6 - h : r.bottom + 6) + 'px';
}
function closeCal() { cal.hidden = true; calLeg = -1; }
function drawCal() {
  const leg = acctOf('manual', [])[calLeg];
  if (!leg) { closeCal(); return; }
  const y = calMonth.getFullYear(), m = calMonth.getMonth(), first = new Date(y, m, 1), n = new Date(y, m + 1, 0).getDate();
  const t0 = isoDay(P.t0), cells = [];
  for (let k = 0; k < first.getDay(); k++) cells.push('<span></span>');
  for (let dd = 1; dd <= n; dd++) {
    const iso = isoDay(new Date(y, m, dd)), ok = isExpDay(leg.kind, iso);
    cells.push(`<button type="button" ${ok ? `data-day="${iso}"` : 'disabled'} class="${iso === leg.expiry ? 'sel' : ''} ${iso === t0 ? 'today' : ''}"${ok ? '' : ' title="非到期日"'}>${dd}</button>`);
  }
  cal.innerHTML = `<div class="po-cal-head"><button type="button" data-mv="-1" aria-label="上個月">‹</button><b>${y} 年 ${m + 1} 月</b><button type="button" data-mv="1" aria-label="下個月">›</button></div>
    <div class="po-cal-grid">${[...WEEK].map(w => `<i>${w}</i>`).join('')}${cells.join('')}</div>
    <div class="po-cal-note">${leg.kind === 'fut' ? '期貨：每月第三個星期三' : '選擇權：每週三、週五'}</div>`;
}
cal.addEventListener('click', e => {
  e.stopPropagation();
  const mv = e.target.closest('[data-mv]'), day = e.target.closest('[data-day]');
  if (mv) { calMonth = new Date(calMonth.getFullYear(), calMonth.getMonth() + +mv.dataset.mv, 1); drawCal(); }
  else if (day) {
    const leg = acctOf('manual', [])[calLeg];
    if (leg) { leg.expiry = day.dataset.day; save(); render(); }
    closeCal();
  }
});
document.addEventListener('click', () => { if (!cal.hidden) closeCal(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !cal.hidden) closeCal(); });
addEventListener('scroll', () => { if (!cal.hidden) closeCal(); }, true);

// ------------------------------------------------------------ 事件
$('poQuery').onclick = query;
$('poAdd').onclick = () => {
  const list = acctOf('manual', []);
  readParams();
  const exp = (legs.find(isOpt) || {}).expiry || DT[P.ddate]?.expiries.find(e => e.expiry >= isoDay(P.t0))?.expiry || isoDay(new Date(P.t0.getTime() + 7 * DAY));
  list.push({ kind: 'call', side: 'Buy', qty: 1, strike: Math.round((P.S || 20000) / 100) * 100 + 500, expiry: isExpDay('call', exp) ? exp : nextExpDay('call', exp), entry: 100, mult: 50 });
  save(); render();
};
$('poTabs').onclick = e => { const b = e.target.closest('[data-k]'); if (b) { tab = st.tab = b.dataset.k; save(); render(); } };
$('poScope').onclick = e => { const b = e.target.closest('[data-s]'); if (b) { scope = st.scope = b.dataset.s; save(); render(); } };
$('poLegs').onclick = e => {
  const cb = e.target.closest('[data-cal]');
  if (cb) { e.stopPropagation(); openCal(cb); return; }
  const eh = e.target.closest('[data-exphead]');
  if (eh) { e.stopPropagation(); openExpPop(eh); return; }
  // 點商品列任何非輸入元件 = 切換該列勾選 (點第二次取消)；選取文字時不切換
  const tr = e.target.closest('tbody tr');
  if (tr && !e.target.closest('input,select,button,textarea,a,label') && !String(getSelection?.() || '')) {
    const box = tr.querySelector('input[data-on]:not(:disabled)');
    if (box) { box.click(); return; }
  }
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
  if (d.all !== undefined) {
    for (const l of legs.filter(l => l.plot && inTab(l))) setOv(l.key, { on: t.checked ? null : false });
  } else if (d.on !== undefined) setOv(d.on, { on: t.checked ? null : false });
  else if (d.delta !== undefined) { const v = parseFloat(t.value); setOv(d.delta, { delta: Number.isFinite(v) && Math.abs(v) <= 1 ? v : null }); }
  else if (d.iv !== undefined) { const v = parseFloat(t.value); setOv(d.iv, { iv: v > 0 ? v : null }); }
  else if (d.m !== undefined) {
    const leg = acctOf('manual', [])[+d.m];
    if (!leg) return;
    if (d.f === 'expiry') {
      // 手動輸入：接受 2027-1-6、2027/01/06、20270106，不合法就還原
      const m = /^(\d{4})[-/.]?(\d{1,2})[-/.]?(\d{1,2})$/.exec(t.value.trim());
      const dt = m && new Date(+m[1], +m[2] - 1, +m[3]);
      if (!dt || dt.getMonth() !== +m[2] - 1) { t.value = leg.expiry || ''; toast('日期格式不對，請輸入 YYYY-MM-DD', true); return; }
      leg.expiry = isoDay(dt);
      save(); render(); return;
    }
    leg[d.f] = ['qty', 'strike', 'entry', 'mult'].includes(d.f) ? (+t.value || 0) : t.value;
    // 換種類後到期日不合規則 (例如選擇權週五 → 期貨) 就移到之後最近的合法到期日
    if (d.f === 'kind' && leg.expiry && !isExpDay(leg.kind, leg.expiry)) leg.expiry = nextExpDay(leg.kind, leg.expiry);
    save();
  } else return;
  render();
};
$('poSpotSrc').onchange = () => { st.spotSrc = $('poSpotSrc').value; const v = spotFrom(st.spotSrc); if (v) $('poSpot').value = Math.round(v); st.S = +$('poSpot').value || 0; save(); render(); };
$('poSpot').oninput = () => { st.spotSrc = 'manual'; st.S = +$('poSpot').value || 0; $('poSpotSrc').value = 'manual'; save(); render(); };
const bindNum = (id, key) => $(id).addEventListener('input', () => { st[key] = +$(id).value; save(); render(); });
// X 軸範圍：滑桿與輸入框同步 (1~100%)
$('poSpan').addEventListener('input', () => { st.span = +$('poSpan').value; $('poSpanNum').value = st.span; save(); render(); });
$('poSpanNum').addEventListener('change', () => {
  const v = Math.round(Math.min(100, Math.max(1, +$('poSpanNum').value || DEF.span)));
  st.span = v; $('poSpanNum').value = v; $('poSpan').value = v; save(); render();
});
bindNum('poVol', 'vol'); bindNum('poRate', 'rate'); bindNum('poDivy', 'divy');
// 拖到第一個到期日就回到「預設」，之後部位到期日變動時會跟著移動
$('poDay').addEventListener('input', () => {
  const n = +$('poDay').value;
  st.dayDate = n === firstExpiryDay(+$('poDay').max) ? '' : isoDay(new Date(P.t0.getTime() + n * DAY));
  save(); render();
});
$('poEval').addEventListener('input', () => { st.evalDate = $('poEval').value; save(); render(); });
$('poDaily').onchange = () => { st.daily = $('poDaily').checked; save(); render(); };
$('poKind').onchange = () => { st.kind = $('poKind').value; hover = null; save(); render(); };
$('poUseDelta').onchange = () => { st.useDelta = $('poUseDelta').checked; save(); render(); };
$('poDeltaDate').onchange = () => { st.deltaDate = $('poDeltaDate').value === dates[0]?.date ? '' : $('poDeltaDate').value; save(); render(); };
$('poModelBox').addEventListener('toggle', () => { st.modelOpen = $('poModelBox').open; save(); });
// 每日損益推算：預設收合，展開狀態記在偏好
$('poMatBox').addEventListener('toggle', () => { st.matrixOpen = $('poMatBox').open; save(); });
$('accounts').addEventListener('change', () => { data = null; dataAcct = ''; hover = null; if (visible) render(); else renderLast(); });
G.onTheme(() => { if (visible) render(); });
new ResizeObserver(() => { if (visible) drawChart(); }).observe($('poChartBox'));

// ------------------------------------------------------------ 初始值
function initControls() {
  $('poSpot').value = st.S || '';
  $('poVol').value = st.vol; $('poRate').value = st.rate; $('poDivy').value = st.divy; $('poSpan').value = st.span; $('poSpanNum').value = st.span;
  $('poDaily').checked = st.daily !== false; $('poUseDelta').checked = st.useDelta !== false;
  $('poEval').value = st.evalDate && st.evalDate >= isoDay(today()) ? st.evalDate : isoDay(today());
  $('poKind').value = KINDS[st.kind] ? st.kind : 'all';
  $('poModelBox').open = !!st.modelOpen;
  $('poMatBox').open = !!st.matrixOpen;
}
$('navPayoff').textContent = '手動查詢庫存 · BS 模型';

function show() { loadPrefs(); visible = true; loadDates(true); loadLast(); render(); }
function hide() { visible = false; $('poTip').hidden = true; }
G.registerPage('payoff', { el: root, show, hide });
};
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', payoffBoot); else payoffBoot();
