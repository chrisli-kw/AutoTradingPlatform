// ④ 出場分析：以「出場」為單位，看出場前回吐多少、出場後行情又走了多少
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api } = G;

const HELP = {
  features: '比較「某類出場時機」與「適時」出場，在出場決策那根 K 棒（出場時已知的最後一根）的特徵差異，用來找更好的出場訊號。\n'
    + '範圍：跟著左側篩選；在上方「出場條件 · 出場層級」表點某個出場條件就只看該條件（再點一次取消）。\n\n'
    + '欄位：兩組中位數、適時組 P10／P90、組間差異（(比較組中位數 − 適時中位數) ÷ 合併標準差，絕對值越大越能區分）、'
    + '比較組落在適時組 P10～P90 的比例（越低代表越容易分辨）。依組間差異絕對值排序，最多 15 個。\n\n'
    + '解讀：例如「太晚」組的某個動能特徵明顯偏低、且多半落在適時組範圍外，就可以假設「該特徵轉弱時應提早出場」。'
    + '這只是線索：特徵多、筆數少時極端值常是巧合；要先寫成條件，在全部交易與滾動評估上驗證。',
  rules: '把每筆持倉的逐棒帳面損益換成替代出場規則重算，與實際出場比較。\n'
    + '・固定停利：每口獲利 ≥ X 點出場。\n・固定停損：每口虧損 ≥ X 點出場。\n・移動停利：每口損益自持倉期間高點回落 ≥ X 點出場。\n'
    + '・保本：每口獲利曾 ≥ X 點後，回到 0 以下就出場。\n・時間停損：持倉第 X 根 K 棒收盤仍未獲利就出場。\n\n'
    + '模擬範圍：提早出場會連帶取消之後的加碼，加碼多的策略因此常顯得「任何規則都比較差」；切到「只看沒有加碼的持倉」可單獨看出場規則本身的效果。\n\n'
    + '假設：K 棒收盤判斷並以收盤價近似成交（策略只在開盤決策）；沒觸發維持實際結果；提早出場後的加碼不會發生。\n\n'
    + '驗證：依進場時間前 70% 為樣本內、後 30% 為樣本外。「樣本內最佳」是只看樣本內挑出的參數，看它在樣本外的差異是否仍為正。'
    + '只在全期最佳、樣本外變差的參數是過度最佳化。\n\n'
    + '解讀：看曲線是否「一整段都為正」而不是只有單一尖峰；觸發% 很低的參數影響有限。實際採用前，請寫回策略並跑一次完整回測與滾動評估。',
  conditions: '每個出場條件一列，彙總由該條件觸發的出場（分批出場的每一批各算一次）。停利與停損是兩組各自編號的條件，同一編號（例如停利 c8 與停損 c8）是不同條件，分開列出；上方「出場類型」可只看停利或停損。跟著左側「全部／獲利／虧損」與欄位條件篩選，依出場損益由小到大排序（最虧在上）。\n\n'
    + '欄位：出場次數、口數、勝率%（該批出場損益 > 0）、出場損益（加總）；以下皆為「每口」的中位數：\n'
    + '・回吐/口：出場前可達最佳價（K 棒收盤）到出場價的差距。\n'
    + '・回吐比例%：回吐 ÷ 進場後可達獲利；超過 100% 代表由盈轉虧，出場前從未獲利的不計。\n'
    + '・出場後順向/口：出場後 N 根 K 棒內，收盤價往原方向最多再走多少。\n'
    + '・出場後逆向/口：出場後 N 根 K 棒內，收盤價往反方向最多走多少。\n'
    + '・出場後淨變化/口：第 N 根收盤相對出場價（正 = 出場後續往原方向）。\n'
    + '・太早%／太晚%／吐回後續行%／適時%：出場時機分類的比例（規則見「出場列表」的「?」）。\n\n'
    + '解讀：\n・停利類條件「出場後順向」大、太早% 高 → 停利太近，可放寬或改移動停利。\n'
    + '・停損類條件「出場後順向」大、常回頭 → 停損太緊，被洗出場。\n'
    + '・回吐比例高、太晚% 高 → 出場訊號太慢，該提早保護獲利。\n'
    + '・吐回後續行% 高 → 先吐回、出在回檔低點後行情又續行：移動停利太鬆又太敏感，考慮依波動調整距離。\n'
    + '・出場後逆向大、淨變化為負 → 這個條件出得對。\n・出場次數很少的列只能參考。',
  list: '一筆出場一列：同一持倉、同一時間、同一出場條件的平倉合成一筆。點欄位標題可排序，點任一列在下方檢視該筆。\n\n'
    + '出場時機規則（門檻在上方調整）：\n'
    + '・太早：出場後 N 根內，收盤往原方向再走了 ≥ 出場價 × 太早門檻%，而且大於往反方向的幅度。\n'
    + '・太晚：出場時已吐回 ≥ 太晚門檻% 的可達獲利。\n'
    + '・吐回後續行：同時符合太早與太晚（先吐回，出場後又續行）。\n'
    + '・適時：以上皆非。\n\n'
    + '下方圖表：灰帶為 K 棒高低，線為收盤；▲ 為進場、▼ 為出場，虛線為進場均價、出場均價與出場前最佳價（滑鼠移到虛線上顯示名稱與價格），垂直虛線右側是出場後的觀察區間。\n\n'
    + '解讀：依「出場後順向/口」或「回吐/口」排序，挑最極端的幾筆點開，看出場當下的 K 棒型態，找出更好的出場時點或訊號。',
};

function render(host, ctx) {
  TR.market.replaceChildren();
  host.innerHTML = '<p class="tr-info">計算出場中…（第一次載入 K 棒約需數秒）</p>';
  const state = { removed: false };
  const params = { exit: TR.get('exit', null), unit: TR.get('posUnit', '金額'), horizon: TR.get('exitHorizon', 20),
    early: TR.get('exitEarly', 0.2), late: TR.get('exitLate', 50), kind: TR.get('exitKind', '全部') };
  api('/api/trades/exits', { method: 'POST', body: TR.body(params) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    host.replaceChildren();
    if (r.caption_only) { host.append(TR.el(`<p class="tr-cap">${esc(r.caption_only)}</p>`)); return; }
    if (r.info) { host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`)); return; }
    host.append(TR.el(`<p class="tr-cap">${esc(r.caption)}</p>`));
    const controls = TR.el('<div class="tr-exitctl"></div>');
    const unit = TR.el('<div class="tr-range"><span class="tr-label">損益單位</span></div>');
    unit.append(TR.radio(['金額', '點數'], r.unit, v => { TR.set('posUnit', v); TR.refreshView(); }, '損益單位'));
    const horizon = TR.el(`<div class="tr-range"><span class="tr-label">出場後觀察（${esc(r.scale || '')} K 棒）</span></div>`);
    horizon.append(TR.radio(r.horizons.map(n => `${n} 根`), `${r.horizon} 根`, v => { TR.set('exitHorizon', parseInt(v, 10)); TR.refreshView(); }, '出場後觀察 K 棒數'));
    const kind = TR.el('<div class="tr-range"><span class="tr-label">出場類型</span></div>');
    kind.append(TR.radio(r.kinds, r.kind, v => { TR.set('exitKind', v); TR.refreshView(); }, '出場類型'));
    controls.append(kind, unit, horizon,
      TR.number('太早門檻（% 出場價）', r.early, v => { TR.set('exitEarly', v); TR.refreshView(); }, { min: 0, max: 10, step: 0.05, attr: 'early',
        help: '出場後收盤往原方向再走 ≥ 出場價 × 此 %（且大於反向幅度）即判為太早。' }),
      TR.number('太晚門檻（% 回吐）', r.late, v => { TR.set('exitLate', v); TR.refreshView(); }, { min: 1, max: 100, step: 5, attr: 'late',
        help: '出場時已吐回 ≥ 此 % 的進場後可達獲利即判為太晚。' }));
    host.append(controls);
    const cond = TR.el(`<section class="tr-box"><h3>出場條件 · 出場層級${G.ddHelp(HELP.conditions, '出場條件 · 出場層級說明')}</h3><div></div></section>`);
    const condCol = r.conditions.columns ? r.conditions.columns.indexOf('出場條件') : -1;
    const condNames = condCol < 0 ? [] : r.conditions.rows.map(row => row[condCol]);
    let condition = condNames.includes(TR.get('exitCond', null)) ? TR.get('exitCond', null) : null;
    const features = TR.details('exitFeatures', '出場當下特徵比較', false), rules = TR.details('exitRules', '替代出場規則模擬', false);
    const loadFeatures = () => featureSection(features, params, condition, ctx, state);
    TR.simpleTable(cond.lastElementChild, r.conditions, 'exitConditions', { maxHeight: 360, selectable: condCol >= 0,
      selected: condition === null ? [] : [condNames.indexOf(condition)],
      onSelect: picked => { condition = picked.length ? condNames[picked[0]] : null; TR.set('exitCond', condition); if (features.open) loadFeatures(); } });
    if (condCol >= 0) cond.querySelector('h3').insertAdjacentHTML('beforeend', ' <span class="tr-cap">· 點選條件可限定下方「出場當下特徵比較」</span>');
    const list = TR.el(`<section class="tr-box"><h3>出場列表 · ${G.fmt(r.count)} 筆${G.ddHelp(HELP.list, '出場列表說明')}</h3><div></div></section>`);
    const idCol = r.list.columns ? r.list.columns.indexOf('出場編號') : -1;
    const current = idCol < 0 ? -1 : r.list.rows.findIndex(row => row[idCol] === r.exit);
    if (r.exit) list.querySelector('h3').insertAdjacentHTML('beforeend', ` <span class="tr-cap">· 點選列即在下方檢視該筆出場（目前 #${esc(r.exit)}）</span>`);
    TR.simpleTable(list.lastElementChild, r.list, 'exitList', { maxHeight: 300, selectable: idCol >= 0, selected: current >= 0 ? [current] : [],
      onSelect: picked => { TR.set('exit', picked.length ? r.list.rows[picked[0]][idCol] : r.exit); TR.refreshView(); } });
    host.append(cond, list);
    lazy(features, loadFeatures); lazy(rules, () => rulesSection(rules, params, ctx, state));
    if (!r.exit) { host.append(features, rules); return; }
    if (r.exit !== TR.get('exit', null)) TR.set('exit', r.exit);
    requestAnimationFrame(() => { const on = list.querySelector('tr.pick.on'), sc = list.querySelector('.tr-scroll');
      if (on && sc) sc.scrollTop = on.offsetTop - sc.clientHeight / 2; });
    const detail = TR.el('<section class="tr-box"></section>');
    const metrics = TR.el('<div class="tr-metrics"></div>');
    metrics.innerHTML = r.metrics.map(m => `<div class="metric" title="${esc(m.help)}"><small>${esc(m.label)}</small><b class="${m.sign === null || m.sign === undefined ? '' : G.cls(m.sign)}"${m.label === '出場時機' ? ' style="font-size:1rem;white-space:nowrap"' : ''}>${esc(m.value)}</b></div>`).join('');
    const chart = TR.el('<div class="tr-svg"></div>');
    detail.append(metrics, chart, TR.el(`<p class="tr-cap">${esc(r.detail_caption)}</p>`));
    host.append(detail);
    requestAnimationFrame(() => { if (r.path) priceChart(chart, r.path); else chart.remove(); });
    host.append(features, rules);
  }).catch(error => { if (ctx.alive()) host.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
  return { remove() { state.removed = true; } };
}

// 展開時才載入 (計算較重)；已展開則立即載入
function lazy(exp, load) {
  let loaded = false;
  const go = () => { if (exp.open && !loaded) { loaded = true; load(); } };
  exp.addEventListener('toggle', go); requestAnimationFrame(go);
}

function featureSection(exp, params, condition, ctx, state) {
  const body = exp.body, target = TR.get('exitTarget', '太晚');
  body.innerHTML = '<p class="tr-info">計算出場當下特徵中…</p>';
  api('/api/trades/exit_features', { method: 'POST', body: TR.body({ ...params, target, condition }) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    body.replaceChildren();
    if (r.caption_only || r.info && !r.title) { body.append(TR.el(`<p class="tr-cap">${esc(r.caption_only || r.info)}</p>`)); return; }
    const head = TR.el(`<div class="tr-range"><span class="tr-label">比較組（vs 適時）${G.ddHelp(HELP.features, '出場當下特徵比較說明')}</span></div>`);
    head.append(TR.radio(r.targets, r.target, v => { TR.set('exitTarget', v); featureSection(exp, params, condition, ctx, state); }, '比較組'));
    const counts = Object.entries(r.counts).map(([k, v]) => `${k} ${G.fmt(v)} 筆`).join(' · ');
    body.append(head, TR.el(`<p class="tr-cap">${esc(r.title)} · ${esc(counts)}</p>`));
    if (r.info) { body.append(TR.el(`<p class="tr-cap">${esc(r.info)}</p>`)); return; }
    const t = document.createElement('div'); body.append(t); TR.simpleTable(t, r.table, 'exitFeatures');
  }).catch(error => { if (ctx.alive()) body.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
}

function rulesSection(exp, params, ctx, state) {
  const body = exp.body;
  body.innerHTML = '<p class="tr-info">逐筆模擬替代出場規則中…（第一次約需數十秒）</p>';
  const noAdds = !!TR.get('exitNoAdds', false);
  api('/api/trades/exit_rules', { method: 'POST', body: TR.body({ ...params, noAdds }) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    body.replaceChildren();
    if (r.info) { body.append(TR.el(`<p class="tr-cap">${esc(r.info)}</p>`)); return; }
    const scope = TR.el('<div class="tr-range"><span class="tr-label">模擬範圍</span></div>');
    scope.append(TR.radio(['全部持倉', '只看沒有加碼的持倉'], noAdds ? '只看沒有加碼的持倉' : '全部持倉', v => { TR.set('exitNoAdds', v !== '全部持倉'); rulesSection(exp, params, ctx, state); }, '模擬範圍'));
    body.append(scope);
    if (r.caption_only) { body.append(TR.el(`<p class="tr-cap">${esc(r.caption_only)}</p>`)); return; }
    body.append(TR.el(`<p class="tr-cap">${esc(r.caption)}${G.ddHelp(HELP.rules, '替代出場規則模擬說明')}</p>`));
    const a = r.actual, unit = r.unit === '點數' ? '點' : '元';
    body.append(TR.el(`<p class="tr-cap">實際出場：淨損益 ${G.fmt(a['淨損益'])} ${unit} · 勝率 ${G.fmt(a['勝率%'], 1)}% · 平均回吐 ${G.fmt(a['平均回吐'])} ${unit} · ${G.fmt(a['筆數'])} 筆持倉</p>`));
    if (r.best.length) {
      const cards = TR.el('<div class="tr-metrics"></div>');
      cards.innerHTML = r.best.map(b => `<div class="metric" title="樣本內最佳參數；樣本外差異為正才代表可能有效。全期 ${esc(G.fmt(b.all))}"><small>${esc(b.rule)} · ${esc(G.fmt(b.param, b.param % 1 ? 1 : 0))}</small><b class="${G.cls(b.oos)}">樣本外 ${esc(G.signed(b.oos, 0))}</b></div>`).join('');
      body.append(TR.el('<p class="tr-cap">各規則「樣本內最佳」參數在樣本外的淨損益差異（正 = 比實際出場好）：</p>'), cards);
    } else body.append(TR.el('<p class="tr-cap">沒有任何規則與參數在樣本內優於實際出場。</p>'));
    const rule = r.rules.includes(TR.get('exitRule')) ? TR.get('exitRule') : r.rules[0];
    const pickRow = TR.el('<div class="tr-range"><span class="tr-label">規則</span></div>');
    const chart = TR.el('<div class="tr-svg"></div>');
    const draw = name => {
      const sr = r.series[name], c = G.colors();
      TR.xy(chart, { height: 260, xLabel: r.labels[name], yLabel: `與實際出場的差異（${unit}）`, xFormat: v => G.fmt(v, v % 1 ? 1 : 0), yFormat: v => (Math.abs(v) < 1e-9 ? '0' : TR.short(v)),
        tipTitle: x => `<b>${esc(r.labels[name])} ${esc(G.fmt(x, x % 1 ? 1 : 0))}</b>`,
        series: [{ type: 'line', name: '全期', x: sr.x, y: sr.all, color: c.accent },
          { type: 'line', name: '樣本內', x: sr.x, y: sr.ins, color: c.muted, dash: true },
          { type: 'line', name: '樣本外', x: sr.x, y: sr.oos, color: '#f59e0b' },
          { type: 'points', name: '全期', x: sr.x, y: sr.all, color: c.accent, hideLegend: true, tip: () => '' }],
        hlines: [{ y: 0, color: c.muted }] });
    };
    pickRow.append(TR.radio(r.rules, rule, v => { TR.set('exitRule', v); draw(v); }, '規則'));
    const t = document.createElement('div');
    body.append(pickRow, chart, t);
    requestAnimationFrame(() => draw(rule));
    TR.simpleTable(t, r.table, 'exitRules', { maxHeight: 360 });
  }).catch(error => { if (ctx.alive()) body.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
}

// 出場前後的價格：K 棒高低 (色帶)、收盤、進出場點、進場／出場均價與出場前最佳價；垂直虛線右側為出場後觀察區間
//   均價與最佳價的文字在滑鼠移到虛線上時才顯示 (畫在圖上會被收盤線擋住)
function priceChart(el, p) {
  const c = G.colors(), grey = G.alpha(c.muted, .22), IN = '#06b6d4', OUT = '#f59e0b';
  TR.xy(el, { height: 300, xFormat: v => TR.when(v).slice(5), yFormat: v => G.fmt(v, 0), tipTitle: x => `<b>${esc(TR.when(x))}</b>${x >= p.exit_t ? '（出場後）' : ''}`,
    series: [
      { type: 'band', name: 'K 棒高低', x: p.t, y0: p.low, y1: p.high, color: grey, tip: i => p.high[i] === null ? '' : `<br>高低 ${G.fmt(p.low[i], 0)} ～ ${G.fmt(p.high[i], 0)}` },
      { type: 'line', name: '收盤', x: p.t, y: p.close, color: c.accent, tip: i => p.close[i] === null ? '' : `<br><span style="color:${c.accent}">收盤</span> ${G.fmt(p.close[i], 0)}` },
      { type: 'points', name: '進場', shape: p.side > 0 ? 'up' : 'down', x: p.entries.t, y: p.entries.y, color: IN, tip: () => '' },
      { type: 'points', name: '出場', shape: p.side > 0 ? 'down' : 'up', x: [p.exit_t], y: [p.exit_price], color: OUT, tip: () => '' }],
    vlines: [p.exit_t],
    hlines: [{ y: p.entry_price, color: IN, dash: true, label: `進場均價 ${G.fmt(p.entry_price, 0)}` },
      { y: p.peak, color: c.muted, dash: true, label: `出場前最佳價 ${G.fmt(p.peak, 0)}` },
      { y: p.exit_price, color: OUT, dash: true, label: `出場均價 ${G.fmt(p.exit_price, 0)}` }] });
}

TR.views['出場分析'] = { render };
})();
