// ③ 特徵關聯
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
TR.views = TR.views || {};
const { esc, api } = G;
const CORRELATION_HELP = '依上方「特徵取樣」為每筆交易取一個特徵值，與「分析目標」計算 Spearman 排名相關。ρ 為正表示特徵值越高，目標通常也越高；ρ 為負表示方向相反。｜ρ｜越接近 1，單調關聯越強；接近 0 表示單調關聯較弱。有效交易是該特徵與分析目標都有效的配對筆數。\n\n例如 close_diff360 的 ρ = 0.626、有效交易 370。若目標為每口損益，表示在這 370 筆配對中，取樣時 close_diff360 較高的交易，每口損益通常也較高。可點該列查看整段持倉中的特徵走勢。排名的 ρ 使用畫面選定的取樣棒。最有效 K 棒數另在搜尋範圍內比較每根的 |ρ|；同強度優先採用有效交易較多、再採用較靠近對齊點的棒。可把該棒數當作 shift 的候選值，連同原有位移與資料可用時間一起檢查。出場前的棒數是以已知的歷史出場回推。若要用於策略，須改以當下決策時點回看，再用樣本外資料驗證。';
const PATH_HELP = 'X 軸　出場對齊時，0 是出場對齊的 K 棒，−30 是各筆各自出場前第 30 根 K 棒。進場對齊時，0 是進場對齊的 K 棒，+30 是進場後第 30 根。棒數依選定週期計算，休市不補棒。持倉進度模式把每筆的進場到出場對齊成 0～100%。\n\nY 軸　顯示該特徵的原始數值，單位沿用特徵定義。實線是該位置的中位數，色帶是第 25～75 百分位。每個位置只納入有有效特徵值的交易。出場前及進場後的走勢限於持倉期間，因此各棒有效筆數可能不同。滑鼠移到線上可查看該位置的有效交易筆數。\n\n一起讀　例如出場對齊 −30 的 close_diff360 中位數約為 −30，表示把各筆交易出場前第 30 根的 close_diff360 放在一起後，中間值約為 −30 點。接近出場時若中位數靠近 0，描述的是這批交易的特徵分布。虛線用右側縱軸顯示各棒的 Spearman ρ，菱形是搜尋範圍內 |ρ| 最大的棒數。相關係數使用所選統計母體與目標，持倉走勢則可聚焦在左側選取的交易。';

const feat = () => TR.get('feat', {}) || {};
const setFeat = (patch, refresh = true) => { TR.set('feat', { ...feat(), ...patch }); if (refresh) TR.refreshView(); };

function render(host, ctx) {
  host.innerHTML = '<p class="tr-info">計算特徵關聯中…（第一次載入 K 棒約需數秒）</p>';
  const state = { removed: false, charts: [] };
  api('/api/trades/features', { method: 'POST', body: TR.body({ feat: feat() }) }).then(r => {
    if (!ctx.alive() || state.removed) return;
    TR.marketControls({ source: r.source, sources: [r.source], scales: r.scales, scale: r.scale, products: r.products, product: r.product, product_key: r.product_key }, { lockSource: true });
    host.replaceChildren();
    host.append(TR.el('<div class="head"><h2 title="依選定的進場或出場前取樣方式計算排名。出場前取樣適合回顧交易，若用來設計新規則，須用當下可取得的資料重新回測。">特徵關聯</h2></div>'));
    if (r.error) { host.append(TR.el(`<p class="tr-err">${esc(r.error)}</p>`)); return; }
    if (r.info) {
      host.append(TR.el(`<p class="tr-info">${esc(r.info)}</p>`));
      // 交易篩選沒有結果：跳到左側的欄位條件篩選
      TR.block('feat', r.focus ? r.focus + '|' + r.info : '', () => document.querySelector('#trLeft .tr-filter details'), r.info);
      return;
    }
    const s = r.settings;
    const row1 = TR.el('<div class="tr-grid3"></div>');
    row1.append(TR.select('統計母體', ['全部篩選結果', '僅左側選取交易'], s.scope, v => setFeat({ scope: v }), { attr: 'scope' }),
      TR.select('分析目標', s.targets, s.target, v => setFeat({ target: v })),
      TR.select('特徵取樣', ['進場時已知', '出場前'], s.timing, v => setFeat({ timing: v })));
    const row2 = TR.el('<div class="tr-grid3"></div>');
    row2.append(TR.select('特徵欄位範圍', s.range_options, s.fields, v => setFeat({ fields: v })),
      TR.number('各顯示幾個特徵', s.limit, v => setFeat({ limit: v }), { min: 1, max: s.limit_max, help: '最高／最低各顯示這個數量，上限為可用特徵欄位數。' }),
      TR.select('排名依據', ['|ρ|', 'Spearman ρ'], s.order, v => setFeat({ order: v }), { help: '|ρ| 排關聯強弱，保留 ρ 正負。改用 Spearman ρ 可看最正與最負。' }));
    const row3 = TR.el('<div class="tr-grid3"></div>');
    if (s.timing === '出場前') row3.append(TR.number('出場前幾根 K 棒', s.lag, v => setFeat({ lag: v }), { min: 1, max: 500 }));
    row3.append(TR.number('逐棒搜尋範圍（K 棒）', s.bars, v => setFeat({ bars: v }), { min: 1, max: 500, help: '進場時已知從第 0 棒起算，包含以前的棒；出場前從前 1 棒起算，限在持倉期間。' }));
    host.append(row1, row2, row3);
    if (s.reasons) host.append(TR.select('目標出場條件', s.reasons, s.exit, v => setFeat({ exit: v }), { cls: 'tr-wide' }));
    for (const key of ['exit_caption', 'exact_caption', 'sample_caption']) if (r[key]) host.append(TR.el(`<p class="tr-cap">${esc(r[key])}</p>`));
    if (r.rank_info) host.append(TR.el(`<p class="tr-info">${esc(r.rank_info)}</p>`));
    // 統計母體為「僅左側選取交易」卻尚未勾選交易：跳到左側交易明細
    const pick = '統計母體為「僅左側選取交易」，請先在左側交易明細勾選交易，或改回「全部篩選結果」。';
    TR.block('feat', r.need_selection ? 'need-selection' : '', () => document.querySelector('#trLeft .tr-table') || host.querySelector('[data-attr=scope]'), pick);
    if (r.ranked) host.append(pair(r.ranked, 'rank'));
    if (r.ranking) { const exp = TR.details('featAll', '全部特徵與有效樣本', false); const t = document.createElement('div'); exp.body.append(t); TR.simpleTable(t, r.ranking, 'featAll'); host.append(exp); }
    if (r.percentiles) {
      const p = r.percentiles, exp = TR.details('featPct', '單筆交易與同批篩選結果比較', p.expanded);
      exp.body.append(TR.el('<p class="tr-cap">百分位是這筆特徵值在左側篩選結果中的相對位置。同值取中間名次，對照筆數包含這筆交易。</p>'));
      if (p.deviation) exp.body.append(TR.el('<p class="tr-cap">按距第 50 百分位的遠近排列。這裡顯示特徵值在同批交易中多突出。</p>'));
      exp.body.append(pair(p.ranked, 'pct', !p.deviation));
      host.append(exp);
    }
    // 繪圖特徵
    host.append(TR.check('自行選擇繪圖特徵', r.custom, v => setFeat({ custom: v, ...(v && !Array.isArray(feat().lines) ? { lines: r.defaults } : {}) })));
    if (r.custom) host.append(TR.multi('繪圖特徵', r.fields, r.lines, v => setFeat({ lines: v }), { help: '此設定只影響圖表，排名仍會分析候選範圍內的全部特徵。', placeholder: '搜尋特徵' }));
    else host.append(TR.el(`<p class="tr-cap">自動繪圖 · ${esc((r.defaults || []).join('、'))}</p>`));
    if (r.lines?.length) {
      const plotted = new Set(TR.get('indicators', []));
      const links = TR.el('<div class="tr-links"><span class="tr-cap">畫到 K 線副圖：</span></div>');
      for (const field of r.lines) {
        const done = plotted.has(field);
        const b = TR.el(`<button type="button" class="chip"${done ? ' disabled' : ''}>${done ? '✓ ' : '＋ '}${esc(field)}</button>`);
        b.onclick = () => { const list = TR.get('indicators', []); if (!list.includes(field)) TR.set('indicators', [...list, field]); TR.openPanel('field:' + field); TR.setView('走勢與進出場'); };
        links.append(b);
      }
      host.append(links);
    }
    if (r.paths) paths(host, r.paths, state);
    if (r.distribution) distribution(host, r.distribution);
  }).catch(error => { if (ctx.alive()) host.innerHTML = `<p class="tr-err">${esc(error.message)}</p>`; });
  return { remove() { state.removed = true; state.charts.forEach(c => c.remove()); } };
}

// 最高／最低兩張表，點一列只畫該特徵 (render_ranked_pair)
function pair(ranked, key, help = true) {
  const box = TR.el('<div class="tr-pair"></div>');
  for (const side of ranked) {
    const col = TR.el(`<div><h3${help ? ` title="${esc(CORRELATION_HELP)}"` : ''}>${esc(side.title)}</h3><div></div></div>`);
    TR.table(col.lastElementChild, { key: `feat-${key}-${side.title.slice(0, 2)}`, columns: side.table.columns, rows: side.table.rows, selectable: true, maxHeight: 320,
      onSelect: rows => { if (rows.length) setFeat({ custom: true, lines: [side.table.rows[rows[0]][0]] }); } });
    box.append(col);
  }
  return box;
}

function lagChart(host, lag) {
  if (!lag) return;
  const exp = TR.details('featLag', '逐棒相關係數', true);
  exp.body.append(TR.select('逐棒相關圖的特徵', lag.options, lag.field, v => setFeat({ lagField: v })));
  const el = document.createElement('div'); el.className = 'tr-svg'; exp.body.append(el);
  host.append(exp);
  const p = lag.profile, c = G.colors();
  if (!p) { el.innerHTML = '<p class="empty">沒有可繪製的資料。</p>'; return; }
  TR.xy(el, { height: 260, title: lag.field, xLabel: lag.axis, yLabel: 'Spearman ρ', series: rhoSeries(p, c, 'y'), tipTitle: x => `相對棒數 ${x}`,
    hlines: [{ y: -1, color: 'transparent' }, { y: 1, color: 'transparent' }] });   // 與舊版相同固定 −1～1
}
function rhoSeries(p, c, axis) {
  return [{ type: 'line', name: 'Spearman ρ', x: p.x, y: p.y, color: c.down, dash: true, axis, width: 1.6,
    tip: i => p.y[i] === null ? '' : `<br><span style="color:${c.down}">Spearman ρ</span> ${G.signed(p.y[i], 4)}<br>有效交易 ${p.count[i]}` },
  { type: 'points', name: '最強相關棒', shape: 'diamond', x: [p.best.x], y: [p.best.y], color: c.down, axis, hideLegend: false,
    tip: () => `<br><b>最強相關棒</b> ${G.signed(p.best.y, 4)} · 有效交易 ${p.best.count}` }];
}

function paths(host, p, state) {
  const c = G.colors();
  if (p.single) {
    if (p.info) { host.append(TR.el(`<p class="tr-info">${esc(p.info)}</p>`)); return; }
    if (p.caption) host.append(TR.el(`<p class="tr-cap">${esc(p.caption)}</p>`));
    const box = TR.el('<div class="tr-panels"></div>'); host.append(box);
    const panels = [{ key: 'price', host: box }, ...p.fields.map((f, i) => ({ key: 'field', field: f, color: TR.IND_COLORS[i % TR.IND_COLORS.length], host: box }))];
    p.fields.forEach((f, i) => panels[i + 1].label = f);
    // 每個副圖前加上欄位名稱
    const kp = TR.kpanels(box, { chart: p.chart, panels, trades: p.trades, vlines: p.lines, compress: true, heights: { price: 380, field: 170 } });
    box.querySelectorAll('.tr-kchart').forEach((node, i) => { if (i > 0) node.insertAdjacentHTML('beforebegin', `<h3 class="tr-sub">${esc(p.fields[i - 1])}</h3>`); });
    state.charts.push(kp);
    lagChart(host, p.lag);
    return;
  }
  host.append(TR.el(`<h3 class="tr-h3" title="${esc(PATH_HELP)}">整批交易特徵走勢 ⓘ</h3>`));
  host.append(TR.select('對齊方式', p.aligns, p.align, v => setFeat({ align: v })));
  host.append(TR.el(`<p class="tr-cap">${esc(p.caption)}</p>`));
  for (const chart of p.charts) {
    if (chart.info) { host.append(TR.el(`<p class="tr-cap">${esc(chart.info)}</p>`)); continue; }
    const el = document.createElement('div'); el.className = 'tr-svg'; host.append(el);
    const series = [{ type: 'band', x: chart.x, y0: chart.q25, y1: chart.q75, color: G.alpha(c.accent, .18) },
      { type: 'line', name: '中位數', x: chart.x, y: chart.median, color: c.accent,
        tip: i => chart.median[i] === null ? '' : `<br><span style="color:${c.accent}">中位數</span> ${TR.num6(chart.median[i])}<br>第 25～75 百分位 ${TR.num6(chart.q25[i])} ～ ${TR.num6(chart.q75[i])}<br>有效交易 ${chart.count[i]}` }];
    if (chart.rho) series.push(...rhoSeries(chart.rho, c, 'y2'));
    TR.xy(el, { height: 300, title: chart.field, xLabel: p.x_label, yLabel: '特徵值', y2Label: chart.rho ? 'Spearman ρ' : '', y2Range: chart.rho ? [-1, 1] : null,
      series, vlines: [0], tipTitle: x => `${esc(p.x_label)} ${x}` });
  }
  lagChart(host, p.lag);
}

function distribution(host, d) {
  const exp = TR.details('featDist', '目標組與對照組分布', false);
  exp.body.append(TR.select('分布欄位', d.options, d.field, v => setFeat({ dist: v })));
  if (d.info) exp.body.append(TR.el(`<p class="tr-cap">${esc(d.info)}</p>`));
  else { const el = document.createElement('div'); el.className = 'tr-svg'; exp.body.append(el); requestAnimationFrame(() => TR.boxes(el, d.groups, { yLabel: d.field })); exp.addEventListener('toggle', () => exp.open && TR.boxes(el, d.groups, { yLabel: d.field })); }
  host.append(exp);
}

TR.views['特徵關聯'] = { render };
})();
