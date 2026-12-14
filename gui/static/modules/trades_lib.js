// ③ 回測結果分析的共用元件：資料表、欄位條件篩選、可記住開合的區塊、K 棒面板 (Lightweight Charts)、SVG 圖
(() => {
'use strict';
const G = window.GUI;
if (!G) return;
const TR = window.TR = window.TR || {};
const { esc } = G;

// ------------------------------------------------------------ 偏好 (GUI.ui 的 trades.* 命名空間)
TR.get = (key, fallback) => G.ui('trades.' + key, fallback);
TR.set = (key, value) => G.setUi('trades.' + key, value);
TR.patch = (key, sub, value) => { const map = { ...(TR.get(key, {}) || {}) }; map[sub] = value; TR.set(key, map); return map; };
TR.el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
TR.when = t => t === null || t === undefined ? '' : new Date(t * 1000).toISOString().slice(0, 16).replace('T', ' ');
TR.whenFull = t => t === null || t === undefined ? '' : new Date(t * 1000).toISOString().slice(0, 19).replace('T', ' ');
const intl = new Intl.NumberFormat('en-US', { maximumFractionDigits: 6 });
TR.num6 = v => v === null || v === undefined || !isFinite(+v) ? '—' : intl.format(+v);
TR.short = v => { if (v === null || v === undefined || !isFinite(+v)) return '—'; const a = Math.abs(+v); return G.fmt(v, a >= 1000 ? 0 : a >= 1 ? 2 : 4); };

// 與 Streamlit 版表格相同的顯示：空值 —、數字千分位最多 6 位小數 (編號類不加千分位)、日期時間去掉 T
const PLAIN = ['year', 'month', 'condition', '交易編號', '持倉'];
TR.text = (value, column) => {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'number') return PLAIN.includes(String(column).toLowerCase()) ? String(value) : intl.format(value);
  if (typeof value === 'boolean') return value ? 'True' : 'False';
  return String(value).replace(/^(\d{4}-\d{2}-\d{2})T/, '$1 ').replace(/\.000Z?$/, '');
};

// ------------------------------------------------------------ 可記住開合的區塊 (st.expander)
TR.details = (key, title, open = false, help = '') => {
  const saved = (TR.get('open', {}) || {})[key];
  const el = TR.el(`<details class="tr-exp"${(saved ?? open) ? ' open' : ''}><summary${help ? ` title="${esc(help)}"` : ''}>${esc(title)}</summary><div class="tr-exp-body"></div></details>`);
  el.addEventListener('toggle', () => TR.patch('open', key, el.open));
  el.body = el.querySelector('.tr-exp-body');
  return el;
};

// ------------------------------------------------------------ 下拉選單、數字輸入
TR.select = (label, options, value, onChange, { help = '', disabled = false, format = v => v, cls = '', attr = '' } = {}) => {
  const el = TR.el(`<label class="tr-field ${cls}"${help ? ` title="${esc(help)}"` : ''}><span>${esc(label)}</span><select${disabled ? ' disabled' : ''}${attr ? ` data-attr="${esc(attr)}"` : ''}>${
    options.map(o => `<option value="${esc(o)}"${String(o) === String(value) ? ' selected' : ''}>${esc(format(o))}</option>`).join('')}</select></label>`);
  el.querySelector('select').onchange = e => onChange(options.find(o => String(o) === e.target.value) ?? e.target.value);
  return el;
};
TR.number = (label, value, onChange, { min = null, max = null, step = 1, help = '', attr = '' } = {}) => {
  const el = TR.el(`<label class="tr-field"${help ? ` title="${esc(help)}"` : ''}><span>${esc(label)}</span><input type="number"${attr ? ` data-attr="${esc(attr)}"` : ''} step="${step}"${min !== null ? ` min="${min}"` : ''}${max !== null ? ` max="${max}"` : ''} value="${esc(value)}"></label>`);
  const input = el.querySelector('input');
  input.onchange = () => {
    let v = +input.value; if (!isFinite(v) || input.value === '') { input.value = value; return; }
    if (min !== null) v = Math.max(min, v); if (max !== null) v = Math.min(max, v);
    input.value = v; onChange(v);
  };
  return el;
};
TR.check = (label, value, onChange, help = '') => {
  const el = TR.el(`<label class="switch"${help ? ` title="${esc(help)}"` : ''}><input type="checkbox" role="switch"${value ? ' checked' : ''}><span aria-hidden="true"></span>${esc(label)}</label>`);
  el.querySelector('input').onchange = e => onChange(e.target.checked);
  return el;
};
TR.radio = (options, value, onChange, label = '') => {
  const el = TR.el(`<div class="chips" role="radiogroup"${label ? ` aria-label="${esc(label)}"` : ''}></div>`);
  G.chips(el, options.map(o => [o, o]), value, v => { el.querySelectorAll('.chip').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === v))); onChange(v); });
  return el;
};
// 多選 (st.multiselect)：已選的以標籤列在上方 (點 × 移除)；下拉清單順序固定、勾選框 15px、名稱靠左 (與即時監控的特徵選單相同)
// 改選後畫面會重畫：記住哪個清單開著與搜尋字，重畫後自動再打開
let openPick = null;
document.addEventListener('click', e => {
  document.querySelectorAll('details.tr-pickwrap[open]').forEach(d => { if (!d.contains(e.target)) { d.open = false; if (openPick?.key === d.dataset.key) openPick = null; } });
});
TR.multi = (label, options, values, onChange, { placeholder = '搜尋欄位', help = '', clear = '', key = label } = {}) => {
  const chosen = values.filter((v, i) => values.indexOf(v) === i);
  const empty = placeholder === '全部欄位' ? '全部欄位' : '未選擇';
  const el = TR.el(`<div class="tr-multi"${help ? ` title="${esc(help)}"` : ''}><div class="tr-multi-head"><span class="tr-label">${esc(label)}</span>${clear ? `<button type="button" class="btn small">${esc(clear)}</button>` : ''}</div>
    <div class="feat-chosen tr-tags" aria-label="已選的${esc(label)}"></div>
    <details class="menu-pop tr-pickwrap" data-key="${esc(key)}"><summary class="chip">＋ 選擇</summary><div class="pop feat-pop tr-pick">
      <input type="search" placeholder="${esc(placeholder === '全部欄位' ? '搜尋欄位' : placeholder)}" aria-label="${esc(label)}" autocomplete="off">
      <div class="feat-chosen tr-pick-chosen"></div><div class="feat-list tr-pick-list"></div></div></details></div>`);
  const tags = el.querySelector('.tr-tags'), inner = el.querySelector('.tr-pick-chosen'), list = el.querySelector('.tr-pick-list'),
    search = el.querySelector('input[type=search]'), pop = el.querySelector('details');
  const emit = () => { openPick = pop.open ? { key, q: search.value } : null; onChange([...chosen]); };
  const tagHtml = () => chosen.length ? chosen.map(v => `<button type="button" class="feat-tag" data-v="${esc(v)}" title="移除 ${esc(v)}">${esc(v)}<span aria-hidden="true">×</span></button>`).join('') : `<span class="mut tr-none">${esc(empty)}</span>`;
  const draw = () => {
    tags.innerHTML = tagHtml(); inner.innerHTML = chosen.length ? tagHtml() : '';
    const q = search.value.trim().toLowerCase();
    const shown = options.filter(o => !q || String(o).toLowerCase().includes(q));
    list.innerHTML = shown.slice(0, 400).map(o => { const on = chosen.includes(o); return `<label${on ? ' class="on"' : ''}><input type="checkbox" value="${esc(o)}"${on ? ' checked' : ''}><span>${esc(o)}</span></label>`; }).join('')
      || `<p class="empty">${options.length ? '沒有符合的欄位' : '沒有可選的欄位'}</p>`;
  };
  const remove = e => { const b = e.target.closest('[data-v]'); if (!b) return; e.stopPropagation(); const v = options.find(o => String(o) === b.dataset.v) ?? chosen.find(o => String(o) === b.dataset.v); chosen.splice(chosen.indexOf(v), 1); draw(); emit(); };
  tags.onclick = remove; inner.onclick = remove;
  list.onchange = e => {
    const box = e.target.closest('input[type=checkbox]'); if (!box) return;
    const v = options.find(o => String(o) === box.value);
    if (box.checked) { if (!chosen.includes(v)) chosen.push(v); } else chosen.splice(chosen.indexOf(v), 1);
    draw(); emit();
  };
  search.oninput = draw;
  pop.addEventListener('toggle', () => { if (pop.open) { draw(); search.focus(); } else if (openPick?.key === key) openPick = null; });
  const btn = el.querySelector('.tr-multi-head .btn'); if (btn) btn.onclick = () => { chosen.length = 0; draw(); emit(); };
  if (openPick?.key === key) { search.value = openPick.q || ''; pop.open = true; requestAnimationFrame(() => { if (el.isConnected) search.focus({ preventScroll: true }); }); }
  draw();
  return el;
};

// 阻擋訊息：跳到對應欄位 (GUI.focusField)。同一訊息在重畫時只跳一次，訊息消失後再出現會再跳
const blocked = {};
TR.resetBlocks = () => { for (const k of Object.keys(blocked)) delete blocked[k]; };
TR.block = (scope, signature, target, message) => {
  if (!signature) { delete blocked[scope]; return; }
  if (blocked[scope] === signature) return;
  blocked[scope] = signature;
  setTimeout(() => {
    const el = typeof target === 'function' ? target() : target;
    if (el && (typeof el === 'string' || el.isConnected)) { if (!G.focusField(el, message)) G.toast(message, true); }
    else G.toast(message, true);
  }, 0);
};

// ------------------------------------------------------------ 資料表 (主題一致、排序、分頁、勾選)
// 對齊：金額欄 (損益、成本、MFE…) 加 class "n" 靠右；其他欄位與標題由全站規則置中
const MONEY = /profit|損益|金額|成本|MFE|MAE|回吐|balance|equity|fee|手續費|淨值|權益/i;
TR.money = column => MONEY.test(String(column));
// opts: {key, columns, rows (陣列列), selectable, multiple, selected:Set(列號), onSelect(列號陣列), maxHeight, actions:[{label, rows:Set, run(列號)}]}
TR.table = (host, opts) => {
  const { columns, rows, key } = opts;
  const view = { sort: -1, asc: true, page: 0, size: 50, ...(key ? TR.get('table.' + key, {}) : {}) };
  view.sort = columns.indexOf(view.column);
  const selected = new Set(opts.selected || []);
  let order = rows.map((_, i) => i);
  const save = () => { if (key) TR.set('table.' + key, { column: columns[view.sort] ?? null, asc: view.asc, page: view.page, size: view.size }); };
  const sort = () => {
    order = rows.map((_, i) => i);
    if (view.sort < 0) return;
    const c = view.sort, dir = view.asc ? 1 : -1;
    order.sort((a, b) => {
      const x = rows[a][c], y = rows[b][c];
      if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1;
      return (typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y), 'zh-Hant', { numeric: true })) * dir;
    });
  };
  sort();
  const box = TR.el(`<div class="tr-table"><div class="tr-scroll"><table><thead></thead><tbody></tbody></table><p class="empty tr-empty" hidden>沒有符合條件的資料</p></div>
    <footer><span class="tr-count"></span><div class="tr-pager"><label>每頁 <select><option>25</option><option>50</option><option>100</option></select></label>
    <button type="button" data-p="first">第一頁</button><button type="button" data-p="prev">上一頁</button><span class="tr-page"></span><button type="button" data-p="next">下一頁</button><button type="button" data-p="last">最後一頁</button>
    <input type="number" min="1" aria-label="跳到頁碼"><button type="button" data-p="go">前往</button></div></footer></div>`);
  host.replaceChildren(box);
  const head = box.querySelector('thead'), body = box.querySelector('tbody'), sizeEl = box.querySelector('select');
  sizeEl.value = String(view.size);
  const paged = () => rows.length > 25;
  const pages = () => Math.max(1, Math.ceil(rows.length / view.size));
  const draw = () => {
    view.page = Math.max(0, Math.min(view.page, pages() - 1));
    head.innerHTML = `<tr>${opts.multiple ? '<th class="tr-sel">選取</th>' : ''}${columns.map((c, i) => `<th${TR.money(c) ? ' class="n"' : ''}><button type="button" data-c="${i}">${esc(c)}${i === view.sort ? (view.asc ? ' ▴' : ' ▾') : ''}</button></th>`).join('')}${opts.actions?.length ? '<th>分析</th>' : ''}</tr>`;
    const visible = paged() ? order.slice(view.page * view.size, (view.page + 1) * view.size) : order;
    body.innerHTML = visible.map(i => `<tr data-i="${i}"${opts.selectable ? ` class="pick${selected.has(i) ? ' on' : ''}" tabindex="0" aria-selected="${selected.has(i)}"` : ''}>${
      opts.multiple ? `<td class="tr-sel"><input type="checkbox" aria-label="選取第 ${i + 1} 列"${selected.has(i) ? ' checked' : ''}></td>` : ''}${
      rows[i].map((v, c) => { const t = TR.text(v, columns[c]); const k = [typeof v === 'number' && TR.money(columns[c]) ? 'n' : '', /Time|時間|開始|結束/.test(columns[c]) ? 'dt' : ''].filter(Boolean).join(' '); return `<td${k ? ` class="${k}"` : ''} title="${esc(t)}">${esc(t)}</td>`; }).join('')}${
      opts.actions?.length ? `<td>${opts.actions.map((a, k) => a.rows && !a.rows.has(i) ? '' : `<button type="button" class="tr-act" data-a="${k}">${esc(a.label)}</button>`).join('')}</td>` : ''}</tr>`).join('');
    box.querySelector('.tr-empty').hidden = rows.length > 0;
    box.querySelector('.tr-count').textContent = `共 ${rows.length.toLocaleString('en-US')} 筆` + (selected.size ? ` · 已選取 ${selected.size} 筆` : '');
    box.querySelector('.tr-pager').hidden = !paged();
    box.querySelector('.tr-page').textContent = `${view.page + 1} / ${pages()}`;
    box.querySelector('[data-p=first]').disabled = box.querySelector('[data-p=prev]').disabled = view.page === 0;
    box.querySelector('[data-p=next]').disabled = box.querySelector('[data-p=last]').disabled = view.page >= pages() - 1;
    save();
  };
  head.onclick = e => { const b = e.target.closest('[data-c]'); if (!b) return; const c = +b.dataset.c; view.asc = view.sort === c ? !view.asc : true; view.sort = c; view.page = 0; sort(); draw(); };
  const choose = (i, checkbox) => {
    if (opts.multiple && !checkbox) { selected.clear(); selected.add(i); }
    else if (selected.has(i)) selected.delete(i);
    else { if (!opts.multiple) selected.clear(); selected.add(i); }
    draw(); opts.onSelect && opts.onSelect([...selected].sort((a, b) => a - b));
  };
  body.addEventListener('click', e => {
    const tr = e.target.closest('tr[data-i]'); if (!tr) return;
    const act = e.target.closest('.tr-act');
    if (act) { e.stopPropagation(); opts.actions[+act.dataset.a].run(+tr.dataset.i); return; }
    if (!opts.selectable) return;
    choose(+tr.dataset.i, !!e.target.closest('input[type=checkbox]'));
  });
  body.addEventListener('keydown', e => {
    if ((e.key !== 'Enter' && e.key !== ' ') || !opts.selectable || e.target.tagName === 'INPUT' || e.target.tagName === 'BUTTON') return;
    const tr = e.target.closest('tr[data-i]'); if (tr) { e.preventDefault(); choose(+tr.dataset.i, false); }
  });
  sizeEl.onchange = () => { view.size = +sizeEl.value; view.page = 0; draw(); };
  box.querySelector('footer').addEventListener('click', e => {
    const b = e.target.closest('[data-p]'); if (!b) return;
    const p = b.dataset.p;
    if (p === 'first') view.page = 0; else if (p === 'prev') view.page--; else if (p === 'next') view.page++; else if (p === 'last') view.page = pages() - 1;
    else if (p === 'go') { const v = +box.querySelector('footer input').value; if (isFinite(v)) view.page = Math.trunc(v) - 1; }
    draw();
  });
  // 有勾選時翻到第一筆勾選所在的頁
  if (selected.size && paged() && !opts.keepPage) { const first = order.findIndex(i => selected.has(i)); if (first >= 0) view.page = Math.floor(first / view.size); }
  draw();
  return { box, redraw: draw };
};
TR.simpleTable = (host, data, key, opts = {}) => {
  if (!data || !data.columns?.length) { host.innerHTML = '<p class="empty">沒有資料。</p>'; return null; }
  return TR.table(host, { key, columns: data.columns, rows: data.rows, maxHeight: opts.maxHeight || 420, ...opts });
};

// ------------------------------------------------------------ 欄位條件篩選
// result：後端整理過的條件 (rows, match, meta, fields, applied, caption, error, warning, active)
// onChange(model)：使用者改了條件 → 存起來並重新查詢
TR.filterBuilder = ({ result, key, title = '欄位條件篩選', chips = null, onChange }) => {
  const exp = TR.details('filter:' + key, title, false);
  if (result.active && !chips) exp.open = true;
  const rows = (result.rows || []).map(r => ({ ...r }));
  const model = () => ({ match: result.match, rows: rows.map(r => {
    const out = { id: r.id, field: r.field, op: r.op, value: r.value, upper: r.upper };
    if (r.choice !== undefined) out.choice = r.choice; return out; }) });
  const commit = (m = model()) => onChange(m);
  const body = exp.body;
  if (rows.length > 1) {
    const match = TR.el(`<div class="tr-match" role="radiogroup" aria-label="條件組合"><span class="tr-label">條件組合</span>
      <label><input type="radio" name="m-${esc(key)}" value="AND"${result.match === 'AND' ? ' checked' : ''}>全部符合（AND）</label>
      <label><input type="radio" name="m-${esc(key)}" value="OR"${result.match === 'OR' ? ' checked' : ''}>任一符合（OR）</label></div>`);
    match.onchange = e => { result.match = e.target.value; commit(); };
    body.append(match);
  }
  const fields = result.fields || [];
  rows.forEach((r, index) => {
    const line = TR.el(`<div class="tr-frow${r.op === '介於' ? ' between' : ''}" data-row="${esc(r.id)}"></div>`);
    const add = TR.el(`<div class="tr-fbtn"><button type="button" class="btn small" title="新增條件（最多 20 條）"${rows.length >= 20 ? ' disabled' : ''}>＋</button><button type="button" class="btn small" title="刪除此條件">−</button></div>`);
    const [plus, minus] = add.querySelectorAll('button');
    plus.onclick = () => { rows.splice(index + 1, 0, { id: Math.random().toString(16).slice(2) + Date.now().toString(16) }); commit(); };
    minus.onclick = () => { rows.splice(index, 1); commit(); };
    if (r.missing) {
      line.append(TR.el(`<p class="tr-warn">欄位 ${esc(r.field)} 不存在於目前資料，請重新選擇。</p>`));
      line.append(TR.select(`條件 ${index + 1} 欄位`, ['', ...fields], '', v => { Object.assign(r, { field: v, op: undefined, value: '', upper: '' }); delete r.choice; delete r.missing; commit(); }, { attr: 'field' }));
      line.append(add); body.append(line); return;
    }
    const info = result.meta[r.field] || { ops: [], kind: 'str' };
    line.append(TR.select(`條件 ${index + 1} 欄位`, fields, r.field, v => { Object.assign(r, { field: v, op: undefined, value: '', upper: '' }); delete r.choice; commit(); }, { attr: 'field' }));
    line.append(TR.select('運算子', info.ops, r.op, v => { r.op = v; commit(); }, { help: `欄位型態：${info.kind}` }));
    const text = (label, attr, placeholder, help = '') => {
      const datetime = info.kind === 'datetime';
      const el = TR.el(`<label class="tr-field"${help ? ` title="${esc(help)}"` : ''}><span>${esc(label)}</span><span class="tr-dt"><input type="text" data-attr="${esc(attr)}" value="${esc(r[attr] || '')}" placeholder="${esc(datetime ? 'YYYY-MM-DD HH:mm:ss' : placeholder)}">${
        datetime ? '<input type="date" class="tr-cal" aria-label="選擇日期" title="選擇日期">' : ''}</span></label>`);
      const input = el.querySelector('input[type=text]');
      input.onchange = () => { r[attr] = input.value; commit(); };
      const cal = el.querySelector('.tr-cal');
      if (cal) { cal.value = /^\d{4}-\d{2}-\d{2}/.test(r[attr] || '') ? r[attr].slice(0, 10) : ''; cal.onchange = () => { if (cal.value) { r[attr] = cal.value; commit(); } }; }
      return el;
    };
    const nullish = ['為空值', '非空值', '為空字串', '非空字串'].includes(r.op);
    if (r.op === '介於') {
      line.append(text('下限', 'value', '', '包含下限。'), text('上限', 'upper', '', '包含上限；日期包含當天全部時間。'));
    } else if (nullish) {
      line.append(TR.el('<p class="tr-cap tr-noval">不需要條件值</p>'));
    } else if (r.choices) {
      line.append(TR.select('條件值', r.choices, r.choice, v => { r.choice = v; if (v !== '自行輸入…') r.value = v; commit(); }, { format: v => v === '' ? '（空白）' : v, attr: 'choice' }));
    } else {
      line.append(text('條件值', 'value', '輸入條件值'));
    }
    line.append(add);
    body.append(line);
    if (r.custom) { const custom = text(`條件 ${index + 1} 自訂值`, 'value', '輸入條件值'); custom.dataset.row = r.id; body.append(custom); }
  });
  const foot = TR.el('<div class="tr-ffoot"><button type="button" class="btn small">清除條件</button></div>');
  foot.querySelector('button').onclick = () => commit({ match: 'AND', rows: [] });
  body.append(foot);
  const wrap = document.createElement('div');
  wrap.className = 'tr-filter';
  if (chips && result.applied?.length) {
    const box = TR.el('<div class="tr-chips"></div>');
    box.innerHTML = result.applied.map(a => `<button type="button" class="chip tr-chip" data-id="${esc(a.id)}" title="移除此條件">${esc(a.text)}  ✕</button>`).join('');
    box.onclick = e => { const b = e.target.closest('[data-id]'); if (!b) return; const i = rows.findIndex(r => r.id === b.dataset.id); if (i >= 0) rows.splice(i, 1); commit(); };
    wrap.append(box);
  }
  wrap.append(exp);
  if (result.warning) wrap.append(TR.el(`<p class="tr-warn">${esc(result.warning)}</p>`));
  if (result.error) wrap.append(TR.el(`<p class="tr-err">${esc(result.error)}</p>`));
  if (result.caption) wrap.append(TR.el(`<p class="tr-cap">${esc(result.caption)}</p>`));
  // 條件格式錯誤、欄位不存在：跳到出錯的那一格
  const message = result.error || (result.error_row ? result.warning : '');
  TR.block('filter:' + key, message ? `${result.error_row}|${result.error_attr}|${message}` : '', () => {
    const id = result.error_row, attr = result.error_attr || 'value';
    const owners = id ? [...wrap.querySelectorAll('[data-row]')].filter(n => n.dataset.row === id) : [];
    const pickIn = sel => { for (const n of owners) { const hit = n.matches(sel) ? n : n.querySelector(sel); if (hit) return hit; } return null; };
    const custom = owners.find(n => !n.classList.contains('tr-frow'));
    return (attr === 'value' && custom && custom.querySelector('[data-attr=value]')) || pickIn(`[data-attr="${attr}"]`)
      || (attr === 'value' ? pickIn('[data-attr=choice]') : null) || pickIn('input,select') || exp;
  }, message);
  return wrap;
};

// ------------------------------------------------------------ K 棒面板 (Lightweight Charts，多面板同步)
const IND_COLORS = ['#00bfa5', '#a855f7', '#e09b53', '#5695e7', '#da71ad', '#57bdce'];
TR.IND_COLORS = IND_COLORS;
function timeline(t, compress) {
  // 不壓縮休市時間：在缺口補空白點 (每格一個週期，最多補 60,000 點)
  if (compress || t.length < 3) return t.slice();
  const diffs = []; for (let i = 1; i < t.length; i++) diffs.push(t[i] - t[i - 1]);
  const sorted = diffs.slice().sort((a, b) => a - b), step = sorted[Math.floor(sorted.length / 2)] || 60;
  let extra = 0; for (const d of diffs) if (d > step * 1.5) extra += Math.floor(d / step) - 1;
  const scale = extra > 60000 ? Math.ceil(extra / 60000) : 1, out = [t[0]];
  for (let i = 1; i < t.length; i++) {
    if (t[i] - t[i - 1] > step * 1.5) for (let x = t[i - 1] + step * scale; x < t[i]; x += step * scale) out.push(x);
    out.push(t[i]);
  }
  return out;
}
// spec: {chart, panels:[{key, label}], trades, vlines, padding, compress, heights:{price, field}, onPanel?}
TR.kpanels = (host, spec) => {
  const c = G.colors(), chart = spec.chart || {}, t = chart.t || [];
  const grid = timeline(t, spec.compress !== false);
  const index = new Map(t.map((v, i) => [v, i]));
  const charts = [], overlays = [];
  const lines = new Map();  // 圖例名稱 → 疊圖的線 (圖例點擊顯示／隱藏)
  const shown = name => lines.get(name)?.options().visible !== false;
  const single = (spec.trades || []).length === 1;
  const snap = s => { if (s === null || s === undefined || !t.length) return null; let lo = 0, hi = t.length - 1; if (s < t[0]) return null; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (t[m] <= s) lo = m; else hi = m - 1; } return t[lo]; };
  const markCol = (trade, kind) => single ? (kind === 'open' ? '#06b6d4' : '#f59e0b') : trade.color;
  const events = new Map();
  for (const trade of spec.trades || []) for (const kind of ['open', 'close']) {
    const s = snap(trade[kind]); if (s === null) continue;
    const label = single ? (kind === 'open' ? '進場' : '出場') : `交易 ${trade.id} ${kind === 'open' ? '進場' : '出場'}`;
    if (!events.has(s)) events.set(s, []);
    events.get(s).push({ label, trade, kind, price: kind === 'open' ? trade.entry : trade.exit, when: kind === 'open' ? trade.open_text : trade.close_text });
  }
  const vlines = [];
  for (const trade of spec.trades || []) for (const kind of ['open', 'close']) { const s = snap(trade[kind]); if (s !== null) vlines.push({ t: s, color: markCol(trade, kind) }); }
  for (const s of spec.vlines || []) { const v = snap(s); if (v !== null) vlines.push({ t: v, color: c.muted }); }
  let syncing = false;
  const tipFor = (panel, time) => {
    const i = index.get(time); if (i === undefined) return '';
    let html = `<b>${esc(TR.when(time))}</b>`;
    if (panel.key === 'price') {
      if (chart.o) html += `<br>開 ${G.fmt(chart.o[i], 0)}　高 ${G.fmt(chart.h[i], 0)}<br>低 ${G.fmt(chart.l[i], 0)}　收 ${G.fmt(chart.c[i], 0)}`;
      else if (chart.c) html += `<br>收 ${G.fmt(chart.c[i], 0)}`;
      if (chart.v) html += `<br>量 ${G.fmt(chart.v[i], 0)}`;
      for (const s of chart.sma || []) if (s.values[i] !== null && shown(s.label)) html += `<br><span style="color:${s.color}">${esc(s.label)}</span> ${G.fmt(s.values[i], 1)}`;
      for (const o of panel.overlay || []) { if (!shown(o.field)) continue; const v = (chart.fields || {})[o.field]?.[i]; html += `<br><span style="color:${o.color}">${esc(o.field)}</span> ${v === null || v === undefined ? '—' : TR.num6(v)}`; }
      for (const e of events.get(time) || []) html += `<br><span style="color:${markCol(e.trade, e.kind)}">${esc(e.label)}</span> · ${esc(e.trade.name || '')} ${esc(e.when || '')} · 價格 ${G.fmt(e.price, 0)}`;
    } else {
      const v = (chart.fields || {})[panel.field]?.[i];
      html += `<br>${esc(panel.field)} ${TR.num6(v)}`;
    }
    return html;
  };
  for (const panel of spec.panels) {
    const wrap = document.createElement('div'); wrap.className = 'tr-kchart';
    const el = document.createElement('div'); wrap.append(el);
    const tip = document.createElement('div'); tip.className = 'tr-ctip'; tip.hidden = true; wrap.append(tip);
    const over = document.createElement('div'); over.className = 'tr-vlines'; wrap.append(over);
    (panel.host || host).append(wrap);
    const lw = G.lwChart(el, { height: panel.key === 'price' ? (spec.heights?.price || 470) : (spec.heights?.field || 260) });
    lw.applyOptions({ timeScale: { secondsVisible: false, rightOffset: 2 } });
    let main;
    if (panel.key === 'price') {
      const bottom = +spec.padding || 0;
      const auto = original => { const r = original(); if (!r || !r.priceRange) return r; const span = r.priceRange.maxValue - r.priceRange.minValue;
        return { ...r, priceRange: { minValue: r.priceRange.minValue - bottom, maxValue: r.priceRange.maxValue + Math.max(5, span * .05) } }; };
      if (chart.o && chart.h && chart.l && chart.c) {
        main = lw.addCandlestickSeries({ upColor: c.up, downColor: c.down, borderVisible: false, wickUpColor: c.up, wickDownColor: c.down, autoscaleInfoProvider: auto, priceLineVisible: false });
        const byT = new Map(t.map((v, i) => [v, i]));
        main.setData(grid.map(s => { const i = byT.get(s); return i === undefined || chart.c[i] === null ? { time: s } : { time: s, open: chart.o[i], high: chart.h[i], low: chart.l[i], close: chart.c[i] }; }));
      } else {
        main = lw.addLineSeries({ color: c.accent, lineWidth: 2, autoscaleInfoProvider: auto, priceLineVisible: false });
        main.setData(grid.map(s => { const i = index.get(s); return i === undefined || chart.c?.[i] == null ? { time: s } : { time: s, value: chart.c[i] }; }));
      }
      if (chart.v) {
        const vol = lw.addHistogramSeries({ priceFormat: { type: 'volume' }, priceScaleId: 'vol', lastValueVisible: false, priceLineVisible: false });
        vol.priceScale().applyOptions({ scaleMargins: { top: .75, bottom: 0 } });
        vol.setData(grid.map(s => { const i = index.get(s); return i === undefined || chart.v[i] === null ? { time: s } : { time: s, value: chart.v[i], color: G.alpha(chart.c && chart.o && chart.c[i] >= chart.o[i] ? c.up : c.down, .3) }; }));
      }
      for (const s of chart.sma || []) {
        const line = lw.addLineSeries({ color: s.color, lineWidth: 1.6, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false });
        line.setData(grid.map(x => { const i = index.get(x); return i === undefined || s.values[i] === null ? { time: x } : { time: x, value: s.values[i] }; }));
        lines.set(s.label, line);
      }
      // 疊圖指標 (比照即時監控的特徵)：數值和價格同一量級的放在價格軸，其他各自使用獨立 (隱藏) 縱軸
      const closes = (chart.c || []).filter(v => v !== null).sort((a, b) => a - b), mid = closes[closes.length >> 1] || 0;
      for (const o of panel.overlay || []) {
        const values = (chart.fields || {})[o.field] || [];
        const vals = values.filter(v => v !== null && v !== undefined).sort((a, b) => a - b), fmid = vals[vals.length >> 1];
        const priceLike = mid && fmid && fmid / mid > .7 && fmid / mid < 1.4;
        const line = lw.addLineSeries({ color: o.color, lineWidth: 1.6, priceScaleId: priceLike ? 'right' : 'f_' + o.field, priceLineVisible: false, lastValueVisible: false,
          crosshairMarkerVisible: false, priceFormat: { type: 'custom', formatter: v => TR.short(v), minMove: 1e-6 } });
        if (!priceLike) line.priceScale().applyOptions({ scaleMargins: { top: .08, bottom: .22 } });
        line.setData(grid.map(x => { const i = index.get(x); return i === undefined || values[i] === null || values[i] === undefined ? { time: x } : { time: x, value: values[i] }; }));
        lines.set(o.field, line);
      }
      // 進出場：K 棒上下的箭頭 + 成交價的點
      const markers = [], points = [];
      for (const [time, list] of events) for (const e of list) {
        markers.push({ time, position: e.kind === 'open' ? 'belowBar' : 'aboveBar', color: markCol(e.trade, e.kind), shape: e.kind === 'open' ? 'arrowUp' : 'arrowDown', text: e.label });
        if (e.price !== null && e.price !== undefined) points.push({ time, value: e.price, color: markCol(e.trade, e.kind) });
      }
      markers.sort((a, b) => a.time - b.time);
      main.setMarkers(markers);
      if (points.length) {
        const dots = lw.addLineSeries({ lineVisible: false, pointMarkersVisible: true, pointMarkersRadius: 4, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: () => null });
        const merged = new Map(); for (const p of points.sort((a, b) => a.time - b.time)) merged.set(p.time, p);
        dots.setData([...merged.values()]);
      }
    } else {
      const values = (chart.fields || {})[panel.field] || [];
      main = lw.addLineSeries({ color: panel.color || c.accent, lineWidth: 1.6, priceLineVisible: false, lastValueVisible: true,
        priceFormat: { type: 'custom', formatter: v => TR.short(v), minMove: 1e-6 } });
      main.setData(grid.map(x => { const i = index.get(x); return i === undefined || values[i] === null || values[i] === undefined ? { time: x } : { time: x, value: values[i] }; }));
    }
    const item = { lw, main, panel, over };
    charts.push(item);
    // 進出場的垂直虛線 (Plotly 版的 shapes)，畫在每個面板
    const drawLines = () => {
      const w = el.clientWidth;
      over.innerHTML = vlines.map(v => { const x = lw.timeScale().timeToCoordinate(v.t); return x === null || x < 0 || x > w ? '' : `<i style="left:${x}px;border-color:${v.color}"></i>`; }).join('');
    };
    item.drawLines = drawLines;
    lw.timeScale().subscribeVisibleLogicalRangeChange(range => {
      drawLines();
      if (syncing || !range) return;
      syncing = true; for (const other of charts) if (other !== item) other.lw.timeScale().setVisibleLogicalRange(range); syncing = false;
    });
    lw.subscribeCrosshairMove(param => {
      if (!param.time || !param.point) { tip.hidden = true; if (!syncing) { syncing = true; for (const o of charts) if (o !== item) o.lw.clearCrosshairPosition(); syncing = false; } return; }
      tip.innerHTML = tipFor(panel, param.time); tip.hidden = !tip.innerHTML;
      const x = param.point.x + 16, w = el.clientWidth;
      tip.style.left = (x + tip.offsetWidth > w ? Math.max(0, param.point.x - tip.offsetWidth - 16) : x) + 'px';
      tip.style.top = Math.max(4, Math.min(param.point.y - 10, el.clientHeight - tip.offsetHeight - 4)) + 'px';
      if (syncing) return;
      syncing = true;
      for (const o of charts) if (o !== item) {
        const i = index.get(param.time);
        const v = o.panel.key === 'price' ? chart.c?.[i] : (chart.fields || {})[o.panel.field]?.[i];
        if (v !== null && v !== undefined) o.lw.setCrosshairPosition(v, param.time, o.main); else o.lw.clearCrosshairPosition();
      }
      syncing = false;
    });
    el.addEventListener('mouseleave', () => { tip.hidden = true; });
    new ResizeObserver(drawLines).observe(el);
  }
  if (charts.length) { charts[0].lw.timeScale().fitContent(); charts.forEach(ch => setTimeout(ch.drawLines, 50)); }
  return { charts, lines, remove() { for (const ch of charts) try { ch.lw.remove(); } catch (_) {} } };
};

// ------------------------------------------------------------ SVG 圖 (線、色帶、點；左右兩個縱軸；滑鼠移上顯示數值)
function ticks(min, max, count = 5) { if (!(max > min)) { max = min + 1; } return G.niceTicks(min, max, count); }
TR.xy = (el, { height = 280, title = '', xLabel = '', yLabel = '', y2Label = '', y2Range = null, series = [], vlines = [], hlines = [], xFormat = v => TR.short(v), yFormat = v => TR.short(v), tipTitle = x => `${esc(xLabel)} ${esc(xFormat(x))}` }) => {
  const draw = () => {
    const c = G.colors(), width = Math.max(280, el.clientWidth || 600);
    const pad = { l: 64, r: y2Label || y2Range ? 58 : 14, t: title ? 26 : 12, b: xLabel ? 44 : 28 };
    const xs = [], ys = [], y2s = [];
    for (const s of series) {
      for (const x of s.x) if (x !== null && x !== undefined) xs.push(x);
      const target = s.axis === 'y2' ? y2s : ys;
      for (const k of ['y', 'y0', 'y1']) for (const v of s[k] || []) if (v !== null && v !== undefined && isFinite(v)) target.push(v);
    }
    for (const h of hlines) if (isFinite(h.y)) ys.push(h.y);
    if (!xs.length) { el.innerHTML = '<p class="empty">沒有可繪製的資料。</p>'; return; }
    let xmin = Math.min(...xs), xmax = Math.max(...xs); if (xmin === xmax) { xmin -= 1; xmax += 1; }
    let ymin = ys.length ? Math.min(...ys) : 0, ymax = ys.length ? Math.max(...ys) : 1; if (ymin === ymax) { ymin -= 1; ymax += 1; }
    const yp = (ymax - ymin) * .06; ymin -= yp; ymax += yp;
    const [r2min, r2max] = y2Range || (y2s.length ? [Math.min(...y2s), Math.max(...y2s)] : [0, 1]);
    const W = width - pad.l - pad.r, H = height - pad.t - pad.b;
    const X = x => pad.l + (x - xmin) / (xmax - xmin) * W, Y = y => pad.t + (ymax - y) / (ymax - ymin) * H, Y2 = y => pad.t + (r2max - y) / (r2max - r2min) * H;
    let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="${esc(title || yLabel)}">`;
    if (title) svg += `<text x="${pad.l}" y="16" class="cap">${esc(title)}</text>`;
    for (const v of ticks(ymin, ymax)) svg += `<line x1="${pad.l}" x2="${width - pad.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${esc(yFormat(v))}</text>`;
    if (y2Label || y2Range) for (const v of ticks(r2min, r2max, 4)) svg += `<text x="${width - pad.r + 6}" y="${Y2(v) + 4}" class="tick">${esc(G.fmt(v, 1))}</text>`;
    const xt = ticks(xmin, xmax, Math.max(3, Math.floor(W / 90)));
    for (const v of xt) if (v >= xmin && v <= xmax) svg += `<text x="${X(v)}" y="${height - pad.b + 16}" text-anchor="middle" class="tick">${esc(xFormat(v))}</text>`;
    if (xLabel) svg += `<text x="${pad.l + W / 2}" y="${height - 6}" text-anchor="middle" class="tick">${esc(xLabel)}</text>`;
    if (yLabel) svg += `<text transform="translate(12 ${pad.t + H / 2}) rotate(-90)" text-anchor="middle" class="tick">${esc(yLabel)}</text>`;
    if (y2Label) svg += `<text transform="translate(${width - 8} ${pad.t + H / 2}) rotate(90)" text-anchor="middle" class="tick">${esc(y2Label)}</text>`;
    svg += `<line x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${pad.t + H}" class="axis"/>`;
    // 參考線的文字不畫在圖上 (會被折線擋住)：滑鼠移到線附近才加粗並在提示中顯示
    hlines.forEach((h, k) => { if (isFinite(h.y)) svg += `<line data-h="${k}" x1="${pad.l}" x2="${width - pad.r}" y1="${Y(h.y)}" y2="${Y(h.y)}" stroke="${h.color || c.muted}" stroke-width="1"${h.dash ? ' stroke-dasharray="4 3"' : ''}/>`; });
    for (const v of vlines) if (v >= xmin && v <= xmax) svg += `<line x1="${X(v)}" x2="${X(v)}" y1="${pad.t}" y2="${pad.t + H}" stroke="${c.muted}" stroke-dasharray="2 3"/>`;
    const store = 'trades.legend.' + (title || yLabel || 'xy'), hiddenName = n => G.legendHidden(store, n);
    for (const s of series) {
      const Yf = s.axis === 'y2' ? Y2 : Y;
      svg += `<g${s.name ? ` data-s="${esc(s.name)}"` : ''}>`;
      if (s.type === 'band') {
        let d = '', back = [];
        const segs = [];
        s.x.forEach((x, i) => { const a = s.y0[i], b = s.y1[i]; if (a === null || b === null || a === undefined || b === undefined) { if (back.length) segs.push(back); back = []; } else back.push([X(x), Yf(a), Yf(b)]); });
        if (back.length) segs.push(back);
        for (const seg of segs) d += 'M' + seg.map(p => `${p[0]},${p[2]}`).join('L') + 'L' + seg.slice().reverse().map(p => `${p[0]},${p[1]}`).join('L') + 'Z';
        svg += `<path d="${d}" fill="${s.color}" stroke="none"/>`;
      } else if (s.type === 'line') {
        let d = '', pen = false;
        s.x.forEach((x, i) => { const y = s.y[i]; if (y === null || y === undefined || !isFinite(y)) { pen = false; return; } d += (pen ? 'L' : 'M') + X(x) + ',' + Yf(y); pen = true; });
        svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}"${s.dash ? ' stroke-dasharray="6 4"' : ''}/>`;
      } else if (s.type === 'points') {
        s.x.forEach((x, i) => { const y = s.y[i]; if (y === null || y === undefined) return;
          svg += s.shape === 'diamond' ? `<path d="M${X(x)},${Yf(y) - 6}L${X(x) + 6},${Yf(y)}L${X(x)},${Yf(y) + 6}L${X(x) - 6},${Yf(y)}Z" fill="${s.color}"/>`
            : s.shape === 'up' ? `<path d="M${X(x)},${Yf(y) - 7}L${X(x) + 6},${Yf(y) + 5}L${X(x) - 6},${Yf(y) + 5}Z" fill="${s.color}"/>`
              : s.shape === 'down' ? `<path d="M${X(x)},${Yf(y) + 7}L${X(x) + 6},${Yf(y) - 5}L${X(x) - 6},${Yf(y) - 5}Z" fill="${s.color}"/>`
                : `<circle cx="${X(x)}" cy="${Yf(y)}" r="4" fill="${s.color}"/>`; });
      }
      svg += '</g>';
    }
    svg += `<line class="tr-guide" x1="0" x2="0" y1="${pad.t}" y2="${pad.t + H}" stroke="${c.muted}" visibility="hidden"/><rect class="hit" x="${pad.l}" y="${pad.t}" width="${W}" height="${H}" fill="transparent"/></svg>`;
    const legend = series.filter(s => s.name && !s.hideLegend);
    el.innerHTML = svg;
    // 圖例點一下顯示／隱藏該線 (同名的線、色帶、點一起切換；記住選擇)
    const names = [...new Map(legend.map(s => [s.name, s])).values()];
    if (names.length > 1) el.append(G.legendSvg(el, names.map(s => ({ name: s.name, color: s.color, dash: s.dash })), store));
    const hit = el.querySelector('.hit'), guide = el.querySelector('.tr-guide');
    const all = [...new Set(xs)].sort((a, b) => a - b);
    const labeled = hlines.map((h, k) => [h, k]).filter(([h]) => h.label && isFinite(h.y));
    hit.addEventListener('mousemove', e => {
      const box = hit.getBoundingClientRect(), x = xmin + (e.clientX - box.left) / box.width * (xmax - xmin);
      const my = pad.t + (e.clientY - box.top) / box.height * H, near = labeled.filter(([h]) => Math.abs(Y(h.y) - my) <= 6);
      for (const [h, k] of labeled) el.querySelector(`line[data-h="${k}"]`)?.setAttribute('stroke-width', near.some(n => n[1] === k) ? 2.5 : 1);
      let best = all[0]; for (const v of all) if (Math.abs(v - x) < Math.abs(best - x)) best = v;
      guide.setAttribute('x1', X(best)); guide.setAttribute('x2', X(best)); guide.setAttribute('visibility', 'visible');
      let html = near.map(([h]) => `<b style="color:${h.color || c.muted}">${esc(h.label)}</b><br>`).join('') + tipTitle(best);
      for (const s of series) {
        if (!s.name || s.type === 'band' && !s.tip || hiddenName(s.name)) continue;
        const i = s.x.indexOf(best); if (i < 0) continue;
        html += s.tip ? s.tip(i) : (s.y[i] === null || s.y[i] === undefined ? '' : `<br><span style="color:${s.color}">${esc(s.name)}</span> ${esc(yFormat(s.y[i]))}`);
      }
      G.showTip(html, e);
    });
    hit.addEventListener('mouseleave', () => { guide.setAttribute('visibility', 'hidden'); G.hideTip();
      for (const [, k] of labeled) el.querySelector(`line[data-h="${k}"]`)?.setAttribute('stroke-width', 1); });
  };
  draw();
  const observer = new ResizeObserver(() => { if (!el.isConnected) { observer.disconnect(); return; } if (Math.abs((el._w || 0) - el.clientWidth) > 4) { el._w = el.clientWidth; draw(); } });
  el._w = el.clientWidth; observer.observe(el);
};

// 箱型圖 (Plotly box：四分位、1.5 IQR 鬚、離群點)
TR.boxes = (el, groups, { height = 300, yLabel = '' } = {}) => {
  const c = G.colors(), width = Math.max(280, el.clientWidth || 500), pad = { l: 64, r: 14, t: 12, b: 34 };
  const all = groups.flatMap(g => [g.low, g.high, ...(g.outliers || []).filter(v => v !== null)]);
  let min = Math.min(...all), max = Math.max(...all); if (min === max) { min -= 1; max += 1; }
  const p = (max - min) * .05; min -= p; max += p;
  const H = height - pad.t - pad.b, W = width - pad.l - pad.r, Y = v => pad.t + (max - v) / (max - min) * H, step = W / groups.length;
  let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="分布箱型圖">`;
  for (const v of ticks(min, max)) svg += `<line x1="${pad.l}" x2="${width - pad.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${esc(TR.short(v))}</text>`;
  if (yLabel) svg += `<text transform="translate(12 ${pad.t + H / 2}) rotate(-90)" text-anchor="middle" class="tick">${esc(yLabel)}</text>`;
  groups.forEach((g, i) => {
    const color = c[g.color] || g.color, cx = pad.l + step * (i + .5), bw = Math.min(90, step * .45);
    svg += `<g class="bar" data-i="${i}"><rect class="hit" x="${cx - step / 2}" y="${pad.t}" width="${step}" height="${H}"/>
      <line x1="${cx}" x2="${cx}" y1="${Y(g.high)}" y2="${Y(g.q3)}" stroke="${color}"/><line x1="${cx}" x2="${cx}" y1="${Y(g.q1)}" y2="${Y(g.low)}" stroke="${color}"/>
      <line x1="${cx - bw / 4}" x2="${cx + bw / 4}" y1="${Y(g.high)}" y2="${Y(g.high)}" stroke="${color}"/><line x1="${cx - bw / 4}" x2="${cx + bw / 4}" y1="${Y(g.low)}" y2="${Y(g.low)}" stroke="${color}"/>
      <rect x="${cx - bw / 2}" y="${Y(g.q3)}" width="${bw}" height="${Math.max(1, Y(g.q1) - Y(g.q3))}" fill="${G.alpha(color, .25)}" stroke="${color}"/>
      <line x1="${cx - bw / 2}" x2="${cx + bw / 2}" y1="${Y(g.median)}" y2="${Y(g.median)}" stroke="${color}" stroke-width="2"/>
      ${(g.outliers || []).filter(v => v !== null).map(v => `<circle cx="${cx}" cy="${Y(v)}" r="2.5" fill="none" stroke="${color}"/>`).join('')}</g>
      <text x="${cx}" y="${height - 10}" text-anchor="middle" class="tick">${esc(g.label)}</text>`;
  });
  el.innerHTML = svg + '</svg>';
  el.querySelectorAll('g.bar').forEach(node => {
    const g = groups[+node.dataset.i];
    const html = `<b>${esc(g.label)}</b><br>上鬚 ${TR.num6(g.high)}<br>Q3 ${TR.num6(g.q3)}<br>中位數 ${TR.num6(g.median)}<br>Q1 ${TR.num6(g.q1)}<br>下鬚 ${TR.num6(g.low)}<br>平均 ${TR.num6(g.mean)}`;
    node.addEventListener('mouseenter', e => G.showTip(html, e)); node.addEventListener('mousemove', G.moveTip); node.addEventListener('mouseleave', G.hideTip);
  });
};

// 瀑布圖 (基礎倉、加碼、成本 → 淨損益)
TR.waterfall = (el, parts, { height = 220 } = {}) => {
  const c = G.colors(), width = Math.max(220, el.clientWidth || 300), pad = { l: 56, r: 8, t: 16, b: 28 };
  let run = 0; const bars = parts.map(p => { const start = run; run += p.value || 0; return { ...p, start, end: run }; });
  bars.push({ label: '淨損益', value: run, start: 0, end: run, total: true });
  const all = bars.flatMap(b => [b.start, b.end, 0]);
  let min = Math.min(...all), max = Math.max(...all); if (min === max) max = min + 1;
  const p = (max - min) * .12; min -= p; max += p;
  const H = height - pad.t - pad.b, W = width - pad.l - pad.r, Y = v => pad.t + (max - v) / (max - min) * H, step = W / bars.length;
  let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="損益拆解瀑布圖">`;
  for (const v of ticks(min, max, 4)) svg += `<line x1="${pad.l}" x2="${width - pad.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${esc(G.fmt(v, 0))}</text>`;
  bars.forEach((b, i) => {
    const x = pad.l + step * i + step * .2, w = step * .6, top = Y(Math.max(b.start, b.end)), h = Math.max(1, Math.abs(Y(b.start) - Y(b.end)));
    const color = b.total ? c.accent : b.value >= 0 ? c.up : c.down;
    svg += `<g class="bar" data-i="${i}"><rect class="hit" x="${pad.l + step * i}" y="${pad.t}" width="${step}" height="${H}"/><rect x="${x}" y="${top}" width="${w}" height="${h}" rx="3" fill="${color}"/>
      <text x="${x + w / 2}" y="${top - 4}" text-anchor="middle" class="tick">${esc(G.fmt(b.value, 0))}</text></g><text x="${x + w / 2}" y="${height - 9}" text-anchor="middle" class="tick">${esc(b.label)}</text>`;
    if (i < bars.length - 1) svg += `<line x1="${x + w}" x2="${pad.l + step * (i + 1) + step * .2}" y1="${Y(b.end)}" y2="${Y(b.end)}" stroke="${c.muted}" stroke-dasharray="2 2"/>`;
  });
  el.innerHTML = svg + '</svg>';
  el.querySelectorAll('g.bar').forEach(node => {
    const b = bars[+node.dataset.i], html = `<b>${esc(b.label)}</b><br>${esc(G.signed(b.value, 0))}${b.total ? '' : `<br>累計 ${esc(G.fmt(b.end, 0))}`}`;
    node.addEventListener('mouseenter', e => G.showTip(html, e)); node.addEventListener('mousemove', G.moveTip); node.addEventListener('mouseleave', G.hideTip);
  });
};
})();
