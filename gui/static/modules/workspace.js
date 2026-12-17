// ② 策略編輯 & 測試的補充功能 (與舊版回測平台相同)：
//   回測紀錄 ⌄ 列表 (每筆 Summary 預覽、★ Benchmark／標記／× 刪除)、清除回測紀錄 (保留 Benchmark，滑過有說明)、
//   完整 Summary 並排比較、導覽列「最新 MM/DD HH:MM」、
//   編輯器折疊層級 L1–L4 (Ctrl+K 後按 1–4 或 Ctrl+1–4、Ctrl+K J 展開)、Ln/Col、中文搜尋／取代、拖曳調整編輯區高度、
//   策略編輯視窗 (Ctrl+E：可拖曳／縮放／最大化，附 Summary、與已儲存版本的差異及回測佇列；Esc 關閉，開啟狀態與位置會記住)、
//   各類別檢視與復原紀錄跨重新整理保存
(() => {
  const G = window.GUI;
  if (!G) return;
  const $ = id => document.getElementById(id);
  const { esc, api, toast } = G;

  // ------------------------------------------------------------ 回測紀錄列表與清除
  const perf = $('wsHistory')?.closest('.ws-perf');
  if (!perf) return;
  const more = document.createElement('details');
  more.className = 'menu-pop wsx-more';
  // 點績效列的「回測總損益」展開列表；原生 select 隱藏 (仍負責目前選取與 change 流程)，summary 不顯示
  more.innerHTML = `<summary tabindex="-1" aria-hidden="true"></summary>
    <div class="pop wsx-pop" role="dialog" aria-label="回測紀錄列表">
      <div class="wsx-pop-head"><b id="wsxTitle">回測紀錄</b><span class="note">點選紀錄會固定顯示完整 Summary，可再點另一筆並排比較</span></div>
      <div class="wsx-list" id="wsxList"></div>
      <div class="wsx-pop-foot">
        <button type="button" class="btn danger" id="wsxClear" aria-describedby="wsxClearTip">清除回測紀錄</button>
        <span id="wsxClearTip" hidden></span>
      </div>
    </div>`;
  $('wsHistory').after(more);
  const recBtn = () => $('wsMetrics').querySelector('[data-rec]');
  const syncExpanded = () => recBtn()?.setAttribute('aria-expanded', String(more.open));
  new MutationObserver(syncExpanded).observe($('wsMetrics'), { childList: true });
  $('wsMetrics').addEventListener('click', e => { if (e.target.closest('[data-rec]')) more.open = !more.open; });
  $('wsMetrics').addEventListener('keydown', e => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.closest('[data-rec]')) { e.preventDefault(); more.open = !more.open; }
  });
  let previews = [], previewKey = '', clearSeen;
  const armed = { id: null, timer: 0 };   // 列表 × 刪除：按兩次才刪除

  const clearHelp = () => `只清除 ${G.mode} 紀錄，保留目前 Benchmark（手動或自動指定）；未指定時才保留最高總損益的一筆。已送出的回測結果稍後一併清理。`;
  // 回測結果寫入快照或清除紀錄期間暫停修改紀錄 (與舊版 history_writing 相同)
  function historyBusy() {
    if (G.progress?.saving) return '回測結果仍在寫入快照，請稍候再修改回測紀錄';
    if (G.results?.history?.clearing) return '回測紀錄正在清除中，請稍候再修改回測紀錄';
    return '';
  }

  async function loadPreviews(render = true) {
    const key = `${G.mode}|${JSON.stringify((G.results?.history?.cards || []).map(c => c.id + c.benchmark + c.marked + c.title))}`;
    if (key !== previewKey) {
      try { previews = (await api(`/api/bt/previews?mode=${G.mode}`)).items || []; previewKey = key; }
      catch (error) { previews = []; }
    }
    if (render) renderList();
    refreshPinned();
  }
  const ICON_STAR = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9Z"/></svg>';
  const ICON_MARK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4h10v16l-5-4-5 4Z"/></svg>';
  function renderList() {
    const history = G.results?.history || {}, cards = history.cards || [];
    $('wsxTitle').textContent = `回測紀錄 · ${G.mode}`;
    const busy = !!historyBusy();
    $('wsxList').innerHTML = cards.length ? cards.map(c => `<div class="wsx-item${c.id === history.current ? ' on' : ''}${c.marked ? ' marked' : ''}" data-id="${esc(c.id)}">
        <button type="button" class="wsx-card" data-id="${esc(c.id)}" aria-pressed="${c.id === history.current}">
          <b>${c.benchmark ? '★ ' : ''}${c.marked ? '◆ ' : ''}${esc(c.title)}</b><span>${esc(c.time)}</span><span class="num">${esc(c.profit)}</span>${c.holdout ? '<span class="wsx-tag">🔒保留期</span>' : ''}
        </button>
        <span class="wsx-acts">
          <button type="button" class="wsx-act" data-a="bench" aria-pressed="${c.benchmark}" title="設為 Benchmark（績效比較基準）" aria-label="設為 Benchmark"${busy ? ' aria-disabled="true"' : ''}>${ICON_STAR}</button>
          <button type="button" class="wsx-act" data-a="mark" aria-pressed="${c.marked}" title="${c.marked ? '取消此回測標記' : '標記此回測（僅標色）'}" aria-label="標記回測紀錄"${busy ? ' aria-disabled="true"' : ''}>${ICON_MARK}</button>
          <button type="button" class="wsx-act danger${armed.id === c.id ? ' armed' : ''}" data-a="delete" title="${armed.id === c.id ? '再按一次確認刪除' : '刪除此回測紀錄 (按兩次)'}" aria-label="刪除回測紀錄"${busy ? ' aria-disabled="true"' : ''}>×</button>
        </span>
      </div>`).join('') : `<p class="empty">尚無回測紀錄</p>`;
    const p = G.progress || {};
    const pending = !!(p.running || p.queued || p.saving);
    const clear = $('wsxClear');
    clear.disabled = !!history.clearing || !history.count || (history.count === 1 && !pending);
    clear.textContent = history.clearing ? '清除中…' : '清除回測紀錄';
    $('wsxClearTip').textContent = clearHelp();
  }
  more.addEventListener('toggle', () => { syncExpanded(); if (more.open) loadPreviews(); else hideClearTip(); });
  document.addEventListener('click', e => { if (more.open && !more.contains(e.target) && !e.target.closest('.wsx-compare,.wsx-summary,#wsMetrics [data-rec]')) more.open = false; });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !more.open) return;
    if (pinned.length || popup) return;   // 先關閉 Summary，再按一次 Esc 才收起列表
    more.open = false; recBtn()?.focus();
  });
  async function itemAction(button, id) {
    const busy = historyBusy();
    if (busy) { G.focusField(button, busy); return; }
    const card = (G.results?.history?.cards || []).find(c => c.id === id);
    if (!card) return;
    const kind = button.dataset.a;
    if (kind === 'delete' && armed.id !== id) {
      clearTimeout(armed.timer); armed.id = id;
      armed.timer = setTimeout(() => { armed.id = null; renderList(); }, 4000);
      renderList(); toast('再按一次刪除這筆回測紀錄');
      $('wsxList').querySelector(`.wsx-item[data-id="${CSS.escape(id)}"] [data-a="delete"]`)?.focus();
      return;
    }
    clearTimeout(armed.timer); armed.id = null;
    const [path, body] = kind === 'bench' ? ['/api/bt/benchmark', { id }]
      : kind === 'mark' ? ['/api/bt/mark', { id, marked: !card.marked }] : ['/api/bt/delete', { id }];
    try {
      const result = await api(path, { method: 'POST', body });
      toast(result.message);
      if (kind === 'delete') pinned = pinned.filter(p => p.id !== id);
      G.refreshResults();
    } catch (error) {
      const target = $('wsxList').querySelector(`.wsx-item[data-id="${CSS.escape(id)}"] [data-a="${kind}"]`) || button;
      G.focusField(target, error.message);
    }
  }
  $('wsxList').addEventListener('click', e => {
    const act = e.target.closest('.wsx-act');
    if (act) { e.stopPropagation(); itemAction(act, act.closest('.wsx-item').dataset.id); return; }
    const card = e.target.closest('.wsx-card');
    if (!card) return;
    const select = $('wsHistory');
    if (select.value !== card.dataset.id) { select.value = card.dataset.id; select.dispatchEvent(new Event('change')); }
    pinSummary(card.dataset.id);   // 與舊版相同：點選後固定顯示該筆完整 Summary；再點另一筆則並排比較
  });

  // 完整 Summary：指標停在回測紀錄上 3 秒 (與舊版相同) 顯示預覽；點選紀錄則固定，最多兩筆並排比較，× 或 Esc 全部關閉
  const HOVER_DELAY = 3000, MAX_PINNED = 2;
  let popup = null, showTimer = 0, hideTimer = 0, pinned = [], compare = null;
  function summaryTable(item) {
    return `<table>${item.rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${esc(v)}</td></tr>`).join('')}</table>`;
  }
  function closePreview() { clearTimeout(showTimer); clearTimeout(hideTimer); popup?.remove(); popup = null; }
  function closeAll() { closePreview(); pinned = []; compare?.remove(); compare = null; }
  function scheduleClose() { clearTimeout(hideTimer); hideTimer = setTimeout(closePreview, 250); }
  function anchorRect() {
    const pop = more.open ? more.querySelector('.wsx-pop') : null;
    return (pop || recBtn() || perf).getBoundingClientRect();
  }
  function place(el, wide) {
    const r = anchorRect(), side = more.open;
    const width = el.getBoundingClientRect().width;
    let left = side ? r.right + 8 : r.left;
    if (left + width > innerWidth - 12) left = side ? r.left - width - 8 : innerWidth - width - 12;
    const top = Math.max(12, Math.min(innerHeight - 132, side ? r.top : r.bottom + 6));
    el.style.left = Math.max(12, left) + 'px';
    el.style.top = top + 'px';
    el.style.maxHeight = Math.max(120, innerHeight - top - 12) + 'px';
    if (wide) el.style.maxWidth = (innerWidth - 24) + 'px';
  }
  async function showPreview(id) {
    if (pinned.length) return;   // 已固定比較時不再跳出預覽 (與舊版相同)
    await loadPreviews(false);
    const item = previews.find(p => p.id === id);
    if (!item || pinned.length) return;
    closePreview();
    popup = document.createElement('section');
    popup.className = 'wsx-summary';
    popup.setAttribute('role', 'dialog');
    popup.setAttribute('aria-label', '完整 Summary');
    popup.innerHTML = `<header><strong>${esc(item.title)} · 完整 Summary</strong><button type="button" data-pin title="固定顯示，可再固定另一筆並排比較" aria-label="固定此摘要">📌</button><button type="button" data-close aria-label="關閉摘要">×</button></header>${summaryTable(item)}`;
    popup.querySelector('[data-close]').onclick = closePreview;
    popup.querySelector('[data-pin]').onclick = () => pinSummary(id);
    popup.onpointerenter = () => clearTimeout(hideTimer);
    popup.onpointerleave = scheduleClose;
    document.body.append(popup);
    place(popup);
  }
  async function pinSummary(id) {
    closePreview();
    await loadPreviews(false);
    const item = previews.find(p => p.id === id);
    if (!item) return;
    pinned = [...pinned.filter(p => p.id !== id), { id }].slice(-MAX_PINNED);
    renderPinned(true);
  }
  function renderPinned(focus) {
    pinned = pinned.filter(p => previews.some(x => x.id === p.id));
    if (!pinned.length) { compare?.remove(); compare = null; return; }
    if (!compare) {
      compare = document.createElement('section');
      compare.className = 'wsx-compare';
      compare.setAttribute('role', 'dialog');
      compare.setAttribute('aria-label', '摘要比較');
      document.body.append(compare);
    }
    compare.innerHTML = pinned.map(({ id }) => {
      const item = previews.find(p => p.id === id);
      return `<section class="wsx-summary pinned" data-id="${esc(id)}" aria-label="完整 Summary"><header><strong>${esc(item.title)} · 完整 Summary</strong><button type="button" data-close aria-label="關閉全部摘要" title="關閉全部摘要 (Esc)">×</button></header>${summaryTable(item)}</section>`;
    }).join('');
    compare.querySelectorAll('[data-close]').forEach(b => { b.onclick = closeAll; });
    place(compare, true);
    if (focus) compare.querySelector('section:last-child [data-close]')?.focus({ preventScroll: true });
  }
  function refreshPinned() { if (pinned.length) renderPinned(false); }
  function hoverable(el, idOf) {
    el.addEventListener('pointerover', e => {
      if (e.target.closest('.wsx-act')) { clearTimeout(showTimer); return; }
      const id = idOf(e);
      if (!id) return;
      clearTimeout(hideTimer); clearTimeout(showTimer);
      const anchor = e.target.closest('.wsx-card,[data-rec]') || el;
      showTimer = setTimeout(() => { if (anchor.matches(':hover')) showPreview(id); }, HOVER_DELAY);
    });
    el.addEventListener('pointerout', e => { if (!el.contains(e.relatedTarget)) { clearTimeout(showTimer); scheduleClose(); } });
  }
  hoverable($('wsMetrics'), e => e.target.closest('[data-rec]') ? $('wsHistory').value : '');
  hoverable($('wsxList'), e => e.target.closest('.wsx-card')?.dataset.id);
  $('wsMetrics').addEventListener('mousedown', e => { if (e.target.closest('[data-rec]')) { clearTimeout(showTimer); closePreview(); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && (popup || pinned.length)) { e.preventDefault(); closeAll(); } }, true);
  document.addEventListener('pointerdown', e => {
    if (popup && !popup.contains(e.target) && !e.target.closest('.wsx-card')) closePreview();
  });
  addEventListener('resize', () => { if (popup) place(popup); if (compare) place(compare, true); });
  addEventListener('hashchange', closeAll);

  // 清除紀錄的說明 (滑過或鍵盤聚焦時顯示，與舊版相同)
  function showClearTip(e) {
    const button = $('wsxClear');
    if (button.disabled) return;
    const r = button.getBoundingClientRect();
    G.showTip(esc(clearHelp()), e?.clientX !== undefined ? e : { clientX: r.left, clientY: r.top });
  }
  function hideClearTip() { G.hideTip(); }
  $('wsxClear').addEventListener('pointerenter', showClearTip);
  $('wsxClear').addEventListener('pointermove', e => G.moveTip(e));
  $('wsxClear').addEventListener('focus', () => showClearTip());
  for (const type of ['pointerleave', 'blur', 'click']) $('wsxClear').addEventListener(type, hideClearTip);
  $('wsxClear').onclick = async () => {
    hideClearTip();
    if (!confirm(`清除 ${G.mode} 的回測紀錄 (保留 Benchmark)？`)) return;
    $('wsxClear').disabled = true;
    try {
      await api('/api/bt/clear', { method: 'POST', body: { mode: G.mode } });
      toast('已從列表移除紀錄，背景正在清理快照。');
      more.open = false;
      closeAll();
      G.refreshResults();
      watchClear();
    } catch (error) { renderList(); G.focusField($('wsxClear'), error.message); }
  };
  // 背景清理結束後快照會變動；此外每 2 秒查一次直到清除完成，以便顯示結果
  let clearTimer = 0;
  function watchClear() {
    clearTimeout(clearTimer);
    clearTimer = setTimeout(() => G.refreshResults(), 2000);
  }

  function navStatus() {
    const nav = $('navWorkspace');
    if (!nav || !G.native) return;
    const p = G.progress || {};
    if (p.running || p.queued) return;  // 回測中由進度顯示
    const latest = G.results?.history?.latest;
    nav.textContent = latest ? `最新 ${latest}` : '';
  }

  // 開啟網站時不在 ② 頁也顯示最新紀錄時間
  api('/api/bt/latest').then(r => { const nav = $('navWorkspace'); if (nav && G.native && !nav.textContent && r.latest) nav.textContent = `最新 ${r.latest}`; }).catch(() => {});

  G.onResults(results => {
    const history = results?.history || {};
    const result = history.clear_result;
    if (clearSeen === undefined) clearSeen = result?.id || null;  // 只提示這次開啟後完成的清除
    else if (result && result.id !== clearSeen) {
      clearSeen = result.id;
      if (result.error) toast(`清除回測紀錄失敗：${result.error}`, true);
      else toast(`已清除 ${result.removed} 筆 ${result.mode} 紀錄，保留 Benchmark。`);
    }
    if (history.clearing) watchClear();
    navStatus();
    if (more.open || pinned.length) loadPreviews(more.open); else renderList();
    if (expanded) { renderWinMetrics(); renderSide(); }
  });

  // ------------------------------------------------------------ 編輯器
  const card = $('wsEditor')?.closest('.ws-editor');
  const head = $('wsClasses')?.closest('.head');
  if (!card || !head) return;
  const tools = document.createElement('div');
  tools.className = 'wsx-tools';
  tools.innerHTML = `<label class="wsx-fold"><span>折疊層級</span><select id="wsxFold" aria-label="折疊層級" title="折疊層級 (Ctrl+K 後按 1–4 或 Ctrl+1–4；Ctrl+K J 全部展開)">
      <option value="1">L1</option><option value="2">L2</option><option value="3">L3</option><option value="4">L4</option><option value="all" selected>全部展開</option></select></label>
    <button type="button" class="icon-btn" id="wsxExpand" title="在大視窗編輯策略並回測 (Ctrl+E)，Esc 關閉" aria-label="開啟策略編輯視窗" aria-pressed="false">⤢</button>`;
  head.append(tools);
  const foot = document.createElement('div');
  foot.className = 'wsx-foot';
  foot.innerHTML = `<span id="wsxPos">Ln 1, Col 1</span>
    <span class="wsx-grip" id="wsxGrip" role="separator" aria-orientation="horizontal" tabindex="0" aria-label="拖曳調整編輯區高度" title="拖曳調整編輯區高度 (↑↓ 微調，雙擊還原)">⠿</span>`;
  $('wsEditor').after(foot);
  // 儲存／執行回測／資料操作 (含儲存狀態與說明) 放在編輯區右下角、拖曳調整高度圖示的左邊
  $('wsxGrip').before(card.querySelector('.ws-run'));
  // 策略編輯視窗的標題列 (拖曳移動) 與右側「差異與佇列」
  const winbar = document.createElement('div');
  winbar.className = 'wsx-winbar';
  winbar.hidden = true;
  winbar.innerHTML = `<div class="wsx-wintitle"><strong>策略編輯器</strong><label class="switch mode-switch" id="wsxMode" title="切換 short／long 回測紀錄，並同步回測 mode；不執行回測。關閉為短線，開啟為長線。"><input type="checkbox" id="wsxModeLong" role="switch" aria-label="長線模式（關閉為短線）"><span aria-hidden="true"></span>長線</label><span class="note" id="wsxWinCaption"></span></div>
    <div class="metrics wsx-winmetrics" id="wsxWinMetrics" aria-live="polite"></div>
    <div class="wsx-winacts">
      <a class="ticker wsx-ticker" id="wsxTicker" href="#live" hidden></a>
      <span class="wsx-runacts" id="wsxRunActs"></span>
      <button type="button" class="btn small" id="wsxSide" aria-pressed="false" title="顯示與已儲存版本的差異，以及回測佇列">差異與佇列</button>
      <button type="button" class="icon-btn" id="wsxMax" title="最大化／還原" aria-label="最大化或還原策略編輯視窗">⤢</button>
      <button type="button" class="icon-btn" id="wsxClose" title="關閉（Esc）" aria-label="關閉策略編輯視窗">✕</button>
    </div>`;
  card.prepend(winbar);
  // 視窗右上角的即時行情：與頁首的行情 (#ticker) 同內容、同樣式，頁首更新時跟著同步
  const syncTicker = () => {
    const from = $('ticker'), to = $('wsxTicker');
    if (!from || !to) return;
    if (to.innerHTML !== from.innerHTML) to.innerHTML = from.innerHTML;
    to.hidden = from.hidden; to.title = from.title;
    to.classList.toggle('stale', from.classList.contains('stale'));
  };
  if ($('ticker')) new MutationObserver(syncTicker).observe($('ticker'), { childList: true, subtree: true, characterData: true, attributes: true });
  syncTicker();
  // 視窗內的短線／長線開關：與回測紀錄列的開關同步
  $('wsxModeLong').checked = G.mode === 'long';
  $('wsxModeLong').onchange = () => { const main = $('wsModeLong'); main.checked = $('wsxModeLong').checked; main.dispatchEvent(new Event('change')); };
  const side = document.createElement('aside');
  side.className = 'wsx-side';
  side.hidden = true;
  side.setAttribute('aria-label', '差異與回測佇列');
  card.append(side);

  const VIEW = name => `gui-ws-view:${name}`, UNDO = name => `gui-ws-undo:${name}`;
  const levels = {};          // 各類別目前的折疊層級
  let attached = new WeakSet(), restoring = false, persistTimer = 0, expanded = false, sideTimer = 0;
  let winRestored = false, queueTimer = 0;

  function hash(text) {
    let h = 2166136261;
    for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
    return text.length + ':' + (h >>> 0).toString(16);
  }
  const encodeFold = fold => ({ start: { ...fold.start }, end: { ...fold.end }, placeholder: fold.placeholder,
    collapseChildren: !!fold.collapseChildren, children: (fold.subFolds || []).map(encodeFold) });
  function decodeFold(data) {
    const Range = ace.require('ace/range').Range, Fold = ace.require('ace/edit_session/fold').Fold;
    for (const point of [data.start, data.end])
      if (!point || !Number.isInteger(point.row) || !Number.isInteger(point.column) || point.row < 0 || point.column < 0) throw Error('Invalid fold');
    const fold = new Fold(new Range(data.start.row, data.start.column, data.end.row, data.end.column), data.placeholder || ' … ');
    fold.collapseChildren = !!data.collapseChildren;
    fold.subFolds.push(...(data.children || []).map(decodeFold));
    return fold;
  }
  const store = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) {} };
  const load = key => { try { return JSON.parse(localStorage.getItem(key) || 'null'); } catch (_) { return null; } };

  function persist(name) {
    const session = G.editor.session(name);
    if (!session || restoring) return;
    const code = session.getValue(), manager = session.getUndoManager();
    const editor = G.editor.ace, active = editor && editor.session === session;
    const previous = load(VIEW(name)) || {};
    const view = { hash: hash(code), folds: session.getAllFolds().map(encodeFold), level: levels[name] || null,
      selection: active ? editor.selection.toJSON() : previous.selection,
      scrollTop: session.getScrollTop(), scrollLeft: session.getScrollLeft() };
    store(VIEW(name), view);
    try {
      store(UNDO(name), { hash: view.hash, history: manager.toJSON(), rev: manager.$rev, maxRev: manager.$maxRev,
        redoBase: manager.$redoStackBaseRev, mark: manager.mark, selections: manager.selections });
    } catch (_) {}
  }
  function queuePersist() {
    clearTimeout(persistTimer);
    persistTimer = setTimeout(() => { const name = G.editor.current; if (name) persist(name); }, 300);
  }
  function restore(name) {
    const session = G.editor.session(name);
    if (!session) return;
    const code = session.getValue(), digest = hash(code);
    restoring = true;
    try {
      const undo = load(UNDO(name));
      if (undo && undo.hash === digest && undo.history) {
        try {
          const manager = session.getUndoManager();
          manager.fromJSON(undo.history);
          manager.$rev = undo.rev; manager.$maxRev = undo.maxRev;
          manager.$redoStackBaseRev = undo.redoBase; manager.mark = undo.mark;
          manager.selections = undo.selections || [];
        } catch (_) {}
      }
      const view = load(VIEW(name));
      if (view) {
        session.unfold();
        if (view.hash === digest) {
          for (const data of view.folds || []) { try { session.addFold(decodeFold(data)); } catch (_) {} }
          levels[name] = view.level || null;
        } else if ([1, 2, 3, 4].includes(view.level)) foldLevel(view.level, session);
        if (view.selection) { try { session.selection.fromJSON(view.selection); } catch (_) {} }
        session.setScrollTop(Number.isFinite(view.scrollTop) ? Math.max(0, view.scrollTop) : 0);
        session.setScrollLeft(Number.isFinite(view.scrollLeft) ? Math.max(0, view.scrollLeft) : 0);
      }
    } finally { restoring = false; }
  }
  function foldLevel(level, session = G.editor.ace?.session) {
    if (!session) return;
    session.unfold();
    // Python 的縮排層級對應 VS Code 的折疊層級指令
    for (let row = session.getLength() - 1; row >= 0; row--) {
      const line = session.getLine(row);
      const leading = line.match(/^\s*/)[0].replace(/\t/g, '    ').length;
      if (line.trim() && Math.floor(leading / 4) === level - 1) {
        const range = session.getFoldWidgetRange(row);
        if (range && range.end.row > range.start.row) { try { session.addFold(' … ', range); } catch (_) {} }
      }
    }
    const name = Object.keys(G.editor.classes()).find(n => G.editor.session(n) === session) || G.editor.current;
    levels[name] = level;
    syncFold();
    queuePersist();
  }
  function unfoldAll() {
    const editor = G.editor.ace;
    if (!editor) return;
    levels[G.editor.current] = null;
    editor.session.unfold();
    syncFold();
    queuePersist();
  }
  function syncFold() { $('wsxFold').value = levels[G.editor.current] ? String(levels[G.editor.current]) : 'all'; }
  function syncPos() {
    const editor = G.editor.ace;
    if (!editor) return;
    const cursor = editor.getCursorPosition();
    $('wsxPos').textContent = `Ln ${cursor.row + 1}, Col ${cursor.column + 1}`;
  }
  $('wsxFold').onchange = () => {
    const value = $('wsxFold').value;
    if (value === 'all') unfoldAll(); else foldLevel(+value);
    G.editor.ace?.focus();
  };

  // 中文搜尋／取代列 (與舊版編輯器相同的標籤)
  const SEARCH_LABELS = { findNext: '下一筆', findPrev: '上一筆', replaceAndFindNext: '取代', replaceAll: '全部取代', toggleReplace: '顯示／隱藏取代',
    toggleRegexpMode: '正規表示式', toggleCaseSensitive: '區分大小寫', toggleWholeWords: '全字比對', searchInSelection: '僅搜尋選取區域' };
  function openSearch(editor, replace) {
    ace.config.loadModule('ace/ext/searchbox', module => {
      module.Search(editor, replace);
      const box = editor.searchBox;
      if (!box) return;
      box.element.setAttribute('role', 'search'); box.element.setAttribute('aria-label', '程式碼搜尋與取代');
      box.searchInput.placeholder = '搜尋程式碼'; box.searchInput.setAttribute('aria-label', '搜尋程式碼');
      box.replaceInput.placeholder = '取代為'; box.replaceInput.setAttribute('aria-label', '取代為');
      for (const [action, label] of Object.entries(SEARCH_LABELS)) {
        const button = box.element.querySelector(`[action="${action}"]`);
        if (!button) continue;
        button.title = label; button.setAttribute('aria-label', label);
        if (['replaceAndFindNext', 'replaceAll'].includes(action)) button.textContent = label;
      }
      const close = box.element.querySelector('.ace_searchbtn_close');
      if (close) { close.title = '關閉搜尋 · Esc'; close.setAttribute('aria-label', '關閉搜尋'); }
    });
  }

  // Ctrl+K 後按 1–4 (或 Ctrl+1–4) 折疊到該層級、J (或 Ctrl+J) 全部展開 (與舊版／VS Code 相同)。
  // 綁在 document 的捕捉階段，Ace 與瀏覽器處理 Ctrl+K 之前就攔下，放大視窗與搜尋列中也有效
  let chordUntil = 0;
  document.addEventListener('keydown', event => {
    const editor = G.editor.ace;
    if (!editor || G.page !== 'workspace' || !editor.container.contains(document.activeElement)) { chordUntil = 0; return; }
    const modifier = event.ctrlKey || event.metaKey;
    const key = (event.key || '').toLowerCase();
    if (['control', 'meta', 'shift', 'alt'].includes(key)) return;
    const digit = /^Digit[1-4]$/.test(event.code) ? event.code.slice(5) : /^Numpad[1-4]$/.test(event.code) ? event.code.slice(6) : null;
    if (modifier && !event.altKey && !event.shiftKey && (key === 'k' || event.code === 'KeyK')) {
      event.preventDefault(); event.stopImmediatePropagation(); chordUntil = Date.now() + 2500; return;
    }
    if (Date.now() < chordUntil && !event.altKey && !event.shiftKey && (digit || key === 'j' || event.code === 'KeyJ')) {
      event.preventDefault(); event.stopImmediatePropagation(); chordUntil = 0;
      if (digit) foldLevel(+digit); else unfoldAll();
      return;
    }
    chordUntil = 0;
  }, true);

  function attach(strategy, forced) {
    const editor = G.editor.ace;
    if (!editor || !strategy) return;
    for (const name of strategy.order) {
      const session = G.editor.session(name);
      if (!session || attached.has(session)) continue;
      attached.add(session);
      if (forced) { try { localStorage.removeItem(UNDO(name)); } catch (_) {} }
      restore(name);
      session.on('change', () => { queuePersist(); if (expanded) queueSide(); });
      session.on('changeFold', () => { if (!restoring) queuePersist(); });
      session.on('changeScrollTop', () => { if (!restoring) queuePersist(); });
    }
    if (!editor.__wsx) {
      editor.__wsx = true;
      editor.selection.on('changeCursor', () => { syncPos(); if (!restoring) queuePersist(); });
      editor.on('changeSession', ({ oldSession }) => {
        const previous = Object.keys(strategy.classes || {}).find(n => G.editor.session(n) === oldSession);
        if (previous) persist(previous);
        syncFold(); syncPos();
        if (expanded) renderSide();
      });
      editor.commands.addCommand({ name: 'wsxExpand', bindKey: { win: 'Ctrl-E', mac: 'Command-E' }, exec: () => toggleExpand() });
      editor.commands.addCommand({ name: 'find', bindKey: { win: 'Ctrl-F', mac: 'Command-F' }, exec: ed => openSearch(ed, false), readOnly: true });
      editor.commands.addCommand({ name: 'replace', bindKey: { win: 'Ctrl-H', mac: 'Command-Option-F' }, exec: ed => openSearch(ed, true) });
      editor.commands.addCommand({ name: 'wsxRedo', bindKey: { win: 'Ctrl-Y|Ctrl-Shift-Z', mac: 'Command-Shift-Z' }, exec: ed => ed.redo() });
      editor.commands.addCommand({ name: 'wsxMoveUp', bindKey: { win: 'Alt-Up', mac: 'Option-Up' }, exec: ed => { ed.session.markUndoGroup(); ed.execCommand('movelinesup'); ed.session.markUndoGroup(); } });
      editor.commands.addCommand({ name: 'wsxMoveDown', bindKey: { win: 'Alt-Down', mac: 'Option-Down' }, exec: ed => { ed.session.markUndoGroup(); ed.execCommand('movelinesdown'); ed.session.markUndoGroup(); } });
      editor.commands.addCommand({ name: 'wsxCopyUp', bindKey: { win: 'Alt-Shift-Up', mac: 'Option-Shift-Up' }, exec: ed => ed.execCommand('copylinesup') });
      editor.commands.addCommand({ name: 'wsxCopyDown', bindKey: { win: 'Alt-Shift-Down', mac: 'Option-Shift-Down' }, exec: ed => ed.execCommand('copylinesdown') });
    }
    syncFold(); syncPos();
    if (!winRestored) { winRestored = true; if (winState().open && G.page === 'workspace') toggleExpand(true, false); }
  }
  G.editor.onLoad(attach);
  addEventListener('beforeunload', () => { const name = G.editor.current; if (name) persist(name); });
  addEventListener('pagehide', () => { const name = G.editor.current; if (name) persist(name); });

  // ------------------------------------------------------------ 編輯區高度：拖曳 ⠿ 調整，記住 (與舊版相同，280–1800 px)
  const editorEl = $('wsEditor');
  function applyHeight() {
    const h = Number(G.ui('wsEditorHeight', 0)) || 0;
    if (h) { editorEl.style.height = h + 'px'; editorEl.style.minHeight = '0'; editorEl.style.flex = 'none'; }
    else { editorEl.style.height = ''; editorEl.style.minHeight = ''; editorEl.style.flex = ''; }
    G.editor.ace?.resize();
  }
  // 沒有自訂高度時編輯器由 CSS (flex) 填滿左區塊剩餘高度；尺寸一變就讓 Ace 重新排版
  new ResizeObserver(() => G.editor.ace?.resize()).observe(editorEl);
  function setHeight(h, save = true) {
    h = h ? Math.max(280, Math.min(1800, Math.round(h))) : 0;
    if (save) G.setUi('wsEditorHeight', h); else { editorEl.style.height = h + 'px'; editorEl.style.minHeight = '0'; editorEl.style.flex = 'none'; G.editor.ace?.resize(); return; }
    applyHeight();
  }
  $('wsxGrip').addEventListener('pointerdown', e => {
    if (expanded || e.button !== 0) return;
    e.preventDefault();
    const start = e.clientY, initial = editorEl.getBoundingClientRect().height;
    const shield = document.createElement('div');
    shield.className = 'wsx-shield'; shield.style.cursor = 'ns-resize';
    document.body.append(shield);
    let last = initial;
    shield.onpointermove = p => { last = initial + p.clientY - start; setHeight(last, false); };
    shield.onpointerup = shield.onpointercancel = () => { shield.remove(); setHeight(last); };
  });
  $('wsxGrip').addEventListener('keydown', e => {
    if (!['ArrowUp', 'ArrowDown'].includes(e.key) || expanded) return;
    e.preventDefault();
    setHeight(editorEl.getBoundingClientRect().height + (e.key === 'ArrowUp' ? -40 : 40));
  });
  $('wsxGrip').addEventListener('dblclick', () => { G.setUi('wsEditorHeight', 0); applyHeight(); });
  applyHeight();

  // ------------------------------------------------------------ 策略編輯視窗 (舊版 strategy_window.js)
  // v2：預設改為畫面寬高 80% 置中，之前拖曳記下的大小不再沿用 (之後再調整的大小照樣記住)
  const winState = () => {
    const saved = { open: false, side: false, maximized: false, bounds: null, ...(G.ui('wsWindow', {}) || {}) };
    return saved.v === 2 ? saved : { ...saved, bounds: null, v: 2 };
  };
  const saveWin = patch => G.setUi('wsWindow', { ...winState(), ...patch, v: 2 });
  function lineDiff(before, after) {
    const a = before.split('\n'), b = after.split('\n');
    let start = 0; while (start < a.length && start < b.length && a[start] === b[start]) start++;
    let endA = a.length - 1, endB = b.length - 1; while (endA >= start && endB >= start && a[endA] === b[endB]) { endA--; endB--; }
    const x = a.slice(start, endA + 1), y = b.slice(start, endB + 1), rows = [];
    if (x.length * y.length > 400000) { x.forEach(line => rows.push(['-', line])); y.forEach(line => rows.push(['+', line])); return { start, rows }; }
    const table = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1));
    for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--) table[i][j] = x[i] === y[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
    let i = 0, j = 0;
    while (i < x.length && j < y.length) {
      if (x[i] === y[j]) { rows.push([' ', x[i]]); i++; j++; }
      else if (table[i + 1][j] >= table[i][j + 1]) rows.push(['-', x[i++]]);
      else rows.push(['+', y[j++]]);
    }
    while (i < x.length) rows.push(['-', x[i++]]); while (j < y.length) rows.push(['+', y[j++]]);
    return { start, rows };
  }
  // 視窗上方的 Summary：回測剛完成時先顯示預覽，其餘為目前選取的紀錄
  function renderWinMetrics() {
    if (!expanded) return;
    const p = G.progress || {}, preview = p.preview && p.preview.mode === G.mode ? p.preview : null;
    const items = preview ? preview.items : G.results?.summary?.items || [];
    const history = G.results?.history || {}, current = (history.cards || []).find(c => c.id === history.current);
    $('wsxWinCaption').textContent = preview ? `${G.mode} · 回測完成` : current ? `${current.title} · ${current.time} · ${G.mode}` : '尚無回測結果';
    $('wsxWinMetrics').innerHTML = items.map(item => {
      const value = item.record_high ? 'gold' : item.change > 0 ? 'inc' : item.change < 0 ? 'dec' : '';
      const delta = item.key === 'TotalProfit' && item.record_high ? 'gold' : item.delta_change > 0 ? 'inc' : item.delta_change < 0 ? 'dec' : 'mut';
      // 與置頂績效列 (app.js wsRenderMetrics) 相同的 .metric 版面
      const dd = ['EquityMDD', 'DrawdownEpisodes'].includes(item.key) ? '<i class="dd-q" aria-hidden="true">?</i>' : '';
      return `<div class="metric" data-key="${esc(item.key)}" title="${esc(item.help)}"><small><span class="lbl">${esc(item.label)}</span>${dd}</small><b class="${value}">${esc(item.value)}</b><span class="${delta}">${esc(item.delta)}</span></div>`;
    }).join('');
  }
  function renderQueue() {
    const box = side.querySelector('[data-queue]');
    if (!box) return;
    const p = G.progress || {}, rows = [];
    if (p.running) rows.push(['執行中', String(p.label || '').split(' ｜ ')[0]]);
    if (p.queued) rows.push(['排隊中', `${p.queued} 筆，依序執行`]);
    if (p.saving && !p.running) rows.push(['寫入中', '回測結果正在寫入快照']);
    if (!rows.length) rows.push(['閒置', 'Ctrl+Enter 可連續送出，依序執行']);
    const html = rows.map(([state, detail]) => `<li><b>${esc(state)}</b><span>${esc(detail)}</span></li>`).join('');
    if (box.innerHTML !== html) box.innerHTML = html;
  }
  function renderSide() {
    if (!expanded || side.hidden) return;
    const name = G.editor.current, current = G.editor.session(name)?.getValue() ?? '', saved = G.editor.saved()[name];
    let diff;
    if (saved === undefined || saved === null) diff = '<p class="empty">找不到已儲存版本。</p>';
    else if (saved === current) diff = '<p class="empty">沒有尚未儲存的變更。</p>';
    else {
      const { start, rows } = lineDiff(saved, current);
      let line = start, shown = 0;
      const out = [];
      for (let index = 0; index < rows.length && shown < 400; index++) {
        const [kind, text] = rows[index];
        if (kind === ' ') {
          if (rows.slice(Math.max(0, index - 2), index + 3).some(row => row[0] !== ' ')) { out.push(`<div data-kind="same">${line + 1}  ${esc(text)}</div>`); shown++; }
          line++; continue;
        }
        out.push(`<div data-kind="${kind === '+' ? 'add' : 'remove'}">${kind === '+' ? '+ ' : '− '}${esc(text)}</div>`); shown++;
        if (kind === '+') line++;
      }
      diff = `<div class="wsx-diff">${out.join('')}</div>`;
    }
    side.innerHTML = `<h4>與已儲存版本的差異 · ${esc(name || '')}</h4>${diff}<h4>回測佇列</h4><ol class="wsx-queue" data-queue></ol>
      <p class="note">Ctrl+Enter 儲存並回測，Ctrl+S 只儲存，Ctrl+E 或 Esc 關閉視窗。草稿在關閉視窗後仍會保留。</p>`;
    renderQueue();
  }
  function queueSide() { clearTimeout(sideTimer); sideTimer = setTimeout(renderSide, 250); }
  // 介面縮放倍率：視窗位置與大小以畫面座標記錄，寫回 style 時要除以縮放 (CSS zoom 會再乘回來)
  const zoom = () => parseFloat(getComputedStyle(card).getPropertyValue('--bt-zoom')) || 1;
  function applyBounds() {
    const s = winState();
    card.classList.toggle('wsx-max', !!s.maximized);   // 未調整過時用預設大小 (瀏覽器畫面寬高的 80%，水平垂直置中)
    for (const key of ['left', 'top', 'width', 'height']) card.style.removeProperty(key);
    if (!s.maximized && s.bounds) {
      const b = s.bounds, width = Math.min(b.width, innerWidth - 24), height = Math.min(b.height, innerHeight - 24);
      if (width >= 320 && height >= 240) {
        const z = zoom();
        card.style.left = Math.max(12, Math.min(b.left, innerWidth - width - 12)) / z + 'px';
        card.style.top = Math.max(12, Math.min(b.top, innerHeight - height - 12)) / z + 'px';
        card.style.width = width / z + 'px'; card.style.height = height / z + 'px';
      } else card.classList.add('wsx-max');
    }
    $('wsxMax').setAttribute('aria-pressed', String(card.classList.contains('wsx-max')));
    requestAnimationFrame(() => G.editor.ace?.resize(true));
  }
  function setSide(shown) {
    side.hidden = !shown;
    card.classList.toggle('wsx-has-side', shown);
    $('wsxSide').setAttribute('aria-pressed', String(shown));
    clearInterval(queueTimer);
    if (shown) { renderSide(); queueTimer = setInterval(() => { renderQueue(); renderWinMetrics(); }, 1000); }
    requestAnimationFrame(() => G.editor.ace?.resize(true));
  }
  function toggleExpand(force, remember = true) {
    expanded = force === undefined ? !expanded : !!force;
    card.classList.toggle('wsx-expanded', expanded);
    document.body.classList.toggle('wsx-lock', expanded);
    card.setAttribute('role', expanded ? 'dialog' : 'region');
    if (expanded) card.setAttribute('aria-modal', 'true'); else card.removeAttribute('aria-modal');
    winbar.hidden = !expanded;
    // 視窗模式：儲存／執行回測／資料操作移到右上，與「差異與佇列」並排；關閉時放回原位
    const runRow = card.querySelector('.ws-run'), runActs = $('wsxRunActs');
    if (expanded) runActs.append(...runRow.children);
    else runRow.append(...runActs.children);
    runRow.hidden = expanded;
    // 進度條在績效列下方：視窗模式放在視窗績效列下方 (比照原編輯區)，關閉時再放回置頂績效列
    if (expanded) $('wsxWinMetrics').after($('wsProgress')); else $('wsMetrics').after($('wsProgress'));
    $('wsxExpand').setAttribute('aria-pressed', String(expanded));
    $('wsxExpand').title = expanded ? '關閉策略編輯視窗 (Ctrl+E／Esc)' : '在大視窗編輯策略並回測 (Ctrl+E)，Esc 關閉';
    if (remember) saveWin({ open: expanded });
    if (expanded) { applyBounds(); setSide(!!winState().side); renderWinMetrics(); }
    else {
      side.hidden = true; card.classList.remove('wsx-has-side', 'wsx-max'); clearInterval(queueTimer);
      for (const key of ['left', 'top', 'width', 'height']) card.style.removeProperty(key);
    }
    requestAnimationFrame(() => { G.editor.ace?.resize(true); G.editor.ace?.focus(); });
  }
  $('wsxExpand').onclick = () => toggleExpand();
  $('wsxClose').onclick = () => toggleExpand(false);
  $('wsxSide').onclick = () => { const shown = side.hidden; saveWin({ side: shown }); setSide(shown); };
  $('wsxMax').onclick = () => { saveWin({ maximized: !card.classList.contains('wsx-max') }); applyBounds(); };
  winbar.addEventListener('dblclick', e => { if (!e.target.closest('button,label,details,.wsx-runacts')) $('wsxMax').click(); });

  // 拖曳標題列移動、拖曳邊緣或角落縮放 (與舊版 attachWindowResize 相同：最小 320×240，離畫面邊緣 12px)
  let shield = null;
  function startDrag(event, edge) {
    if (event.button !== 0 || !expanded) return;
    event.preventDefault(); event.stopPropagation();
    const r = card.getBoundingClientRect(), x = event.clientX, y = event.clientY;
    card.classList.remove('wsx-max');
    shield?.remove();
    shield = document.createElement('div');
    shield.className = 'wsx-shield';
    shield.style.cursor = edge === 'move' ? 'move' : edge.length === 2 ? (edge === 'nw' || edge === 'se' ? 'nwse-resize' : 'nesw-resize') : (['n', 's'].includes(edge) ? 'ns-resize' : 'ew-resize');
    document.body.append(shield);
    let bounds = { left: r.left, top: r.top, width: r.width, height: r.height };
    const z = zoom();
    const set = b => { bounds = b; for (const k of ['left', 'top', 'width', 'height']) card.style[k] = b[k] / z + 'px'; G.editor.ace?.resize(); };
    set(bounds);
    shield.onpointermove = p => {
      let left = r.left, right = r.right, top = r.top, bottom = r.bottom;
      const minW = Math.min(320, innerWidth - 24), minH = Math.min(240, innerHeight - 24), dx = p.clientX - x, dy = p.clientY - y;
      if (edge === 'move') {
        left = Math.max(12, Math.min(innerWidth - 12 - r.width, r.left + dx)); right = left + r.width;
        top = Math.max(12, Math.min(innerHeight - 12 - r.height, r.top + dy)); bottom = top + r.height;
      } else {
        if (edge.includes('e')) right = Math.max(left + minW, Math.min(innerWidth - 12, r.right + dx));
        if (edge.includes('w')) left = Math.max(12, Math.min(right - minW, r.left + dx));
        if (edge.includes('s')) bottom = Math.max(top + minH, Math.min(innerHeight - 12, r.bottom + dy));
        if (edge.includes('n')) top = Math.max(12, Math.min(bottom - minH, r.top + dy));
      }
      set({ left, top, width: right - left, height: bottom - top });
    };
    const finish = () => { shield?.remove(); shield = null; saveWin({ bounds, maximized: false }); applyBounds(); };
    shield.onpointerup = shield.onpointercancel = finish;
  }
  winbar.addEventListener('pointerdown', e => { if (!e.target.closest('button,input,select,a,label,details,.wsx-runacts,.progress')) startDrag(e, 'move'); });
  for (const edge of ['n', 's', 'w', 'e', 'nw', 'ne', 'sw', 'se']) {
    const handle = document.createElement('span');
    handle.className = 'wsx-edge'; handle.dataset.edge = edge;
    handle.setAttribute('aria-hidden', 'true');
    handle.addEventListener('pointerdown', e => startDrag(e, edge));
    card.append(handle);
  }
  document.addEventListener('keydown', event => {
    if (!expanded) return;
    const ctrlE = (event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && (event.key || '').toLowerCase() === 'e';
    if (ctrlE && !card.contains(document.activeElement)) { event.preventDefault(); if (!event.repeat) toggleExpand(false); return; }
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    if (shield) { shield.remove(); shield = null; applyBounds(); event.preventDefault(); return; }
    const editor = G.editor.ace;
    if (editor?.searchBox?.active) { editor.searchBox.hide(); event.preventDefault(); return; }
    if (editor?.completer?.activated) return;
    if (document.querySelector('.wsx-summary') || $('wsData')?.open) return;   // 先關閉摘要或選單
    event.preventDefault();
    toggleExpand(false);
  }, true);
  // 不在 ② 時 (例如在其他頁按 Ctrl+E) 不開視窗；離開 ② 暫時收起，回到 ② 依記住的狀態再開啟 (與舊版相同)
  document.addEventListener('keydown', event => {
    if (expanded || G.page !== 'workspace' || !G.editor.ace) return;
    const ctrlE = (event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && (event.key || '').toLowerCase() === 'e';
    if (!ctrlE || G.editor.ace.container.contains(document.activeElement)) return;
    if (document.activeElement?.matches?.('input,textarea,select,[contenteditable]')) return;
    event.preventDefault(); if (!event.repeat) toggleExpand(true);
  });
  addEventListener('hashchange', () => {
    if (expanded && location.hash !== '#workspace') toggleExpand(false, false);
    else if (!expanded && location.hash === '#workspace' && winState().open && G.editor.ace) setTimeout(() => { if (G.page === 'workspace') toggleExpand(true, false); }, 50);
  });
  addEventListener('resize', () => { if (expanded) applyBounds(); });
})();
