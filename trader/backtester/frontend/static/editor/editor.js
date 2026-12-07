/* Local Ace component bridge. No strategy source is sent to an external service. */
(() => {
  // Scale static chrome only; measured drag/resize coordinates stay in CSS pixels.
  const scaleStyle=css=>{const scale=Number(parent.getComputedStyle(parent.document.documentElement).getPropertyValue('--studio-ui-scale'))||1;return css.replace(/(-?\d*\.?\d+)px\b/g,(_,value)=>(Number(value)*scale)+'px');};

  const baseStyle=document.querySelector('style'),baseCss=baseStyle.textContent;
  const editor = ace.edit('editor');
  editor.session.setMode('ace/mode/python');
  editor.session.setUseWorker(false);
  editor.setOptions({showPrintMargin:false, tabSize:4, useSoftTabs:true, showFoldWidgets:true,
    highlightActiveLine:true, fontSize:14, scrollPastEnd:.15, copyWithEmptySelection:true});
  editor.session.setFoldStyle('markbeginend');
  let revision = null, syncing = false, height = 500, chordUntil = 0;
  let formulaMode=false, formulaSubmitted=null, formulaFrameHeight=null, activeMode='short';
  let draftPreview=false;
  let storageKey = null, persistQueued = false, resetToken='';
  let viewKey=null,lastVisibleView=null,pendingView=null,restoringView=false,changingFolds=false,lastFoldLevel=null;
  let persistTimer=0,cachedHash=null;
  const visible=()=>{const r=window.frameElement?.getBoundingClientRect();return !r||r.width>0&&r.height>0;};
  function sourceHash(){
    if(cachedHash!==null)return cachedHash;
    const code=editor.getValue();let hash=2166136261;
    for(let i=0;i<code.length;i++)hash=Math.imul(hash^code.charCodeAt(i),16777619);
    return cachedHash=code.length+':'+(hash>>>0).toString(16);
  }
  function encodeFold(fold){return {start:{...fold.start},end:{...fold.end},placeholder:fold.placeholder,
    collapseChildren:!!fold.collapseChildren,children:(fold.subFolds||[]).map(encodeFold)};}
  function captureView(){
    if(pendingView)return pendingView;
    if(!visible()&&lastVisibleView?.hash===sourceHash())return lastVisibleView;
    const view={hash:sourceHash(),folds:editor.session.getAllFolds().map(encodeFold),level:lastFoldLevel,
      selection:editor.selection.toJSON(),scrollTop:editor.session.getScrollTop(),scrollLeft:editor.session.getScrollLeft()};
    if(visible())lastVisibleView=view;
    return view;
  }
  function decodeFold(data){
    const Range=ace.require('ace/range').Range,Fold=ace.require('ace/edit_session/fold').Fold;
    for(const point of [data.start,data.end])if(!point||!Number.isInteger(point.row)||!Number.isInteger(point.column)||point.row<0||point.column<0)throw Error('Invalid fold');
    const fold=new Fold(new Range(data.start.row,data.start.column,data.end.row,data.end.column),data.placeholder||' … ');
    fold.collapseChildren=!!data.collapseChildren;
    fold.subFolds.push(...(data.children||[]).map(decodeFold));return fold;
  }
  function restoreView(view){
    if(!view||typeof view!=='object')return;
    restoringView=true;
    try{
      editor.session.unfold();
      if(view.hash===sourceHash()){
        for(const data of view.folds||[]){try{editor.session.addFold(decodeFold(data));}catch(_){}}
        lastFoldLevel=view.level||null;
      }else if([1,2,3,4].includes(view.level))foldLevel(view.level,false);
      if(view.selection){try{editor.selection.fromJSON(view.selection);}catch(_){}}
      pendingView={...view,hash:sourceHash(),folds:editor.session.getAllFolds().map(encodeFold),level:lastFoldLevel};
    }finally{restoringView=false;syncFoldControl();}
  }
  function applyPendingView(anchor=true){
    if(!pendingView||!visible())return;
    restoringView=true;
    const view=pendingView;pendingView=null;
    try{
      editor.resize(true);
      if(view.selection){try{editor.selection.fromJSON(view.selection);}catch(_){}}
      editor.session.setScrollTop(Number.isFinite(view.scrollTop)?Math.max(0,view.scrollTop):0);
      editor.session.setScrollLeft(Number.isFinite(view.scrollLeft)?Math.max(0,view.scrollLeft):0);
      lastVisibleView=captureView();
    }finally{restoringView=false;}
    if(anchor)unifiedScroll.restore(view.scrollTop);else unifiedScroll.reveal();
    queueHistory();
  }
  function saveHistory() {
    if (draftPreview || syncing || restoringView || !storageKey) return;
    const manager=editor.session.getUndoManager();
    const view=captureView();
    const state={revision,resetToken,baseSource:window.__backtestEditorSavedCode,submittedFormula:formulaSubmitted,
      code:editor.getValue(),history:manager.toJSON(),view,
      rev:manager.$rev,maxRev:manager.$maxRev,redoBase:manager.$redoStackBaseRev,
      mark:manager.mark,selections:manager.selections,selection:view.selection,
      scrollTop:view.scrollTop,scrollLeft:view.scrollLeft};
    // Keep the draft and undo history across refreshes and a closed browser tab.
    try {
      const serialized=JSON.stringify(state);
      parent.__backtestEditorHistory=parent.__backtestEditorHistory || new Map();
      parent.__backtestEditorHistory.set(storageKey,serialized);
      try { parent.sessionStorage.setItem(storageKey,serialized); } catch (_) {}
      try { parent.localStorage.setItem(storageKey,serialized); } catch (_) {}
      try { parent.localStorage.setItem(viewKey,JSON.stringify(view)); } catch (_) {}
    } catch (_) { /* Keep native undo usable if browser storage is unavailable. */ }
  }
  function queueHistory() {
    if (syncing || restoringView || persistQueued) return;
    persistQueued=true;
    queueMicrotask(()=>{persistQueued=false;saveHistory()});
  }
  function restoreHistory(state) {
    editor.setValue(state.code,-1);
    editor.session.markUndoGroup();
    const manager=editor.session.getUndoManager();
    manager.fromJSON(state.history);
    manager.$rev=state.rev;manager.$maxRev=state.maxRev;
    manager.$redoStackBaseRev=state.redoBase;manager.mark=state.mark;
    manager.selections=state.selections || [];
    editor.selection.fromJSON(state.selection);
    editor.session.setScrollTop(state.scrollTop || 0);
    editor.session.setScrollLeft(state.scrollLeft || 0);
  }
  let overlayFrame = null, previousFrameStyle = null, floating=null, floatingObserver=null, backdrop=null;
  let floatingSummary=null, resizeShield=null;
  let progressObserver=null,progressRoot=null,progressFrame=0;
  let externalFloating=false,floatingTabs=null,windowHeight=null;
  let preferredHeight=null;
  const inlineTabs=document.createElement('nav');inlineTabs.id='editor-tab-control';
  inlineTabs.setAttribute('role','tablist');inlineTabs.setAttribute('aria-label','策略區塊');
  document.getElementById('label').after(inlineTabs);
  for(const name of ['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig']){
    const button=document.createElement('button');button.type='button';button.textContent=name;
    button.dataset.inlineEditorTab=name;button.setAttribute('role','tab');button.setAttribute('aria-selected','false');
    button.onclick=()=>{
      saveHistory();
      const target=Array.from(parent.document.querySelectorAll('.st-key-strategy_tabs button[role=tab]')).find(tab=>tab.textContent.trim()===name);
      target?.click();
    };
    button.onkeydown=event=>{
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
      event.preventDefault();
      const tabs=Array.from(inlineTabs.querySelectorAll('button')),index=tabs.indexOf(button);
      const next=tabs[event.key==='Home'?0:event.key==='End'?tabs.length-1:(index+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length];
      next.click();
      parent.requestAnimationFrame(()=>{
        for(const frame of parent.document.querySelectorAll('iframe')){
          if(frame.getBoundingClientRect().width>0&&frame.contentWindow.__backtestEditorId)
            frame.contentDocument.querySelector('[data-inline-editor-tab="'+next.dataset.inlineEditorTab+'"]')?.focus({preventScroll:true});
        }
      });
    };
    inlineTabs.append(button);
  }
  const unifiedScroll=window.createBacktestUnifiedScroll({editor,
    floating:()=>!!(document.fullscreenElement||overlayFrame||externalFloating||windowHeight),expand,scaleStyle,
    canReveal:()=>!syncing&&!restoringView});
  const message = (type, rest={}) => window.parent.postMessage({...(type.startsWith('streamlit:')?{isStreamlitMessage:true}:{}), type, ...rest}, '*');
  const reportInteraction = () => {if(!formulaMode&&!draftPreview)message('backtester:editor-interaction');};
  document.addEventListener('pointerdown', reportInteraction, true);
  editor.on('focus', reportInteraction);
  const publish = () => {
    if (!syncing && revision !== null) message('streamlit:setComponentValue', {
      value:{revision, value:editor.getValue()}, dataType:'json'});
    if(!draftPreview)message('backtester:dirty', {editor_id:storageKey, dirty:editor.getValue() !== window.__backtestEditorSavedCode});
  };
  function applyFormula(){
    const value=editor.getValue(), hint=document.getElementById('hint');
    if(value.length>2000){hint.textContent='算式最多 2,000 字元';return;}
    if(syncing||revision===null||value===(formulaSubmitted??window.__backtestEditorSavedCode))return;
    formulaSubmitted=value;
    hint.textContent='Ctrl+Enter 套用算式';
    editor.session.markUndoGroup();
    saveHistory();
    message('streamlit:setComponentValue',{value:{revision,value},dataType:'json'});
  }
  const resize = () => {
    if(formulaMode){
      if(!overlayFrame&&formulaFrameHeight!==height){
        formulaFrameHeight=height;
        message('streamlit:setFrameHeight',{height});
      }
      editor.resize(true);
      return;
    }
    if (windowHeight && !document.fullscreenElement && !overlayFrame && !externalFloating) {
      // Inside the strategy window the frame has a fixed height and Ace scrolls itself.
      unifiedScroll.detach();
      const frame=window.frameElement;
      if(frame){frame.style.height=windowHeight+'px';frame.style.position='';frame.style.top='';}
      document.getElementById('shell').style.height=windowHeight+'px';
      message('streamlit:setFrameHeight',{height:windowHeight});
      editor.resize(true);
      return;
    }
    if (!document.fullscreenElement && !overlayFrame && !externalFloating) {
      const reported=unifiedScroll.layout(height);
      message('streamlit:setFrameHeight', {height:reported});
    }else{unifiedScroll.suspend();editor.resize(true);}
  };
  function openSearch(replace){
    ace.require('ace/ext/searchbox').Search(editor,replace);
    const box=editor.searchBox;
    box.element.setAttribute('role','search');box.element.setAttribute('aria-label','程式碼搜尋與取代');
    box.searchInput.placeholder='搜尋程式碼';box.searchInput.setAttribute('aria-label','搜尋程式碼');
    box.replaceInput.placeholder='取代為';box.replaceInput.setAttribute('aria-label','取代為');
    const labels={findNext:'下一筆',findPrev:'上一筆',replaceAndFindNext:'取代',replaceAll:'全部取代',toggleReplace:'顯示／隱藏取代',toggleRegexpMode:'正規表示式',toggleCaseSensitive:'區分大小寫',toggleWholeWords:'全字比對',searchInSelection:'僅搜尋選取區域'};
    for(const [action,label] of Object.entries(labels)){
      const button=box.element.querySelector('[action="'+action+'"]');if(!button)continue;
      button.title=label;button.setAttribute('aria-label',label);
      if(['replaceAndFindNext','replaceAll'].includes(action))button.textContent=label;
    }
    const close=box.element.querySelector('.ace_searchbtn_close');if(close){close.textContent='×';close.title='關閉搜尋 · Esc';close.setAttribute('aria-label','關閉搜尋');}
  }
  function closeSearch(){if(!editor.searchBox?.active)return false;editor.searchBox.hide();return true;}
  function foldLevel(level,focus=true) {
    changingFolds=true;
    editor.session.unfold();
    // Python block indentation corresponds to the VS Code fold-level commands.
    for (let row=editor.session.getLength()-1; row>=0; row--) {
      const line = editor.session.getLine(row);
      const leading = line.match(/^\s*/)[0].replace(/\t/g, '    ').length;
      if (line.trim() && Math.floor(leading/4) === level-1) {
        const range = editor.session.getFoldWidgetRange(row);
        if (range && range.end.row > range.start.row) {
          try { editor.session.addFold(' … ', range); } catch (_) {}
        }
      }
    }
    lastFoldLevel=level;syncFoldControl();changingFolds=false;queueHistory();
    if(focus)editor.focus();
  }
  function syncFoldControl(){document.getElementById('fold-level').value=lastFoldLevel?String(lastFoldLevel):'all';}
  function unfoldAll(){lastFoldLevel=null;syncFoldControl();editor.session.unfold();queueHistory();editor.focus();}
  function expand() {
    const existing=parent.__backtestFloatingEditor;
    if(existing){if(existing.frame===window.frameElement)existing.close();else existing.select(document.getElementById('label').textContent);return;}
    if (overlayFrame) { collapseOverlay(); return; }
    if (parent===window) return;
    document.body.classList.add('expanded');
    overlayFrame=window.frameElement;previousFrameStyle=overlayFrame.getAttribute('style');
    const doc=parent.document;
    backdrop=doc.createElement('div');backdrop.style.cssText=scaleStyle('position:fixed;inset:0;background:#0006;z-index:2147483645');
    if(!formulaMode)backdrop.dataset.strategyEditorBackdrop='true';
    doc.body.append(backdrop);
    floating=doc.createElement('section');floating.dataset.editorWindow='true';floating.setAttribute('role','dialog');floating.setAttribute('aria-label',formulaMode?'手動條件算式':'策略編輯器');
    floating.style.cssText=scaleStyle('position:fixed;left:12px;top:12px;width:calc(100vw - 24px);height:calc(100dvh - 24px);min-width:300px;min-height:280px;max-width:calc(100vw - 12px);max-height:calc(100dvh - 12px);resize:none;overflow:hidden;z-index:2147483646;background:var(--studio-surface,#fff);border:1px solid var(--studio-border,#8495ab);border-radius:9px;box-shadow:0 10px 40px #0005');
    const bar=doc.createElement('header');bar.style.cssText=scaleStyle('height:38px;display:flex;align-items:center;gap:8px;padding:0 10px;color:var(--studio-foreground,#182337);cursor:move;user-select:none;touch-action:none');
    const title=doc.createElement('span');title.dataset.editorWindowTitle='true';title.style.cssText=scaleStyle('flex:1');
    if(formulaMode)title.textContent='手動條件算式';
    else{
      title.dataset.editorRunQueue='true';title.setAttribute('role','status');
      title.style.cssText=scaleStyle('flex:1;font:12px var(--studio-ui-font)');
    }
    bar.append(title);
    const modes=doc.createElement('div');modes.dataset.editorModes='true';modes.setAttribute('role','group');modes.setAttribute('aria-label','回測 mode');modes.style.cssText=scaleStyle('display:flex;align-items:center;gap:14px;flex-shrink:0');
    const modeSwitch=doc.createElement('button');modeSwitch.type='button';modeSwitch.dataset.editorModeSwitch='true';modeSwitch.setAttribute('role','switch');
    modeSwitch.style.cssText=scaleStyle('position:relative;display:block;width:30.4px;min-width:30.4px;height:17.6px;min-height:17.6px;padding:0;border:0;border-radius:999px;cursor:pointer;flex-shrink:0');
    const thumb=doc.createElement('span');thumb.dataset.editorModeThumb='true';thumb.setAttribute('aria-hidden','true');thumb.style.cssText=scaleStyle('position:absolute;top:50%;transform:translateY(-50%);width:12.8px;height:12.8px;border-radius:50%;background:#fff;pointer-events:none');modeSwitch.append(thumb);
    const modeLabel=doc.createElement('span');modeLabel.dataset.editorModeLabel='true';modeLabel.style.cssText=scaleStyle('font:12px var(--studio-ui-font);color:var(--studio-foreground);min-width:31px');
    modeSwitch.onclick=()=>message('backtester:set-execution-mode',{mode:modeSwitch.getAttribute('aria-checked')==='true'?'short':'long'});modes.append(modeSwitch,modeLabel);
    if(!formulaMode)bar.append(modes);
    let restored=null;
    for(const [text,action] of [['最大化／還原',()=>{
      if(restored){floating.style.cssText=restored;restored=null;}else{restored=floating.style.cssText;Object.assign(floating.style,{left:'6px',top:'6px',width:'calc(100vw - 12px)',height:'calc(100dvh - 12px)'});}syncFloating();
    }],['關閉 · Esc',collapseOverlay]]){
      const button=doc.createElement('button');button.type='button';button.textContent=text;button.style.cssText=scaleStyle('font:12px var(--studio-ui-font);padding:3px 8px;border:1px solid var(--studio-border);border-radius:5px;background:var(--studio-surface);color:var(--studio-foreground);cursor:pointer');button.onclick=action;bar.append(button);
    }
    bar.onpointerdown=e=>{
      if(e.target.closest('button'))return;
      const r=floating.getBoundingClientRect(),x=e.clientX,y=e.clientY;bar.setPointerCapture(e.pointerId);
      bar.onpointermove=p=>{floating.style.left=Math.max(0,Math.min(parent.innerWidth-r.width,r.left+p.clientX-x))+'px';floating.style.top=Math.max(0,Math.min(parent.innerHeight-42,r.top+p.clientY-y))+'px';syncFloating();};
      bar.onpointerup=()=>{bar.onpointermove=null;};
    };
    const grip=doc.createElement('span');grip.dataset.windowResize='editor';grip.setAttribute('role','separator');grip.setAttribute('aria-label','調整編輯視窗大小');grip.textContent='◢';
    grip.style.cssText=scaleStyle('position:absolute;right:0;bottom:0;width:18px;height:18px;line-height:18px;text-align:right;color:var(--studio-muted);font-size:14px;cursor:nwse-resize;touch-action:none;user-select:none');
    grip.onpointerdown=event=>startWindowResize(event,'se');
    floatingSummary=doc.createElement('div');floatingSummary.dataset.editorSummary='true';floatingSummary.setAttribute('aria-live','polite');
    floatingSummary.style.cssText=scaleStyle('padding:9px 12px;border-bottom:1px solid var(--studio-border);color:var(--studio-foreground);background:var(--studio-surface)');
    floatingTabs=doc.createElement('nav');floatingTabs.dataset.floatingEditorTabs='true';floatingTabs.setAttribute('role','tablist');floatingTabs.setAttribute('aria-label','放大策略編輯分頁');
    floatingTabs.style.cssText=scaleStyle('display:flex;gap:4px;overflow-x:auto;scrollbar-width:thin;padding:6px 9px;border-bottom:1px solid var(--studio-border)');
    for(const name of ['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig']){
      const tab=doc.createElement('button');tab.type='button';tab.dataset.floatingEditorTab=name;tab.setAttribute('role','tab');tab.textContent=name;tab.style.cssText=scaleStyle('font:12px var(--studio-ui-font);white-space:nowrap;flex-shrink:0;padding:5px 9px;border:1px solid var(--studio-border);border-radius:5px;cursor:pointer');tab.onclick=()=>selectFloatingTab(name);floatingTabs.append(tab);
    }
    if(formulaMode){
      floatingSummary=null;floatingTabs=null;
      floating.append(bar,grip);
    }else floating.append(floatingSummary,bar,floatingTabs,grip);
    for(const edge of ['n','e','s','w']){
      const handle=doc.createElement('span');handle.dataset.editorResizeEdge=edge;handle.setAttribute('role','separator');handle.setAttribute('aria-label','調整編輯視窗'+({n:'上',e:'右',s:'下',w:'左'}[edge])+'邊界');
      handle.style.cssText=scaleStyle('position:absolute;z-index:12;touch-action:none;')+({n:'top:0;left:8px;right:8px;height:8px;cursor:ns-resize',s:'bottom:0;left:8px;right:18px;height:8px;cursor:ns-resize',e:'right:0;top:8px;bottom:18px;width:8px;cursor:ew-resize',w:'left:0;top:8px;bottom:8px;width:8px;cursor:ew-resize'}[edge]);
      handle.onpointerdown=event=>startWindowResize(event,edge);floating.append(handle);
    }
    parent.__backtestFloatingEditor={frame:overlayFrame,close:collapseOverlay,select:selectFloatingTab,refresh:updateFloatingTabs,progress:queueFloatingProgress};
    doc.body.append(floating);updateFloatingSummary(parent.__backtestLatestSummary);updateModeControls(activeMode);updateFloatingTabs();
    floatingObserver=new parent.ResizeObserver(syncFloating);floatingObserver.observe(floating);if(floatingSummary)floatingObserver.observe(floatingSummary);
    parent.document.addEventListener('keydown',overlayEscape,true);parent.addEventListener('resize',syncFloating);
    document.getElementById('shell').style.height='100vh';syncFloating();
    editor.focus(); resize();
  }
  function floatingFrame(name){
    const ownId=window.__backtestEditorId||'',prefix=ownId.slice(0,ownId.lastIndexOf(':')+1);
    return Array.from(parent.document.querySelectorAll('iframe')).find(frame=>{
      try{return frame.contentWindow.__backtestEditorId===prefix+name&&frame.contentWindow.__backtestEditorUI;}catch(_){return false;}
    });
  }
  function updateFloatingTabs(){
    if(!floatingTabs||!overlayFrame)return;
    const name=overlayFrame.contentDocument.getElementById('label').textContent;
    floatingTabs.querySelectorAll('[data-floating-editor-tab]').forEach(tab=>{
      const active=tab.dataset.floatingEditorTab===name;tab.setAttribute('aria-selected',String(active));
      tab.disabled=!active&&!floatingFrame(tab.dataset.floatingEditorTab);
      tab.style.setProperty('background',active?'#d6a66d':'var(--studio-surface)','important');
      tab.style.setProperty('color',active?'#241b10':'var(--studio-foreground)','important');
      tab.style.setProperty('border-color',active?'#b47e3c':'var(--studio-border)','important');
      tab.style.fontWeight=active?'700':'400';
    });
  }
  function selectFloatingTab(name){
    if(!floating||!overlayFrame)return;
    const target=floatingFrame(name);
    if(!target)return;
    if(target===overlayFrame){target.contentWindow.__backtestEditorUI.focus();return;}
    const tab=Array.from(parent.document.querySelectorAll('.st-key-strategy_tabs button[role=tab]')).find(node=>node.textContent.trim()===name);
    if(!tab)return;
    const old=overlayFrame;
    old.contentWindow.__backtestEditorUI.save();
    if(previousFrameStyle===null)old.removeAttribute('style');else old.setAttribute('style',previousFrameStyle);
    old.contentWindow.__backtestEditorUI.setFloating(false);
    previousFrameStyle=target.getAttribute('style');overlayFrame=target;
    parent.__backtestFloatingEditor.frame=target;
    tab.click();target.contentWindow.__backtestEditorUI.setFloating(true);
    updateFloatingTabs();syncFloating();
    parent.requestAnimationFrame(()=>{if(overlayFrame!==target)return;syncFloating();target.contentWindow.__backtestEditorUI.focus();});
  }
  function startWindowResize(event,edge){
    if(!floating)return;event.preventDefault();event.stopPropagation();
    const r=floating.getBoundingClientRect(),x=event.clientX,y=event.clientY,doc=parent.document;
    const shield=resizeShield=doc.createElement('div');shield.dataset.editorResizeShield='true';
    shield.style.cssText=scaleStyle('position:fixed;inset:0;z-index:2147483647;touch-action:none;cursor:')+(edge==='se'?'nwse-resize':['e','w'].includes(edge)?'ew-resize':'ns-resize');doc.body.append(shield);
    shield.onpointermove=e=>{
      let left=r.left,right=r.right,top=r.top,bottom=r.bottom;
      const minW=Math.min(300,parent.innerWidth-12),minH=Math.min(280,parent.innerHeight-12),dx=e.clientX-x,dy=e.clientY-y;
      if(edge.includes('e'))right=Math.max(left+minW,Math.min(parent.innerWidth-6,r.right+dx));
      if(edge.includes('w'))left=Math.max(6,Math.min(right-minW,r.left+dx));
      if(edge.includes('s'))bottom=Math.max(top+minH,Math.min(parent.innerHeight-6,r.bottom+dy));
      if(edge.includes('n'))top=Math.max(6,Math.min(bottom-minH,r.top+dy));
      Object.assign(floating.style,{left:left+'px',top:top+'px',width:(right-left)+'px',height:(bottom-top)+'px'});syncFloating();
    };
    shield.onpointerup=shield.onpointercancel=()=>{shield.remove();if(resizeShield===shield)resizeShield=null;};
  }
  function updateFloatingSummary(payload){
    if(!floatingSummary)return;
    floatingSummary.replaceChildren();
    const title=parent.document.createElement('div');let label=payload?.label||'';const [timestamp,mode]=label.split(' · ');if(timestamp&&Number.isFinite(Date.parse(timestamp)))label=new Date(timestamp).toLocaleString('zh-TW',{timeZone:'Asia/Taipei',hour12:false})+' · '+(mode||'');title.textContent='最新一次回測'+(label?' · '+label:'');title.style.cssText=scaleStyle('font:11px var(--studio-ui-font);color:var(--studio-muted);margin-bottom:6px');floatingSummary.append(title);
    const grid=parent.document.createElement('div');grid.style.cssText=scaleStyle('display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:8px 12px');
    for(const item of payload?.items||[]){
      const cell=parent.document.createElement('div'),label=parent.document.createElement('span'),value=parent.document.createElement('strong');
      cell.dataset.editorMetric=item.key;cell.style.cssText=scaleStyle('display:flex;align-items:baseline;gap:7px;flex-wrap:wrap;font:12px var(--studio-ui-font)');label.textContent=item.label;label.style.color='var(--studio-muted)';value.textContent=item.value;value.style.cssText=scaleStyle('font-size:16px;font-weight:500;font-variant-numeric:tabular-nums');value.dataset.summaryChange=String(item.change||0);value.dataset.recordHigh=String(!!item.record_high);value.style.color=item.record_high?'#d6a66d':item.change>0?'var(--studio-down)':item.change<0?'var(--studio-up)':'var(--studio-foreground)';
      cell.append(label,value);
      if(item.delta){const delta=parent.document.createElement('span');delta.dataset.editorDelta=item.key;delta.textContent=item.delta;delta.style.cssText=scaleStyle('font-size:13.6px;font-variant-numeric:tabular-nums;white-space:nowrap');delta.style.color=item.key==='TotalProfit'&&item.record_high?'#d6a66d':item.delta_change>0?'var(--studio-down)':item.delta_change<0?'var(--studio-up)':'var(--studio-foreground)';cell.append(delta);}
      grid.append(cell);
    }
    if(!payload?.items?.length)grid.textContent='尚無回測結果';
    floatingSummary.append(grid);
    const progress=parent.document.createElement('div');progress.dataset.editorProgress='true';floatingSummary.append(progress);
    updateFloatingProgress();syncFloating();
  }
  function updateFloatingProgress(){
    const target=floatingSummary?.querySelector('[data-editor-progress]');if(!target)return;
    const root=parent.document.querySelector('.st-key-backtest_progress');
    if(root!==progressRoot){
      progressObserver?.disconnect();progressRoot=root;
      if(root){progressObserver=new parent.MutationObserver(queueFloatingProgress);progressObserver.observe(root,{subtree:true,childList:true,characterData:true,attributes:true});}
    }
    const source=parent.document.querySelector('.st-key-backtest_progress [data-testid="stProgress"]');
    const stopSource=parent.document.querySelector('.st-key-stop_backtest button');
    let stopButton=target.querySelector('[data-editor-stop]');
    if(stopSource&&!stopButton){
      stopButton=parent.document.createElement('button');stopButton.type='button';stopButton.className='studio-stop-backtest';stopButton.dataset.editorStop='true';stopButton.textContent='■';stopButton.title='停止回測';stopButton.setAttribute('aria-label','停止回測');
      stopButton.onclick=()=>{const button=parent.document.querySelector('.st-key-stop_backtest button');if(button&&!button.disabled){stopButton.disabled=true;button.click();}};
      target.append(stopButton);
    }
    if(stopButton){stopButton.hidden=!stopSource;stopButton.disabled=!!stopSource?.disabled;}
    const html=(source?.outerHTML||'')+String(!!stopSource);
    if(target.__progressHTML===html)return;target.__progressHTML=html;
    if(!source){target.replaceChildren();return;}
    if(!target.querySelector('[data-testid="stProgress"]'))target.prepend(source.cloneNode(true));
    else mirrorProgress(source,target.firstElementChild);
    target.firstElementChild.querySelectorAll('[role="progressbar"]>div>div>div,[data-testid="stProgressBar"]').forEach(node=>{if(node.style.backgroundColor!=='rgb(53, 149, 107)')node.style.backgroundColor='#35956b';});
  }
  function queueFloatingProgress(){
    if(!floatingSummary||progressFrame)return;
    progressFrame=parent.requestAnimationFrame(()=>{progressFrame=0;updateFloatingProgress();});
  }
  function mirrorProgress(source,copy){
    if(source.nodeType===3){if(copy.nodeValue!==source.nodeValue)copy.nodeValue=source.nodeValue;return;}
    if(source.nodeType!==1)return;
    for(const attribute of Array.from(copy.attributes))if(!source.hasAttribute(attribute.name))copy.removeAttribute(attribute.name);
    for(const attribute of source.attributes)if(copy.getAttribute(attribute.name)!==attribute.value)copy.setAttribute(attribute.name,attribute.value);
    Array.from(source.childNodes).forEach((child,index)=>{
      const existing=copy.childNodes[index];
      if(!existing)copy.append(child.cloneNode(true));
      else if(existing.nodeType!==child.nodeType||existing.nodeName!==child.nodeName)copy.replaceChild(child.cloneNode(true),existing);
      else mirrorProgress(child,existing);
    });
    while(copy.childNodes.length>source.childNodes.length)copy.lastChild.remove();
  }
  function updateModeControls(mode){
    if(formulaMode)return;
    activeMode=mode;
    const inline=document.getElementById('inline-mode-switch'),isLong=mode==='long';
    inline.setAttribute('aria-checked',String(isLong));
    inline.setAttribute('aria-label','回測 mode：'+mode+'；切換為 '+(isLong?'short':'long'));
    inline.title='切換回測資料集；目前為 '+mode;
    inline.style.background=isLong?'#35956b':'var(--modeoff,#536178)';
    document.getElementById('inline-mode-label').textContent=mode;
    if(!floating)return;
    const button=floating.querySelector('[data-editor-mode-switch]'),long=mode==='long';
    button.setAttribute('aria-checked',String(long));button.setAttribute('aria-label','回測 mode：'+mode+'；切換為 '+(long?'short':'long'));button.title='切換回測資料集；目前為 '+mode;
    button.style.background=long?'#35956b':'var(--studio-border)';
    const thumb=floating.querySelector('[data-editor-mode-thumb]');
    thumb.style.left=long?'auto':scaleStyle('2.4px');
    thumb.style.right=long?scaleStyle('2.4px'):'auto';
    floating.querySelector('[data-editor-mode-label]').textContent=mode;
  }
  function syncFloating(){
    if(!floating||!overlayFrame)return;
    const r=floating.getBoundingClientRect();
    const heading=(floatingSummary?.getBoundingClientRect().height||0)+(floating.querySelector('header')?.getBoundingClientRect().height||38)+(floatingTabs?.getBoundingClientRect().height||0);
    if(formulaMode)overlayFrame.dataset.formulaFloating='true';
    overlayFrame.style.cssText=`position:fixed!important;left:${r.left+9}px!important;top:${r.top+heading+1}px!important;width:${r.width-18}px!important;height:${Math.max(80,r.height-heading-17)}px!important;z-index:2147483647!important;border:0!important;`;
    overlayFrame.contentWindow.__backtestEditorUI?.resize();
  }
  function overlayEscape(event){if(event.key==='Escape'&&overlayFrame){event.preventDefault();if(overlayFrame.contentWindow.__backtestEditorUI?.closeSearch?.())return;collapseOverlay();}}
  function collapseOverlay() {
    const active=overlayFrame;
    if(parent.__backtestFloatingEditor?.close===collapseOverlay)delete parent.__backtestFloatingEditor;
    if(active)active.contentWindow.__backtestEditorUI?.save();
    if(progressFrame)parent.cancelAnimationFrame(progressFrame);progressFrame=0;
    progressObserver?.disconnect();progressObserver=null;progressRoot=null;
    if(resizeShield)resizeShield.remove();resizeShield=null;floatingSummary=null;
    if(floatingObserver)floatingObserver.disconnect();floatingObserver=null;
    if(floating)floating.remove();floating=null;floatingTabs=null;
    if(backdrop)backdrop.remove();backdrop=null;
    parent.document.removeEventListener('keydown',overlayEscape,true);parent.removeEventListener('resize',syncFloating);
    if (overlayFrame) {
      if(formulaMode)delete overlayFrame.dataset.formulaFloating;
      if (previousFrameStyle === null) overlayFrame.removeAttribute('style');
      else overlayFrame.setAttribute('style', previousFrameStyle);
      overlayFrame = null;
    }
    if(active)active.contentWindow.__backtestEditorUI?.setFloating(false);
    document.getElementById('shell').style.height=height+'px';
    document.body.classList.remove('expanded'); resize();if(active)active.contentWindow.__backtestEditorUI?.focus();
  }
  window.addEventListener('message', event => {
    if(['backtester:execution-mode','backtester:mode-complete'].includes(event.data.type)&&(event.source===parent||Array.from(parent.document.querySelectorAll('iframe')).some(frame=>frame.contentWindow===event.source&&frame.src.includes('backtest_layout_shell')))){
      updateModeControls(event.data.mode||parent.__backtestExecutionMode||activeMode);if(event.data.type==='backtester:mode-complete')parent.__backtestFloatingEditor?.frame?.contentWindow.__backtestEditorUI?.focus();return;
    }
    if(event.data.type==='backtester:latest-summary'&&(event.source===parent||Array.from(parent.document.querySelectorAll('iframe')).some(frame=>frame.contentWindow===event.source&&frame.src.includes('backtest_layout_shell')))){
      updateFloatingSummary(event.data);return;
    }
    if(!formulaMode&&event.data.type==='backtester:flush' && (event.source===parent || Array.from(parent.document.querySelectorAll('iframe')).some(frame=>frame.contentWindow===event.source && frame.src.includes('backtest_layout_shell')))){
      // Submitting a form must not dismiss the user's floating editor.
      publish();saveHistory();
      message('backtester:flushed',{request:event.data.request});return;
    }
    if (event.source !== window.parent || event.data.type !== 'streamlit:render') return;
    const {args, theme} = event.data;
    formulaMode=!!args.formula;
    draftPreview=!!args.draft_preview;
    editor.setReadOnly(draftPreview);
    if(draftPreview){
      for(const id of ['editor-tab-control','inline-mode-control','expand-top','expand','height-grip','hint']){
        document.getElementById(id).style.display='none';
      }
    }
    if(formulaMode){
      document.body.classList.add('formula-editor');
      document.getElementById('shell').setAttribute('aria-label','手動條件算式編輯器');
      editor.textInput.getElement().setAttribute('aria-label','手動條件算式');
      editor.setOption('placeholder','ATR < std15 and (ATR * 3 < cum_high - price)');
      document.getElementById('hint').textContent='Ctrl+Enter 套用算式';
    }
    const scale=args.ui_scale || 1;
    document.documentElement.style.setProperty('--studio-ui-font',parent.getComputedStyle(parent.document.documentElement).getPropertyValue('--studio-ui-font'));
    baseStyle.textContent=baseCss.replace(/(-?\d*\.?\d+)px\b/g,(_,value)=>(Number(value)*scale)+'px');
    editor.setFontSize(args.font_size || 14*scale);
    if(preferredHeight===null){try{preferredHeight=Number(parent.localStorage.getItem('backtester-height:'+args.editor_id)||parent.sessionStorage.getItem('backtester-height:'+args.editor_id))||null;}catch(_){}}
    height = preferredHeight || args.height || 500;
    window.__backtestEditorSavedCode=args.saved_source ?? args.code ?? '';
    if(!formulaMode&&!draftPreview)window.__backtestEditorId=args.editor_id;
    document.getElementById('label').textContent = args.label || 'Python';
    inlineTabs.querySelectorAll('button').forEach(button=>button.setAttribute('aria-selected',String(button.dataset.inlineEditorTab===args.label)));
    const dark = args.appearance ? args.appearance === 'oled'
      : (theme ? theme.base === 'dark' || /^#0|^#1|^#2/i.test(theme.backgroundColor || '') : true);
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
    const palette = args.editor_palette || (dark ? {bg:'#0d0c09',panel:'#1b1813',fg:'#f4efe6',muted:'#d0c5b4',line:'#756b5b',modeoff:'#756b5b',accent:'#c9b393'}
      : {bg:'#fffefa',panel:'#ece7dd',fg:'#302c26',muted:'#665e52',line:'#8d806d',modeoff:'#8d806d',accent:'#77654f'});
    Object.entries(palette).forEach(([key,value]) => document.documentElement.style.setProperty('--'+key,value));
    document.documentElement.dataset.uiStyle = args.ui_style || 'floating';
    editor.setTheme(dark ? 'ace/theme/tomorrow_night' : 'ace/theme/textmate');
    if (revision !== args.revision) {
      syncing = true;
      revision = args.revision;
      formulaSubmitted=null;
      resetToken=args.reset_token||'';
      storageKey='backtester-editor-v1:'+(args.editor_id || args.label);
      viewKey='backtester-editor-view-v1:'+(args.editor_id || args.label);
      lastVisibleView=null;pendingView=null;lastFoldLevel=null;cachedHash=null;
      let saved=null;
      try { saved=JSON.parse(parent.__backtestEditorHistory?.get(storageKey) || parent.sessionStorage.getItem(storageKey) || parent.localStorage.getItem(storageKey)); } catch (_) {}
      let view=saved?.view;
      if(!view){try{view=JSON.parse(parent.localStorage.getItem(viewKey));}catch(_){}}
      if (saved && typeof saved.code==='string' && saved.history) {
        restoreHistory(saved);
        const replace=formulaMode
          ? saved.revision!==revision||
            (saved.baseSource!==window.__backtestEditorSavedCode&&saved.submittedFormula!==window.__backtestEditorSavedCode)
          : saved.revision!==revision && ((resetToken&&saved.resetToken!==resetToken)||saved.baseSource!==window.__backtestEditorSavedCode);
        if (replace && editor.getValue()!==(args.code || '')) {
          // Explicit source reload is an undoable replacement, not a history reset.
          editor.session.markUndoGroup();
          editor.session.doc.setValue(args.code || '');
          editor.session.markUndoGroup();
        }
      } else {
        editor.setValue(args.code || '', -1);
        editor.session.markUndoGroup();
        // Loading the initial script must never create an undo step to an empty file.
        editor.session.getUndoManager().reset();
      }
      cachedHash=null;
      restoreView(view);
      syncing = false;
      saveHistory();
      if(!formulaMode)publish();
    }
    if (!overlayFrame && !externalFloating && !document.fullscreenElement) document.getElementById('shell').style.height = height+'px';
    resize();
    applyPendingView();
    updateModeControls(args.execution_mode||parent.__backtestExecutionMode||activeMode);
  });
  editor.session.on('change', () => {cachedHash=null;if(!syncing)pendingView=null;if(!formulaMode)publish();queueHistory()});
  editor.session.on('changeFold',()=>{if(!syncing&&!restoringView&&!changingFolds)lastFoldLevel=null;queueHistory();});
  for(const event of ['changeScrollTop','changeScrollLeft'])editor.session.on(event,()=>{
    if(syncing||restoringView)return;clearTimeout(persistTimer);persistTimer=setTimeout(saveHistory,120);
  });
  editor.commands.on('afterExec', queueHistory);
  editor.on('blur',saveHistory);
  editor.commands.addCommand({name:'redoHistory',bindKey:{win:'Ctrl-Y|Ctrl-Shift-Z',mac:'Command-Shift-Z'},exec:()=>editor.redo()});
  editor.selection.on('changeCursor', () => {
    const position=editor.getCursorPosition();
    document.getElementById('position').textContent=`Ln ${position.row+1}, Col ${position.column+1}`;
    queueHistory();
  });
  document.getElementById('fold-level').onchange=event=>event.target.value==='all'?unfoldAll():foldLevel(Number(event.target.value));
  document.getElementById('inline-mode-switch').onclick=event=>message('backtester:set-execution-mode',{mode:event.currentTarget.getAttribute('aria-checked')==='true'?'short':'long'});
  document.getElementById('expand').onclick=expand;
  document.getElementById('expand-top').onclick=expand;
  document.getElementById('apply-formula').onclick=applyFormula;
  window.addEventListener('blur',()=>{if(formulaMode)applyFormula();});
  const grip=document.getElementById('height-grip');
  grip.onpointerdown=event=>{
    const start=event.clientY+(window.frameElement?.getBoundingClientRect().top||0),initial=document.getElementById('shell').getBoundingClientRect().height||height;event.preventDefault();
    // Cover the parent viewport while dragging: pointer capture in an iframe
    // cannot reliably follow the cursor beyond that frame's current bounds.
    const shield=parent.document.createElement('div');shield.dataset.editorResize='true';
    shield.style.cssText=scaleStyle('position:fixed;inset:0;z-index:2147483647;cursor:ns-resize;touch-action:none;');parent.document.body.append(shield);
    shield.onpointermove=e=>{height=preferredHeight=Math.max(280,Math.min(1800,initial+e.clientY-start));document.getElementById('shell').style.height=height+'px';resize();};
    shield.onpointerup=shield.onpointercancel=()=>{shield.remove();try{parent.localStorage.setItem('backtester-height:'+window.__backtestEditorId,String(height));}catch(_){}};
  };
  document.addEventListener('keydown', event => {
    const modifier=event.ctrlKey || event.metaKey, key=event.key.toLowerCase();
    if(modifier&&!event.altKey&&['f','h'].includes(key)){
      event.preventDefault();event.stopImmediatePropagation();openSearch(key==='h');return;
    }
    if(event.altKey&&!modifier&&['arrowup','arrowdown'].includes(key)){
      event.preventDefault();event.stopImmediatePropagation();
      editor.session.markUndoGroup();
      editor.execCommand((event.shiftKey?'copylines':'movelines')+(key==='arrowup'?'up':'down'));
      editor.session.markUndoGroup();editor.focus();return;
    }
    if(modifier&&(key==='enter'||key==='s')){
      event.preventDefault();event.stopImmediatePropagation();
      if(event.repeat)return;
      if(draftPreview)return;
      if(formulaMode){applyFormula();return;}
      saveHistory();
      message('backtester:action',{action:key==='enter'?'run':'save'});return;
    }
    if(modifier&&!event.altKey&&!event.shiftKey&&key==='e'&&!formulaMode&&!draftPreview){
      event.preventDefault();event.stopImmediatePropagation();
      if(!event.repeat)message('backtester:toggle-window',{});return;
    }
    if (key==='escape') {
      if(closeSearch()){event.preventDefault();event.stopImmediatePropagation();chordUntil=0;return;}
      if(editor.completer?.activated)return;
      if(!formulaMode&&!overlayFrame&&!document.fullscreenElement&&parent.__backtestFloatingEditor?.frame!==window.frameElement&&parent.__backtestStrategyWindow?.isOpen()){
        event.preventDefault();message('backtester:close-window',{});chordUntil=0;return;
      }
      if(parent.__backtestFloatingEditor?.frame===window.frameElement){event.preventDefault();parent.__backtestFloatingEditor.close();}
      else if (overlayFrame) { event.preventDefault(); collapseOverlay(); }
      if (document.fullscreenElement) document.exitFullscreen();
      chordUntil=0; return;
    }
    if (modifier && key==='k') {
      event.preventDefault(); event.stopImmediatePropagation(); chordUntil=Date.now()+2500; return;
    }
    if (Date.now()<chordUntil && /^[1-4j]$/.test(key)) {
      event.preventDefault(); event.stopImmediatePropagation(); chordUntil=0;
      if (key==='j') unfoldAll(); else foldLevel(+key);
    }
  }, true);
  document.addEventListener('fullscreenchange', () => {
    document.body.classList.toggle('expanded', !!document.fullscreenElement || !!overlayFrame);
    document.getElementById('shell').style.height=document.fullscreenElement ? '100vh' : height+'px';
    resize();
  });
  window.addEventListener('resize', resize);
  let wasVisible=visible();
  const visibilityObserver=new ResizeObserver(()=>{const nowVisible=visible(),before=wasVisible;if(!nowVisible&&wasVisible&&lastVisibleView)pendingView=lastVisibleView;wasVisible=nowVisible;if(!nowVisible)unifiedScroll.suspend();else if(!before)resize();applyPendingView();});visibilityObserver.observe(document.getElementById('editor'));
  parent.addEventListener('pagehide',saveHistory);
  window.addEventListener('pagehide', () => {clearTimeout(persistTimer);saveHistory();if(!formulaMode)publish();visibilityObserver.disconnect();parent.removeEventListener('pagehide',saveHistory);if(overlayFrame)collapseOverlay();else if(parent.__backtestFloatingEditor?.frame===window.frameElement)parent.__backtestFloatingEditor.close();unifiedScroll.cleanup();});
  window.__backtestEditorUI={save:saveHistory,getValue:()=>editor.getValue(),label:()=>document.getElementById('label').textContent,focus:()=>{if(editor.searchBox?.active)(editor.searchBox.activeInput||editor.searchBox.searchInput).focus({preventScroll:true});else editor.textInput.getElement().focus({preventScroll:true});},resize:()=>{resize();applyPendingView();},
    closeSearch,setWindowHeight:value=>{const next=value?Math.max(160,Math.round(value)):null;if(next===windowHeight)return;const view=captureView();windowHeight=next;document.body.classList.toggle('windowed',!!next);if(!next)document.getElementById('shell').style.height=height+'px';pendingView=view;resize();applyPendingView(false);},
    setFloating:active=>{const view=captureView();externalFloating=active;document.body.classList.toggle('expanded',active);document.getElementById('shell').style.height=active?'100vh':height+'px';pendingView=view;resize();applyPendingView(false);}};
  // Standalone preview for local browser checks.
  if (window.parent === window) {
    editor.setValue('class StrategyConfig:\n    def examineOpen(self, trade):\n        if trade["Close"] > 16799:\n            return True\n        return False\n', -1);
    document.getElementById('label').textContent='StrategyConfig';
  }
  message('streamlit:componentReady', {apiVersion:1});
  resize();
})();
