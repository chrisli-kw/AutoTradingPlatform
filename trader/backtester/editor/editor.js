/* Local Ace component bridge. No strategy source is sent to an external service. */
(() => {
  const editor = ace.edit('editor');
  editor.session.setMode('ace/mode/python');
  editor.session.setUseWorker(false);
  editor.setOptions({showPrintMargin:false, tabSize:4, useSoftTabs:true, showFoldWidgets:true,
    highlightActiveLine:true, fontSize:14, scrollPastEnd:.15, copyWithEmptySelection:true});
  editor.session.setFoldStyle('markbeginend');
  let revision = null, syncing = false, height = 500, chordUntil = 0;
  let storageKey = null, persistQueued = false;
  function saveHistory() {
    if (syncing || !storageKey) return;
    const manager=editor.session.getUndoManager();
    const state={revision,code:editor.getValue(),history:manager.toJSON(),
      rev:manager.$rev,maxRev:manager.$maxRev,redoBase:manager.$redoStackBaseRev,
      mark:manager.mark,selections:manager.selections,selection:editor.selection.toJSON(),
      scrollTop:editor.session.getScrollTop(),scrollLeft:editor.session.getScrollLeft()};
    // Tab-scoped storage survives component remounts and is cleared when the tab closes.
    try {
      const serialized=JSON.stringify(state);
      parent.__backtestEditorHistory=parent.__backtestEditorHistory || new Map();
      parent.__backtestEditorHistory.set(storageKey,serialized);
      try { parent.sessionStorage.setItem(storageKey,serialized); } catch (_) {}
    } catch (_) { /* Keep native undo usable if browser storage is unavailable. */ }
  }
  function queueHistory() {
    if (syncing || persistQueued) return;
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
  let preferredHeight=null;
  const message = (type, rest={}) => window.parent.postMessage({...(type.startsWith('streamlit:')?{isStreamlitMessage:true}:{}), type, ...rest}, '*');
  const publish = () => {
    if (!syncing && revision !== null) message('streamlit:setComponentValue', {
      value:{revision, value:editor.getValue()}, dataType:'json'});
    message('backtester:dirty', {editor_id:storageKey, dirty:editor.getValue() !== window.__backtestEditorSavedCode});
  };
  const resize = () => {
    if (!document.fullscreenElement && !overlayFrame) message('streamlit:setFrameHeight', {height});
    editor.resize(true);
  };
  function foldLevel(level) {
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
    editor.focus();
  }
  function expand() {
    if (overlayFrame) { collapseOverlay(); return; }
    if (parent===window) return;
    document.body.classList.add('expanded');
    overlayFrame=window.frameElement;previousFrameStyle=overlayFrame.getAttribute('style');
    const doc=parent.document;
    backdrop=doc.createElement('div');backdrop.style.cssText='position:fixed;inset:0;background:#0006;z-index:2147483645';doc.body.append(backdrop);
    floating=doc.createElement('section');floating.dataset.editorWindow='true';floating.setAttribute('role','dialog');floating.setAttribute('aria-label','策略編輯器');
    floating.style.cssText='position:fixed;left:12px;top:12px;width:calc(100vw - 24px);height:calc(100dvh - 24px);min-width:300px;min-height:280px;max-width:calc(100vw - 12px);max-height:calc(100dvh - 12px);resize:none;overflow:hidden;z-index:2147483646;background:var(--studio-surface,#fff);border:1px solid var(--studio-border,#8495ab);border-radius:9px;box-shadow:0 10px 40px #0005';
    const bar=doc.createElement('header');bar.style.cssText='height:38px;display:flex;align-items:center;gap:8px;padding:0 10px;color:var(--studio-foreground,#182337);cursor:move;user-select:none;touch-action:none';
    const title=doc.createElement('span');title.textContent=document.getElementById('label').textContent+' · 拖曳移動／右下角調整大小';title.style.cssText='font:12px system-ui;flex:1';bar.append(title);
    let restored=null;
    for(const [text,action] of [['最大化／還原',()=>{
      if(restored){floating.style.cssText=restored;restored=null;}else{restored=floating.style.cssText;Object.assign(floating.style,{left:'6px',top:'6px',width:'calc(100vw - 12px)',height:'calc(100dvh - 12px)'});}syncFloating();
    }],['關閉 · Esc',collapseOverlay]]){
      const button=doc.createElement('button');button.type='button';button.textContent=text;button.style.cssText='font:12px system-ui;padding:3px 8px;border:1px solid var(--studio-border);border-radius:5px;background:var(--studio-surface);color:var(--studio-foreground);cursor:pointer';button.onclick=action;bar.append(button);
    }
    bar.onpointerdown=e=>{
      if(e.target.closest('button'))return;
      const r=floating.getBoundingClientRect(),x=e.clientX,y=e.clientY;bar.setPointerCapture(e.pointerId);
      bar.onpointermove=p=>{floating.style.left=Math.max(0,Math.min(parent.innerWidth-r.width,r.left+p.clientX-x))+'px';floating.style.top=Math.max(0,Math.min(parent.innerHeight-42,r.top+p.clientY-y))+'px';syncFloating();};
      bar.onpointerup=()=>{bar.onpointermove=null;};
    };
    const grip=doc.createElement('span');grip.dataset.windowResize='editor';grip.setAttribute('role','separator');grip.setAttribute('aria-label','調整編輯視窗大小');grip.textContent='◢';
    grip.style.cssText='position:absolute;right:0;bottom:0;width:18px;height:18px;line-height:18px;text-align:right;color:var(--studio-muted);font-size:14px;cursor:nwse-resize;touch-action:none;user-select:none';
    grip.onpointerdown=event=>{
      event.preventDefault();const r=floating.getBoundingClientRect(),x=event.clientX,y=event.clientY;
      const shield=doc.createElement('div');shield.style.cssText='position:fixed;inset:0;z-index:2147483647;cursor:nwse-resize;touch-action:none';doc.body.append(shield);
      shield.onpointermove=e=>{floating.style.width=Math.max(300,Math.min(parent.innerWidth-r.left-6,r.width+e.clientX-x))+'px';floating.style.height=Math.max(280,Math.min(parent.innerHeight-r.top-6,r.height+e.clientY-y))+'px';syncFloating();};
      shield.onpointerup=shield.onpointercancel=()=>shield.remove();
    };
    floating.append(bar,grip);doc.body.append(floating);
    floatingObserver=new parent.ResizeObserver(syncFloating);floatingObserver.observe(floating);
    parent.document.addEventListener('keydown',overlayEscape,true);parent.addEventListener('resize',syncFloating);
    document.getElementById('shell').style.height='100vh';syncFloating();
    editor.focus(); resize();
  }
  function syncFloating(){
    if(!floating||!overlayFrame)return;
    const r=floating.getBoundingClientRect();
    overlayFrame.style.cssText=`position:fixed!important;left:${r.left+1}px!important;top:${r.top+38}px!important;width:${r.width-2}px!important;height:${r.height-54}px!important;z-index:2147483647!important;border:0!important;`;
    editor.resize(true);
  }
  function overlayEscape(event){if(event.key==='Escape'&&overlayFrame){event.preventDefault();collapseOverlay();}}
  function collapseOverlay() {
    if(floatingObserver)floatingObserver.disconnect();floatingObserver=null;
    if(floating)floating.remove();floating=null;
    if(backdrop)backdrop.remove();backdrop=null;
    parent.document.removeEventListener('keydown',overlayEscape,true);parent.removeEventListener('resize',syncFloating);
    if (overlayFrame) {
      if (previousFrameStyle === null) overlayFrame.removeAttribute('style');
      else overlayFrame.setAttribute('style', previousFrameStyle);
      overlayFrame = null;
    }
    document.getElementById('shell').style.height=height+'px';
    document.body.classList.remove('expanded'); resize(); editor.focus();
  }
  window.addEventListener('message', event => {
    if(event.data.type==='backtester:flush' && (event.source===parent || Array.from(parent.document.querySelectorAll('iframe')).some(frame=>frame.contentWindow===event.source && frame.src.includes('backtest_layout_shell')))){
      // Submitting a form must not dismiss the user's floating editor.
      publish();saveHistory();
      message('backtester:flushed',{request:event.data.request});return;
    }
    if (event.source !== window.parent || event.data.type !== 'streamlit:render') return;
    const {args, theme} = event.data;
    if(preferredHeight===null){try{preferredHeight=Number(parent.sessionStorage.getItem('backtester-height:'+args.editor_id))||null;}catch(_){}}
    height = preferredHeight || args.height || 500;
    window.__backtestEditorSavedCode=args.saved_source ?? args.code ?? '';
    window.__backtestEditorId=args.editor_id;
    document.getElementById('label').textContent = args.label || 'Python';
    const dark = args.appearance ? args.appearance === 'oled'
      : (theme ? theme.base === 'dark' || /^#0|^#1|^#2/i.test(theme.backgroundColor || '') : true);
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
    const palette = dark ? {bg:'#06080c',panel:'#101318',fg:'#f3f6fc',muted:'#a8b4c7',line:'#303744'}
      : {bg:'#f8faff',panel:'#f8f9fc',fg:'#182337',muted:'#5d6b80',line:'#dfe5ef'};
    Object.entries(palette).forEach(([key,value]) => document.documentElement.style.setProperty('--'+key,value));
    editor.setTheme(dark ? 'ace/theme/tomorrow_night' : 'ace/theme/textmate');
    if (revision !== args.revision) {
      syncing = true;
      revision = args.revision;
      storageKey='backtester-editor-v1:'+(args.editor_id || args.label);
      let saved=null;
      try { saved=JSON.parse(parent.__backtestEditorHistory?.get(storageKey) || parent.sessionStorage.getItem(storageKey)); } catch (_) {}
      if (saved && typeof saved.code==='string' && saved.history) {
        restoreHistory(saved);
        if (saved.revision!==revision && editor.getValue()!==(args.code || '')) {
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
      editor.session.unfold();
      syncing = false;
      saveHistory();
      publish();
    }
    if (!overlayFrame && !document.fullscreenElement) document.getElementById('shell').style.height = height+'px';
    resize();
  });
  editor.session.on('change', () => {publish();queueHistory()});
  editor.commands.on('afterExec', queueHistory);
  editor.commands.addCommand({name:'redoHistory',bindKey:{win:'Ctrl-Y|Ctrl-Shift-Z',mac:'Command-Shift-Z'},exec:()=>editor.redo()});
  editor.selection.on('changeCursor', () => {
    const position=editor.getCursorPosition();
    document.getElementById('position').textContent=`Ln ${position.row+1}, Col ${position.column+1}`;
    queueHistory();
  });
  document.querySelectorAll('[data-level]').forEach(button => button.onclick=() => foldLevel(+button.dataset.level));
  document.getElementById('unfold').onclick=() => { editor.session.unfold(); editor.focus(); };
  document.getElementById('expand').onclick=expand;
  const grip=document.getElementById('height-grip');
  grip.onpointerdown=event=>{
    const start=event.clientY+(window.frameElement?.getBoundingClientRect().top||0),initial=height;event.preventDefault();
    // Cover the parent viewport while dragging: pointer capture in an iframe
    // cannot reliably follow the cursor beyond that frame's current bounds.
    const shield=parent.document.createElement('div');shield.dataset.editorResize='true';
    shield.style.cssText='position:fixed;inset:0;z-index:2147483647;cursor:ns-resize;touch-action:none;';parent.document.body.append(shield);
    shield.onpointermove=e=>{height=preferredHeight=Math.max(280,Math.min(1800,initial+e.clientY-start));document.getElementById('shell').style.height=height+'px';resize();};
    shield.onpointerup=shield.onpointercancel=()=>{shield.remove();try{parent.sessionStorage.setItem('backtester-height:'+window.__backtestEditorId,String(height));}catch(_){}};
  };
  document.addEventListener('keydown', event => {
    const modifier=event.ctrlKey || event.metaKey, key=event.key.toLowerCase();
    if(event.altKey&&!modifier&&['arrowup','arrowdown'].includes(key)){
      event.preventDefault();event.stopImmediatePropagation();
      editor.session.markUndoGroup();
      editor.execCommand((event.shiftKey?'copylines':'movelines')+(key==='arrowup'?'up':'down'));
      editor.session.markUndoGroup();editor.focus();return;
    }
    if(modifier&&(key==='enter'||key==='s')){
      event.preventDefault();event.stopImmediatePropagation();publish();saveHistory();
      message('backtester:action',{action:key==='enter'?'run':'save'});return;
    }
    if (key==='escape') {
      if (overlayFrame) { event.preventDefault(); collapseOverlay(); }
      if (document.fullscreenElement) document.exitFullscreen();
      chordUntil=0; return;
    }
    if (modifier && key==='k') {
      event.preventDefault(); event.stopImmediatePropagation(); chordUntil=Date.now()+2500; return;
    }
    if (Date.now()<chordUntil && /^[1-4j]$/.test(key)) {
      event.preventDefault(); event.stopImmediatePropagation(); chordUntil=0;
      if (key==='j') editor.session.unfold(); else foldLevel(+key);
    }
  }, true);
  document.addEventListener('fullscreenchange', () => {
    document.body.classList.toggle('expanded', !!document.fullscreenElement || !!overlayFrame);
    document.getElementById('shell').style.height=document.fullscreenElement ? '100vh' : height+'px';
    resize();
  });
  window.addEventListener('resize', resize);
  window.addEventListener('pagehide', () => {saveHistory();publish();if(overlayFrame)collapseOverlay()});
  // Standalone preview for local browser checks.
  if (window.parent === window) {
    editor.setValue('class StrategyConfig:\n    def examineOpen(self, trade):\n        if trade["Close"] > 16799:\n            return True\n        return False\n', -1);
    document.getElementById('label').textContent='StrategyConfig';
  }
  message('streamlit:componentReady', {apiVersion:1});
  resize();
})();
