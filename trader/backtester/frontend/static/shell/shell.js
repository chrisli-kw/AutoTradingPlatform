(() => {
  let installed=false,observer=null,resizeObserver=null,current=null;
  let settingsResize=null;
  let validationWindow=null;
  let formulaResize=null;
  let clearHistoryHelp=null;
  let pressedOpenSelect=null;
  let roundnessRepeatCleanup=null;
  const datePickers=new Map();
  const win=parent,doc=win.document;
  const presentation=window.createBacktestViewState();
  let history=[],savedSources={},popup=null,pinned=false,showTimer=0,hideTimer=0,activeCard=null;
  let historyWriting=false;
  let comparison=null;const summaries=new Map();
  // Hovering a history card opens its Summary only after 3 s; a click opens it at once.
  const SUMMARY_HOVER_DELAY=3000;
  let pending=null,locked=false,submitted=false,sawRunning=false,lockTimer=0,queuedRuns=0,queueTimer=0;
  let snapshotContext='',modeChanging=false,queuedSave=false,modeTarget=null,queuedMode=null;
  let editorWorkspace='',preferredEditorTab='ExamineOpen',tabRestoreFrame=0,tabKeyPending=false;
  const editorTabNames=['ExamineOpen','RaisePosition','StopLoss','StopProfit','StrategyConfig'];
  const tabStorageKey=()=> 'backtester-editor-tab-v1:'+editorWorkspace;
  const strategyWindow=window.createStrategyWindow({savedSource:name=>savedSources[editorWorkspace+':'+name],attachWindowResize});
  parent.__backtestStrategyWindow=strategyWindow;
  function rememberEditorTab(event){
    const tab=event.target.closest?.('.st-key-strategy_tabs button[role=tab]');
    if(!editorWorkspace||!tab||!editorTabNames.includes(tab.textContent.trim()))return;
    if(event.type==='keydown'&&!['ArrowLeft','ArrowRight','Home','End','Enter',' '].includes(event.key))return;
    const save=()=>{const active=tab.parentElement.querySelector('[aria-selected=true]');const name=event.type==='click'?tab.textContent.trim():active?.textContent.trim();if(editorTabNames.includes(name)){preferredEditorTab=name;try{win.localStorage.setItem(tabStorageKey(),name);}catch(_){}}tabKeyPending=false;};
    if(event.type==='click')save();else{tabKeyPending=true;win.requestAnimationFrame(save);}
  }
  function restoreEditorTab(){
    if(!editorWorkspace||tabKeyPending||tabRestoreFrame||doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running')return;
    const list=doc.querySelector('.st-key-strategy_tabs [role=tablist]');
    if(!list||list.querySelector('[aria-selected=true]')?.textContent.trim()===preferredEditorTab)return;
    // Streamlit may reuse the tablist while React restores its default tab.
    // Recheck after rendering, rather than marking a DOM node restored once.
    tabRestoreFrame=win.requestAnimationFrame(()=>{
      tabRestoreFrame=0;
      if(tabKeyPending||doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running')return;
      const tab=Array.from(doc.querySelectorAll('.st-key-strategy_tabs button[role=tab]')).find(button=>button.textContent.trim()===preferredEditorTab);
      if(tab&&tab.getAttribute('aria-selected')!=='true')tab.click();
    });
  }
  const dirty=new Map();
  const editorFrames=()=>Array.from(doc.querySelectorAll('iframe')).filter(frame=>{try{return !!frame.contentWindow.__backtestEditorId;}catch(_){return false;}});
  function executionMode(){
    const input=doc.querySelector('.st-key-execution_mode input[type=checkbox]');
    return input?(input.checked?'long':'short'):null;
  }
  function modeChanged(event){
    // Only an explicit checkbox click can change the shared mode. React also
    // mutates this control while mounting it after navigating back to the editor.
    if(event.type!=='click'||!event.target.matches?.('input[type=checkbox]')||!event.target.closest('.st-key-execution_mode'))return;
    const mode=event.target.checked?'long':'short';
    win.requestAnimationFrame(()=>win.requestAnimationFrame(()=>setExecutionMode(mode,win)));
  }
  function broadcastMode(){
    const mode=parent.__backtestHistoryMode;if(!mode||parent.__backtestExecutionMode===mode)return;
    parent.__backtestExecutionMode=mode;
    editorFrames().forEach(frame=>frame.contentWindow.postMessage({type:'backtester:execution-mode',mode},'*'));
  }
  function setExecutionMode(mode,source){
    if(!['short','long'].includes(mode))return;
    if(modeChanging){if(mode!==modeTarget)queuedMode={mode,source};return;}
    if(locked)return;
    const input=doc.querySelector('.st-key-execution_mode input[type=checkbox]');if(!input||input.disabled)return;
    const historyInput=doc.querySelector('.st-key-history_mode input[type=checkbox]');
    modeChanging=true;modeTarget=mode;parent.__backtestModeChanging=true;
    const finish=ok=>{
      modeChanging=false;parent.__backtestModeChanging=false;broadcastMode();
      source.postMessage({type:'backtester:mode-complete',ok},'*');
      const next=queuedMode;queuedMode=null;
      if(next&&ok){setExecutionMode(next.mode,next.source);return;}
      const save=queuedSave;queuedSave=false;
      if(ok){
        if(save)requestAction('save');
        drainRunQueue();
      }else clearRunQueue();
    };
    if(executionMode()!==mode)input.click();
    if(historyInput&&historyInput.checked!==(mode==='long'))historyInput.click();
    const started=Date.now();
    const ready=()=>{
      broadcastMode();
      if(executionMode()===mode&&(!historyInput||parent.__backtestHistoryMode===mode)&&doc.querySelector('.stApp')?.getAttribute('data-test-script-state')!=='running'){finish(true);return;}
      if(Date.now()-started>10000){finish(false);return;}
      win.setTimeout(ready,40);
    };
    win.requestAnimationFrame(ready);
  }
  function updateStatus(){
    const queueText=queuedRuns?'回測排隊 · '+queuedRuns+' 筆':'';
    const floatingStatus=doc.querySelector('[data-editor-run-queue]');
    if(floatingStatus&&floatingStatus.textContent!==queueText)floatingStatus.textContent=queueText;
    const status=doc.querySelector('.studio-editor-status');if(!status)return;
    dirty.clear();
    for(const frame of editorFrames()){
      const w=frame.contentWindow;
      dirty.set(w.__backtestEditorId,w.ace.edit('editor').getValue()!==(savedSources[w.__backtestEditorId]??w.__backtestEditorSavedCode));
    }
    const text=queueText||(locked?'處理中…':Array.from(dirty.values()).some(Boolean)?'● 尚未儲存':'✓ 已儲存');
    if(status.textContent!==text)status.textContent=text;
  }
  function actionButton(action){
    const label=action==='run'?'執行回測':'儲存策略腳本';
    return Array.from(doc.querySelectorAll('.st-key-editor_toolbar [data-testid=stFormSubmitButton] button')).find(button=>button.textContent.trim()===label);
  }
  function scriptBusy(){
    return ['running','rerunRequested'].includes(doc.querySelector('.stApp')?.getAttribute('data-test-script-state'));
  }
  function clearRunQueue(){
    queuedRuns=0;win.clearTimeout(queueTimer);queueTimer=0;updateStatus();
  }
  function unlock(){locked=false;pending=null;submitted=false;sawRunning=false;win.clearTimeout(lockTimer);updateStatus();}
  function commit(){
    if(!pending||pending.waiting.size)return;
    const {action}=pending;pending=null;
    // Component values and acknowledgement messages are ordered. Let React
    // commit the buffered form values before clicking its real submit button.
    win.requestAnimationFrame(()=>win.requestAnimationFrame(()=>{
      const button=actionButton(action);
      if(button&&!button.disabled&&!scriptBusy()){
        submitted=true;
        button.click();
        return;
      }
      if(action==='run')queuedRuns++;
      unlock();drainRunQueue();
    }));
  }
  function startAction(action){
    locked=true;sawRunning=false;updateStatus();
    const frames=editorFrames(),request=Date.now()+':'+Math.random();
    pending={action,request,waiting:new Set(frames.map(f=>f.contentWindow))};
    // Fail closed when any editor cannot flush. Never submit stale content.
    lockTimer=win.setTimeout(()=>{
      if(pending){
        unlock();clearRunQueue();
        const status=doc.querySelector('.studio-editor-status');if(status)status.textContent='編輯區尚未就緒，請重試';
      }else if(!sawRunning){unlock();drainRunQueue();}
    },3000);
    frames.forEach(frame=>frame.contentWindow.postMessage({type:'backtester:flush',request},'*'));
    commit();
  }
  function drainRunQueue(){
    if(!queuedRuns||locked||modeChanging||scriptBusy())return;
    const button=actionButton('run');if(!button)return;
    if(button.disabled){
      if(!queueTimer)queueTimer=win.setTimeout(()=>{queueTimer=0;drainRunQueue();},80);
      return;
    }
    queuedRuns--;
    startAction('run');
  }
  function requestAction(action){
    if(action==='run'){
      queuedRuns++;
      updateStatus();drainRunQueue();
    }else if(action==='save'){
      if(modeChanging){queuedSave=true;return;}
      const button=actionButton(action);
      if(button&&!button.disabled&&!locked&&!scriptBusy())startAction(action);
    }
  }
  function keyboard(event){
    if(strategyWindow.keydown(event))return;
    if(event.key==='Escape'&&drawerBackdrop&&!doc.querySelector('[data-testid="stPopoverBody"],.stDialog [role="dialog"]')&&closeDrillDrawer()){event.preventDefault();event.stopImmediatePropagation();return;}
    if((event.ctrlKey||event.metaKey)&&!event.altKey&&!event.shiftKey&&event.key.toLowerCase()==='e'&&doc.querySelector('.st-key-workspace_strategy_card')&&!validationWindow){
      event.preventDefault();event.stopImmediatePropagation();if(!event.repeat)strategyWindow.toggle();return;
    }
    if(validationWindow){
      if(event.key==='Escape'&&!doc.fullscreenElement&&!doc.querySelector('.stDialog [role="dialog"]')&&
         !validationWindow.panel.querySelector('[role="combobox"][aria-expanded="true"]')){
        event.preventDefault();
        event.stopImmediatePropagation();
        if(!validationWindow.resize.cancel())closeValidationWindow();
      }
      return;
    }
    rememberEditorTab(event);
    if((event.ctrlKey||event.metaKey)&&['enter','s'].includes(event.key.toLowerCase())&&actionButton('run')){
      event.preventDefault();event.stopImmediatePropagation();
      if(!event.repeat)requestAction(event.key.toLowerCase()==='s'?'save':'run');
    }
    if(event.key==='Escape'&&(popup||summaries.size)){event.preventDefault();closeAllPreviews();}
    closeSettings(event);
  }
  function closePreview(){
    win.clearTimeout(showTimer);win.clearTimeout(hideTimer);if(popup)popup.remove();popup=null;pinned=false;activeCard=null;
  }
  function scheduleClose(){if(!pinned){win.clearTimeout(hideTimer);hideTimer=win.setTimeout(closePreview,200);}}
  function closeAllPreviews(){closePreview();if(comparison)comparison.remove();comparison=null;summaries.clear();}
  function keepHistoryOpen(panel){
    // Summary panels live outside the 回測紀錄 popover; a press inside one (× included)
    // must not reach the popover's outside-press handler, so only the Summary closes.
    for(const type of ['mousedown','touchstart'])panel.addEventListener(type,event=>event.stopPropagation());
  }
  function closeFromButton(event){
    event.preventDefault();event.stopPropagation();closeAllPreviews();
    const under=doc.elementFromPoint(event.clientX,event.clientY)?.closest?.('[data-history-card]');
    if(under)under.__summarySuppressed=true;
  }
  function columns(){
    const cards=Array.from(doc.querySelectorAll(':is(.st-key-history_records,.st-key-history_more_records) [data-testid="stButton"] button:not([data-history-delete]):not([data-history-mark]):not([data-history-record-action])')).filter(card=>!card.closest('.st-key-history_clear_footer'));
    const visible=cards.filter(card=>card.getBoundingClientRect().width>0&&card.getBoundingClientRect().height>0);
    const positions=[...new Set(visible.map(card=>Math.round(card.getBoundingClientRect().left)))].sort((a,b)=>a-b);
    return {cards:visible,positions};
  }
  function summaryPanel(item){
    const panel=doc.createElement('section');panel.className='studio-summary-preview';panel.dataset.summaryId=item.id;panel.setAttribute('aria-label','完整 Summary');
    const header=doc.createElement('header'),title=doc.createElement('strong'),close=doc.createElement('button');
    title.textContent=item.title+' · 完整 Summary';close.type='button';close.textContent='×';close.setAttribute('aria-label','關閉全部摘要');close.onclick=closeFromButton;header.append(title,close);panel.append(header);
    const table=doc.createElement('table');
    for(const row of item.rows){const tr=doc.createElement('tr');for(const value of row){const td=doc.createElement('td');td.textContent=value;tr.append(td);}table.append(tr);}
    panel.append(table);keepHistoryOpen(panel);return panel;
  }
  function layoutComparisons(){
    if(!comparison)return;
    const {cards,positions}=columns();if(!positions.length)return;
    const entries=[...summaries.values()];summaries.clear();
    for(const entry of entries){
      const card=cards.find(card=>card.__summaryItem?.id===entry.item.id);
      if(!card){entry.panel.remove();continue;}
      const item=card.__summaryItem;
      if(JSON.stringify(item)!==JSON.stringify(entry.item)){const panel=summaryPanel(item);entry.panel.replaceWith(panel);entry.panel=panel;entry.item=item;}
      const x=Math.round(card.getBoundingClientRect().left);
      const col=Math.max(0,positions.indexOf(x));
      const previous=summaries.get(col);if(previous)previous.panel.remove();
      entry.card=card;summaries.set(col,entry);
      const bounds=card.getBoundingClientRect(),panel=entry.panel;
      const width=Math.min(bounds.width,parseFloat(win.getComputedStyle(panel).maxWidth)||380,win.innerWidth-24);
      const top=Math.max(12,Math.min(win.innerHeight-132,bounds.bottom+6));
      panel.style.width=width+'px';
      panel.style.left=Math.max(12,Math.min(win.innerWidth-width-12,bounds.left))+'px';
      panel.style.top=top+'px';panel.style.maxHeight=Math.max(120,win.innerHeight-top-12)+'px';
    }
    if(!summaries.size){comparison.remove();comparison=null;}
  }
  function pinSummary(card,item){
    closePreview();
    if(!comparison){comparison=doc.createElement('section');comparison.className='studio-summary-comparison';comparison.setAttribute('role','dialog');comparison.setAttribute('aria-label','摘要比較');doc.body.append(comparison);}
    const {positions}=columns(),col=Math.max(0,positions.indexOf(Math.round(card.getBoundingClientRect().left)));
    const previous=summaries.get(col);if(previous)previous.panel.remove();summaries.delete(col);
    const panel=summaryPanel(item);panel.dataset.summaryColumn=String(col);comparison.append(panel);summaries.set(col,{item,card,panel});layoutComparisons();
    panel.querySelector('button').focus();
  }
  function preview(card,item,freeze=false){
    if(freeze){pinSummary(card,item);return;}
    if(summaries.size)return;
    if(pinned&&!freeze)return;
    closePreview();pinned=freeze;activeCard=card;
    popup=doc.createElement('section');popup.className='studio-summary-preview';popup.setAttribute('role','dialog');popup.setAttribute('aria-label','完整 Summary');
    const header=doc.createElement('header'),title=doc.createElement('strong'),close=doc.createElement('button');
    title.textContent=item.title+' · 完整 Summary';close.type='button';close.textContent='×';close.setAttribute('aria-label','關閉摘要');close.onclick=closeFromButton;header.append(title,close);popup.append(header);
    const table=doc.createElement('table');
    for(const row of item.rows){const tr=doc.createElement('tr');for(const value of row){const td=doc.createElement('td');td.textContent=value;tr.append(td);}table.append(tr);}
    popup.append(table);keepHistoryOpen(popup);doc.body.append(popup);
    const r=card.getBoundingClientRect(),p=popup.getBoundingClientRect();
    popup.style.left=Math.max(12,Math.min(win.innerWidth-p.width-12,r.left))+'px';
    const top=Math.max(12,Math.min(win.innerHeight-132,r.bottom+6));
    popup.style.top=top+'px';popup.style.maxHeight=Math.max(120,win.innerHeight-top-12)+'px';
    popup.onpointerenter=()=>win.clearTimeout(hideTimer);popup.onpointerleave=scheduleClose;
    if(freeze)close.focus();
  }
  function bindPreviews(){
    const cards=Array.from(doc.querySelectorAll(':is(.st-key-history_records,.st-key-history_more_records) [data-testid="stButton"] button:not([data-history-delete]):not([data-history-mark]):not([data-history-record-action])')).filter(card=>!card.closest('.st-key-history_clear_footer'));
    cards.forEach((card,index)=>{
      const item=history.find(item=>item.card_label===card.textContent.trim());if(!item){card.dataset.historyRecord='false';return;}
      card.__summaryItem=item;
      card.dataset.historyMarked=String(!!item.marked);
      card.dataset.historyRecord=String(!!item.new_record);
      const existingRecord=card.parentElement.querySelector('[data-history-record-action]');
      if(existingRecord)existingRecord.setAttribute('aria-pressed',String(!!item.new_record));
      const existingMark=card.parentElement.querySelector('[data-history-mark]');
      if(existingMark){existingMark.setAttribute('aria-pressed',String(!!item.marked));existingMark.title=item.marked?'取消此回測標記':'標記此回測（僅標色）';}
      if(card.dataset.summaryBound)return;
      card.parentElement.querySelectorAll('.studio-history-action').forEach(action=>action.remove());
      card.dataset.summaryBound='true';
      card.dataset.historyCard='true';
      card.onpointerenter=()=>{win.clearTimeout(hideTimer);win.clearTimeout(showTimer);if(card.__summarySuppressed)return;
        showTimer=win.setTimeout(()=>{if(card.isConnected&&card.matches(':hover'))preview(card,card.__summaryItem);},SUMMARY_HOVER_DELAY);};
      card.onpointerleave=()=>{card.__summarySuppressed=false;win.clearTimeout(showTimer);scheduleClose();};
      // Let React submit the selection before moving focus outside a popover. A card in the
      // 回測紀錄 list is re-rendered by the click: pin to its replacement with the same id.
      card.addEventListener('click',()=>{
        const id=card.__summaryItem?.id,until=Date.now()+1500;
        const pin=()=>{
          const target=card.isConnected?card:columns().cards.find(other=>other.__summaryItem?.id===id);
          if(target)preview(target,target.__summaryItem,true);
          else if(Date.now()<until)win.setTimeout(pin,50);
        };
        win.requestAnimationFrame(pin);
      });
      const trigger=doc.createElement('button');trigger.type='button';trigger.className='studio-history-action studio-history-delete';trigger.dataset.historyDelete='true';trigger.setAttribute('aria-label','刪除回測紀錄');trigger.title='刪除此回測紀錄';trigger.textContent='×';
      trigger.onpointerenter=()=>{win.clearTimeout(showTimer);closePreview();};
      trigger.onclick=event=>{
        event.preventDefault();event.stopPropagation();
        if(locked)return;
        closePreview();trigger.disabled=true;
        parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',dataType:'json',value:{type:'delete_history',id:card.__summaryItem.id,context:snapshotContext,token:Date.now()+':'+Math.random()}},'*');
      };
      const mark=doc.createElement('button');mark.type='button';mark.className='studio-history-action studio-history-mark';mark.dataset.historyMark='true';mark.setAttribute('aria-label','標記回測紀錄');mark.setAttribute('aria-pressed',String(!!item.marked));mark.title=item.marked?'取消此回測標記':'標記此回測（僅標色）';
      mark.innerHTML='<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6l-1 5 3 3v2H7v-2l3-3zM12 13v8" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
      mark.onpointerenter=()=>{win.clearTimeout(showTimer);closePreview();};
      mark.onclick=event=>{event.preventDefault();event.stopPropagation();if(locked)return;closePreview();mark.disabled=true;parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',dataType:'json',value:{type:'set_history_mark',id:card.__summaryItem.id,marked:!card.__summaryItem.marked,context:snapshotContext,token:Date.now()+':'+Math.random()}},'*');};
      const record=doc.createElement('button');record.type='button';record.className='studio-history-action studio-history-record';record.dataset.historyRecordAction='true';record.setAttribute('aria-label','設為 Benchmark');record.setAttribute('aria-pressed',String(!!item.new_record));record.title='設為 Benchmark（績效比較基準）';
      record.innerHTML='<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3l-5.6 2.9 1.1-6.2L3 9.6l6.2-.9Z" fill="currentColor" fill-opacity=".2" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>';
      record.onpointerenter=()=>{win.clearTimeout(showTimer);closePreview();};
      record.onclick=event=>{event.preventDefault();event.stopPropagation();if(locked)return;closePreview();record.disabled=true;parent.postMessage({isStreamlitMessage:true,type:'streamlit:setComponentValue',dataType:'json',value:{type:'set_history_record',id:card.__summaryItem.id,context:snapshotContext,token:Date.now()+':'+Math.random()}},'*');};
      card.parentElement.style.position='relative';card.parentElement.append(trigger,mark,record);
    });
    const busy=historyWriting||locked;
    doc.querySelectorAll('[data-history-delete],[data-history-mark],[data-history-record-action]').forEach(button=>{
      if(button.disabled!==busy)button.disabled=busy;
    });
    layoutComparisons();
  }
  function closeHistoryMenu(){
    if(!doc.querySelector('[data-testid="stPopoverBody"] .st-key-history_more_records'))return;
    const anchor=doc.querySelector('.st-key-history_more [data-testid="stPopover"] > div');
    // The anchor closes an open popover. The button inside it toggles instead.
    anchor?.click();
  }
  function toggleTarget(target){
    // Any open selectbox, and a multiselect only through its arrow: pressing it again closes the menu.
    const select=target.closest?.('[data-baseweb="select"]');
    if(!select||!select.querySelector('[role="combobox"][aria-expanded="true"]'))return null;
    if(target.closest('[data-baseweb="tag"]')||target.closest('svg')?.matches('[title="Clear all"],[title="Clear value"],[aria-label^="Clear"]'))return null;
    if(target.closest('svg')?.querySelector('title')?.textContent?.startsWith('Clear'))return null;
    if(select.closest('[data-testid="stMultiSelect"]')&&!target.closest('svg'))return null;
    return select;
  }
  function rememberOpenSelectPress(event){
    pressedOpenSelect=null;
    if(event.button!==0)return;
    pressedOpenSelect=toggleTarget(event.target);
  }
  function closeActionPopovers(event){
    const target=event.target;
    if(target.closest?.('.st-key-stop_backtest button'))clearRunQueue();
    if(event.detail>0&&pressedOpenSelect){
      const select=pressedOpenSelect;pressedOpenSelect=null;
      if(target.closest?.('[data-baseweb="select"]')===select){
        // Suppress the click that would otherwise reopen the menu after blur.
        event.preventDefault();event.stopPropagation();
        if(select.querySelector('[role="combobox"][aria-expanded="true"]')){
          doc.body.dispatchEvent(new win.MouseEvent('click',{bubbles:true,cancelable:true}));
        }
        select.querySelector('input')?.blur();
        return;
      }
    }
    if(target.closest?.('.st-key-top_navigation label,.st-key-clear_backtest_history button,.st-key-workspace_left,[data-editor-window]')){
      win.setTimeout(closeHistoryMenu,0);
    }
    const action=event.target.closest?.('[data-testid="stPopoverBody"] button');
    if(!action)return;
    const label=action.textContent.trim();
    if(label!=='重新初始化並回測'&&!label.startsWith('重新載入策略腳本'))return;
    const panel=action.closest('[data-testid="stPopoverBody"]');
    const trigger=Array.from(doc.querySelectorAll('.st-key-editor_toolbar [data-testid="stPopoverButton"]')).find(button=>button.textContent.includes('資料操作'));
    // Let the original submit event finish, then close before the run disables controls.
    // Do not dispatch Escape: that would also close a floating editor.
    win.setTimeout(()=>{if(trigger&&doc.contains(trigger)&&doc.contains(panel)&&panel.getBoundingClientRect().height>0)trigger.click();},0);
  }
  function closeSettings(event){
    if(event.key!=='Escape')return;
    const doc=parent.document,panel=doc.querySelector('[data-testid=stPopoverBody]');
    if(panel&&panel.querySelector('.st-key-history_limit_draft')&&parent.getComputedStyle(panel).opacity==='1'){
      const button=doc.querySelector('.st-key-source_settings button');
      if(button){event.preventDefault();event.stopPropagation();button.click();button.focus();}
    }
  }
  function highlightActiveOption(){
    const active=new Set();
    for(const input of doc.querySelectorAll('[aria-activedescendant]')){
      const target=doc.getElementById(input.getAttribute('aria-activedescendant'));
      const option=target?.closest('[role="option"]');if(option)active.add(option);
    }
    for(const option of doc.querySelectorAll('[data-studio-option-focus="true"]')){
      if(!active.has(option))delete option.dataset.studioOptionFocus;
    }
    for(const option of active){if(option.dataset.studioOptionFocus!=='true')option.dataset.studioOptionFocus='true';}
  }
  function bindDatePickers(){
    for(const [input,cleanup] of datePickers)if(!doc.contains(input)){cleanup();datePickers.delete(input);}
    doc.querySelectorAll('[class*="st-key-datetime_filter_"] input:not([type="date"]),[class*="st-key-datetime_study_"] input:not([type="datetime-local"])').forEach(input=>{
      const previous=datePickers.get(input);
      if(previous&&doc.contains(previous.button))return;
      if(previous){previous();datePickers.delete(input);}
      const root=input.closest('[data-testid="stTextInputRootElement"]')||input.parentElement;
      const precise=!!input.closest('[class*="st-key-datetime_study_"]');
      const picker=doc.createElement('input');picker.type=precise?'datetime-local':'date';if(precise)picker.step='1';picker.className='studio-filter-calendar-native';picker.tabIndex=-1;picker.setAttribute('aria-hidden','true');
      const button=doc.createElement('button');button.type='button';button.className='studio-filter-calendar-button';button.setAttribute('aria-label','選擇日期');button.title='選擇日期';
      button.innerHTML='<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="16" rx="2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M7 3v4m10-4v4M3 11h18m-13 4h2m4 0h2m-8 3h2m4 0h2" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';
      function sync(){
        const match=input.value.trim().match(/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})/);
        const date=match?match[1]+'-'+match[2].padStart(2,'0')+'-'+match[3].padStart(2,'0'):'';
        const clock=input.value.trim().match(/[T ](\d{2}:\d{2}(?::\d{2})?)/);
        picker.value=precise&&date?date+'T'+(clock?.[1]||'00:00:00'):date;
        picker.style.colorScheme=doc.querySelector('[data-studio-appearance]')?.dataset.studioAppearance==='oled'?'dark':'light';
      }
      button.onclick=()=>{sync();if(picker.showPicker)picker.showPicker();else{picker.focus();picker.click();}};
      picker.onchange=()=>{
        if(!picker.value)return;
        const match=input.value.trim().match(/^\d{4}[-/]\d{1,2}[-/]\d{1,2}(.*)$/);
        const value=precise?picker.value.replace(/-/g,'/').replace('T',' ')+(picker.value.length===16?':00':''):picker.value+(match?.[1]||'');
        input.focus();Object.getOwnPropertyDescriptor(win.HTMLInputElement.prototype,'value').set.call(input,value);
        input.dispatchEvent(new win.Event('input',{bubbles:true}));
        win.requestAnimationFrame(()=>{if(doc.contains(input))input.blur();});
      };
      root.append(picker,button);input.addEventListener('input',sync);
      const cleanup=()=>{input.removeEventListener('input',sync);picker.remove();button.remove();};cleanup.button=button;
      datePickers.set(input,cleanup);
    });
  }
  function bindClearHistoryHelp(){
    const button=doc.querySelector('.st-key-clear_backtest_history button');
    if(clearHistoryHelp?.button===button)return;
    clearHistoryHelp?.cleanup();clearHistoryHelp=null;if(!button)return;
    let tip=null;
    const hide=()=>{tip?.remove();tip=null;button.removeAttribute('aria-describedby');};
    const show=()=>{
      if(tip||button.disabled)return;
      tip=doc.createElement('div');tip.id='studio-history-clear-tip';tip.className='studio-history-clear-tip';tip.setAttribute('role','tooltip');
      tip.textContent='只清除 '+(win.__backtestHistoryMode||'short')+' 紀錄，保留目前 Benchmark（手動或自動指定）；未指定時才保留最高總損益的一筆。';
      button.setAttribute('aria-describedby',tip.id);doc.body.append(tip);
      const r=button.getBoundingClientRect(),t=tip.getBoundingClientRect();
      tip.style.left=Math.max(12,Math.min(win.innerWidth-t.width-12,r.right-t.width))+'px';
      tip.style.top=Math.max(4,r.top-t.height-10)+'px';
    };
    const escape=event=>{if(event.key==='Escape')hide();};
    button.addEventListener('pointerenter',show);button.addEventListener('focus',show);
    button.addEventListener('pointerleave',hide);button.addEventListener('blur',hide);button.addEventListener('click',hide);
    doc.addEventListener('scroll',hide,true);doc.addEventListener('keydown',escape);win.addEventListener('resize',hide);
    clearHistoryHelp={button,cleanup(){hide();button.removeEventListener('pointerenter',show);button.removeEventListener('focus',show);button.removeEventListener('pointerleave',hide);button.removeEventListener('blur',hide);button.removeEventListener('click',hide);doc.removeEventListener('scroll',hide,true);doc.removeEventListener('keydown',escape);win.removeEventListener('resize',hide);}};
  }
  function bindSettingsResize(){
    const modal=doc.querySelector('[role="dialog"]:has(.st-key-settings_dialog_content)');
    if(settingsResize?.modal===modal&&settingsResize.handles.every(handle=>doc.contains(handle)))return;
    settingsResize?.cleanup();
    const title=modal&&(modal.querySelector('[data-testid="stDialogTitle"],h2')||modal.firstElementChild);
    settingsResize=modal?attachWindowResize(modal,title,'settings','設定視窗'):null;
  }
  function attachWindowResize(modal,title,prefix,label){
    const handles=[];let shield=null;
    const edgeAttribute='data-'+prefix+'-resize-edge';
    const finish=()=>{shield?.remove();shield=null;};
    function position(){
      if(!doc.contains(modal))return;
      const r=modal.getBoundingClientRect();
      for(const handle of handles){
        const edge=handle.getAttribute(edgeAttribute);
        Object.assign(handle.style,edge.length===2
          ?{left:(edge.includes('w')?r.left:r.right)-7+'px',top:(edge.includes('n')?r.top:r.bottom)-7+'px',width:'14px',height:'14px'}
          :edge==='n'||edge==='s'
          ?{left:r.left+12+'px',top:(edge==='n'?r.top:r.bottom)-4+'px',width:Math.max(0,r.width-24)+'px',height:'8px'}
          :{left:(edge==='w'?r.left:r.right)-4+'px',top:r.top+12+'px',width:'8px',height:Math.max(0,r.height-24)+'px'});
      }
    }
    function setBounds(bounds){
      modal.style.setProperty('max-width','calc(100vw - 24px)','important');
      modal.style.setProperty('max-height','calc(100dvh - 24px)','important');
      for(const [key,value] of Object.entries(bounds))modal.style.setProperty(key,value+'px','important');
      position();
    }
    function fitViewport(){
      if(!modal.style.left){position();return;}
      const r=modal.getBoundingClientRect(),width=Math.min(r.width,win.innerWidth-24),height=Math.min(r.height,win.innerHeight-24);
      const left=Math.max(12,Math.min(r.left,win.innerWidth-width-12));
      const top=Math.max(12,Math.min(r.top,win.innerHeight-height-12));
      setBounds({left,top,width,height});
    }
    const cursor=edge=>edge==='move'?'move':edge.length===2?(edge==='nw'||edge==='se'?'nwse-resize':'nesw-resize'):(['n','s'].includes(edge)?'ns-resize':'ew-resize');
    function startDrag(event,edge){
        if(event.button!==0)return;event.preventDefault();event.stopPropagation();finish();
        const r=modal.getBoundingClientRect(),x=event.clientX,y=event.clientY;
        shield=doc.createElement('div');shield.setAttribute('data-'+prefix+'-resize-shield','true');
        shield.style.cssText='position:fixed;inset:0;z-index:1006;background:transparent;touch-action:none;cursor:'+cursor(edge);modal.append(shield);
        shield.onpointermove=point=>{
          let left=r.left,right=r.right,top=r.top,bottom=r.bottom;
          const minW=Math.min(320,win.innerWidth-24),minH=Math.min(240,win.innerHeight-24),dx=point.clientX-x,dy=point.clientY-y;
          if(edge==='move'){
            left=Math.max(12,Math.min(win.innerWidth-12-r.width,r.left+dx));right=left+r.width;
            top=Math.max(12,Math.min(win.innerHeight-12-r.height,r.top+dy));bottom=top+r.height;
          }else{
            if(edge.includes('e'))right=Math.max(left+minW,Math.min(win.innerWidth-12,r.right+dx));
            if(edge.includes('w'))left=Math.max(12,Math.min(right-minW,r.left+dx));
            if(edge.includes('s'))bottom=Math.max(top+minH,Math.min(win.innerHeight-12,r.bottom+dy));
            if(edge.includes('n'))top=Math.max(12,Math.min(bottom-minH,r.top+dy));
          }
          setBounds({left,top,width:right-left,height:bottom-top});
        };
        shield.onpointerup=shield.onpointercancel=finish;
    }
    for(const edge of ['n','s','w','e','nw','ne','sw','se']){
      const handle=doc.createElement('span');handle.setAttribute(edgeAttribute,edge);
      handle.setAttribute('aria-label','調整'+label+({n:'上',s:'下',w:'左',e:'右',nw:'左上',ne:'右上',sw:'左下',se:'右下'}[edge])+'邊界');
      handle.style.cssText='position:fixed;z-index:1005;touch-action:none;cursor:'+cursor(edge);
      handle.onpointerdown=event=>startDrag(event,edge);
      handles.push(handle);modal.append(handle);
    }
    const titleStyle=title?.getAttribute('style');
    const move=event=>{if(!event.target.closest('button,input,a,select,textarea'))startDrag(event,'move');};
    const moveAttribute='data-'+prefix+'-move';
    if(title){title.setAttribute(moveAttribute,'true');title.style.cursor='move';title.style.touchAction='none';title.addEventListener('pointerdown',move);}
    const sizeObserver=new ResizeObserver(position);sizeObserver.observe(modal);
    const escape=event=>{if(event.key==='Escape'&&shield){event.preventDefault();event.stopPropagation();finish();}};
    doc.addEventListener('scroll',position,true);doc.addEventListener('keydown',escape,true);win.addEventListener('resize',fitViewport);win.addEventListener('blur',finish);position();
    return {modal,handles,cancel(){if(!shield)return false;finish();return true;},
      cleanup(){finish();sizeObserver.disconnect();handles.forEach(handle=>handle.remove());if(title){title.removeEventListener('pointerdown',move);title.removeAttribute(moveAttribute);if(titleStyle===null)title.removeAttribute('style');else title.setAttribute('style',titleStyle);}doc.removeEventListener('scroll',position,true);doc.removeEventListener('keydown',escape,true);win.removeEventListener('resize',fitViewport);win.removeEventListener('blur',finish);}};
  }
  let drawerBackdrop=null;
  function bindDrillDrawer(){
    const drawer=doc.querySelector('.st-key-drill_drawer');
    if(drawer&&!drawerBackdrop){
      drawerBackdrop=doc.createElement('div');drawerBackdrop.className='studio-drill-drawer-backdrop';
      drawerBackdrop.addEventListener('click',closeDrillDrawer);doc.body.append(drawerBackdrop);
    }else if(!drawer&&drawerBackdrop){drawerBackdrop.remove();drawerBackdrop=null;}
  }
  function closeDrillDrawer(){
    const button=doc.querySelector('.st-key-drill_drawer_close button');
    if(button&&!button.disabled){button.click();drawerBackdrop?.remove();drawerBackdrop=null;return true;}
    return false;
  }
  function closeValidationWindow(restoreFocus=true){
    if(!validationWindow)return;
    const {panel,section,backdrop,resize,previousStyle,previousHeight}=validationWindow;
    validationWindow=null;
    resize.cleanup();
    backdrop.remove();
    delete panel.dataset.validationWindow;
    panel.removeAttribute('role');
    panel.removeAttribute('aria-label');
    if(previousStyle===null)panel.removeAttribute('style');
    else panel.setAttribute('style',previousStyle);
    section.style.minHeight=previousHeight;
    if(restoreFocus)panel.querySelector('[data-validation-expand]')?.focus({preventScroll:true});
  }
  function validationWindowAction(event){
    if(event.target.closest?.('[data-strategy-window-open]')){event.preventDefault();strategyWindow.toggle();return;}
    if(event.target.closest?.('[data-validation-close]')){
      closeValidationWindow();
      return;
    }
    const button=event.target.closest?.('[data-validation-expand]');
    const panel=button?.closest('.st-key-parameter_validation_content');
    const section=panel?.closest('.st-key-parameter_validation_section');
    if(!section||validationWindow)return;
    const previousStyle=panel.getAttribute('style'),previousHeight=section.style.minHeight;
    section.style.minHeight=section.getBoundingClientRect().height+'px';
    const backdrop=doc.createElement('div');
    backdrop.className='studio-validation-window-backdrop';
    backdrop.addEventListener('click',()=>closeValidationWindow());
    doc.body.append(backdrop);
    panel.dataset.validationWindow='true';
    panel.setAttribute('role','dialog');panel.setAttribute('aria-label','策略驗證');
    const resize=attachWindowResize(panel,panel.querySelector('.st-key-parameter_validation_title'),'validation','策略驗證視窗');
    validationWindow={panel,section,backdrop,resize,previousStyle,previousHeight};
    panel.querySelector('[data-validation-close]')?.focus({preventScroll:true});
  }
  function installRoundnessRepeat(){
    const selector='.st-key-roundness_less button,.st-key-roundness_more button';
    let active=null,timer=0;
    function finish(){
      win.clearTimeout(timer);timer=0;
      const previous=active;active=null;
      if(!previous?.slider.isConnected)return;
      const {slider,start,value,style,background,label}=previous;
      slider.style.cssText=style;slider.parentElement.style.background=background;
      slider.setAttribute('aria-valuenow',start);slider.setAttribute('aria-valuetext',start);
      if(label)label.textContent=String(start);
      if(value===start)return;
      // Commit through the slider's native drag path: one final value rather
      // than keyboard steps that each trigger a server round trip.
      const r=slider.getBoundingClientRect(),track=slider.parentElement.getBoundingClientRect();
      const target=value===0?track.left-12:value===100?track.right+12:track.left+track.width*value/100;
      const mouse=(target,type,x)=>target.dispatchEvent(new win.MouseEvent(type,{bubbles:true,cancelable:true,view:win,button:0,buttons:type==='mouseup'?0:1,clientX:x,clientY:r.top+r.height/2}));
      mouse(slider,'mousedown',r.left+r.width/2);
      win.requestAnimationFrame(()=>{
        if(!slider.isConnected)return;
        mouse(doc,'mousemove',target);
        win.requestAnimationFrame(()=>mouse(doc,'mouseup',target));
      });
    }
    function tick(){
      if(!active)return;
      const {slider,key,button}=active;
      const value=active.value;
      if(!slider.isConnected||!button.isConnected||button.disabled||
         (key==='ArrowRight'?value>=100:value<=0)){finish();return;}
      active.value=value+(key==='ArrowRight'?1:-1);
      slider.setAttribute('aria-valuenow',active.value);slider.setAttribute('aria-valuetext',active.value);
      if(active.label)active.label.textContent=String(active.value);
      slider.style.transform=`translate(${(slider.parentElement.clientWidth-slider.offsetWidth)*active.value/100}px,${active.y}px)`;
      if(active.colors.length>=2)slider.parentElement.style.background=`linear-gradient(to right,${active.colors[0]} 0%,${active.colors[0]} ${active.value}%,${active.colors.at(-1)} ${active.value}%,${active.colors.at(-1)} 100%)`;
    }
    function repeat(){tick();if(active)timer=win.setTimeout(repeat,70);}
    function down(event){
      const button=event.target.closest?.(selector);
      if(!button||button.disabled||event.button!==0)return;
      const slider=doc.querySelector('.st-key-roundness_draft [role="slider"]');
      if(!slider)return;
      event.preventDefault();event.stopImmediatePropagation();finish();
      const key=button.closest('.st-key-roundness_more')?'ArrowRight':'ArrowLeft';
      const start=Number(slider.getAttribute('aria-valuenow'));
      active={slider,key,button,start,value:start,style:slider.style.cssText,background:slider.parentElement.style.background,
        y:new win.DOMMatrixReadOnly(win.getComputedStyle(slider).transform).m42,
        colors:win.getComputedStyle(slider.parentElement).backgroundImage.match(/rgba?\([^)]*\)/g)||[],
        label:slider.querySelector('[data-testid="stSliderThumbValue"]')};
      slider.focus({preventScroll:true});tick();
      if(active)timer=win.setTimeout(repeat,350);
    }
    function move(event){
      if(!active)return;
      const r=active.button.getBoundingClientRect();
      if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)finish();
    }
    function click(event){
      if(event.detail>0&&event.target.closest?.(selector)){event.preventDefault();event.stopImmediatePropagation();}
    }
    function hidden(){if(doc.hidden)finish();}
    function escape(event){if(event.key==='Escape')finish();}
    const events=[['pointerdown',down],['pointermove',move],['pointerup',finish],['pointercancel',finish],['click',click],['visibilitychange',hidden],['keydown',escape]];
    events.forEach(([type,handler])=>doc.addEventListener(type,handler,true));
    win.addEventListener('blur',finish);
    return ()=>{finish();events.forEach(([type,handler])=>doc.removeEventListener(type,handler,true));win.removeEventListener('blur',finish);};
  }
  function bindFormulaResize(){
    const scope=doc.querySelector('[class*="st-key-research_filter_formula_"]');
    const input=scope?.querySelector('iframe'),box=input?.closest('[data-testid="stElementContainer"]');
    if(formulaResize&&formulaResize.input===input&&formulaResize.handles.every(handle=>box.contains(handle)))return;
    formulaResize?.cleanup();formulaResize=null;
    if(!box)return;
    const token=Array.from(scope.classList).find(name=>name.startsWith('st-key-research_filter_formula_'));
    const storageKey='backtester-formula-size:'+token;
    const minHeight=150,maxHeight=1000;
    const clamp=(value,min,max)=>Math.max(min,Math.min(value,max));
    const setSize=({left,width,height})=>{
      box.style.setProperty('--studio-formula-left',left+'%');
      box.style.setProperty('--studio-formula-width',width+'%');
      box.style.setProperty('--studio-formula-height',height+'px');
    };
    box.dataset.studioFormulaBox='true';
    try{
      const size=JSON.parse(win.localStorage.getItem(storageKey));
      if(size&&[size.left,size.width,size.height].every(Number.isFinite)&&size.left>=0&&size.width>0&&size.left+size.width<=100.0001){
        setSize({...size,height:clamp(size.height,minHeight,maxHeight)});
      }
    }catch(_){}
    let finishDrag=()=>{};
    const handles=['n','e','s','w','nw','ne','sw','se'].map(edge=>{
      const handle=doc.createElement('span');
      handle.dataset.formulaResizeEdge=edge;handle.setAttribute('aria-hidden','true');
      handle.addEventListener('pointerdown',event=>{
        if(event.button!==0)return;
        const bounds=box.getBoundingClientRect(),available=box.parentElement.getBoundingClientRect();
        if(!available.width)return;
        event.preventDefault();finishDrag();
        const pointer=event.pointerId,startX=event.clientX,startY=event.clientY;
        const startLeft=bounds.left-available.left,startRight=bounds.right-available.left;
        const startHeight=input.getBoundingClientRect().height,minWidth=Math.min(240,available.width);
        const shield=doc.createElement('div');
        shield.style.cssText='position:fixed;inset:0;z-index:2147483647;touch-action:none;user-select:none';
        shield.style.cursor=win.getComputedStyle(handle).cursor;
        doc.body.append(shield);
        let size=null;
        const move=event=>{
          if(event.pointerId!==pointer)return;
          const dx=event.clientX-startX,dy=event.clientY-startY;
          const left=edge.includes('w')?clamp(startLeft+dx,0,startRight-minWidth):startLeft;
          const right=edge.includes('e')?clamp(startRight+dx,left+minWidth,available.width):startRight;
          size={left:100*left/available.width,width:100*(right-left)/available.width,
                height:clamp(startHeight+(edge.includes('n')?-dy:edge.includes('s')?dy:0),minHeight,maxHeight)};
          setSize(size);
        };
        finishDrag=()=>{
          shield.remove();
          win.removeEventListener('blur',finishDrag);
          if(size)try{win.localStorage.setItem(storageKey,JSON.stringify(size));}catch(_){}
          finishDrag=()=>{};
        };
        shield.onpointermove=move;
        shield.onpointerup=shield.onpointercancel=finishDrag;
        win.addEventListener('blur',finishDrag);
      });
      box.append(handle);
      return handle;
    });
    formulaResize={input,handles,cleanup(){finishDrag();handles.forEach(handle=>handle.remove());}};
  }
  function bind(){
    if(validationWindow&&!validationWindow.panel.isConnected)closeValidationWindow(false);
    if(!roundnessRepeatCleanup)roundnessRepeatCleanup=installRoundnessRepeat();
    const moreButton=parent.document.querySelector('.st-key-history_more [data-testid=stPopoverButton]');
    if(moreButton){
      moreButton.setAttribute('aria-label','展開其他回測紀錄');
      if(!moreButton.querySelector('.studio-history-chevron')){
        const icon=parent.document.createElementNS('http://www.w3.org/2000/svg','svg');
        icon.classList.add('studio-history-chevron');icon.setAttribute('viewBox','0 0 24 24');icon.setAttribute('aria-hidden','true');
        const path=parent.document.createElementNS('http://www.w3.org/2000/svg','path');
        path.setAttribute('d','M6 9l6 6 6-6');path.setAttribute('stroke-width','2');path.setAttribute('stroke-linecap','round');path.setAttribute('stroke-linejoin','round');
        icon.append(path);moreButton.append(icon);
      }
    }
    presentation.bind(snapshotContext);
    bindDatePickers();
    bindClearHistoryHelp();
    bindSettingsResize();
    bindFormulaResize();
    const doc=parent.document,header=doc.querySelector('.st-key-global_header');
    if(popup&&activeCard&&!doc.contains(activeCard))closePreview();
    bindPreviews();updateStatus();broadcastMode();restoreEditorTab();highlightActiveOption();parent.__backtestFloatingEditor?.progress?.();
    strategyWindow.sync();bindDrillDrawer();
    const running=scriptBusy();
    if(locked&&submitted){
      if(running)sawRunning=true;
      else if(sawRunning)unlock();
    }
    drainRunQueue();
    if(!header||header===current)return;
    if(resizeObserver)resizeObserver.disconnect();current=header;
    const settings=doc.querySelector('.st-key-source_settings button');
    if(settings)settings.setAttribute('aria-label','資料來源與快取設定');
    // Streamlit wraps each container; the wrapper must stick, so its containing
    // block spans the page rather than ending at the header's own bottom edge.
    const wrapper=header.parentElement;
    wrapper.style.cssText+=';position:sticky;top:0;z-index:100;background:var(--studio-surface,#fff);';
    const measure=()=>{
      const height=wrapper.getBoundingClientRect().height;
      doc.documentElement.style.setProperty('--studio-header-height',height+'px');
      const main=doc.querySelector('[data-testid=stMain]');
      if(main)main.style.scrollPaddingTop=(height+12)+'px';
    };
    resizeObserver=new ResizeObserver(measure);resizeObserver.observe(wrapper);measure();
  }
  function editorMessage(event){
    if(editorFrames().some(frame=>frame.contentWindow===event.source)){
      if(event.data.type==='backtester:editor-interaction')closeHistoryMenu();
      if(event.data.type==='backtester:action')requestAction(event.data.action);
      if(event.data.type==='backtester:flushed'&&pending?.request===event.data.request){pending.waiting.delete(event.source);commit();}
      if(event.data.type==='backtester:dirty'){updateStatus();parent.__backtestFloatingEditor?.refresh?.();strategyWindow.dirty();}
      if(event.data.type==='backtester:toggle-window')strategyWindow.toggle();
      if(event.data.type==='backtester:close-window')strategyWindow.close();
      if(event.data.type==='backtester:set-execution-mode')setExecutionMode(event.data.mode,event.source);
      return;
    }
  }
  parent.addEventListener('message',editorMessage);
  let committedSummary=null, previewPayload=null, previewSummary=null, previewRoot=null;
  function publishSummary(summary){
    if(!summary||parent.__backtestLatestSummary===summary)return;
    parent.__backtestLatestSummary=summary;
    strategyWindow.summary();
    editorFrames().forEach(frame=>frame.contentWindow.postMessage({type:'backtester:latest-summary',...summary},'*'));
  }
  function syncResultPreview(){
    const payload=previewRoot?.querySelector('[data-studio-backtest-preview]')?.dataset.studioBacktestPreview||null;
    if(payload===previewPayload)return;
    previewPayload=payload;
    try{previewSummary=payload?JSON.parse(payload):null;}catch(_){previewSummary=null;}
    publishSummary(previewSummary||committedSummary);
  }
  const previewObserver=new MutationObserver(syncResultPreview);
  function observeResultPreview(){
    const root=doc.querySelector('.st-key-backtest_progress');
    if(root===previewRoot)return;
    previewObserver.disconnect();
    previewRoot=root;
    if(root)previewObserver.observe(root,{childList:true,subtree:true});
    syncResultPreview();
  }
  function bindPageChanges(mutations){
    // The progress and preview observers already handle updates in this row.
    if(mutations.some(({target})=>!target.closest?.('.st-key-backtest_progress,.studio-strategy-window')))bind();
  }
  window.addEventListener('message',event=>{
    if(event.source!==parent||event.data.type!=='streamlit:render')return;
    const nextContext=event.data.args.snapshot_context||'';
    if(snapshotContext!==nextContext){
      closeAllPreviews();
      if(snapshotContext)clearRunQueue();
      snapshotContext=nextContext;
    }
    const nextWorkspace=event.data.args.editor_workspace||'';
    if(editorWorkspace!==nextWorkspace){if(editorWorkspace&&nextWorkspace)clearRunQueue();editorWorkspace=nextWorkspace;preferredEditorTab='ExamineOpen';try{const saved=win.localStorage.getItem(tabStorageKey());if(editorTabNames.includes(saved))preferredEditorTab=saved;}catch(_){}}
    history=event.data.args.history||[];savedSources=event.data.args.saved_sources||{};
    historyWriting=!!event.data.args.history_writing;
    parent.__backtestHistoryMode=event.data.args.history_mode||'short';
    committedSummary={items:event.data.args.latest_summary||[],label:event.data.args.latest_label||''};
    observeResultPreview();
    publishSummary(previewSummary||committedSummary);
    if(!installed){installed=true;observer=new MutationObserver(bindPageChanges);observer.observe(parent.document.body,{childList:true,subtree:true,attributes:true,attributeFilter:['data-test-script-state','aria-selected','aria-activedescendant']});parent.document.addEventListener('keydown',keyboard,true);parent.document.addEventListener('click',validationWindowAction,true);parent.document.addEventListener('click',rememberEditorTab,true);parent.document.addEventListener('mousedown',rememberOpenSelectPress,true);parent.document.addEventListener('click',closeActionPopovers,true);parent.document.addEventListener('change',modeChanged,true);parent.document.addEventListener('click',modeChanged,true);parent.document.addEventListener('scroll',layoutComparisons,true);parent.addEventListener('resize',layoutComparisons);}
    bind();parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:0},'*');
  });
  window.addEventListener('pagehide',()=>{
    previewObserver.disconnect();win.clearTimeout(queueTimer);
    parent.document.removeEventListener('click',validationWindowAction,true);
    closeValidationWindow(false);
    strategyWindow.cleanup();drawerBackdrop?.remove();drawerBackdrop=null;
  });
  window.addEventListener('pagehide',()=>{roundnessRepeatCleanup?.();datePickers.forEach(cleanup=>cleanup());datePickers.clear();clearHistoryHelp?.cleanup();settingsResize?.cleanup();formulaResize?.cleanup();closeAllPreviews();win.clearTimeout(lockTimer);win.cancelAnimationFrame(tabRestoreFrame);if(observer)observer.disconnect();if(resizeObserver)resizeObserver.disconnect();parent.removeEventListener('message',editorMessage);parent.document.removeEventListener('keydown',keyboard,true);parent.document.removeEventListener('click',rememberEditorTab,true);parent.document.removeEventListener('mousedown',rememberOpenSelectPress,true);parent.document.removeEventListener('click',closeActionPopovers,true);parent.document.removeEventListener('change',modeChanged,true);parent.document.removeEventListener('click',modeChanged,true);parent.document.removeEventListener('scroll',layoutComparisons,true);parent.removeEventListener('resize',layoutComparisons);});
  parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
})();
