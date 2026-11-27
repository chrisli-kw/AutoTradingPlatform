(() => {
  let installed=false,observer=null,resizeObserver=null,current=null;
  const win=parent,doc=win.document;
  let history=[],savedSources={},popup=null,pinned=false,showTimer=0,hideTimer=0,activeCard=null;
  let comparison=null;const summaries=new Map();
  let pending=null,locked=false,sawRunning=false,lockTimer=0;
  const dirty=new Map();
  const editorFrames=()=>Array.from(doc.querySelectorAll('iframe')).filter(frame=>{try{return !!frame.contentWindow.__backtestEditorId;}catch(_){return false;}});
  function updateStatus(){
    const status=doc.querySelector('.studio-editor-status');if(!status)return;
    dirty.clear();
    for(const frame of editorFrames()){
      const w=frame.contentWindow;
      dirty.set(w.__backtestEditorId,w.ace.edit('editor').getValue()!==(savedSources[w.__backtestEditorId]??w.__backtestEditorSavedCode));
    }
    const text=locked?'處理中…':Array.from(dirty.values()).some(Boolean)?'● 尚未儲存':'✓ 已儲存';
    if(status.textContent!==text)status.textContent=text;
  }
  function actionButton(action){
    const label=action==='run'?'執行回測':'儲存策略腳本';
    return Array.from(doc.querySelectorAll('.st-key-editor_toolbar [data-testid=stFormSubmitButton] button')).find(button=>button.textContent.trim()===label);
  }
  function unlock(){locked=false;pending=null;sawRunning=false;win.clearTimeout(lockTimer);updateStatus();}
  function commit(){
    if(!pending||pending.waiting.size)return;
    const action=pending.action;pending=null;
    // Component values and acknowledgement messages are ordered. Let React
    // commit the buffered form values before clicking its real submit button.
    win.requestAnimationFrame(()=>win.requestAnimationFrame(()=>{
      const button=actionButton(action);
      if(button&&!button.disabled)button.click();else unlock();
    }));
  }
  function requestAction(action){
    if(!['run','save'].includes(action))return;
    const button=actionButton(action);
    if(!button||button.disabled||locked||doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running')return;
    locked=true;sawRunning=false;updateStatus();
    const frames=editorFrames(),request=Date.now()+':'+Math.random();
    pending={action,request,waiting:new Set(frames.map(f=>f.contentWindow))};
    // Fail closed when any editor cannot flush. Never submit stale content.
    lockTimer=win.setTimeout(()=>{if(pending){unlock();const status=doc.querySelector('.studio-editor-status');if(status)status.textContent='編輯區尚未就緒，請重試';}else if(!sawRunning)unlock();},3000);
    frames.forEach(frame=>frame.contentWindow.postMessage({type:'backtester:flush',request},'*'));
    commit();
  }
  function keyboard(event){
    if((event.ctrlKey||event.metaKey)&&['enter','s'].includes(event.key.toLowerCase())&&actionButton('run')){
      event.preventDefault();event.stopImmediatePropagation();requestAction(event.key.toLowerCase()==='s'?'save':'run');
    }
    if(event.key==='Escape'&&(popup||summaries.size)){event.preventDefault();closeAllPreviews();}
    closeSettings(event);
  }
  function closePreview(){
    win.clearTimeout(showTimer);win.clearTimeout(hideTimer);if(popup)popup.remove();popup=null;pinned=false;activeCard=null;
  }
  function scheduleClose(){if(!pinned){win.clearTimeout(hideTimer);hideTimer=win.setTimeout(closePreview,200);}}
  function closeAllPreviews(){closePreview();if(comparison)comparison.remove();comparison=null;summaries.clear();}
  function columns(){
    const cards=Array.from(doc.querySelectorAll('.st-key-history_records .stButton>button:not([data-summary-pin])'));
    const positions=[...new Set(cards.map(card=>Math.round(card.getBoundingClientRect().left)))].sort((a,b)=>a-b);
    return {cards,positions};
  }
  function summaryPanel(item){
    const panel=doc.createElement('section');panel.className='studio-summary-preview';panel.dataset.summaryId=item.id;panel.setAttribute('aria-label','完整 Summary');
    const header=doc.createElement('header'),title=doc.createElement('strong'),close=doc.createElement('button');
    title.textContent=item.title+' · 完整 Summary';close.type='button';close.textContent='×';close.setAttribute('aria-label','關閉全部摘要');close.onclick=closeAllPreviews;header.append(title,close);panel.append(header);
    const table=doc.createElement('table');
    for(const row of item.rows){const tr=doc.createElement('tr');for(const value of row){const td=doc.createElement('td');td.textContent=value;tr.append(td);}table.append(tr);}
    panel.append(table);return panel;
  }
  function layoutComparisons(){
    if(!comparison)return;
    const {cards,positions}=columns();if(!positions.length)return;
    const entries=[...summaries.values()];summaries.clear();
    for(const entry of entries){
      const card=cards.find(card=>card.__summaryItem?.id===entry.item.id)||entry.card;
      const x=Math.round(card.getBoundingClientRect().left);
      const col=Math.max(0,positions.indexOf(x));
      const previous=summaries.get(col);if(previous)previous.panel.remove();
      entry.card=card;entry.panel.style.gridColumn=String(col+1);summaries.set(col,entry);
    }
    const top=Math.max(12,(doc.querySelector('.st-key-global_header')?.getBoundingClientRect().bottom||0)+8);
    comparison.style.top=top+'px';comparison.style.gridTemplateColumns=`repeat(${positions.length},minmax(0,1fr))`;
    for(const entry of summaries.values())entry.panel.style.maxHeight=Math.max(120,win.innerHeight-top-12)+'px';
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
    title.textContent=item.title+' · 完整 Summary';close.type='button';close.textContent='×';close.setAttribute('aria-label','關閉摘要');close.onclick=closeAllPreviews;header.append(title,close);popup.append(header);
    const table=doc.createElement('table');
    for(const row of item.rows){const tr=doc.createElement('tr');for(const value of row){const td=doc.createElement('td');td.textContent=value;tr.append(td);}table.append(tr);}
    popup.append(table);doc.body.append(popup);
    const r=card.getBoundingClientRect(),p=popup.getBoundingClientRect();
    popup.style.left=Math.max(12,Math.min(win.innerWidth-p.width-12,r.left))+'px';
    popup.style.top=Math.max(12,Math.min(win.innerHeight-p.height-12,r.bottom+8))+'px';
    popup.onpointerenter=()=>win.clearTimeout(hideTimer);popup.onpointerleave=scheduleClose;
    if(freeze)close.focus();
  }
  function bindPreviews(){
    const cards=Array.from(doc.querySelectorAll('.st-key-history_records .stButton>button:not([data-summary-pin])'));
    cards.forEach((card,index)=>{
      const item=history[index];if(!item)return;
      card.__summaryItem=item;
      if(card.dataset.summaryBound)return;
      card.dataset.summaryBound='true';
      card.onpointerenter=()=>{win.clearTimeout(hideTimer);win.clearTimeout(showTimer);showTimer=win.setTimeout(()=>preview(card,card.__summaryItem),400);};
      card.onpointerleave=()=>{win.clearTimeout(showTimer);scheduleClose();};
      card.onfocus=card.onpointerenter;card.onblur=scheduleClose;
      const trigger=doc.createElement('button');trigger.type='button';trigger.className='studio-summary-trigger';trigger.dataset.summaryPin='true';trigger.setAttribute('aria-label','固定顯示完整 Summary');trigger.textContent='摘要';
      trigger.onclick=event=>{event.stopPropagation();preview(card,card.__summaryItem,true);};
      card.parentElement.style.position='relative';card.parentElement.append(trigger);
    });
  }
  function closeSettings(event){
    if(event.key!=='Escape')return;
    const doc=parent.document,panel=doc.querySelector('[data-testid=stPopoverBody]');
    if(panel&&panel.querySelector('.st-key-history_limit_draft')&&parent.getComputedStyle(panel).opacity==='1'){
      const button=doc.querySelector('.st-key-source_settings button');
      if(button){event.preventDefault();event.stopPropagation();button.click();button.focus();}
    }
  }
  function bind(){
    const doc=parent.document,header=doc.querySelector('.st-key-global_header');
    if(popup&&activeCard&&!doc.contains(activeCard))closePreview();
    bindPreviews();updateStatus();
    const running=doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running';
    if(locked){if(running)sawRunning=true;else if(sawRunning)unlock();}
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
      if(event.data.type==='backtester:action')requestAction(event.data.action);
      if(event.data.type==='backtester:flushed'&&pending?.request===event.data.request){pending.waiting.delete(event.source);commit();}
      if(event.data.type==='backtester:dirty')updateStatus();
      return;
    }
  }
  parent.addEventListener('message',editorMessage);
  window.addEventListener('message',event=>{
    if(event.source!==parent||event.data.type!=='streamlit:render')return;
    history=event.data.args.history||[];savedSources=event.data.args.saved_sources||{};
    if(!installed){installed=true;observer=new MutationObserver(bind);observer.observe(parent.document.body,{childList:true,subtree:true,attributes:true,attributeFilter:['data-test-script-state']});parent.document.addEventListener('keydown',keyboard,true);parent.addEventListener('resize',layoutComparisons);}
    bind();parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:0},'*');
  });
  window.addEventListener('pagehide',()=>{closeAllPreviews();win.clearTimeout(lockTimer);if(observer)observer.disconnect();if(resizeObserver)resizeObserver.disconnect();parent.removeEventListener('message',editorMessage);parent.document.removeEventListener('keydown',keyboard,true);parent.removeEventListener('resize',layoutComparisons);});
  parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');
})();
