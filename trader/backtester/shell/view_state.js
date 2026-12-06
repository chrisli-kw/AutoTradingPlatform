/* Browser-only presentation state; never replay action buttons or submit forms. */
window.createBacktestViewState=()=>{
  const win=parent,doc=win.document,seen=new WeakSet(),panes=new Map();
  let scope='',values={};
  const storage=()=> 'backtester-presentation-v1:'+scope;
  const save=()=>{try{win.localStorage.setItem(storage(),JSON.stringify(values));}catch(_){}};
  const visitedJumps=new WeakSet();
  function setWorkspaceScroll(pane,top){
    panes.get(pane)?.stopRestore();
    pane.scrollTop=Math.max(0,top);
    values['scroll:workspace:1']=pane.scrollTop;save();
  }
  function jump(section){
    const target=doc.querySelector('.st-key-'+section),pane=target?.closest('[data-testid=stColumn]');
    if(!pane)return false;
    const nav=pane.querySelector('.studio-analysis-jumps');
    const top=pane.scrollTop+target.getBoundingClientRect().top-pane.getBoundingClientRect().top;
    setWorkspaceScroll(pane,top-(nav?.getBoundingClientRect().height||0)-8);
    return true;
  }
  function captureCondition(event){
    if(!scope||event.data?.type!=='streamlit:setComponentValue')return;
    const value=event.data.value;
    if(!value?.selection?.rows?.length&&value?.row_action_id!=='features')return;
    const frame=doc.querySelector('.st-key-statistics_right iframe');
    if(frame?.contentWindow!==event.source)return;
    const pane=frame.closest('.st-key-workspace_right')?.closest('[data-testid=stColumn]');
    if(pane){values['scroll:condition-origin']=pane.scrollTop;save();}
  }
  win.addEventListener('message',captureCondition,true);
  function identify(node){
    const container=node.closest('[class*="st-key-"]:not(.st-key-trade_details_card,.st-key-trade_kbar_card)');
    const key=Array.from(container?.classList||[]).find(c=>c.startsWith('st-key-'))||'';
    return key+':'+(node.querySelector('summary')?.textContent.trim()||'');
  }
  function click(event){
    const target=event.target.closest?.('[data-analysis-section]');
    if(target){
      jump(target.dataset.analysisSection);
      if(target.dataset.analysisSection==='parameter_validation_section')
        doc.querySelector('.st-key-open_parameter_validation button')?.click();
      return;
    }
    const summary=event.target.closest?.('details > summary');
    if(!scope||!summary)return;
    const details=summary.parentElement;
    values[identify(details)]=!details.open;save();
  }
  doc.addEventListener('click',click,true);
  function bindPanes(){
    for(const [node,entry] of panes){if(!node.isConnected){entry.cleanup();panes.delete(node);}}
    doc.querySelectorAll('[data-resizable-layout]').forEach(group=>{
      group.querySelectorAll(':scope > [data-testid=stColumn]').forEach((node,index)=>{
        const id='scroll:'+group.dataset.resizableLayout+':'+index;
        const previous=panes.get(node);
        if(previous&&previous.id!==id){previous.cleanup();panes.delete(node);}
        // Ace owns the unified workspace-left scroll position per strategy tab.
        // A second restorer here would overwrite that tab's saved code viewport.
        if(group.dataset.resizableLayout==='workspace'&&index===0)return;
        if(panes.has(node))return;
        let ready=false,interacted=false,timer=0,attempts=0;
        const store=()=>{
          if(!ready||(!interacted&&doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running'))return;
          values[id]=node.scrollTop;save();
        };
        const stopRestore=()=>{interacted=true;ready=true;win.clearTimeout(timer);store();};
        const restore=()=>{
          if(interacted||!node.isConnected)return;
          const target=Number(values[id])||0;
          if(doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running'||(node.scrollHeight-node.clientHeight<target-1&&attempts++<12)){timer=win.setTimeout(restore,150);return;}
          node.scrollTop=target;
          // Allow the editor and Plotly to settle before accepting scroll events.
          timer=win.setTimeout(()=>{ready=true;},200);
        };
        node.addEventListener('scroll',store,{passive:true});
        node.addEventListener('wheel',stopRestore,{passive:true});
        node.addEventListener('pointerdown',stopRestore,{passive:true});
        timer=win.setTimeout(restore,200);
        panes.set(node,{id,stopRestore,cleanup(){win.clearTimeout(timer);node.removeEventListener('scroll',store);node.removeEventListener('wheel',stopRestore);node.removeEventListener('pointerdown',stopRestore);}});
      });
    });
  }
  function bind(context){
    if(context!==scope){scope=context;try{values=JSON.parse(win.localStorage.getItem(storage())||'{}');}catch(_){values={};}}
    if(!scope||doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running')return;
    doc.querySelectorAll(':is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"]) button').forEach(button=>{
      const root=button.closest(':is([class*="st-key-performance_disclosure_"],[class*="st-key-kbar_disclosure_"])');
      const title=root.querySelector('h5')?.textContent;
      if(!title)return;
      const expanded=button.textContent.trim().startsWith('⌃');
      button.setAttribute('aria-expanded',String(expanded));
      button.setAttribute('aria-label',(expanded?'關閉 ':'展開 ')+title);
    });
    doc.querySelectorAll('[data-testid=stExpander] details').forEach(details=>{
      if(seen.has(details))return;
      seen.add(details);const value=values[identify(details)];
      if(typeof value==='boolean')details.open=value;
    });
    bindPanes();
    const requested=doc.querySelector('[data-analysis-jump]');
    if(requested&&!visitedJumps.has(requested)&&jump(requested.dataset.analysisJump))visitedJumps.add(requested);
    const returning=doc.querySelector('[data-analysis-return]');
    const source=returning&&doc.querySelector('.st-key-statistics_right')?.closest('[data-testid=stColumn]');
    if(source&&!visitedJumps.has(returning)){
      const offset=values['scroll:condition-origin'];
      if(Number.isFinite(offset))setWorkspaceScroll(source,offset);
      else jump('statistics_right');
      visitedJumps.add(returning);
    }
  }
  function cleanup(){panes.forEach(entry=>entry.cleanup());panes.clear();doc.removeEventListener('click',click,true);win.removeEventListener('message',captureCondition,true);window.removeEventListener('pagehide',cleanup);}
  window.addEventListener('pagehide',cleanup);
  return {bind,cleanup};
};
