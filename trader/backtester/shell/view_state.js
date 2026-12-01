/* Browser-only presentation state; never replay action buttons or submit forms. */
window.createBacktestViewState=()=>{
  const win=parent,doc=win.document,seen=new WeakSet(),panes=new Map();
  let scope='',values={};
  const storage=()=> 'backtester-presentation-v1:'+scope;
  const save=()=>{try{win.localStorage.setItem(storage(),JSON.stringify(values));}catch(_){}};
  function identify(node){
    const container=node.closest('[class*="st-key-"]');
    const key=Array.from(container?.classList||[]).find(c=>c.startsWith('st-key-'))||'';
    return key+':'+(node.querySelector('summary')?.textContent.trim()||'');
  }
  function click(event){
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
        // Ace owns the unified workspace-left scroll position per strategy tab.
        // A second restorer here would overwrite that tab's saved code viewport.
        if(group.dataset.resizableLayout==='workspace'&&index===0)return;
        if(panes.has(node))return;
        const id='scroll:'+group.dataset.resizableLayout+':'+index;
        let ready=false,interacted=false,timer=0,attempts=0;
        const store=()=>{if(!ready)return;values[id]=node.scrollTop;save();};
        const stopRestore=()=>{interacted=true;ready=true;store();};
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
        panes.set(node,{cleanup(){win.clearTimeout(timer);node.removeEventListener('scroll',store);node.removeEventListener('wheel',stopRestore);node.removeEventListener('pointerdown',stopRestore);}});
      });
    });
  }
  function bind(context){
    if(context!==scope){scope=context;try{values=JSON.parse(win.localStorage.getItem(storage())||'{}');}catch(_){values={};}}
    if(!scope||doc.querySelector('.stApp')?.getAttribute('data-test-script-state')==='running')return;
    doc.querySelectorAll('[data-testid=stExpander] details').forEach(details=>{
      if(seen.has(details))return;
      seen.add(details);const value=values[identify(details)];
      if(typeof value==='boolean')details.open=value;
    });
    bindPanes();
  }
  function cleanup(){panes.forEach(entry=>entry.cleanup());panes.clear();doc.removeEventListener('click',click,true);window.removeEventListener('pagehide',cleanup);}
  window.addEventListener('pagehide',cleanup);
  return {bind,cleanup};
};
