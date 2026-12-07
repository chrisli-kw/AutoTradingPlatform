/* Strategy editor window: lifts the existing editor card (tabs, toolbar and form)
   into a large dialog, so editing never remounts the editors or their drafts. */
window.createStrategyWindow=({savedSource,attachWindowResize})=>{
  const win=parent,doc=win.document,root=doc.documentElement;
  const storageKey='backtester-strategy-window-v1';
  let state=null,fitFrame=0,progressObserver=null,progressRoot=null,diffTimer=0;
  const card=()=>doc.querySelector('.st-key-workspace_strategy_card');
  const remembered=()=>{try{return JSON.parse(win.localStorage.getItem(storageKey)||'{}');}catch(_){return {};}};
  const remember=value=>{try{win.localStorage.setItem(storageKey,JSON.stringify({...remembered(),...value}));}catch(_){}};
  const editorFrames=target=>Array.from(target.querySelectorAll('.st-key-strategy_tabs iframe')).filter(frame=>{try{return !!frame.contentWindow.__backtestEditorUI;}catch(_){return false;}});
  const activeFrame=target=>editorFrames(target).find(frame=>frame.getBoundingClientRect().height>0&&frame.offsetParent!==null);
  const el=(tag,className,text)=>{const node=doc.createElement(tag);if(className)node.className=className;if(text!==undefined)node.textContent=text;return node;};

  function build(){
    const frame=el('section','studio-strategy-window');frame.setAttribute('role','dialog');frame.setAttribute('aria-label','策略編輯器');frame.setAttribute('aria-modal','true');
    const header=el('header','studio-strategy-window-header');
    const title=el('strong','studio-strategy-window-title','策略編輯器');
    const metrics=el('div','studio-strategy-window-metrics');metrics.setAttribute('aria-live','polite');
    const actions=el('div','studio-strategy-window-actions');
    const diffToggle=el('button','','差異與佇列');diffToggle.type='button';diffToggle.dataset.strategyWindowSide='true';diffToggle.title='顯示與已儲存版本的差異，以及回測佇列';
    const maximize=el('button','','⤢');maximize.type='button';maximize.title='最大化／還原';maximize.setAttribute('aria-label','最大化或還原策略編輯視窗');
    const close=el('button','','✕');close.type='button';close.title='關閉（Esc）';close.setAttribute('aria-label','關閉策略編輯視窗');close.dataset.strategyWindowClose='true';
    actions.append(diffToggle,maximize,close);header.append(title,actions);
    const strip=el('div','studio-strategy-window-strip');
    const progress=el('div','studio-strategy-window-progress');
    strip.append(metrics,progress);
    const body=el('div','studio-strategy-window-body');
    const slot=el('div','studio-strategy-window-slot');
    const side=el('aside','studio-strategy-window-side');side.setAttribute('aria-label','差異與回測佇列');
    body.append(slot,side);frame.append(header,strip,body);
    const backdrop=el('div','studio-strategy-window-backdrop');
    backdrop.addEventListener('click',()=>close.click());
    close.addEventListener('click',()=>api.close());
    maximize.addEventListener('click',()=>{
      const bounds=remembered().bounds;
      if(frame.dataset.maximized==='true'){delete frame.dataset.maximized;restoreBounds(frame,bounds);}
      else{frame.dataset.maximized='true';['left','top','width','height'].forEach(key=>frame.style.removeProperty(key));}
      queueFit();
    });
    diffToggle.addEventListener('click',()=>{const shown=frame.dataset.side!=='true';frame.dataset.side=String(shown);diffToggle.setAttribute('aria-pressed',String(shown));remember({side:shown});if(shown)renderSide();queueFit();});
    return {frame,backdrop,header,metrics,progress,slot,side,diffToggle};
  }
  function restoreBounds(frame,bounds){
    if(!bounds)return;
    const width=Math.min(bounds.width,win.innerWidth-24),height=Math.min(bounds.height,win.innerHeight-24);
    if(width<320||height<240)return;
    const left=Math.max(12,Math.min(bounds.left,win.innerWidth-width-12)),top=Math.max(12,Math.min(bounds.top,win.innerHeight-height-12));
    Object.entries({left,top,width,height}).forEach(([key,value])=>frame.style.setProperty(key,value+'px','important'));
  }
  function place(){
    if(!state)return;
    const r=state.slot.getBoundingClientRect();
    root.style.setProperty('--sw-left',r.left+'px');root.style.setProperty('--sw-top',r.top+'px');
    root.style.setProperty('--sw-width',r.width+'px');root.style.setProperty('--sw-height',r.height+'px');
  }
  function fit(){
    fitFrame=0;if(!state)return;
    place();
    const target=state.card,frame=activeFrame(target);
    if(!frame)return;
    // Give the active editor every pixel the tabs and toolbar leave free.
    const current=frame.getBoundingClientRect().height,box=target.getBoundingClientRect();
    let bottom=box.top;
    for(const child of target.children){const r=child.getBoundingClientRect();if(r.height>0)bottom=Math.max(bottom,r.bottom);}
    const style=win.getComputedStyle(target),padding=parseFloat(style.paddingBottom)||0;
    const used=bottom-box.top+target.scrollTop+padding,free=target.clientHeight-used;
    const next=Math.max(220,Math.floor(current+free-2));
    if(Math.abs(next-current)>=2||state.editorHeight!==next){
      state.editorHeight=next;
      editorFrames(target).forEach(item=>{try{item.contentWindow.__backtestEditorUI.setWindowHeight(next);}catch(_){}});
      // Streamlit applies the new frame height on its next render; measure again then.
      if((state.fitPasses=(state.fitPasses||0)+1)<6)win.setTimeout(queueFit,80);
    }else state.fitPasses=0;
  }
  function queueFit(){if(!fitFrame)fitFrame=win.requestAnimationFrame(fit);}
  function renderMetrics(){
    if(!state)return;
    const payload=win.__backtestLatestSummary,target=state.metrics;
    target.replaceChildren();
    let label=payload?.label||'';const [timestamp,mode]=label.split(' · ');
    if(timestamp&&Number.isFinite(Date.parse(timestamp)))label=new Date(timestamp).toLocaleString('zh-TW',{timeZone:'Asia/Taipei',hour12:false})+' · '+(mode||'');
    const caption=el('span','studio-strategy-window-caption',label?'最新回測 · '+label:'尚無回測結果');target.append(caption);
    for(const item of payload?.items||[]){
      const cell=el('span','studio-strategy-window-metric');cell.dataset.metric=item.key;
      const name=el('span','studio-strategy-window-metric-label',item.label),value=el('b','',item.value);
      value.style.color=item.record_high?'#d6a66d':item.change>0?'var(--studio-down)':item.change<0?'var(--studio-up)':'var(--studio-foreground)';
      cell.append(name,value);
      const delta=el('span','studio-strategy-window-delta',item.delta||'(—)');
      delta.style.color=item.key==='TotalProfit'&&item.record_high?'#d6a66d':item.delta_change>0?'var(--studio-down)':item.delta_change<0?'var(--studio-up)':'var(--studio-muted)';
      cell.append(delta);target.append(cell);
    }
  }
  function renderProgress(){
    if(!state)return;
    const source=doc.querySelector('.st-key-backtest_progress [data-testid="stProgress"]');
    const text=source?.querySelector('p')?.textContent||'';
    const bar=source?.querySelector('[role="progressbar"]');
    const value=Number(bar?.getAttribute('aria-valuenow')||0);
    const stopSource=doc.querySelector('.st-key-stop_backtest button');
    const key=text+'|'+value+'|'+!!stopSource;
    if(state.progress.__key===key)return;state.progress.__key=key;
    state.progress.replaceChildren();
    if(!text&&!stopSource){state.progress.hidden=true;return;}
    state.progress.hidden=false;
    const label=el('span','studio-strategy-window-progress-label',text||'等待執行');label.title=text;
    const track=el('span','studio-strategy-window-track'),fill=el('span');fill.style.width=Math.max(0,Math.min(100,value))+'%';track.append(fill);
    state.progress.append(label,track);
    if(stopSource){
      const stop=el('button','studio-stop-backtest','■');stop.type='button';stop.title='停止回測';stop.setAttribute('aria-label','停止回測');
      stop.onclick=()=>{const button=doc.querySelector('.st-key-stop_backtest button');if(button&&!button.disabled){stop.disabled=true;button.click();}};
      state.progress.append(stop);
    }
    if(state.frame.dataset.side==='true')renderQueue();
  }
  function observeProgress(){
    const target=doc.querySelector('.st-key-backtest_progress');
    if(target!==progressRoot){
      progressObserver?.disconnect();progressRoot=target;
      if(target){progressObserver=new MutationObserver(renderProgress);progressObserver.observe(target,{subtree:true,childList:true,characterData:true,attributes:true});}
    }
    renderProgress();
  }
  function lineDiff(before,after){
    const a=before.split('\n'),b=after.split('\n');
    let start=0;while(start<a.length&&start<b.length&&a[start]===b[start])start++;
    let endA=a.length-1,endB=b.length-1;while(endA>=start&&endB>=start&&a[endA]===b[endB]){endA--;endB--;}
    const x=a.slice(start,endA+1),y=b.slice(start,endB+1),rows=[];
    if(x.length*y.length>400000){x.forEach(line=>rows.push(['-',line]));y.forEach(line=>rows.push(['+',line]));return {start,rows};}
    const table=Array.from({length:x.length+1},()=>new Uint16Array(y.length+1));
    for(let i=x.length-1;i>=0;i--)for(let j=y.length-1;j>=0;j--)table[i][j]=x[i]===y[j]?table[i+1][j+1]+1:Math.max(table[i+1][j],table[i][j+1]);
    let i=0,j=0;
    while(i<x.length&&j<y.length){
      if(x[i]===y[j]){rows.push([' ',x[i]]);i++;j++;}
      else if(table[i+1][j]>=table[i][j+1])rows.push(['-',x[i++]]);
      else rows.push(['+',y[j++]]);
    }
    while(i<x.length)rows.push(['-',x[i++]]);while(j<y.length)rows.push(['+',y[j++]]);
    return {start,rows};
  }
  function renderQueue(){
    const box=state?.side.querySelector('[data-strategy-queue]');if(!box)return;
    const text=doc.querySelector('.st-key-backtest_progress [data-testid="stProgress"] p')?.textContent||'';
    const queued=(text.match(/回測排隊 · (\d+) 筆/)||[])[1];
    const running=!!doc.querySelector('.st-key-stop_backtest button');
    box.replaceChildren();
    const rows=[];
    if(running)rows.push(['執行中',text.split(' ｜ ')[0]]);
    if(queued)rows.push(['排隊中',queued+' 筆，依序執行']);
    if(!rows.length)rows.push(['閒置','Ctrl+Enter 可連續送出，依序執行']);
    for(const [stateLabel,detail] of rows){const item=el('li');item.append(el('b','',stateLabel),el('span','',detail));box.append(item);}
  }
  function renderSide(){
    if(!state)return;
    const side=state.side;
    const frame=activeFrame(state.card);let name='',current='',saved=null;
    try{name=frame.contentWindow.__backtestEditorUI.label();current=frame.contentWindow.__backtestEditorUI.getValue();}catch(_){}
    saved=name?savedSource(name):null;
    const key=name+'|'+current+'|'+saved;
    if(side.__key===key){renderQueue();return;}
    side.__key=key;side.replaceChildren();
    side.append(el('h4','','與已儲存版本的差異'+(name?' · '+name:'')));
    const diff=el('div','studio-strategy-window-diff');
    if(saved===null||saved===undefined)diff.append(el('p','','找不到已儲存版本。'));
    else if(saved===current)diff.append(el('p','','沒有尚未儲存的變更。'));
    else{
      const {start,rows}=lineDiff(saved,current);let line=start,shown=0;
      for(let index=0;index<rows.length&&shown<400;index++){
        const [kind,text]=rows[index];
        if(kind===' '){const near=rows.slice(Math.max(0,index-2),index+3).some(row=>row[0]!==' ');if(near){const row=el('div','',(line+1)+'  '+text);row.dataset.kind='same';diff.append(row);shown++;}line++;continue;}
        const row=el('div','',(kind==='+'?'+ ':'− ')+text);row.dataset.kind=kind==='+'?'add':'remove';diff.append(row);shown++;
        if(kind==='+')line++;
      }
    }
    side.append(diff,el('h4','','回測佇列'));
    const queue=el('ol','studio-strategy-window-queue');queue.dataset.strategyQueue='true';side.append(queue);renderQueue();
    side.append(el('p','studio-strategy-window-note','Ctrl+Enter 儲存並回測，Ctrl+S 只儲存，Ctrl+E 或 Esc 關閉視窗。草稿在關閉視窗後仍會保留。'));
  }
  function queueSide(){if(!state||state.frame.dataset.side!=='true')return;win.clearTimeout(diffTimer);diffTimer=win.setTimeout(renderSide,250);}
  function open(focus=true){
    const target=card();
    if(!target)return false;
    if(state){if(state.card===target)return true;detach(false);}
    const parts=build(),saved=remembered();
    state={...parts,card:target,resize:null,observer:null,styleObserver:null,previousFocus:doc.activeElement};
    doc.body.append(parts.backdrop,parts.frame);
    if(saved.maximized)parts.frame.dataset.maximized='true';else restoreBounds(parts.frame,saved.bounds);
    if(saved.side){parts.frame.dataset.side='true';parts.diffToggle.setAttribute('aria-pressed','true');}
    target.dataset.strategyWindow='true';
    root.dataset.strategyWindowActive='true';
    state.resize=attachWindowResize(parts.frame,parts.header,'strategy','策略編輯視窗');
    const persist=()=>{if(!state||state.frame.dataset.maximized==='true')return;const r=state.frame.getBoundingClientRect();remember({bounds:{left:r.left,top:r.top,width:r.width,height:r.height}});};
    state.observer=new ResizeObserver(()=>{state&&(state.fitPasses=0);queueFit();});state.observer.observe(parts.frame);state.observer.observe(parts.slot);
    state.styleObserver=new MutationObserver(()=>{queueFit();persist();});state.styleObserver.observe(parts.frame,{attributes:true,attributeFilter:['style','data-maximized','data-side']});
    remember({open:true});
    renderMetrics();observeProgress();if(saved.side)renderSide();
    fit();win.requestAnimationFrame(fit);win.setTimeout(fit,120);
    if(focus)win.setTimeout(()=>{try{activeFrame(target)?.contentWindow.__backtestEditorUI.focus();}catch(_){}},60);
    return true;
  }
  function detach(forget){
    if(!state)return;
    const current=state;state=null;
    win.cancelAnimationFrame(fitFrame);fitFrame=0;win.clearTimeout(diffTimer);
    current.resize?.cleanup();current.observer?.disconnect();current.styleObserver?.disconnect();
    progressObserver?.disconnect();progressObserver=null;progressRoot=null;
    current.frame.remove();current.backdrop.remove();
    delete current.card.dataset.strategyWindow;delete root.dataset.strategyWindowActive;
    ['--sw-left','--sw-top','--sw-width','--sw-height'].forEach(name=>root.style.removeProperty(name));
    editorFrames(current.card).forEach(frame=>{try{frame.contentWindow.__backtestEditorUI.setWindowHeight(null);}catch(_){}});
    if(forget){
      remember({open:false,maximized:current.frame.dataset.maximized==='true'});
      const button=doc.querySelector('[data-strategy-window-open]');
      win.setTimeout(()=>{try{activeFrame(current.card)?.contentWindow.__backtestEditorUI.focus();}catch(_){button?.focus({preventScroll:true});}},30);
    }
  }
  const api={
    isOpen:()=>!!state,
    open:()=>open(true),
    close:()=>detach(true),
    toggle:()=>state?detach(true):open(true),
    summary:renderMetrics,
    sync(){
      // Called after every Streamlit render: restore after a reload, follow remounts.
      const target=card();
      if(state&&(!target||!state.card.isConnected||state.card!==target)){
        const reopen=!!target;detach(false);if(reopen)open(false);return;
      }
      if(!state&&target&&remembered().open)open(false);
      if(state){
        if(!state.card.dataset.strategyWindow)state.card.dataset.strategyWindow='true';
        if(state.editorHeight)editorFrames(state.card).forEach(frame=>{try{frame.contentWindow.__backtestEditorUI.setWindowHeight(state.editorHeight);}catch(_){}});
        observeProgress();queueFit();queueSide();
      }
    },
    dirty:queueSide,
    keydown(event){
      if(!state)return false;
      if(event.key==='Escape'&&!doc.querySelector('[data-testid="stPopoverBody"]')&&!doc.querySelector('.stDialog [role="dialog"]')){
        if(state.resize?.cancel())return true;
        event.preventDefault();event.stopImmediatePropagation();detach(true);return true;
      }
      return false;
    },
    cleanup(){detach(false);}
  };
  win.addEventListener('resize',queueFit);
  return api;
};
