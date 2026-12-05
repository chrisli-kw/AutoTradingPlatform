/* Same-origin layout bridge: preserve existing Streamlit widgets and iframe editors. */
(() => {
  // Initialize before the render message or the strategy/chart widgets arrive.
  const root=parent.document.documentElement;
  for(const id of ['workspace','statistics','trades','research']){
    try{const saved=JSON.parse(parent.localStorage.getItem('backtester-panels-v2:'+id)||'{}');if(Number.isFinite(saved.ratio))root.style.setProperty('--studio-split-'+id,String(saved.ratio));}catch(_){}
  }
  root.dataset.studioSplitsReady='true';
  // Scale static chrome only; measured drag/resize coordinates stay in CSS pixels.
  const scaleStyle=css=>{const scale=Number(parent.getComputedStyle(parent.document.documentElement).getPropertyValue('--studio-ui-scale'))||1;return css.replace(/(-?\d*\.?\d+)px\b/g,(_,value)=>(Number(value)*scale)+'px');};

const send=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type,...extra},'*');
let instance=null;
function install(args){
  const doc=parent.document,win=parent;
  if(instance&&instance.id===args.layout_id){instance.refresh();return;}
  if(instance)instance.cleanup();
  const storeKey='backtester-panels-v2:'+args.layout_id;
  let saved={};try{saved=JSON.parse(win.localStorage.getItem(storeKey)||'{}')}catch(_){}
  if(!saved||typeof saved!=='object')saved={};
  const state={ratio:Number.isFinite(saved.ratio)?saved.ratio:args.ratio};
  let group=null,left=null,right=null,handles=[],drag=null,overlay=null,raf=0,notifying=0,observer=null;
  const gap=24;
  const persist=()=>{try{win.localStorage.setItem(storeKey,JSON.stringify(state))}catch(_){}};
  const notify=()=>{if(notifying)return;notifying=win.requestAnimationFrame(()=>{notifying=0;win.dispatchEvent(new Event('resize'));if(group)group.querySelectorAll('iframe').forEach(frame=>{try{frame.contentWindow.dispatchEvent(new Event('resize'))}catch(_){}})})};
  function baseRect(){const host=group.parentElement,r=host.getBoundingClientRect(),style=win.getComputedStyle(host),paddingLeft=parseFloat(style.paddingLeft)||0,paddingRight=parseFloat(style.paddingRight)||0;return {x:r.x+paddingLeft,width:r.width-paddingLeft-paddingRight};}
  function apply(notifyWidgets=true){
    if(!group||!doc.contains(group))return;
    const base=baseRect();
    [left,right].forEach(column=>{column.style.setProperty('width','100%','important');column.style.setProperty('min-width','0','important');column.style.setProperty('max-width','none','important');column.style.boxSizing='border-box';column.style.paddingInline='12px';column.style.minHeight='0'});
    if(base.width<args.min_left+args.min_right+gap||win.innerWidth<780){
      [left,right].forEach(column=>{column.style.paddingInline='0px';column.style.height='auto';column.style.overflow='visible';column.style.overscrollBehavior='auto';column.style.scrollbarGutter='auto'});
      group.style.setProperty('display','grid','important');group.style.gridTemplateColumns='minmax(0,1fr)';group.style.width='100%';group.style.marginLeft='0px';
      handles.forEach(handle=>handle.hidden=true);group.dataset.splitStacked='true';
      // Use the natural block width again when returning to desktop.
      group.dataset.splitExtra='0';group.dataset.splitLeft='0';return;
    }
    group.dataset.splitStacked='false';
    [left,right].forEach(column=>{column.style.height='calc(100dvh - var(--studio-header-height, 200px) - 24px)';column.style.overflowY='auto';column.style.overflowX='hidden';column.style.overscrollBehaviorY='contain';column.style.scrollbarGutter='stable';column.style.alignSelf='start'});
    const usable=base.width-gap;
    state.ratio=Math.max(args.min_left/usable,Math.min(state.ratio,1-args.min_right/usable));
    root.style.setProperty('--studio-split-'+args.layout_id,String(state.ratio));
    group.style.setProperty('display','grid','important');group.style.gridTemplateColumns=`minmax(0,${state.ratio}fr) minmax(0,${1-state.ratio}fr)`;
    group.style.setProperty('gap',gap+'px','important');group.style.setProperty('position','relative','important');
    group.style.width='100%';group.style.marginLeft='0px';group.dataset.splitExtra='0';group.dataset.splitLeft='0';
    const center=usable*state.ratio+gap/2;
    handles.forEach(handle=>{handle.hidden=false;handle.style.left=(center-6)+'px';handle.setAttribute('aria-valuemin','0');handle.setAttribute('aria-valuemax','100');handle.setAttribute('aria-valuenow',String(Math.round(state.ratio*100)))});
    if(notifyWidgets)notify();
  }
  function finish(){
    if(!drag)return;drag=null;if(overlay)overlay.remove();overlay=null;doc.body.style.removeProperty('user-select');doc.body.style.removeProperty('cursor');persist();notify();
  }
  function move(event){
    if(!drag)return;event.preventDefault();const dx=event.clientX-drag.x;
    state.ratio=(drag.leftWidth+dx)/(drag.width-gap);
    if(!raf)raf=win.requestAnimationFrame(()=>{raf=0;apply()});
  }
  function start(event){
    if(event.button!==0)return;event.preventDefault();finish();
    drag={x:event.clientX,width:group.getBoundingClientRect().width,leftWidth:left.getBoundingClientRect().width};
    overlay=doc.createElement('div');overlay.className='studio-drag-overlay';overlay.style.cssText=scaleStyle('position:fixed;inset:0;z-index:2147483646;cursor:col-resize;background:transparent;');doc.body.append(overlay);
    doc.body.style.userSelect='none';doc.body.style.cursor='col-resize';
  }
  function reset(){state.ratio=args.ratio;persist();apply();}
  function bind(){
    const a=doc.querySelector('.st-key-'+args.left_key),b=doc.querySelector('.st-key-'+args.right_key);
    if(!a||!b)return;
    const nextLeft=a.closest('[data-testid="stColumn"]')||a.closest('[data-testid="column"]');
    const nextRight=b.closest('[data-testid="stColumn"]')||b.closest('[data-testid="column"]');
    if(!nextLeft||!nextRight||nextLeft.parentElement!==nextRight.parentElement)return;
    if(group===nextLeft.parentElement&&handles.every(handle=>doc.contains(handle))){apply(false);return;}
    handles.forEach(handle=>handle.remove());left=nextLeft;right=nextRight;group=left.parentElement;group.dataset.resizableLayout=args.layout_id;
    handles=['center'].map(kind=>{
      const handle=doc.createElement('div');handle.className='studio-panel-resizer';handle.dataset.resizeKind=kind;handle.dataset.layout=args.layout_id;
      handle.setAttribute('role','separator');handle.setAttribute('aria-orientation','vertical');handle.setAttribute('aria-label','中間分隔線（可拖曳或使用方向鍵，雙擊重設）');handle.tabIndex=0;
      handle.style.cssText=scaleStyle('position:absolute;top:0;bottom:0;width:12px;z-index:40;cursor:col-resize;touch-action:none;');
      const line=doc.createElement('span');line.style.cssText=scaleStyle('display:block;position:absolute;top:0;bottom:0;left:5px;width:2px;background:var(--studio-border,#94abc9);border-radius:3px;');handle.append(line);
      handle.onpointerdown=start;handle.ondblclick=reset;handle.onkeydown=event=>{if(event.key==='Home'){event.preventDefault();reset();return}if(!['ArrowLeft','ArrowRight'].includes(event.key))return;event.preventDefault();const dx=event.key==='ArrowRight'?12:-12;
        state.ratio+=dx/(group.getBoundingClientRect().width-gap);apply();persist()};group.append(handle);return handle;
    });
    apply();
  }
  const refresh=()=>{if(!raf)raf=win.requestAnimationFrame(()=>{raf=0;bind()})};
  observer=new MutationObserver(mutations=>{
    if(mutations.some(({target})=>!target.closest?.('.st-key-backtest_progress')))refresh();
  });
  observer.observe(doc.querySelector('[data-testid="stMain"]')||doc.body,{childList:true,subtree:true});
  doc.addEventListener('pointermove',move,{capture:true,passive:false});doc.addEventListener('pointerup',finish,true);doc.addEventListener('pointercancel',finish,true);win.addEventListener('resize',refresh);
  instance={id:args.layout_id,refresh,cleanup(){finish();observer.disconnect();handles.forEach(handle=>handle.remove());doc.removeEventListener('pointermove',move,true);doc.removeEventListener('pointerup',finish,true);doc.removeEventListener('pointercancel',finish,true);win.removeEventListener('resize',refresh);if(raf)win.cancelAnimationFrame(raf);if(notifying)win.cancelAnimationFrame(notifying);}};
  bind();
}
window.addEventListener('message',event=>{if(event.source===parent&&event.data.type==='streamlit:render'){try{install(event.data.args)}catch(error){console.error('Panel resize unavailable',error)}send('streamlit:setFrameHeight',{height:0})}});
window.addEventListener('pagehide',()=>{if(instance)instance.cleanup()});
send('streamlit:componentReady',{apiVersion:1});send('streamlit:setFrameHeight',{height:0});
})();
