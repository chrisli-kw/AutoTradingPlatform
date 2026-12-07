/* One parent scrollbar drives Ace's virtual viewport and the workspace below it. */
window.createBacktestUnifiedScroll = ({editor, floating, expand, scaleStyle, canReveal}) => {
  const frame=window.frameElement,win=parent,doc=parent.document;
  let host=null,panel=null,hostStyle=null,frameStyle=null,observer=null,proxy=null;
  let scheduled=0,updating=false,preferred=500,travel=0,start=0,active=false,resumeOffset=null;
  let anchor=null;
  const releaseAnchor=()=>{anchor=null;};
  const visible=()=>!!frame?.isConnected&&frame.getBoundingClientRect().width>0&&frame.getBoundingClientRect().height>0;
  const assign=(element,key,value)=>{if(element.style[key]!==value)element.style[key]=value;};
  const hideProxy=hidden=>{if(proxy){proxy.hidden=hidden;assign(proxy,'display',hidden?'none':'flex');}};
  function viewport(){
    const r=panel.getBoundingClientRect(),header=doc.querySelector('.st-key-global_header')?.getBoundingClientRect();
    const inset=Math.max(0,(header?.bottom||0)-r.top);
    return {top:r.top+inset,bottom:r.bottom,inset};
  }
  function placeExpand(){
    if(!proxy)return;
    if(!active||!visible()||floating()){hideProxy(true);return;}
    const r=frame.getBoundingClientRect(),v=viewport(),button=document.getElementById('expand').getBoundingClientRect();
    const top=Math.max(r.top,v.top),bottom=Math.min(r.bottom,v.bottom);
    hideProxy(bottom-top<60);
    if(!proxy.hidden){
      assign(proxy,'left',(r.left+button.left)+'px');
      assign(proxy,'top',Math.max(top+8,Math.min(r.top+button.top,bottom-button.height-8))+'px');
      assign(proxy,'width',button.width+'px');assign(proxy,'height',button.height+'px');
    }
  }
  function sync(){
    if(!active||!visible()||floating()){hideProxy(true);return;}
    if(anchor&&Date.now()>anchor.until)anchor=null;
    // Scrolling to the toolbar or diagnostics is an intentional exit from code.
    if(anchor&&(panel.scrollTop>start+travel+2||panel.scrollTop<start-2))anchor=null;
    const desired=Math.max(0,Math.min(travel,anchor?anchor.offset:panel.scrollTop-start));
    updating=true;
    try{if(anchor)panel.scrollTop=start+desired;if(Math.abs(editor.session.getScrollTop()-desired)>.5)editor.session.setScrollTop(desired);}
    finally{updating=false;}
    placeExpand();
  }
  function reveal(){
    if(!active||updating||!visible()||floating()||!canReveal())return;
    releaseAnchor();
    const offset=Math.max(0,Math.min(travel,editor.session.getScrollTop()));
    if(offset>.5||panel.scrollTop>=start-.5)panel.scrollTop=start+offset;
    placeExpand();
  }
  function restore(offset){
    if(!active||floating())return;
    anchor={offset:Math.max(0,Number(offset)||0),until:Date.now()+700};
    panel.scrollTop=start+Math.min(travel,anchor.offset);sync();
  }
  function suspend(){active=false;document.body.classList.remove('unified-scroll');hideProxy(true);}
  function detach(){
    const attached=!!host;suspend();panel?.removeEventListener('scroll',sync);observer?.disconnect();observer=null;
    proxy?.remove();proxy=null;
    if(host){if(hostStyle===null)host.removeAttribute('style');else host.setAttribute('style',hostStyle);}
    if(attached&&frame&&!floating()){if(frameStyle===null)frame.removeAttribute('style');else frame.setAttribute('style',frameStyle);}
    host=panel=null;travel=0;
  }
  function attach(){
    if(!frame||!visible()||floating())return false;
    const left=frame.closest('.st-key-workspace_left')?.closest('[data-testid="stColumn"]');
    if(!left)return false;
    const nextPanel=win.getComputedStyle(left).overflowY==='auto'?left:doc.querySelector('[data-testid="stMain"]');
    if(!nextPanel)return false;
    if(host===frame.parentElement&&panel===nextPanel)return true;
    if(host)resumeOffset=editor.session.getScrollTop();
    detach();host=frame.parentElement;panel=nextPanel;
    hostStyle=host.getAttribute('style');frameStyle=frame.getAttribute('style');
    panel.addEventListener('scroll',sync,{passive:true});
    observer=new win.ResizeObserver(queue);observer.observe(panel);
    proxy=doc.createElement('button');proxy.type='button';proxy.dataset.inlineEditorExpand='true';
    proxy.textContent='⤢';proxy.title='放大編輯區，Esc 退出';proxy.setAttribute('aria-label',proxy.title);
    proxy.hidden=true;proxy.style.cssText=scaleStyle('position:fixed;z-index:90;display:none;align-items:center;justify-content:center;padding:1px;font:18px/1 system-ui;border:1px solid var(--studio-border);border-radius:var(--studio-button-radius,5px);background:var(--studio-soft);color:var(--studio-foreground);cursor:pointer;');
    proxy.onclick=expand;doc.body.append(proxy);
    return true;
  }
  function layout(height){
    preferred=height;
    if(floating()||!visible()){suspend();return height;}
    if(!attach()){suspend();return height;}
    const oldTravel=travel,oldStart=start,oldOffset=panel.scrollTop-start,aceTop=editor.session.getScrollTop();
    active=true;document.body.classList.add('unified-scroll');
    const v=viewport(),actual=Math.max(280,Math.min(height,v.bottom-v.top-8));
    updating=true;
    try{
      assign(document.getElementById('shell'),'height',actual+'px');
      assign(frame,'height',actual+'px');assign(frame,'display','block');
      assign(frame,'position','sticky');assign(frame,'top',v.inset+'px');
      assign(host,'overflowAnchor','none');
      editor.resize(true);
      const size=editor.renderer.$size,margin=editor.renderer.scrollMargin;
      const content=editor.session.getScreenLength()*(editor.renderer.lineHeight||20)+(margin?.top||0)+(margin?.bottom||0);
      travel=Math.max(0,content-(size.scrollerHeight||actual));
      assign(host,'height',Math.ceil(actual+travel)+'px');
      const r=host.getBoundingClientRect();start=panel.scrollTop+r.top-v.top;
      if(resumeOffset!==null){panel.scrollTop=start+Math.max(0,Math.min(travel,resumeOffset));resumeOffset=null;}
      else if(oldTravel&&oldOffset>=-.5&&oldOffset<=oldTravel+.5&&(Math.abs(oldTravel-travel)>.5||Math.abs(oldStart-start)>.5))
        panel.scrollTop=start+Math.max(0,Math.min(travel,aceTop));
    }finally{updating=false;}
    sync();return actual;
  }
  function queue(){
    if(scheduled)return;
    scheduled=win.requestAnimationFrame(()=>{scheduled=0;layout(preferred);});
  }
  function wheel(event){
    if(!active||floating()||event.ctrlKey||event.shiftKey||Math.abs(event.deltaX)>Math.abs(event.deltaY)||!event.deltaY)return;
    releaseAnchor();
    event.preventDefault();event.stopImmediatePropagation();
    const unit=event.deltaMode===1?(editor.renderer.lineHeight||20):event.deltaMode===2?panel.clientHeight:1;
    panel.scrollTop+=event.deltaY*unit;sync();
  }
  document.addEventListener('wheel',wheel,{capture:true,passive:false});
  document.addEventListener('pointerdown',releaseAnchor,true);
  document.addEventListener('keydown',releaseAnchor,true);
  win.document.addEventListener('pointerdown',releaseAnchor,true);
  win.document.addEventListener('wheel',releaseAnchor,true);
  editor.session.on('change',queue);editor.session.on('changeFold',queue);
  editor.session.on('changeScrollTop',reveal);
  win.addEventListener('resize',queue);
  return {layout,reveal,restore,refresh:queue,suspend,detach,cleanup(){
    if(scheduled)win.cancelAnimationFrame(scheduled);scheduled=0;
    document.removeEventListener('wheel',wheel,true);win.removeEventListener('resize',queue);
    document.removeEventListener('pointerdown',releaseAnchor,true);document.removeEventListener('keydown',releaseAnchor,true);
    win.document.removeEventListener('pointerdown',releaseAnchor,true);win.document.removeEventListener('wheel',releaseAnchor,true);
    editor.session.off('change',queue);editor.session.off('changeFold',queue);editor.session.off('changeScrollTop',reveal);
    detach();
  }};
};
