/* Keep chart interactions in the browser: no Python reruns or backtest calls. */
(() => {
let cleanup=()=>{},activeKey=null,refreshCurrent=()=>{};
const send=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type,...extra},'*');
function install(key,revision){
  const identity=key+':'+revision;
  if(activeKey===identity){refreshCurrent();return;}
  cleanup();
  activeKey=identity;
  const win=parent,doc=win.document,selector='.st-key-'+key;
  let card=null,plot=null,button=null,toolbar=null,svg=null,backdrop=null,expanded=false;
  let originalStyle=null,originalHeight=null,raf=0,lastPoint=null,windowObserver=null,maximize=null,windowTitle=null,restoredSize=null,resizeGrip=null;
  let view=null,restoring=false,restoreFrame=0;
  let resizeEdges=[],resizeShield=null;
  const ns='http://www.w3.org/2000/svg';
  const axes=()=>plot?Object.keys(plot._fullLayout||{}).filter(name=>/^yaxis\d*$/.test(name)).map(name=>plot._fullLayout[name]).filter(axis=>axis._length>0):[];
  function hide(){if(svg)svg.style.display='none';lastPoint=null;}
  function relayout(event){
    hide();
    if(restoring)return;
    if(Object.keys(event).some(key=>/^xaxis\d*\.autorange$/.test(key)&&event[key]===true)){view=null;return;}
    const changed=Object.keys(event).find(key=>/^xaxis\d*\.range/.test(key));
    if(!changed)return;
    const axis=changed.split('.')[0],range=plot._fullLayout[axis].range;
    view=Array.isArray(event[axis+'.range'])?event[axis+'.range'].slice():[
      event[axis+'.range[0]']??range[0],event[axis+'.range[1]']??range[1]];
    afterplot();
  }
  function afterplot(){
    if(!expanded&&plot&&Math.abs(plot.getBoundingClientRect().width-plot._fullLayout.width)>2)win.Plotly.Plots.resize(plot);
    // Streamlit re-applies its source layout when chart width changes. Restore
    // the user's date window after that resize instead of reverting the zoom.
    if(!view||restoring||restoreFrame||JSON.stringify(view)===JSON.stringify(plot._fullLayout.xaxis.range))return;
    restoreFrame=win.requestAnimationFrame(()=>{
      restoreFrame=0;if(!plot||!doc.contains(plot))return;
      const update={};
      Object.keys(plot._fullLayout).filter(key=>/^xaxis\d*$/.test(key)).forEach(key=>{update[key+'.range']=view.slice();update[key+'.autorange']=false;});
      restoring=true;win.Plotly.relayout(plot,update).finally(()=>{restoring=false;});
    });
  }
  function draw(){
    raf=0;if(!plot||!lastPoint||!svg)return;
    const r=plot.getBoundingClientRect(),x=lastPoint.x-r.left,y=lastPoint.y-r.top;
    const layout=plot._fullLayout,axis=layout?.xaxis,rows=axes();
    if(!axis||x<axis._offset||x>axis._offset+axis._length||!rows.some(a=>y>=a._offset&&y<=a._offset+a._length)){hide();return;}
    svg.style.display='block';svg.setAttribute('width',r.width);svg.setAttribute('height',r.height);
    while(svg.childNodes.length>rows.length)svg.lastChild.remove();
    rows.forEach((a,index)=>{
      let line=svg.childNodes[index];if(!line){line=doc.createElementNS(ns,'line');svg.append(line);}
      line.setAttribute('x1',x);line.setAttribute('x2',x);line.setAttribute('y1',a._offset);line.setAttribute('y2',a._offset+a._length);
      line.setAttribute('stroke','var(--studio-foreground,#203552)');line.setAttribute('stroke-width','1');line.setAttribute('stroke-dasharray','5 4');line.setAttribute('opacity','.7');
    });
  }
  function move(event){lastPoint={x:event.clientX,y:event.clientY};if(!raf)raf=win.requestAnimationFrame(draw);}
  function resize(){
    if(!plot)return;
    hide();
    if(expanded)win.Plotly.relayout(plot,{height:Math.max(260,card.clientHeight-64),autosize:true});
    else win.Plotly.Plots.resize(plot);
  }
  function collapse(){
    if(!expanded)return;expanded=false;
    if(windowObserver)windowObserver.disconnect();windowObserver=null;restoredSize=null;
    if(resizeShield)resizeShield.remove();resizeShield=null;resizeEdges.forEach(handle=>handle.hidden=true);
    if(backdrop)backdrop.remove();backdrop=null;
    if(card){if(originalStyle===null)card.removeAttribute('style');else card.setAttribute('style',originalStyle);card.dataset.chartExpanded='false';}
    if(button){button.textContent='⤢ 放大';button.setAttribute('aria-expanded','false');}
    if(maximize)maximize.hidden=true;if(windowTitle)windowTitle.hidden=true;if(resizeGrip)resizeGrip.hidden=true;if(toolbar)toolbar.style.cursor='default';
    if(plot&&doc.contains(plot))win.Plotly.relayout(plot,{height:originalHeight,autosize:true}).then(()=>win.Plotly.Plots.resize(plot));
    hide();
  }
  function expand(){
    if(expanded){collapse();return;}
    originalStyle=card.getAttribute('style');originalHeight=plot.layout.height||plot._fullLayout.height;
    view=plot._fullLayout.xaxis.range.slice();
    expanded=true;card.dataset.chartExpanded='true';
    backdrop=doc.createElement('div');backdrop.className='studio-chart-backdrop';backdrop.style.cssText='position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:2147483645;';doc.body.append(backdrop);
    card.style.cssText='position:fixed!important;left:12px!important;top:12px!important;width:calc(100vw - 24px)!important;height:calc(100dvh - 24px)!important;min-width:320px;min-height:340px;max-width:calc(100vw - 12px)!important;max-height:calc(100dvh - 12px)!important;resize:none;overflow:hidden!important;z-index:2147483646!important;padding:8px 12px 16px!important;background:var(--studio-surface,#fff)!important;border:1px solid var(--studio-border,#94abc9);border-radius:10px;';
    maximize.hidden=false;windowTitle.hidden=false;resizeGrip.hidden=false;resizeEdges.forEach(handle=>handle.hidden=false);toolbar.style.cursor='move';
    let lastSize='';windowObserver=new win.ResizeObserver(()=>{const size=card.clientWidth+':'+card.clientHeight;if(size!==lastSize){lastSize=size;resize();}});windowObserver.observe(card);
    button.textContent='縮回 · Esc';button.setAttribute('aria-expanded','true');button.focus();resize();
  }
  function detach(){
    collapse();if(plot){plot.removeEventListener('pointermove',move);plot.removeEventListener('pointerleave',hide);plot.removeListener('plotly_relayout',relayout);plot.removeListener('plotly_afterplot',afterplot);}
    if(restoreFrame)win.cancelAnimationFrame(restoreFrame);restoreFrame=0;view=null;
    if(toolbar)toolbar.remove();if(svg)svg.remove();if(resizeGrip)resizeGrip.remove();resizeEdges.forEach(handle=>handle.remove());resizeEdges=[];toolbar=button=svg=resizeGrip=null;
  }
  function startWindowResize(event,edge){
    if(!expanded)return;event.preventDefault();event.stopPropagation();
    const r=card.getBoundingClientRect(),x=event.clientX,y=event.clientY;
    const shield=resizeShield=doc.createElement('div');shield.dataset.chartResizeShield=key;
    shield.style.cssText='position:fixed;inset:0;z-index:2147483647;touch-action:none;cursor:'+(edge==='se'?'nwse-resize':['e','w'].includes(edge)?'ew-resize':'ns-resize');doc.body.append(shield);
    shield.onpointermove=e=>{
      let left=r.left,right=r.right,top=r.top,bottom=r.bottom;
      const minW=Math.min(320,win.innerWidth-12),minH=Math.min(340,win.innerHeight-12),dx=e.clientX-x,dy=e.clientY-y;
      if(edge.includes('e'))right=Math.max(left+minW,Math.min(win.innerWidth-6,r.right+dx));
      if(edge.includes('w'))left=Math.max(6,Math.min(right-minW,r.left+dx));
      if(edge.includes('s'))bottom=Math.max(top+minH,Math.min(win.innerHeight-6,r.bottom+dy));
      if(edge.includes('n'))top=Math.max(6,Math.min(bottom-minH,r.top+dy));
      for(const [prop,value] of Object.entries({left,top,width:right-left,height:bottom-top}))card.style.setProperty(prop,value+'px','important');resize();
    };
    shield.onpointerup=shield.onpointercancel=()=>{shield.remove();if(resizeShield===shield)resizeShield=null;};
  }
  function bind(){
    const nextCard=doc.querySelector(selector),nextPlot=nextCard?.querySelector('.js-plotly-plot');
    if(!nextPlot?._fullLayout||!win.Plotly)return;
    if(plot===nextPlot&&toolbar&&doc.contains(toolbar)){
      if(svg&&!doc.contains(svg))plot.append(svg);
      return;
    }
    detach();card=nextCard;plot=nextPlot;
    toolbar=doc.createElement('div');toolbar.className='studio-chart-toolbar';toolbar.style.cssText='display:flex;align-items:center;gap:8px;justify-content:flex-end;min-height:34px;padding:2px 8px;touch-action:none;';
    windowTitle=doc.createElement('span');windowTitle.textContent='拖曳移動／四邊或右下角調整大小';windowTitle.style.cssText='font:12px system-ui;color:var(--studio-muted);margin-right:auto';windowTitle.hidden=true;toolbar.append(windowTitle);
    maximize=doc.createElement('button');maximize.type='button';maximize.textContent='最大化／還原';maximize.dataset.chartMaximize=key;maximize.hidden=true;
    maximize.onclick=()=>{if(restoredSize){card.style.cssText=restoredSize;restoredSize=null;}else{restoredSize=card.style.cssText;card.style.setProperty('left','6px','important');card.style.setProperty('top','6px','important');card.style.setProperty('width','calc(100vw - 12px)','important');card.style.setProperty('height','calc(100dvh - 12px)','important');}resize();};toolbar.append(maximize);
    toolbar.onpointerdown=event=>{
      if(!expanded||event.target.closest('button'))return;
      const r=card.getBoundingClientRect(),x=event.clientX,y=event.clientY;toolbar.setPointerCapture(event.pointerId);
      toolbar.onpointermove=e=>{card.style.setProperty('left',Math.max(0,Math.min(win.innerWidth-r.width,r.left+e.clientX-x))+'px','important');card.style.setProperty('top',Math.max(0,Math.min(win.innerHeight-42,r.top+e.clientY-y))+'px','important');};
      toolbar.onpointerup=()=>{toolbar.onpointermove=null;};
    };
    button=doc.createElement('button');button.type='button';button.dataset.chartExpand=key;button.textContent='⤢ 放大';button.setAttribute('aria-label','放大圖表，Esc 退出');button.setAttribute('aria-expanded','false');
    button.style.cssText='font:inherit;font-size:13px;padding:4px 12px;cursor:pointer;border:1px solid var(--studio-border,#94abc9);border-radius:6px;color:var(--studio-foreground,#203552);background:var(--studio-surface,#fff);';
    maximize.style.cssText=button.style.cssText;
    resizeGrip=doc.createElement('span');resizeGrip.dataset.windowResize=key;resizeGrip.textContent='◢';resizeGrip.setAttribute('role','separator');resizeGrip.setAttribute('aria-label','調整圖表視窗大小');resizeGrip.hidden=true;
    resizeGrip.style.cssText='position:absolute;right:0;bottom:0;width:18px;height:18px;line-height:18px;text-align:right;font-size:14px;color:var(--studio-muted);cursor:nwse-resize;touch-action:none;z-index:10;user-select:none';
    resizeGrip.onpointerdown=event=>startWindowResize(event,'se');card.append(resizeGrip);
    for(const edge of ['n','e','s','w']){
      const handle=doc.createElement('span');handle.dataset.chartResizeEdge=edge;handle.setAttribute('role','separator');handle.setAttribute('aria-label','調整圖表視窗'+({n:'上',e:'右',s:'下',w:'左'}[edge])+'邊界');handle.hidden=true;
      handle.style.cssText='position:absolute;z-index:20;touch-action:none;'+({n:'top:0;left:8px;right:8px;height:8px;cursor:ns-resize',s:'bottom:0;left:8px;right:18px;height:8px;cursor:ns-resize',e:'right:0;top:8px;bottom:18px;width:8px;cursor:ew-resize',w:'left:0;top:8px;bottom:8px;width:8px;cursor:ew-resize'}[edge]);
      handle.onpointerdown=event=>startWindowResize(event,edge);card.append(handle);resizeEdges.push(handle);
    }
    button.onclick=expand;toolbar.append(button);card.prepend(toolbar);
    svg=doc.createElementNS(ns,'svg');svg.classList.add('studio-chart-crosshair');svg.setAttribute('aria-hidden','true');svg.style.cssText='position:absolute;inset:0;pointer-events:none;z-index:5;display:none;';plot.style.position='relative';plot.append(svg);
    plot.addEventListener('pointermove',move);plot.addEventListener('pointerleave',hide);plot.on('plotly_relayout',relayout);plot.on('plotly_afterplot',afterplot);
  }
  const keydown=event=>{if(event.key==='Escape'&&expanded){event.preventDefault();collapse();}};
  const observer=new MutationObserver(()=>{if(card&&!doc.contains(card))detach();bind();});
  observer.observe(doc.querySelector('[data-testid=stMain]')||doc.body,{childList:true,subtree:true});
  doc.addEventListener('keydown',keydown,true);win.addEventListener('resize',resize);
  cleanup=()=>{observer.disconnect();detach();doc.removeEventListener('keydown',keydown,true);win.removeEventListener('resize',resize);if(raf)win.cancelAnimationFrame(raf);};
  refreshCurrent=bind;
  bind();
}
window.addEventListener('message',event=>{if(event.source===parent&&event.data.type==='streamlit:render'){install(event.data.args.container_key,event.data.args.revision);send('streamlit:setFrameHeight',{height:0});}});
window.addEventListener('pagehide',()=>cleanup());
send('streamlit:componentReady',{apiVersion:1});send('streamlit:setFrameHeight',{height:0});
})();
