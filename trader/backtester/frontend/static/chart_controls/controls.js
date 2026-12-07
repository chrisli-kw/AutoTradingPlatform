/* Keep chart interactions in the browser: no Python reruns or backtest calls. */
(() => {
  // Scale static chrome only; measured drag/resize coordinates stay in CSS pixels.
  const scaleStyle=css=>{const scale=Number(parent.getComputedStyle(parent.document.documentElement).getPropertyValue('--studio-ui-scale'))||1;return css.replace(/(-?\d*\.?\d+)px\b/g,(_,value)=>(Number(value)*scale)+'px');};

let cleanup=()=>{},activeKey=null,refreshCurrent=()=>{};
const send=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type,...extra},'*');
function install(key,revision,syncGroup,reorderKeys=[],workspace='',allowExpand=true,pairedHover=false){
  const host=window.frameElement,hostCard=host?.closest('.st-key-'+key);
  if(!host?.isConnected||!hostCard||hostCard.getBoundingClientRect().width===0){cleanup();activeKey=null;return;}
  const identity=key+':'+revision+':'+syncGroup+':'+reorderKeys.join(',')+':'+allowExpand+':'+pairedHover;
  if(activeKey===identity){refreshCurrent();return;}
  cleanup();
  activeKey=identity;
  const win=parent,doc=win.document,selector='.st-key-'+key;
  const owners=win.__backtestChartControllers ||= new Map();
  owners.get(key)?.stop();
  // Old component frames can outlive React reorders. Retire their observers,
  // not just their buttons, before giving this frame ownership of the chart.
  let retired=false;
  const owner={frame:window.frameElement,stop:()=>stop()};
  const groups=win.__backtestLinkedChartGroups ||= new Map();
  const groupKey=syncGroup?syncGroup+':'+revision:null;
  let peers=null,peerEntry=null;
  function group(){if(!groupKey)return null;if(!groups.has(groupKey))groups.set(groupKey,new Map());return groups.get(groupKey);}
  function broadcast(method,value){if(peers)for(const [other,entry] of peers){if(other!==key&&doc.contains(entry.plot))entry[method](value);}}
  let card=null,plot=null,button=null,toolbar=null,svg=null,backdrop=null,expanded=false,expandZone=null,gripZone=null;
  let dragState=null,dragLine=null,dragShield=null,dragFrame=0;
  let originalStyle=null,originalHeight=null,raf=0,lastPoint=null,windowObserver=null,maximize=null,windowTitle=null,restoredSize=null,resizeGrip=null;
  let view=null,restoring=false,restoreFrame=0;
  const viewKey='backtester-chart-view-v1:'+workspace+':'+key+':'+revision;
  try{const saved=JSON.parse(win.localStorage.getItem(viewKey)||'null');if(Array.isArray(saved)&&saved.length===2)view=saved;}catch(_){}
  const saveView=()=>{try{win.localStorage.setItem(viewKey,JSON.stringify(view));}catch(_){}};
  let fitFrame=0,fitting=false,expandedPaths=[];
  let lastResizeSize='';
  let resizeEdges=[],resizeShield=null;
  const ns='http://www.w3.org/2000/svg';
  let stopPair=()=>{};
  function bindPair(container){
    if(!pairedHover)return;
    let highlight=null;
    const clear=()=>{
      if(!highlight)return;
      const {rails, target}=highlight;
      highlight=null;
      rails.forEach(rail=>rail.remove());
      if(target._fullLayout&&target.isConnected)win.Plotly.Fx.unhover(target);
    };
    const movePair=event=>{
      const source=event.target.closest('.js-plotly-plot');
      if(!source?._fullLayout){clear();return;}
      const bounds=source.getBoundingClientRect(), {xaxis,yaxis}=source._fullLayout;
      const x=event.clientX-bounds.left-xaxis._offset,y=event.clientY-bounds.top-yaxis._offset;
      if(x<0||x>xaxis._length||y<0||y>yaxis._length){clear();return;}
      const lot=source._fullData[0].x[Math.round(xaxis.p2l(x))];
      if(lot==null){clear();return;}
      if(highlight?.source===source&&highlight.lot===lot&&highlight.rails.every(rail=>rail.isConnected))return;
      clear();
      const target=Array.from(container.querySelectorAll('.js-plotly-plot')).find(item=>item!==source&&item._fullLayout);
      if(!target)return;
      const rails=[source,target].flatMap(item=>{
        const {xaxis,yaxis}=item._fullLayout,offset=xaxis.d2p(lot);
        if(!Number.isFinite(offset)||offset<0||offset>xaxis._length)return [];
        const rail=doc.createElement('div');rail.className='studio-linked-lot';rail.setAttribute('aria-hidden','true');
        rail.style.cssText='position:absolute;width:0;border-left:2px dashed var(--studio-accent);pointer-events:none;z-index:4';
        rail.style.left=(offset+xaxis._offset)+'px';
        rail.style.top=yaxis._offset+'px';rail.style.height=yaxis._length+'px';
        item.append(rail);
        return [rail];
      });
      highlight={source,target,lot,rails};
      const points=target._fullData.flatMap((trace,curveNumber)=>{
        const pointNumber=Array.prototype.indexOf.call(trace.x||[],lot);
        return pointNumber>=0&&trace.visible===true?[{curveNumber,pointNumber}]:[];
      });
      if(points.length)win.Plotly.Fx.hover(target,points);
    };
    container.addEventListener('pointermove',movePair,true);
    container.addEventListener('pointerleave',clear);
    stopPair=()=>{clear();container.removeEventListener('pointermove',movePair,true);container.removeEventListener('pointerleave',clear);};
  }
  const axes=()=>plot?Array.from(new Map(Object.keys(plot._fullLayout||{}).filter(name=>/^yaxis\d*$/.test(name)).map(name=>plot._fullLayout[name]).filter(axis=>axis._length>0).map(axis=>[axis._offset+':'+axis._length,axis])).values()):[];
  function hide(propagate=true){if(svg)svg.style.display='none';lastPoint=null;if(propagate)broadcast('clear');}
  function relayout(event){
    if(restoring)return;
    if(Object.keys(event).some(key=>/^xaxis\d*\.autorange$/.test(key)&&event[key]===true)){hide();view=null;saveView();broadcast('range',null);return;}
    const changed=Object.keys(event).find(key=>/^xaxis\d*\.range/.test(key));
    if(!changed)return;
    hide();
    const axis=changed.split('.')[0],range=plot._fullLayout[axis].range;
    view=Array.isArray(event[axis+'.range'])?event[axis+'.range'].slice():[
      event[axis+'.range[0]']??range[0],event[axis+'.range[1]']??range[1]];
    broadcast('range',view);
    saveView();
    afterplot();
  }
  function afterplot(){
    placeExpandIcon();
    if(expanded)queueFit();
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
    paint(x);
    broadcast('cursor',axis.p2d(x-axis._offset));
  }
  function paint(x){
    if(!plot||!svg)return;
    const r=plot.getBoundingClientRect(),rows=axes();
    svg.style.display='block';svg.setAttribute('width',r.width);svg.setAttribute('height',r.height);
    while(svg.childNodes.length>rows.length)svg.lastChild.remove();
    rows.forEach((a,index)=>{
      let line=svg.childNodes[index];if(!line){line=doc.createElementNS(ns,'line');svg.append(line);}
      line.setAttribute('x1',x);line.setAttribute('x2',x);line.setAttribute('y1',a._offset);line.setAttribute('y2',a._offset+a._length);
      line.setAttribute('stroke','var(--studio-foreground,#203552)');line.setAttribute('stroke-width','1');line.setAttribute('stroke-dasharray','5 4');line.setAttribute('opacity','.7');
    });
  }
  function move(event){lastPoint={x:event.clientX,y:event.clientY};if(!raf)raf=win.requestAnimationFrame(draw);}
  function placeExpandIcon(){
    if(expanded||!card||!plot)return;
    const border=(plot.closest('.stPlotlyChart')||plot).getBoundingClientRect();
    if(gripZone){
      gripZone.style.top=(border.top-card.getBoundingClientRect().top)+'px';
      gripZone.style.height=border.height+'px';gripZone.style.bottom='auto';
    }
    if(!expandZone)return;
    // Anchor below the actual chart border, independent of Streamlit's footer spacing.
    expandZone.style.top=Math.round(border.bottom-card.getBoundingClientRect().top+20)+'px';
    expandZone.style.bottom='auto';
  }
  function queueFit(){
    if(!expanded||fitFrame||fitting)return;
    fitFrame=win.requestAnimationFrame(()=>{
      fitFrame=0;if(!expanded||!plot||!doc.contains(plot))return;
      const bounds=card.getBoundingClientRect(),box=plot.getBoundingClientRect(),style=win.getComputedStyle(card);
      const height=Math.max(120,Math.floor(bounds.bottom-box.top-parseFloat(style.paddingBottom)-parseFloat(style.borderBottomWidth)));
      card.style.setProperty('--studio-expanded-plot-height',height+'px');
      const width=Math.floor(plot.getBoundingClientRect().width);
      if(Math.abs(plot._fullLayout.height-height)<1&&Math.abs(plot._fullLayout.width-width)<1)return;
      fitting=true;win.Plotly.relayout(plot,{height,width,autosize:true}).finally(()=>{fitting=false;});
    });
  }
  function resize(){
    if(!plot)return;
    const bounds=plot.getBoundingClientRect(),size=Math.round(bounds.width)+':'+Math.round(bounds.height)+':'+(expanded?card.clientWidth+':'+card.clientHeight:'normal');
    if(size===lastResizeSize){if(expanded)queueFit();return;}
    lastResizeSize=size;
    hide();
    if(expanded)queueFit();
    else win.Plotly.Plots.resize(plot);
  }
  function collapse(){
    if(!expanded)return;expanded=false;
    if(fitFrame)win.cancelAnimationFrame(fitFrame);fitFrame=0;
    expandedPaths.forEach(node=>node.classList.remove('studio-chart-expanded-path'));expandedPaths=[];
    if(windowObserver)windowObserver.disconnect();windowObserver=null;restoredSize=null;
    if(resizeShield)resizeShield.remove();resizeShield=null;resizeEdges.forEach(handle=>handle.hidden=true);
    if(backdrop)backdrop.remove();backdrop=null;
    if(card){if(originalStyle===null)card.removeAttribute('style');else card.setAttribute('style',originalStyle);card.dataset.chartExpanded='false';}
    if(button){button.textContent='⤢';button.setAttribute('aria-label','放大圖表，Esc 退出');button.setAttribute('aria-expanded','false');expandZone?.append(button);}
    if(maximize)maximize.hidden=true;if(windowTitle)windowTitle.hidden=true;if(resizeGrip)resizeGrip.hidden=true;if(toolbar)toolbar.style.cursor='default';
    if(plot&&doc.contains(plot))win.Plotly.relayout(plot,{height:originalHeight,autosize:true}).then(()=>win.Plotly.Plots.resize(plot));
    hide();
  }
  function expand(){
    if(expanded){collapse();return;}
    originalStyle=card.getAttribute('style');originalHeight=plot.layout.height||plot._fullLayout.height;
    view=plot._fullLayout.xaxis.range.slice();
    expanded=true;card.dataset.chartExpanded='true';
    backdrop=doc.createElement('div');backdrop.className='studio-chart-backdrop';backdrop.style.cssText=scaleStyle('position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:2147483645;');doc.body.append(backdrop);
    card.style.cssText=scaleStyle('position:fixed!important;left:12px!important;top:12px!important;width:calc(100vw - 24px)!important;height:calc(100dvh - 24px)!important;min-width:320px;min-height:340px;max-width:calc(100vw - 12px)!important;max-height:calc(100dvh - 12px)!important;resize:none;overflow:hidden!important;z-index:2147483646!important;padding:8px 12px 16px!important;background:var(--studio-surface,#fff)!important;border:1px solid var(--studio-border,#94abc9);border-radius:10px;');
    for(let node=plot;node&&node!==card;node=node.parentElement){node.classList.add('studio-chart-expanded-path');expandedPaths.push(node);}
    maximize.hidden=false;windowTitle.hidden=false;resizeGrip.hidden=false;resizeEdges.forEach(handle=>handle.hidden=false);toolbar.style.cursor='move';
    let lastSize='';windowObserver=new win.ResizeObserver(()=>{const size=card.clientWidth+':'+card.clientHeight;if(size!==lastSize){lastSize=size;resize();}});windowObserver.observe(card);
    toolbar.append(button);button.textContent='×';button.setAttribute('aria-label','關閉圖表，Esc 退出');button.setAttribute('aria-expanded','true');button.focus();resize();
  }
  function detach(){
    lastResizeSize='';
    stopPair();stopPair=()=>{};
    finishDrag(false);
    if(peers){if(peers.get(key)===peerEntry)peers.delete(key);if(!peers.size&&groups.get(groupKey)===peers)groups.delete(groupKey);peers=null;peerEntry=null;}
    collapse();if(plot){plot.removeEventListener('pointermove',move);plot.removeEventListener('pointerleave',hide);plot.removeListener?.('plotly_relayout',relayout);plot.removeListener?.('plotly_afterplot',afterplot);}
    if(restoreFrame)win.cancelAnimationFrame(restoreFrame);restoreFrame=0;view=null;
    if(toolbar)toolbar.remove();if(expandZone)expandZone.remove();if(gripZone)gripZone.remove();if(svg)svg.remove();if(resizeGrip)resizeGrip.remove();resizeEdges.forEach(handle=>handle.remove());resizeEdges=[];toolbar=button=svg=resizeGrip=expandZone=gripZone=null;
  }
  function emitMove(target,before){
    if(target===key||!reorderKeys.includes(target)||retired)return;
    send('streamlit:setComponentValue',{value:{action:'reorder',id:Date.now()+':'+Math.random(),source:key,target,before}});
  }
  function updateDrag(){
    if(!dragState||!dragState.moved)return;
    const candidates=reorderKeys.map(id=>({id,node:doc.querySelector('.st-key-'+id)})).filter(item=>item.node&&item.id!==key&&item.node.getBoundingClientRect().width>0);
    const target=candidates.reduce((best,item)=>{
      const rect=item.node.getBoundingClientRect(),distance=Math.abs(dragState.y-(rect.top+rect.bottom)/2);
      return !best||distance<best.distance?{...item,rect,distance}:best;
    },null);
    if(!target)return;
    dragState.target=target.id;dragState.before=dragState.y<(target.rect.top+target.rect.bottom)/2;
    dragLine.style.cssText='position:fixed;pointer-events:none;z-index:2147483644;height:3px;background:var(--studio-accent);left:'+target.rect.left+'px;top:'+(dragState.before?target.rect.top:target.rect.bottom)+'px;width:'+target.rect.width+'px';
  }
  function scrollDrag(){
    dragFrame=0;if(!dragState)return;
    const pane=card.closest('[data-testid="stColumn"]');
    if(pane&&dragState.moved){const r=pane.getBoundingClientRect();if(dragState.y<r.top+55)pane.scrollTop-=12;else if(dragState.y>r.bottom-55)pane.scrollTop+=12;updateDrag();}
    dragFrame=win.requestAnimationFrame(scrollDrag);
  }
  function finishDrag(commit){
    if(dragFrame)win.cancelAnimationFrame(dragFrame);dragFrame=0;
    const state=dragState;dragState=null;dragLine?.remove();dragLine=null;dragShield?.remove();dragShield=null;card?.classList.remove('studio-chart-reordering');
    state?.grip?.blur();
    if(commit&&state?.moved&&state.target)emitMove(state.target,state.before);
  }
  function startWindowResize(event,edge){
    if(!expanded)return;event.preventDefault();event.stopPropagation();
    const r=card.getBoundingClientRect(),x=event.clientX,y=event.clientY;
    const shield=resizeShield=doc.createElement('div');shield.dataset.chartResizeShield=key;
    shield.style.cssText=scaleStyle('position:fixed;inset:0;z-index:2147483647;touch-action:none;cursor:')+(edge==='se'?'nwse-resize':['e','w'].includes(edge)?'ew-resize':'ns-resize');doc.body.append(shield);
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
    if(retired||owners.get(key)!==owner)return;
    const nextCard=window.frameElement?.closest(selector),nextPlot=nextCard?.querySelector('.js-plotly-plot');
    if(!nextPlot?._fullLayout||!win.Plotly)return;
    if(plot===nextPlot&&toolbar&&doc.contains(toolbar)){
      placeExpandIcon();
      if(svg&&!doc.contains(svg))plot.append(svg);
      return;
    }
    const savedView=view;detach();view=savedView;card=nextCard;plot=nextPlot;
    bindPair(card);
    card.querySelectorAll('.studio-chart-toolbar,.studio-chart-expand-zone,.studio-chart-grip-zone,[data-chart-resize-edge],[data-window-resize]').forEach(node=>node.remove());
    plot.querySelectorAll('.studio-chart-crosshair').forEach(node=>node.remove());
    card.style.position='relative';card.dataset.chartExpanded='false';
    card.dataset.chartCustomExpand=String(allowExpand);
    card.dataset.chartReorderable=String(reorderKeys.includes(key));
    toolbar=doc.createElement('div');toolbar.className='studio-chart-toolbar';toolbar.style.cssText=scaleStyle('display:flex;align-items:center;gap:8px;justify-content:flex-end;min-height:34px;padding:2px 8px;touch-action:none;');
    windowTitle=doc.createElement('span');windowTitle.textContent='拖曳移動／四邊或右下角調整大小';windowTitle.style.cssText=scaleStyle('font:12px var(--studio-ui-font);color:var(--studio-muted);margin-right:auto');windowTitle.hidden=true;toolbar.append(windowTitle);
    maximize=doc.createElement('button');maximize.type='button';maximize.textContent='最大化／還原';maximize.dataset.chartMaximize=key;maximize.hidden=true;
    maximize.onclick=()=>{if(restoredSize){card.style.cssText=restoredSize;restoredSize=null;}else{restoredSize=card.style.cssText;card.style.setProperty('left','6px','important');card.style.setProperty('top','6px','important');card.style.setProperty('width','calc(100vw - 12px)','important');card.style.setProperty('height','calc(100dvh - 12px)','important');}resize();};toolbar.append(maximize);
    toolbar.onpointerdown=event=>{
      if(!expanded||event.target.closest('button'))return;
      const r=card.getBoundingClientRect(),x=event.clientX,y=event.clientY;toolbar.setPointerCapture(event.pointerId);
      toolbar.onpointermove=e=>{card.style.setProperty('left',Math.max(0,Math.min(win.innerWidth-r.width,r.left+e.clientX-x))+'px','important');card.style.setProperty('top',Math.max(0,Math.min(win.innerHeight-42,r.top+e.clientY-y))+'px','important');};
      toolbar.onpointerup=()=>{toolbar.onpointermove=null;};
    };
    button=doc.createElement('button');button.type='button';button.dataset.chartExpand=key;button.textContent='⤢';button.setAttribute('aria-label','放大圖表，Esc 退出');button.setAttribute('aria-expanded','false');
    button.style.cssText=scaleStyle('font:inherit;font-size:20px;cursor:pointer;border:1px solid var(--studio-border,#94abc9);border-radius:6px;color:var(--studio-foreground,#203552);background:var(--studio-surface,#fff);');
    maximize.style.cssText=scaleStyle('font:inherit;font-size:13px;padding:4px 12px;cursor:pointer;border:1px solid var(--studio-border);border-radius:6px;color:var(--studio-foreground);background:var(--studio-surface)');
    resizeGrip=doc.createElement('span');resizeGrip.dataset.windowResize=key;resizeGrip.textContent='◢';resizeGrip.setAttribute('role','separator');resizeGrip.setAttribute('aria-label','調整圖表視窗大小');resizeGrip.hidden=true;
    resizeGrip.style.cssText=scaleStyle('position:absolute;right:0;bottom:0;width:18px;height:18px;line-height:18px;text-align:right;font-size:14px;color:var(--studio-muted);cursor:nwse-resize;touch-action:none;z-index:10;user-select:none');
    resizeGrip.onpointerdown=event=>startWindowResize(event,'se');card.append(resizeGrip);
    for(const edge of ['n','e','s','w']){
      const handle=doc.createElement('span');handle.dataset.chartResizeEdge=edge;handle.setAttribute('role','separator');handle.setAttribute('aria-label','調整圖表視窗'+({n:'上',e:'右',s:'下',w:'左'}[edge])+'邊界');handle.hidden=true;
      handle.style.cssText=scaleStyle('position:absolute;z-index:20;touch-action:none;')+({n:'top:0;left:8px;right:8px;height:8px;cursor:ns-resize',s:'bottom:0;left:8px;right:18px;height:8px;cursor:ns-resize',e:'right:0;top:8px;bottom:18px;width:8px;cursor:ew-resize',w:'left:0;top:8px;bottom:8px;width:8px;cursor:ew-resize'}[edge]);
      handle.onpointerdown=event=>startWindowResize(event,edge);card.append(handle);resizeEdges.push(handle);
    }
    if(allowExpand){expandZone=doc.createElement('div');expandZone.className='studio-chart-expand-zone';expandZone.append(button);button.onclick=expand;card.append(expandZone);}card.prepend(toolbar);
    if(reorderKeys.includes(key)){
      gripZone=doc.createElement('div');gripZone.className='studio-chart-grip-zone';
      const grip=doc.createElement('button');grip.type='button';grip.dataset.chartReorder=key;grip.setAttribute('aria-label','拖曳調整圖表順序');grip.title='上下拖曳調整順序；也可使用鍵盤上下鍵';
      for(let index=0;index<6;index++)grip.append(doc.createElement('span'));
      grip.onkeydown=event=>{if(['ArrowUp','ArrowDown'].includes(event.key)){event.preventDefault();const direction=event.key==='ArrowUp'?-1:1,target=reorderKeys[reorderKeys.indexOf(key)+direction];if(target)emitMove(target,direction<0);}};
      grip.onpointerdown=event=>{
        if(expanded||event.button!==0)return;event.preventDefault();event.stopPropagation();
        dragState={start:event.clientY,y:event.clientY,moved:false,grip};dragLine=doc.createElement('div');doc.body.append(dragLine);
        dragShield=doc.createElement('div');dragShield.dataset.chartDragShield=key;dragShield.style.cssText='position:fixed;inset:0;z-index:2147483647;cursor:grabbing;touch-action:none;background:transparent';doc.body.append(dragShield);
        dragShield.onpointermove=event=>{if(!dragState)return;dragState.y=event.clientY;dragState.moved ||= Math.abs(event.clientY-dragState.start)>5;if(dragState.moved)card.classList.add('studio-chart-reordering');updateDrag();};
        dragShield.onpointerup=()=>finishDrag(true);dragShield.onpointercancel=()=>finishDrag(false);
        dragFrame=win.requestAnimationFrame(scrollDrag);
      };
      gripZone.append(grip);card.append(gripZone);
    }
    svg=doc.createElementNS(ns,'svg');svg.classList.add('studio-chart-crosshair');svg.setAttribute('aria-hidden','true');svg.style.cssText=scaleStyle('position:absolute;inset:0;pointer-events:none;z-index:5;display:none;');plot.style.position='relative';plot.append(svg);
    peers=group();
    if(peers){peerEntry={plot,clear:()=>hide(false),cursor:value=>{
      const axis=plot?._fullLayout?.xaxis;if(!axis)return;
      const x=axis._offset+axis.d2p(value);
      if(Number.isFinite(x)&&x>=axis._offset&&x<=axis._offset+axis._length)paint(x);else hide(false);
    },range:range=>{
      if(!plot)return;view=range?range.slice():null;saveView();
      const update={};Object.keys(plot._fullLayout).filter(name=>/^xaxis\d*$/.test(name)).forEach(name=>{
        update[name+'.autorange']=!range;if(range)update[name+'.range']=range.slice();
      });
      restoring=true;win.Plotly.relayout(plot,update).finally(()=>{restoring=false;});
    }};peers.set(key,peerEntry);}
    plot.addEventListener('pointermove',move);plot.addEventListener('pointerleave',hide);plot.on('plotly_relayout',relayout);plot.on('plotly_afterplot',afterplot);
    placeExpandIcon();afterplot();
  }
  const keydown=event=>{if(event.key==='Escape'&&dragState){event.preventDefault();finishDrag(false);}else if(event.key==='Escape'&&expanded){event.preventDefault();collapse();}};
  const blur=()=>finishDrag(false);
  const observer=new MutationObserver(()=>{if(card&&!doc.contains(card))detach();bind();});
  observer.observe(doc.querySelector('[data-testid=stMain]')||doc.body,{childList:true,subtree:true});
  doc.addEventListener('keydown',keydown,true);win.addEventListener('resize',resize);win.addEventListener('blur',blur);
  function stop(){if(retired)return;retired=true;observer.disconnect();detach();doc.removeEventListener('keydown',keydown,true);win.removeEventListener('resize',resize);win.removeEventListener('blur',blur);if(raf)win.cancelAnimationFrame(raf);if(owners.get(key)===owner)owners.delete(key);activeKey=null;}
  cleanup=stop;
  refreshCurrent=bind;
  owners.set(key,owner);
  bind();
}
window.addEventListener('message',event=>{if(event.source===parent&&event.data.type==='streamlit:render'){install(event.data.args.container_key,event.data.args.revision,event.data.args.sync_group,event.data.args.reorder_keys,event.data.args.workspace,event.data.args.allow_expand!==false,event.data.args.paired_hover);send('streamlit:setFrameHeight',{height:0});}});
window.addEventListener('pagehide',()=>cleanup());
send('streamlit:componentReady',{apiVersion:1});send('streamlit:setFrameHeight',{height:0});
})();
