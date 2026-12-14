// ② 策略編輯 & 測試的其餘功能 (與舊版回測平台相同)：
//   績效圖表的「日夜盤統計與成本情境」「每日持倉量」「全期間持倉口數分布」「成本情境與逐日權益」(exposure_ui.py)、
//   編輯器下方的「本次策略版本與 Benchmark 差異」、執行紀錄與分段耗時
(() => {
'use strict';
const G=window.GUI;
if(!G)return;
const {esc,fmt,num}=G;
const $=id=>document.getElementById(id);
const day=t=>new Date(t*1000).toISOString().slice(0,10);
const month=t=>new Date(t*1000).toISOString().slice(0,7);
const pctText=v=>`${(+(v*100).toFixed(2))}%`;

// 滑鼠提示：與 Plotly 的 x unified 相同，列出同一時間各序列的數值
function hover(chart,box,html){
  chart.subscribeCrosshairMove(p=>{
    if(!p.time||!p.point||p.point.x<0||p.point.y<0){G.hideTip();return;}
    const text=html(p);if(!text){G.hideTip();return;}
    const r=box.getBoundingClientRect();G.showTip(text,{clientX:r.left+p.point.x,clientY:r.top+p.point.y});
  });
  box.addEventListener('mouseleave',G.hideTip);
}
// 時間軸連動在圖表還沒有資料時就已訂閱；第一次放入資料時 Lightweight Charts 會在通知裡拋出 Value is null (資料已寫入)，略過即可
function safeData(series,data){try{series.setData(data);}catch(error){if(!/Value is null/.test(error.message))throw error;}}
// 資料晚於時間軸連動才到：等圖表畫完再整段顯示，連動會把其他時間圖一起對齊
function fit(chart){chart.timeScale().fitContent();requestAnimationFrame(()=>requestAnimationFrame(()=>{try{chart.timeScale().fitContent();}catch(_){}}));}
// 圖例：點一下隱藏／顯示序列 (選擇會記住)
function legend(box,items,store,defaults={}){
  const state={...defaults,...(G.ui(store,{})||{})};
  const visible=name=>state[name]!==false;
  box.className='legend ex-legend';
  box.innerHTML=items.map(it=>`<button type="button" class="ex-leg" data-n="${esc(it.name)}" aria-pressed="${visible(it.name)}"><i class="sw${it.dash?' dash':''}" style="--c:${it.color}"></i>${esc(it.name)}</button>`).join('');
  for(const it of items)for(const s of it.series)s.applyOptions({visible:visible(it.name)});
  box.onclick=e=>{
    const b=e.target.closest('[data-n]');if(!b)return;
    const it=items.find(x=>x.name===b.dataset.n);if(!it)return;
    state[it.name]=!visible(it.name);G.setUi(store,{...(G.ui(store,{})||{}),[it.name]:state[it.name]});
    b.setAttribute('aria-pressed',String(state[it.name]));
    for(const s of it.series)s.applyOptions({visible:state[it.name]});
  };
  return visible;
}

// ------------------------------------------------------------------ 持倉與權益
const ORDER=['exposure_settings','positions','position_distribution','equity'];
const LABELS={exposure_settings:'日夜盤統計與成本情境',positions:'每日持倉量',position_distribution:'全期間持倉口數分布',equity:'成本情境與逐日權益'};
const HELP={
  exposure_settings:'依日盤／夜盤統計場次、進出場口數、最高持倉與平倉損益，並設定權益估算的初始資金與成本；可下載逐日持倉與權益 CSV。',
  positions:'每日收盤時的持倉口數。用來確認加碼後的最大曝險與持倉時間。',
  equity:'依目前成本設定（每點金額、手續費、稅、滑價）換算的逐日權益與成本情境比較，看成本對淨損益的影響。',
  position_distribution:'左圖顯示各口數的日數，右圖累計持倉不超過各口數的日數。0 口也納入統計。百分比以該商品的全期間交易日數為分母。',
};
const COSTS=[['exposure_capital','初始資金',1e6,1,null,1,'權益以所選時段最後一根 K 棒的收價估值，沿用引擎損益方向。費、稅與滑價只套用於此情境。'],
  ['exposure_point_value','每點金額',1,.01,null,.01,''],['exposure_fee','單邊每口手續費',0,0,null,1,''],
  ['exposure_tax','單邊交易稅率（%）',0,0,100,.001,''],['exposure_slippage','單邊滑價（點）',0,0,null,1,'']];
const ex={panels:{},data:null,key:'',fetch:0,compare:false,queued:false,timer:0};
const cost=key=>{const item=COSTS.find(c=>c[0]===key);const v=num(G.ui(key,item[2]));return v===null?item[2]:Math.max(item[3],item[4]===null?v:Math.min(item[4],v));};
function exQuery(){
  return `mode=${G.mode}&product=${encodeURIComponent(G.ui('exposure_product',''))}&scope=${encodeURIComponent(G.ui('exposure_session','整日'))}`+
    `&capital=${cost('exposure_capital')}&point=${cost('exposure_point_value')}&fee=${cost('exposure_fee')}&tax=${cost('exposure_tax')}&slip=${cost('exposure_slippage')}`;
}
function exRender(key){
  return (el,ctx,ctl)=>{
    const panel={key,el,ctl,cleanup:[],chart:null,series:[]};
    ex.compare=!!ctx.benchmark;
    el.innerHTML='<div class="ex-msg"></div><div class="ex-tools"></div><div class="ex-chart"></div><div class="ex-extra"></div><p class="empty ex-wait">讀取中…</p>';
    panel.$=sel=>el.querySelector(sel);
    const handle={remove(){if(ex.panels[key]===panel)delete ex.panels[key];panel.cleanup.forEach(f=>{try{f();}catch(_){}});}};
    if(key==='positions'||key==='equity'){
      panel.chart=G.lwChart(panel.$('.ex-chart'),{height:326,time:false});
      handle.timeChart=panel.chart;
    }
    ex.panels[key]=panel;
    if(!ex.queued){ex.queued=true;queueMicrotask(()=>{ex.queued=false;exLoad();});}
    return handle;
  };
}
async function exLoad(){
  const query=exQuery()+`&compare=${ex.compare}`;
  const key=`${query}|${G.results?.snapshot}|${G.results?.summary?.created_at}`;
  if(ex.data&&ex.key===key){exDraw();return;}
  const id=++ex.fetch;
  try{const data=await G.api('/api/bt/extras/exposure?'+query);if(id!==ex.fetch)return;ex.data=data;ex.key=key;}
  catch(error){if(id!==ex.fetch)return;ex.data={messages:[['warning',`無法讀取持倉資料：${error.message}`]],names:[],panels:false};ex.key='';}
  exDraw();
}
function exReload(){clearTimeout(ex.timer);ex.timer=setTimeout(exLoad,250);}
function exDraw(){
  const d=ex.data;if(!d)return;
  const keys=ORDER.filter(k=>ex.panels[k]);if(!keys.length)return;
  const first=ex.panels[keys[0]];
  for(const k of keys){const p=ex.panels[k];p.$('.ex-wait')?.remove();p.$('.ex-msg').innerHTML='';p.$('.ex-tools').innerHTML='';p.$('.ex-extra').innerHTML='';if(k!==keys[0])p.ctl.innerHTML='';}
  // 商品與交易時段只出現在第一張持倉圖卡 (與舊版相同)
  if(d.none){for(const k of keys)ex.panels[k].$('.ex-msg').innerHTML=`<p class="empty">${G.mode==='short'?'短線':'長線'}尚無回測紀錄。</p>`;exClearCharts();return;}
  exControls(first.ctl,d);
  first.$('.ex-msg').innerHTML=(d.messages||[]).map(([kind,text])=>`<p class="ex-note ${kind}">${esc(text)}</p>`).join('');
  for(const k of keys){
    const p=ex.panels[k];
    if(k==='exposure_settings'){if(d.panels)exSettings(p,d);continue;}
    const ok=d.panels&&d.rows&&d.rows.date.length&&(k!=='equity'||d.rows.equity||d.benchmark?.equity);
    p.$('.ex-chart').hidden=!ok;
    if(!ok){p.$('.ex-extra').innerHTML='<p class="empty">此紀錄沒有對應的圖表資料。</p>';exClear(p);continue;}
    try{
      if(k==='positions')exPositions(p,d);
      else if(k==='equity')exEquity(p,d);
      else exDistribution(p,d);
    }catch(error){console.error(error);p.$('.ex-extra').innerHTML=`<p class="empty">圖表載入失敗：${esc(error.message)}</p>`;}
  }
}
function exClear(p){if(p.chart)for(const s of p.series)try{p.chart.removeSeries(s);}catch(_){}p.series=[];}
function exClearCharts(){for(const p of Object.values(ex.panels)){exClear(p);if(p.chart)p.$('.ex-chart').hidden=true;}}
function exControls(ctl,d){
  if(!d.names?.length){ctl.innerHTML='';return;}
  const scope=d.scope||'整日';
  ctl.innerHTML=`<label class="ex-field">持倉商品<select class="mini" data-x="product">${d.names.map(n=>`<option${n===d.name?' selected':''}>${esc(n)}</option>`).join('')}</select></label>
    <div class="chips ex-scope" role="group" aria-label="交易時段" title="${esc(d.notes||'')}"></div>`;
  G.chips(ctl.querySelector('.ex-scope'),['整日','日盤','夜盤'].map(v=>[v,v]),scope,v=>{G.setUi('exposure_session',v);exReload();});
  ctl.querySelector('select').onchange=e=>{G.setUi('exposure_product',e.target.value);exReload();};
}
function exSettings(p,d){
  const tools=p.$('.ex-tools');
  tools.innerHTML=`<div class="ex-costs">${COSTS.map(([key,label,,min,max,step,help])=>`<label class="ex-field"${help?` title="${esc(help)}"`:''}>${label}<input type="number" data-k="${key}" min="${min}"${max===null?'':` max="${max}"`} step="${step}" value="${cost(key)}"></label>`).join('')}</div>`;
  tools.querySelectorAll('input[data-k]').forEach(input=>input.onchange=()=>{
    // 輸入錯誤 (非數字或超出範圍) 時跳回欄位並說明；超出範圍的值改成最接近的允許值
    const item=COSTS.find(c=>c[0]===input.dataset.k),[,label,,min,max]=item;
    const v=num(input.value);
    if(v===null){input.value=cost(input.dataset.k);G.focusField(input,`「${label}」請輸入數字`);return;}
    if(v<min||(max!==null&&v>max)){
      const fixed=Math.max(min,max===null?v:Math.min(max,v));
      G.setUi(input.dataset.k,fixed);input.value=cost(input.dataset.k);exReload();
      G.focusField(input,`「${label}」須${max===null?`不小於 ${fmt(min,2)}`:`介於 ${fmt(min,2)} 與 ${fmt(max,2)} 之間`}，已改為 ${fmt(fixed,4)}`);return;
    }
    G.setUi(input.dataset.k,v);input.value=cost(input.dataset.k);exReload();
  });
  const t=d.totals;
  const cell=(v,c)=>num(v)===null?esc(v??'—'):fmt(v,c==='場次'||c==='最高持倉'?0:Number.isInteger(+v)?0:2);
  p.$('.ex-extra').innerHTML=(t?`<div class="scroll"><table class="ex-totals"><thead><tr>${t.columns.map((c,i)=>`<th${i?' class="n"':''}>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${t.rows.map(r=>`<tr>${r.map((v,i)=>`<td${i?` class="n${/損益|權益|資金|成本/.test(t.columns[i])?' money '+G.cls(v):''}"`:''}>${i?cell(v,t.columns[i]):esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`:'')+
    `<div class="ex-download"><a class="btn small" href="/api/bt/extras/exposure.csv?${exQuery()}" download="exposure.csv" title="${esc(d.csv_help||'')}">下載持倉與權益 CSV</a>${d.csv_help?G.ddHelp(G.DD_HELP.equity+'\n\n持倉 CSV 的「權益回撤_pct」：同樣以資金為分母、高點不低於資金，但以每日收盤價計價（不含盤中最差價），並使用此頁設定的成本與時段，所以可能比績效列的權益 MDD 淺。','持倉 CSV 回撤定義'):''}</div>`;
}

// 每日持倉量 (render_positions)
const FIELDS={end:['end_qty'],peak:['peak_qty'],either:['end_qty','peak_qty']};
function exPositions(p,d){
  const c=G.colors(),scope=d.scope,rows=d.rows;
  const endTitle=scope==='整日'?'日終持倉':'時段末持倉';
  const granularity=G.ui('exposure_granularity','月概覽')==='逐日明細'?'逐日明細':'月概覽';
  const field=FIELDS[G.ui('position_filter_field','either')]?G.ui('position_filter_field','either'):'either';
  const observed=FIELDS[field].flatMap(f=>rows[f]).filter(v=>v!==null);
  const lo=Math.min(0,observed.length?Math.floor(Math.min(...observed)):0),hi=Math.max(0,observed.length?Math.floor(Math.max(...observed)):0);
  const options=['全部'];for(let q=lo;q<=hi;q++)options.push(q);
  let amount=G.ui('position_filter_qty','全部');if(!options.includes(amount))amount='全部';
  const lots=amount==='全部'?[]:[amount],monthly=granularity==='月概覽'&&!lots.length;
  // 工具列：尺度、篩選依據、持倉口數
  const tools=p.$('.ex-tools'),index=options.indexOf(amount);
  tools.innerHTML=`<div class="chips ex-gran" role="group" aria-label="持倉圖尺度" title="逐日圖略過 0 口圖示；統計和 CSV 仍計入 0 口。"></div>
    <label class="ex-field">篩選依據<select class="mini" data-x="field">${Object.entries({end:endTitle,peak:'最高持倉',either:'任一符合'}).map(([k,l])=>`<option value="${k}"${k===field?' selected':''}>${l}</option>`).join('')}</select></label>
    <div class="ex-qty" title="輸入或滑到「全部」可清除篩選，選定口數後顯示符合的交易日。"><span>持倉口數</span>
      <button type="button" class="icon-btn ex-step" data-step="-1" aria-label="減少一格"${index===0?' disabled':''}>−</button>
      <input type="range" min="0" max="${options.length-1}" step="1" value="${index}" aria-label="持倉口數">
      <button type="button" class="icon-btn ex-step" data-step="1" aria-label="增加一格"${index===options.length-1?' disabled':''}>+</button>
      <input type="text" class="ex-entry" value="${esc(amount)}" aria-label="持倉口數"></div>`;
  G.chips(tools.querySelector('.ex-gran'),[['月概覽','月概覽'],['逐日明細','逐日明細']],granularity,v=>{G.setUi('exposure_granularity',v);exPositions(p,d);});
  tools.querySelector('select').onchange=e=>{G.setUi('position_filter_field',e.target.value);exPositions(p,d);};
  const pick=v=>{if(!options.includes(v))return;G.setUi('position_filter_qty',v);exPositions(p,d);};
  const range=tools.querySelector('input[type=range]');
  range.oninput=()=>{tools.querySelector('.ex-entry').value=String(options[+range.value]);};
  range.onchange=()=>pick(options[+range.value]);
  tools.querySelectorAll('.ex-step').forEach(b=>b.onclick=()=>pick(options[Math.max(0,Math.min(options.length-1,index+(+b.dataset.step)))]));
  tools.querySelector('.ex-entry').onchange=e=>{const v=e.target.value.trim();if(v===''||v==='全部')pick('全部');else if(/^-?\d+$/.test(v)&&options.includes(+v))pick(+v);else{e.target.value=String(amount);G.focusField(e.target,`持倉口數請輸入「全部」或 ${options[1]??0}～${options[options.length-1]} 之間的整數`);}};

  exClear(p);
  const chart=p.chart,tips=[],legendItems=[];
  const add=(kind,options,data,name,color,dash,group)=>{
    const s=kind==='bar'?chart.addHistogramSeries({color,priceLineVisible:false,lastValueVisible:false,...options}):chart.addLineSeries({color,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false,...options});
    safeData(s,data);p.series.push(s);tips.push({s,name,color});
    let item=legendItems.find(x=>x.name===(group||name));if(!item){item={name:group||name,color,dash,series:[]};legendItems.push(item);}item.series.push(s);
  };
  const matchedRows=[];
  const series=[{rows,limit:d.cap,label:''}];
  if(d.benchmark)series.push({rows:d.benchmark.rows,limit:d.benchmark.cap,label:'Benchmark · '});
  for(const {rows:src,limit,label} of series){
    const n=src.date.length;
    const matches=lots.length?src.date.map((_,i)=>FIELDS[field].some(f=>src[f][i]!==null&&lots.includes(src[f][i]))):null;
    if(!label&&matches)src.date.forEach((t,i)=>{if(matches[i])matchedRows.push(i);});
    let dates=src.date,end=src.end_qty.slice(),peak=src.peak_qty.slice();
    let endTitle2=endTitle;
    if(monthly){
      // 月概覽：月均時段末持倉、月內最高持倉
      const groups=new Map();
      src.date.forEach((t,i)=>{const m=Date.UTC(+month(t).slice(0,4),+month(t).slice(5,7)-1,1)/1000;const g=groups.get(m)||{sum:0,n:0,peak:null};if(end[i]!==null){g.sum+=end[i];g.n++;}if(peak[i]!==null)g.peak=g.peak===null?peak[i]:Math.max(g.peak,peak[i]);groups.set(m,g);});
      dates=[...groups.keys()];end=[...groups.values()].map(g=>g.n?g.sum/g.n:null);peak=[...groups.values()].map(g=>g.peak);
      endTitle2='月均'+endTitle;
    }else{
      const showZero=lots.includes(0);
      end=end.map((v,i)=>(!showZero&&v===0)||(matches&&!matches[i])?null:v);
      peak=peak.map((v,i)=>(!showZero&&v===0)||(matches&&!matches[i])?null:v);
    }
    const pts=values=>dates.map((time,i)=>values[i]===null?{time}:{time,value:values[i]});
    const peakTitle=monthly?'月內最高持倉':'最高持倉';
    if(label){
      add('line',{lineVisible:monthly,lineStyle:1,lineWidth:1,pointMarkersVisible:true,pointMarkersRadius:3},pts(peak),label+peakTitle,c.muted,true);
      add('line',{lineVisible:monthly,lineStyle:2,lineWidth:1,pointMarkersVisible:true,pointMarkersRadius:3},pts(end),label+endTitle2,G.alpha(c.muted,.7),true);
    }else{
      add('bar',{},pts(peak),peakTitle,G.alpha(c.accent,.4));
      add('line',{lineVisible:monthly,lineWidth:2,pointMarkersVisible:true,pointMarkersRadius:3},pts(end),endTitle2,c.ink);
    }
    if(limit!==null&&limit!==undefined)add('line',{lineStyle:label?1:2,lineWidth:1},dates.map(time=>({time,value:+limit})),label+'max_qty',c.warn,true);
    const excess=[];
    for(let i=0;i<n;i++){
      const over=limit!==null&&limit!==undefined&&src.peak_qty[i]>limit,abnormal=over||src.min_qty[i]<0;
      if(abnormal&&(!matches||matches[i]))excess.push({time:src.date[i],value:over?src.peak_qty[i]:src.min_qty[i]});
    }
    if(excess.length)add('line',{lineVisible:false,pointMarkersVisible:true,pointMarkersRadius:4},excess,label+'口數異常','#e05a67');
  }
  p.$('.ex-extra').innerHTML='';
  legend(p.$('.ex-extra').appendChild(document.createElement('div')),legendItems,'exposure_positions_legend');
  if(!p.hover){p.hover=true;hover(chart,p.$('.ex-chart'),q=>p.tip?p.tip(q):'');}
  p.tip=q=>{
    const lines=tips.map(t=>{const v=q.seriesData.get(t.s);return v&&v.value!==undefined?`<br><i class="ex-dot" style="background:${t.color}"></i>${esc(t.name)} <b>${fmt(v.value,Number.isInteger(v.value)?0:2)}</b> 口`:'';}).join('');
    return lines?`${monthly?month(q.time):day(q.time)}${lines}`:'';
  };
  fit(chart);
  // 符合條件的交易日
  if(lots.length){
    const box=document.createElement('div');
    if(!matchedRows.length)box.innerHTML='<p class="ex-note info">目前回測沒有符合的交易日。</p>';
    else{
      const open=G.ui('position_filter_dates_open',true)!==false;
      const list=matchedRows.slice().sort((a,b)=>rows.date[b]-rows.date[a]);
      box.innerHTML=`<details class="ex-dates"${open?' open':''}><summary>符合條件的交易日（${fmt(list.length)} 日）</summary><div class="scroll"><table><thead><tr><th>交易日</th><th class="n">${endTitle}</th><th class="n">最高持倉</th></tr></thead><tbody>${list.map(i=>`<tr><td>${day(rows.date[i])}</td><td class="n">${fmt(rows.end_qty[i])}</td><td class="n">${fmt(rows.peak_qty[i])}</td></tr>`).join('')}</tbody></table></div></details>`;
      box.querySelector('details').ontoggle=e=>G.setUi('position_filter_dates_open',e.target.open);
    }
    p.$('.ex-extra').append(box);
  }
}

// 成本情境與逐日權益
function exEquity(p,d){
  const c=G.colors(),chart=p.chart,tips=[],items=[];
  exClear(p);
  const curves=[['equity','扣成本權益',c.accent],['gross','零成本權益',c.warn],['realized','扣成本累計已實現損益＋初始資金','#b48cff']];
  const add=(dates,values,name,color,dash)=>{
    const s=chart.addLineSeries({color,lineWidth:dash?1:2,lineStyle:dash?2:0,priceLineVisible:false,lastValueVisible:false});
    safeData(s,dates.map((time,i)=>values[i]===null?{time}:{time,value:values[i]}));p.series.push(s);tips.push({s,name,color});items.push({name,color,dash,series:[s]});
  };
  if(d.rows.equity)for(const [k,name,color] of curves)add(d.rows.date,d.rows[k],name,color,false);
  const hidden={};
  if(d.benchmark?.equity)for(const [k,name,color] of curves){add(d.benchmark.rows.date,d.benchmark.equity[k],'Benchmark · '+name,color,true);if(k!=='equity')hidden['Benchmark · '+name]=false;}
  p.$('.ex-extra').innerHTML='';
  legend(p.$('.ex-extra').appendChild(document.createElement('div')),items,'exposure_equity_legend',hidden);
  if(!p.hover){p.hover=true;hover(chart,p.$('.ex-chart'),q=>p.tip?p.tip(q):'');}
  p.tip=q=>{
    const lines=tips.map(t=>{const v=q.seriesData.get(t.s);return v&&v.value!==undefined?`<br><i class="ex-dot" style="background:${t.color}"></i>${esc(t.name)} <b>${fmt(v.value)}</b>`:'';}).join('');
    return lines?day(q.time)+lines:'';
  };
  fit(chart);
}

// 全期間持倉口數分布：左圖各口數、右圖累積；兩圖滑鼠連動
function exDistribution(p,d){
  const c=G.colors(),rows=d.rows,total=d.total_days||1;
  const percent=!!G.ui('position_distribution_percent',false);
  const endTitle=d.scope==='整日'?'日終持倉':'時段末持倉';
  p.$('.ex-tools').innerHTML=`<label class="switch"><input type="checkbox" role="switch"${percent?' checked':''}><span aria-hidden="true"></span>顯示交易日百分比</label>`;
  p.$('.ex-tools input').onchange=e=>{G.setUi('position_distribution_percent',e.target.checked);exDistribution(p,d);};
  const counts=f=>{const m=new Map();for(const v of rows[f])if(v!==null)m.set(v,(m.get(v)||0)+1);return m;};
  const ends=counts('end_qty'),peaks=counts('peak_qty');
  const levels=[...new Set([...ends.keys(),...peaks.keys()])].sort((a,b)=>a-b);
  const build=cumulative=>[[ends,endTitle,c.muted],[peaks,'最高持倉',c.accent]].map(([m,name,color])=>{
    let run=0;const values=levels.map(l=>{const v=m.get(l)||0;run+=v;return cumulative?run:v;});
    return {name,color,values,shares:values.map(v=>v/total)};
  });
  const charts=[{title:'各口數分布',cumulative:false,series:build(false)},{title:'累積分布',cumulative:true,series:build(true)}];
  const box=p.$('.ex-extra');
  box.innerHTML='<div class="pf-pair ex-dist"><div></div><div></div></div><div class="legend"></div>';
  // 圖例點一下顯示／隱藏該組 (兩張圖一起；記住選擇)
  const legEl=box.querySelector('.legend');legEl.innerHTML=G.legendButtons(charts[0].series.map(s=>({name:s.name,color:s.color})));
  const legSync=G.legendBind(legEl,'exposure_dist_legend',(n,v)=>{for(const x of box.querySelectorAll('svg [data-s]'))if(x.dataset.s===n)x.style.display=v?'':'none';}).sync;
  const holders=[...box.querySelector('.ex-dist').children];
  const tip=i=>`${levels[i]} 口`+charts.map(ch=>`<br><b>${ch.title}</b>`+ch.series.map(s=>`<br><i class="ex-dot" style="background:${s.color}"></i>${esc(s.name)} ${fmt(s.values[i])} 天（${pctText(s.shares[i])}）`).join('')).join('');
  const highlight=i=>holders.forEach(h=>h.querySelectorAll('.ex-band').forEach(b=>b.classList.toggle('on',+b.dataset.i===i)));
  const draw=()=>{charts.forEach((ch,k)=>exSvg(holders[k],levels,ch,{percent,tip,highlight,unit:percent?'占總交易日數（%）':'交易日數'}));legSync();};
  draw();
  const observer=new ResizeObserver(()=>{if(!holders[0].isConnected){observer.disconnect();return;}if(Math.abs((holders[0]._w||0)-holders[0].clientWidth)>4){holders[0]._w=holders[0].clientWidth;draw();}});
  holders[0]._w=holders[0].clientWidth;observer.observe(holders[0]);p.cleanup.push(()=>observer.disconnect());
}
function exSvg(el,levels,ch,{percent,tip,highlight,unit}){
  const width=Math.max(240,el.clientWidth||400),height=300,pad={l:58,r:10,t:24,b:44};
  const value=(s,i)=>percent?s.shares[i]:s.values[i];
  let max=Math.max(0,...ch.series.flatMap(s=>levels.map((_,i)=>value(s,i))));if(!max)max=1;
  const plotW=width-pad.l-pad.r,plotH=height-pad.t-pad.b,y=v=>pad.t+(1-v/max)*plotH;
  const step=plotW/Math.max(1,levels.length),x=i=>pad.l+i*step+step/2;
  const ticks=G.niceTicks(0,max,4);
  let svg=`<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="${esc(ch.title)}"><text x="${pad.l+plotW/2}" y="14" text-anchor="middle" class="cap">${esc(ch.title)}</text>`;
  for(const t of ticks)svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${y(t)}" y2="${y(t)}" class="grid"/><text x="${pad.l-6}" y="${y(t)+4}" text-anchor="end" class="tick">${percent?pctText(t):fmt(t,Number.isInteger(t)?0:1)}</text>`;
  svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${y(0)}" y2="${y(0)}" class="axis"/>`;
  svg+=`<text transform="translate(12 ${pad.t+plotH/2}) rotate(-90)" text-anchor="middle" class="tick">${esc((ch.cumulative?'累計':'')+unit)}</text>`;
  svg+=`<text x="${pad.l+plotW/2}" y="${height-4}" text-anchor="middle" class="tick">${ch.cumulative?'持倉上限（口）':'口數'}</text>`;
  const every=Math.max(1,Math.ceil(levels.length/Math.max(1,Math.floor(plotW/36))));
  levels.forEach((l,i)=>{
    svg+=`<rect class="ex-band" data-i="${i}" x="${pad.l+i*step}" y="${pad.t}" width="${step}" height="${plotH}"/>`;
    if(i%every===0)svg+=`<text x="${x(i)}" y="${height-pad.b+16}" text-anchor="middle" class="tick">${l}</text>`;
  });
  if(ch.cumulative){
    for(const s of ch.series){
      // 階梯線 (shape hv)
      let path='';levels.forEach((_,i)=>{const px=x(i),py=y(value(s,i));path+=i?`H${px}V${py}`:`M${px},${py}`;});
      svg+=`<g data-s="${esc(s.name)}"><path d="${path}" fill="none" stroke="${s.color}" stroke-width="2"/>`+levels.map((_,i)=>`<circle cx="${x(i)}" cy="${y(value(s,i))}" r="3" fill="${s.color}" pointer-events="none"/>`).join('')+'</g>';
    }
  }else{
    const bw=Math.max(1,(step-4)/ch.series.length);
    ch.series.forEach((s,k)=>levels.forEach((_,i)=>{const v=value(s,i);if(!v)return;const top=y(v);svg+=`<rect data-s="${esc(s.name)}" x="${pad.l+i*step+2+k*bw}" y="${top}" width="${Math.max(1,bw-1)}" height="${Math.max(1,y(0)-top)}" rx="2" fill="${s.color}" pointer-events="none"/>`;}));
  }
  el.innerHTML=svg+'</svg>';
  el.querySelectorAll('.ex-band').forEach(b=>{
    const i=+b.dataset.i;
    b.addEventListener('mouseenter',e=>{highlight(i);G.showTip(tip(i),e);});
    b.addEventListener('mousemove',G.moveTip);
    b.addEventListener('mouseleave',()=>{highlight(-1);G.hideTip();});
  });
}

for(const key of ORDER)G.registerPerfChart(key,LABELS[key],HELP[key],exRender(key));

// ------------------------------------------------------------------ 本次策略版本與 Benchmark 差異
const sv={el:null,data:null,key:'',fetch:0,undo:null};
function svEnsure(){
  const host=$('wsPerf'),below=$('wsDiag');if(!host||!below)return null;
  if(sv.el&&sv.el.isConnected)return sv.el;
  const el=document.createElement('details');el.className='sv';el.open=!!G.ui('strategy_version_open',false);
  el.innerHTML='<summary>本次策略版本與 Benchmark 差異</summary><div class="sv-body"><p class="phase">讀取中…</p></div>';
  el.addEventListener('toggle',()=>{G.setUi('strategy_version_open',el.open);if(el.open)svLoad();});
  below.before(el);sv.el=el;  // 編輯區下方：與策略版本有關，不屬於右側的回測結果分析
  // 這幾張圖已在網站上：移除「仍在舊版介面」的說明
  for(const note of host.querySelectorAll(':scope > p.phase'))if(note.textContent.includes('仍在舊版介面'))note.hidden=true;
  return el;
}
async function svLoad(){
  const el=svEnsure();if(!el||!el.open)return;
  const key=`${G.mode}|${G.results?.snapshot}|${G.results?.summary?.created_at}`;
  if(sv.key===key&&sv.data){svRender();return;}
  const id=++sv.fetch;
  try{const data=await G.api(`/api/bt/extras/version?mode=${G.mode}`);if(id!==sv.fetch)return;sv.data=data;sv.key=key;}
  catch(error){if(id===sv.fetch)el.querySelector('.sv-body').innerHTML=`<p class="ex-note warning">${esc(error.message)}</p>`;return;}
  svRender();
}
function svRender(){
  const body=sv.el.querySelector('.sv-body'),d=sv.data;
  if(!d||d.none){body.innerHTML=`<p class="phase">${G.mode==='short'?'短線':'長線'}尚無回測紀錄。</p>`;return;}
  if(!d.available){body.innerHTML='<p class="phase">這筆舊回測未保存策略來源，無法還原當時版本。</p>';return;}
  const diff=d.has_reference?(d.diff?`<pre class="sv-diff">${d.diff.split('\n').map(line=>`<span class="${line.startsWith('+++')||line.startsWith('---')?'h':line.startsWith('@@')?'a':line.startsWith('+')?'p':line.startsWith('-')?'m':''}">${esc(line)}</span>`).join('\n')}</pre>`:'<p class="phase">兩次回測保存的策略定義相同。</p>'):'<p class="phase">目前沒有含完整策略版本的比較基準。</p>';
  body.innerHTML=`<p class="phase">策略 SHA-256 ${esc(d.sha256)} · 資料版本 ${esc(d.data_version)}</p>
    <details class="sv-json"${G.ui('strategy_version_json_open',false)?' open':''}><summary>回測設定（資料模式、模擬週期、初始化期間、資料目錄、策略參數、商品口數上限）</summary><pre>${esc(JSON.stringify(d.info,null,2))}</pre></details>
    ${diff}
    <p class="phase">草稿只載入五個策略區塊。比對與下載包含同檔輔助定義，外部匯入的模組仍由目前環境提供。</p>
    <div class="sv-acts"><a class="btn small" href="/api/bt/extras/version.py?mode=${G.mode}" download="${esc(d.filename)}">下載本次策略定義</a>
      <button type="button" class="btn small" data-a="draft"${d.classes?'':' disabled'} title="將五區塊載入目前編輯器，可用「復原載入前的草稿」返回。儲存時才寫入腳本。">載入為編輯草稿</button>
      ${sv.undo?'<button type="button" class="btn small" data-a="undo" title="把編輯器還原成載入歷史版本之前的內容">復原載入前的草稿</button>':''}</div>`;
  body.querySelector('.sv-json').ontoggle=e=>G.setUi('strategy_version_json_open',e.target.open);
  body.querySelector('[data-a="draft"]').onclick=()=>{
    if(!d.classes)return;
    sv.undo=G.editor.classes();
    let count=0;for(const [name,text] of Object.entries(d.classes))if(G.editor.set(name,text))count++;
    G.toast(count?'已載入為編輯草稿（尚未儲存）':'編輯器尚未就緒，無法載入',!count);
    if(!count)sv.undo=null;
    svRender();
  };
  const undo=body.querySelector('[data-a="undo"]');
  if(undo)undo.onclick=()=>{for(const [name,text] of Object.entries(sv.undo||{}))G.editor.set(name,text);sv.undo=null;G.toast('已復原載入前的草稿');svRender();};
}

// ------------------------------------------------------------------ 執行紀錄與本次分段耗時
// 執行紀錄可能有數萬行 print：只畫捲動範圍內看得到的行 (虛擬捲動)，整份紀錄仍可完整捲動、搜尋與下載
function logView(text,error){
  const lines=text.replace(/\n$/,'').split('\n');
  const box=document.createElement('div');box.className='dg-logview';
  box.innerHTML=`<div class="dg-logbar"><input type="search" placeholder="搜尋執行紀錄（Enter 下一筆，Shift+Enter 上一筆）" aria-label="搜尋執行紀錄" autocomplete="off">
    <span class="note dg-hits"></span><button type="button" class="btn small" data-a="top">最前</button><button type="button" class="btn small" data-a="end">最後</button><button type="button" class="btn small" data-a="save">下載完整紀錄</button></div>
    <div class="log dg-log dg-vlog" tabindex="0"><div class="dg-vsizer"><div class="dg-vrows"></div></div></div>`;
  const view=box.querySelector('.dg-vlog'),sizer=view.firstElementChild,rows=sizer.firstElementChild,find=box.querySelector('input'),hits=box.querySelector('.dg-hits');
  let lh=0,hit=-1,matches=[],query='';
  const draw=()=>{
    if(!view.clientHeight)return;
    if(!lh){rows.innerHTML='<div>0</div>';lh=rows.firstChild.getBoundingClientRect().height/(view.getBoundingClientRect().height/view.offsetHeight||1)||19;}
    sizer.style.height=lines.length*lh+'px';
    const first=Math.max(0,Math.floor(view.scrollTop/lh)-30),last=Math.min(lines.length,first+Math.ceil(view.clientHeight/lh)+60);
    rows.style.transform=`translateY(${first*lh}px)`;
    const frag=document.createDocumentFragment();
    for(let i=first;i<last;i++){const d=document.createElement('div');d.textContent=lines[i]||' ';if(i===hit)d.className='hit';else if(query&&lines[i].toLowerCase().includes(query))d.className='match';frag.append(d);}
    rows.replaceChildren(frag);
  };
  const go=i=>{if(!lh)draw();view.scrollTop=Math.max(0,i*lh-view.clientHeight/2);draw();};
  view.addEventListener('scroll',()=>requestAnimationFrame(draw),{passive:true});
  new ResizeObserver(draw).observe(view);
  find.addEventListener('input',()=>{query=find.value.trim().toLowerCase();matches=[];hit=-1;
    if(query)lines.forEach((l,i)=>{if(l.toLowerCase().includes(query))matches.push(i);});
    hits.textContent=query?`${fmt(matches.length)} 筆`:'';draw();});
  find.addEventListener('keydown',e=>{
    if(e.key!=='Enter'||!matches.length)return;e.preventDefault();
    const k=matches.indexOf(hit),n=k<0?(e.shiftKey?matches.length-1:0):(k+(e.shiftKey?-1:1)+matches.length)%matches.length;
    hit=matches[n];hits.textContent=`${fmt(n+1)} / ${fmt(matches.length)} 筆`;go(hit);});
  box.querySelector('.dg-logbar').addEventListener('click',e=>{
    const a=e.target.closest('[data-a]')?.dataset.a;if(!a)return;
    if(a==='top')go(0);else if(a==='end')go(lines.length);
    else{const url=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));const link=document.createElement('a');link.href=url;link.download='backtest-log.txt';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  });
  // 回測失敗時錯誤訊息在最後：打開就捲到最後
  if(error)requestAnimationFrame(()=>go(lines.length));
  return box;
}
const dg={key:null,fetch:0};
async function dgLoad(force){
  const el=$('wsDiag');if(!el)return;
  const key=String(G.progress?.outcome_id??'');
  if(!force&&key===dg.key)return;
  dg.key=key;const id=++dg.fetch;
  let data;try{data=await G.api('/api/bt/extras/diagnostics');}catch(_){return;}
  if(id!==dg.fetch)return;
  const open=G.ui('diagnostics_open',{})||{};
  let html='';
  // 回測失敗：執行紀錄以紅色標示，預設收合，點箭頭再展開
  if(data.log!==null&&data.log!==undefined)html+=`<details class="dg${data.error?' dg-error':''}" data-k="log"${open.log?' open':''}><summary>執行紀錄${data.log?` · ${fmt(data.log.replace(/\n$/,'').split('\n').length)} 行`:''}${data.error?` · <span class="dg-error-text">回測失敗：${esc(data.error)}</span>`:''}</summary><div class="dg-logbox"></div></details>`;
  const p=data.profile;
  if(p){
    html+=`<p class="phase">本次重用資料與特徵：${p.reused_features?'是':'否（首次載入／手動初始化）'}</p>
      <details class="dg" data-k="profile"${open.profile?' open':''}><summary>本次分段耗時</summary>
      <table class="dg-table"><thead><tr><th>階段</th><th class="n">秒</th></tr></thead><tbody>${p.timings.map(([name,sec])=>`<tr><td>${esc(name)}</td><td class="n">${fmt(sec,3)}</td></tr>`).join('')}</tbody></table>
      ${p.progress?`<p class="phase">進度傳送：${fmt(p.progress.events)} 次，工作程序耗時 ${p.progress.report_seconds.toFixed(4)} 秒（已包含在模擬時間內）。</p>`:''}</details>`;
  }
  el.innerHTML=html;
  const logBox=el.querySelector('.dg-logbox');if(logBox)logBox.replaceWith(logView(data.log||'',!!data.error));
  const live=$('wsLog'),run=G.progress||{};
  if(live&&!run.running&&!run.queued)live.hidden=!run.log||data.log!==null&&data.log!==undefined;
  el.querySelectorAll('details.dg').forEach(box=>box.ontoggle=()=>G.setUi('diagnostics_open',{...(G.ui('diagnostics_open',{})||{}),[box.dataset.k]:box.open}));
}

G.onResults(()=>{svEnsure();svLoad();dgLoad(false);});
svEnsure();
if(G.results){svLoad();dgLoad(true);}
})();
