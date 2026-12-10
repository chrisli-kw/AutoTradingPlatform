'use strict';
// ① 資料研究 & 分析：右側批次結果
{
const G=window.GUI;
const RS=window.RS=window.RS||{};
const esc=G.esc;
const AXES=['欄位分布','分位報酬','進場比較','時間穩定','特徵獨立性','持倉風險','樣本外驗證','條件效應'];
const LABELS=['欄位分布','分位與報酬','進場比較','時間穩定性','相關與落後','MAE／MFE','樣本外驗證','條件與報酬'];
const DEFAULT_WEIGHTS=[5,15,10,15,5,10,25,15];
const SUMMARY='綜合評估結果';
const VIEWS=['總覽','describe','箱型圖','直方圖＋KDE','ECDF'];
const cache={};let lastKey='',charts=[],brushRange=null;

// ------------------------------------------------------------------ 權重：總和固定 100%
function balance(weights,index=null,value=null){
  const units=weights.map(w=>Math.round(w*100));const remaining=units.map((_,i)=>i).filter(i=>i!==index);
  let budget=10000;
  if(index!==null){units[index]=Math.round(Math.min(100,Math.max(0,value))*100);budget-=units[index];}
  let props=remaining.map(i=>units[i]);if(!props.some(Boolean))props=remaining.map(i=>DEFAULT_WEIGHTS[i]);
  const total=props.reduce((a,b)=>a+b,0);
  const alloc=props.map(w=>[Math.floor(budget*w/total),(budget*w)%total]);
  const spare=budget-alloc.reduce((a,[p])=>a+p,0);
  const priority=alloc.map((_,i)=>i).sort((a,b)=>alloc[b][1]-alloc[a][1]);
  remaining.forEach((pos,i)=>{units[pos]=alloc[i][0]+(priority.slice(0,spare).includes(i)?1:0);});
  return units.map(u=>u/100);
}
const valid=w=>Array.isArray(w)&&w.length===8&&w.every(v=>typeof v==='number'&&v>=0&&v<=100);
function weights(){
  const st=RS.state;
  if(!RS.weights){const key='research.weights.'+(st.ctx?.workspace_hash||'');const saved=G.ui(key,null);
    RS.weights=balance(valid(saved)?saved:valid(st.legacyWeights)?st.legacyWeights:DEFAULT_WEIGHTS);}
  return RS.weights;
}
function aggregate(scores,w){
  const total=w.reduce((a,b)=>a+b,0);let coverage=0,sum=0;
  scores.forEach((s,i)=>{if(s.value!==null&&w[i]>0){coverage+=w[i];sum+=s.value*w[i];}});
  return {value:coverage?sum/coverage:null,coverage:total?100*coverage/total:0,normalized:w.map(v=>total?100*v/total:v)};
}
RS.batchLabel=b=>{const v=aggregate(b.scores,weights()).value;return `${b.config.field} · ${v===null?'N/A':v.toFixed(0)}`;};

// ------------------------------------------------------------------ 表格：可排序、分頁
// 舊版 table_min_width：依欄名與前 50 列估算表格寬度 (全形字算 2 格，每格約 7.6px，每欄加 30px)
function textWidth(v){let n=0;for(const ch of String(v))n+=ch.codePointAt(0)>0x2E7F?2:1;return n;}
function tableMinWidth(tables){
  let widest=0;
  for(const t of tables||[]){
    if(!t||!t.rows?.length)continue;
    const sample=t.rows.slice(0,50);let total=0;
    t.columns.forEach((c,i)=>{
      const cells=sample.map(r=>{const v=r[i];return v===null||v===undefined?'':typeof v==='number'&&t.numeric[i]&&!Number.isInteger(v)?v.toLocaleString('en-US',{minimumFractionDigits:6,maximumFractionDigits:6}):String(v);});
      total+=Math.max(textWidth(c),...cells.map(x=>Math.min(textWidth(x),28)))*7.6+30;
    });
    widest=Math.max(widest,total);
  }
  return Math.round(Math.min(Math.max(widest,260),2400));
}
// 表格對齊 (全站共用規則)：只有金額欄加 .n 靠右，其餘欄位與標題置中
const MONEY=/profit|損益|盈虧|金額|price|價/i;
RS.moneyCls=name=>MONEY.test(String(name))?'n':'';
function table(t,opts={}){
  const id='rt'+Math.random().toString(36).slice(2);
  const cls=t.columns.map(c=>RS.moneyCls(c));
  const wrap=document.createElement('div');wrap.className='rs-table';wrap.id=id;
  let page=0,size=G.ui('research.pageSize',25),sort=-1,asc=true;
  const fmtCell=(v,i)=>v===null||v===undefined?'':typeof v==='number'?(t.numeric[i]?v.toLocaleString('en-US',{maximumFractionDigits:6}):String(v)):String(v);
  const draw=()=>{
    let rows=t.rows.slice();
    if(sort>=0)rows.sort((a,b)=>{const x=a[sort],y=b[sort];if(x===y)return 0;if(x===null)return 1;if(y===null)return -1;return (x<y?-1:1)*(asc?1:-1);});
    const pages=Math.max(1,Math.ceil(rows.length/size));page=Math.min(page,pages-1);
    const part=rows.slice(page*size,(page+1)*size);
    wrap.innerHTML=`<div class="scroll"><table><thead><tr>${t.columns.map((c,i)=>`<th class="${cls[i]}" data-i="${i}" tabindex="0" aria-sort="${sort===i?(asc?'ascending':'descending'):'none'}">${esc(c)}${sort===i?(asc?' ▲':' ▼'):''}</th>`).join('')}</tr></thead>
      <tbody>${part.map(r=>`<tr>${r.map((v,i)=>`<td class="${cls[i]}">${esc(fmtCell(v,i))}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      ${rows.length>25?`<div class="rs-pager"><span class="note">共 ${G.fmt(rows.length)} 筆</span><button type="button" class="btn small" data-p="-1"${page===0?' disabled':''}>上一頁</button><span class="note">${page+1} / ${pages}</span><button type="button" class="btn small" data-p="1"${page>=pages-1?' disabled':''}>下一頁</button>
      <select class="mini" aria-label="每頁筆數">${[25,50,100].map(n=>`<option${n===size?' selected':''}>${n}</option>`).join('')}</select></div>`:''}`;
  };
  wrap.addEventListener('click',e=>{const th=e.target.closest('th');if(th){const i=+th.dataset.i;if(sort===i)asc=!asc;else{sort=i;asc=true;}draw();return;}
    const b=e.target.closest('[data-p]');if(b){page+=+b.dataset.p;draw();}});
  wrap.addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.matches('th'))e.target.click();});
  wrap.addEventListener('change',e=>{if(e.target.matches('select')){size=+e.target.value;page=0;G.setUi('research.pageSize',size);draw();}});
  draw();return wrap;
}

// ------------------------------------------------------------------ 主畫面
function sectionValue(){const v=G.ui('research.section',RS.state.common?.['field-research-result-section']??SUMMARY);return v===SUMMARY||AXES.includes(v)?v:SUMMARY;}
RS.renderResults=force=>{
  const box=document.getElementById('rsRight');const st=RS.state;if(!box||!st.ctx)return;
  const job=st.state?.job||{},batch=st.state?.batch;
  const stale=!!batch&&RS.signature()!==batch.signature;
  const key=[job.state==='running'?`run:${job.current}`:'idle',batch?.id,sectionValue(),stale,G.prefs.theme,RS.weightsRev||0].join('|');
  if(!force&&key===lastKey){return;}
  // 只有「設定是否已變更」改變時，不必重畫圖表
  const onlyStale=lastKey&&key.replace(/\|(true|false)\|/,'|')===lastKey.replace(/\|(true|false)\|/,'|')&&!force;
  lastKey=key;
  if(onlyStale&&box.querySelector('.rs-res-content')){staleBar(box,batch,stale);return;}
  for(const c of charts)try{c.remove();}catch(_){}charts=[];brushRange=null;
  if(job.state==='running'){
    box.innerHTML=`<h2>分析結果</h2><div class="rs-running" role="status"><p>[${esc(job.tool)}] 分析中 ${job.current}/8</p><div class="bar-track"><i style="width:${Math.round(100*(job.current-.5)/8)}%"></i></div></div>`
      +(batch?'<p class="phase">完成後顯示新的結果。</p>':'');
    return;
  }
  if(!batch){box.innerHTML='<h2>分析結果</h2><p class="excl">完成左側設定後，點「套用區間並分析」執行全部工具。</p>';return;}
  const cfg=batch.config,w=weights(),agg=aggregate(batch.scores,w);
  const section=sectionValue();
  box.innerHTML=`<div class="rs-res-head"><h2>分析結果 <code>${esc(cfg.field)}</code></h2><p class="phase" id="rsResCap"></p></div><div id="rsStale"></div>
    <div class="rs-res-layout"><div class="rs-res-tabs" role="tablist" aria-orientation="vertical" aria-label="分析結果分頁">
      ${[SUMMARY,...AXES].map((v,i)=>{const score=i===0?agg.value:batch.scores[i-1].value;const label=i===0?SUMMARY:LABELS[i-1];
        return `<button type="button" role="tab" class="rs-res-tab${score===null?' na':''}" data-section="${esc(v)}" aria-selected="${v===section}"><span>${esc(label)}</span><b>${score===null?'N/A':score.toFixed(0)}</b></button>`;}).join('')}
    </div><div class="rs-res-content" id="rsResContent"></div></div>`;
  staleBar(box,batch,stale);
  const content=box.querySelector('#rsResContent');
  if(section===SUMMARY)renderSummary(content,batch);
  else renderTool(content,batch,AXES.indexOf(section),stale);
};
function staleBar(box,batch,stale){
  const cap=box.querySelector('#rsResCap');if(cap)cap.textContent=`${batch.config.start} ～ ${batch.config.end} · ${stale?'上次完成的分析 · 套用設定後更新':'同一批八項分析'}`;
  const bar=box.querySelector('#rsStale');if(!bar)return;
  bar.innerHTML=stale?`<div class="rs-stale"><span>設定已變更，下方仍是上次（<code>${esc(batch.config.field)}</code>）的結果。</span><button type="button" class="btn primary small" data-act="rerun">重新分析</button></div>`:'';
  box.querySelector('.rs-res-layout')?.classList.toggle('stale',stale);
}
document.addEventListener('click',e=>{
  const box=document.getElementById('rsRight');if(!box||!box.contains(e.target))return;
  const tab=e.target.closest('[data-section]');if(tab){G.setUi('research.section',tab.dataset.section);RS.renderResults(true);return;}
  const exp=e.target.closest('[data-expand]');if(exp){expandFigure(exp.closest('.rs-fig'));return;}
  const act=e.target.closest('[data-act]')?.dataset.act;
  if(act==='rerun')RS.run();
});
// 舊版圖表右上的放大檢視：放大到整個視窗，Esc 或再按一次還原
function expandFigure(box,force){
  if(!box||!box._fig)return;
  const on=force!==undefined?force:!box.classList.contains('rs-max');
  box.classList.toggle('rs-max',on);
  const btn=box.querySelector('[data-expand]');btn.setAttribute('aria-pressed',on);btn.textContent=on?'✕':'⤢';btn.title=on?'還原（Esc）':'放大檢視（Esc 還原）';
  const old=box.querySelector('.rs-chart'),fresh=document.createElement('div');fresh.className='rs-chart';old.replaceWith(fresh);
  RS.figure(fresh,box._fig,on?{height:Math.max(320,window.innerHeight-110)}:{});
  G.hideTip();
}
document.addEventListener('keydown',e=>{if(e.key==='Escape'){const box=document.querySelector('#rsRight .rs-fig.rs-max');if(box){e.preventDefault();expandFigure(box,false);}}});
document.addEventListener('keydown',e=>{
  const tab=e.target.closest?.('.rs-res-tab');if(!tab||!['ArrowDown','ArrowUp'].includes(e.key))return;
  e.preventDefault();const tabs=[...document.querySelectorAll('.rs-res-tab')],i=tabs.indexOf(tab),next=tabs[(i+(e.key==='ArrowDown'?1:-1)+tabs.length)%tabs.length];
  G.setUi('research.section',next.dataset.section);RS.renderResults(true);document.querySelector(`.rs-res-tab[data-section="${CSS.escape(next.dataset.section)}"]`)?.focus();
});

// ------------------------------------------------------------------ 綜合評估
function renderSummary(el,batch){
  const w=weights(),agg=aggregate(batch.scores,w),oos=batch.scores[6].value;
  el.innerHTML=`<div class="card rs-card"><div class="head"><h3>綜合評估結果</h3><details class="menu-pop push rs-weights"><summary class="btn small">評分權重</summary><div class="pop" id="rsWeightPop"></div></details></div>
    <div class="rs-metrics"><div><small>綜合評分</small><b>${agg.value===null?'N/A':agg.value.toFixed(1)+'／100'}</b></div><div><small>原始權重覆蓋</small><b>${agg.coverage.toFixed(1)}%</b></div><div><small>樣本外驗證</small><b>${oos===null?'探索':oos.toFixed(1)+'／100'}</b></div></div>
    ${oos===null?'<p class="phase">樣本外證據不足，本批綜合結果適合用於探索。</p>':''}
    <p class="phase">解讀：綜合評分是八項工具得分依權重加權平均（N/A 項目不計入，原始權重覆蓋為有分數項目的權重比例）。分數高代表這個欄位與後續報酬的關係在分位、時間與樣本外都較一致，值得做成進出場條件；「樣本外驗證」低而其他項高時，多半是過擬合，請以樣本外與時間穩定為主要依據。</p>
    <div class="rs-pair"><div class="rs-radar-box"><div id="rsRadar"></div><p class="phase" id="rsRadarNote"></p></div><div id="rsWeightTable"></div></div></div>`;
  // 舊版 result_pair(table_min_width([權重表]))：雷達圖 380px 起，權重表依內容估寬，放不下時換到圖下方
  const pair=el.querySelector('.rs-pair'),tw=tableMinWidth([{columns:['工具','得分','權重'],numeric:[false,false,false],rows:AXES.map(a=>[a,'100.0','100.00%'])}]);
  pair.children[0].style.cssText='flex:1 1 380px;min-width:min(380px,100%)';pair.children[1].style.cssText=`flex:1 1 ${tw}px;min-width:min(${tw}px,100%)`;
  RS.radar(el.querySelector('#rsRadar'),AXES,batch.scores);
  const count=batch.scores.filter(s=>s.value!==null).length;
  el.querySelector('#rsRadarNote').textContent=count>=3&&count<8?'虛線跨過未評分的軸，供閱讀輪廓。N/A 不納入評分。':count<3?'有效評分少於三項，雷達圖僅標出可用數值。':'';
  el.querySelector('#rsWeightTable').append(table({columns:['工具','得分','權重'],numeric:[false,false,false],
    rows:AXES.map((a,i)=>[a,batch.scores[i].value===null?'N/A':batch.scores[i].value.toFixed(1),agg.normalized[i].toFixed(2)+'%'])}));
  weightEditor(el.querySelector('#rsWeightPop'));
}
function weightEditor(pop){
  const draw=()=>{
    const w=weights();
    pop.innerHTML=`<p class="phase"><b>權重總和 100.00%</b><br>調整一項，其餘權重會按比例分配。</p>
      ${AXES.map((a,i)=>`<div class="rs-wrow" data-i="${i}"><span>${esc(a)}</span><button type="button" class="icon-btn mini" data-w="-1"${w[i]<=0?' disabled':''} title="${esc(a)}權重減少 1">−</button>
        <input type="range" min="0" max="100" step="0.01" value="${w[i]}" aria-label="${esc(a)}權重滑桿"><button type="button" class="icon-btn mini" data-w="1"${w[i]>=100?' disabled':''} title="${esc(a)}權重增加 1">+</button>
        <input type="number" min="0" max="100" step="0.01" value="${w[i].toFixed(2)}" aria-label="${esc(a)}權重"></div>`).join('')}
      <div class="bar"><button type="button" class="btn small" data-reset>恢復預設</button><button type="button" class="btn small primary" data-save>儲存權重</button></div>`;
  };
  const set=(i,v)=>{RS.weights=balance(weights(),i,v);RS.weightsRev=(RS.weightsRev||0)+1;draw();refreshScores();};
  pop.addEventListener('click',e=>{const t=e.target.closest('button');if(!t)return;
    if(t.dataset.w){const i=+t.closest('[data-i]').dataset.i;set(i,weights()[i]+(+t.dataset.w));}
    else if(t.hasAttribute('data-reset')){RS.weights=balance(DEFAULT_WEIGHTS.slice());RS.weightsRev=(RS.weightsRev||0)+1;draw();refreshScores();}
    else if(t.hasAttribute('data-save')){G.setUi('research.weights.'+(RS.state.ctx?.workspace_hash||''),weights().slice());G.toast('評分權重已儲存');}});
  pop.addEventListener('change',e=>{const row=e.target.closest('[data-i]');if(!row||!e.target.matches('input'))return;
    const raw=e.target.value,v=+raw;
    // 與舊版 number_input(min 0, max 100) 相同：超出範圍或不是數值時不套用，跳回該欄位
    if(raw.trim()===''||!isFinite(v)||v<0||v>100){const i=+row.dataset.i;e.target.value=weights()[i].toFixed(2);
      G.focusField(e.target,`${AXES[i]}權重請輸入 0～100 的數值；其餘權重會按比例分配，總和固定 100%。`);
      requestAnimationFrame(()=>{row.classList.add('field-flash');setTimeout(()=>row.classList.remove('field-flash'),2200);});return;}
    set(+row.dataset.i,v);});
  draw();
}
function refreshScores(){
  // 權重只影響綜合評分、分頁分數與最近分析標籤；保持彈出視窗開啟
  const st=RS.state,batch=st.state?.batch;if(!batch)return;
  const agg=aggregate(batch.scores,weights());
  const tab=document.querySelector('.rs-res-tab[data-section="綜合評估結果"] b');if(tab)tab.textContent=agg.value===null?'N/A':agg.value.toFixed(0);
  const m=document.querySelectorAll('.rs-metrics b');if(m.length){m[0].textContent=agg.value===null?'N/A':agg.value.toFixed(1)+'／100';m[1].textContent=agg.coverage.toFixed(1)+'%';}
  const wt=document.getElementById('rsWeightTable');if(wt){wt.innerHTML='';wt.append(table({columns:['工具','得分','權重'],numeric:[false,false,false],rows:AXES.map((a,i)=>[a,batch.scores[i].value===null?'N/A':batch.scores[i].value.toFixed(1),agg.normalized[i].toFixed(2)+'%'])}));}
  lastKey=lastKey.replace(/\|\d+$/,'|'+RS.weightsRev);
  document.dispatchEvent(new CustomEvent('rs-weights'));
}

// ------------------------------------------------------------------ 單一工具
async function fetchResult(batch,index){
  const k=batch.id+':'+index;
  if(!cache[k])cache[k]=G.api(`/api/research/result?id=${encodeURIComponent(batch.id)}&tool=${index}`).catch(error=>{delete cache[k];throw error;});
  return cache[k];
}
async function renderTool(el,batch,index,stale){
  el.innerHTML='<p class="phase">讀取結果中…</p>';
  let r;
  try{r=await fetchResult(batch,index);}catch(error){el.innerHTML=`<p class="excl rs-error">${esc(error.message)}</p>`;return;}
  if(!el.isConnected)return;
  el.innerHTML='';
  const card=document.createElement('div');card.className='card rs-card';el.append(card);
  const add=html=>{card.insertAdjacentHTML('beforeend',html);return card.lastElementChild;};
  if(r.unavailable){add(`<h3>${esc(r.tool)}</h3>`);add(`<p class="excl">${esc(r.unavailable)}</p>`);}
  else{
    add(`<h3>${esc(r.tool)}${help(RS.state.ctx.tool_help[r.tool])}</h3>`);
    if(!r.has_ttime&&(index===2||index===5))add('<p class="phase">此資料集沒有 tTime，進場比較依嚴格早於成交時間的上一根 K 棒對齊。</p>');
    if(index===0&&!stale&&r.timeline)renderTimeline(card,r.timeline);
    let view='全部';
    const field=batch.config.field;
    if(index===0){
      const key='research.view.'+batch.key;view=G.ui(key,RS.state.cfg?.['result-view']||'總覽');if(!VIEWS.includes(view))view='總覽';
      const chips=add(`<div class="chips" role="group" aria-label="統計檢視">${VIEWS.map(v=>`<button type="button" class="chip" data-view="${esc(v)}" aria-pressed="${v===view}">${esc(v)}</button>`).join('')}</div>`);
      chips.addEventListener('click',e=>{const b=e.target.closest('[data-view]');if(b){G.setUi(key,b.dataset.view);RS.renderResults(true);}});
      add(`<p class="phase">${esc(field)} ≤ ${(+batch.config.threshold).toLocaleString('en-US',{minimumFractionDigits:5,maximumFractionDigits:5})}：${(+(r.ecdf||0)).toLocaleString('en-US',{minimumFractionDigits:5,maximumFractionDigits:5})}%</p>`);
    }
    let plots,tables;
    if(r.highlight){
      // 舊版 result_pair(300)：圖 380px 起、統計表 300px 起，放不下時統計表換到圖下方
      const pair=add('<div class="rs-pair rs-pair-fit"><div class="rs-col" style="flex:1 1 380px;min-width:min(380px,100%)"><p class="phase">依條件分組的典型價位變動</p><div class="rs-chart" data-h></div></div><div class="rs-col" style="flex:1 1 300px;min-width:min(300px,100%)"><table class="rs-stats"><thead><tr><th>統計項目</th><th>值</th></tr></thead><tbody></tbody></table></div></div>');
      RS.bars(pair.querySelector('[data-h]'),r.highlight.figure);
      pair.querySelector('tbody').innerHTML=r.highlight.stats.map(([a,b])=>`<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join('');
      const det=add('<details class="rs-group"><summary>逐筆交易與分析明細</summary><div class="rs-group-body"></div></details>');
      plots=tables=det.querySelector('.rs-group-body');
      det.addEventListener('toggle',()=>G.setUi('research.maeDetail',det.open));if(G.ui('research.maeDetail',false))det.open=true;
    }else if(view==='總覽'||(r.figures.length&&r.tables.length&&view==='全部')){
      // 與舊版 result_pair 相同：圖與表並排，表格放不下時整個移到圖的下方 (圖也因此變寬)，而不是出現橫向捲軸
      const pair=add('<div class="rs-pair rs-pair-fit"><div class="rs-col"></div><div class="rs-col"></div></div>');[plots,tables]=pair.children;
      const width=tableMinWidth(r.tables);
      plots.style.cssText='flex:1 1 380px;min-width:min(380px,100%)';
      tables.style.cssText=`flex:1 1 ${width}px;min-width:min(${width}px,100%)`;
    }else{plots=tables=card;}
    r.figures.forEach(f=>{
      if(view==='總覽'&&f.title.startsWith('ECDF'))return;
      if(!['全部','總覽'].includes(view)&&!f.title.startsWith(view))return;
      plots.insertAdjacentHTML('beforeend',`<div class="rs-fig"><h4>${esc(f.title)}${help(f.help)}<button type="button" class="icon-btn mini rs-expand" data-expand aria-pressed="false" title="放大檢視（Esc 還原）" aria-label="放大${esc(f.title)}">⤢</button></h4><div class="rs-chart"></div></div>`);
      const figBox=plots.lastElementChild;figBox._fig=f;
      RS.figure(figBox.querySelector('.rs-chart'),f);
    });
    r.tables.forEach(t=>{
      if(!['全部','總覽','describe'].includes(view))return;
      const wrap=document.createElement('div');wrap.className='rs-tbl';tables.append(wrap);
      wrap.insertAdjacentHTML('beforeend',`<h4>${esc(t.title)}${help(t.help)}</h4>`);
      if(!t.total){wrap.insertAdjacentHTML('beforeend','<p class="excl">目前沒有可用樣本。</p>');return;}
      wrap.append(table(t));
      const url=`/api/research/table.csv?id=${encodeURIComponent(batch.id)}&tool=${index}&table=${t.index}`;
      if(t.truncated)wrap.insertAdjacentHTML('beforeend',`<p class="phase">共 ${G.fmt(t.total)} 筆，畫面僅預覽前 1,000 筆，統計使用全部樣本。</p><a class="btn small rs-dl" href="${url}" download="research-${t.index}.csv">下載完整 ${esc(t.title)} CSV</a>`);
      else wrap.insertAdjacentHTML('beforeend',`<a class="btn small rs-dl" href="${url}" download="research-${t.index}.csv">下載 ${esc(t.title)} CSV</a>`);
    });
    for(const n of r.notes)add(`<p class="phase">${esc(n)}</p>`);
  }
  if(index===0){
    const det=document.createElement('details');det.className='rs-group';
    det.innerHTML=`<summary>取出本次篩選的原始欄位資料</summary><div class="rs-group-body"><p class="phase">包含本批分析的研究欄位、比較欄位、條件欄位與 high／low，只含套用母體與條件後的 K 棒。</p><a class="btn small rs-dl" href="/api/research/observations.csv?id=${encodeURIComponent(batch.id)}" download="research-observations.csv">下載篩選資料 CSV</a></div>`;
    el.append(det);
  }
  // 工具評分
  const s=batch.scores[index],sc=document.createElement('div');sc.className='card rs-score';
  sc.innerHTML=s.value===null?`<h3>工具評分</h3><p class="excl">N/A · ${esc(s.evidence)}</p>`
    :`<div class="rs-score-row"><b>${s.value.toFixed(1)}／100</b><div><h3>工具評分</h3><p class="phase">${esc(s.evidence)}</p><p class="phase">${RS.scoreLines(s).slice(1).map(esc).join(' · ')}</p></div></div>`;
  el.append(sc);
}
const help=text=>text?`<span class="rs-help" tabindex="0" data-tip="${esc(text)}" aria-label="說明">?</span>`:'';
document.addEventListener('mouseover',e=>{const box=document.getElementById('rsRight');const t=e.target.closest?.('[data-tip]');if(box&&t&&box.contains(t))G.showTip(esc(t.dataset.tip),e);});
document.addEventListener('mouseout',e=>{const box=document.getElementById('rsRight');const t=e.target.closest?.('[data-tip]');if(box&&t&&box.contains(t)&&!t.contains(e.relatedTarget))G.hideTip();});

function renderTimeline(card,data){
  card.insertAdjacentHTML('beforeend',`<p class="phase">全時段走勢共 ${G.fmt(data.total)} 根，圖上最多顯示 5,000 筆。</p>`);
  const box=document.createElement('div');box.className='rs-tl';card.append(box);
  box.innerHTML=`<div class="rs-tl-bar"><span class="rs-tl-title">${esc(data.field)} · 全時段走勢</span><button type="button" class="chip push" data-brush aria-pressed="false" title="開啟後在圖上拖曳選取時間範圍">框選區間</button></div><div class="rs-tl-host"></div><div class="rs-tl-apply" hidden></div>`;
  const host=box.querySelector('.rs-tl-host'),apply=box.querySelector('.rs-tl-apply'),toggle=box.querySelector('[data-brush]');
  const tl=RS.timeline(host,data,{onBrush:range=>{brushRange=range;
    if(!range){apply.hidden=true;return;}
    const a=RS.timeText(range[0]),b=RS.timeText(range[1]);apply.hidden=false;
    apply.innerHTML=`<span class="note">${esc(a)} ～ ${esc(b)}</span><button type="button" class="btn small primary">以框選區間更新統計</button>`;
    apply.querySelector('button').onclick=()=>RS.setRange(a,b);}});
  charts.push(tl);
  toggle.onclick=()=>{const on=toggle.getAttribute('aria-pressed')!=='true';toggle.setAttribute('aria-pressed',on);tl.brush(on);if(!on){apply.hidden=true;}};
}
}
