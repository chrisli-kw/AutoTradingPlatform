'use strict';
// ① 資料研究 & 分析 (Streamlit 版「欄位研究」)：左側三步驟設定，右側八項工具的批次結果
{
const G=window.GUI;
const RS=window.RS=window.RS||{};
const esc=G.esc;
// 從策略條件加入：研究頁的類別代號 → 策略類別名稱
const ST_CLASSES={open:'ExamineOpen',raise_position:'RaisePosition',stop_profit:'StopProfit',stop_loss:'StopLoss'};
const MODES=['直接分析原始欄位','自訂特徵／條件'];
const FORMATS=['Python','快速算式'];
const SAMPLES=['只分析研究欄位','加上條件篩選'];
const SCOPES=['區間內全部 K 棒','進場訊號 K 棒（去重）','選取交易時段（聯集）'];
const SOURCES=['使用頁首選取的回測','不使用交易紀錄'];
const PERIODS=['每月','每年','盤中時段'];
const HORIZONS=[1,3,5,10,20,30,60,120,240];
const LAGS=[0,1,2,3,5,10,20,60,120];
const NULL_OPS=['為空值','非空值'],EMPTY_OPS=['為空字串','非空字串'];
const ORDER_OPS=['等於','不等於','大於','大於等於','小於','小於等於','介於'],LIST_OPS=['屬於清單','不屬於清單'];
const TEXT_OPS=['等於','不等於','包含','不包含','開頭是','結尾是',...LIST_OPS,...EMPTY_OPS,...NULL_OPS];
const ops=kind=>kind==='str'?TEXT_OPS:kind==='bool'?['等於','不等於',...NULL_OPS]:[...ORDER_OPS,...(kind==='datetime'?[]:LIST_OPS),...NULL_OPS];
const uid=()=>Math.random().toString(16).slice(2)+Date.now().toString(16);
RS.TOOLS=['欄位分布與 describe','分位數與後續報酬','進場樣本比較','時間穩定性','相關性與落後分析','MAE／MFE 與持倉時間','滾動樣本外驗證','多欄位條件與後續報酬'];

const R=RS.state={shown:false,ctx:null,cfg:null,cond:null,chk:null,state:null,legacy:{},common:null,loading:false,error:'',
  runError:'',pollTimer:0,checkSeq:0,ace:null,prevNames:{},edited:false,applied:false};
const el=document.getElementById('pg-research');

// ------------------------------------------------------------------ 記住的值 (GUI.ui)；第一次使用時沿用 Streamlit 版記住的值
const cfgKey=()=>'research.cfg.'+R.ctx.key;
function setCfg(name,value,{render=false,check=false}={}){
  R.cfg[name]=value;G.setUi(cfgKey(),{...R.cfg});
  if(render)renderLeft();
  if(check)runCheck();
  else renderActions();
}
function saveCond(){G.setUi('research.cond.'+R.ctx.key,JSON.parse(JSON.stringify(R.cond)));}
const custom=()=>R.cfg.preparation===MODES[1];
const python=()=>R.cfg['feature-format']==='Python';
function sampleMode(){const v=R.cfg['sample-mode'];return SAMPLES.includes(v)?v:SAMPLES[(!python()||R.cfg.tool===RS.TOOLS[7])?1:0];}
const useConditions=()=>custom()&&sampleMode()===SAMPLES[1];
const fieldName=()=>custom()?'field-custom':'field';
function numeric(){return (R.chk&&R.chk.numeric)||R.ctx.numeric;}
function field(){const list=numeric(),v=R.cfg[fieldName()];return list.includes(v)?v:(list.includes('ATR')?'ATR':list[0]);}
function others(){const choices=numeric().filter(c=>c!==field());const v=R.cfg.others;return (Array.isArray(v)?v.filter(c=>choices.includes(c)):choices.slice(0,1)).slice(0,7);}
function selectedOnly(){const v=R.cfg['selected-only'];return typeof v==='boolean'?v:R.ctx.selected!==null;}

function defaults(ctx,legacy){
  const s=legacy||{};
  const quick=!!(s['feature-definitions']||s['custom-functions']);
  return {tool:s.tool,preparation:MODES[+(s.tool===RS.TOOLS[7])],'feature-format':FORMATS[+quick],
    'python-functions':'','python-assignments':'','custom-functions':'','feature-definitions':'',
    field:ctx.numeric.includes('ATR')?'ATR':ctx.numeric[0],scope:SCOPES[0],start:ctx.bounds[0],end:ctx.bounds[1],
    'record-source':SOURCES[0],bins:30,bandwidth:1,threshold:35,side:'多方',cost:0,horizons:[5,60,120],horizon:20,
    quantiles:5,folds:4,period:'每月',lags:[0,1,5,20],'score-minimum':30,'score-reference':.2};
}
function cleanLegacy(study){
  const out={};
  for(const [k,v] of Object.entries(study||{})){
    if((k==='start'||k==='end')&&(typeof v!=='string'||!v.trim()))continue;
    out[k]=v;
  }
  return out;
}
async function legacy(key){
  if(R.legacy[key]===undefined){try{R.legacy[key]=await G.api('/api/research/legacy?key='+encodeURIComponent(key));}catch(_){R.legacy[key]={};}}
  return R.legacy[key];
}

// ------------------------------------------------------------------ 載入
function params(){
  const c=R.common||{};
  const source=G.ui('research.source',c.research_kbar_source||'');
  const scale=source?G.ui('research.scale.'+source,c['research_kbar_scale-'+source]||''):'';
  const name=source&&scale?G.ui(`research.product.${source}.${scale}`,c[`research_kbar_product-${source}-${scale}`]||''):'';
  return {reference:G.ui('research.reference',c.research_reference_record||''),source,scale,name};
}
async function load(){
  R.loading=true;renderShell();
  if(R.common===null){const l=await legacy('');R.common=l.common||{};}
  const p=params();
  try{R.ctx=await G.api('/api/research/context?'+new URLSearchParams(p));R.error='';}
  catch(error){R.ctx=null;R.error=error.message;R.loading=false;renderShell();return;}
  const l=await legacy(R.ctx.key);
  const saved=G.ui('research.cfg.'+R.ctx.key,null);
  R.cfg={...defaults(R.ctx,l.study),...(saved||cleanLegacy(l.study))};
  const savedCond=G.ui('research.cond.'+R.ctx.key,null)||l.conditions||{};
  R.cond={rows:Array.isArray(savedCond.rows)?savedCond.rows.slice(0,20).filter(r=>r&&typeof r==='object').map(r=>({...r,id:r.id||uid()})):[],
    match:savedCond.match==='OR'?'OR':'AND',formula:typeof savedCond.formula==='string'?savedCond.formula:'',
    show_rows:savedCond.show_rows!==false,show_formula:savedCond.show_formula!==false,
    // 從策略條件加入：類別 (open…)、條件編號 (c1…)、加入方式 (replace／and／or)
    show_strategy:savedCond.show_strategy===true,st_class:ST_CLASSES[savedCond.st_class]?savedCond.st_class:'open',
    st_code:typeof savedCond.st_code==='string'?savedCond.st_code:'',st_mode:['replace','and','or'].includes(savedCond.st_mode)?savedCond.st_mode:'and'};
  if(!R.cond.rows.length)R.cond.rows=[{id:uid()}];
  R.chk=null;R.loading=false;
  if(!G.ui('research.weights.'+R.ctx.workspace_hash,null)&&l.weights)R.legacyWeights=l.weights;
  renderShell();
  await runCheck();
  await pollState(true);
}

// ------------------------------------------------------------------ 畫面骨架
function renderShell(){
  if(!el.dataset.built){
    el.innerHTML=`<section class="card rs-head" aria-label="資料集與回測紀錄"><div class="rs-market" id="rsMarket"></div><p class="excl" id="rsWarn" hidden></p></section>
      <div class="rs-main"><div class="rs-left" id="rsLeft"></div><section class="card rs-right" id="rsRight" aria-label="分析結果"></section></div>
      <dialog class="rs-dialog" id="rsExport" aria-label="策略變更預覽"></dialog>`;
    el.dataset.built='1';
    bindLeft();
    mountSplit();
  }
  const m=document.getElementById('rsMarket');
  if(R.loading&&!R.ctx){m.innerHTML='<span class="note">讀取 K 棒資料中…（第一次約需數秒）</span>';document.getElementById('rsLeft').innerHTML='';document.getElementById('rsRight').innerHTML='';return;}
  if(!R.ctx){m.innerHTML='';document.getElementById('rsLeft').innerHTML=`<section class="card"><p class="empty">${esc(R.error||'尚無資料')}</p><button class="btn small" type="button" data-act="reload">重新讀取</button></section>`;document.getElementById('rsRight').innerHTML='';return;}
  const x=R.ctx,sel=(id,label,options,value,fmt=v=>v)=>`<label class="rs-field"><span>${label}</span><select id="${id}">${options.map(o=>`<option value="${esc(o)}"${o===value?' selected':''}>${esc(fmt(o))}</option>`).join('')}</select></label>`;
  m.innerHTML=sel('rsSource','資料集',x.sources,x.source)+sel('rsScale','K 線週期',x.scales,x.scale)
    +(x.names.length?sel('rsName','商品',x.names,x.name):'')
    +`<label class="rs-field rs-ref"><span>回測紀錄</span><select id="rsRef">${x.references.map(r=>`<option value="${esc(r.id)}"${r.id===x.reference?' selected':''}>${esc(r.label)}</option>`).join('')}</select></label>`
    +`<span class="note rs-meta">${G.fmt(x.rows)} 根 K 棒 · ${G.fmt(x.records)} 筆交易${x.selected!==null?` · ③ 已勾選 ${G.fmt(x.selected)} 筆`:''}</span>`;
  const warn=document.getElementById('rsWarn');warn.hidden=!x.warning;warn.textContent=x.warning||'';
  renderLeft();RS.renderResults&&RS.renderResults();
}
document.addEventListener('change',e=>{
  const id=e.target.id;if(!['rsSource','rsScale','rsName','rsRef'].includes(id))return;
  const v=e.target.value,x=R.ctx;
  if(id==='rsSource')G.setUi('research.source',v);
  if(id==='rsScale')G.setUi('research.scale.'+x.source,v);
  if(id==='rsName')G.setUi(`research.product.${x.source}.${x.scale}`,v);
  if(id==='rsRef')G.setUi('research.reference',v);
  load();
});

// ------------------------------------------------------------------ 左右分隔線 (舊版 split_layout / splitter.js)
// 預設左 39%、左欄至少 240px、右欄至少 300px、間距 24px；拖曳或 ←→ (每次 12px) 調整，Home／雙擊恢復預設；
// 寬度不足 (或視窗窄於 780px) 時上下排列並隱藏分隔線。比例以 GUI.setUi('research.split') 記住
const SPLIT={ratio:.39,minLeft:240,minRight:300,gap:24,step:12};
function mountSplit(){
  const main=el.querySelector('.rs-main');if(!main||main.querySelector('.rs-split'))return;
  const handle=document.createElement('div');handle.className='rs-split';handle.tabIndex=0;
  handle.setAttribute('role','separator');handle.setAttribute('aria-orientation','vertical');
  handle.setAttribute('aria-label','設定與結果的分隔線（可拖曳或使用方向鍵，雙擊或 Home 恢復預設）');handle.title='拖曳調整左右寬度（←→ 微調，雙擊恢復預設）';
  main.append(handle);
  let ratio=+G.ui('research.split',SPLIT.ratio);if(!isFinite(ratio))ratio=SPLIT.ratio;
  let drag=null,raf=0;
  const apply=()=>{
    const width=main.clientWidth;
    if(width<SPLIT.minLeft+SPLIT.minRight+SPLIT.gap||window.innerWidth<780){main.classList.add('stacked');main.style.gridTemplateColumns='';handle.hidden=true;return;}
    main.classList.remove('stacked');handle.hidden=false;
    const usable=width-SPLIT.gap;
    ratio=Math.max(SPLIT.minLeft/usable,Math.min(ratio,1-SPLIT.minRight/usable));
    main.style.gridTemplateColumns=`minmax(0,${ratio}fr) minmax(0,${1-ratio}fr)`;
    handle.style.left=(usable*ratio+SPLIT.gap/2-6)+'px';
    handle.setAttribute('aria-valuemin','0');handle.setAttribute('aria-valuemax','100');handle.setAttribute('aria-valuenow',String(Math.round(ratio*100)));
  };
  let timer=0;const save=()=>{clearTimeout(timer);timer=setTimeout(()=>G.setUi('research.split',+ratio.toFixed(4)),250);};
  handle.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();handle.setPointerCapture(e.pointerId);
    drag={x:e.clientX,left:main.querySelector('.rs-left').getBoundingClientRect().width,width:main.clientWidth};document.body.classList.add('rs-dragging');});
  handle.addEventListener('pointermove',e=>{if(!drag)return;ratio=(drag.left+e.clientX-drag.x)/(drag.width-SPLIT.gap);if(!raf)raf=requestAnimationFrame(()=>{raf=0;apply();});});
  const finish=()=>{if(!drag)return;drag=null;document.body.classList.remove('rs-dragging');apply();save();};
  handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);
  handle.addEventListener('dblclick',()=>{ratio=SPLIT.ratio;apply();save();});
  handle.addEventListener('keydown',e=>{
    if(e.key==='Home'){e.preventDefault();ratio=SPLIT.ratio;apply();save();return;}
    if(!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();
    ratio+=(e.key==='ArrowRight'?SPLIT.step:-SPLIT.step)/(main.clientWidth-SPLIT.gap);apply();save();});
  new ResizeObserver(()=>{if(!drag)apply();}).observe(main);
  apply();
}

// ------------------------------------------------------------------ 小元件
const tipAttr=text=>text?` data-tip="${esc(text)}"`:'';
const help=text=>text?`<span class="rs-help" tabindex="0"${tipAttr(text)} aria-label="說明">?</span>`:'';
function radio(name,label,options,value,{hint=''}={}){
  return `<div class="rs-radio" role="radiogroup" aria-label="${esc(label)}"><span class="rs-lab">${esc(label)}${help(hint)}</span><div class="seg">${options.map(o=>`<button type="button" class="chip" data-radio="${esc(name)}" data-v="${esc(o)}" aria-pressed="${o===value}">${esc(o)}</button>`).join('')}</div></div>`;
}
function select(name,label,options,value,{hint='',fmt=v=>v,cls=''}={}){
  return `<label class="rs-field ${cls}"><span>${esc(label)}${help(hint)}</span><select data-cfg="${esc(name)}">${options.map(o=>`<option value="${esc(o)}"${String(o)===String(value)?' selected':''}>${esc(fmt(o))}</option>`).join('')}</select></label>`;
}
function number(name,label,value,{min='',max='',step='any',hint='',int=false}={}){
  return `<label class="rs-field"><span>${esc(label)}${help(hint)}</span><input type="number" data-cfg="${esc(name)}" data-num="1"${int?' data-int="1"':''} value="${esc(value)}" min="${min}" max="${max}" step="${step}"></label>`;
}
function slider(name,label,min,max,value,step,hint){
  return `<div class="rs-slider" data-slider="${esc(name)}" data-min="${min}" data-max="${max}" data-step="${step}"><span class="rs-lab">${esc(label)}${help(hint)}</span>
    <div class="rs-slide-row"><button type="button" class="icon-btn mini" data-step="-1" aria-label="減少${esc(label)}"${value<=min?' disabled':''}>−</button>
    <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" aria-label="${esc(label)}">
    <button type="button" class="icon-btn mini" data-step="1" aria-label="增加${esc(label)}"${value>=max?' disabled':''}>+</button>
    <input type="number" min="${min}" max="${max}" step="${step}" value="${value}" aria-label="${esc(label)}數值"></div></div>`;
}
function multi(name,label,options,values,{hint='',max=0,custom=false,placeholder='加入…'}={}){
  const rest=options.filter(o=>!values.map(String).includes(String(o)));
  const full=max&&values.length>=max;
  return `<div class="rs-multi" data-multi="${esc(name)}"><span class="rs-lab">${esc(label)}${help(hint)}</span><div class="rs-chips">
    ${values.map(v=>`<span class="rs-tag">${esc(v)}<button type="button" data-remove="${esc(v)}" aria-label="移除 ${esc(v)}">×</button></span>`).join('')}
    ${full?'':custom?`<input type="text" class="rs-add" list="rsList_${esc(name)}" placeholder="${esc(placeholder)}" aria-label="${esc(label)}"><datalist id="rsList_${esc(name)}">${rest.map(o=>`<option value="${esc(o)}">`).join('')}</datalist>`
      :`<select class="rs-add" aria-label="${esc(label)}"><option value="">${esc(placeholder)}</option>${rest.map(o=>`<option value="${esc(o)}">${esc(o)}</option>`).join('')}</select>`}
  </div></div>`;
}
function datetime(name,label,value,hint){
  return `<label class="rs-field rs-dt"><span>${esc(label)}${help(hint)}</span><span class="rs-dt-box"><input type="text" data-cfg="${esc(name)}" value="${esc(value)}" placeholder="YYYY/MM/DD HH:mm:ss" spellcheck="false">
    <button type="button" class="rs-cal" data-cal="${esc(name)}" aria-label="選擇${esc(label)}" title="選擇日期與時間"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="5" width="16" height="15" rx="2"/><path d="M8 3v4M16 3v4M4 10h16"/></svg></button>
    <input type="datetime-local" step="1" class="rs-cal-native" tabindex="-1" aria-hidden="true" data-native="${esc(name)}"></span></label>`;
}
const step=(n,label)=>`<div class="rs-step-head" role="heading" aria-level="3"><span>${n}</span>${esc(label)}</div>`;

// ------------------------------------------------------------------ 左側三步驟
function foldable(){return !!(R.state&&R.state.batch)||R.applied;}
function folded(){return foldable()&&G.ui('research.folded',R.common?.research_settings_folded??true)!==false;}
function renderLeft(){
  const left=document.getElementById('rsLeft');if(!left||!R.ctx||!R.cfg)return;
  if(R.ace){try{R.ace.destroy();}catch(_){}R.ace=null;}
  const hide=folded();
  left.innerHTML=`<section class="card rs-step" id="rsPrep"${hide?' hidden':''}>${renderPrep()}</section>
    <section class="card rs-step" id="rsSettings"${hide?' hidden':''}>${renderSettings()}</section>
    <section class="card rs-step" id="rsActions"></section>`;
  renderActions();
  mountFormula();
  loadStrategyConditions();
  updateCheck();
}
function renderPrep(){
  const c=R.cfg;let h=step(1,'準備資料')+radio('preparation','資料處理方式',MODES,c.preparation);
  if(!custom())h+='<p class="phase">在下一步選擇要分析的原始欄位。</p>';
  else{
    h+=radio('feature-format','特徵定義方式',FORMATS,c['feature-format'],{hint:'Python 可完整撰寫函數。快速算式可繼續使用已保存的算式。'});
    if(python()){
      h+=`<label class="rs-field rs-code"><span>自訂共用函數（Python）${help('使用本機 Python 執行你撰寫的函數。可直接使用 pd 和 np，或自行匯入已安裝的套件。')}</span><textarea data-cfg="python-functions" data-feature="1" rows="5" spellcheck="false" placeholder="${esc(R.ctx.python_example)}">${esc(c['python-functions'])}</textarea></label>`
        +`<label class="rs-field rs-code"><span>特徵指定式（Python）${help('每項特徵使用 df[欄位名稱] = 算式。按套用才會執行。')}</span><textarea data-cfg="python-assignments" data-feature="1" data-defs="1" rows="3" spellcheck="false" placeholder="df['z_diff_atr30'] = rolling_zscore(df, 'diff_atr30')">${esc(c['python-assignments'])}</textarea></label>`;
    }else{
      h+=`<label class="rs-field rs-code"><span>自訂共用函數${help('每行一個函數定義，可使用先前定義的函數。')}</span><textarea data-cfg="custom-functions" data-feature="1" rows="3" spellcheck="false" placeholder="z120(x) = rolling_zscore(x, 120)">${esc(c['custom-functions'])}</textarea></label>`
        +`<label class="rs-field rs-code"><span>衍生欄位${help('每行一個名稱 = 算式，可用前面已定義的欄位。')}</span><textarea data-cfg="feature-definitions" data-feature="1" data-defs="1" rows="3" spellcheck="false" placeholder="z_diff_atr30 = rolling_zscore(diff_atr30, 120)">${esc(c['feature-definitions'])}</textarea></label>`;
    }
    h+='<p class="excl rs-error" id="rsPrepError" hidden></p><p class="phase" id="rsNames"></p>';
    h+=radio('sample-mode','分析樣本',SAMPLES,sampleMode());
    if(useConditions())h+=renderFilters();
  }
  h+=`<div id="rsFieldBox">${fieldSelect()}</div>`;
  return h;
}
function fieldSelect(){
  return select(fieldName(),'研究欄位',numeric(),field(),{hint:'可以選擇原始數值欄位，或先在準備資料建立衍生欄位。'});
}
function renderSettings(){
  const c=R.cfg,x=R.ctx;
  let h=step(2,'設定各工具的分析參數')+'<p class="phase">套用一次會共用研究資料與設定，執行八種工具。</p>';
  h+=`<div class="rs-grid3">${select('scope','統計母體',SCOPES,SCOPES.includes(c.scope)?c.scope:SCOPES[0],{hint:'多筆交易時段取聯集；進場訊號依當次回測全部交易對齊並去重。'})}
    ${datetime('start','起始時間',c.start,'台北時間，包含該秒。可直接輸入完整日期時間，或點右側日曆一次選擇日期與時間。')}
    ${datetime('end','結束時間',c.end,'台北時間，包含該秒。可直接輸入完整日期時間，或點右側日曆一次選擇日期與時間。')}</div>`;
  h+=select('record-source','交易資料來源',SOURCES,SOURCES.includes(c['record-source'])?c['record-source']:SOURCES[0]);
  const group=(id,label,open,body)=>`<details class="rs-group" data-group="${id}"${G.ui('research.group.'+id,open)?' open':''}><summary>${esc(label)}</summary><div class="rs-group-body">${body}</div></details>`;
  h+=group('dist','欄位分布、describe 與進場比較',false,
    slider('bins','直方圖分箱數',5,100,clamp(+c.bins,5,100,30),1,'分箱越多越細，樣本較少時容易顯得鋸齒；此設定只影響直方圖顯示，不改變 describe。')
    +slider('bandwidth','KDE 頻寬倍率（Scott）',.25,3,clamp(+c.bandwidth,.25,3,1),.05,'以 Scott 頻寬乘上此倍率；小於 1 顯示更多局部起伏，大於 1 更平滑，不代表統計顯著性。')
    +number('threshold','ECDF 查詢門檻',c.threshold,{step:'0.00001',hint:'計算所選母體中，欄位值小於等於此門檻的比例。'}));
  h+=group('forward','後續報酬、分位數與樣本外驗證',true,
    `<div class="rs-grid2">${select('side','報酬方向',['多方','空方'],c.side,{hint:'與 short／long 資料集模式獨立。'})}${number('cost','來回總成本（bps）',c.cost,{min:0,max:10000,step:1,hint:'1 bps = 0.01%；手續費、稅與滑價的合計估計。'})}</div>`
    +multi('horizons','後續 K 棒數',HORIZONS,Array.isArray(c.horizons)?c.horizons:[5,60,120],{custom:true,placeholder:'選擇或輸入正整數，按 Enter 加入',hint:'可直接輸入自訂棒數（如 360、720），按 Enter 加入，並同時比較多個期間。以原始 K 棒列數計算；1T 的 60 根是 60 根交易分鐘棒，休市跳空不補棒。'})
    +number('horizon','穩定性與樣本外後續棒數',c.horizon,{min:1,max:10000,step:1,int:true,hint:'以原始 K 棒順序計算，目標棒完成時間不可超過結束時間。'})
    +slider('quantiles','分位組數',2,10,clamp(+c.quantiles,2,10,5),1,'依欄位數值把樣本近似等量分組；重複值多時實際組數可能減少。')
    +slider('folds','樣本外驗證輪數',2,8,clamp(+c.folds,2,8,4),1,'逐步擴大訓練窗，每輪驗證下一段資料；輪數多時每輪測試樣本較少。'));
  h+=group('time','時間穩定性、相關性與落後分析',false,
    select('period','時間分組',PERIODS,PERIODS.includes(c.period)?c.period:'每月',{hint:'比較不同期間的分位數；盤中分為 08:45–13:45 與其餘時段。'})
    +multi('others','比較欄位（最多 7 個）',numeric().filter(f=>f!==field()),others(),{max:7,placeholder:'加入欄位…',hint:'與主欄位一起計算 Spearman 矩陣；散佈圖與落後分析使用第一個比較欄位。'})
    +multi('lags','主欄位落後棒數',LAGS,Array.isArray(c.lags)?c.lags:[0,1,5,20],{placeholder:'加入棒數…',hint:'0 是同期，正數是較早的主欄位值與現在的比較欄位。棒數依未篩選的原始序列計算。'}));
  const disabled=x.selected===null||c['record-source']!==SOURCES[0];
  h+=group('mae','MAE／MFE 與持倉時間',false,
    `<label class="rs-check${disabled?' off':''}"${tipAttr('未勾選時使用指定回測的全部交易；勾選時使用「回測結果分析」頁所選交易。')}><input type="checkbox" data-cfg="selected-only"${selectedOnly()&&!disabled?' checked':''}${disabled?' disabled':''}> 只分析已勾選交易</label>
    <p class="phase">MAE／MFE 依交易進場時間與上方區間篩選，涵蓋完整持倉；不使用「統計母體」限制交易內 K 棒。</p>`);
  h+=group('score','評分取樣與滿分參考',false,
    `<div class="rs-grid2">${number('score-minimum','評分最低樣本數',c['score-minimum'],{min:3,step:1,int:true})}${number('score-reference','滿分參考差（百分點）',c['score-reference'],{min:.0001,step:'0.0001',hint:'報酬或風險差持平為半分，達正向參考差為滿分。'})}</div>`);
  return h;
}
function clamp(v,lo,hi,d){return isFinite(v)?Math.min(hi,Math.max(lo,v)):d;}

// ------------------------------------------------------------------ 條件篩選
function columns(){return (R.chk&&R.chk.columns)||[];}
function column(name){return columns().find(c=>c.name===name);}
function formulaActive(){return R.cond.show_formula&&R.cond.formula.trim();}
function rowsActive(){return R.cond.show_rows&&R.cond.rows.some(r=>r.value||r.choice||[...NULL_OPS,...EMPTY_OPS].includes(r.op));}
function renderFilters(){
  const m=R.cond,open=G.ui('research.filterOpen',null);
  const expanded=open!==null?open:(python()||formulaActive()||rowsActive());
  return `<details class="rs-filter" id="rsFilter"${expanded?' open':''}><summary>欄位條件篩選</summary><div class="rs-filter-body">
    <div class="rs-toggles"><label class="switch"${tipAttr('關閉後只套用手動算式。先前設定的下拉條件會保留，重新開啟即可繼續使用。')}><input type="checkbox" role="switch" data-cond="show_rows"${m.show_rows?' checked':''}><span aria-hidden="true"></span>使用下拉條件</label>
    <label class="switch"${tipAttr('關閉後保留現有算式，暫停使用這條條件。')}><input type="checkbox" role="switch" data-cond="show_formula"${m.show_formula?' checked':''}><span aria-hidden="true"></span>使用手動條件算式</label>
    <label class="switch"${tipAttr('從策略的 open、raise_position、stop_profit、stop_loss 條件 (c1、c2…) 轉成算式，加入手動條件算式。三個開關可同時開啟。')}><input type="checkbox" role="switch" data-cond="show_strategy"${m.show_strategy?' checked':''}><span aria-hidden="true"></span>從策略條件加入</label></div>
    ${m.show_strategy?renderStrategyBox():''}
    <div id="rsCondRows">${renderRows()}</div>
    ${m.show_formula?`<fieldset class="rs-formula" id="rsFormulaBox"><span class="rs-lab">手動條件算式${help('支援欄位、四則運算、比較、and／or／not，以及 min、max、sqrt、log、exp、rolling_zscore。算式視為一條條件，可與上方下拉條件一起使用。欄位優先採用完全相同的名稱，找不到 price 時會使用當根 K 棒的 close。')}</span>
      <div class="rs-ace" id="rsFormula"></div><div class="rs-formula-foot"><span class="note" id="rsFormulaHint">Ctrl+Enter 套用算式</span><button type="button" class="btn small" data-act="formula">套用算式</button></div></fieldset>`:''}
    <div class="rs-filter-foot"><p class="phase" id="rsCondCount"></p><button type="button" class="btn small" data-act="clear-cond">清除條件</button></div>
  </div></details>`;
}
function renderRows(){
  const m=R.cond;if(!m.show_rows)return '';
  const cols=columns(),names=cols.map(c=>c.name);
  let h='';
  if(m.rows.length>1||formulaActive())h+=`<div class="rs-radio"><span class="rs-lab">條件組合</span><div class="seg">${[['AND','全部符合（AND）'],['OR','任一符合（OR）']].map(([v,l])=>`<button type="button" class="chip" data-match="${v}" aria-pressed="${m.match===v}">${l}</button>`).join('')}</div></div>`;
  if(!cols.length)return h+'<p class="phase">讀取欄位中…</p>';
  m.rows.forEach((row,i)=>{
    let warn='';
    if(!names.includes(row.field)){if(row.field)warn=`<p class="excl warn">欄位 ${esc(row.field)} 不存在於目前資料，請重新選擇。</p>`;else row.field=names[0];}
    const col=column(row.field),kind=col?col.kind:'float',list=ops(kind),op=list.includes(row.op)?row.op:list[0];
    if(col)row.op=op;
    let value='';
    if(!col)value='';
    else if(op==='介於'){value=`<label class="rs-field"><span>下限</span><input type="text" data-row="${row.id}" data-attr="value" value="${esc(row.value??'')}" placeholder="${kind==='datetime'?'YYYY-MM-DD HH:mm:ss':''}"${kind==='datetime'?' data-date="time"':''} title="包含下限。"></label><label class="rs-field"><span>上限</span><input type="text" data-row="${row.id}" data-attr="upper" value="${esc(row.upper??'')}" placeholder="${kind==='datetime'?'YYYY-MM-DD HH:mm:ss':''}"${kind==='datetime'?' data-date="time"':''} title="包含上限；日期包含當天全部時間。"></label>`;}
    else if(![...NULL_OPS,...EMPTY_OPS].includes(op)){
      let cats=null;if(kind==='bool')cats=['true','false'];else if((kind==='str'||col.categories)&&['等於','不等於'].includes(op))cats=col.categories||[];
      if(cats){const cur=String(row.value??''),choices=[...new Set(['',...cats,...(cur?[cur]:[]),'自行輸入…'])],def=row.choice??cur;
        value=`<label class="rs-field"><span>條件值</span><select data-row="${row.id}" data-attr="choice">${choices.map(o=>`<option value="${esc(o)}"${o===(choices.includes(def)?def:'')?' selected':''}>${esc(o)}</option>`).join('')}</select></label>`;
        if(def==='自行輸入…')value+=`<label class="rs-field"><span>條件 ${i+1} 自訂值</span><input type="text" data-row="${row.id}" data-attr="value" value="${esc(cur)}"></label>`;}
      else value=`<label class="rs-field"><span>條件值</span><input type="text" data-row="${row.id}" data-attr="value" value="${esc(row.value??'')}" placeholder="${kind==='datetime'?'YYYY-MM-DD HH:mm:ss':'輸入條件值'}"${kind==='datetime'?' data-date="time"':''}></label>`;}
    else value='<span class="phase rs-noval">不需要條件值</span>';
    h+=`<div class="rs-cond-row">${warn}<label class="rs-field"><span>條件 ${i+1} 欄位</span><select data-row="${row.id}" data-attr="field">${names.includes(row.field)?'':'<option value="" selected></option>'}${names.map(n=>`<option value="${esc(n)}"${n===row.field?' selected':''}>${esc(n)}</option>`).join('')}</select></label>
      <label class="rs-field"${tipAttr('欄位型態：'+kind)}><span>運算子</span><select data-row="${row.id}" data-attr="op">${list.map(o=>`<option${o===op?' selected':''}>${esc(o)}</option>`).join('')}</select></label>
      <div class="rs-cond-val">${value}</div>
      <div class="rs-cond-act"><button type="button" class="icon-btn mini" data-add="${row.id}" title="新增條件（最多 20 條）"${m.rows.length>=20?' disabled':''}>＋</button><button type="button" class="icon-btn mini" data-del="${row.id}" title="刪除此條件">−</button></div></div>`;
  });
  return h;
}
// 實際套用的條件：與 render_filters 相同，未填值的列不計入
function appliedConditions(){
  if(!useConditions())return [];
  const m=R.cond,out=[];
  out.rowIds=[];  // 第 n 條套用的條件來自哪一列 (阻擋訊息「條件 n」跳到該列)；JSON 不會帶到這個屬性
  if(m.show_rows){
    const names=columns().map(c=>c.name);
    for(const row of m.rows){
      if(!row.field)continue;
      if(!names.includes(row.field)){if(names.length){out.push({field:row.field,op:row.op||'等於'});out.rowIds.push(row.id);}continue;}
      const kind=column(row.field).kind,list=ops(kind),op=list.includes(row.op)?row.op:list[0];
      const cond={field:row.field,op};
      if(op==='介於'){cond.value=row.value??'';cond.upper=row.upper??'';}
      else if(![...NULL_OPS,...EMPTY_OPS].includes(op)){
        let v=row.value??'';
        const col=column(row.field);
        const cats=kind==='bool'||((kind==='str'||col.categories)&&['等於','不等於'].includes(op));
        if(cats&&row.choice!==undefined&&row.choice!=='自行輸入…')v=row.choice;
        cond.value=v;
      }
      const needs=![...NULL_OPS,...EMPTY_OPS].includes(op);
      const val=kind==='str'?String(cond.value??''):String(cond.value??'').trim();
      if(needs&&(!val||(op==='介於'&&!String(cond.upper??'').trim())))continue;
      out.push(cond);out.rowIds.push(row.id);
    }
  }
  if(m.show_formula&&m.formula.trim()){out.push({expression:m.formula.trim()});out.rowIds.push('formula');}
  return out;
}
function mountFormula(){
  const box=document.getElementById('rsFormula');if(!box||!window.ace)return;
  ace.config.set('basePath','/vendor/ace');
  const ed=R.ace=G.aceZoomFix(ace.edit(box));
  ed.setOptions({showPrintMargin:false,tabSize:4,useSoftTabs:true,fontSize:'13px',highlightActiveLine:false,showGutter:false,minLines:3,maxLines:10,wrap:true,
    fontFamily:'ui-monospace,Consolas,"Cascadia Mono",monospace',placeholder:'ATR < std15 and (ATR * 3 < cum_high - price)'});
  ed.session.setMode('ace/mode/python');ed.session.setUseWorker(false);
  ed.setTheme(G.prefs.theme==='dark'?'ace/theme/tomorrow_night':'ace/theme/textmate');
  ed.setValue(R.cond.formula,1);
  ed.textInput.getElement().setAttribute('aria-label','手動條件算式');
  ed.commands.addCommand({name:'apply',bindKey:{win:'Ctrl-Enter',mac:'Command-Enter'},exec:()=>applyFormula(true)});
  ed.on('blur',()=>applyFormula(false));
  ed.on('change',()=>{const hint=document.getElementById('rsFormulaHint');if(hint)hint.textContent=ed.getValue()!==R.cond.formula?'尚未套用 · Ctrl+Enter 套用算式':'Ctrl+Enter 套用算式';});
}
function applyFormula(explicit=true){
  if(!R.ace)return;const v=R.ace.getValue(),hint=document.getElementById('rsFormulaHint');
  if(v.length>8000){if(hint)hint.textContent='算式最多 8,000 字元';if(explicit)G.focusField('#rsFormula','條件算式最多 8,000 個字元。');return false;}
  if(v===R.cond.formula)return;
  R.cond.formula=v;saveCond();if(hint)hint.textContent='Ctrl+Enter 套用算式';
  const rows=document.getElementById('rsCondRows');if(rows)rows.innerHTML=renderRows();
  runCheck();
}

// ------------------------------------------------------------------ 從策略條件加入
// 讀編輯器目前的策略類別 (含未存檔修改)，由後端把 check() 裡回傳 ('cN', True) 的條件轉成算式
const ST_MODES=[['replace','取代目前算式'],['and','以 AND 加入'],['or','以 OR 加入']];
let stData={key:'',conditions:[],error:'',loading:false};
function renderStrategyBox(){
  const m=R.cond;
  return `<fieldset class="rs-formula rs-strat" id="rsStratBox"><span class="rs-lab">從策略條件加入${help('選擇策略類別與條件編號，轉成算式後加入下方的手動條件算式 (會自動開啟)。區域變數會代入、trade.get 的別名換回欄位名稱，類別開頭回傳 (\'\', False) 的排除條件以 not (...) 加上。策略執行時才有的值 (args、reasons…) 無法轉換，會列在警告中請手動修改。')}</span>
    <div class="rs-strat-row">
      <label class="rs-field"><span>類別</span><select data-st="st_class">${Object.entries(ST_CLASSES).map(([k,c])=>`<option value="${k}"${k===m.st_class?' selected':''}>${k} (${c})</option>`).join('')}</select></label>
      <label class="rs-field"><span>條件</span><select data-st="st_code" id="rsStCode"><option>讀取中…</option></select></label>
      <label class="rs-field"><span>加入方式</span><select data-st="st_mode">${ST_MODES.map(([k,l])=>`<option value="${k}"${k===m.st_mode?' selected':''}>${l}</option>`).join('')}</select></label>
      <button type="button" class="btn small" data-act="st-add" id="rsStAdd" disabled>加入</button>
    </div>
    <pre class="rs-strat-pre" id="rsStPre" hidden></pre><div id="rsStWarn"></div></fieldset>`;
}
async function loadStrategyConditions(){
  if(!document.getElementById('rsStratBox'))return;
  const cls=ST_CLASSES[R.cond.st_class];
  let classes=G.editor.classes();
  if(typeof classes[cls]!=='string'){try{classes=(await G.api('/api/bt/strategy')).classes||{};}catch(_){classes={};}}
  const source=classes[cls]||'',names=columns().map(c=>c.name),key=cls+'|'+source+'|'+names.join(',');
  if(key===stData.key&&!stData.loading){renderStrategyPreview();return;}
  stData={key,conditions:[],error:'',loading:true};renderStrategyPreview();
  if(!source){stData={key,conditions:[],error:`策略腳本沒有 ${cls} 類別。`,loading:false};renderStrategyPreview();return;}
  try{const r=await G.api('/api/research/strategy-conditions',{method:'POST',body:{source,columns:names}});
    if(stData.key===key)stData={key,conditions:r.conditions||[],error:(r.conditions||[]).length?'':`${cls} 沒有回傳 ('cN', True) 的條件。`,loading:false};}
  catch(error){if(stData.key===key)stData={key,conditions:[],error:error.message,loading:false};}
  renderStrategyPreview();
}
function currentStrategyCondition(){return stData.conditions.find(c=>c.code===R.cond.st_code)||stData.conditions[0]||null;}
function renderStrategyPreview(){
  const sel=document.getElementById('rsStCode'),pre=document.getElementById('rsStPre'),warn=document.getElementById('rsStWarn'),btn=document.getElementById('rsStAdd');
  if(!sel)return;
  if(stData.loading){sel.innerHTML='<option>讀取中…</option>';pre.hidden=true;warn.innerHTML='';btn.disabled=true;return;}
  const cur=currentStrategyCondition();
  sel.innerHTML=stData.conditions.length?stData.conditions.map(c=>`<option value="${esc(c.code)}"${cur&&c.code===cur.code?' selected':''}>${esc(c.code)}${c.warnings.length?' ⚠':''}</option>`).join(''):'<option value="">—</option>';
  btn.disabled=!cur;pre.hidden=!cur;pre.textContent=cur?cur.expression:'';
  warn.innerHTML=stData.error?`<p class="excl warn">${esc(stData.error)}</p>`
    :cur&&cur.warnings.length?`<p class="excl warn">加入後需要修改：研究資料沒有下列值<br>${cur.warnings.map(w=>'• '+esc(w)).join('<br>')}</p>`:'';
}
function addStrategyCondition(){
  const cur=currentStrategyCondition();if(!cur)return;
  const old=(R.ace?R.ace.getValue():R.cond.formula).trim(),mode=R.cond.st_mode;
  R.cond.formula=!old||mode==='replace'?cur.expression:`(\n${old}\n) ${mode} (\n${cur.expression}\n)`;
  R.cond.show_formula=true;saveCond();renderLeft();runCheck();
  G.toast(`已加入 ${R.cond.st_class} ${cur.code} 的條件${cur.warnings.length?'，請修改標示的部分':''}`,!!cur.warnings.length);
}

// ------------------------------------------------------------------ 即時檢查 (衍生欄位、條件筆數)
function prepSpec(){
  const c=R.cfg;
  return python()?{custom:custom(),format:'Python',functions:c['python-functions']||'',assignments:c['python-assignments']||''}
    :{custom:custom(),format:'快速算式',functions:c['custom-functions']||'',assignments:c['feature-definitions']||''};
}
function contextParams(){const x=R.ctx;return {reference:x.reference,source:x.source,scale:x.scale,name:x.name};}
async function runCheck(){
  if(!R.ctx)return;
  const seq=++R.checkSeq;
  const body={context:contextParams(),prep:prepSpec(),use_conditions:useConditions(),conditions:appliedConditions(),match:R.cond.match};
  let chk;
  try{chk=await G.api('/api/research/check',{method:'POST',body});}catch(error){chk={error:error.message,names:[],numeric:R.ctx.numeric,columns:[]};}
  if(seq!==R.checkSeq)return;
  const before=JSON.stringify(columns().map(c=>c.name));
  R.chk=chk;
  // 新增衍生欄位後自動選取 (與原版相同：剛改過定義且有新欄位，或目前欄位不存在)
  if(custom()&&chk.names&&chk.names.length&&!chk.error){
    const fmt=R.cfg['feature-format'],prev=R.prevNames[fmt]||[],fresh=chk.names.filter(n=>!prev.includes(n));
    const chosen=R.cfg['field-custom'];
    if((R.edited&&fresh.length)||!chk.numeric.includes(chosen)){R.cfg['field-custom']=(fresh.length?fresh:chk.names).at(-1);G.setUi(cfgKey(),{...R.cfg});}
    R.prevNames[fmt]=chk.names;
  }
  R.edited=false;
  // 條件算式更新後，下拉條件也要拿到新欄位；重新取得條件後才知道套用的條件
  if(JSON.stringify(columns().map(c=>c.name))!==before){
    const rows=document.getElementById('rsCondRows');
    if(rows&&!rows.contains(document.activeElement))rows.innerHTML=renderRows();
    if(useConditions()){const again=JSON.stringify(appliedConditions())!==JSON.stringify(body.conditions);if(again){runCheck();return;}}
  }
  updateCheck();
}
function updateCheck(){
  const chk=R.chk;
  const err=document.getElementById('rsPrepError'),names=document.getElementById('rsNames');
  if(err){err.hidden=!chk?.error;err.textContent=chk?.error||'';}
  if(names)names.textContent=chk&&chk.names&&chk.names.length&&!chk.error?'衍生欄位：'+chk.names.join('、'):'';
  const fb=document.getElementById('rsFieldBox');
  if(fb&&!fb.contains(document.activeElement))fb.innerHTML=fieldSelect();
  const count=document.getElementById('rsCondCount');
  if(count){const k=chk?.condition;count.classList.toggle('bad',!!k?.error);
    count.textContent=!k?'':k.error?k.error:`條件篩選：${G.fmt(k.matched)} / ${G.fmt(k.total)} 筆 · ${k.count} 個條件 · ${k.match}`;}
  renderActions();
  RS.renderResults&&RS.renderResults();
}

// ------------------------------------------------------------------ 步驟 3
function eligible(){const chk=R.chk;return !!(chk&&!chk.error&&custom()&&chk.names.includes(field())&&(!chk.python||chk.ready));}
function needsPythonInput(){return custom()&&python()&&!(R.chk?.names||[]).length&&!appliedConditions().length;}
function renderActions(){
  const box=document.getElementById('rsActions');if(!box||!R.cfg)return;
  const batch=R.state?.batch,c=R.cfg,f=field();
  let h=step(3,'套用並查看結果');
  if(foldable()){
    h+=`<label class="switch"${tipAttr('收合後只顯示設定摘要，結果有更多空間；展開可修改步驟 1、2。')}><input type="checkbox" role="switch" data-act="fold"${folded()?' checked':''}><span aria-hidden="true"></span>收合設定</label>`;
    if(folded()){
      const scope=SCOPES.includes(c.scope)?c.scope:SCOPES[0];
      h+=`<div class="rs-summary"><details class="menu-pop rs-quick"><summary class="chip"${tipAttr('換一個研究欄位；其他設定保持不變。')}>欄位 <b>${esc(f)}</b></summary><div class="pop">${fieldSelect()}</div></details>
        <button type="button" class="chip" data-act="unfold"${tipAttr('展開設定修改')}>母體 <b>${esc(scope)}</b></button>
        <button type="button" class="chip" data-act="unfold"${tipAttr('展開設定修改')}>區間 <b>${esc(c.start)} ～ ${esc(c.end)}</b></button>
        <button type="button" class="chip" data-act="unfold"${tipAttr('展開設定修改')}>交易 <b>${c['record-source']===SOURCES[1]?'不使用':'頁首選取的回測'}</b></button></div>`;
    }
    const recent=R.state?.recent||[];
    if(batch&&recent.length){
      h+=`<div class="rs-recent"><p class="phase">最近分析 · 點一下切回結果，不必重跑</p><div class="chips"><button type="button" class="chip" aria-pressed="true" disabled>${esc(RS.batchLabel(batch))}</button>
        ${recent.map(b=>`<button type="button" class="chip" data-restore="${esc(b.id)}">${esc(RS.batchLabel(b))}</button>`).join('')}</div></div>`;
    }
  }
  const running=R.state?.job?.state==='running';
  const ok=eligible(),conds=appliedConditions().length;
  const helpText=ok?(python()?'預覽並儲存本批 Python 函數與特徵指定式。':'預覽並儲存此欄位與依賴。'):'輸入並套用特徵指定式，再選取要加入的研究欄位。';
  h+=`<div class="rs-act-row"><div class="rs-act-text"><p class="phase">${batch?`上次分析完成 · 目前欄位 ${esc(f)}`:`目前分析欄位：${esc(f)}`}</p>
    ${needsPythonInput()?'<p class="phase">請輸入特徵指定式，或切換至條件篩選並輸入條件。</p>':''}
    ${!ok?`<p class="phase">${esc(helpText)}</p>`:''}</div>
    <button type="button" class="btn" data-act="export"${ok?'':' disabled'}${tipAttr(helpText)}>加入交易策略</button>
    ${(ok||conds)?`<button type="button" class="btn" data-act="validation"${tipAttr('把研究欄位與條件帶到「策略驗證」做參數測試。')}>帶入策略驗證</button>`:''}
    <button type="button" class="btn primary" data-act="run"${needsPythonInput()||running?' disabled':''}${tipAttr('執行自訂特徵，並套用目前時間、統計母體與工具設定。')}>${running?'分析中…':'套用區間並分析'}</button></div>`;
  if(R.runError)h+=`<p class="excl rs-error">${esc(R.runError)}</p>`;
  box.innerHTML=h;
}

// ------------------------------------------------------------------ 批次分析
function settings(){
  const c=R.cfg;
  return {scope:SCOPES.includes(c.scope)?c.scope:SCOPES[0],start:String(c.start??''),end:String(c.end??''),record_source:c['record-source'],
    bins:+c.bins,bandwidth:+c.bandwidth,threshold:+c.threshold,side:c.side,cost:+c.cost,horizons:(Array.isArray(c.horizons)?c.horizons:[]).map(String),
    horizon:+c.horizon,quantiles:+c.quantiles,folds:+c.folds,period:c.period,others:others(),lags:(Array.isArray(c.lags)?c.lags:[]).map(Number),
    selected_only:selectedOnly(),score_minimum:+c['score-minimum'],score_reference:+c['score-reference']};
}
function runBody(){
  const body={context:contextParams(),prep:prepSpec(),use_conditions:useConditions(),conditions:appliedConditions(),match:R.cond.match,field:field(),settings:settings()};
  body.signature=JSON.stringify([body,R.ctx.selected_ids]);
  return body;
}
// 阻擋訊息 → 對應欄位 (前端檢查與後端 ValueError 的訊息)。回傳 CSS 選擇器；找不到對應欄位時回傳 null
const FUNCTIONS='[data-cfg="python-functions"],[data-cfg="custom-functions"]';
const ASSIGNMENTS='[data-cfg="python-assignments"],[data-cfg="feature-definitions"]';
const FIELD='select[data-cfg="field"],select[data-cfg="field-custom"]';
const rowSel=(id,attrs)=>attrs.map(a=>`[data-row="${CSS.escape(String(id))}"][data-attr="${a}"]`).find(s=>document.querySelector(s))||null;
function blockTarget(message){
  const m=String(message||'');
  // 步驟 1：自訂特徵 (Python／快速算式)
  if(/^(無法分析：)?(無法建立衍生欄位|自訂特徵執行失敗)/.test(m))return /自訂函數|自訂共用函數|def 定義|import/.test(m)?FUNCTIONS:ASSIGNMENTS;
  if(/輸入並套用特徵指定式，再選取要加入的研究欄位/.test(m))return (R.chk?.names||[]).length?FIELD:ASSIGNMENTS;
  if(/特徵指定式/.test(m))return ASSIGNMENTS;
  if(/請選擇研究欄位|需要可匯出的研究欄位或條件/.test(m))return FIELD;
  // 步驟 2：分析參數
  if(/後續 K 棒數/.test(m))return '[data-multi="horizons"] .rs-add';
  if(/起始時間不可晚於結束時間/.test(m))return '[data-cfg="start"]';
  if(/起訖時間/.test(m))return parseDt(R.cfg?.start)?'[data-cfg="end"]':'[data-cfg="start"]';
  if(/請先在左側選取交易/.test(m))return 'select[data-cfg="scope"]';
  // 條件篩選：「條件 n（欄位）：…」指向第 n 條套用的條件；算式錯誤指向手動條件算式
  const nth=/條件 (\d+)[：（(]/.exec(m);
  if(nth){const id=(R.lastRowIds||appliedConditions().rowIds)[+nth[1]-1];
    if(id==='formula')return '#rsFormula';
    if(id!==undefined)return rowSel(id,/找不到欄位/.test(m)?['field']:/不支援/.test(m)?['op']:['value','choice','field']);}
  const missing=/不存在的篩選欄位：(.+)$/.exec(m);
  if(missing){const row=R.cond.rows.find(r=>r.field===missing[1].trim());return row?rowSel(row.id,['field']):'#rsFilter';}
  if(/條件組合/.test(m))return '[data-match]';
  if(/算式|rolling_zscore|只支援欄位|常數必須|條件必須是比較式|算術運算|條件運算失敗|找不到唯一對應的欄位|參數數量/.test(m))return document.getElementById('rsFormula')?'#rsFormula':'#rsFilter';
  // 頁首：資料集與商品
  if(/此資料集沒有對應商品資料/.test(m))return '#rsName';
  return null;
}
// 展開收合的設定，再交給 GUI.focusField：展開 details、捲到中央、框出並聚焦
function jumpTo(message){
  const target=blockTarget(message);
  if(!target)return false;
  if(folded()&&target!=='#rsName'){G.setUi('research.folded',false);renderLeft();}
  return G.focusField(target,message);
}
RS.jumpTo=jumpTo;
RS.signature=()=>R.ctx&&R.cfg?runBody().signature:'';
RS.run=async()=>{
  if(R.ace&&applyFormula(true)===false)return;
  R.runError='';R.applied=true;G.setUi('research.folded',true);
  R.lastRowIds=appliedConditions().rowIds;
  try{await G.api('/api/research/run',{method:'POST',body:runBody()});}
  catch(error){R.runError=error.message;renderActions();jumpTo(error.message);return;}
  await pollState(true);renderLeft();
};
async function pollState(force){
  clearTimeout(R.pollTimer);
  try{R.state=await G.api('/api/research/state');}catch(_){R.pollTimer=setTimeout(pollState,3000);return;}
  const job=R.state.job||{};
  navStatus();
  const was=R.lastJob,now=(job.state||'')+':'+(job.id||'');R.lastJob=now;
  if(was!==undefined&&was!==now&&job.state!=='running'){R.runError=job.state==='error'?(job.error||''):'';renderLeft();if(R.runError)jumpTo(R.runError);}
  RS.renderResults&&RS.renderResults();
  if(job.state==='running')R.pollTimer=setTimeout(pollState,600);
  else renderActions();
}
function navStatus(){const b=R.state?.batch;document.getElementById('navResearch').textContent=b&&b.config.field?`欄位 ${b.config.field}`:'';}
RS.restore=async id=>{
  try{R.state=await G.api('/api/research/restore',{method:'POST',body:{id}});}catch(error){G.toast(error.message,true);return;}
  const b=R.state.batch;if(b&&R.cfg){R.cfg[fieldName()]=b.config.field;G.setUi(cfgKey(),{...R.cfg});}
  navStatus();renderLeft();RS.renderResults&&RS.renderResults();
};
RS.setRange=(start,end)=>{R.cfg.start=start;R.cfg.end=end;G.setUi(cfgKey(),{...R.cfg});renderLeft();RS.run();};

// ------------------------------------------------------------------ 事件
function bindLeft(){
  el.addEventListener('click',e=>{
    const t=e.target.closest('button,[data-act]');if(!t||!el.contains(t))return;
    if(t.dataset.radio){const name=t.dataset.radio,v=t.dataset.v;
      if(name==='preparation'||name==='feature-format'||name==='sample-mode'){R.cfg[name]=v;G.setUi(cfgKey(),{...R.cfg});renderLeft();runCheck();}
      return;}
    if(t.dataset.match){R.cond.match=t.dataset.match;saveCond();document.getElementById('rsCondRows').innerHTML=renderRows();runCheck();return;}
    if(t.dataset.add){const i=R.cond.rows.findIndex(r=>r.id===t.dataset.add);if(R.cond.rows.length<20)R.cond.rows.splice(i+1,0,{id:uid()});saveCond();document.getElementById('rsCondRows').innerHTML=renderRows();return;}
    if(t.dataset.del){R.cond.rows=R.cond.rows.filter(r=>r.id!==t.dataset.del);if(!R.cond.rows.length)R.cond.rows=[{id:uid()}];saveCond();document.getElementById('rsCondRows').innerHTML=renderRows();runCheck();return;}
    if(t.dataset.remove!==undefined){const box=t.closest('[data-multi]'),name=box.dataset.multi;
      const cur=name==='others'?others():(R.cfg[name]||[]);setCfg(name,cur.filter(v=>String(v)!==t.dataset.remove));renderSettingsOnly();return;}
    if(t.dataset.step){const box=t.closest('[data-slider]');sliderSet(box,+box.querySelector('input[type=range]').value+(+t.dataset.step)*(+box.dataset.step));return;}
    if(t.dataset.cal){const n=t.parentElement.querySelector('.rs-cal-native');const v=parseDt(R.cfg[t.dataset.cal]);if(v)n.value=v;try{n.showPicker();}catch(_){n.focus();}return;}
    if(t.dataset.restore){RS.restore(t.dataset.restore);return;}
    const act=t.dataset.act;
    if(act==='reload')load();
    else if(act==='run')RS.run();
    else if(act==='formula')applyFormula(true);
    else if(act==='clear-cond'){const m=R.cond;R.cond={rows:[{id:uid()}],match:'AND',formula:'',show_rows:m.show_rows,show_formula:m.show_formula,
      show_strategy:m.show_strategy,st_class:m.st_class,st_code:m.st_code,st_mode:m.st_mode};saveCond();renderLeft();runCheck();}
    else if(act==='st-add')addStrategyCondition();
    else if(act==='unfold'){G.setUi('research.folded',false);renderLeft();}
    else if(act==='export')openExport();
    else if(act==='validation')toValidation();
  });
  el.addEventListener('change',e=>{
    const t=e.target;
    if(t.dataset.act==='fold'){G.setUi('research.folded',t.checked);renderLeft();return;}
    if(t.dataset.cond){R.cond[t.dataset.cond]=t.checked;saveCond();renderLeft();runCheck();return;}
    if(t.dataset.st){R.cond[t.dataset.st]=t.value;saveCond();if(t.dataset.st==='st_class'){R.cond.st_code='';loadStrategyConditions();}else renderStrategyPreview();return;}
    if(t.dataset.row){const row=R.cond.rows.find(r=>r.id===t.dataset.row);if(!row)return;const a=t.dataset.attr;row[a]=t.value;
      if(a==='choice'&&t.value!=='自行輸入…')row.value=t.value;
      if(a==='field'){for(const k of ['op','value','upper','choice'])delete row[k];}
      saveCond();if(a==='field'||a==='op'||a==='choice')document.getElementById('rsCondRows').innerHTML=renderRows();runCheck();return;}
    if(t.dataset.native){const v=t.value;if(v){const d=v.replace('T',' ').replace(/-/g,'/');setCfg(t.dataset.native,d.length===16?d+':00':d);renderSettingsOnly();}return;}
    if(t.matches('.rs-add')){const box=t.closest('[data-multi]'),name=box.dataset.multi;addMulti(name,t.value);return;}
    if(t.closest('[data-slider]')){sliderSet(t.closest('[data-slider]'),+t.value);return;}
    const name=t.dataset.cfg;if(!name)return;
    let v=t.type==='checkbox'?t.checked:t.value;
    if(t.dataset.num){
      // 與舊版 number_input 相同：空白、超出範圍或整數欄位填小數時不套用，還原原值並跳回該欄位
      const raw=t.value.trim(),n=+raw,lo=t.min===''?-Infinity:+t.min,hi=t.max===''?Infinity:+t.max,int=!!t.dataset.int;
      if(raw===''||!isFinite(n)||n<lo||n>hi||(int&&!Number.isInteger(n))){
        const label=t.closest('.rs-field')?.querySelector('span')?.textContent.replace('?','').trim()||'此欄位';
        const range=isFinite(lo)&&isFinite(hi)?`${G.fmt(lo)}～${G.fmt(hi)} 的`:isFinite(lo)?`大於等於 ${lo} 的`:'';
        t.value=R.cfg[name]??'';
        G.focusField(t,`${label}請輸入 ${range}${int?'整數':'數值'}。`);return;}
      v=n;}
    if(t.dataset.feature){R.cfg[name]=v;if(t.dataset.defs)R.edited=true;G.setUi(cfgKey(),{...R.cfg});runCheck();return;}
    if(name==='field'||name==='field-custom'){R.cfg[name]=v;G.setUi(cfgKey(),{...R.cfg});document.querySelectorAll('.rs-quick').forEach(d=>d.open=false);renderLeft();return;}
    setCfg(name,v);
    if(['record-source','scope'].includes(name))renderSettingsOnly();
  });
  el.addEventListener('keydown',e=>{
    if(e.key==='Enter'&&e.target.matches('input.rs-add')){e.preventDefault();addMulti(e.target.closest('[data-multi]').dataset.multi,e.target.value);}
  });
  el.addEventListener('input',e=>{if(e.target.type==='range'){const box=e.target.closest('[data-slider]');box.querySelector('input[type=number]').value=e.target.value;}});
  el.addEventListener('toggle',e=>{const d=e.target;if(d.dataset?.group)G.setUi('research.group.'+d.dataset.group,d.open);if(d.id==='rsFilter')G.setUi('research.filterOpen',d.open);},true);
  // 說明提示
  el.addEventListener('mouseover',e=>{const t=e.target.closest('[data-tip]');if(t&&el.contains(t))G.showTip(esc(t.dataset.tip).replace(/\n/g,'<br>'),e);});
  el.addEventListener('mousemove',e=>{if(e.target.closest('[data-tip]'))G.moveTip(e);});
  el.addEventListener('mouseout',e=>{const t=e.target.closest('[data-tip]');if(t&&!t.contains(e.relatedTarget))G.hideTip();});
}
function renderSettingsOnly(){const s=document.getElementById('rsSettings');if(s){const open=s.hidden;s.innerHTML=renderSettings();s.hidden=open;}renderActions();}
function sliderSet(box,v){const name=box.dataset.slider,lo=+box.dataset.min,hi=+box.dataset.max,st=+box.dataset.step;
  if(!isFinite(v))return;v=Math.min(hi,Math.max(lo,Math.round(v/st)*st));v=+v.toFixed(8);setCfg(name,v);renderSettingsOnly();}
function addMulti(name,raw){
  const v=String(raw??'').trim();if(!v)return;
  if(name==='horizons'){const cur=(R.cfg.horizons||[]).map(String);if(!cur.includes(v))setCfg('horizons',[...(R.cfg.horizons||[]),/^\d+$/.test(v)?+v:v]);}
  else if(name==='lags'){const cur=(R.cfg.lags||[]).map(Number);if(!cur.includes(+v))setCfg('lags',[...cur,+v]);}
  else if(name==='others'){const cur=others();if(!cur.includes(v)&&cur.length<7)setCfg('others',[...cur,v]);}
  renderSettingsOnly();
}
function parseDt(text){const m=/^(\d{4})[\/-](\d{1,2})[\/-](\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$/.exec(String(text||'').trim());
  if(!m)return '';const p=v=>String(v||0).padStart(2,'0');return `${m[1]}-${p(m[2])}-${p(m[3])}T${p(m[4])}:${p(m[5])}:${p(m[6])}`;}

// ------------------------------------------------------------------ 加入交易策略
function editorDraft(){
  // 編輯器載入過就用它的草稿；否則用編輯器暫存在瀏覽器的未儲存修改
  if(G.strategy){const drafts=G.editor.classes();return {text:drafts.StrategyConfig,path:G.strategy.path,hash:G.strategy.hash,live:true};}
  try{const d=JSON.parse(localStorage.getItem('gui-ws-draft')||'null');if(d&&typeof d.classes?.StrategyConfig==='string')return {text:d.classes.StrategyConfig,path:d.path,hash:d.hash,live:false};}catch(_){}
  return null;
}
async function openExport(){
  const dlg=document.getElementById('rsExport');
  const draft=editorDraft();
  dlg.innerHTML=`<div class="rs-dlg-head"><h2>策略變更預覽</h2><button type="button" class="icon-btn" data-close aria-label="關閉"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div><p class="phase">產生預覽中…</p>`;
  dlg.querySelector('[data-close]').onclick=()=>dlg.close();
  if(!dlg.open)dlg.showModal();
  let p;
  try{p=await G.api('/api/research/export/preview',{method:'POST',body:{context:contextParams(),prep:prepSpec(),field:field(),
    draft:draft?.text??null,draft_path:draft?.path??null,draft_hash:draft?.hash??null}});}
  catch(error){
    // 欄位造成的阻擋：關閉對話框並跳到該欄位；其他錯誤留在對話框
    if(blockTarget(error.message)){dlg.close();jumpTo(error.message);return;}
    dlg.querySelector('.phase').outerHTML=`<p class="excl rs-error">${esc(error.message)}</p>`;return;}
  dlg.innerHTML=`<div class="rs-dlg-head"><h2>策略變更預覽</h2><button type="button" class="icon-btn" data-close aria-label="關閉"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div>
    <p class="phase">${esc(p.caption)}</p>
    <details class="rs-group"><summary>目前的 StrategyConfig 草稿（唯讀）</summary><div class="rs-ace rs-ace-ro" id="rsDraftView"></div></details>
    ${p.includes_draft?'<p class="phase">此預覽也包含 StrategyConfig 裡尚未儲存的變更。</p>':''}${p.note?`<p class="excl warn">${esc(p.note)}</p>`:''}
    <pre class="rs-diff" tabindex="0">${diffHtml(p.diff)}</pre>
    <div class="rs-dlg-foot"><span class="excl rs-error" id="rsExportErr" hidden></span><button type="button" class="btn primary" id="rsExportSave">確定加入並儲存策略腳本</button></div>`;
  dlg.querySelector('[data-close]').onclick=()=>dlg.close();
  const view=dlg.querySelector('#rsDraftView');
  dlg.querySelector('details').addEventListener('toggle',function once(){if(!window.ace||view.dataset.ok)return;view.dataset.ok='1';
    const ed=G.aceZoomFix(ace.edit(view));ed.setOptions({readOnly:true,showPrintMargin:false,fontSize:'12px',maxLines:30,minLines:6,highlightActiveLine:false,fontFamily:'ui-monospace,Consolas,monospace'});
    ed.session.setMode('ace/mode/python');ed.session.setUseWorker(false);ed.setTheme(G.prefs.theme==='dark'?'ace/theme/tomorrow_night':'ace/theme/textmate');ed.setValue(p.source,-1);});
  dlg.querySelector('#rsExportSave').onclick=async()=>{
    const btn=dlg.querySelector('#rsExportSave');btn.disabled=true;
    let res;
    try{res=await G.api('/api/research/export/save',{method:'POST',body:{updated:p.updated,digest:p.digest}});}
    catch(error){const e=dlg.querySelector('#rsExportErr');e.hidden=false;e.textContent=error.message;btn.disabled=false;return;}
    dlg.close();G.toast(res.message);
    await afterSave(res,draft);
  };
}
async function afterSave(res,draft){
  // 其他類別尚未儲存的草稿保留；StrategyConfig 的草稿已一起存檔
  if(G.strategy){
    const dirty=G.editor.dirty(),drafts=G.editor.classes();
    try{await G.editor.reload();}catch(_){}
    for(const name of dirty)if(name!=='StrategyConfig'&&typeof drafts[name]==='string')G.editor.set(name,drafts[name]);
  }else if(draft&&!draft.live){
    try{const d=JSON.parse(localStorage.getItem('gui-ws-draft')||'null');
      if(d&&d.path===res.path){delete d.classes.StrategyConfig;d.hash=res.hash;
        if(Object.keys(d.classes).length)localStorage.setItem('gui-ws-draft',JSON.stringify(d));else localStorage.removeItem('gui-ws-draft');}}catch(_){}
  }
  G.go('workspace:overview',{reload:true});
}
function diffHtml(diff){
  return String(diff||'').split('\n').map(line=>{
    const c=line.startsWith('+++')||line.startsWith('---')?'meta':line.startsWith('@@')?'hunk':line.startsWith('+')?'add':line.startsWith('-')?'del':'';
    return `<span class="${c}">${esc(line)}</span>`;}).join('\n');
}
async function toValidation(){
  let draft;
  try{draft=await G.api('/api/research/validation',{method:'POST',body:{context:contextParams(),prep:prepSpec(),field:field(),use_conditions:useConditions(),conditions:appliedConditions(),match:R.cond.match}});}
  catch(error){R.runError=error.message;renderActions();jumpTo(error.message);return;}
  G.go('workspace:validation',{research:draft});
}

// ------------------------------------------------------------------ 註冊
document.addEventListener('rs-weights',()=>renderActions());
G.onTheme(()=>{if(!R.shown)return;if(R.ace)R.ace.setTheme(G.prefs.theme==='dark'?'ace/theme/tomorrow_night':'ace/theme/textmate');RS.renderResults&&RS.renderResults(true);});
function register(){
  G.registerPage('research',{el,show(){R.shown=true;if(!R.ctx&&!R.loading)load();else{renderShell();pollState(false);}},hide(){R.shown=false;G.hideTip();}});
  // 側欄狀態：開站時就顯示上次分析的欄位
  G.api('/api/research/state').then(s=>{if(!R.state)R.state=s;navStatus();}).catch(()=>{});
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',register);else register();
}
