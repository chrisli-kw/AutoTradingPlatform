'use strict';
// ② 右側分析分頁「策略驗證」：條件參數 walk-forward
{
const G=window.GUI;
const esc=G.esc;
const HELP='針對策略裡的特定條件參數做 walk-forward：在每段樣本內掃描參數、挑出最佳組合，再到樣本外檢驗，並比較成交成本情境；用來判斷調參是否只是貼合過去。整支策略的時段穩定度與是否偷看未來，請到「滾動評估」；最終檢驗用保留期回測。\n\n「最大回撤」為窗內的權益 MDD 金額（全站統一定義：含持倉中的浮動虧損、扣成本，逐根 K 棒計價）。';
const WORKER_HELP='每個 worker 使用 1 個執行緒，最多 12 個。執行時會再依記憶體降低實際並行數，確保整台電腦的記憶體使用量不超過 70%；只載入目前 short／long 模式的資料。';
const MONEY=new Set(['淨損益','淨損益差','合計損益差','最差窗損益差','相鄰配置最小損益差','最大回撤','一般淨損益','隔離淨損益']);
const RESULT_TABS=[['scan','參數掃描'],['oos','樣本外驗證'],['stress','成交壓力與結果']];
const ICON={expand:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/></svg>',
  close:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>'};

const el=document.createElement('div');
el.className='ws-pane vd';el.hidden=true;
el.innerHTML=`
<div class="head vd-title"><h2 title="${esc(HELP)}">條件參數驗證</h2>
  <button type="button" class="icon-btn push" data-x="expand" title="放大策略驗證" aria-label="放大策略驗證">${ICON.expand}</button>
  <button type="button" class="icon-btn push" data-x="shrink" title="關閉放大視窗 (Esc)" aria-label="關閉放大視窗" hidden>${ICON.close}</button></div>
<div class="vd-gate" hidden><p class="phase" data-r="gateText"></p><button type="button" class="btn" data-x="open">開啟策略驗證</button></div>
<div class="vd-body">
  <section class="vd-box" data-r="settings" aria-label="實驗參數設定">
    <h3>實驗參數設定</h3>
    <div class="vd-err" data-r="fatal" hidden></div>
    <div class="vd-grid2">
      <label class="vd-field">策略區塊<select data-f="kind"></select></label>
      <label class="vd-field">條件代碼（選填）<input data-f="reason" placeholder="例如 c2" autocomplete="off"></label>
    </div>
    <div class="vd-research" data-r="research" hidden></div>
    <div data-r="literalsBox">
      <div class="vd-field">選取要測試的參數位置
        <div class="vd-multi" data-r="multi">
          <div class="vd-picked" data-r="picked"></div>
          <input type="search" data-r="search" placeholder="搜尋並加入參數位置（數值、行號或程式碼）" autocomplete="off" aria-label="搜尋參數位置">
          <div class="vd-options" data-r="options" hidden role="listbox"></div>
        </div>
      </div>
    </div>
    <p class="vd-info" data-r="literalsInfo" hidden></p>
    <div class="vd-params" data-r="params"></div>
    <div class="vd-field" data-r="rulesBox" hidden>參數大小限制（選填）<div class="chips" data-r="rules"></div></div>
    <div class="vd-err" data-r="gridError" hidden></div>
    <p class="phase" data-r="gridCaption"></p>
    <details class="vd-costs" data-r="costs">
      <summary>驗證期間與成交成本</summary>
      <div class="vd-grid4">
        <label class="vd-field">開始日期<input type="date" data-f="start"></label>
        <label class="vd-field">結束日期<input type="date" data-f="end"></label>
        <label class="vd-field">樣本內月數<input type="number" min="1" max="60" step="1" data-f="train" data-d="6"></label>
        <label class="vd-field">樣本外月數<input type="number" min="1" max="60" step="1" data-f="test" data-d="3"></label>
        <label class="vd-field">每點金額<input type="number" min="0.01" step="0.01" data-f="point" data-d="1"></label>
        <label class="vd-field">單邊手續費<input type="number" min="0" step="0.01" data-f="fee" data-d="0"></label>
        <label class="vd-field">單邊稅率（%）<input type="number" min="0" max="100" step="any" data-f="tax" data-d="0"></label>
        <label class="vd-field">單邊滑價（點）<input type="number" min="0" step="0.01" data-f="slip" data-d="0"></label>
      </div>
      <div class="vd-grid2">
        <label class="vd-field">壓力情境額外單邊滑價（點）<input type="number" min="0" step="0.01" data-f="extra" data-d="1"></label>
        <label class="vd-field">延後成交棒數<input type="number" min="1" max="100" step="1" data-f="delay" data-d="1"></label>
      </div>
    </details>
    <div class="vd-err" data-r="fieldError" hidden></div>
    <p class="phase" data-r="windows"></p>
    <p class="vd-info" data-r="windowsInfo" hidden></p>
    <div class="vd-run">
      <label class="vd-field" title="${esc(WORKER_HELP)}">並行 worker 數<input type="number" min="1" max="12" step="1" data-f="workers"></label>
      <button type="button" class="btn" data-x="saveWorkers">儲存 worker 設定</button>
      <button type="button" class="btn primary" data-x="run">執行策略驗證</button>
    </div>
  </section>
  <section class="vd-status" data-r="status" hidden aria-live="polite">
    <div class="progress-row"><span data-r="statusLabel"></span><button type="button" class="icon-btn danger vd-stop" data-x="stop" title="停止策略驗證" aria-label="停止策略驗證" hidden>■</button></div>
    <div class="bar-track"><i data-r="statusBar"></i></div>
    <div class="vd-err" data-r="statusError" hidden></div>
    <p class="phase" data-r="coverage"></p>
    <details data-r="skippedBox" hidden><summary>查看資料不足的視窗</summary><div data-r="skipped"></div></details>
  </section>
  <section class="vd-results" data-r="results" hidden></section>
</div>
<dialog class="vd-dialog" data-r="dialog" aria-label="參數配置預覽">
  <div class="head"><h2>參數配置預覽</h2><span class="note" data-r="dialogLabel"></span>
    <button type="button" class="icon-btn push" data-x="dialogClose" aria-label="關閉">${ICON.close}</button></div>
  <pre class="vd-diff" data-r="diff"></pre>
  <div class="vd-err" data-r="dialogError" hidden></div>
  <p class="vd-warn" data-r="dialogWarn" hidden></p>
  <div class="vd-actions"><button type="button" class="btn primary" data-x="applyConfirm">套用至編輯草稿</button></div>
</dialog>`;
const R=name=>el.querySelector(`[data-r="${name}"]`);
const F=name=>el.querySelector(`[data-f="${name}"]`);

// ------------------------------------------------------------------ 狀態（畫面選擇都以 GUI.setUi 記住）
const V={shown:false,defaults:null,plan:null,status:null,results:null,timer:0,planTimer:0,planSeq:0,running:false,
  version:'',resultsKey:'',sigs:{},chartDraw:null,previewIndex:null,loading:false};
const form=()=>({...G.ui('validation.form',{})});
function setForm(patch){G.setUi('validation.form',{...G.ui('validation.form',{}),...patch});}
const view=()=>({tab:'scan',metric:'淨損益差',slices:{},group:0,trial:null,...G.ui('validation.view',{})});
function setView(patch){G.setUi('validation.view',{...view(),...patch});}
function selections(){return {...G.ui('validation.selections',{})};}
function currentSelection(){const scope=V.plan?.scope;return scope?{keys:[],params:{},rules:[],rulesFor:'',...(selections()[scope]||{})}:null;}
function setSelection(patch){
  const scope=V.plan?.scope;if(!scope)return;
  const all=selections();all[scope]={...(currentSelection()||{}),...patch};
  // 只保留最近 20 組（每組是一個「策略區塊 + 條件代碼 + 可調數字」的範圍）
  const keys=Object.keys(all);if(keys.length>20){for(const key of keys.slice(0,keys.length-20))if(key!==scope)delete all[key];}
  delete all[scope].at;all[scope].at=Date.now();
  G.setUi('validation.selections',all);
}

// ------------------------------------------------------------------ 設定區
function formBody(){
  const f=form(),research=G.ui('validation.research',null);
  const body={kind:f.kind,reason:f.reason||'',guard:f.guard,selections:selections(),research};
  for(const name of ['start','end','train','test','point','fee','tax','slip','extra','delay','workers'])if(f[name]!==undefined&&f[name]!=='')body[name]=f[name];
  return body;
}
function schedulePlan(delay=250){clearTimeout(V.planTimer);V.planTimer=setTimeout(loadPlan,delay);}
async function loadPlan(){
  if(!V.shown)return;
  const seq=++V.planSeq;
  let plan;
  try{plan=await G.api('/api/validation/plan',{method:'POST',body:{mode:G.mode,form:formBody()}});}
  catch(error){if(seq===V.planSeq){V.plan={fatal:error.message,canRun:false};renderPlan();}return;}
  if(seq!==V.planSeq)return;
  V.plan=plan;renderPlan();
}
function fillInputs(){
  const f=form();
  const kinds=V.defaults?.kinds||['建倉','加碼','停損','停利'];
  const kind=F('kind');
  if(kind.dataset.sig!==kinds.join('|')){kind.innerHTML=kinds.map(k=>`<option>${esc(k)}</option>`).join('');kind.dataset.sig=kinds.join('|');}
  kind.value=kinds.includes(f.kind)?f.kind:kinds[0];
  for(const name of ['reason','train','test','point','fee','tax','slip','extra','delay']){
    const input=F(name);if(document.activeElement===input)continue;
    input.value=f[name]??(input.dataset.d??'');
  }
  const workers=F('workers');if(document.activeElement!==workers)workers.value=f.workers??V.defaults?.workers??10;
  for(const name of ['start','end']){const input=F(name);if(document.activeElement!==input)input.value=f[name]||V.plan?.[name]||V.defaults?.[name]||'';}
  R('costs').open=G.ui('validation.costsOpen',true);
}
function renderPlan(){
  const p=V.plan||{};
  fillInputs();
  const fatal=R('fatal');fatal.hidden=!p.fatal;fatal.textContent=p.fatal||'';
  renderResearch(p.research);
  const literalsShown=!p.fatal&&!!p.literals;
  R('literalsBox').hidden=!literalsShown;
  const info=R('literalsInfo');info.hidden=!p.literalsInfo&&!(p.research&&p.research.needCode);
  info.textContent=p.research?.needCode?'請先指定要套用研究條件的進出場代碼，例如 c2。':(p.literalsInfo||'');
  if(literalsShown)renderLiterals();
  renderParams();
  renderRules();
  const gridError=R('gridError');gridError.hidden=!p.gridError;gridError.textContent=p.gridError||'';
  R('gridCaption').textContent=[p.gridCaption,p.gridNote].filter(Boolean).join('　');
  R('windows').textContent=p.windows||'';
  const windowsInfo=R('windowsInfo');windowsInfo.hidden=!p.windowsInfo;windowsInfo.textContent=p.windowsInfo||'';
  const fieldError=R('fieldError'),fieldText=[p.fieldError?.message,p.workersError].filter(Boolean).join('　');
  fieldError.hidden=!fieldText;fieldError.textContent=fieldText;
  const hideRest=!!(p.fatal||p.research?.needCode);
  R('costs').hidden=hideRest;el.querySelector('.vd-run').hidden=hideRest;
  renderRunButton();
}
function renderRunButton(){
  const run=el.querySelector('[data-x="run"]');
  run.textContent=`執行 ${G.mode} 策略驗證`;
  // 不能執行時按鈕仍可按：按下會跳到要修正的欄位（執行中才停用）
  run.disabled=V.running||!!V.status?.detail&&V.status.detail.state==='running';
  run.classList.toggle('vd-blocked',!V.plan?.canRun);
  run.title=V.plan?.canRun?'':(V.plan?.blocked?.message||V.plan?.fatal||'');
}
function renderResearch(info){
  const box=R('research'),sig=JSON.stringify(info||null);
  box.hidden=!info;
  if(V.sigs.research===sig)return;V.sigs.research=sig;
  if(!info){box.innerHTML='';return;}
  box.innerHTML=`<div class="head"><span class="note">${esc(info.caption)}</span><button type="button" class="btn small push" data-x="removeResearch">移除研究設定</button></div>`+
    (info.guards?.length?`<label class="vd-field">加上研究條件的判斷式<select data-f="guard">${info.guards.map(([key,label])=>`<option value="${esc(key)}"${key===info.guard?' selected':''}>${esc(label)}</option>`).join('')}</select></label>`:'');
}
function literalMap(){return Object.fromEntries((V.plan?.literals||[]).map(item=>[item.key,item]));}
function renderLiterals(){
  const p=V.plan,sig=p.scope+'|'+(p.keys||[]).join(';');
  if(V.sigs.literals!==sig){
    V.sigs.literals=sig;
    const map=literalMap();
    R('picked').innerHTML=(p.keys||[]).map((key,i)=>`<span class="vd-pill" title="${esc(map[key]?.label)}"><b>參數 ${i+1}</b><span>${esc(map[key]?.label)}</span><button type="button" data-remove="${esc(key)}" aria-label="移除參數 ${i+1}">×</button></span>`).join('');
  }
  if(!R('options').hidden)renderOptions();
}
function renderOptions(){
  const p=V.plan||{},chosen=new Set(p.keys||[]),query=R('search').value.trim().toLowerCase();
  const items=(p.literals||[]).filter(item=>!chosen.has(item.key)&&(!query||item.label.toLowerCase().includes(query)));
  R('options').innerHTML=items.length?items.slice(0,300).map(item=>`<button type="button" role="option" data-add="${esc(item.key)}">${esc(item.label)}</button>`).join('')+(items.length>300?`<p class="phase">還有 ${items.length-300} 項，請輸入關鍵字縮小範圍</p>`:''):'<p class="phase">沒有符合的參數位置</p>';
}
function renderParams(){
  const p=V.plan||{},rows=p.params||[],sig=p.scope+'|'+rows.map(r=>r.key).join(';');
  const box=R('params');
  if(V.sigs.params===sig){
    // 只更新標題；輸入中的值不動
    rows.forEach((row,i)=>{const title=box.children[i]?.querySelector('.vd-ptitle');if(title)title.textContent=row.title;});
    return;
  }
  V.sigs.params=sig;
  box.innerHTML=rows.map(row=>`<div class="vd-param" data-key="${esc(row.key)}"><p class="phase vd-ptitle">${esc(row.title)}</p>
    <div class="vd-grid4 vd-pgrid">
      <label class="vd-field">起始值<input data-p="start" value="${esc(row.start)}" autocomplete="off"></label>
      <label class="vd-field">結束值<input data-p="end" value="${esc(row.end)}" autocomplete="off"></label>
      <label class="vd-field">步長<input data-p="step" value="${esc(row.step)}" autocomplete="off"></label>
      <label class="vd-field">離散值（選填）<input data-p="discrete" value="${esc(row.discrete)}" placeholder="例：5, 10, 25" autocomplete="off"></label>
    </div></div>`).join('');
}
function renderRules(){
  const p=V.plan||{},pairs=p.pairs||[];
  R('rulesBox').hidden=!pairs.length||!!p.gridError&&!p.gridCaption;
  const active=new Set((p.rules||[]).map(r=>r.join(',')));
  R('rules').innerHTML=pairs.map(([a,b,label])=>`<button type="button" class="chip" data-rule="${a},${b}" aria-pressed="${active.has(a+','+b)}">${esc(label)}</button>`).join('');
}

// 設定區事件
el.addEventListener('input',e=>{
  const t=e.target;
  if(t.dataset.f&&t.type!=='date'&&t.tagName!=='SELECT'){setForm({[t.dataset.f]:t.value});if(t.dataset.f!=='workers')schedulePlan();}
  else if(t.dataset.p){
    const key=t.closest('[data-key]').dataset.key,sel=currentSelection();if(!sel)return;
    const params={...sel.params};params[key]={...currentParam(key),[t.dataset.p]:t.value};
    setSelection({params});schedulePlan();
  }else if(t===R('search')){R('options').hidden=false;R('search').setAttribute('aria-expanded','true');renderOptions();}
});
el.addEventListener('change',e=>{
  const t=e.target;
  if(t.dataset.f==='guard'){setForm({guard:t.value});schedulePlan(0);}
  else if(t.dataset.f&&(t.tagName==='SELECT'||t.type==='date')){setForm({[t.dataset.f]:t.value});schedulePlan(0);}
  else if(t.dataset.v){
    if(t.dataset.v==='trial'){setView({trial:+t.value});renderActions();return;}
    const patch={[t.dataset.v]:t.value};if(t.dataset.v==='group'){patch.group=+t.value;patch.trial=null;}
    if(t.dataset.v==='x'){const v=view();if(v.y===t.value)patch.y=v.x;}
    setView(patch);loadResults(true);
  }else if(t.dataset.slice){const slices={...view().slices,[t.dataset.slice]:t.value};setView({slices});loadResults(true);}
});
R('costs').addEventListener('toggle',()=>G.setUi('validation.costsOpen',R('costs').open));
function currentParam(key){
  const row=(V.plan?.params||[]).find(r=>r.key===key)||{};
  const given=(currentSelection()?.params||{})[key]||{};
  return {start:row.start,end:row.end,step:row.step,discrete:row.discrete,...given};
}
function openOptions(){R('options').hidden=false;R('search').setAttribute('aria-expanded','true');renderOptions();}
// 以 Esc 關閉後焦點回到搜尋框時不要立刻再打開（再按一下或開始輸入才打開）
R('search').addEventListener('focus',()=>{if(V.keepClosed){V.keepClosed=false;return;}if(R('options').hidden){R('options').hidden=false;R('search').setAttribute('aria-expanded','true');renderOptions();}});
R('search').addEventListener('click',()=>{if(R('options').hidden){R('options').hidden=false;R('search').setAttribute('aria-expanded','true');renderOptions();}});
// 參數位置選單：Esc 關閉並把焦點留在觸發的搜尋框；↓／↑ 在選項間移動
function closeOptions(){R('options').hidden=true;R('search').setAttribute('aria-expanded','false');}
R('search').setAttribute('aria-expanded','false');R('search').setAttribute('aria-haspopup','listbox');
R('multi').addEventListener('keydown',e=>{
  if(e.key==='Escape'&&!R('options').hidden){
    e.preventDefault();e.stopPropagation();closeOptions();
    if(document.activeElement!==R('search')){V.keepClosed=true;R('search').focus();}
    return;
  }
  if(e.key==='ArrowDown'&&R('options').hidden&&e.target===R('search')){e.preventDefault();openOptions();return;}
  const items=[...R('options').querySelectorAll('[data-add]')];
  if(R('options').hidden||!items.length)return;
  const at=items.indexOf(document.activeElement);
  if(e.key==='ArrowDown'){e.preventDefault();items[Math.min(items.length-1,at+1)].focus();}
  else if(e.key==='ArrowUp'){e.preventDefault();if(at<=0)R('search').focus();else items[at-1].focus();}
});
R('search').addEventListener('keydown',e=>{
  if(e.key==='Enter'){const first=R('options').querySelector('[data-add]');if(first){e.preventDefault();addKey(first.dataset.add);}}
});
document.addEventListener('pointerdown',e=>{if(!R('multi').contains(e.target))closeOptions();});
R('multi').addEventListener('focusout',e=>{if(!R('multi').contains(e.relatedTarget)&&e.relatedTarget)closeOptions();});
function addKey(key){
  const sel=currentSelection();if(!sel||sel.keys.includes(key))return;
  const keys=[...sel.keys,key];
  setSelection({keys});V.plan.keys=keys;V.sigs.literals='';renderLiterals();renderOptions();R('search').value='';schedulePlan(0);
}
function removeKey(key){
  const sel=currentSelection();if(!sel)return;
  const keys=sel.keys.filter(k=>k!==key);
  setSelection({keys});V.plan.keys=keys;V.sigs.literals='';renderLiterals();schedulePlan(0);
}

// ------------------------------------------------------------------ 執行與狀態
// ------------------------------------------------------------------ 阻擋訊息：跳到對應欄位
function blockTarget(b){
  if(!b)return null;
  if(b.field==='reason')return F('reason');
  if(b.field==='literals')return R('search');
  if(b.field==='param'){
    if(b.part==='rules')return R('rules').querySelector('button')||R('rulesBox');
    const row=[...R('params').querySelectorAll('[data-key]')].find(node=>node.dataset.key===b.key)||R('params').querySelector('[data-key]');
    return row?.querySelector(`[data-p="${b.part||'start'}"]`)||R('params');
  }
  return F(b.field)||null;
}
const FIELD_WORDS=[['樣本內月數','train'],['樣本外月數','test'],['樣本內與樣本外月數','train'],['每點金額','point'],['手續費','fee'],['稅率','tax'],
  ['壓力情境','extra'],['單邊滑價','slip'],['延後成交','delay'],['worker','workers'],['條件代碼','reason'],['進出場代碼','reason'],['找不到可調整','reason'],
  ['參數位置','literals'],['日期範圍','start']];
function fieldOf(message){
  // 依訊息內容找欄位（較長的關鍵字優先）
  const hit=FIELD_WORDS.filter(([word])=>message.includes(word)).sort((a,b)=>b[0].length-a[0].length)[0];
  return hit?{field:hit[1],message}:null;
}
function block(b){
  const target=blockTarget(b);
  if(target)G.focusField(target,b.message);else G.toast(b.message,true);
}
function workersProblem(){
  const v=+F('workers').value;
  return Number.isInteger(v)&&v>=1&&v<=12?null:{field:'workers',message:'並行 worker 數須為 1 到 12 的整數'};
}
async function startRun(){
  const button=el.querySelector('[data-x="run"]');button.disabled=true;
  // 先以目前輸入重算一次，避免用到尚未更新的檢查結果
  clearTimeout(V.planTimer);await loadPlan();
  const p=V.plan||{};
  if(!p.canRun||workersProblem()){
    renderRunButton();
    if(p.fatal)G.toast(p.fatal,true);
    else block(p.blocked||workersProblem()||{message:'目前已有策略驗證或交易明細處理中',field:null});
    return;
  }
  try{V.status=await G.api('/api/validation/start',{method:'POST',body:{mode:G.mode,form:formBody()}});V.version='';V.results=null;renderStatus();poll();}
  catch(error){renderRunButton();block(fieldOf(error.message)||{message:error.message,field:null});}
}
async function poll(){
  clearTimeout(V.timer);
  let status;
  try{status=await G.api('/api/validation/status');}catch(_){if(V.shown)V.timer=setTimeout(poll,2000);return;}
  V.status=status;
  V.running=status.state==='running';
  const detailRunning=status.detail?.state==='running';
  if(V.shown){
    renderStatus();
    if(!V.running&&status.experiment&&status.version!==V.version)loadResults(true);
    else if(!V.running)renderActions();
    if(V.running||detailRunning)V.timer=setTimeout(poll,650);
  }
}
// 驗證執行中時，任何頁面開著都會送心跳；所有網頁關閉超過 30 秒，伺服器自動停止驗證（與原版相同）
setInterval(()=>{if(V.running&&!V.shown)G.api('/api/validation/status').then(s=>{V.status=s;V.running=s.state==='running';}).catch(()=>{});},5000);
function renderStatus(){
  const s=V.status||{},box=R('status');
  box.hidden=!s.experiment;
  renderRunButton();
  if(!s.experiment){R('results').hidden=true;return;}
  R('statusLabel').textContent=s.label||'';
  const bar=R('statusBar');bar.style.width=`${Math.round((s.fraction||0)*100)}%`;bar.classList.toggle('error',s.state==='error');
  el.querySelector('[data-x="stop"]').hidden=s.state!=='running';
  const error=R('statusError');error.hidden=!s.error;error.textContent=s.error||'';
  R('coverage').textContent=s.coverage||'';
  R('skippedBox').hidden=!s.skipped;
  if(s.skipped)R('skipped').innerHTML=table(s.skipped);
  if(V.running)R('results').hidden=true;
}

// ------------------------------------------------------------------ 結果
async function loadResults(force){
  const v=view();
  const query=new URLSearchParams({fold:v.fold??'',metric:v.metric||'',x:v.x||'',y:v.y||'',slices:JSON.stringify(v.slices||{}),group:String(v.group||0)});
  if(v.trial!==null&&v.trial!==undefined)query.set('index',String(v.trial));
  const key=query.toString()+'|'+(V.status?.version||'');
  if(!force&&key===V.resultsKey&&V.results){renderResults();return;}
  let data;
  try{data=await G.api('/api/validation/results?'+query);}catch(error){G.toast(`無法讀取驗證結果：${error.message}`,true);return;}
  V.resultsKey=key;V.results=data;V.version=V.status?.version||'';
  renderResults();
}
function cell(v,col){
  if(v===null||v===undefined)return '<td class="mut">—</td>';
  if(typeof v==='boolean')return `<td>${v?'✓':''}</td>`;
  if(typeof v==='number'){
    const digits=Number.isInteger(v)&&!MONEY.has(col)?0:2;
    // 金額欄靠右（.n）並紅漲綠跌；其他數字欄依全站規則置中
    return MONEY.has(col)?`<td class="n money ${G.cls(v)}">${G.fmt(v,digits)}</td>`:`<td>${G.fmt(v,digits)}</td>`;
  }
  return `<td>${esc(v)}</td>`;
}
function table(t,cls=''){
  if(!t||!t.columns)return '';
  return `<div class="scroll vd-table ${cls}"><table><thead><tr>${t.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${t.rows.map(r=>`<tr>${r.map((v,i)=>cell(v,t.columns[i])).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function renderResults(){
  const box=R('results'),d=V.results,s=V.status||{};
  if(!d||V.running||!s.experiment){box.hidden=true;return;}
  box.hidden=false;
  if(d.empty){
    box.innerHTML=d.failure?`<div class="vd-err">沒有可用的驗證結果。第一筆失敗：${esc(d.failure)}</div>`:'';
    box.hidden=!d.failure;return;
  }
  const v=view(),tab=RESULT_TABS.some(([k])=>k===v.tab)?v.tab:'scan';
  let html=`<div class="tabs" role="tablist" aria-label="驗證結果">${RESULT_TABS.map(([k,label])=>`<button type="button" role="tab" class="tab" data-rt="${k}" aria-selected="${k===tab}">${label}</button>`).join('')}</div>`;
  html+=`<div class="vd-tabpane">`;
  if(tab==='scan'){
    if(d.folds){
      html+=`<div class="vd-ctl">
        <label class="vd-field">樣本內視窗<select class="mini" data-v="fold">${d.folds.map(f=>`<option${String(f)===String(d.fold)?' selected':''}>${esc(f)}</option>`).join('')}</select></label>
        <label class="vd-field">圖表指標<select class="mini" data-v="metric">${d.metrics.map(m=>`<option${m===d.metric?' selected':''}>${esc(m)}</option>`).join('')}</select></label>
        ${d.axes&&d.axes.length>1?`<label class="vd-field">X 軸參數<select class="mini" data-v="x">${d.axes.map(a=>`<option${a===d.x?' selected':''}>${esc(a)}</option>`).join('')}</select></label>
        <label class="vd-field">Y 軸參數<select class="mini" data-v="y">${d.axes.filter(a=>a!==d.x).map(a=>`<option${a===d.y?' selected':''}>${esc(a)}</option>`).join('')}</select></label>`:''}
        ${(d.slices||[]).map(sl=>`<label class="vd-field">${esc(sl.name)}<select class="mini" data-slice="${esc(sl.name)}">${sl.options.map(o=>`<option${String(o)===String(sl.value)?' selected':''}>${esc(o)}</option>`).join('')}</select></label>`).join('')}
      </div>`;
      if(d.baseline)html+=`<p class="phase">${esc(d.baseline)}</p>`;
      if(d.chart)html+=`<div class="vd-chart" data-r="chart"></div>`;
      html+=table(d.training,'tall');
      if(d.trainingCount>500)html+=`<p class="phase">本窗共 ${G.fmt(d.trainingCount)} 筆，表格預覽前 500 筆，完整結果可下載 CSV。</p>`;
    }
  }else if(tab==='oos'){
    html+=d.outOfSample?table(d.outOfSample,'tall'):'<p class="vd-info">目前沒有已完成的樣本外視窗。</p>';
  }else{
    if(d.stress){
      html+=`<p class="phase">各窗使用當期訓練資料選出的配置。表內「最大回撤」為窗內的權益 MDD 金額 ${G.ddHelp(G.DD_HELP.equity+'\n\n策略驗證：每個窗從空手開始，以窗內 K 棒逐根計價（含持倉中的浮動虧損），高點不低於 0；單位為金額（不換算資金 %）。')}</p>${table(d.stress)}${table(d.stability)}`;
      if(d.neighbors)html+=`<p class="phase">相鄰配置以同一訓練窗為準，每次只將一個參數移到最近的已測數值。</p>${table(d.neighbors)}`;
    }
  }
  html+='</div>';
  if(d.failures)html+=`<details><summary>失敗組合與原因</summary>${table(d.failures)}</details>`;
  html+=`<div><a class="btn vd-csv" href="/api/validation/csv" download="parameter-validation.csv">下載本次驗證 CSV</a></div>`;
  html+=`<section class="vd-box vd-actbox" data-r="actions" aria-label="交易明細與套用"></section>`;
  box.innerHTML=html;
  if(d.chart)drawChart();else V.chartDraw=null;
  renderActions();
}
function selectedTrial(){
  const d=V.results;if(!d||!d.trials?.length)return null;
  const v=view();
  return d.trials.find(t=>t[0]===v.trial)||d.trials[0];
}
function renderActions(){
  const box=R('actions');if(!box||!V.results||V.results.empty)return;
  const d=V.results,trial=selectedTrial(),detail=V.status?.detail||{};
  const detailRunning=detail.state==='running';
  let html=`<h3>交易明細與套用</h3>
    <div class="vd-grid2">
      <label class="vd-field">選取驗證結果<select data-v="group">${d.groups.map((g,i)=>`<option value="${i}"${i===d.group?' selected':''}>${esc(g)}</option>`).join('')}</select></label>
      <label class="vd-field">配置<select data-v="trial">${d.trials.map(([i,label])=>`<option value="${i}"${trial&&i===trial[0]?' selected':''}>${esc(label)}</option>`).join('')}</select></label>
    </div>
    <div class="vd-run">
      <button type="button" class="btn" data-x="inspect"${detailRunning||!trial?' disabled':''}>查看交易與 KBar</button>
      <button type="button" class="btn" data-x="preview"${!trial||trial[2]?' disabled':''}>預覽套用至編輯區</button>
    </div>`;
  if(detailRunning)html+='<p class="vd-info">正在重跑所選配置並準備交易明細與 KBar…</p>';
  else if(detail.state==='error')html+=`<div class="vd-err">交易明細準備失敗：${esc(detail.error)}</div>`;
  else if(detail.state==='done'&&trial&&detail.index===trial[0])html+='<div><button type="button" class="btn primary" data-x="openTrades">開啟所選配置的交易分析</button></div>';
  box.innerHTML=html;
}

// ------------------------------------------------------------------ 圖表（參數掃描）
function drawChart(){
  const host=R('chart'),d=V.results;if(!host||!d?.chart)return;
  const chart=d.chart;
  const render=()=>{if(!host.isConnected)return;G.hideTip();(chart.kind==='line'?lineChart:heatmap)(host,chart,G.colors());};
  V.chartDraw=render;render();
  if(!host._ro){host._ro=new ResizeObserver(()=>{if(host.isConnected&&Math.abs((host._w||0)-host.clientWidth)>4){host._w=host.clientWidth;render();}});host._w=host.clientWidth;host._ro.observe(host);}
}
function tickText(v){return typeof v==='number'?G.fmt(v,Number.isInteger(v)?0:Math.abs(v)<10?2:1):String(v);}
function lineChart(host,chart,c){
  const pts=chart.points.filter(p=>p[1]!==null);
  const width=Math.max(320,host.clientWidth),height=340,pad={l:76,r:18,t:14,b:44};
  if(!pts.length){host.innerHTML='<p class="phase">沒有可繪製的數值</p>';return;}
  const xsNum=pts.every(p=>typeof p[0]==='number');
  const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
  let lo=Math.min(0,...ys),hi=Math.max(0,...ys);if(lo===hi){lo-=1;hi+=1;}
  const room=(hi-lo)*.06,ymin=lo<0?lo-room:lo,ymax=hi>0?hi+room:hi,ticks=G.niceTicks(ymin,ymax,5);
  const xmin=xsNum?Math.min(...xs):0,xmax=xsNum?Math.max(...xs):pts.length-1;
  const W=width-pad.l-pad.r,H=height-pad.t-pad.b;
  const X=i=>pad.l+(xmax===xmin?W/2:((xsNum?xs[i]:i)-xmin)/(xmax-xmin)*W),Y=v=>pad.t+(ymax-v)/(ymax-ymin||1)*H;
  let svg=`<svg width="${width}" height="${height}" role="img" aria-label="${esc(chart.y)} 對 ${esc(chart.x)}">`;
  for(const t of ticks)svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${Y(t)}" y2="${Y(t)}" class="grid"/><text x="${pad.l-6}" y="${Y(t)+4}" text-anchor="end" class="tick">${G.fmt(t,Math.abs(ymax-ymin)<10?1:0)}</text>`;
  if(ymin<0&&ymax>0)svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${Y(0)}" y2="${Y(0)}" class="axis"/>`;
  const every=Math.max(1,Math.ceil(pts.length/Math.max(1,Math.floor(W/60))));
  pts.forEach((p,i)=>{if(i%every===0)svg+=`<text x="${X(i)}" y="${height-pad.b+16}" text-anchor="middle" class="tick">${esc(tickText(p[0]))}</text>`;});
  svg+=`<text x="${pad.l+W/2}" y="${height-6}" text-anchor="middle" class="tick">${esc(chart.x)}</text>`;
  svg+=`<text transform="translate(14 ${pad.t+H/2}) rotate(-90)" text-anchor="middle" class="tick">${esc(chart.y)}</text>`;
  svg+=`<polyline fill="none" stroke="${c.accent}" stroke-width="2" points="${pts.map((p,i)=>`${X(i)},${Y(p[1])}`).join(' ')}"/>`;
  pts.forEach((p,i)=>{svg+=`<circle cx="${X(i)}" cy="${Y(p[1])}" r="4.5" fill="${p[1]>0?c.up:p[1]<0?c.down:c.muted}" stroke="${c.surface}" stroke-width="2"/>`;});
  svg+=`<line class="vd-cross" x1="0" x2="0" y1="${pad.t}" y2="${pad.t+H}" stroke="${c.muted}" stroke-dasharray="3 3" visibility="hidden"/>`;
  svg+=`<rect x="${pad.l}" y="${pad.t}" width="${W}" height="${H}" fill="transparent" class="vd-hit"/></svg>`;
  host.innerHTML=svg;
  const hit=host.querySelector('.vd-hit'),cross=host.querySelector('.vd-cross');
  hit.addEventListener('mousemove',e=>{
    const rect=host.querySelector('svg').getBoundingClientRect(),mx=e.clientX-rect.left;
    let best=0;pts.forEach((p,i)=>{if(Math.abs(X(i)-mx)<Math.abs(X(best)-mx))best=i;});
    cross.setAttribute('x1',X(best));cross.setAttribute('x2',X(best));cross.setAttribute('visibility','visible');
    const p=pts[best];
    G.showTip(`<b>${esc(chart.x)} = ${esc(tickText(p[0]))}</b><br>${esc(chart.y)}：<span class="${MONEY.has(chart.y)?G.cls(p[1]):''}">${G.fmt(p[1],chart.y==='交易筆數'?0:2)}</span>`,e);
  });
  hit.addEventListener('mouseleave',()=>{cross.setAttribute('visibility','hidden');G.hideTip();});
}
function heatmap(host,chart,c){
  const xs=chart.xs,ys=chart.ys,z=chart.z,metric=chart.metric;
  const values=z.flat().filter(v=>v!==null);
  if(!values.length){host.innerHTML='<p class="phase">沒有可繪製的數值</p>';return;}
  const diverging=metric!=='交易筆數';
  const maxAbs=Math.max(...values.map(Math.abs))||1,vmin=Math.min(...values),vmax=Math.max(...values);
  const fill=v=>{
    if(v===null)return 'transparent';
    if(diverging){if(v===0)return c.soft;return G.alpha(v>0?c.up:c.down,.15+.85*Math.abs(v)/maxAbs);}
    return G.alpha(c.accent,.12+.88*(vmax===vmin?1:(v-vmin)/(vmax-vmin)));
  };
  const width=Math.max(320,host.clientWidth),legendW=70;
  const pad={l:70,r:legendW+12,t:10,b:48};
  const W=width-pad.l-pad.r,cellH=Math.max(12,Math.min(40,260/ys.length)),H=cellH*ys.length,height=H+pad.t+pad.b;
  const cw=W/xs.length;
  let svg=`<svg width="${width}" height="${height}" role="img" aria-label="${esc(metric)} 熱圖">`;
  // y 軸由下而上遞增（與 Plotly 相同）
  const Yi=j=>pad.t+(ys.length-1-j)*cellH;
  z.forEach((row,j)=>row.forEach((v,i)=>{
    svg+=`<rect x="${pad.l+i*cw+1}" y="${Yi(j)+1}" width="${Math.max(1,cw-2)}" height="${Math.max(1,cellH-2)}" rx="2" fill="${fill(v)}" class="vd-cell${v===null?' vd-gap':''}" data-i="${i}" data-j="${j}"/>`;
  }));
  const everyX=Math.max(1,Math.ceil(xs.length/Math.max(1,Math.floor(W/56))));
  xs.forEach((x,i)=>{if(i%everyX===0)svg+=`<text x="${pad.l+i*cw+cw/2}" y="${pad.t+H+16}" text-anchor="middle" class="tick">${esc(tickText(x))}</text>`;});
  const everyY=Math.max(1,Math.ceil(ys.length/Math.max(1,Math.floor(H/16))));
  ys.forEach((y,j)=>{if(j%everyY===0)svg+=`<text x="${pad.l-6}" y="${Yi(j)+cellH/2+4}" text-anchor="end" class="tick">${esc(tickText(y))}</text>`;});
  svg+=`<text x="${pad.l+W/2}" y="${height-6}" text-anchor="middle" class="tick">${esc(chart.x)}</text>`;
  svg+=`<text transform="translate(12 ${pad.t+H/2}) rotate(-90)" text-anchor="middle" class="tick">${esc(chart.y)}</text>`;
  // 色階
  const lx=width-legendW+8,steps=24,lo=diverging?-maxAbs:vmin,hi=diverging?maxAbs:vmax,bh=Math.max(H,80);
  for(let k=0;k<steps;k++){const v=hi-(hi-lo)*(k+.5)/steps;svg+=`<rect x="${lx}" y="${pad.t+k*bh/steps}" width="12" height="${bh/steps+.5}" fill="${fill(Math.abs(v)<1e-12&&diverging?0:v)}"/>`;}
  svg+=`<text x="${lx+16}" y="${pad.t+9}" class="tick">${G.fmt(hi,0)}</text><text x="${lx+16}" y="${pad.t+bh}" class="tick">${G.fmt(lo,0)}</text>`;
  svg+=`<text x="${lx}" y="${pad.t+bh+16}" class="tick">${esc(metric)}</text></svg>`;
  host.innerHTML=svg;
  host.querySelector('svg').style.height=Math.max(height,pad.t+bh+24)+'px';
  host.querySelectorAll('.vd-cell').forEach(rect=>{
    const i=+rect.dataset.i,j=+rect.dataset.j,v=z[j][i];
    rect.addEventListener('mouseenter',e=>G.showTip(`${esc(chart.x)} = <b>${esc(tickText(xs[i]))}</b><br>${esc(chart.y)} = <b>${esc(tickText(ys[j]))}</b><br>${esc(metric)}：${v===null?'—':`<span class="${diverging?G.cls(v):''}">${G.fmt(v,metric==='交易筆數'?0:2)}</span>`}`,e));
    rect.addEventListener('mousemove',G.moveTip);rect.addEventListener('mouseleave',G.hideTip);
  });
}

// ------------------------------------------------------------------ 動作
async function inspect(){
  const trial=selectedTrial();if(!trial)return;
  try{V.status=await G.api('/api/validation/detail',{method:'POST',body:{index:trial[0]}});renderActions();poll();}
  catch(error){G.toast(error.message,true);}
}
async function preview(){
  const trial=selectedTrial();if(!trial)return;
  let data;
  try{data=await G.api('/api/validation/preview',{method:'POST',body:{index:trial[0]}});}catch(error){G.toast(error.message,true);return;}
  V.previewIndex=trial[0];
  R('dialogLabel').textContent=data.label;
  R('diff').innerHTML=data.diff.split(/\r?\n/).map(line=>{
    const kind=line.startsWith('+++')||line.startsWith('---')?'h':line.startsWith('@@')?'at':line.startsWith('+')?'add':line.startsWith('-')?'del':'';
    return `<span class="${kind}">${esc(line)}</span>`;}).join('\n');
  R('dialogError').hidden=true;
  const dirty=G.editor.dirty();
  R('dialogWarn').hidden=!dirty.length;
  R('dialogWarn').textContent=dirty.length?`編輯器有尚未儲存的修改（${dirty.join('、')}）；套用會以實驗配置取代這些分頁的草稿。`:'';
  R('dialog').showModal();
}
async function applyConfirm(){
  const error=R('dialogError');
  try{
    const data=await G.api('/api/validation/apply',{method:'POST',body:{index:V.previewIndex}});
    for(const [name,code] of Object.entries(data.classes))G.editor.set(name,code);
    R('dialog').close();
    G.toast('已套用至編輯草稿（尚未儲存）。確認後按「儲存」或「執行回測」');
  }catch(e){error.hidden=false;error.textContent=e.message;}
}
function openTrades(){
  const detail=V.status?.detail,s=V.status;if(!detail||detail.state!=='done')return;
  setView({returnTo:true});
  G.go('trades',{trial:{experiment:s.experiment,key:detail.token,label:detail.label}});
}
function setExpanded(on){
  el.classList.toggle('vd-window',on);
  el.querySelector('[data-x="expand"]').hidden=on;el.querySelector('[data-x="shrink"]').hidden=!on;
  G.setUi('validation.expanded',on);
  if(V.chartDraw)setTimeout(V.chartDraw,0);
}
addEventListener('keydown',e=>{if(e.key==='Escape'&&el.classList.contains('vd-window')&&!R('dialog').open)setExpanded(false);});
el.addEventListener('click',e=>{
  const rt=e.target.closest('[data-rt]');if(rt){setView({tab:rt.dataset.rt});renderResults();return;}
  const add=e.target.closest('[data-add]');if(add){addKey(add.dataset.add);return;}
  const remove=e.target.closest('[data-remove]');if(remove){removeKey(remove.dataset.remove);return;}
  const rule=e.target.closest('[data-rule]');
  if(rule){
    const sel=currentSelection();if(!sel)return;
    const pair=rule.dataset.rule.split(',').map(Number),signature=(V.plan.keys||[]).join('|');
    let rules=sel.rulesFor===signature?[...(sel.rules||[])]:[];
    rules=rules.some(r=>r[0]===pair[0]&&r[1]===pair[1])?rules.filter(r=>!(r[0]===pair[0]&&r[1]===pair[1])):[...rules,pair];
    setSelection({rules,rulesFor:signature});rule.setAttribute('aria-pressed',String(rules.some(r=>r[0]===pair[0]&&r[1]===pair[1])));schedulePlan(0);return;
  }
  const x=e.target.closest('[data-x]')?.dataset.x;
  if(x==='open'){G.setUi('validation.open',true);renderGate();loadPlan();}
  else if(x==='run')startRun();
  else if(x==='stop'){G.api('/api/validation/stop',{method:'POST'}).then(poll).catch(error=>G.toast(error.message,true));}
  else if(x==='saveWorkers'){
    const problem=workersProblem();if(problem){block(problem);return;}
    const workers=+F('workers').value;
    G.api('/api/validation/workers',{method:'PUT',body:{workers}}).then(r=>{G.toast(r.message);if(V.defaults)V.defaults.workers=workers;}).catch(error=>block({field:'workers',message:error.message}));
  }
  else if(x==='removeResearch'){G.setUi('validation.research',null);schedulePlan(0);}
  else if(x==='inspect')inspect();
  else if(x==='preview')preview();
  else if(x==='openTrades')openTrades();
  else if(x==='applyConfirm')applyConfirm();
  else if(x==='dialogClose')R('dialog').close();
  else if(x==='expand')setExpanded(true);
  else if(x==='shrink')setExpanded(false);
});
// 日期與下拉選單用 change；文字與數字輸入用 input（見上方）

// ------------------------------------------------------------------ 顯示
function renderGate(){
  const gated=V.defaults&&!V.defaults.hasRecord&&!G.ui('validation.open',false);
  el.querySelector('.vd-gate').hidden=!gated;el.querySelector('.vd-body').hidden=!!gated;
  R('gateText').textContent=`${G.mode} 尚無回測紀錄，請切換模式或執行回測。`;
  return !gated;
}
async function loadDefaults(){
  try{V.defaults=await G.api('/api/validation/defaults?mode='+encodeURIComponent(G.mode));}catch(error){V.defaults=null;G.toast(error.message,true);}
}
async function show(payload){
  V.shown=true;
  setExpanded(!!G.ui('validation.expanded',false));
  let focus=null;
  if(payload?.seed){
    // 統計分頁「參數測試」：帶入策略區塊與條件代碼，並捲到設定區（原版 _parameter_reason_seed + _scroll_to_validation）
    setForm({kind:payload.seed.kind,reason:payload.seed.code});
    G.setUi('validation.open',true);focus='settings';
  }
  if(payload?.research){
    G.setUi('validation.research',{...payload.research,workspace:G.strategy?.path||payload.research.workspace||''});
    G.setUi('validation.open',true);focus='settings';
  }
  if(payload?.returnFromTrial){G.setUi('validation.open',true);focus='actions';}
  await loadDefaults();
  if(!V.shown)return;
  fillInputs();
  if(!renderGate())return;
  await loadPlan();
  await poll();
  if(!V.running&&V.status?.experiment&&!V.results)await loadResults(true);
  if(focus){const target=R(focus)||R('settings');target.scrollIntoView({block:'start',behavior:'smooth'});}
}
function hide(){V.shown=false;clearTimeout(V.timer);clearTimeout(V.planTimer);G.hideTip();if(R('dialog').open)R('dialog').close();if(el.classList.contains('vd-window'))el.classList.remove('vd-window');}
G.onResults(()=>{if(V.shown){loadDefaults().then(()=>{if(!V.shown)return;fillInputs();if(renderGate())schedulePlan(0);});}});
G.onTheme(()=>{if(V.shown&&V.chartDraw)V.chartDraw();});

document.getElementById('wsModules').append(el);
G.registerTab('validation','策略驗證',{el,show,hide});
// 載入時先查一次：若驗證正在執行（例如重新整理頁面），立即開始送心跳
G.api('/api/validation/status').then(s=>{V.status=s;V.running=s.state==='running';}).catch(()=>{});
}
