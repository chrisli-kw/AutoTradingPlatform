// ② 策略編輯 & 測試 → 右側分析分頁「滾動評估」(滾動評估、時間隔離檢查、保留期檢驗)，以及總覽的「綜合評估」
// 滾動評估、時間隔離、保留期檢驗與綜合評估
(()=>{
const G=window.GUI;
if(!G)return;
const esc=G.esc,fmt=G.fmt;

const ROLLING_HELP='把回測期間切成重疊的窗，看策略在不同時段是否穩定。\n\n'
  +'「連續回測切片」用目前紀錄的權益曲線切窗，部位跨窗延續，最接近實盤；'
  +'「每窗重新開始」讓每窗從空手開始、窗末強制平倉，用來看結果對起始時點的敏感度。\n\n'
  +'窗互相重疊時（例如 3 個月窗每月移動），相鄰窗共用三分之二的資料，不能當成獨立樣本；請看分布（中位數、P10、最差窗），不要看平均的顯著性。';
const TABLE_NOTE='表格欄位：淨損益與權益MDD 為窗內扣成本金額，MDD% 以資金為分母（權益MDD 定義見「?」）；期初持倉口數 > 0 代表窗開始時已有部位（連續切片）；'
  +'資料涵蓋未勾選表示窗超出紀錄期間（前後容許 7 天）。若已執行每窗重新開始：起點差異 = 重新開始淨損益 − 連續切片淨損益，'
  +'差異大代表結果對起始時點敏感；窗分數只用年化淨利／MDD 與 MDD 兩項評分，跨窗比較用。';
const ISOLATION_HELP='檢查整支策略的特徵有沒有用到「當下還拿不到」的資料。\n\n'
  +'把期間切成不重疊的窗（窗長沿用上方設定），每窗用目前已儲存的策略從空手各跑兩次：'
  +'「一般」用全部 K 棒計算特徵（和平常回測相同），「隔離」只用窗末之前的 K 棒計算特徵。\n\n'
  +'特徵若都只用過去資料，兩次的交易應完全相同；只要結果不同，就代表有特徵用到窗末之後的資料，'
  +'例如以整段資料計算的分位數或標準化、置中的移動平均、向後填補，或高週期 K 棒在未收盤時就使用收盤值。';
const HOLDOUT_HELP='保留期是開發時完全不看的最後一段資料，是整支策略唯一真正的樣本外。'
  +'一般回測與滾動評估都只跑到保留期前一天；策略定案後才按「以保留期回測」，'
  +'這裡會拿同一策略版本的開發期紀錄並排比較。數字已換算成每月，方便比較長短不同的期間。';
const PERIOD_FIELDS=[['start','回測起始日','空白代表資料的第一天。開發期回測從這天開始。'],
  ['end','回測結束日','空白代表資料的最後一天。保留期回測跑到這天。'],
  ['holdout','保留期起始日','設定後「執行回測」與滾動評估只跑到前一天；這天之後的資料只用下方「以保留期回測」查看。']];
const DECIMALS={'MDD%':2,'勝率%':1};
const SIGNED=new Set(['淨損益','重新開始淨損益','起點差異','一般淨損益','隔離淨損益','隔離差異','平倉點數']);
// 金額欄（靠右）；其他欄依全站規則置中
const MONEY=new Set(['淨損益','權益MDD','重新開始淨損益','重新開始MDD','起點差異','成本','一般淨損益','隔離淨損益','隔離差異']);
const FIELD_ID={start:'rlStart',end:'rlEnd',length:'rlLength',step:'rlStep'};

const S={view:null,hold:null,ctx:null,fetch:0,holdFetch:0,timer:0,visible:false,chartObs:null,edited:false};

// ------------------------------------------------------------------ 畫面
const el=document.createElement('div');
el.className='ws-pane rl';el.hidden=true;
el.innerHTML=`
<p class="empty" id="rlEmpty" hidden></p>
<section class="rl-card" id="rlMain">
  <div class="head"><h2 class="rl-help" title="${esc(ROLLING_HELP)}">滾動評估</h2></div>
  <form class="rl-form" id="rlForm" autocomplete="off">
    <label title="空白代表紀錄的第一天。">起始日期<input id="rlStart" inputmode="numeric" placeholder="YYYY-MM-DD" data-date></label>
    <label title="空白代表紀錄的最後一天。">結束日期<input id="rlEnd" inputmode="numeric" placeholder="YYYY-MM-DD" data-date></label>
    <label>窗長（月）<input id="rlLength" type="number" min="1" max="120" step="1"></label>
    <label>每次移動（月）<input id="rlStep" type="number" min="1" max="120" step="1"></label>
  </form>
  <p class="phase" id="rlClipped"></p>
  <p class="rl-msg warn" id="rlWarning" hidden></p>
  <p class="rl-msg info" id="rlInfo" hidden></p>
  <div id="rlBody">
    <p class="phase" id="rlCaption"></p>
    <div class="rl-run">
      <button type="button" class="btn" id="rlRun" title="用目前已儲存的策略腳本與相同成本設定，逐窗從空手重新回測。資料與特徵沿用快取。"></button>
      <span class="phase">每窗重新開始使用目前已儲存的策略腳本；若已修改策略，與此紀錄的切片不是同一版本。<b class="warn" id="rlDirty" hidden>編輯器有尚未儲存的修改。</b></span>
    </div>
    <div class="progress" id="rlProgress" hidden>
      <div class="bar-track"><i id="rlBar"></i></div>
      <div class="progress-row"><span id="rlLabel"></span><button type="button" class="btn small" id="rlStop" title="停止滾動回測">■ 停止</button></div>
    </div>
    <p class="rl-msg error" id="rlError" hidden></p>
    <div id="rlStats"></div>
    <div id="rlResult">
      <div class="rl-chart" id="rlChart"></div>
      <div class="legend" id="rlLegend"></div>
      <p class="phase">滑鼠停在上方統計標籤可看說明。${esc(TABLE_NOTE)} ${G.ddHelp(G.DD_HELP.equity+'\n\n滾動評估的窗內權益 MDD：高點從窗起點的權益起算（連續切片含窗開始時已有的部位），以每小時權益計算；同一小時內先高後低無法判斷，可能比逐根 K 棒略淺。','窗內權益 MDD 定義')}</p>
      <div class="scroll rl-table"><table><thead id="rlHead"></thead><tbody id="rlRows"></tbody></table></div>
      <div><button type="button" class="btn small" id="rlCsv">下載滾動評估 CSV</button></div>
    </div>
  </div>
</section>
<section class="rl-card" id="rlIso">
  <div class="head"><h2 class="rl-help" title="${esc(ISOLATION_HELP)}">時間隔離檢查</h2></div>
  <p class="phase" id="isoCaption"></p>
  <div class="rl-run" id="isoAct">
    <button type="button" class="btn" id="isoRun"></button><span class="phase" id="isoNote"></span>
  </div>
  <div class="progress" id="isoProgress" hidden>
    <div class="bar-track"><i id="isoBar"></i></div>
    <div class="progress-row"><span id="isoLabel"></span><button type="button" class="btn small" id="isoStop" title="停止時間隔離檢查">■ 停止</button></div>
  </div>
  <p class="phase" id="isoStale"></p>
  <div id="isoResult"></div>
</section>
<section class="rl-card" id="rlHold">
  <div class="head"><h2 class="rl-help" title="${esc(HOLDOUT_HELP)}">保留期檢驗：開發期 vs 保留期</h2></div>
  <form class="rl-form three" id="hoForm" autocomplete="off">
    ${PERIOD_FIELDS.map(([k,label,help])=>`<label title="${esc(help)}"><span data-label="${k}">${esc(label)}</span><input id="ho_${k}" data-f="${k}" data-date placeholder="YYYY-MM-DD"></label>`).join('')}
  </form>
  <p class="rl-msg error" id="hoError" hidden></p>
  <p class="phase" id="hoPeriod"></p>
  <div class="rl-hold-run">
    <button type="button" class="btn" id="hoOpen" aria-expanded="false">以保留期回測（定案時才用）</button>
    <div class="rl-pop" id="hoPop" hidden>
      <p class="phase" id="hoConfirmText"></p>
      <button type="button" class="btn primary" id="hoConfirm">確認執行</button>
    </div>
  </div>
  <p class="phase" id="hoPending"></p>
  <div class="scroll rl-table short" id="hoTableWrap" hidden><table><thead id="hoHead"></thead><tbody id="hoRows"></tbody></table></div>
  <p class="phase" id="hoNote"></p>
</section>`;
document.getElementById('wsModules').append(el);
const $=id=>document.getElementById(id);

// ------------------------------------------------------------------ 設定 (記住在網站偏好)
function uiSettings(){
  const legacy=S.ctx?.legacy||{};
  const pick=(key,fallback)=>{const v=G.ui('rolling.'+key);return v===undefined?(legacy[key]??fallback):v;};
  return {start:String(pick('start','')||''),end:String(pick('end','')||''),length:clampInt(pick('length',3),3),step:clampInt(pick('step',1),1)};
}
function clampInt(v,fallback){const n=Math.round(+v);return Number.isFinite(n)?Math.min(120,Math.max(1,n)):fallback;}
function fillInputs(){
  const s=uiSettings();
  for(const [id,key] of [['rlStart','start'],['rlEnd','end'],['rlLength','length'],['rlStep','step']])
    if(document.activeElement!==$(id))$(id).value=s[key];
}
$('rlForm').addEventListener('submit',e=>e.preventDefault());
$('hoForm').addEventListener('submit',e=>e.preventDefault());
for(const [id,key] of [['rlStart','start'],['rlEnd','end']])
  $(id).addEventListener('change',()=>{G.setUi('rolling.'+key,$(id).value.trim());S.edited=true;load();});
for(const [id,key,fallback] of [['rlLength','length',3],['rlStep','step',1]])
  $(id).addEventListener('change',()=>{const v=clampInt($(id).value,fallback);$(id).value=v;G.setUi('rolling.'+key,v);S.edited=true;load();});

// ------------------------------------------------------------------ 評分權重 (草稿立即套用並記住；「儲存權重」寫入回測平台的偏好)
function weightDraft(){
  const ctx=S.ctx;if(!ctx)return null;
  const draft=G.ui('rolling.scoreWeights');
  return draft&&draft.scope===ctx.scope&&Array.isArray(draft.weights)&&draft.weights.length===ctx.labels.length?draft.weights:ctx.saved;
}
function balance(weights,defaults,index,value){
  // 總和固定 100.00%，修改一項時其餘按比例分配
  const units=weights.map(w=>Math.round(w*100));
  const remaining=units.map((_,i)=>i).filter(i=>i!==index);
  let budget=10000;
  if(index!==undefined&&index!==null){units[index]=Math.round(Math.min(100,Math.max(0,value))*100);budget-=units[index];}
  let props=remaining.map(i=>units[i]);
  if(!props.some(Boolean))props=remaining.map(i=>defaults[i]);
  const total=props.reduce((a,b)=>a+b,0);
  const alloc=props.map(w=>{const q=total?Math.floor(budget*w/total):0;return [q,budget*w-q*total];});
  const spare=budget-alloc.reduce((s,[q])=>s+q,0);
  const priority=alloc.map((_,i)=>i).sort((a,b)=>alloc[b][1]-alloc[a][1]).slice(0,Math.max(0,spare));
  remaining.forEach((pos,i)=>{units[pos]=alloc[i][0]+(priority.includes(i)?1:0);});
  return units.map(u=>u/100);
}
const weightParam=()=>{const w=weightDraft();return w?'&weights='+encodeURIComponent(w.join(',')):'';};
async function loadContext(){
  try{S.ctx=await G.api('/api/rolling/context');}catch(error){G.toast(`無法讀取評分權重：${error.message}`,true);}
}

// ------------------------------------------------------------------ 滾動評估
async function load(){
  if(!S.visible||G.page!=='workspace')return;
  clearTimeout(S.timer);
  if(!S.ctx)await loadContext();
  fillInputs();
  const s=uiSettings(),id=++S.fetch,mode=G.mode;
  const q=`mode=${mode}&start=${encodeURIComponent(s.start)}&end=${encodeURIComponent(s.end)}&length=${s.length}&step=${s.step}${weightParam()}`;
  try{
    const r=await G.api('/api/rolling/view?'+q);
    if(id!==S.fetch)return;
    S.view=r.view;
  }catch(error){if(id===S.fetch)G.toast(`無法讀取滾動評估：${error.message}`,true);return;}
  const edited=S.edited;S.edited=false;
  render();
  // 使用者剛改的設定讓期間無法切窗：跳到對應欄位（訊息已顯示在欄位下方）
  if(edited&&S.view?.warning&&FIELD_ID[S.view.warningField])G.focusField('#'+FIELD_ID[S.view.warningField]);
  loadHoldout();
  const v=S.view,busy=v&&(v.job?.state==='running'||v.isolation?.status?.state==='running');
  if(busy&&S.visible)S.timer=setTimeout(load,900);
}
function render(){
  const v=S.view;
  $('rlEmpty').hidden=!!v;$('rlMain').hidden=!v;$('rlIso').hidden=!v||!v.isolation;$('rlHold').hidden=!v;
  if(!v){$('rlEmpty').textContent=`${G.mode==='short'?'短線':'長線'}尚無回測紀錄，請執行回測或切換模式。`;return;}
  $('rlStart').placeholder=v.placeholders.start;$('rlEnd').placeholder=v.placeholders.end;
  $('rlClipped').textContent=v.clipped||'';
  $('rlWarning').hidden=!v.warning;$('rlWarning').textContent=v.warning||'';
  $('rlInfo').hidden=!v.info;$('rlInfo').textContent=v.info||'';
  $('rlBody').hidden=!!v.warning;
  if(!v.warning)renderRolling(v);
  renderIsolation(v);
}
function sameIdentity(job,v){return job&&JSON.stringify(job.identity)===JSON.stringify([v.created_at,v.start,v.end,v.length,v.step]);}
function renderRolling(v){
  $('rlCaption').textContent=v.caption||'';
  const job=v.job,running=job?.state==='running';
  $('rlRun').textContent=`執行每窗重新開始（${v.windows} 窗）`;
  $('rlRun').disabled=running;
  $('rlDirty').hidden=!(G.editor?.dirty?.()||[]).length;
  // 進度：執行中一定顯示；完成／停止／錯誤只在同一組設定時顯示
  const show=running||(job&&sameIdentity(job,v));
  $('rlProgress').hidden=!show;
  if(show){
    $('rlBar').style.width=`${Math.round((job.fraction||0)*100)}%`;$('rlBar').classList.toggle('error',job.state==='error');
    $('rlLabel').textContent=running&&!sameIdentity(job,v)?`${job.label}（${job.identity[1]} ～ ${job.identity[2]}，${job.identity[3]} 個月窗／每 ${job.identity[4]} 個月）`:job.label;
    $('rlStop').hidden=!running;
  }
  $('rlError').hidden=!(job?.error&&sameIdentity(job,v));$('rlError').textContent=job?.error||'';
  $('rlStats').innerHTML=(v.stats||[]).map(group=>chipRow(group.title,group.chips)).join('');
  $('rlResult').hidden=!v.table;
  if(!v.table){disposeChart();return;}
  drawChart();
  renderTable($('rlHead'),$('rlRows'),v.table);
}
function chipRow(title,chips){
  return `<div class="rl-stats"><span class="rl-stats-title">${esc(title)}</span>${chips.map(c=>`<span class="rl-chip"${c.help?` title="${esc(c.help)}"`:''}><b>${esc(c.key)}</b> ${esc(typeof c.value==='number'?fmt(c.value,Number.isInteger(c.value)?0:1):c.value)}</span>`).join('')}</div>`;
}
function cell(column,value){
  if(typeof value==='boolean')return `<td class="c"><input type="checkbox" disabled${value?' checked':''} aria-label="${esc(column)}"></td>`;
  const align=MONEY.has(column)?'n money':'';
  if(typeof value==='number'){
    const d=DECIMALS[column]??(Number.isInteger(value)?0:2);
    const cls=[align,SIGNED.has(column)?G.cls(value):''].filter(Boolean).join(' ');
    return `<td${cls?` class="${cls}"`:''}>${fmt(value,d)}</td>`;
  }
  if(value===null||value===undefined)return `<td class="${align?align+' ':''}mut">—</td>`;
  return `<td${align?` class="${align}"`:''}>${esc(value)}</td>`;
}
function renderTable(head,body,table){
  head.innerHTML=`<tr>${table.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>`;
  body.innerHTML=table.rows.map(r=>`<tr>${table.columns.map(c=>cell(c,r[c])).join('')}</tr>`).join('');
}
function csv(name,table){
  const rows=table.rows.map(r=>Object.fromEntries(table.columns.map(c=>[c,typeof r[c]==='boolean'?(r[c]?'True':'False'):r[c]])));
  G.csvDownload(name,rows,table.columns.map(c=>[c,c]));
}
$('rlCsv').onclick=()=>S.view?.table&&csv('rolling-evaluation.csv',S.view.table);
$('rlRun').onclick=async()=>{
  const s=uiSettings();
  $('rlRun').disabled=true;
  try{await G.api('/api/rolling/restarts',{method:'POST',body:{mode:G.mode,...s}});}
  catch(error){blockOrToast(error.message,`滾動回測未完成：${error.message}`);}
  load();
};
// 後端的期間錯誤 → 對應的設定欄位；其他錯誤照常提示
function rollingField(message){
  if(/^起始日期|起始日晚於/.test(message))return 'rlStart';
  if(/^結束日期/.test(message))return 'rlEnd';
  if(/^窗長|期間不足一個完整窗長/.test(message))return 'rlLength';
  if(/^移動間隔|^最多 \d+ 窗/.test(message))return 'rlStep';
  return null;
}
function blockOrToast(message,text){
  const id=rollingField(message);
  if(id)G.focusField('#'+id,message);else G.toast(text,true);
}
$('rlStop').onclick=()=>G.api('/api/rolling/restarts/stop',{method:'POST'}).then(r=>{G.toast(r.message);load();}).catch(error=>G.toast(error.message,true));

// 圖：連續切片淨損益 (長條，紅正綠負)、切片權益 MDD (細線)、每窗重新開始淨損益 (菱形)
function disposeChart(){if(S.chartObs){S.chartObs.disconnect();S.chartObs=null;}$('rlChart').innerHTML='';$('rlLegend').innerHTML='';}
function drawChart(){
  const box=$('rlChart'),chart=S.view?.chart;
  if(!chart){disposeChart();return;}
  if(!S.chartObs){
    S.chartObs=new ResizeObserver(()=>{if(Math.abs((box._w||0)-box.clientWidth)>4){box._w=box.clientWidth;paint();}});
    S.chartObs.observe(box);
  }
  box._w=box.clientWidth;paint();
}
function paint(){
  const box=$('rlChart'),chart=S.view?.chart;if(!chart||!box.isConnected)return;
  const c=G.colors(),labels=chart.labels,n=labels.length;
  const restarts=new Map((chart.restarts||[]).map(([k,v])=>[k,v]));
  const width=Math.max(300,box.clientWidth||600),height=300,pad={l:64,r:12,t:10,b:30};
  const values=[0,...chart.profit,...chart.mdd,...restarts.values()].filter(v=>v!==null&&v!==undefined);
  let max=Math.max(...values),min=Math.min(...values);if(max===min)max=min+1;
  let ticks=G.niceTicks(min,max,5);
  const unit=ticks.length>1?ticks[1]-ticks[0]:Math.abs(max-min);
  min=Math.floor(min/unit)*unit;max=Math.ceil(max/unit)*unit;ticks=G.niceTicks(min,max,5);
  const plotW=width-pad.l-pad.r,plotH=height-pad.t-pad.b,y=v=>pad.t+(max-v)/(max-min)*plotH;
  const step=plotW/Math.max(1,n),bw=Math.max(1,step*.85),cx=i=>pad.l+i*step+step/2;
  let svg=`<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="滾動評估各窗淨損益與權益 MDD">`;
  for(const t of ticks)svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${y(t)}" y2="${y(t)}" class="grid"/><text x="${pad.l-6}" y="${y(t)+4}" text-anchor="end" class="tick">${fmt(t)}</text>`;
  svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${y(0)}" y2="${y(0)}" class="axis"/>`;
  chart.profit.forEach((v,i)=>{
    if(v===null||v===undefined||!v)return;
    const top=Math.min(y(0),y(v)),h=Math.max(1,Math.abs(y(v)-y(0)));
    svg+=`<rect data-s="bar" x="${cx(i)-bw/2}" y="${top}" width="${bw}" height="${h}" rx="${Math.min(2,bw/3)}" fill="${v>0?c.up:c.down}" opacity=".85"/>`;
  });
  if(chart.mdd.length){
    let d='',pen=false;
    chart.mdd.forEach((v,i)=>{if(v===null||v===undefined){pen=false;return;}d+=`${pen?'L':'M'}${cx(i).toFixed(1)},${y(v).toFixed(1)}`;pen=true;});
    svg+=`<path data-s="mdd" d="${d}" fill="none" stroke="${c.muted}" stroke-width="1.4" stroke-linejoin="round"/>`;
  }
  labels.forEach((label,i)=>{
    const v=restarts.get(label);if(v===null||v===undefined)return;
    const x=cx(i),yy=y(v),r=4;
    svg+=`<path data-s="dia" d="M${x},${yy-r}L${x+r},${yy}L${x},${yy+r}L${x-r},${yy}Z" fill="${c.accent}" stroke="${c.surface}" stroke-width="1"/>`;
  });
  const every=Math.max(1,Math.ceil(n/Math.max(1,Math.min(12,Math.floor(plotW/84)))));
  labels.forEach((label,i)=>{if(i%every===0)svg+=`<text x="${cx(i)}" y="${height-10}" text-anchor="middle" class="tick">${esc(label)}</text>`;});
  svg+=`<line class="rl-cursor" x1="0" x2="0" y1="${pad.t}" y2="${pad.t+plotH}" stroke="${c.muted}" stroke-dasharray="3 3" visibility="hidden"/>`;
  svg+=`<rect class="rl-hit" x="${pad.l}" y="${pad.t}" width="${plotW}" height="${plotH}" fill="transparent"/></svg>`;
  box.innerHTML=svg;
  const slices=S.view.stats?.some(g=>g.title==='連續切片');
  const legend=[{name:'bar',sw:`<i class="rl-sw bar" style="--a:${c.up};--b:${c.down}"></i>`,label:slices?'連續回測切片 · 淨損益':'每窗重新開始 · 淨損益'}];
  if(chart.mdd.length)legend.push({name:'mdd',sw:`<i class="sw" style="--c:${c.muted}"></i>`,label:slices?'切片 · 權益 MDD':'每窗重新開始 · 權益 MDD'});
  if(restarts.size&&slices)legend.push({name:'dia',sw:`<i class="rl-sw dia" style="--c:${c.accent}"></i>`,label:'每窗重新開始 · 淨損益'});
  // 圖例點一下顯示／隱藏該組 (記住選擇)
  $('rlLegend').innerHTML=G.legendButtons(legend);
  G.legendBind($('rlLegend'),'rolling_legend',(n,v)=>{for(const x of box.querySelectorAll('svg [data-s]'))if(x.dataset.s===n)x.style.display=v?'':'none';});
  const svgEl=box.querySelector('svg'),hit=box.querySelector('.rl-hit'),cursor=box.querySelector('.rl-cursor');
  const index=e=>{const r=svgEl.getBoundingClientRect(),x=(e.clientX-r.left)*width/r.width;return Math.min(n-1,Math.max(0,Math.floor((x-pad.l)/step)));};
  hit.addEventListener('mousemove',e=>{
    const i=index(e),label=labels[i],x=cx(i);
    cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);cursor.setAttribute('visibility','visible');
    const p=chart.profit[i],m=chart.mdd[i],r=restarts.get(label);
    let html=`<b>${esc(label)}</b><br>淨損益 <span class="${G.cls(p)}">${fmt(p)}</span>`;
    if(chart.mdd.length)html+=`<br>MDD ${fmt(m)}`;
    if(r!==undefined&&slices)html+=`<br>重新開始 <span class="${G.cls(r)}">${fmt(r)}</span>`;
    G.showTip(html,e);
  });
  hit.addEventListener('mouseleave',()=>{cursor.setAttribute('visibility','hidden');G.hideTip();});
}

// ------------------------------------------------------------------ 時間隔離檢查
function renderIsolation(v){
  const iso=v.isolation;if(!iso)return;
  if(iso.error){
    $('isoCaption').textContent=iso.error;$('isoAct').hidden=true;$('isoProgress').hidden=true;$('isoStale').textContent='';$('isoResult').innerHTML='';return;
  }
  $('isoAct').hidden=false;
  $('isoCaption').textContent=iso.caption;
  const status=iso.status,running=status?.state==='running';
  $('isoRun').textContent=`執行時間隔離檢查（${iso.windows} 窗）`;$('isoRun').disabled=running;
  $('isoNote').textContent=status?'':'尚未執行。每次修改特徵後建議跑一次。';
  $('isoProgress').hidden=!status;
  if(status){
    $('isoLabel').textContent=status.label;$('isoBar').style.width=`${Math.round(status.fraction*100)}%`;
    $('isoBar').classList.toggle('error',status.state==='error');$('isoStop').hidden=!running;
  }
  $('isoStale').textContent=iso.stale?'下方是上次的檢查結果；期間、窗長、模式或策略已改變，請重新執行。':'';
  const r=iso.result;
  if(!r){$('isoResult').innerHTML='';return;}
  const skipped=r.skipped?.length?`<p class="phase">資料未涵蓋而略過的窗：${esc(r.skipped.join('、'))}</p>`:'';
  if(!r.table){$('isoResult').innerHTML=skipped;return;}
  let html=chipRow('時間隔離',r.chips);
  if(r.failures)html+=`<p class="rl-msg warn">${esc(`${r.failures} 次執行失敗：${r.failure}`)}</p>`;
  html+=r.different?`<p class="rl-msg warn">${esc(`${r.different} 個窗的結果不同，代表至少有一個特徵用到窗末之後的資料。先檢查以整段資料計算的統計量（分位數、平均、標準差）、置中或向後的計算，以及高週期 K 棒的對齊方式；「隔離差異」為負代表一般回測因此高估了獲利。`)}</p>`
    :'<p class="rl-msg ok">每個窗的一般與隔離結果都相同：沒有發現特徵使用窗末之後的資料。</p>';
  html+='<div class="scroll rl-table short"><table><thead id="isoHead"></thead><tbody id="isoRows"></tbody></table></div>';
  html+=skipped+'<div><button type="button" class="btn small" id="isoCsv">下載時間隔離檢查 CSV</button></div>';
  $('isoResult').innerHTML=html;
  renderTable($('isoHead'),$('isoRows'),r.table);
  $('isoCsv').onclick=()=>csv('isolation-check.csv',r.table);
}
$('isoRun').onclick=async()=>{
  $('isoRun').disabled=true;
  try{const r=await G.api('/api/rolling/isolation',{method:'POST',body:{mode:G.mode,...uiSettings()}});G.toast(r.message);}
  catch(error){blockOrToast(error.message,error.message);}
  load();
};
$('isoStop').onclick=()=>G.api('/api/rolling/isolation/stop',{method:'POST'}).then(r=>{G.toast(r.message);load();}).catch(error=>G.toast(error.message,true));

// ------------------------------------------------------------------ 保留期檢驗
async function loadHoldout(){
  const id=++S.holdFetch,mode=G.mode;
  try{const r=await G.api(`/api/rolling/holdout?mode=${mode}`);if(id!==S.holdFetch)return;S.hold=r;}
  catch(error){if(id===S.holdFetch)G.toast(`無法讀取保留期設定：${error.message}`,true);return;}
  renderHoldout();
}
function renderHoldout(){
  const h=S.hold;if(!h)return;
  for(const [k,label] of PERIOD_FIELDS){
    el.querySelector(`[data-label="${k}"]`).textContent=`${h.mode} ${label}`;
    const input=$('ho_'+k);
    // 輸入有誤時保留輸入內容 (與 Streamlit 版相同)，否則顯示已儲存的值
    if(document.activeElement!==input&&!(input.dataset.error&&input.dataset.mode===h.mode)){input.value=h[k]||'';input.dataset.mode=h.mode;}
  }
  $('hoPeriod').textContent=h.period||'';
  // 沒有保留期起始日時按鈕仍可按：按下會跳到「保留期起始日」欄位
  $('hoOpen').classList.toggle('rl-blocked',!h.holdout);$('hoOpen').setAttribute('aria-disabled',String(!h.holdout));
  $('hoOpen').title=h.holdout?'先儲存策略編輯內容，再以策略腳本只跑保留期起始日之後的資料。':'先設定保留期起始日。';
  if(!h.holdout)closePop();
  $('hoConfirmText').textContent=`會先儲存策略編輯內容，再以磁碟上的策略腳本執行 ${h.mode} 保留期回測，這會是第 ${h.uses+1} 次使用保留期。`
    +'看過結果再回頭修改策略，保留期就不再是樣本外；這筆紀錄不會自動成為 Benchmark。';
  $('hoPending').textContent=h.pending||'';
  $('hoTableWrap').hidden=!h.table;
  if(h.table){
    // 各列單位不同（期間、月數、金額、%），整欄不算金額欄 → 依全站規則置中
    $('hoHead').innerHTML=`<tr>${h.table.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>`;
    $('hoRows').innerHTML=h.table.rows.map(r=>`<tr>${h.table.columns.map(c=>`<td>${esc(r[c]??'')}</td>`).join('')}</tr>`).join('');
  }
  $('hoNote').textContent=h.note||'';
}
function periodField(message,fallback){
  if(message.includes('保留期起始日'))return 'ho_holdout';
  if(message.includes('結束日期須'))return 'ho_end';
  if(message.includes('起始日期須'))return 'ho_start';
  if(message.includes('不可晚於'))return fallback==='ho_holdout'?'ho_start':fallback;
  return fallback;
}
async function savePeriods(e){
  const mode=S.hold?.mode||G.mode,body={mode};
  for(const [k] of PERIOD_FIELDS)body[k]=$('ho_'+k).value.trim();
  try{
    await G.api('/api/rolling/periods',{method:'PUT',body});
    $('hoError').hidden=true;
    for(const [k] of PERIOD_FIELDS)delete $('ho_'+k).dataset.error;
  }catch(error){
    $('hoError').hidden=false;$('hoError').textContent=error.message;
    for(const [k] of PERIOD_FIELDS){$('ho_'+k).dataset.error='1';$('ho_'+k).dataset.mode=mode;}
    G.focusField('#'+periodField(error.message,e?.target?.id||'ho_start'));
    return;
  }
  for(const [k] of PERIOD_FIELDS)$('ho_'+k).blur();
  load();  // 保留期會改變滾動評估的結束日
}
for(const [k] of PERIOD_FIELDS)$('ho_'+k).addEventListener('change',savePeriods);
function closePop(){$('hoPop').hidden=true;$('hoOpen').setAttribute('aria-expanded','false');}
$('hoOpen').onclick=()=>{
  if(!S.hold?.holdout){closePop();G.focusField('#ho_holdout','先設定保留期起始日。');return;}
  const open=$('hoPop').hidden;$('hoPop').hidden=!open;$('hoOpen').setAttribute('aria-expanded',String(open));};
document.addEventListener('click',e=>{if(!$('hoPop').hidden&&!e.target.closest('.rl-hold-run'))closePop();});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('hoPop').hidden){closePop();$('hoOpen').focus();}});
$('hoConfirm').onclick=async()=>{
  closePop();
  const mode=S.hold?.mode||G.mode;
  await G.editor.run({holdout:true,mode});
  loadHoldout();
};

// ------------------------------------------------------------------ 總覽：綜合評估
const score=document.createElement('section');
score.className='rl-score';score.id='rlScore';
score.innerHTML=`
  <div class="head">
    <h3>綜合評估 <b class="rl-score-value" id="scValue">—</b><span class="mut" id="scCoverage"></span></h3>
    <div class="rl-wpop push">
      <button type="button" class="btn small" id="scOpen" aria-expanded="false">評分權重</button>
      <div class="rl-pop right" id="scPop" hidden>
        <p class="rl-wsum"><b id="scSum">權重總和 100.00%</b><br><span class="mut">調整一項，其餘權重會按比例分配。</span></p>
        <div class="rl-weights" id="scWeights"></div>
        <div class="rl-wacts"><button type="button" class="btn small" id="scReset">恢復預設</button><button type="button" class="btn small primary" id="scSave">儲存權重</button></div>
      </div>
    </div>
  </div>
  <div class="scroll rl-table short"><table><thead><tr><th>項目</th><th>原始值</th><th>單位</th><th>分數</th><th>權重%</th><th>說明</th></tr></thead><tbody id="scRows"></tbody></table></div>
  <p class="phase" id="scNote"></p>
  <p class="phase">分數用固定門檻計算，不隨歷史紀錄增減而改變。多次修改後挑最高分的版本，分數會被運氣抬高；請搭配滾動評估與保留期確認。</p>`;
const overview=document.getElementById('wsOverview');
if(overview){
  const tables=overview.querySelector('.ov-tables');
  if(tables)overview.insertBefore(score,tables);else overview.append(score);
}
const SC={fetch:0,data:null};
const overviewVisible=()=>overview&&!overview.hidden&&G.page==='workspace'&&G.native;
async function loadScore(){
  if(!overviewVisible())return;
  if(!S.ctx)await loadContext();
  const id=++SC.fetch;
  try{const r=await G.api(`/api/rolling/score?mode=${G.mode}${weightParam()}`);if(id!==SC.fetch)return;SC.data=r.score;}
  catch(error){if(id===SC.fetch)G.toast(`無法讀取綜合評估：${error.message}`,true);return;}
  renderScore();
}
function renderScore(){
  const d=SC.data;score.hidden=!d;if(!d)return;
  $('scValue').textContent=d.composite===null?'—':String(d.composite);
  $('scCoverage').textContent=` / 100 · 權重覆蓋 ${fmt(d.coverage)}%`;
  $('scRows').innerHTML=d.rows.map(r=>`<tr><td>${esc(r['項目'])}</td><td>${r['原始值']===null?'<span class="mut">—</span>':fmt(r['原始值'],2)}</td><td>${esc(r['單位'])}</td>`
    +`<td>${r['分數']===null?'<span class="mut">N/A</span>':`<span class="rl-meter" title="${r['分數']} / 100"><i style="width:${r['分數']}%"></i></span><span class="rl-meter-n">${r['分數']}</span>`}</td>`
    +`<td>${fmt(r['權重%'],1)}</td><td class="rl-desc" title="${esc(r['說明'])}">${esc(r['說明'])}</td></tr>`).join('');
  $('scNote').textContent=d.composite!==null&&d.coverage<100?'有項目為 N/A（缺少權益曲線、滾動窗不足或沒有交易），綜合分數只按有資料的項目重新加權。':'';
}
function renderWeights(){
  const ctx=S.ctx,w=weightDraft();if(!ctx||!w)return;
  $('scSum').textContent=`權重總和 ${fmt(w.reduce((a,b)=>a+b,0),2)}%`;
  $('scWeights').innerHTML=ctx.labels.map((label,i)=>`<div class="rl-wrow">
    <span>${esc(label)}</span>
    <button type="button" class="icon-btn rl-step" data-i="${i}" data-d="-1" title="${esc(label)}權重減少 1"${w[i]<=0?' disabled':''}>−</button>
    <input type="range" min="0" max="100" step="0.01" value="${w[i]}" data-i="${i}" aria-label="${esc(label)}權重滑桿">
    <button type="button" class="icon-btn rl-step" data-i="${i}" data-d="1" title="${esc(label)}權重增加 1"${w[i]>=100?' disabled':''}>+</button>
    <input type="number" min="0" max="100" step="0.01" value="${w[i].toFixed(2)}" data-i="${i}" aria-label="${esc(label)}權重">
  </div>`).join('');
}
let weightTimer=0;
function setWeights(weights){
  G.setUi('rolling.scoreWeights',{scope:S.ctx.scope,weights});
  renderWeights();
  clearTimeout(weightTimer);weightTimer=setTimeout(()=>{loadScore();if(S.visible)load();},250);
}
function setWeight(i,value){
  const v=+value;if(!Number.isFinite(v)){renderWeights();return;}
  setWeights(balance(weightDraft(),S.ctx.defaults,i,v));
}
$('scWeights').addEventListener('click',e=>{const b=e.target.closest('.rl-step');if(b)setWeight(+b.dataset.i,weightDraft()[+b.dataset.i]+(+b.dataset.d));});
$('scWeights').addEventListener('change',e=>{const input=e.target.closest('input');if(input)setWeight(+input.dataset.i,input.value);});
$('scReset').onclick=()=>setWeights(balance([...S.ctx.defaults],S.ctx.defaults));
$('scSave').onclick=async()=>{
  try{const r=await G.api('/api/rolling/weights',{method:'PUT',body:{weights:weightDraft()}});S.ctx.saved=r.weights;G.toast(r.message);}
  catch(error){G.focusField($('scWeights').querySelector('input[type=number]')||$('scWeights'),`權重儲存失敗：${error.message}`);}
};
function closeWeights(){$('scPop').hidden=true;$('scOpen').setAttribute('aria-expanded','false');}
$('scOpen').onclick=async()=>{
  const open=$('scPop').hidden;
  if(open){await loadContext();renderWeights();}
  $('scPop').hidden=!open;$('scOpen').setAttribute('aria-expanded',String(open));
};
document.addEventListener('click',e=>{if(!$('scPop').hidden&&!e.target.closest('.rl-wpop'))closeWeights();});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('scPop').hidden){closeWeights();$('scOpen').focus();}});
if(overview)new MutationObserver(()=>{if(!overview.hidden)loadScore();}).observe(overview,{attributes:true,attributeFilter:['hidden']});

// ------------------------------------------------------------------ 註冊
G.registerTab('rolling','滾動評估',{
  el,
  show(){S.visible=true;loadContext().then(load);},
  hide(){S.visible=false;clearTimeout(S.timer);G.hideTip();closePop();},
});
G.onResults(()=>{if(S.visible)load();loadScore();});
G.onTheme(()=>{if(S.visible&&S.view?.chart)paint();});
loadScore();
})();
