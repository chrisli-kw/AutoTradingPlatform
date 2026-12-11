'use strict';
{
const $=id=>document.getElementById(id);
const TOKEN=document.querySelector('meta[name="gui-token"]').content;
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=v=>v===null||v===undefined||v===''||!isFinite(+v)?null:+v;
const fmt=(v,d=0)=>num(v)===null?'—':(+v).toLocaleString('zh-TW',{minimumFractionDigits:d,maximumFractionDigits:d});
const signed=(v,d=0)=>num(v)===null?'—':(v>0?'+':'')+fmt(v,d);
const cls=v=>num(v)===null?'mut':v>0?'up':v<0?'down':'flat';
const hms=text=>String(text||'').slice(11,19);

async function api(path,{method='GET',body}={}){
  const options={method,headers:{'X-GUI-Token':TOKEN}};
  if(body!==undefined){options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
  const response=await fetch(path,options);
  let data=null;try{data=await response.json();}catch(_){data=null;}
  if(!response.ok)throw new Error(data?.detail||data?.error||`${response.status} ${response.statusText}`);
  return data;
}
let toastTimer=0;
function toast(message,error=false){
  // 有開著的對話框 (modal) 時把提示放進對話框，才不會被遮罩蓋住
  const el=$('toast'),host=[...document.querySelectorAll('dialog[open]')].pop()||document.body;if(el.parentElement!==host)host.append(el);
  el.textContent=message;el.classList.toggle('error',error);el.classList.add('show');
  clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove('show'),3200);
}

// ------------------------------------------------------------------ 偏好設定 (存在 runtime/gui/preferences.json)
let prefs={theme:'dark',collapsed:false,page:'live',account:'',target:'',scale:'1',level:'all',line:false};
let prefTimer=0,prefPatch={};
function savePrefs(patch){
  // ui 是模組選擇的命名空間：以 key 合併，不整個覆蓋
  if(patch.ui){prefs.ui={...(prefs.ui||{}),...patch.ui};prefPatch.ui={...(prefPatch.ui||{}),...patch.ui};const {ui,...rest}=patch;patch=rest;}
  Object.assign(prefs,patch);Object.assign(prefPatch,patch);
  clearTimeout(prefTimer);
  prefTimer=setTimeout(()=>{const body=prefPatch;prefPatch={};api('/api/prefs',{method:'PUT',body}).catch(()=>{});},300);
}

// ------------------------------------------------------------------ 外觀
function applyTheme(theme){
  document.documentElement.dataset.theme=theme;
  try{localStorage.setItem('gui-theme',theme);}catch(_){}
  $('theme').setAttribute('aria-label',theme==='dark'?'切換為淺色':'切換為深色');
  rebuildChart();
  if(typeof wsEditorTheme==='function'){wsEditorTheme();ws.chartKey='';wsRenderOverview();if(pf.data)wsRenderPerf();notifyTheme();}
}
$('theme').onclick=()=>{
  const theme=prefs.theme==='dark'?'light':'dark';
  savePrefs({theme});applyTheme(theme);
};

// ------------------------------------------------------------------ 選單
const TITLES={live:'即時監控',payoff:'期權獲利曲線模擬',options:'市場資訊 · 選擇權',research:'① 資料研究 & 分析',workspace:'② 策略編輯 & 測試',trades:'③ 回測結果分析',users:'使用者專區'};
const BT_PAGES=['research','workspace','trades'];
let page='live';
$('collapse').onclick=()=>{
  const collapsed=$('app').toggleAttribute('data-collapsed');
  $('collapse').setAttribute('aria-label',collapsed?'展開選單':'收合選單');savePrefs({collapsed});
};
$('menu').onclick=()=>{$('app').dataset.open='';};
$('scrim').onclick=()=>$('app').removeAttribute('data-open');
addEventListener('keydown',e=>{if(e.key==='Escape')$('app').removeAttribute('data-open');});

function route(){
  let next=location.hash.slice(1);
  if(next==='maxqty'||(!TITLES[next]&&prefs.page==='maxqty')){  // 策略 max_qty 已併入使用者專區
    history.replaceState(null,'','#users');next='users';requestAnimationFrame(()=>$('maxqtyCard')?.scrollIntoView({block:'start'}));
  }
  if(!TITLES[next]){next=TITLES[prefs.page]?prefs.page:'live';history.replaceState(null,'','#'+next);}
  page=next;
  const native=page==='workspace',modulePage=!native&&!!registry.pages[page];
  $('live').hidden=page!=='live';$('users').hidden=page!=='users';$('ws').hidden=!native;
  for(const [name,handlers] of Object.entries(registry.pages)){const show=page===name;if(handlers.el)handlers.el.hidden=!show;if(!show&&handlers.hide)try{handlers.hide();}catch(_){}}
  // 頁首右上角每一頁都一樣：報價、交易帳號、監控狀態、設定、主題
  $('workspaceTag').hidden=!BT_PAGES.includes(page)||!$('workspaceTag').textContent;
  $('pageTitle').textContent=TITLES[page];document.title=`${TITLES[page]} · AutoTradingPlatform`;
  document.querySelectorAll('.side-nav a').forEach(a=>a.toggleAttribute('aria-current',a.dataset.p===page));
  $('app').removeAttribute('data-open');
  if(prefs.page!==page)savePrefs({page});
  if(native)wsShow();
  if(modulePage)try{registry.pages[page].show(takeNav(page)?.payload);}catch(error){console.error(error);}
  renderHeaderTools();
  renderTicker();renderStatus();
  if(page==='live'){renderLive(true);}
  if(page==='users')loadUsers();
}
addEventListener('hashchange',route);

// ------------------------------------------------------------------ 帳號與即時推送
let accounts=[],strategies=[],account='';
let live=emptyLive();
function emptyLive(){return {status:{},account:{},kbars:{bars:{}},features:{columns:[]},events:[],log:[],active:false,received:false};}
let source=null;
function connect(){
  if(source)source.close();
  live=emptyLive();renderStatus();renderLive(true);
  source=new EventSource('/api/stream?account='+encodeURIComponent(account));
  source.onopen=()=>{$('connection').textContent='已連線 · 每秒更新';$('connection').classList.remove('bad');};
  source.onerror=()=>{$('connection').textContent='連線中斷，重新連線中…';$('connection').classList.add('bad');};
  source.onmessage=event=>{
    let item;try{item=JSON.parse(event.data);}catch(_){return;}
    handle(item);
  };
}
function handle(item){
  if(item.type==='meta'){meta(item);return;}
  live.received=true;
  if(item.type==='status'){const before=quoteKey();live.status=item.data||{};live.active=!!live.status.active;if(quoteKey()!==before)chartDirty=true;}
  else if(item.type==='active')live.active=item.active;
  else if(item.type==='account')live.account=item.data||{};
  else if(item.type==='kbars'){live.kbars=item.data||{bars:{}};chartDirty=true;}
  else if(item.type==='kfeatures'){live.features={columns:item.columns||[],freqs:item.freqs||null,updated_at:item.updated_at};if($('featPick').open)renderFeatPicker();else $('featCount').textContent=selectedFeatures().length||'';loadFeatures(false);}
  else if(item.type==='events'){if(item.reset)live.events=[];live.events.push(...item.rows);chartDirty=true;}
  else if(item.type==='log'){if(item.reset)live.log=[];live.log.push(...item.lines);if(live.log.length>2000)live.log=live.log.slice(-1500);logDirty=true;}
  scheduleRender();
}
let renderFrame=0;
function scheduleRender(){if(!renderFrame)renderFrame=requestAnimationFrame(()=>{renderFrame=0;renderStatus();renderLive(false);renderTicker();});}

function renderAccounts(){
  const sel=$('accounts');
  sel.innerHTML=accounts.length?accounts.map(a=>`<option value="${esc(a)}">${esc(a)}</option>`).join(''):'<option value="">尚無帳號</option>';
  sel.value=account;
}
$('accounts').onchange=()=>{
  account=$('accounts').value;savePrefs({account});connect();featData={key:'',t:[],v:{}};
  toast(`已切換至 ${account}`);
};

const STATUS_LABELS={running:'監控中',paused:'暫停中',starting:'啟動中',stopping:'停止中',reconnecting:'斷線恢復中',restarting:'自動重啟中',stopped:'已停止',error:'異常'};
function statusState(status,active){
  const state=status.status||'';
  if(['running','paused','starting','stopping','reconnecting','restarting'].includes(state)&&!active)return 'stopped';
  return state||'stopped';
}
let sidebarAccounts={};
function meta(item){
  sidebarAccounts=item.accounts||{};
  const names=Object.keys(sidebarAccounts);
  if(names.join('|')!==accounts.join('|')&&names.length){
    accounts=names;if(!accounts.includes(account)){account=accounts[0];savePrefs({account});connect();}
    renderAccounts();
  }
  const running=names.filter(n=>sidebarAccounts[n].active);
  $('navLive').textContent=account?`${account} · ${STATUS_LABELS[statusState(live.status,live.active)]||'—'}${running.length>1?` · ${running.length} 個執行中`:''}`:'';
}

// ------------------------------------------------------------------ 即時監控：數字與表格
const FILTER=()=>live.status.filter_outs||[];
// 與交易程式 _is_filter_out_target 相同的規則
const excluded=code=>{const list=FILTER(),c=String(code);return list.includes(c)||(list.includes('TXO')&&c.startsWith('TXO'))||(list.includes('Call')&&c.endsWith('C'))||(list.includes('Put')&&c.endsWith('P'));};
const SCALES=[['1','1 分'],['5','5 分'],['15','15 分'],['60','60 分']];
const LEVELS=[['all','全部'],['order','下單/成交'],['warn','警告'],['error','錯誤']];

function chips(el,items,current,onPick){
  el.innerHTML=items.map(([v,l])=>`<button type="button" class="chip" data-v="${esc(v)}" aria-pressed="${v===current}">${esc(l)}</button>`).join('');
  el.onclick=e=>{const b=e.target.closest('button');if(b)onPick(b.dataset.v);};
}
function deals(){return live.events.filter(e=>e.kind==='deal');}
function orderReason(deal){
  // 成交回報沒有原因：取同標的、同方向、時間不晚於成交的最近一筆委託
  let found=null;
  for(const e of live.events){if(e.kind==='order'&&e.target===deal.target&&e.action===deal.action&&e.time<=deal.time)found=e;}
  return found?.reason||'';
}
function positionsList(){
  const rows=[];
  for(const records of Object.values(live.status.positions||{}))for(const r of records)rows.push(r);
  return rows;
}
// 圖表商品：策略監控中的商品 (target_strategy 有對應策略) 與指數 (001、101 這類三碼數字)；FILTER_OUT 不列
const isIndex=code=>/^(TSE|OTC)?\d{3}$/.test(code);
function chartTargets(){
  const names=Object.keys(live.kbars.bars||{}),map=live.status.target_strategy||{};
  let list=names.filter(n=>!excluded(n)&&(map[n]||isIndex(n)));
  if(!list.length)list=names.filter(n=>!excluded(n));
  return list.sort((a,b)=>(/^\d/.test(a)-/^\d/.test(b))||a.localeCompare(b));
}
function currentTarget(){
  const names=chartTargets();
  if(prefs.target&&names.includes(prefs.target))return prefs.target;
  const held=positionsList().find(p=>names.includes(p.code));
  return held?.code||names[0]||'';
}

let logDirty=true,lastControlsKey='';
// 頁首監控狀態燈：每一頁都顯示，不限即時監控頁
function renderStatus(){
  const state=statusState(live.status,live.active);
  $('status').className='pill '+state;$('statusText').textContent=STATUS_LABELS[state]||state;
}
function renderLive(full){
  if(page!=='live'){return;}
  const s=live.status,a=live.account,target=currentTarget();
  const state=statusState(s,live.active);

  // 摘要
  const allDeals=deals(),kept=allDeals.filter(d=>!excluded(d.target)),positions=positionsList();
  const keptPositions=positions.filter(p=>!excluded(p.code));
  const realized=kept.reduce((sum,d)=>sum+(num(d.realized)||0),0);
  const unrealized=keptPositions.reduce((sum,p)=>sum+(num(p.unrealized)||0),0);
  const excludedCodes=[...new Set([...allDeals.filter(d=>excluded(d.target)).map(d=>d.target),...positions.filter(p=>excluded(p.code)).map(p=>p.code)])];
  const quote=(s.quotes||{})[target]||{},bars=(live.kbars.bars||{})[target]||[];
  const price=num(quote.price)??(bars.length?bars[bars.length-1][4]:null),first=prevClose(target)??(bars.length?bars[0][1]:null);
  const change=price!==null&&first?price-first:null;
  const held=positions.filter(p=>p.code===target);
  const heldQty=held.reduce((sum,p)=>sum+(num(p.quantity)||0),0);
  const margin=a.margin||{};
  $('strip').innerHTML=[
    ['權益數',fmt(margin.equity_amount??margin.equity),`<span class="mut">${a.queried_at?'啟動時 '+hms(a.queried_at):'尚未查詢'}</span>`],
    ['可用保證金',fmt(margin.available_margin),'<span class="mut">啟動時查詢</span>'],
    ['今日損益',`<span class="${cls(realized+unrealized)}">${signed(realized+unrealized)}</span>`,`<span class="mut">已實現 ${signed(realized)} · 未實現 ${signed(unrealized)}${excludedCodes.length?` · 排除 ${excludedCodes.length} 檔`:''}</span>`],
    [`${esc(target||'商品')} 現價`,`<span class="${change===null?'':cls(change)}">${fmt(price)}</span>`,change===null?'<span class="mut">—</span>':`<span class="${cls(change)}">${signed(change)}（${signed(change/first*100,2)}%）</span><span class="mut"> ${prevClose(target)!==null?'較昨收':'較開盤'}</span>`],
    ['持倉',heldQty?`${held[0].action==='Sell'?'空':'多'} ${fmt(heldQty)}`:'無',heldQty?`<span class="mut">均價 ${fmt(held[0].cost_price,1)}</span>`:'<span class="mut">—</span>'],
    ['帳戶餘額',fmt(a.balance),`<span class="mut">${a.balance_at?'更新 '+hms(a.balance_at):'—'}</span>`],
  ].map(([l,v,sub])=>`<div class="fig"><small>${l}</small><b>${v}</b>${sub}</div>`).join('');

  // 圖表商品與週期
  const names=chartTargets();
  if(full||$('targets').dataset.names!==names.join('|')||$('targets').dataset.current!==target){
    $('targets').dataset.names=names.join('|');$('targets').dataset.current=target;
    $('targets').innerHTML=names.length?names.map(n=>`<option value="${esc(n)}"${n===target?' selected':''}>${esc(n)}</option>`).join(''):'<option value="">—</option>';
  }
  if(full){
    chips($('scales'),SCALES,prefs.scale,v=>{savePrefs({scale:v});chartFit=true;chartDirty=true;renderLive(true);if($('featPick').open)renderFeatPicker();else $('featCount').textContent=selectedFeatures().length||'';});
    chips($('levels'),LEVELS,prefs.level,v=>{savePrefs({level:v});logDirty=true;renderLive(true);});
  }
  $('lastTick').textContent=quote.time?`最後成交 ${String(quote.time).slice(11,19)} · ${fmt(quote.price)}`:'';

  // 持倉與停損停利
  const strategyName=(s.target_strategy||{})[target]||held[0]?.strategy||'';
  const info=(s.strategy_info||{})[strategyName]||{};
  const stopLoss=num(info.stop_loss_price),stopProfit=num(info.stop_profit_price);
  const maxQty=info.max_qty&&typeof info.max_qty==='object'?info.max_qty[target]:info.max_qty;
  $('position').innerHTML=[
    ['策略',strategyName?`${esc(strategyName)}${info.mode?' · '+esc(info.mode):''}`:'—'],
    ['持倉',heldQty?`${fmt(heldQty)}${maxQty!==undefined&&maxQty!==null?`（max_qty ${esc(maxQty)}）`:''}`:'0'],
    ['平均成本',heldQty?fmt(held[0].cost_price,1):'—'],
    ['未實現損益',heldQty?`<span class="${cls(held.reduce((x,p)=>x+(num(p.unrealized)||0),0))}">${signed(held.reduce((x,p)=>x+(num(p.unrealized)||0),0))}</span>`:'—'],
    ['停利價',heldQty&&stopProfit!==null?`<span class="down">${fmt(stopProfit)}</span>`:'—'],
    ['停損價',heldQty&&stopLoss!==null?`<span class="up">${fmt(stopLoss)}</span>`:'—'],
    ['距停損',heldQty&&stopLoss!==null&&price!==null?`${fmt(Math.abs(price-stopLoss))} 點`:'—'],
  ].map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('');
  $('excluded').innerHTML=excludedCodes.length
    ?'未計入今日損益（FILTER_OUT）：'+excludedCodes.map(c=>`<b>${esc(c)}</b>`).join('、')
    :FILTER().length?`FILTER_OUT 的 ${FILTER().length} 檔標的今日沒有成交或持倉；今日損益只計入監控中的標的。`:'今日損益只計入監控中的標的。';

  // 策略版本
  const hot=s.hot_reload||{},sw=hot.last_switch;
  $('strategy').innerHTML=[
    ['執行版本',hot.head?`<span class="tag">${esc(hot.head)}</span>`:'—'],
    ['commit',esc(hot.subject||'—')],
    ['上次熱切換',sw?`${esc(hms(sw.time)||sw.time)} → ${esc(sw.head||'')}${num(sw.elapsed_ms)!==null?`（${fmt(sw.elapsed_ms,1)} ms）`:''}`:'—（啟動版本）'],
    ['自動切換',hot.enabled?`每 ${esc(hot.interval)} 秒檢查`:'<span class="mut">未啟用</span>'],
    ['策略',esc((s.strategies||[]).filter(n=>!String(n).startsWith('_')).join('、')||'—')],
  ].map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('');

  // 今日成交
  // FILTER_OUT 的商品不列入今日成交 (與今日損益一致)
  const hiddenDeals=allDeals.length-kept.length;
  $('fillCount').textContent=`${kept.length} 筆${hiddenDeals?`（排除 ${hiddenDeals} 筆）`:''}`;
  $('fills').innerHTML=kept.length?kept.slice().reverse().map(d=>{
    const out=excluded(d.target),buy=d.action==='Buy';
    return `<tr class="${out?'excluded':''}"><td>${esc(hms(d.time))}</td><td>${esc(d.target)}${out?' <span class="tag">排除</span>':''}</td><td class="${out?'':buy?'up':'down'}">${buy?'買進':'賣出'}${d.simulated?' <span class="tag">模擬</span>':''}</td><td class="n">${fmt(d.price,num(d.price)%1?1:0)}</td><td class="n">${fmt(d.quantity)}</td><td class="n ${out?'':cls(d.realized)}">${num(d.realized)===null?'—':signed(d.realized)}</td><td>${esc(orderReason(d))}</td></tr>`;
  }).join(''):'<tr><td colspan="7" class="empty">今日尚無成交</td></tr>';

  // 帳戶資金
  $('acctNote').textContent=a.queried_at?`${a.simulate?'模擬帳戶 · ':''}啟動時 ${hms(a.queried_at)} 查詢一次`:'交易程式啟動後寫入';
  $('account').innerHTML=[
    ['帳戶餘額',fmt(a.balance)],['權益數',fmt(margin.equity_amount??margin.equity)],['可用保證金',fmt(margin.available_margin)],
    ['原始保證金',fmt(margin.initial_margin)],['維持保證金',fmt(margin.maintenance_margin)],
    ['風險指標',num(margin.risk_indicator)===null?'—':fmt(margin.risk_indicator,2)+'%'],['今日數據用量',num(a.usage_mb)===null?'—':fmt(a.usage_mb,2)+' MB'],
  ].map(([k,v])=>`<tr><td class="mut">${k}</td><td class="n">${v}</td></tr>`).join('');

  // 控制台
  const controlsKey=[account,state,live.active].join('|');
  if(controlsKey!==lastControlsKey){lastControlsKey=controlsKey;resetStop();}
  $('start').disabled=!account||live.active;
  $('pause').disabled=!live.active||state==='paused';
  $('resume').disabled=!live.active||state!=='paused';
  $('stop').disabled=!live.active;
  $('pid').textContent=s.pid?`PID ${s.pid}`:'';
  $('statusMessage').textContent=s.message?`${hms(s.updated_at)} ${s.message}`:'';
  const h=s.health||{};
  const age=s.updated_at?Math.max(0,(Date.now()-new Date(s.updated_at.replace(' ','T')).getTime())/1000):null;
  $('health').innerHTML=[
    ['Heartbeat',age===null?'—':`<span class="${live.active?'down':'mut'}">${age<90?Math.round(age)+' 秒前':hms(s.updated_at)}</span>`],
    ['最後 tick',num(h.last_tick_age)===null?'—':`<span class="${h.last_tick_age>60?'warn':''}">${fmt(h.last_tick_age,1)} 秒前</span>`],
    ['連線',h.ready===true?'<span class="down">正常</span>':h.ready===false?'<span class="warn">恢復中</span>':'—'],
    ['今日自動重啟',num(h.auto_restarts_today)===null?'—':`${h.auto_restarts_today} 次`],
    ['Telegram 待送',num(h.telegram_pending)===null?'—':`${h.telegram_pending} 則`],
  ].map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('');

  if(logDirty||full)renderLog();
  if(chartDirty||full)drawChart();
}

function logKind(line){
  if(/ERROR|CRITICAL|Traceback|Exception/.test(line))return 'e';
  if(/WARNING/.test(line))return 'w';
  if(/\[(Open|Close|Order|Deal|RaisePosition|StopProfit|StopLoss)\]|委託|成交|下單|【/.test(line))return 'o';
  return 'i';
}
function renderLog(){
  logDirty=false;
  const el=$('log'),stick=el.scrollHeight-el.scrollTop-el.clientHeight<40;
  const keep={all:()=>true,order:k=>k==='o',warn:k=>k==='w'||k==='e',error:k=>k==='e'}[prefs.level]||(()=>true);
  const lines=live.log.slice(-600).map(l=>[logKind(l),l]).filter(([k])=>keep(k));
  el.innerHTML=lines.length?lines.map(([k,l])=>`<span class="${k}">${esc(l)}</span>`).join('\n'):'<span class="i">尚無 log</span>';
  if(stick)el.scrollTop=el.scrollHeight;
}

// 控制按鈕：停止需要按第二次確認
let stopArmed=false,stopTimer=0;
function resetStop(){stopArmed=false;clearTimeout(stopTimer);$('stop').textContent='停止';}
async function control(path,body){
  try{const result=await api(path,{method:'POST',body});toast(result.message,!result.ok);}
  catch(error){toast(error.message,true);}
}
$('start').onclick=()=>control(`/api/trader/${encodeURIComponent(account)}/start`);
$('pause').onclick=()=>control(`/api/trader/${encodeURIComponent(account)}/command`,{command:'pause'});
$('resume').onclick=()=>control(`/api/trader/${encodeURIComponent(account)}/command`,{command:'resume'});
$('stop').onclick=()=>{
  if(!stopArmed){stopArmed=true;$('stop').textContent='再按一次確認停止';stopTimer=setTimeout(resetStop,4000);return;}
  resetStop();control(`/api/trader/${encodeURIComponent(account)}/command`,{command:'stop'});
};

// ------------------------------------------------------------------ K 棒圖 / 折線圖
// 時間軸固定為整個交易時段 (日盤 08:45–13:45、夜盤 15:00–05:00)：開盤第一根從最左邊畫起，K 棒寬度不隨根數變化
const PRICE_AXIS=84;  // 主圖與指標副圖的價格軸同寬，K 棒才會上下對齊
let chart=null,main=null,volume=null,priceLines=[],chartDirty=true,chartFit=true,chartKey='';
function cssColor(name){const probe=document.createElement('span');probe.style.color=`var(${name})`;document.body.append(probe);const c=getComputedStyle(probe).color;probe.remove();return c;}
const alpha=(rgb,a)=>rgb.replace(/^rgb\((.*)\)$/,`rgba($1,${a})`);
function rebuildChart(){dropSubChart();indSeries=new Map();if(chart){chart.remove();chart=null;main=null;}chartDirty=true;chartFit=true;if(page==='live')drawChart();}
function buildChart(){
  if(!window.LightweightCharts){$('chartEmpty').textContent='K 棒圖套件未載入';return false;}
  const c={surface:cssColor('--surface'),muted:cssColor('--muted'),line:cssColor('--line'),up:cssColor('--up'),down:cssColor('--down')};
  chart=LightweightCharts.createChart($('chart'),{autoSize:true,
    layout:{background:{color:c.surface},textColor:c.muted,fontFamily:'"Segoe UI","Microsoft JhengHei",sans-serif'},
    grid:{vertLines:{color:c.line},horzLines:{color:c.line}},rightPriceScale:{borderColor:c.line,minimumWidth:PRICE_AXIS},
    timeScale:{borderColor:c.line,timeVisible:true,secondsVisible:false,fixLeftEdge:true,fixRightEdge:true},crosshair:{mode:0},localization:{locale:'zh-TW'}});
  chart.mode=prefs.line?'line':'candle';
  main=prefs.line
    // 折線：以昨收為基準，上方 (上漲) 紅色、下方 (下跌) 綠色
    ?chart.addBaselineSeries({baseValue:{type:'price',price:0},lineWidth:2,
      topLineColor:c.up,topFillColor1:alpha(c.up,.28),topFillColor2:alpha(c.up,.04),
      bottomLineColor:c.down,bottomFillColor1:alpha(c.down,.04),bottomFillColor2:alpha(c.down,.28)})
    :chart.addCandlestickSeries({upColor:c.up,downColor:c.down,borderVisible:false,wickUpColor:c.up,wickDownColor:c.down});
  volume=chart.addHistogramSeries({priceFormat:{type:'volume'},priceScaleId:''});
  volume.priceScale().applyOptions({scaleMargins:{top:.82,bottom:0}});
  featSeries={};
  // 成交點放在圖的上下兩條帶狀區 (賣在上、買在下，緊貼成交量上方)，不再壓在 K 棒或折線上
  const band=(id,top,bottom)=>{const s=chart.addLineSeries({priceScaleId:id,color:'rgba(0,0,0,0)',lineWidth:1,lineVisible:false,pointMarkersVisible:false,
    lastValueVisible:false,priceLineVisible:false,crosshairMarkerVisible:false,autoscaleInfoProvider:()=>({priceRange:{minValue:-1,maxValue:1}})});
    s.priceScale().applyOptions({scaleMargins:{top,bottom}});return s;};
  chart.sellMarks=band('sellMarks',.01,.95);chart.buyMarks=band('buyMarks',.74,.21);
  chart.subscribeCrosshairMove(param=>{featHover=param.time?param:null;renderFeatLegend();barTip(param,$('chart'));});
  chart.timeScale().subscribeVisibleLogicalRangeChange(()=>queueMarkLines());
  main.priceScale().applyOptions({scaleMargins:{top:.08,bottom:.27}});
  chart.colors=c;
  return true;
}
// K 棒時間標在該根結束時 (交易程式 1 分 K 與 resample(closed='right', label='right') 相同)：
// 1 分 K 先對齊整分，其他週期歸到「結束時間」為週期整數倍的那一根 (5 分 K 的 08:50 = 08:46~08:50)
const bucketOf=(t,size)=>{const m=Math.round(t/60)*60;return Math.ceil(m/size)*size;};
function aggregate(bars,minutes){
  const size=minutes*60,out=[];
  for(const [t,o,h,l,c,v] of bars){
    const bucket=bucketOf(t,size),last=out[out.length-1];
    if(last&&last[0]===bucket){last[2]=Math.max(last[2],h);last[3]=Math.min(last[3],l);last[4]=c;last[5]+=v||0;}
    else out.push([bucket,o,h,l,c,v||0]);
  }
  return out;
}
function clockSeconds(text){
  const m=/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})/.exec(text||'');
  return m?Date.UTC(+m[1],m[2]-1,+m[3],+m[4],+m[5],+m[6])/1000:null;
}
// 昨收：優先用券商報價的參考價 (現價 − 漲跌)，其次用 K 棒推算的開盤前收盤
function prevClose(target){return num(((live.status.quotes||{})[target]||{}).reference)??num((live.kbars.prev_close||{})[target]);}
// 開盤前的歷史 K 棒 (交易程式啟動前最多 35 天)：每個帳號／商品只抓一次，交易程式重啟後再抓
let liveHistory={key:'',bars:[],started:null,loading:''};
function loadHistory(target){
  const key=`${account}|${target}|${live.status.pid||''}|${live.kbars.session?.open||''}`;
  if(!target||liveHistory.key===key||liveHistory.loading===key)return;
  liveHistory.loading=key;
  api(`/api/live/history?account=${encodeURIComponent(account)}&target=${encodeURIComponent(target)}`).then(data=>{
    if(liveHistory.loading!==key)return;
    liveHistory={key,bars:(data.bars||[]).filter(b=>b[4]!==null),started:clockSeconds(data.started_at),loading:''};
    chartFit=true;chartDirty=true;drawChart();
  }).catch(()=>{if(liveHistory.loading===key)liveHistory.loading='';});
}
// 第 N 根：交易程式 NowTargets 的即時報價 (KBar data 最後一根是 N-1)；K 棒時間標在該分鐘結束時
function nowBar(target,lastTime){
  const q=(live.status.quotes||{})[target]||{},price=num(q.price),t=clockSeconds(q.time);
  if(price===null||t===null||lastTime===null||t<lastTime)return null;
  const b=q.bar||{},time=Math.max(lastTime-lastTime%60+60,t-t%60+60);
  const o=num(b.Open)??price,h=num(b.High)??price,l=num(b.Low)??price;
  return [time,o,Math.max(h,price),Math.min(l,price),price,num(b.Volume)||0];
}
function quoteKey(){const q=(live.status.quotes||{})[currentTarget()]||{};return `${q.time}|${q.price}`;}
// 成交點與 K 棒之間的虛線
function drawMarkLines(){
  const svg=$('markLines');if(!svg)return;
  if(!chart||!chart.markLines?.length){svg.innerHTML='';return;}
  const ts=chart.timeScale(),out=[];
  const yBuy=chart.buyMarks.priceToCoordinate(0),ySell=chart.sellMarks.priceToCoordinate(0);
  for(const m of chart.markLines){
    const x=ts.timeToCoordinate(m.time),y=main.priceToCoordinate(m.price),yBand=m.buy?yBuy:ySell;
    if(x===null||y===null||yBand===null)continue;
    // 從標示 (箭頭外側留一點距離) 畫到成交價
    const from=m.buy?yBand-10:yBand+10;
    out.push(`<line x1="${x}" x2="${x}" y1="${from}" y2="${y}" stroke="${m.color}" stroke-dasharray="3 3" stroke-width="1" opacity=".8"/><circle cx="${x}" cy="${y}" r="2.5" fill="${m.color}"/>`);
  }
  svg.innerHTML=out.join('');
}
let markFrame=0;
const queueMarkLines=()=>{if(!markFrame)markFrame=requestAnimationFrame(()=>{markFrame=0;drawMarkLines();});};
function drawChart(){
  if(page!=='live')return;
  if(selectedFeatures().length)loadFeatures(false);
  const target=currentTarget(),today=((live.kbars.bars||{})[target]||[]).filter(b=>b[4]!==null);
  loadHistory(target);
  const history=liveHistory.key.startsWith(`${account}|${target}|`)?liveHistory.bars:[];
  const firstToday=today.length?today[0][0]:Infinity;
  const raw=[...history.filter(b=>b[0]<firstToday),...today];
  const lastTime=raw.length?raw[raw.length-1][0]:null,current=raw.length?nowBar(target,lastTime):null;
  if(current)raw.push(current);
  $('chartEmpty').hidden=raw.length>0;
  if(chart&&chart.mode!==(prefs.line?'line':'candle')){dropSubChart();indSeries=new Map();chart.remove();chart=null;main=null;chartFit=true;}
  if(!raw.length){if(chart){main.setData([]);volume.setData([]);main.setMarkers([]);for(const m of [chart.buyMarks,chart.sellMarks]){m.setData([]);m.setMarkers([]);}chart.markLines=[];drawMarkLines();drawFeatures([],1);drawIndicators([],[]);}chartDirty=false;return;}
  if(!chart&&!buildChart())return;
  chartDirty=false;
  const c=chart.colors,minutes=+prefs.scale||1,session=live.kbars.session||null;
  const bars=aggregate(raw,minutes);
  const base=prevClose(target)??(today[0]||raw[0])[1];
  // 整個時段的時間格：沒有成交的時間以空白點補齊 (歷史 K 棒接在左邊)
  const grid=[];
  if(session&&session.close>session.open){const size=minutes*60;for(let t=bucketOf(session.open+60,size);t<=bucketOf(session.close,size);t+=size)grid.push(t);}
  const byTime=new Map(bars.map(b=>[b[0],b]));
  chart.barsByTime=byTime;
  const times=[...new Set([...grid,...bars.map(b=>b[0])])].sort((a,b)=>a-b);
  if(chart.mode==='line'){
    main.applyOptions({baseValue:{type:'price',price:base}});
    main.setData(times.map(t=>{const b=byTime.get(t);return b?{time:t,value:b[4]}:{time:t};}));
  }else{
    main.setData(times.map(t=>{const b=byTime.get(t);return b?{time:t,open:b[1],high:b[2],low:b[3],close:b[4]}:{time:t};}));
  }
  volume.setData(times.map(t=>{const b=byTime.get(t);return b?{time:t,value:b[5]||0,color:alpha(b[4]>=b[1]?c.up:c.down,.35)}:{time:t};}));
  // 成交點：對齊到所在的 K 棒
  const barTimes=bars.map(b=>b[0]),marks={buy:[],sell:[]};chart.markLines=[];
  for(const d of deals()){
    if(d.target!==target)continue;
    const t=clockSeconds(d.time);if(t===null)continue;
    // 成交當下那一分鐘的 K 棒 (時間標在結束時)，再歸到目前週期的那一根
    const own=Math.ceil(Math.ceil(t/60)*60/(minutes*60))*minutes*60;
    let i=barTimes.length-1;while(i>=0&&barTimes[i]>own)i--;
    if(i<0)continue;
    const buy=d.action==='Buy',price=num(d.price),color=buy?c.up:c.down;
    // 文字附上成交價，因為標記不再貼著該價位
    (buy?marks.buy:marks.sell).push({time:barTimes[i],position:buy?'aboveBar':'belowBar',color,shape:buy?'arrowUp':'arrowDown',
      text:`${buy?'買':'賣'} ${d.quantity}${price===null?'':' @'+fmt(price,price%1?1:0)}`});
    chart.markLines.push({time:barTimes[i],price:price??bars[i][4],buy,color});
  }
  main.setMarkers([]);
  for(const [side,series] of [['buy',chart.buyMarks],['sell',chart.sellMarks]]){
    const list=marks[side].sort((a,b)=>a.time-b.time);
    series.setData([...new Set(list.map(m=>m.time))].map(time=>({time,value:0})));
    series.setMarkers(list);
  }
  priceLines.forEach(l=>main.removePriceLine(l));priceLines=[];
  const line=(price,color,style,title)=>{if(num(price)!==null)priceLines.push(main.createPriceLine({price:+price,color,lineWidth:1,lineStyle:style,axisLabelVisible:true,title}));};
  if(prevClose(target)!==null)line(prevClose(target),c.muted,1,'昨收');
  const s=live.status,held=positionsList().filter(p=>p.code===target&&num(p.quantity));
  if(held.length){
    const info=(s.strategy_info||{})[(s.target_strategy||{})[target]||held[0].strategy]||{};
    line(info.stop_profit_price,c.down,2,'停利');line(info.stop_loss_price,c.up,2,'停損');line(held[0].cost_price,c.muted,0,'均價');
  }
  drawFeatures(bars,minutes);
  drawIndicators(bars,times);
  // 最新一根 (第 N 根) 在時間格中的位置
  const lastIndex=times.indexOf(bars[bars.length-1][0]);
  const key=[target,prefs.scale,chart.mode,session?.open,liveHistory.key].join('|');
  const ts=chart.timeScale();
  // 預設 K 棒寬度：1 分 K 每根約 3.3px (約 8 小時一屏)，其他週期顯示相同的時間長度；不論週期一屏至少 100 根
  const width=$('chart').clientWidth||1200,perScreen=Math.max(100,Math.round(width/3.3/minutes));
  if(chartFit||key!==chartKey){
    chartKey=key;chartFit=false;
    // X 軸起點：監控程式啟動當下 (早於開盤則從開盤開始)；若右邊畫滿，讓最新的 K 棒留在最右邊
    const started=Math.max(liveHistory.started??-Infinity,session?.open??-Infinity);
    let from=times.findIndex(t=>t>=started);if(from<0)from=0;
    // 啟動後的 K 棒不到 100 根時往前補 (含開盤前的歷史)，總共不足 100 根就全部畫出
    from=Math.max(0,Math.min(from,lastIndex-99));
    if(lastIndex>=from+perScreen-1)from=lastIndex-perScreen+2;
    if(times.length<=perScreen)ts.fitContent();
    else ts.setVisibleLogicalRange({from:from-.5,to:from+perScreen-.5});
  }else if(prefs.follow!==false){
    // 固定最新 K 棒：最新一根跑出右邊時，整個畫面往右移
    const range=ts.getVisibleLogicalRange();
    if(range&&lastIndex>range.to-1.5){const shift=lastIndex-range.to+1.5;ts.setVisibleLogicalRange({from:range.from+shift,to:range.to+shift});}
  }
  queueMarkLines();
}
$('targets').addEventListener('change',()=>{savePrefs({target:$('targets').value});chartFit=true;chartDirty=true;renderLive(true);});
$('lineMode').addEventListener('change',()=>{savePrefs({line:$('lineMode').checked});chartFit=true;drawChart();});
$('followLatest').addEventListener('change',()=>{savePrefs({follow:$('followLatest').checked});if($('followLatest').checked){chartDirty=true;drawChart();}});
new ResizeObserver(queueMarkLines).observe($('chart'));

// ------------------------------------------------------------------ K 棒特徵疊圖
const FEAT_COLORS=['#f0b44c','#b48cff','#38bdf8','#f472b6','#a3e635','#fb923c','#22d3ee','#e879f9','#facc15','#94a3b8','#c084fc','#2dd4bf'];
let featData={key:'',t:[],v:{}},featSeries={},featFetch=0,featHover=null;
const featColor=name=>FEAT_COLORS[Math.max(0,(prefs.features||[]).indexOf(name))%FEAT_COLORS.length];
// 目前週期的 K 棒表 (1T/5T/15T/60T) 有的特徵欄位；交易程式沒有該週期時用 1 分 K 的欄位
const featFreq=()=>`${+prefs.scale||1}T`;
function featColumns(){return (live.features?.freqs||{})[featFreq()]||live.features?.columns||[];}
function selectedFeatures(){const cols=featColumns();return (prefs.features||[]).filter(n=>cols.includes(n));}
function renderFeatPicker(){
  const cols=featColumns(),q=$('featSearch').value.trim().toLowerCase(),chosen=prefs.features||[];
  const list=cols.filter(c=>!q||c.toLowerCase().includes(q));
  // 清單固定依名稱排序 (勾選不會跳動)；已選的另外列在上方，點一下可移除
  list.sort((a,b)=>a.localeCompare(b));
  const picked=selectedFeatures();
  $('featChosen').innerHTML=picked.length?picked.map(c=>`<button type="button" class="feat-tag" data-v="${esc(c)}" title="移除 ${esc(c)}"><i style="background:${featColor(c)}"></i>${esc(c)}<span aria-hidden="true">×</span></button>`).join(''):'<span class="mut">尚未選擇特徵</span>';
  $('featList').innerHTML=list.length?list.slice(0,300).map(c=>`<label${chosen.includes(c)?' class="on"':''}><input type="checkbox" value="${esc(c)}"${chosen.includes(c)?' checked':''}><span>${esc(c)}</span>${chosen.includes(c)?`<i style="background:${featColor(c)}"></i>`:''}</label>`).join('')
    :`<p class="empty">${cols.length?'沒有符合的欄位':'交易程式尚未發布特徵 (更新交易程式後重新啟動才會有)'}</p>`;
  const n=selectedFeatures().length;$('featCount').textContent=n?String(n):'';
}
$('featSearch').addEventListener('input',renderFeatPicker);
$('featList').addEventListener('change',e=>{
  const box=e.target.closest('input[type=checkbox]');if(!box)return;
  let list=(prefs.features||[]).filter(n=>n!==box.value);
  if(box.checked){if(list.length>=12){box.checked=false;toast('最多疊 12 個特徵',true);return;}list.push(box.value);}
  savePrefs({features:list});renderFeatPicker();loadFeatures(true);
});
$('featChosen').addEventListener('click',e=>{
  const tag=e.target.closest('[data-v]');if(!tag)return;e.stopPropagation();
  savePrefs({features:(prefs.features||[]).filter(n=>n!==tag.dataset.v)});renderFeatPicker();loadFeatures(true);
});
$('featClear').onclick=()=>{savePrefs({features:[]});renderFeatPicker();loadFeatures(true);};
document.addEventListener('click',e=>{if($('featPick').open&&!$('featPick').contains(e.target))$('featPick').open=false;});
$('featPick').addEventListener('toggle',()=>{if($('featPick').open){renderFeatPicker();$('featSearch').focus();}});

async function loadFeatures(force){
  const target=currentTarget(),names=selectedFeatures();
  const key=[account,target,featFreq(),names.join(','),live.features?.updated_at||''].join('|');
  if(!force&&key===featData.key)return;
  if(!names.length||!target){featData={key,target,t:[],v:{}};chartDirty=true;drawChart();return;}
  const id=++featFetch;
  try{
    const data=await api(`/api/live/features?account=${encodeURIComponent(account)}&target=${encodeURIComponent(target)}&freq=${featFreq()}&names=${encodeURIComponent(names.join(','))}`);
    if(id!==featFetch)return;
    featData={key,target,t:data.t||[],v:data.v||{}};chartDirty=true;drawChart();
  }catch(_){}
}
function drawFeatures(bars,minutes){
  const wanted=page==='live'&&chart&&featData.target===currentTarget()?selectedFeatures():[];
  for(const name of Object.keys(featSeries))if(!wanted.includes(name)||!featData.v[name]){chart.removeSeries(featSeries[name]);delete featSeries[name];}
  if(!wanted.length||!bars.length){$('featLegend').hidden=true;return;}
  const closes=bars.map(b=>b[4]).filter(v=>v!==null).sort((a,b)=>a-b),mid=closes[closes.length>>1]||0;
  const size=minutes*60;
  for(const name of wanted){
    const values=featData.v[name];if(!values)continue;
    // 依 K 棒週期分桶，每桶取最後一個有效值
    const byBucket=new Map();
    featData.t.forEach((t,i)=>{const v=values[i];if(v===null||v===undefined)return;byBucket.set(bucketOf(t,size),v);});
    const points=[...byBucket].sort((a,b)=>a[0]-b[0]).map(([time,value])=>({time,value}));
    const vals=points.map(p=>p.value).sort((a,b)=>a-b),fmid=vals[vals.length>>1];
    const priceLike=mid&&fmid&&fmid/mid>0.7&&fmid/mid<1.4;
    let series=featSeries[name];
    const scaleId=priceLike?'right':`f_${name}`;
    if(series&&series.scaleId!==scaleId){chart.removeSeries(series);series=null;}
    if(!series){
      series=chart.addLineSeries({color:featColor(name),lineWidth:1.5,priceScaleId:scaleId,priceLineVisible:false,lastValueVisible:priceLike,crosshairMarkerVisible:true,title:priceLike?name:''});
      if(!priceLike)series.priceScale().applyOptions({scaleMargins:{top:.08,bottom:.22}});
      series.scaleId=scaleId;featSeries[name]=series;
    }
    series.setData(points);series.byTime=new Map(points.map(p=>[p.time,p.value]));series.lastValue=points.length?points[points.length-1].value:null;series.priceLike=priceLike;
  }
  renderFeatLegend();
}
function renderFeatLegend(){
  const names=Object.keys(featSeries);
  $('featLegend').hidden=!names.length;
  $('featLegend').innerHTML=names.map(name=>{
    const s=featSeries[name],v=featHover?.seriesData?.get(s)?.value??s.lastValue;
    return `<span title="${s.priceLike?'價格軸':'獨立縮放'}"><i style="background:${featColor(name)}"></i>${esc(name)} <b class="flat">${v===null||v===undefined?'—':Math.abs(v)>=1000?fmt(v,1):(+v).toPrecision(5).replace(/\.?0+$/,'')}</b>${s.priceLike?'':' <small class="mut">(獨立刻度)</small>'}</span>`;
  }).join('');
}

// 滑鼠指向的 K 棒：圖上有疊特徵或技術指標時，浮動提示顯示該根的時間、OHLC、各特徵與指標值
let indHover=[];
const tipNum=v=>v===null||v===undefined||!Number.isFinite(+v)?'—':Math.abs(v)>=1000?fmt(v,1):(+v).toPrecision(5).replace(/\.?0+$/,'');
function barTip(param,host){
  const feats=Object.entries(featSeries);
  if(!chart||!param.time||!param.point||(!feats.length&&!indHover.length)){hideTip();return;}
  const t=param.time,b=chart.barsByTime?.get(t);
  // 圖的時間是「把本地時鐘當 UTC」的秒數，所以用 UTC 欄位格式化
  const d=new Date(t*1000),p2=n=>String(n).padStart(2,'0');
  const head=`${d.getUTCFullYear()}-${p2(d.getUTCMonth()+1)}-${p2(d.getUTCDate())} (${'日一二三四五六'[d.getUTCDay()]}) ${p2(d.getUTCHours())}:${p2(d.getUTCMinutes())}`;
  const row=(k,v,c='',dot='')=>`<div class="bar-tip-row"><span>${dot?`<i style="background:${dot}"></i>`:''}${esc(k)}</span><b class="${c}">${v}</b></div>`;
  let html=`<strong>${head}</strong>`;
  if(b){const up=b[4]>=b[1]?'up':'down';html+=row('開',fmt(b[1],b[1]%1?1:0))+row('高',fmt(b[2],b[2]%1?1:0))+row('低',fmt(b[3],b[3]%1?1:0))+row('收',fmt(b[4],b[4]%1?1:0),up);}
  else html+=row('K 棒','無成交');
  const lines=[...feats.map(([name,s])=>({name,color:featColor(name),v:s.byTime?.get(t)})),...indHover.map(l=>({name:l.name,color:l.color,v:l.byTime.get(t)}))];
  if(lines.length)html+='<hr>'+lines.map(l=>row(l.name,tipNum(l.v),'',l.color)).join('');
  // 圖在套用介面縮放 (CSS zoom) 的容器裡：param.point 是圖內座標，換成畫面座標
  const r=host.getBoundingClientRect(),z=host.offsetWidth?r.width/host.offsetWidth:1;
  const at={clientX:r.left+param.point.x*z,clientY:r.top+param.point.y*z};
  showTip(html,at);tip.classList.add('bar-tip');moveTip(at);
}
for(const id of ['chart','indChart'])$(id).addEventListener('mouseleave',()=>hideTip());

// ------------------------------------------------------------------ 回測區頁首的即時報價
let pcr=null;
async function loadPcr(){try{pcr=await api('/api/market/pcr');}catch(_){pcr=null;}renderTicker();}
function renderTicker(){
  const el=$('ticker'),show=!!account;
  const quotes=live.status.quotes||{},map=live.status.target_strategy||{};
  // 商品與 K 線圖選單相同：策略監控中的商品與指數 (TSE001、OTC101…)，FILTER_OUT 不列
  const names=show?Object.keys(quotes).filter(n=>!excluded(n)&&(map[n]||isIndex(n))&&num(quotes[n]?.price)!==null).sort((a,b)=>(/^\d/.test(a)-/^\d/.test(b))||a.localeCompare(b)).slice(0,4):[];
  // P/C Ratio：DB put_call_ratio 最新一筆的買賣權未平倉量比率 (與前一筆比較)
  const r=pcr&&num(pcr.ratio),pc=r===null||r===undefined?'':`<span title="買賣權未平倉量比率 (${esc(pcr.date||'')}，DB put_call_ratio 最新一筆)"><small>P/C Ratio</small><b class="${num(pcr.prev)===null?'':cls(r-pcr.prev)}">${fmt(r,2)}</b>${num(pcr.prev)===null?'':`<em class="${cls(r-pcr.prev)}">${signed(r-pcr.prev,2)}</em>`}</span>`;
  el.hidden=!names.length&&!pc;
  if(!names.length){el.innerHTML=pc;return;}
  el.classList.toggle('stale',!live.active);
  el.title=live.active?'監控商品的即時報價 (點一下回到即時監控)':'交易程式未在監控中，顯示最後一筆報價';
  el.innerHTML=names.map(n=>{
    const q=quotes[n],price=num(q.price),base=prevClose(n),chg=price!==null&&base?price-base:null;
    return `<span><small>${esc(n)}</small><b class="${chg===null?'':cls(chg)}">${fmt(price)}</b>${chg===null?'':`<em class="${cls(chg)}">${signed(chg)}（${signed(chg/base*100,2)}%）</em>`}</span>`;
  }).join('')+pc;
}

// ------------------------------------------------------------------ 技術指標 (用圖上的 K 棒在網頁計算，KBar data 沒有的也能畫)
// 主圖疊加：SMA、EMA、布林通道、VWAP；副圖 (主圖下方、與主圖同步捲動)：RSI、MACD、KD、ATR
const INDICATORS=[
  {id:'SMA',label:'SMA 移動平均',p:'20,60',hint:'週期，可多個 (逗號分隔)',main:true},
  {id:'EMA',label:'EMA 指數平均',p:'20',hint:'週期，可多個 (逗號分隔)',main:true},
  {id:'BOLL',label:'布林通道',p:'20,2',hint:'週期, 標準差倍數',main:true},
  {id:'VWAP',label:'VWAP 成交量加權均價',p:'',hint:'每個交易時段重新累計',main:true},
  {id:'RSI',label:'RSI',p:'14',hint:'週期'},
  {id:'MACD',label:'MACD',p:'12,26,9',hint:'快線, 慢線, 訊號'},
  {id:'KD',label:'KD 隨機指標',p:'9,3,3',hint:'RSV 週期, K 平滑, D 平滑'},
  {id:'ATR',label:'ATR 真實波幅',p:'14',hint:'週期'},
];
const IND_COLORS=['#f59e0b','#a78bfa','#38bdf8','#f472b6','#34d399','#fb923c','#e879f9','#94a3b8'];
let indSeries=new Map(),indChart=null,indSub=new Map(),indSync=false;
const indConf=id=>{const d=INDICATORS.find(x=>x.id===id),v=(prefs.indicators||{})[id]||{};return {on:!!v.on,p:(v.p??'').trim()||d.p};};
const indNums=(text,count,fallback)=>{const v=String(text).split(/[,，\s]+/).map(Number).filter(x=>Number.isFinite(x)&&x>0);return count?Array.from({length:count},(_,i)=>v[i]??fallback[i]):(v.length?v:fallback);};
function smaOf(values,n){const out=new Array(values.length).fill(null);let sum=0,cnt=0;
  for(let i=0;i<values.length;i++){sum+=values[i];cnt++;if(i>=n){sum-=values[i-n];cnt--;}if(cnt===n)out[i]=sum/n;}return out;}
function emaOf(values,n){const out=new Array(values.length).fill(null),k=2/(n+1);let prev=null,seed=0,start=-1;
  for(let i=0;i<values.length;i++){const v=values[i];if(v===null)continue;if(start<0)start=i;
    if(prev===null){seed+=v;if(i-start+1===n){prev=seed/n;out[i]=prev;}}else{prev=v*k+prev*(1-k);out[i]=prev;}}return out;}
function rmaOf(values,n){const out=new Array(values.length).fill(null);let prev=null,seed=0,cnt=0;
  for(let i=0;i<values.length;i++){const v=values[i];if(v===null)continue;
    if(prev===null){seed+=v;cnt++;if(cnt===n){prev=seed/n;out[i]=prev;}}else{prev=(prev*(n-1)+v)/n;out[i]=prev;}}return out;}
// 回傳 [{name,values,color,kind:'line'|'hist'}]
function computeIndicator(id,p,bars){
  const close=bars.map(b=>b[4]),high=bars.map(b=>b[2]),low=bars.map(b=>b[3]),vol=bars.map(b=>b[5]||0);
  if(id==='SMA')return indNums(p,0,[20]).slice(0,4).map(n=>({name:`SMA${n}`,values:smaOf(close,Math.round(n))}));
  if(id==='EMA')return indNums(p,0,[20]).slice(0,4).map(n=>({name:`EMA${n}`,values:emaOf(close,Math.round(n))}));
  if(id==='BOLL'){const [n0,k]=indNums(p,2,[20,2]),n=Math.round(n0),mid=smaOf(close,n),up=[],dn=[];
    close.forEach((_,i)=>{if(mid[i]===null){up.push(null);dn.push(null);return;}let s=0;for(let j=i-n+1;j<=i;j++)s+=(close[j]-mid[i])**2;const sd=Math.sqrt(s/n);up.push(mid[i]+k*sd);dn.push(mid[i]-k*sd);});
    return [{name:`BOLL${n} 上`,values:up},{name:`BOLL${n} 中`,values:mid},{name:`BOLL${n} 下`,values:dn}];}
  if(id==='VWAP'){const out=[];let pv=0,vv=0;
    bars.forEach((b,i)=>{if(i&&b[0]-bars[i-1][0]>=3600){pv=0;vv=0;}const tp=(b[2]+b[3]+b[4])/3;pv+=tp*(b[5]||0);vv+=b[5]||0;out.push(vv?pv/vv:null);});
    return [{name:'VWAP',values:out}];}
  if(id==='RSI'){const n=Math.round(indNums(p,1,[14])[0]),gain=[null],loss=[null];
    for(let i=1;i<close.length;i++){const d=close[i]-close[i-1];gain.push(Math.max(d,0));loss.push(Math.max(-d,0));}
    const g=rmaOf(gain,n),l=rmaOf(loss,n);
    return [{name:`RSI${n}`,values:g.map((x,i)=>x===null||l[i]===null?null:l[i]===0?100:100-100/(1+x/l[i])),range:[0,100],levels:[30,70]}];}
  if(id==='MACD'){const [f,s,sg]=indNums(p,3,[12,26,9]).map(Math.round),a=emaOf(close,f),b=emaOf(close,s);
    const macd=a.map((x,i)=>x===null||b[i]===null?null:x-b[i]),sig=emaOf(macd,sg);
    return [{name:'MACD 柱',values:macd.map((x,i)=>x===null||sig[i]===null?null:x-sig[i]),kind:'hist'},{name:'DIF',values:macd},{name:'DEA',values:sig}];}
  if(id==='KD'){const [n,ks,ds]=indNums(p,3,[9,3,3]).map(Math.round),K=[],D=[];let k=50,d=50;
    close.forEach((c,i)=>{if(i<n-1){K.push(null);D.push(null);return;}let h=-Infinity,l=Infinity;for(let j=i-n+1;j<=i;j++){h=Math.max(h,high[j]);l=Math.min(l,low[j]);}
      const rsv=h===l?50:(c-l)/(h-l)*100;k=k*(ks-1)/ks+rsv/ks;d=d*(ds-1)/ds+k/ds;K.push(k);D.push(d);});
    return [{name:'K',values:K,range:[0,100],levels:[20,80]},{name:'D',values:D}];}
  if(id==='ATR'){const n=Math.round(indNums(p,1,[14])[0]),tr=bars.map((b,i)=>i?Math.max(b[2]-b[3],Math.abs(b[2]-bars[i-1][4]),Math.abs(b[3]-bars[i-1][4])):b[2]-b[3]);
    return [{name:`ATR${n}`,values:rmaOf(tr,n)}];}
  return [];
}
function renderIndPicker(){
  $('indList').innerHTML=INDICATORS.map(d=>{const c=indConf(d.id);
    return `<label class="ind-row${c.on?' on':''}"><input type="checkbox" data-i="${d.id}"${c.on?' checked':''}><span>${esc(d.label)}<small>${d.main?'主圖':'副圖'}</small></span>${d.p?`<input type="text" class="ind-p" data-p="${d.id}" value="${esc(c.p)}" title="${esc(d.hint)}" aria-label="${esc(d.label)} 參數：${esc(d.hint)}" spellcheck="false">`:'<i></i>'}</label>`;}).join('');
  const n=INDICATORS.filter(d=>indConf(d.id).on).length;$('indCount').textContent=n?String(n):'';
}
function saveInd(id,patch){const all={...(prefs.indicators||{})};all[id]={...indConf(id),...patch};savePrefs({indicators:all});renderIndPicker();chartDirty=true;drawChart();}
$('indList').addEventListener('change',e=>{
  if(e.target.dataset.i)saveInd(e.target.dataset.i,{on:e.target.checked});
  else if(e.target.dataset.p)saveInd(e.target.dataset.p,{p:e.target.value.trim(),on:true});
});
$('indList').addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.dataset.p){e.preventDefault();e.target.blur();}});
$('indPick').addEventListener('toggle',()=>{if($('indPick').open)renderIndPicker();});
document.addEventListener('click',e=>{if($('indPick').open&&!$('indPick').contains(e.target))$('indPick').open=false;});
// 同名的線沿用原本的 series (每次報價更新只換資料，不重建，避免閃爍)
function indLine(map,owner,key,make){let s=map.get(key);if(!s){s=make();map.set(key,s);}s.used=true;return s;}
function indPrune(map,owner){for(const [key,s] of map)if(!s.used){try{owner.removeSeries(s);}catch(_){}map.delete(key);}else s.used=false;}
function indSubChart(){
  if(indChart)return indChart;
  const c=chart.colors;
  indChart=LightweightCharts.createChart($('indChart'),{autoSize:true,
    layout:{background:{color:c.surface},textColor:c.muted,fontFamily:'"Segoe UI","Microsoft JhengHei",sans-serif'},
    grid:{vertLines:{color:c.line},horzLines:{color:c.line}},rightPriceScale:{borderColor:c.line},
    timeScale:{borderColor:c.line,timeVisible:true,secondsVisible:false,fixLeftEdge:true,fixRightEdge:true},crosshair:{mode:0},localization:{locale:'zh-TW'}});
  indChart.applyOptions({rightPriceScale:{minimumWidth:PRICE_AXIS}});
  // 兩張圖的可見範圍互相同步 (邏輯索引相同，因為兩邊用同一組時間格)
  const link=(from,to)=>from.timeScale().subscribeVisibleLogicalRangeChange(r=>{if(!r||indSync)return;indSync=true;to.timeScale().setVisibleLogicalRange(r);indSync=false;});
  link(chart,indChart);link(indChart,chart);
  indChart.owner=chart;
  indChart.subscribeCrosshairMove(param=>barTip(param,$('indChart')));
  return indChart;
}
function dropSubChart(){if(indChart){indChart.remove();indChart=null;}indSub=new Map();$('indChart').hidden=true;}
function drawIndicators(bars,times){
  if(indChart&&indChart.owner!==chart)dropSubChart();
  const active=INDICATORS.filter(d=>indConf(d.id).on);
  const legend=[];
  indHover=[];
  if(!chart||!bars.length||!active.length){if(chart)indPrune(indSeries,chart);dropSubChart();$('indLegend').hidden=true;return;}
  const index=new Map(bars.map((b,i)=>[b[0],i]));
  const toData=values=>times.map(t=>{const i=index.get(t),v=i===undefined?null:values[i];return v===null||v===undefined||!Number.isFinite(v)?{time:t}:{time:t,value:v};});
  let color=0;
  const subs=active.filter(d=>!d.main);
  for(const d of active.filter(d=>d.main)){
    for(const line of computeIndicator(d.id,indConf(d.id).p,bars)){
      const col=IND_COLORS[color++%IND_COLORS.length];
      const s=indLine(indSeries,chart,line.name,()=>chart.addLineSeries({lineWidth:1.5,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false}));
      s.applyOptions({color:col});s.setData(toData(line.values));
      indHover.push({name:line.name,color:col,byTime:new Map(bars.map((b,i)=>[b[0],line.values[i]]))});
      legend.push({name:line.name,color:col,value:line.values[line.values.length-1]});
    }
  }
  if(subs.length){
    $('indChart').hidden=false;$('indChart').style.height=`${Math.min(3,subs.length)*120+28}px`;
    const sub=indSubChart();
    subs.slice(0,3).forEach((d,slot,all)=>{
      const top=slot/all.length,bottom=1-(slot+1)/all.length,scaleId=`ind_${d.id}`;
      for(const line of computeIndicator(d.id,indConf(d.id).p,bars)){
        const col=IND_COLORS[color++%IND_COLORS.length];
        const opts={priceScaleId:scaleId,priceLineVisible:false,lastValueVisible:true,title:line.name};
        const fresh=!indSub.has(line.name);
        const s=indLine(indSub,sub,line.name,()=>line.kind==='hist'?sub.addHistogramSeries({...opts,lastValueVisible:false,title:''}):sub.addLineSeries({...opts,lineWidth:1.5,crosshairMarkerVisible:false}));
        if(line.kind==='hist')s.setData(toData(line.values).map(p=>p.value===undefined?p:{...p,color:alpha(p.value>=0?chart.colors.up:chart.colors.down,.6)}));
        else{s.applyOptions({color:col});s.setData(toData(line.values));}
        s.priceScale().applyOptions({scaleMargins:{top:top+.06,bottom:bottom+.04}});
        if(fresh)for(const level of line.levels||[])s.createPriceLine({price:level,color:chart.colors.muted,lineWidth:1,lineStyle:2,axisLabelVisible:false});
        indHover.push({name:line.name,color:line.kind==='hist'?chart.colors.muted:col,byTime:new Map(bars.map((b,i)=>[b[0],line.values[i]]))});
        if(line.kind!=='hist')legend.push({name:line.name,color:col,value:line.values[line.values.length-1]});
      }
    });
    indPrune(indSub,sub);
    const r=chart.timeScale().getVisibleLogicalRange();if(r){indSync=true;sub.timeScale().setVisibleLogicalRange(r);indSync=false;}
  }else dropSubChart();
  indPrune(indSeries,chart);
  $('indLegend').hidden=!legend.length;
  $('indLegend').innerHTML=legend.map(l=>`<span><i style="background:${l.color}"></i>${esc(l.name)} <b class="flat">${l.value===null||l.value===undefined?'—':Math.abs(l.value)>=1000?fmt(l.value,1):(+l.value).toPrecision(5).replace(/\.?0+$/,'')}</b></span>`).join('');
}

// ------------------------------------------------------------------ 策略 max_qty
let mqRows=[];
// 使用者專區內的 max_qty：跟著頁首「選擇帳號」(不切換即時監控的帳號)
const mqAccount=()=>$('userPick').value;
async function loadMaxQty(){
  const account=mqAccount();
  if(!account){$('mqNote').textContent='';mqRows=[];renderMaxQty();$('mqRows').innerHTML='<tr><td colspan="6" class="empty">請在上方選擇帳號</td></tr>';return;}
  $('mqNote').textContent='讀取中…';
  try{
    const data=await api('/api/maxqty?account='+encodeURIComponent(account));
    mqRows=data.rows||[];strategies=data.strategies||strategies;
    $('mqNote').textContent=data.available?`${account} · ${mqRows.length} 筆`:'DB 無法連線';
  }catch(error){mqRows=[];$('mqNote').textContent=error.message;}
  renderMaxQty();
}
function renderMaxQty(){
  // 目前持倉來自即時監控的帳號；選了別的帳號時不顯示，避免看錯
  const same=mqAccount()===account,qty={};
  if(same)for(const p of positionsList())qty[p.code]=(qty[p.code]||0)+(num(p.quantity)||0);
  $('mqRows').innerHTML=mqRows.length?mqRows.map(r=>`<tr><td>${esc(r.strategy)}</td><td>${esc(r.market)}</td><td>${esc(r.target)}</td><td class="n">${fmt(r.max_quantity)}</td><td class="n"${same?'':' title="目前持倉只顯示即時監控中的帳號"'}>${same?fmt(qty[r.target]||0):'—'}</td><td>${esc(r.updated_at)}</td></tr>`).join('')
    :'<tr><td colspan="6" class="empty">目前沒有 max_quantity_list 資料，或資料表尚未建立</td></tr>';
  const sel=$('mqStrategy'),keep=sel.value;
  sel.innerHTML=strategies.map(s=>`<option>${esc(s)}</option>`).join('');
  if(strategies.includes(keep))sel.value=keep;
  const targets=new Set([...mqRows.map(r=>r.target),...(same?Object.keys(live.status.target_strategy||{}):[])]);
  $('mqTargets').innerHTML=[...targets].map(t=>`<option value="${esc(t)}">`).join('');
}
$('mqForm').onsubmit=async e=>{
  e.preventDefault();
  const body={account:mqAccount(),strategy:$('mqStrategy').value,market:$('mqMarket').value,target:$('mqTarget').value.trim(),max_qty:Math.max(0,parseInt($('mqQty').value,10)||0)};
  if(!body.account){focusField('#userPick','請先在上方選擇帳號');return;}
  if(!body.strategy){focusField('#mqStrategy','請選擇策略');return;}
  if(!body.target){focusField('#mqTarget','請輸入標的');return;}
  try{const result=await api('/api/maxqty',{method:'POST',body});toast(result.message);loadMaxQty();}
  catch(error){toast(error.message,true);}
};
$('mqTarget').addEventListener('change',()=>{
  const row=mqRows.find(r=>r.target===$('mqTarget').value.trim()&&r.strategy===$('mqStrategy').value);
  if(row){$('mqQty').value=row.max_quantity;$('mqMarket').value=row.market;}
});

// ------------------------------------------------------------------ 使用者專區
let users=[],deleteArmed=false;
const mark=v=>v?'<span class="set">已設定</span>':'<span class="unset">未設定</span>';
async function loadUsers(keepPick){
  try{
    const data=await api('/api/users');users=data.rows||[];
    $('navUsers').textContent=`${users.length} 個帳號`;
    if(!data.available)toast('DB 無法連線',true);
  }catch(error){users=[];toast(error.message,true);}
  $('userRows').innerHTML=users.length?users.map(u=>`<tr><td>${esc(u.account)}</td><td>${esc(u.account_id)}</td><td>${esc(u.mode)}</td><td>${esc(u.trading_period)}</td><td class="n">${fmt(u.init_balance)}</td><td class="n">${fmt(u.margin_amount)}</td><td>${mark(u.api_key_set)}</td><td>${mark(u.secret_key_set)}</td><td>${mark(u.ca_passwd_set)}</td></tr>`).join('')
    :'<tr><td colspan="9" class="empty">目前沒有 UserSettings 資料</td></tr>';
  const pick=$('userPick'),previous=keepPick??pick.value;
  pick.innerHTML='<option value="">新增帳號</option>'+users.map(u=>`<option value="${esc(u.account)}">${esc(u.account)}</option>`).join('');
  // 初次進入時沿用上次選的帳號，其次是即時監控中的帳號
  const remembered=pick.dataset.ready?previous:uiPref('usersAccount',account);
  pick.value=users.some(u=>u.account===remembered)?remembered:remembered===''&&pick.dataset.ready?'':(users.some(u=>u.account===account)?account:users[0]?.account||'');
  pick.dataset.ready='1';fillUser();loadMaxQty();
}
function fillUser(){
  const name=$('userPick').value,u=users.find(x=>x.account===name)||{account:'',account_id:'',mode:'Simulation',trading_period:'Day',init_balance:0,marging_trading_amount:0,short_selling_amount:0,margin_amount:0};
  $('userFormTitle').textContent=name?`編輯 ${name}`:'新增帳號';
  $('uAccount').value=u.account;$('uId').value=u.account_id;$('uMode').value=u.mode||'Simulation';$('uPeriod').value=u.trading_period||'Day';
  $('uInit').value=u.init_balance;$('uMargin').value=u.marging_trading_amount;$('uShort').value=u.short_selling_amount;$('uLimit').value=u.margin_amount;
  for(const [id,flag] of [['uKey','api_key_set'],['uSecret','secret_key_set'],['uCa','ca_passwd_set']]){$(id).value='';$(id).placeholder=u[flag]?'已設定，留白不變更':'尚未設定';}
  $('uDelete').disabled=!name;deleteArmed=false;$('uDelete').textContent='刪除';
}
$('userPick').onchange=()=>{setUiPref('usersAccount',$('userPick').value);fillUser();loadMaxQty();};
$('userForm').onsubmit=async e=>{
  e.preventDefault();
  const body={account:$('uAccount').value.trim(),account_id:$('uId').value.trim(),mode:$('uMode').value,trading_period:$('uPeriod').value,
    init_balance:+$('uInit').value||0,marging_trading_amount:+$('uMargin').value||0,short_selling_amount:+$('uShort').value||0,margin_amount:+$('uLimit').value||0,
    api_key:$('uKey').value,secret_key:$('uSecret').value,ca_passwd:$('uCa').value};
  if(!body.account){focusField('#uAccount','帳戶代號不可為空');return;}
  try{const result=await api('/api/users',{method:'PUT',body});toast(result.message);loadUsers(result.account);}
  catch(error){toast(error.message,true);}
  finally{for(const id of ['uKey','uSecret','uCa'])$(id).value='';}
};
$('uDelete').onclick=async()=>{
  const name=$('userPick').value;if(!name)return;
  if(!deleteArmed){deleteArmed=true;$('uDelete').textContent=`再按一次確認刪除 ${name}`;return;}
  try{const result=await api('/api/users/'+encodeURIComponent(name),{method:'DELETE'});toast(result.message);loadUsers('');}
  catch(error){toast(error.message,true);}
};

// ------------------------------------------------------------------ ② 策略編輯 & 測試 (網站原生頁面)
const WS_TABS=[['overview','總覽'],['performance','績效圖表'],['statistics','統計'],['rolling','滾動評估'],['validation','策略驗證']];
const ws={strategy:null,sessions:{},saved:{},editor:null,mode:'short',snapshot:undefined,results:null,progress:{},
  running:false,outcome:undefined,timer:0,busy:false,deleteArmed:false,deleteTimer:0,chart:null,chartKey:''};
const wsNative=()=>page==='workspace';
const wsDirty=()=>ws.strategy?ws.strategy.order.filter(name=>ws.sessions[name]&&ws.sessions[name].getValue()!==ws.saved[name]):[];
const DRAFT_KEY='gui-ws-draft';

// 回測區 (#ws 等) 套用「介面縮放」(CSS zoom) 時，Ace 換算滑鼠位置 → 行列沒有考慮 zoom，越往下偏越多
// (點折疊箭頭沒反應、點文字游標跑到別行)。依編輯區實際縮放比例把滑鼠座標換回 Ace 的座標系
function aceZoomFix(editor){
  const r=editor?.renderer;
  if(!r||r.__zoomFix)return editor;
  r.__zoomFix=true;
  const zoom=()=>{const el=r.scroller,h=el.offsetHeight;return h?el.getBoundingClientRect().height/h:1;};
  const toAce=(x,y)=>{const z=zoom();if(Math.abs(z-1)<.001)return [x,y];const b=r.scroller.getBoundingClientRect();return [b.left+(x-b.left)/z,b.top+(y-b.top)/z];};
  for(const name of ['screenToTextCoordinates','pixelToScreenCoordinates']){
    const orig=r[name].bind(r);
    r[name]=(x,y)=>orig(...toAce(x,y));
  }
  // 反方向 (自動完成、提示框位置)：Ace 座標 → 畫面座標
  const origText=r.textToScreenCoordinates.bind(r);
  r.textToScreenCoordinates=(row,column)=>{
    const p=origText(row,column),z=zoom();
    if(Math.abs(z-1)<.001)return p;
    const b=r.scroller.getBoundingClientRect();
    return {pageX:b.left+(p.pageX-b.left)*z,pageY:b.top+(p.pageY-b.top)*z};
  };
  return editor;
}
function wsEditor(){
  if(ws.editor||!window.ace)return ws.editor;
  ace.config.set('basePath','/vendor/ace');
  ws.editor=aceZoomFix(ace.edit('wsEditor'));
  // 與舊版編輯器相同：無選取時 Ctrl+C／X 整行複製、標示目前行
  ws.editor.setOptions({showPrintMargin:false,tabSize:4,useSoftTabs:true,fontSize:'14px',showFoldWidgets:true,
    fontFamily:'ui-monospace,Consolas,"Cascadia Mono",monospace',scrollPastEnd:0.15,copyWithEmptySelection:true,highlightActiveLine:true});
  ws.editor.commands.addCommand({name:'save',bindKey:{win:'Ctrl-S',mac:'Command-S'},exec:()=>wsSave()});
  ws.editor.commands.addCommand({name:'run',bindKey:{win:'Ctrl-Enter',mac:'Command-Enter'},exec:()=>wsRun(false)});
  wsEditorTheme();
  return ws.editor;
}
function wsEditorTheme(){if(ws.editor)ws.editor.setTheme(prefs.theme==='dark'?'ace/theme/tomorrow_night':'ace/theme/textmate');}

function wsDraftSave(){
  try{
    if(!ws.strategy)return;
    const dirty=wsDirty();
    if(!dirty.length){localStorage.removeItem(DRAFT_KEY);return;}
    const classes={};for(const name of dirty)classes[name]=ws.sessions[name].getValue();
    localStorage.setItem(DRAFT_KEY,JSON.stringify({path:ws.strategy.path,hash:ws.strategy.hash,classes}));
  }catch(_){}
}
let draftTimer=0;
function wsChanged(){clearTimeout(draftTimer);draftTimer=setTimeout(wsDraftSave,400);wsRenderClasses();}

async function wsLoadStrategy(force){
  let data;
  try{data=await api('/api/bt/strategy');}catch(error){toast(`無法讀取策略腳本：${error.message}`,true);return;}
  const dirty=wsDirty();
  if(!force&&ws.strategy&&ws.strategy.hash===data.hash)return;
  if(!force&&dirty.length&&ws.strategy&&ws.strategy.path===data.path){
    if(!ws.conflictShown){ws.conflictShown=true;focusField('#wsReload','策略腳本已在其他地方修改；儲存前請先「重新載入策略腳本」');}return;
  }
  const editor=wsEditor();
  ws.strategy=data;ws.saved={...data.classes};ws.conflictShown=false;
  let restored=false,draft=null;
  try{draft=JSON.parse(localStorage.getItem(DRAFT_KEY)||'null');}catch(_){draft=null;}
  if(force)try{localStorage.removeItem(DRAFT_KEY);}catch(_){}
  for(const name of data.order){
    let text=data.classes[name]||'';
    if(!force&&draft&&draft.path===data.path&&draft.hash===data.hash&&typeof draft.classes?.[name]==='string'){text=draft.classes[name];restored=restored||text!==data.classes[name];}
    if(!editor)continue;
    const session=ace.createEditSession(text,'ace/mode/python');
    session.setUseWorker(false);session.setTabSize(4);session.setUseSoftTabs(true);
    session.on('change',wsChanged);
    ws.sessions[name]=session;
  }
  if(!data.order.includes(prefs.wsClass))prefs.wsClass=data.order[0];
  if(editor)editor.setSession(ws.sessions[prefs.wsClass]);
  
  $('workspaceTag').textContent=data.name;$('workspaceTag').hidden=!BT_PAGES.includes(page);
  wsRenderClasses();
  for(const fn of registry.editorHooks)try{fn(data,!!force);}catch(error){console.error(error);}
  if(restored)toast('已還原上次未儲存的修改');
}
function wsRenderClasses(){
  if(!ws.strategy)return;
  const dirty=wsDirty();
  $('wsClasses').innerHTML=ws.strategy.order.map(name=>`<button type="button" role="tab" class="tab" data-c="${esc(name)}" aria-selected="${name===prefs.wsClass}">${esc(name)}${dirty.includes(name)?'<i class="dot" title="尚未儲存"></i>':''}</button>`).join('');
  // 與舊版編輯器狀態相同：● 尚未儲存／✓ 已儲存
  $('wsDirty').textContent=ws.busy?'處理中…':dirty.length?`● 尚未儲存（${dirty.length} 個類別）`:'✓ 已儲存';
  $('wsDirty').classList.toggle('saved',!ws.busy&&!dirty.length);
}
$('wsClasses').onclick=e=>{
  const tab=e.target.closest('[data-c]');if(!tab||!ws.editor)return;
  savePrefs({wsClass:tab.dataset.c});ws.editor.setSession(ws.sessions[tab.dataset.c]);wsRenderClasses();ws.editor.focus();
};

async function wsSave(quiet){
  if(!ws.strategy||ws.busy)return false;
  const dirty=wsDirty();
  if(!dirty.length){if(!quiet)toast('沒有需要儲存的修改');return true;}
  const classes={};for(const name of ws.strategy.order)classes[name]=ws.sessions[name].getValue();
  ws.busy=true;wsRenderClasses();
  try{
    const result=await api('/api/bt/strategy',{method:'PUT',body:{classes,hash:ws.strategy.hash}});
    ws.strategy.hash=result.hash;ws.saved={...classes};ws.strategy.classes={...classes};
    try{localStorage.removeItem(DRAFT_KEY);}catch(_){}
    wsRenderClasses();if(!quiet)toast(result.message);
    return true;
  }catch(error){wsSaveBlocked(error.message,quiet);return false;}
  finally{ws.busy=false;wsRenderClasses();}
}
// 儲存被擋下：語法錯誤跳到該類別與該行；腳本被外部修改指向「重新載入策略腳本」；其餘指向儲存鈕
function wsSaveBlocked(message,running){
  const text=`未儲存${running?'／執行':''}：${message}`;
  const at=/^(\w+) (?:第 (\d+) 行|區塊)/.exec(message);
  if(at&&ws.sessions[at[1]]&&ws.editor){
    savePrefs({wsClass:at[1]});ws.editor.setSession(ws.sessions[at[1]]);wsRenderClasses();
    if(at[2])ws.editor.gotoLine(+at[2],0,true);
    focusField(ws.editor.container,text);
    setTimeout(()=>ws.editor.focus(),60);
    return;
  }
  if(message.includes('外部修改')){focusField('#wsReload',text);return;}
  focusField('#wsSave',text);
}
async function wsRun(fresh,options={}){
  if(!await wsSave(true))return false;
  try{
    const result=await api('/api/bt/run',{method:'POST',body:{mode:options.mode||ws.mode,fresh:!!fresh,holdout:!!options.holdout}});
    toast(result.message);ws.running=true;wsPoll(true);return true;
  }catch(error){
    // 保留期錯誤：保留期欄位在畫面上時跳過去 (尚未設定 → 起始日；期間全落在保留期 → 回測起始日)
    const field=/尚未設定.*保留期/.test(error.message)?'#ho_holdout':/落在保留期/.test(error.message)?'#ho_start':'';
    const shown=field&&[...document.querySelectorAll(field)].some(el=>el.offsetParent!==null);
    focusField(shown?field:fresh?'#wsFresh':'#wsRun',`無法送出回測：${error.message}`);return false;
  }
}
$('wsSave').onclick=()=>wsSave();
$('wsRun').onclick=()=>wsRun(false);
$('wsFresh').onclick=()=>{$('wsData').open=false;wsRun(true);};
$('wsReload').onclick=()=>{
  $('wsData').open=false;
  if(wsDirty().length&&!confirm('重新載入會捨棄尚未儲存的修改，確定嗎？'))return;
  wsLoadStrategy(true).then(()=>toast('已重新載入策略腳本'));
};
document.addEventListener('click',e=>{if($('wsData').open&&!$('wsData').contains(e.target))$('wsData').open=false;});
// 資料操作 → 更新回測資料集：背景執行 run.py -TASK update_dataset，執行紀錄即時顯示在編輯區下方 (與回測執行紀錄相同樣式)
const ds={timer:0,running:false};
function dsRender(st){
  const box=$('wsDsBox');if(!st||!st.started){box.hidden=true;return;}
  const wasRunning=ds.running;ds.running=!!st.running;
  box.hidden=false;box.classList.toggle('dg-error',!!st.error);
  const secs=st.elapsed==null?'':` · ${st.elapsed>=60?`${Math.floor(st.elapsed/60)} 分 ${Math.round(st.elapsed%60)} 秒`:`${st.elapsed} 秒`}`;
  $('wsDsState').textContent=(st.running?'執行中':st.error?`失敗（${st.error}）`:'完成')+secs;
  const pre=$('wsDsLog'),atEnd=pre.scrollTop+pre.clientHeight>=pre.scrollHeight-8;
  pre.textContent=st.log||'';if(atEnd||st.running)pre.scrollTop=pre.scrollHeight;
  $('wsDataset').disabled=!!st.running;$('wsDataset').textContent=st.running?'更新回測資料集（執行中…）':'更新回測資料集';
  if(wasRunning&&!st.running){
    toast(st.error?`更新回測資料集失敗：${st.error}`:'回測資料集已更新，按「重新初始化並回測」載入新資料',!!st.error);
    rangeCache.short=rangeCache.long=null;showDataRange($('wsRange'),ws.mode);  // 資料期間跟著更新
  }
}
async function dsPoll(){
  clearTimeout(ds.timer);
  let st=null;try{st=await api('/api/bt/dataset-update');}catch(_){}
  dsRender(st);
  if(st?.running)ds.timer=setTimeout(dsPoll,1000);
}
$('wsDataset').onclick=async()=>{
  $('wsData').open=false;
  if(!confirm('更新回測資料集會把 1T、5T、15T 的 train／valid 資料補到今天並覆寫資料檔，確定嗎？'))return;
  try{const st=await api('/api/bt/dataset-update',{method:'POST'});$('wsDsBox').open=true;dsRender(st);ds.timer=setTimeout(dsPoll,1000);}
  catch(error){focusField('#wsDataset',`無法更新回測資料集：${error.message}`);}
};
dsPoll();
$('wsStop').onclick=()=>api('/api/bt/stop',{method:'POST'}).then(r=>toast(r.message)).catch(error=>focusField('#wsStop',error.message));
addEventListener('beforeunload',e=>{if(wsDirty().length){wsDraftSave();e.preventDefault();e.returnValue='';}});

// 進度：回測中每秒、平常每 3 秒查一次；快照變動才重新讀取紀錄與績效
async function wsPoll(now){
  clearTimeout(ws.timer);
  // 同時只留一條輪詢：進行中的上一輪回來後若已有新的一輪就不再排下一次 (避免每按一次回測多一條輪詢)
  const generation=ws.pollGen=(ws.pollGen||0)+1;
  if(!wsNative()&&!ws.running)return;
  try{
    const state=await api('/api/bt/state');
    if(generation!==ws.pollGen)return;
    ws.progress=state.progress;
    let modeChanged=false;
    if(!ws.modePending&&state.mode!==ws.mode){ws.mode=state.mode;modeChanged=true;}  // 其他介面切換了短線／長線
    const finished=ws.running&&!state.progress.running&&!state.progress.queued;
    ws.running=state.progress.running||state.progress.queued>0;
    wsRenderProgress();
    for(const notice of state.progress.notices||[])toast(notice,true);
    if(modeChanged||state.snapshot!==ws.snapshot||finished||state.progress.outcome_id!==ws.outcome){
      ws.snapshot=state.snapshot;ws.outcome=state.progress.outcome_id;
      if(wsNative())await wsLoadResults();
    }
  }catch(_){}
  if(generation!==ws.pollGen)return;
  ws.timer=setTimeout(()=>wsPoll(),ws.running||ws.progress?.saving?1000:3000);
}
function wsRenderProgress(){
  const p=ws.progress||{};
  const show=p.running||p.queued||p.label;
  $('wsProgress').hidden=!show;
  $('wsBar').style.width=`${Math.round((p.fraction||0)*100)}%`;
  $('wsBar').classList.toggle('error',!!p.error);
  // 回測失敗：進度列與執行紀錄以紅色標示 (與舊版 st.error 相同)
  $('wsLabel').textContent=p.error?`${p.label} · ${p.error}`:(p.label||'');
  $('wsLabel').classList.toggle('ws-error',!!p.error);$('wsLabel').setAttribute('role',p.error?'alert':'status');
  $('wsStop').hidden=!(p.running||p.queued);
  $('wsRun').disabled=false;
  // 回測結束後執行紀錄已顯示在 #wsDiag，不再重複顯示即時紀錄
  $('wsLog').hidden=!p.log||(!p.running&&!p.queued&&!!document.querySelector('#wsDiag [data-k="log"]'));$('wsLog').textContent=p.log||'';$('wsLog').classList.toggle('ws-error',!!p.error);
  // 回測完成 · 更新分析結果：先以回測程序回報的 Summary 預覽績效列 (舊版相同)
  const preview=p.preview&&p.preview.mode===ws.mode?p.preview:null;
  if(preview||ws.previewShown){ws.previewShown=!!preview;wsRenderMetrics(preview?preview.items:ws.results?.summary?.items||[]);}
  const nav=$('navWorkspace').textContent;
  $('navWorkspace').textContent=p.running?`回測中 ${Math.round((p.fraction||0)*100)}%`:p.queued?'回測排隊中':nav.startsWith('回測中')||nav==='回測排隊中'?'':nav;
}

async function wsLoadResults(){
  try{ws.results=await api(`/api/bt/results?mode=${ws.mode}`);}
  catch(error){toast(`無法讀取回測紀錄：${error.message}`,true);return;}
  wsRenderResults();
}
// ------------------------------------------------------------------ 日期文字框的日曆
// 標了 data-date 的文字框 (data-date="time" 表示可含時間)：框內右側加日曆按鈕，點一下開啟瀏覽器日曆，
//   選好的日期寫回文字框並觸發 input／change，各頁原本的檢查與儲存流程不變；之後才加入頁面的文字框也會自動加上
const CAL_ICON='<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/></svg>';
function attachCal(input){
  if(!input||input.dataset.calReady)return;input.dataset.calReady='1';
  const wrap=document.createElement('span');wrap.className='dp-wrap';
  input.before(wrap);wrap.append(input);
  const btn=document.createElement('button');btn.type='button';btn.className='dp-btn';btn.tabIndex=-1;
  btn.title='選擇日期';btn.setAttribute('aria-label','選擇日期');btn.innerHTML=CAL_ICON;
  const native=document.createElement('input');native.type='date';native.className='dp-native';native.tabIndex=-1;native.setAttribute('aria-hidden','true');
  wrap.append(btn,native);
  const day=text=>{const m=/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})/.exec(String(text||'').trim());return m?`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`:'';};
  btn.onclick=()=>{
    if(input.disabled||input.readOnly)return;
    native.value=day(input.value)||day(input.placeholder);
    try{native.showPicker();}catch(_){native.focus();native.click();}
  };
  native.onchange=()=>{
    if(!native.value)return;
    // 可含時間的欄位：保留原本的時間部分
    const time=input.dataset.date==='time'?(/^\S+\s+(\S.*)$/.exec(input.value.trim())?.[1]||''):'';
    input.value=native.value+(time?' '+time:'');
    input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true}));
    input.focus();
  };
}
function scanCal(root){
  if(root.matches?.('input[data-date]'))attachCal(root);
  root.querySelectorAll?.('input[data-date]:not([data-cal-ready])').forEach(attachCal);
}
scanCal(document);
new MutationObserver(list=>{for(const m of list)for(const n of m.addedNodes)if(n.nodeType===1)scanCal(n);}).observe(document.documentElement,{childList:true,subtree:true});

// 表格分頁：所有分頁的表格超過 25 列就在下方加「上一頁／下一頁」與每頁 25／50／100 筆 (預設 50，全站共用並記住)。
// 表格本身不再單獨捲動；回測結果分析與資料研究的表格自帶分頁，不重複處理。
const TPG_SIZES=[25,50,100],TPG_SKIP='.tr-table,.rs-table,.op-table,.po-matrix,.menu-pop,.wsx-pop,dialog,[data-nopage]';
const tpgState=new WeakMap(),tpgDirty=new Set();let tpgRaf=0;
const tpgSize=()=>{const n=+uiPref('tablePageSize',50);return TPG_SIZES.includes(n)?n:50;};
function tpgHost(table){const p=table.parentElement;return p&&p.children.length===1&&!p.matches('td,th,li')?p:table;}
function tpgRows(body){return [...body.rows].filter(r=>!r.hidden&&r.style.display!=='none');}
function tpgDraw(table){
  const st=tpgState.get(table),body=table.tBodies[0];if(!st||!body)return;
  const rows=tpgRows(body),size=tpgSize(),pages=Math.max(1,Math.ceil(rows.length/size)),on=rows.length>TPG_SIZES[0];
  st.page=Math.max(0,Math.min(st.page,pages-1));
  rows.forEach((r,i)=>r.classList.toggle('tpg-off',on&&(i<st.page*size||i>=(st.page+1)*size)));
  const pg=st.pager;pg.hidden=!on;if(!on)return;
  pg.querySelector('.tpg-count').textContent=`共 ${rows.length.toLocaleString('en-US')} 筆`;
  pg.querySelector('.tpg-page').textContent=`${st.page+1} / ${pages}`;
  pg.querySelector('[data-p=first]').disabled=pg.querySelector('[data-p=prev]').disabled=st.page===0;
  pg.querySelector('[data-p=next]').disabled=pg.querySelector('[data-p=last]').disabled=st.page>=pages-1;
  pg.querySelector('select').value=String(size);
}
function tpgAttach(table){
  if(!table.isConnected||table.closest(TPG_SKIP)||!table.tBodies[0])return;
  let st=tpgState.get(table);
  const body=table.tBodies[0],first=body.rows[0]||null,count=body.rows.length;
  if(!st){
    const host=tpgHost(table);let pager=host.nextElementSibling;
    if(!pager?.classList.contains('tpg')){
      pager=document.createElement('div');pager.className='tpg';pager.hidden=true;
      pager.innerHTML=`<span class="tpg-count"></span><button type="button" class="btn small" data-p="first" title="第一頁" aria-label="第一頁">«</button><button type="button" class="btn small" data-p="prev">上一頁</button><span class="tpg-page"></span><button type="button" class="btn small" data-p="next">下一頁</button><button type="button" class="btn small" data-p="last" title="最後一頁" aria-label="最後一頁">»</button><label>每頁 <select aria-label="每頁筆數">${TPG_SIZES.map(n=>`<option>${n}</option>`).join('')}</select></label>`;
      host.after(pager);
    }
    pager._tpgTable=table;
    st={page:0,first:null,count:-1,pager};tpgState.set(table,st);
  }
  if(st.first!==first||st.count!==count){
    // 表格重新繪製：有選取的列就翻到它那一頁，列數相同 (同一份資料更新) 維持頁碼，否則回到第一頁
    const rows=tpgRows(body),sel=rows.findIndex(r=>r.matches('.on,.sel,[aria-selected=true]'));
    if(sel>=0)st.page=Math.floor(sel/tpgSize());else if(st.count!==count)st.page=0;
    st.first=first;st.count=count;
  }
  tpgDraw(table);
}
function tpgFlush(){tpgRaf=0;const list=[...tpgDirty];tpgDirty.clear();list.forEach(tpgAttach);}
function tpgMark(node){
  if(node.nodeType!==1)node=node.parentElement;if(!node)return;
  const t=node.closest('table');if(t)tpgDirty.add(t);
  if(node.querySelectorAll)node.querySelectorAll('table').forEach(x=>tpgDirty.add(x));
  if(!tpgRaf)tpgRaf=requestAnimationFrame(tpgFlush);
}
new MutationObserver(list=>{for(const m of list){if(m.target.closest?.('.ace_editor'))continue;
  if(m.target.nodeType===1&&(m.target.tagName==='TBODY'||m.target.tagName==='TABLE'))tpgMark(m.target);
  for(const n of m.addedNodes)if(n.nodeType===1&&n.tagName!=='TD'&&!n.classList.contains('tpg'))tpgMark(n);}}).observe(document.documentElement,{childList:true,subtree:true});
document.addEventListener('click',e=>{
  const b=e.target.closest('.tpg [data-p]');if(!b)return;
  const table=b.closest('.tpg')._tpgTable,st=table&&tpgState.get(table);if(!st)return;
  const size=tpgSize(),pages=Math.max(1,Math.ceil(tpgRows(table.tBodies[0]).length/size));
  st.page={first:0,prev:st.page-1,next:st.page+1,last:pages-1}[b.dataset.p];tpgDraw(table);
});
document.addEventListener('change',e=>{
  if(!e.target.matches('.tpg select'))return;
  const size=+e.target.value;setUiPref('tablePageSize',size);
  document.querySelectorAll('.tpg').forEach(pg=>{const t=pg._tpgTable,st=t&&tpgState.get(t);if(st&&t.isConnected){st.page=0;tpgDraw(t);}});
});
requestAnimationFrame(()=>document.querySelectorAll('table').forEach(t=>tpgDirty.add(t))||tpgFlush());

// 長短線開關旁的資料起訖日期 (初始化時載入的 data_short／data_long)；後端依檔案快取，這裡 60 秒內不重問
const rangeCache={};
function dataRange(mode){
  const hit=rangeCache[mode];if(hit&&Date.now()-hit.at<60000)return hit.req;
  const req=api(`/api/bt/data-range?mode=${mode}`).catch(()=>null);rangeCache[mode]={at:Date.now(),req};return req;
}
function showDataRange(el,mode){
  if(!el||!mode)return;el.dataset.mode=mode;
  dataRange(mode).then(r=>{
    if(el.dataset.mode!==mode)return;
    el.textContent=r?.start?`${r.start} ~ ${r.end}`:'';
    el.title=r?.start?`${mode==='long'?'長線 data_long':'短線 data_short'} 資料期間${r.file?`（${r.file}）`:''}`:(r?.message||'');
  });
}
function wsRenderResults(){
  const r=ws.results||{history:{cards:[]},summary:{items:[]},overview:null};
  // 短線／長線滑動開關 (策略編輯視窗內另有一個同步的開關)
  for(const id of ['wsModeLong','wsxModeLong'])if($(id))$(id).checked=ws.mode==='long';
  showDataRange($('wsRange'),ws.mode);
  const cards=r.history.cards||[];
  $('wsHistory').innerHTML=cards.length?cards.map(c=>`<option value="${esc(c.id)}"${c.id===r.history.current?' selected':''}>${c.benchmark?'★ ':''}${c.marked?'◆ ':''}${esc(c.title)} · ${esc(c.time)} · ${esc(c.profit)}${c.holdout?' · 🔒保留期':''}</option>`).join(''):'<option value="">尚無回測紀錄</option>';
  $('wsHistory').disabled=!cards.length;
  const current=cards.find(c=>c.id===r.history.current);
  const preview=ws.progress?.preview;
  wsRenderMetrics(preview&&preview.mode===ws.mode?preview.items:r.summary.items||[]);
  // 與舊版相同：只保存 Summary 的舊紀錄提示無法還原圖表
  const old=current&&r.overview&&!r.overview.history_available;
  $('wsWarn').hidden=!old;$('wsWarn').textContent=old?'此舊紀錄只保存 Summary，沒有交易與 KBar，無法還原該次圖表。之後的新回測會保存完整分析資料。':'';
  wsRenderOverview();
  wsLoadStats();wsLoadPerf();
  notifyResults();
}
$('wsModeLong').onchange=()=>{
  const mode=$('wsModeLong').checked?'long':'short';if(mode===ws.mode)return;
  ws.mode=mode;ws.chartKey='';ws.modePending=true;
  api('/api/bt/mode',{method:'PUT',body:{mode:ws.mode}}).catch(()=>{}).finally(()=>{ws.modePending=false;});
  wsLoadResults();
};
$('wsHistory').onchange=()=>{
  api('/api/bt/select',{method:'POST',body:{mode:ws.mode,id:$('wsHistory').value}}).then(wsLoadResults).catch(error=>focusField('#wsHistory',error.message));
};
function wsRenderMetrics(items){
  $('wsMetrics').innerHTML=items.length?items.map(item=>{
    const value=item.record_high?'gold':item.change>0?'inc':item.change<0?'dec':'';
    const delta=item.key==='TotalProfit'&&item.record_high?'gold':item.delta_change>0?'inc':item.delta_change<0?'dec':'mut';
    // 回測總損益：點一下展開回測紀錄列表 (workspace.js)
    const open=item.key==='TotalProfit'?' data-rec tabindex="0" role="button" aria-haspopup="dialog"':'';
    return `<div class="metric" data-key="${esc(item.key)}"${open} title="${esc(item.help)}${open?'\n點一下展開回測紀錄':''}"><small>${esc(item.label)}</small><b class="${value}">${esc(item.value)}</b><span class="${delta}">${esc(item.delta)}</span></div>`;
  }).join(''):`<p class="empty">${ws.results&&!ws.results.snapshot?'尚無回測快照。請執行回測，或在設定中重新讀取已匯出的快照。':`${ws.mode} 尚無回測紀錄，請切換模式或執行回測。`}</p>`;
}
// Benchmark／標記／刪除只在展開的回測紀錄列表 (workspace.js) 操作

// 分析檢視
const BUILTIN_TABS=['overview','statistics','performance'];
let shownTab='';
function wsRenderTabs(){
  if(!WS_TABS.some(([key])=>key===prefs.wsTab))prefs.wsTab='overview';
  $('wsTabs').innerHTML=WS_TABS.map(([key,label])=>`<button type="button" role="tab" class="tab" data-t="${key}" aria-selected="${key===prefs.wsTab}">${label}</button>`).join('');
  const overview=prefs.wsTab==='overview',module=registry.tabs[prefs.wsTab];
  $('wsOverview').hidden=!overview;$('wsStats').hidden=prefs.wsTab!=='statistics';$('wsPerf').hidden=prefs.wsTab!=='performance';
  for(const [key,handlers] of Object.entries(registry.tabs)){if(handlers.el)handlers.el.hidden=key!==prefs.wsTab;if(key!==prefs.wsTab&&shownTab===key&&handlers.hide)try{handlers.hide();}catch(_){}}
  if(prefs.wsTab==='statistics')wsLoadStats();
  if(prefs.wsTab==='performance')wsLoadPerf();
  const nav=takeNav('workspace');
  if(module)try{module.show(nav?.payload);}catch(error){console.error(error);}
  if(prefs.wsTab==='statistics'&&nav?.payload?.returnFrom)stReturnTo(nav.payload.section);
  shownTab=prefs.wsTab;
  if(overview)wsRenderOverview();
}
$('wsTabs').onclick=e=>{const tab=e.target.closest('[data-t]');if(!tab)return;savePrefs({wsTab:tab.dataset.t});wsRenderTabs();};

// 從 ③ 返回統計：等表格畫好後捲回原本的區塊 (period＝年度／月份，其餘＝條件表)
function stReturnTo(section){
  const target=section==='period'?'stPeriod':'stReasons';
  let tries=0;
  const go=()=>{
    const el=$(target);
    if(el&&el.children.length&&el.closest('.scroll')?.offsetHeight){const box=el.closest('.scroll');box.scrollIntoView({block:'center',behavior:'smooth'});box.classList.add('flash');setTimeout(()=>box.classList.remove('flash'),1600);return;}
    if(++tries<40)setTimeout(go,150);
  };
  setTimeout(go,50);
}
function wsRenderOverview(){
  if(!wsNative()||prefs.wsTab!=='overview')return;
  const o=ws.results?.overview;
  $('ovTitle').textContent=o?.title||'總覽';
  $('ovTotal').textContent=o?`${fmt(o.trades)} 筆 · 損益 ${o.total}`:'';
  $('ovCaption').textContent=o?.caption||'';
  $('ovEmpty').hidden=!!o?.series;
  $('ovEmpty').textContent=o&&!o.history_available?'此舊紀錄只保存 Summary，沒有交易資料，無法還原圖表。':'尚無回測結果';
  $('ovYears').innerHTML=(o?.years||[]).map(y=>`<tr><td>${esc(y.year)}</td><td class="n money ${cls(y.profit)}">${fmt(y.profit)}</td><td class="n">${fmt(y.count)}</td><td class="n">${fmt(y.win,1)}</td></tr>`).join('')||'<tr><td colspan="4" class="empty">—</td></tr>';
  $('ovConditions').innerHTML=(o?.conditions||[]).map(c=>`<tr><td class="${c.rank==='最好'?'up':'down'}">${esc(c.rank)}</td><td title="${esc(c.condition)}">${esc(c.condition)}</td><td class="n money ${cls(c.profit)}">${fmt(c.profit)}</td><td class="n">${fmt(c.count)}</td></tr>`).join('')||'<tr><td colspan="4" class="empty">—</td></tr>';
  wsDrawOverview(o);
}
function wsDrawOverview(o){
  const key=`${prefs.theme}|${ws.results?.snapshot}|${ws.results?.history?.current}|${ws.mode}`;
  if(ws.chart&&ws.chartKey===key)return;
  if(ws.chart){ws.chart.remove();ws.chart=null;}
  ws.chartKey=key;
  if(!o?.series||!window.LightweightCharts)return;
  const ink=cssColor('--ink'),muted=cssColor('--muted'),grid=cssColor('--line'),accent=cssColor('--accent');
  const el=$('ovChart');
  ws.chart=LightweightCharts.createChart(el,{autoSize:true,layout:{background:{color:'transparent'},textColor:muted,fontFamily:getComputedStyle(document.body).fontFamily},
    grid:{vertLines:{color:alpha(grid,.5)},horzLines:{color:alpha(grid,.5)}},rightPriceScale:{borderColor:grid},
    timeScale:{borderColor:grid,fixLeftEdge:true,fixRightEdge:true},crosshair:{mode:0},localization:{priceFormatter:v=>fmt(v)}});
  const points=rows=>rows.map(([t,v])=>({time:t,value:v}));
  const up=cssColor('--up'),zero={type:'price',price:0};
  const value=ws.chart.addBaselineSeries({baseValue:zero,topLineColor:accent,topFillColor1:alpha(accent,.26),topFillColor2:alpha(accent,.03),
    bottomLineColor:up,bottomFillColor1:alpha(up,.03),bottomFillColor2:alpha(up,.2),lineWidth:2,priceLineVisible:false,title:'本次'});
  value.setData(points(o.series.value));
  const tipItems=[{series:value,name:o.kind==='equity'?'淨權益':'累積損益',color:accent}];
  let legend=`<span><b style="color:${accent}">━</b> ${o.kind==='equity'?'淨權益':'累積損益'}</span>`;
  if(o.benchmark?.value){
    const bench=ws.chart.addLineSeries({color:ink,lineWidth:1,lineStyle:2,priceLineVisible:false,lastValueVisible:true,title:'Benchmark'});
    bench.setData(points(o.benchmark.value));tipItems.push({series:bench,name:'Benchmark',color:ink,dash:true});legend+=`<span><b class="flat">- -</b> Benchmark</span>`;
  }
  if(o.series.drawdown){
    const dd=ws.chart.addBaselineSeries({priceScaleId:'dd',baseValue:zero,topLineColor:'transparent',topFillColor1:'transparent',topFillColor2:'transparent',
      bottomLineColor:up,bottomFillColor1:alpha(up,.15),bottomFillColor2:alpha(up,.45),lineWidth:1,priceLineVisible:false,lastValueVisible:false});
    ws.chart.priceScale('dd').applyOptions({scaleMargins:{top:.78,bottom:0},borderColor:grid});
    ws.chart.priceScale('right').applyOptions({scaleMargins:{top:.06,bottom:.26}});
    dd.setData(points(o.series.drawdown));tipItems.push({series:dd,name:'回撤',color:up});legend+=`<span><b class="up">▇</b> 回撤 (下方)</span>`;
  }
  $('ovLegend').innerHTML=legend;
  lwTip(ws.chart,el,tipItems);
  ws.chart.timeScale().fitContent();
}
// ------------------------------------------------------------------ 統計
// 與回測平台 statistics_ui.py、drill_drawer.py 相同：年度→月份展開 (依紀錄記住)、條件統計、列動作 (特徵關聯／參數測試)、右側交易抽屜
const st={data:null,key:'',fetch:0,meta:null,metaKey:'',drawer:null,drawerFetch:0,charts:[]};
const pct=v=>num(v)===null?'—':fmt(v,1);
const pad2=v=>String(v).padStart(2,'0');
function statRun(){return ws.results?.summary?.created_at||ws.results?.history?.current||'';}
function statScope(){return `${ws.mode}|${statRun()}`;}
// 選取的年度／月份依「這筆回測紀錄」記住 (與 statistics-period 偏好相同)
function statPeriod(){const p=(uiPref('statPeriod',{})||{})[statScope()]||{};return {year:+p.year||0,month:+p.month||0};}
function saveStatPeriod(year,month){
  const all={...(uiPref('statPeriod',{})||{})},key=statScope();delete all[key];all[key]={year:year||0,month:year?month||0:0};
  const keys=Object.keys(all);keys.slice(0,Math.max(0,keys.length-60)).forEach(k=>delete all[k]);
  setUiPref('statPeriod',all);
}
function statSubsets(){return prefs.statExit?['全部出場','停損','停利']:['全部進場','建倉','加碼'];}
// 條件類型分別記住進場與出場的選擇
function statSubset(){const v=(uiPref('statSubset',{})||{})[prefs.statExit?'出場':'進場'];return statSubsets().includes(v)?v:statSubsets()[0];}
function periodFilter(year,month){
  if(!year)return {dates:[],label:'全部年度'};
  const last=month?new Date(Date.UTC(year,month,0)).getUTCDate():31;
  return {dates:[{field:'close_Time',op:'介於',value:`${year}-${pad2(month||1)}-01`,upper:`${year}-${pad2(month||12)}-${pad2(last)}`}],
    label:month?`${year}/${pad2(month)}`:String(year)};
}
function reasonSeed(reason){
  // 「<種類> - <代碼>」且種類可做參數測試 (parameter_grid.REASON_CLASS)
  const text=String(reason??''),at=text.indexOf(' - ');if(at<0)return null;
  const kind=text.slice(0,at).trim(),code=text.slice(at+3).trim();
  return code&&(st.meta?.reason_kinds||['建倉','加碼','停損','停利']).includes(kind)?{kind,code}:null;
}
async function wsLoadStats(force){
  stDrawerSync();
  if(!wsNative()||prefs.wsTab!=='statistics')return;
  const {year,month}=statPeriod(),subset=statSubset();
  const q=`mode=${ws.mode}&year=${year}&month=${month}&exit=${!!prefs.statExit}&subset=${encodeURIComponent(subset)}`;
  const key=`${q}|${ws.results?.snapshot}|${statRun()}`;
  if(!force&&key===st.key){wsRenderStats();return;}
  st.key=key;const id=++st.fetch,scope=statScope();
  try{
    const [data,meta]=await Promise.all([api('/api/bt/statistics?'+q),st.metaKey===scope&&st.meta?st.meta:api(`/api/bt/extras/statmeta?mode=${ws.mode}`)]);
    if(id!==st.fetch)return;st.data=data;st.meta=meta;st.metaKey=scope;
  }catch(error){toast(`無法讀取統計：${error.message}`,true);return;}
  // 紀錄裡沒有記住的年份／月份時改回全部
  if(st.data&&((st.data.year||0)!==year||(st.data.month||0)!==month))saveStatPeriod(st.data.year||0,st.data.month||0);
  wsRenderStats();
}
const actBtn=(act,label,title)=>`<button type="button" class="chip st-act" data-act="${act}" title="${esc(title)}">${label}</button>`;
function wsRenderStats(){
  const d=st.data||{years:[],months:[],reasons:[]};
  const year=d.year,month=d.month;
  $('stBack').hidden=!year;
  $('stPeriodNote').textContent=year?(month?`${year} 年每月統計 · 已選 ${year}/${pad2(month)}`:`${year} 年每月統計`):(d.empty?'本次沒有交易':'點選年度展開月份');
  $('stPeriodHead').innerHTML=`<tr><th>方向</th><th>${year?'月份':'年度'}</th><th class="n">損益</th><th class="n">筆數</th><th class="n">平均獲利</th><th class="n">平均虧損</th><th class="n">勝率%</th><th class="n">盈虧比</th><th></th></tr>`;
  const rows=year?d.months:d.years;
  const featHelp='帶著這個期間（與方向）到「回測結果分析」的特徵關聯';
  $('stPeriod').innerHTML=rows.length?rows.map(r=>{
    const label=year?`${r.year}/${pad2(r.month)}`:String(r.year);
    const selected=year&&month===r.month;
    return `<tr class="pick${selected?' on':''}" tabindex="0" data-y="${r.year}" data-m="${year?r.month:''}" data-side="${esc(r.trade_type??'')}"><td>${esc(r.trade_type)}</td><td>${esc(label)}</td><td class="n money ${cls(r.profit)}">${fmt(r.profit)}</td><td class="n">${fmt(r.total_trades)}</td><td class="n money">${fmt(r.mean_profits,1)}</td><td class="n money">${fmt(r.mean_losses,1)}</td><td class="n">${pct(r.win_rate)}</td><td class="n">${fmt(r.profit_ratio,2)}</td><td class="st-acts">${num(r.year)===null?'':actBtn('features','特徵關聯',featHelp)}</td></tr>`;
  }).join(''):'<tr><td colspan="9" class="empty">本次沒有交易，尚無年度／月份統計。</td></tr>';
  $('stExit').checked=!!prefs.statExit;
  chips($('stSubset'),statSubsets().map(v=>[v,v]),statSubset(),v=>{setUiPref('statSubset',{...(uiPref('statSubset',{})||{}),[prefs.statExit?'出場':'進場']:v});wsLoadStats();});
  $('stReasonNote').textContent=year?(month?`目前統計月份：${year}/${pad2(month)}`:`目前統計年度：${year}`):'全部年度';
  const open=st.drawer?.target;
  $('stReasons').innerHTML=d.reasons.length?d.reasons.map(r=>{
    const text=String(r.reason??''),seed=reasonSeed(text);
    const acts=(seed?actBtn('params','參數測試',`在「策略驗證」測試 ${seed.kind} ${seed.code} 的參數`):'')+(text.trim()?actBtn('features','特徵關聯','帶著這個條件到「回測結果分析」的特徵關聯'):'');
    return `<tr class="pick${open&&open.column===d.column&&open.reason===text?' on':''}" tabindex="0" data-r="${esc(text)}"><td>${esc(r.reason)}</td><td class="n">${fmt(r.count)}</td><td class="n">${fmt(r.wins)}</td><td class="n">${fmt(r.loss)}</td><td class="n money ${cls(r.profit)}">${fmt(r.profit)}</td><td class="n money ${cls(r.avg_profit)}">${fmt(r.avg_profit,1)}</td><td class="n">${pct(r.win_rate)}</td><td class="n">${num(r.median_duration)===null?'—':fmt(r.median_duration,1)}</td><td class="st-acts">${acts}</td></tr>`;
  }).join(''):'<tr><td colspan="9" class="empty">沒有對應條件紀錄。</td></tr>';
}
function rowActivate(el,handler,action){
  el.addEventListener('click',e=>{
    const tr=e.target.closest('tr.pick');if(!tr)return;
    const button=e.target.closest('button[data-act]');
    if(button){e.stopPropagation();action(tr,button.dataset.act);return;}
    handler(tr);
  });
  el.addEventListener('keydown',e=>{if(e.key!=='Enter'&&e.key!==' ')return;if(e.target.closest('button'))return;const tr=e.target.closest('tr.pick');if(tr){e.preventDefault();handler(tr);}});
}
// 前往 ③ 的特徵關聯 (open_trade_analysis(features=True))
function statFeatures(conditions,year,month,reason,section){
  const period=periodFilter(year,month);
  go('trades',{conditions:[...conditions,...period.dates],view:'特徵關聯',scope:'全部篩選結果',
    origin:{run:statRun(),mode:ws.mode,period:period.label,reason:reason||'',section}});
}
rowActivate($('stPeriod'),tr=>{
  const y=+tr.dataset.y,m=tr.dataset.m?+tr.dataset.m:0,p=statPeriod();
  if(!p.year)saveStatPeriod(y,0);
  else saveStatPeriod(p.year,p.month===m?0:m);  // 再點一次取消月份
  wsLoadStats();
},(tr,act)=>{
  if(act!=='features')return;
  const side=tr.dataset.side,monthly=!!tr.dataset.m;
  const conditions=side&&st.meta?.has_trade_type?[{field:'trade_type',op:'等於',value:side}]:[];
  statFeatures(conditions,+tr.dataset.y,monthly?+tr.dataset.m:0,'','period');
});
$('stBack').onclick=()=>{saveStatPeriod(0,0);wsLoadStats();};
$('stExit').onchange=()=>{savePrefs({statExit:$('stExit').checked});wsLoadStats();};
rowActivate($('stReasons'),tr=>{
  const d=st.data;if(!d)return;
  stDrawerOpen({column:d.column,reason:tr.dataset.r,year:d.year||0,month:d.month||0});
},(tr,act)=>{
  const d=st.data;if(!d)return;
  const reason=tr.dataset.r;
  if(act==='params'){const seed=reasonSeed(reason);if(seed)go('workspace:validation',{seed});return;}
  if(act==='features')statFeatures([{field:d.column,op:'等於',value:reason}],d.year||0,d.month||0,reason,'reason');
});

// 交易抽屜：點選條件後從右側滑出；只對同一筆紀錄有效，關閉前會一直記住 (含選取的交易)
const drillTime=t=>t===null||t===undefined?'':new Date(t*1000).toISOString().slice(0,16).replace('T',' ');
function stDrawerEl(){
  let el=$('stDrawer');if(el)return el;
  el=document.createElement('aside');el.id='stDrawer';el.className='drill';el.hidden=true;
  el.setAttribute('role','dialog');el.setAttribute('aria-label','交易抽屜');
  el.innerHTML=`<header class="drill-head"><div class="drill-heading"><div class="drill-crumbs" id="drCrumbs"></div><h2 class="drill-title" id="drTitle"></h2><div class="drill-chips" id="drChips"></div></div>
    <button type="button" class="icon-btn" id="drClose" title="關閉（Esc）" aria-label="關閉交易抽屜"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header>
    <div class="drill-body"><div class="drill-metrics" id="drMetrics"></div><p class="drill-cap" id="drCaption"></p><div class="drill-chart" id="drChart"></div>
    <div class="scroll drill-table" id="drTable"><table><thead id="drHead"></thead><tbody id="drRows"></tbody></table></div><p class="phase" id="drMore"></p></div>
    <footer class="drill-foot"><a class="btn" id="drCsv" download="drill-trades.csv">下載 CSV</a><button type="button" class="btn primary" id="drOpen">在「回測結果分析」開啟 ›</button></footer>`;
  $('ws').append(el);
  $('drClose').onclick=stDrawerClose;
  $('drOpen').onclick=()=>{
    // 帶著條件與期間前往 ③ (open_trade_analysis(features=False))
    const t=st.drawer?.target;if(!t)return;
    const period=periodFilter(t.year,t.month);
    const conditions=t.column&&t.reason?[{field:t.column,op:'等於',value:t.reason}]:[];
    stDrawerClose();
    go('trades',{conditions:[...conditions,...period.dates],view:'走勢與進出場',origin:{run:t.run,mode:t.mode,period:period.label,reason:t.reason||'',section:t.section||'reason'}});
  };
  const pickRow=tr=>{
    const d=st.drawer;if(!d||!tr)return;
    const id=+tr.dataset.id;d.target.trade=d.target.trade===id?null:id;  // 再點一次取消選取
    setUiPref('stDrawer',d.target);stDrawerTrade();
  };
  $('drRows').addEventListener('click',e=>pickRow(e.target.closest('tr[data-id]')));
  $('drRows').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){const tr=e.target.closest('tr[data-id]');if(tr){e.preventDefault();pickRow(tr);}}});
  addEventListener('keydown',e=>{if(e.key==='Escape'&&!el.hidden)stDrawerClose();});
  registry.theme.push(()=>{if(!el.hidden)stDrawerCharts();});
  return el;
}
function stDrawerQuery(t){return `mode=${encodeURIComponent(t.mode)}&column=${encodeURIComponent(t.column)}&reason=${encodeURIComponent(t.reason)}&year=${t.year||0}&month=${t.month||0}`;}
function stDrawerOpen(spec){
  const target={run:statRun(),mode:ws.mode,...spec,label:periodFilter(spec.year,spec.month).label,section:'reason',trade:null};
  setUiPref('stDrawer',target);stDrawerLoad(target);
  if(st.data)wsRenderStats();
}
function stDrawerClose(){
  setUiPref('stDrawer',{});st.drawer=null;st.drawerFetch++;
  const el=$('stDrawer');if(el){el.classList.remove('open');el.hidden=true;}
  stDrawerClear();hideTip();
  if(st.data)wsRenderStats();
}
function stDrawerSync(){
  if(!wsNative())return;
  const saved=uiPref('stDrawer',null),run=statRun();
  if(!saved||!saved.run||saved.run!==run||saved.mode!==ws.mode){
    if(st.drawer){st.drawer=null;const el=$('stDrawer');if(el){el.classList.remove('open');el.hidden=true;}stDrawerClear();}
    return;
  }
  const key=stDrawerQuery(saved)+'|'+ws.results?.snapshot;
  if(!st.drawer||st.drawer.key!==key)stDrawerLoad(saved);
}
async function stDrawerLoad(target){
  const el=stDrawerEl(),id=++st.drawerFetch;
  st.drawer={target:{...target},key:stDrawerQuery(target)+'|'+ws.results?.snapshot,data:null,trade:null};
  el.hidden=false;requestAnimationFrame(()=>el.classList.add('open'));
  stDrawerRender();
  try{const data=await api('/api/bt/extras/drawer?'+stDrawerQuery(target));if(id!==st.drawerFetch)return;st.drawer.data=data;}
  catch(error){if(id===st.drawerFetch){toast(`無法讀取交易抽屜：${error.message}`,true);stDrawerClose();}return;}
  stDrawerRender();
  if(st.drawer.target.trade!==null&&st.drawer.target.trade!==undefined)stDrawerTrade();
}
async function stDrawerTrade(){
  const d=st.drawer;if(!d?.data)return;
  const id=d.target.trade;
  if(id===null||id===undefined||!d.data.rows.some(r=>r[0]===id)){d.target.trade=null;d.trade=null;stDrawerRender();return;}
  d.trade={id,loading:true};stDrawerRender();
  const fetchId=st.drawerFetch;
  try{
    const trade=await api(`/api/bt/extras/drawer/trade?id=${id}&${stDrawerQuery(d.target)}`);
    if(fetchId!==st.drawerFetch||st.drawer!==d||d.target.trade!==id)return;
    d.trade=trade;
  }catch(error){if(st.drawer===d&&d.target.trade===id)d.trade={id,note:error.message};}
  stDrawerRender();
}
function stDrawerClear(){for(const c of st.charts)try{c.remove();}catch(_){}st.charts=[];const chart=$('drChart');if(chart)chart.innerHTML='';}
function stDrawerRender(){
  const d=st.drawer;if(!d)return;
  const t=d.target,data=d.data;
  const kind=t.section==='period'?'年度／月份':'進出場條件',head=String(t.reason||'').split(' - ')[0];
  $('drCrumbs').textContent=[kind,head].filter(Boolean).join(' › ');
  $('drTitle').textContent=t.reason||t.label||'交易';
  $('drChips').innerHTML=[t.label||'全部年度',t.mode,data?`${fmt(data.total)} 筆`:''].filter(Boolean).map(v=>`<span>${esc(v)}</span>`).join('');
  $('drMetrics').innerHTML=data?data.summary.map(([name,value])=>`<span><small>${esc(name)}</small><b>${esc(value)}</b></span>`).join(''):'';
  $('drCsv').href=`/api/bt/extras/drawer.csv?${stDrawerQuery(t)}`;
  const empty=data&&!data.total;
  $('drTable').hidden=!data||empty;$('drChart').hidden=!data||empty;
  if(!data){$('drCaption').textContent='讀取中…';$('drCaption').className='drill-cap';$('drRows').innerHTML='';$('drMore').textContent='';stDrawerClear();return;}
  if(empty){$('drCaption').textContent='沒有符合的交易。';$('drCaption').className='drill-cap info';$('drRows').innerHTML='';$('drMore').textContent='';stDrawerClear();return;}
  $('drCaption').className='drill-cap';
  const tr=d.trade;
  if(tr&&!tr.loading&&!tr.note&&tr.open&&tr.close)$('drCaption').textContent=`選取交易 · ${tr.open.slice(0,16)} → ${tr.close.slice(11,16)}`;
  else if(tr)$('drCaption').textContent='選取交易';
  else $('drCaption').textContent='累積損益 · 點選下方交易可看該筆 K 線';
  $('drHead').innerHTML=`<tr>${data.columns.map(c=>`<th${c==='profit'||c==='交易編號'?' class="n"':''}>${esc(c)}</th>`).join('')}</tr>`;
  const at=data.columns.indexOf('profit');
  // 金額欄 (損益、價格) 靠右，其餘置中
  const money=new Set(data.columns.map((c,i)=>/profit|price|損益|價/.test(c)?i:-1));
  $('drRows').innerHTML=data.rows.map(r=>`<tr class="pick${t.trade===r[0]?' on':''}" tabindex="0" data-id="${r[0]}">${r.map((v,i)=>`<td${i===at?` class="n money ${cls(v)}"`:money.has(i)?' class="money"':i===0?' class="n"':''}>${i===at?fmt(v):esc(v)}</td>`).join('')}</tr>`).join('');
  $('drMore').textContent=data.total>data.rows.length?`共 ${fmt(data.total)} 筆，抽屜顯示前 ${fmt(data.rows.length)} 筆；完整清單請在「回測結果分析」開啟。`:'';
  stDrawerCharts();
}
function stDrawerCharts(){
  const d=st.drawer;stDrawerClear();
  if(!d?.data||!d.data.total||!window.LightweightCharts)return;
  const el=$('drChart'),c=colors(),tr=d.trade;
  if(tr){
    if(tr.loading){el.innerHTML='<p class="phase">讀取 K 線中…</p>';return;}
    if(tr.note||!tr.bars){el.innerHTML=`<p class="phase">${esc(tr.note||'找不到這筆交易期間的 KBar。')}</p>`;return;}
    const box=document.createElement('div');el.append(box);
    const chart=lwChart(box,{height:210});st.charts.push(chart);
    const candles=chart.addCandlestickSeries({upColor:c.up,downColor:c.down,borderVisible:false,wickUpColor:c.up,wickDownColor:c.down,priceLineVisible:false,lastValueVisible:false});
    candles.setData(tr.bars.map(([time,open,high,low,close])=>({time,open,high,low,close})));
    const times=tr.bars.map(b=>b[0]),markColor={'進場':'#06b6d4','出場':'#f59e0b'};
    const markers=tr.marks.map(m=>{let i=times.length-1;while(i>0&&times[i]>m.time)i--;return {time:times[i],position:m.label==='進場'?'belowBar':'aboveBar',color:markColor[m.label],shape:m.label==='進場'?'arrowUp':'arrowDown',text:`${m.label} ${fmt(m.price)}`};}).sort((a,b)=>a.time-b.time);
    candles.setMarkers(markers);
    drillTip(chart,box,p=>{const b=p.seriesData.get(candles);if(!b)return '';const marks=tr.marks.filter(m=>markers.some(k=>k.time===p.time&&k.text.startsWith(m.label))).map(m=>`<br><b style="color:${markColor[m.label]}">${m.label}</b> ${fmt(m.price)}`).join('');
      return `${drillTime(p.time)}<br>開 ${fmt(b.open)} · 高 ${fmt(b.high)}<br>低 ${fmt(b.low)} · 收 ${fmt(b.close)}${marks}`;});
    chart.timeScale().fitContent();
  }else if(d.data.cumulative?.length){
    const box=document.createElement('div');el.append(box);
    const chart=lwChart(box,{height:150});st.charts.push(chart);
    const line=chart.addLineSeries({color:c.accent,lineWidth:2,priceLineVisible:false,lastValueVisible:false});
    // 同一時間多筆平倉只留最後的累計值
    const points=new Map();for(const [time,value] of d.data.cumulative)if(time!==null)points.set(time,value);
    line.setData([...points].map(([time,value])=>({time,value})));
    drillTip(chart,box,p=>{const v=p.seriesData.get(line);return v?`${drillTime(p.time)}<br>累積損益 <b class="${cls(v.value)}">${fmt(v.value)}</b>`:'';});
    chart.timeScale().fitContent();
  }
}
function drillTip(chart,box,html){
  chart.subscribeCrosshairMove(p=>{
    if(!p.time||!p.point||p.point.x<0||p.point.y<0){hideTip();return;}
    const text=html(p);if(!text){hideTip();return;}
    const r=box.getBoundingClientRect();showTip(text,{clientX:r.left+p.point.x,clientY:r.top+p.point.y});
  });
  box.addEventListener('mouseleave',hideTip);
}

// ------------------------------------------------------------------ 績效圖表
const PF_CHARTS=[['price','日 K 與均線'],['balance','累積損益'],['drawdown','每日回撤（百分點）'],['returns','每日標準化損益（%）'],
  ['distribution','交易損益分布'],['monthly','每月損益'],['yearly','每年損益'],['duration_all','持倉期間分布'],['duration_reason','依進場條件統計持倉期間']];
const PF_HELP={price:'日 K 線與 5／20／60 日均線。用來對照策略在什麼行情進場、出場。',
  balance:'平倉損益點數的逐日累計（未扣成本、未含未實現損益）。斜率代表賺錢速度。',
  drawdown:'每筆交易報酬率（%）逐日累加後距前高的差，單位為百分點；不考慮口數與未實現虧損，只適合比較同一策略不同版本。紅色虛線為 -10。',
  returns:'每日已平倉損益除以進場金額的百分比。紅色虛線為 ±10。',
  distribution:'每筆交易損益的分布。右尾長、左尾短較理想。',monthly:'每月平倉損益點數（按進場月份）。',yearly:'每年平倉損益點數（按進場年度）。',
  duration_all:'每筆成交明細從進場到出場的經過分鐘，包含休市時間。左圖為全部交易，右圖比較獲利與虧損。',
  duration_reason:'依所選的建倉／加碼和獲利／虧損分組，損益為零不計入。'};
const pf={data:null,key:'',fetch:0,charts:[],syncing:false,order:null};
// 績效圖表順序 (拖曳 ⠿ 或 Alt+↑↓ 調整)：與舊版回測平台共用偏好
const PF_HOLDINGS=['positions','position_distribution','equity'];
api('/api/bt/perf-order').then(r=>{pf.order=r.order;if(pf.data)wsRenderPerf();}).catch(()=>{});
function pfSorted(keys){
  const order=pf.order||[];
  const rank=k=>{
    if(k==='exposure_settings'){const r=PF_HOLDINGS.map(h=>order.indexOf(h)).filter(i=>i>=0);return r.length?Math.min(...r)-.5:1e6;}
    const i=order.indexOf(k);return i<0?1e6:i;
  };
  return keys.map((k,i)=>[k,i]).sort((a,b)=>rank(a[0])-rank(b[0])||a[1]-b[1]).map(x=>x[0]);
}
function pfMove(key,target,after){
  if(!pf.order||key===target||key==='exposure_settings')return;
  if(target==='exposure_settings'){target=pfSorted(PF_HOLDINGS)[0];after=false;}
  const order=pf.order.filter(k=>k!==key);let i=order.indexOf(target);if(i<0)return;if(after)i++;
  order.splice(i,0,key);pf.order=order;wsRenderPerf();
  api('/api/bt/perf-order',{method:'PUT',body:{order}}).then(r=>{pf.order=r.order;}).catch(error=>toast(`無法儲存圖表順序：${error.message}`,true));
  requestAnimationFrame(()=>document.querySelector(`.pf-card[data-k="${key}"] .pf-grip`)?.focus());
}
async function wsLoadPerf(force){
  if(!wsNative()||prefs.wsTab!=='performance')return;
  const q=`mode=${ws.mode}&stat=${encodeURIComponent(prefs.durStat)}&add=${prefs.durAdd}&loss=${prefs.durLoss}&product=${encodeURIComponent(prefs.perfProduct||'')}`;
  const key=`${q}|${ws.results?.snapshot}|${ws.results?.history?.current}`;
  if(!force&&key===pf.key)return;
  pf.key=key;const id=++pf.fetch;
  if(!pf.data)$('pfCharts').innerHTML='<p class="empty">讀取中…</p>';
  try{const data=await api('/api/bt/performance?'+q);if(id!==pf.fetch)return;pf.data=data;}
  catch(error){toast(`無法讀取績效圖表：${error.message}`,true);return;}
  wsRenderPerf();
}
function pfDrag(keys){
  let dragging=null;
  $('pfCharts').querySelectorAll('.pf-card').forEach(card=>{
    const grip=card.querySelector('.pf-grip'),key=card.dataset.k;
    if(grip){
      grip.ondragstart=e=>{dragging=key;e.dataTransfer.effectAllowed='move';e.dataTransfer.setData('text/plain',key);card.classList.add('dragging');};
      grip.ondragend=()=>{dragging=null;card.classList.remove('dragging');};
      grip.onkeydown=e=>{
        if(!e.altKey||!['ArrowUp','ArrowDown'].includes(e.key))return;
        e.preventDefault();const i=keys.indexOf(key),j=i+(e.key==='ArrowUp'?-1:1);
        if(j>=0&&j<keys.length)pfMove(key,keys[j],e.key==='ArrowDown');
      };
    }
    card.ondragover=e=>{if(dragging&&dragging!==key){e.preventDefault();card.classList.add('drop');}};
    card.ondragleave=()=>card.classList.remove('drop');
    card.ondrop=e=>{
      e.preventDefault();card.classList.remove('drop');if(!dragging)return;
      const r=card.getBoundingClientRect();pfMove(dragging,key,e.clientY>r.top+r.height/2);
    };
  });
}
function wsRenderPerf(){
  for(const c of pf.charts)c.remove();pf.charts=[];
  const d=pf.data,chosen=prefs.perfCharts||[];
  const allCharts=[...PF_CHARTS,...registry.perf.map(x=>[x.key,x.label])];
  chips($('pfPick'),allCharts,null,v=>{
    const list=chosen.includes(v)?chosen.filter(x=>x!==v):[...chosen,v];
    savePrefs({perfCharts:allCharts.map(([k])=>k).filter(k=>list.includes(k))});wsRenderPerf();
  });
  $('pfPick').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(chosen.includes(b.dataset.v))));
  const allOpen=allCharts.every(([k])=>chosen.includes(k));
  $('pfBulk').textContent=allOpen?'關閉全部':'展開全部';
  $('pfBulk').onclick=()=>{savePrefs({perfCharts:allOpen?[]:allCharts.map(([k])=>k)});wsRenderPerf();};
  $('pfCompare').checked=!!prefs.perfCompare;$('pfCompare').disabled=!d?.benchmark;
  if(!d||d.none){$('pfCharts').innerHTML=`<p class="empty">${ws.mode==='short'?'短線':'長線'}尚無回測紀錄。</p>`;return;}
  if(d.empty&&d.missing?.length){$('pfCharts').innerHTML=`<p class="empty">績效圖表缺少欄位：${esc(d.missing.join(', '))}</p>`;return;}
  const keys=pfSorted(allCharts.map(([k])=>k).filter(k=>chosen.includes(k)));
  if(!keys.length){$('pfCharts').innerHTML='<p class="empty">從上方選擇要顯示的圖表，選擇會記住。</p>';return;}
  const extra=Object.fromEntries(registry.perf.map(x=>[x.key,x]));
  $('pfCharts').innerHTML=keys.map(k=>`<section class="pf-card" data-k="${k}"><div class="head">${k==='exposure_settings'?'':`<button type="button" class="pf-grip" draggable="true" title="拖曳調整圖表順序 (Alt+↑↓)" aria-label="調整「${esc(allCharts.find(x=>x[0]===k)[1])}」的順序">⠿</button>`}<h3 title="${esc(PF_HELP[k]||extra[k]?.help||'')}">${esc(allCharts.find(x=>x[0]===k)[1])}</h3><div class="pf-ctl push" data-ctl="${k}"></div><button type="button" class="icon-btn pf-close" data-close="${k}" title="關閉此圖表（可從上方再開啟）" aria-label="關閉「${esc(allCharts.find(x=>x[0]===k)[1])}」">×</button></div><div class="pf-body" id="pf_${k}"></div></section>`).join('');
  $('pfCharts').querySelectorAll('.pf-close').forEach(b=>b.onclick=()=>{savePrefs({perfCharts:chosen.filter(x=>x!==b.dataset.close)});wsRenderPerf();});
  const c=colors();
  pfDrag(keys);
  const SIDE={long:c.accent,short:'#b48cff'};
  for(const k of keys){
    const el=$('pf_'+k),ctl=document.querySelector(`[data-ctl="${k}"]`);
    if(extra[k]){
      try{const handle=extra[k].render(el,{mode:ws.mode,results:ws.results,data:d,colors:c,benchmark:!!prefs.perfCompare},ctl);if(handle?.remove)pf.charts.push(handle);if(handle?.timeChart){handle.timeChart.pfTime=true;pf.charts.push(handle.timeChart);}}
      catch(error){console.error(error);el.innerHTML=`<p class="empty">圖表載入失敗：${esc(error.message)}</p>`;}
      continue;
    }
    if(k==='price'){
      const p=d.price;
      if(p?.names?.length>1){ctl.innerHTML=`<select class="mini" aria-label="價格商品">${p.names.map(n=>`<option${n===p.name?' selected':''}>${esc(n)}</option>`).join('')}</select>`;ctl.querySelector('select').onchange=e=>{savePrefs({perfProduct:e.target.value});wsLoadPerf(true);};}
      if(!p){el.innerHTML='<p class="empty">此紀錄沒有 K 棒資料。</p>';continue;}
      const chart=pfTimeChart(el,c,340);
      const candle=chart.addCandlestickSeries({upColor:c.up,downColor:c.down,borderVisible:false,wickUpColor:c.up,wickDownColor:c.down,priceLineVisible:false});
      candle.setData(p.bars.map(([time,open,high,low,close])=>({time,open,high,low,close})));
      const maColors={MA5:'#f0b44c',MA20:'#38bdf8',MA60:'#b48cff'},tipItems=[{series:candle}];
      for(const [name,rows] of Object.entries(p.ma)){const s=chart.addLineSeries({color:maColors[name],lineWidth:1.5,priceLineVisible:false,lastValueVisible:false,title:name});s.setData(rows.map(([time,value])=>({time,value})));tipItems.push({series:s,name,color:maColors[name],format:v=>fmt(v,1)});}
      lwTip(chart,el,tipItems);
      pfLegend(el,Object.keys(p.ma).map(n=>[maColors[n],n]));
    }else if(['balance','drawdown','returns'].includes(k)){
      if(d.empty){el.innerHTML='<p class="empty">本次沒有成交明細。</p>';continue;}
      const column={balance:'balance',drawdown:'drawdown',returns:'return_pct'}[k];
      const chart=pfTimeChart(el,c,k==='balance'?280:230),legend=[],tipItems=[];
      const tipFmt=k==='balance'?(v=>fmt(v)):(v=>`${fmt(v,2)}%`),tipCls=k==='returns'?(v=>v>0?'up':v<0?'down':''):null;
      for(const [side,rows] of Object.entries(d.daily)){
        const series=chart.addLineSeries({color:SIDE[side]||c.accent,lineWidth:2,priceLineVisible:false,title:'',
          ...(k==='returns'?{lineVisible:false,pointMarkersVisible:true,pointMarkersRadius:3}:{})});
        series.setData(rows[column].filter(r=>r[1]!==null).map(([time,value])=>({time,value})));legend.push([SIDE[side]||c.accent,`${side} ${column}`]);
        tipItems.push({series,name:`${side} ${column}`,color:SIDE[side]||c.accent,format:tipFmt,cls:tipCls});
        if(k==='drawdown')series.createPriceLine({price:-10,color:c.up,lineStyle:2,lineWidth:1,axisLabelVisible:false,title:'-10'});
        if(k==='returns')for(const v of [-10,10])series.createPriceLine({price:v,color:c.up,lineStyle:2,lineWidth:1,axisLabelVisible:false,title:String(v)});
      }
      if(prefs.perfCompare&&d.benchmark&&k!=='returns'){
        for(const [side,rows] of Object.entries(d.benchmark)){
          const bench=chart.addLineSeries({color:c.ink,lineWidth:1,lineStyle:2,priceLineVisible:false,lastValueVisible:false});
          bench.setData(rows[column].filter(r=>r[1]!==null).map(([time,value])=>({time,value})));
          legend.push([c.ink,`Benchmark · ${side}`,true]);tipItems.push({series:bench,name:`Benchmark · ${side}`,color:c.ink,dash:true,format:tipFmt,cls:tipCls});
        }
      }
      pfLegend(el,legend);lwTip(chart,el,tipItems);
    }else if(k==='distribution'){
      if(d.empty){el.innerHTML='<p class="empty">本次沒有成交明細。</p>';continue;}
      svgBars(el,d.distribution.map(([a,b,n])=>({label:fmt(a),value:n,color:a+b<0?c.down:c.up,tip:`${fmt(a)} ～ ${fmt(b)}<br>${fmt(n)} 筆`})),{height:260,yTitle:'筆數',caption:d.distribution_label});
    }else if(k==='monthly'||k==='yearly'){
      if(d.empty){el.innerHTML='<p class="empty">本次沒有成交明細。</p>';continue;}
      svgBars(el,d[k].map(([label,value])=>({label,value,color:value>=0?c.up:c.down,tip:`${label}<br>${signed(value)}`})),{height:240,yTitle:'損益'});
    }else if(k==='duration_all'){
      const h=d.duration;
      if(!h){el.innerHTML='<p class="empty">此紀錄沒有可繪製的持倉期間資料。</p>';continue;}
      el.innerHTML='<div class="pf-pair"><div></div><div></div></div>';
      const [left,right]=el.firstChild.children;
      svgBars(left,h.all.map(([a,b,n])=>({label:fmt(a),value:n,color:c.accent,tip:`${fmt(a)} ～ ${fmt(b)} 分鐘<br>${fmt(n)} 筆`})),{height:240,yTitle:'交易筆數',caption:'全部交易'});
      svgBars(right,mergeHist(h.profit,h.loss).map(([a,b,p,l])=>({label:fmt(a),stack:[[p,c.up,'獲利'],[l,c.down,'虧損']],tip:`${fmt(a)} ～ ${fmt(b)} 分鐘<br>獲利 ${fmt(p)} 筆 · 虧損 ${fmt(l)} 筆`})),{height:240,yTitle:'交易筆數',caption:'獲利／虧損交易',legend:[[c.up,'獲利'],[c.down,'虧損']]});
    }else if(k==='duration_reason'){
      ctl.innerHTML=`<select class="mini" aria-label="持倉期間統計值">${['中位數','平均數','最小值','最大值'].map(v=>`<option${v===prefs.durStat?' selected':''}>${v}</option>`).join('')}</select>
        <label class="switch"><input type="checkbox" data-d="durAdd"${prefs.durAdd?' checked':''} role="switch"><span aria-hidden="true"></span>${prefs.durAdd?'加碼':'建倉'}</label>
        <label class="switch"><input type="checkbox" data-d="durLoss"${prefs.durLoss?' checked':''} role="switch"><span aria-hidden="true"></span>${prefs.durLoss?'虧損':'獲利'}</label>`;
      ctl.querySelector('select').onchange=e=>{savePrefs({durStat:e.target.value});wsLoadPerf(true);};
      ctl.querySelectorAll('input[data-d]').forEach(box=>box.onchange=()=>{savePrefs({[box.dataset.d]:box.checked});wsLoadPerf(true);});
      if(!d.duration_reason?.length){el.innerHTML='<p class="empty">此紀錄沒有符合所選進場類型與損益結果的交易。</p>';continue;}
      svgBars(el,d.duration_reason.map(([label,value])=>({label,value,color:c.accent,tip:`${esc(label)}<br>${prefs.durStat} ${fmt(value,1)} 分鐘`})),{height:260,yTitle:'持倉期間（分鐘）',rotate:true});
    }
  }
  pfSync();
}
$('pfCompare').onchange=()=>{savePrefs({perfCompare:$('pfCompare').checked});wsRenderPerf();};
function mergeHist(a,b){
  const map=new Map();
  for(const [lo,hi,n] of a)map.set(lo,[lo,hi,n,0]);
  for(const [lo,hi,n] of b){const r=map.get(lo)||[lo,hi,0,0];r[3]=n;map.set(lo,r);}
  return [...map.values()].sort((x,y)=>x[0]-y[0]);
}
// 時間圖的滑鼠提示 (與即時 K 線的 barTip 同樣式)：列出同一時間各序列的數值；K 棒列出開高低收
//   items：[{series,name,color,format,dash}]，format 省略時用 fmt
function lwTime(t){
  if(typeof t==='string')return t;
  if(t&&typeof t==='object')return `${t.year}-${String(t.month).padStart(2,'0')}-${String(t.day).padStart(2,'0')}`;
  const d=new Date(t*1000),p2=n=>String(n).padStart(2,'0'),hm=d.getUTCHours()||d.getUTCMinutes()?` ${p2(d.getUTCHours())}:${p2(d.getUTCMinutes())}`:'';
  return `${d.getUTCFullYear()}-${p2(d.getUTCMonth()+1)}-${p2(d.getUTCDate())} (${'日一二三四五六'[d.getUTCDay()]})${hm}`;
}
function lwTip(chart,host,items){
  const row=(k,v,c='',dot='',dash=false)=>`<div class="bar-tip-row"><span>${dot?`<i style="background:${dash?`repeating-linear-gradient(90deg,${dot} 0 3px,transparent 3px 5px)`:dot}"></i>`:''}${esc(k)}</span><b class="${c}">${v}</b></div>`;
  chart.subscribeCrosshairMove(param=>{
    if(!param.time||!param.point||param.point.x<0||param.point.y<0){hideTip();return;}
    let body='';
    for(const it of (typeof items==='function'?items():items)){
      const v=param.seriesData.get(it.series);if(!v)continue;
      if(v.open!==undefined){const f=it.format||(x=>fmt(x,x%1?1:0));body+=row('開',f(v.open))+row('高',f(v.high))+row('低',f(v.low))+row('收',f(v.close),v.close>=v.open?'up':'down');}
      else if(v.value!==undefined&&v.value!==null)body+=row(it.name,(it.format||fmt)(v.value),it.cls?it.cls(v.value):'',it.color,it.dash);
    }
    if(!body){hideTip();return;}
    // 圖在套用介面縮放 (CSS zoom) 的容器裡：param.point 是圖內座標，換成畫面座標
    const r=host.getBoundingClientRect(),z=host.offsetWidth?r.width/host.offsetWidth:1;
    const at={clientX:r.left+param.point.x*z,clientY:r.top+param.point.y*z};
    showTip(`<strong>${lwTime(param.time)}</strong>${body}`,at);tip.classList.add('bar-tip');moveTip(at);
  });
  host.addEventListener('mouseleave',hideTip);
}
function pfTimeChart(el,c,height){
  el.style.height=height+'px';
  const chart=LightweightCharts.createChart(el,{autoSize:true,layout:{background:{color:'transparent'},textColor:c.muted,fontFamily:getComputedStyle(document.body).fontFamily},
    grid:{vertLines:{visible:false},horzLines:{color:alpha(c.line,.6)}},rightPriceScale:{borderColor:c.line},
    timeScale:{borderColor:c.line,fixLeftEdge:true,fixRightEdge:true},crosshair:{mode:0},localization:{priceFormatter:v=>fmt(v,Math.abs(v)<100?2:0)}});
  chart.pfTime=true;pf.charts.push(chart);return chart;
}
// 時間軸連動：拖曳或縮放其中一張，其他時間圖跟著移動
function pfSync(){
  const timed=pf.charts.filter(ch=>ch.pfTime);
  for(const ch of timed){
    ch.timeScale().fitContent();
    ch.timeScale().subscribeVisibleTimeRangeChange(range=>{
      if(pf.syncing||!range)return;pf.syncing=true;
      for(const other of timed)if(other!==ch)try{other.timeScale().setVisibleRange(range);}catch(_){}
      pf.syncing=false;
    });
  }
}
function pfLegend(el,items){
  const box=document.createElement('div');box.className='legend';
  box.innerHTML=items.map(([color,label,dashed])=>`<span><i class="sw${dashed?' dash':''}" style="--c:${color}"></i>${esc(label)}</span>`).join('');
  el.after(box);
}
// 長條圖 (類別或分組)：細長條、資料端圓角、滑鼠移上顯示數值
function svgBars(el,items,{height=240,yTitle='',caption='',rotate=false,legend=null}={}){
  const draw=()=>{
    const width=Math.max(260,el.clientWidth||600),pad={l:58,r:10,t:caption?24:10,b:rotate?84:28};
    const values=items.map(it=>it.stack?it.stack.reduce((s,[v])=>s+v,0):it.value);
    let max=Math.max(0,...values),min=Math.min(0,...values);if(max===min)max=min+1;
    const plotW=width-pad.l-pad.r,plotH=height-pad.t-pad.b,y=v=>pad.t+(max-v)/(max-min)*plotH;
    const step=plotW/Math.max(1,items.length),bw=Math.max(1,step-2);
    const ticks=niceTicks(min,max,4);
    let svg=`<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="${esc(caption||yTitle)}">`;
    if(caption)svg+=`<text x="${pad.l+plotW/2}" y="14" text-anchor="middle" class="cap">${esc(caption)}</text>`;
    for(const t of ticks)svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${y(t)}" y2="${y(t)}" class="grid"/><text x="${pad.l-6}" y="${y(t)+4}" text-anchor="end" class="tick">${fmt(t,Math.abs(max-min)<10?1:0)}</text>`;
    svg+=`<line x1="${pad.l}" x2="${width-pad.r}" y1="${y(0)}" y2="${y(0)}" class="axis"/>`;
    if(yTitle)svg+=`<text transform="translate(12 ${pad.t+plotH/2}) rotate(-90)" text-anchor="middle" class="tick">${esc(yTitle)}</text>`;
    const every=Math.max(1,Math.ceil(items.length/(rotate?40:Math.floor(plotW/70))));
    items.forEach((it,i)=>{
      const x=pad.l+i*step+1;
      const segs=it.stack||[[it.value,it.color]];
      let base=0;
      svg+=`<g class="bar" data-i="${i}"><rect x="${pad.l+i*step}" y="${pad.t}" width="${step}" height="${plotH}" class="hit"/>`;
      segs.forEach(([v,color],j)=>{
        if(!v)return;
        const y0=y(base),y1=y(base+v),top=Math.min(y0,y1),h=Math.max(1,Math.abs(y1-y0));
        const last=j===segs.length-1||!segs.slice(j+1).some(s=>s[0]);
        svg+=last?`<path d="${roundedBar(x,top,bw,h,v>=0,Math.min(4,bw/2,h))}" fill="${color}"/>`:`<rect x="${x}" y="${top}" width="${bw}" height="${h}" fill="${color}"/>`;
        base+=v;
      });
      svg+='</g>';
      if(i%every===0){
        const lx=x+bw/2;
        svg+=rotate?`<text transform="translate(${lx} ${height-pad.b+10}) rotate(-40)" text-anchor="end" class="tick">${esc(it.label)}</text>`
          :`<text x="${lx}" y="${height-8}" text-anchor="middle" class="tick">${esc(it.label)}</text>`;
      }
    });
    svg+='</svg>';
    el.innerHTML=svg+(legend?`<div class="legend">${legend.map(([color,label])=>`<span><i class="sw" style="--c:${color}"></i>${esc(label)}</span>`).join('')}</div>`:'');
    el.querySelectorAll('g.bar').forEach(g=>{
      g.addEventListener('mouseenter',e=>showTip(items[+g.dataset.i].tip,e));g.addEventListener('mousemove',moveTip);g.addEventListener('mouseleave',hideTip);
    });
  };
  draw();
  const observer=new ResizeObserver(()=>{if(el.isConnected&&Math.abs((el._w||0)-el.clientWidth)>4){el._w=el.clientWidth;draw();}else if(!el.isConnected)observer.disconnect();});
  el._w=el.clientWidth;observer.observe(el);
  pf.charts.push({remove:()=>observer.disconnect()});
}
function roundedBar(x,y,w,h,up,r){
  // 圓角在資料端 (正值在上、負值在下)，基線端維持直角
  if(up)return `M${x},${y+h}V${y+r}Q${x},${y} ${x+r},${y}H${x+w-r}Q${x+w},${y} ${x+w},${y+r}V${y+h}Z`;
  return `M${x},${y}V${y+h-r}Q${x},${y+h} ${x+r},${y+h}H${x+w-r}Q${x+w},${y+h} ${x+w},${y+h-r}V${y}Z`;
}
function niceTicks(min,max,count){
  const span=max-min,raw=span/count,mag=10**Math.floor(Math.log10(raw)),step=[1,2,5,10].map(m=>m*mag).find(s=>s>=raw);
  const out=[];for(let t=Math.ceil(min/step)*step;t<=max+1e-9;t+=step)out.push(+t.toFixed(10));return out;
}
let tip=null;
function showTip(html,e){if(!tip){tip=document.createElement('div');document.body.append(tip);}tip.className='tip';tip.innerHTML=html;tip.hidden=false;moveTip(e);}
function moveTip(e){if(!tip)return;const x=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8),y=Math.max(8,e.clientY-tip.offsetHeight-10);tip.style.left=x+'px';tip.style.top=y+'px';}
function hideTip(){if(tip)tip.hidden=true;}

function wsShow(){
  wsEditor();wsRenderTabs();
  wsLoadStrategy(false);
  if(ws.editor)setTimeout(()=>ws.editor.resize(),0);
  wsPoll(true);
}

// ------------------------------------------------------------------ 模組介面 (window.GUI)
// 各功能模組 (gui/static/modules/*.js) 透過這裡取得共用工具、狀態與跨頁導覽，不直接改動這個檔案的內部變數
const registry={tabs:{},pages:{},perf:[],settings:null,results:[],theme:[],editorHooks:[]};
const pendingNav={};
function uiPref(key,fallback){const v=(prefs.ui||{})[key];return v===undefined?fallback:v;}
function setUiPref(key,value){savePrefs({ui:{[key]:value}});}
function lwChart(el,{height=null,time=true,options={}}={}){
  if(height)el.style.height=height+'px';
  const c={muted:cssColor('--muted'),line:cssColor('--line')};
  return LightweightCharts.createChart(el,{autoSize:true,layout:{background:{color:'transparent'},textColor:c.muted,fontFamily:getComputedStyle(document.body).fontFamily},
    grid:{vertLines:{visible:false},horzLines:{color:alpha(c.line,.6)}},rightPriceScale:{borderColor:c.line},
    timeScale:{borderColor:c.line,fixLeftEdge:true,fixRightEdge:true,timeVisible:time},crosshair:{mode:0},
    localization:{priceFormatter:v=>fmt(v,Math.abs(v)<100?2:0)},...options});
}
function colors(){return {ink:cssColor('--ink'),muted:cssColor('--muted'),line:cssColor('--line'),accent:cssColor('--accent'),up:cssColor('--up'),down:cssColor('--down'),warn:cssColor('--warn'),surface:cssColor('--surface'),soft:cssColor('--soft')};}
function go(target,payload){
  // target：'workspace:<分頁>'、'trades'、'research'
  const [pageName,tab]=String(target).split(':');
  pendingNav[pageName]={tab,payload};
  if(pageName==='workspace'&&tab)savePrefs({wsTab:tab});
  if(location.hash==='#'+pageName)route();else location.hash=pageName;
}
function takeNav(pageName){const v=pendingNav[pageName];delete pendingNav[pageName];return v;}
// 阻擋訊息：跳到需要輸入／修改的欄位 (展開所在的 <details>、捲到畫面中央、框出提示並把游標放進去)
// target：元素或 CSS 選擇器 (取第一個看得見的)；message 有給時一併顯示提示
function focusField(target,message){
  if(message)toast(message,true);
  const pick=()=>typeof target==='string'?([...document.querySelectorAll(target)].find(el=>el.offsetParent!==null)||document.querySelector(target)):target;
  let el=pick();if(!el)return false;
  for(let d=el.closest('details');d;d=d.parentElement?.closest('details'))d.open=true;
  if(el.tagName==='DETAILS')el.open=true;
  requestAnimationFrame(()=>{
    el=pick()||el;
    const box=el.closest('label,.field,fieldset,.rs-field,.rs-multi,details,.card')||el;
    const holder=box===el.closest('.card')?el:box;
    holder.scrollIntoView({block:'center',behavior:'smooth'});
    holder.classList.remove('field-flash');void holder.offsetWidth;holder.classList.add('field-flash');
    setTimeout(()=>holder.classList.remove('field-flash'),2200);
    const input=el.matches('input,select,textarea,button,[tabindex]')?el:el.querySelector('input:not([type=hidden]):not([tabindex="-1"]):not([disabled]),select:not([disabled]),textarea:not([disabled]),.ace_text-input');
    try{input?.focus({preventScroll:true});}catch(_){}
  });
  return true;
}
function csvDownload(filename,rows,columns){
  // rows：物件陣列；columns：[[key,標題],...]，省略時用第一列的鍵
  columns=columns||Object.keys(rows[0]||{}).map(k=>[k,k]);
  const cell=v=>{v=v===null||v===undefined?'':String(v);return /[",\n\r]/.test(v)?`"${v.replace(/"/g,'""')}"`:v;};
  const text='\ufeff'+[columns.map(c=>cell(c[1])).join(','),...rows.map(r=>columns.map(c=>cell(r[c[0]])).join(','))].join('\r\n');
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([text],{type:'text/csv'}));link.download=filename;
  document.body.append(link);link.click();setTimeout(()=>{URL.revokeObjectURL(link.href);link.remove();},1000);
}
window.GUI={
  api,toast,esc,num,fmt,signed,cls,cssColor,alpha,chips,svgBars,niceTicks,showTip,moveTip,hideTip,lwChart,colors,csvDownload,focusField,showDataRange,
  get prefs(){return prefs;},savePrefs,ui:uiPref,setUi:setUiPref,
  get page(){return page;},
  get account(){return account;},  // 頁首目前選的交易帳號
  get mode(){return ws.mode;},get results(){return ws.results;},get strategy(){return ws.strategy;},get progress(){return ws.progress;},
  get native(){return true;},  // 舊版 (Streamlit) 介面已移除，回測區一律是網站原生頁面
  // 結果 (快照、選取紀錄、短線／長線) 更新或主題切換時呼叫
  onResults(fn){registry.results.push(fn);},onTheme(fn){registry.theme.push(fn);},
  refreshResults(){ws.snapshot=undefined;wsPoll(true);},
  // 外觀 (配色) 變更後重畫圖表等依主題著色的元件
  refreshTheme(){applyTheme(prefs.theme);},
  // ② 右側分析分頁：show(payload) 在切到這個分頁時呼叫
  registerTab(key,label,handlers){registry.tabs[key]={label,...handlers};if(page==='workspace')wsRenderTabs();},
  // ① ③ 整頁：el 為頁面容器，show(payload) 在切到這頁時呼叫
  registerPage(name,handlers){registry.pages[name]=handlers;if(page===name)route();},
  // ② 績效圖表的額外圖表：render(el, ctx, controls) 回傳可選的 {remove()}
  registerPerfChart(key,label,help,render){registry.perf.push({key,label,help,render});if(pf.data)wsRenderPerf();},
  registerSettings(open){registry.settings=open;renderHeaderTools();},
  go,takeNav,
  // Ace 編輯器在介面縮放 (CSS zoom) 下的滑鼠座標修正
  aceZoomFix,
  // 策略編輯器：讀寫目前分頁草稿 (研究匯出、載入歷史版本)
  editor:{
    classes(){const out={};if(ws.strategy)for(const n of ws.strategy.order)out[n]=ws.sessions[n]?ws.sessions[n].getValue():ws.strategy.classes[n];return out;},
    saved(){return ws.strategy?{...ws.saved}:{};},
    // 用 doc.setValue 讓這次替換留在復原紀錄裡 (Ctrl+Z 可回到替換前)
    set(name,text){if(!ws.sessions[name])return false;ws.sessions[name].getDocument().setValue(text);wsRenderClasses();return true;},
    focus(name){if(ws.sessions[name]&&ws.editor){savePrefs({wsClass:name});ws.editor.setSession(ws.sessions[name]);wsRenderClasses();}},
    save:()=>wsSave(),reload:()=>wsLoadStrategy(true),dirty:()=>wsDirty(),
    run:(options)=>wsRun(!!options?.fresh,options),
    // Ace 編輯器與各類別的 EditSession；onLoad(fn(strategy, forced)) 在策略腳本載入 (含重新載入) 後呼叫
    get ace(){return ws.editor;},session:name=>ws.sessions[name],get current(){return prefs.wsClass;},
    onLoad(fn){registry.editorHooks.push(fn);if(ws.strategy)try{fn(ws.strategy,false);}catch(error){console.error(error);}},
  },
};
function notifyResults(){for(const fn of registry.results)try{fn(ws.results);}catch(error){console.error(error);}}
function notifyTheme(){for(const fn of registry.theme)try{fn(prefs.theme);}catch(error){console.error(error);}}
function renderHeaderTools(){
  const bt=BT_PAGES.includes(page);
  // 齒輪在頁首最右 (主題切換鈕旁)；外觀 (配色、縮放、密度…) 套用整個網站，每一頁都有
  $('btSettingsBtn').hidden=!registry.settings;
  // 頁首的策略工作區名稱：直接開 ① ③ 時 ② 尚未載入，另外讀一次
  if(bt&&!$('workspaceTag').textContent&&!renderHeaderTools.asked){
    renderHeaderTools.asked=true;
    api('/api/bt/settings').then(d=>{
      if($('workspaceTag').textContent||!d?.workspace_path)return;
      $('workspaceTag').textContent=String(d.workspace_path).split(/[\\/]/).pop();
      $('workspaceTag').title='策略工作區：'+d.workspace_path;
      $('workspaceTag').hidden=!BT_PAGES.includes(page);
    }).catch(()=>{renderHeaderTools.asked=false;});
  }
}
$('btSettingsBtn').onclick=()=>registry.settings&&registry.settings();

// ------------------------------------------------------------------ 啟動
async function init(){
  // 頂端列固定在畫面上方：把它的實際高度給其他會黏在頂端的元素 (var(--top-h)) 用，避免被蓋住
  {const top=document.querySelector('.content>.top');if(top)new ResizeObserver(()=>document.documentElement.style.setProperty('--top-h',top.offsetHeight+'px')).observe(top);}
  let boot;
  try{boot=await api('/api/bootstrap');}catch(error){$('connection').textContent='無法連線到網站';$('connection').classList.add('bad');return;}
  prefs={...prefs,...boot.prefs};accounts=boot.accounts||[];strategies=boot.strategies||[];
  account=accounts.includes(prefs.account)?prefs.account:(accounts[0]||'');
  if(prefs.collapsed)$('app').dataset.collapsed='';
  $('lineMode').checked=!!prefs.line;
  $('followLatest').checked=prefs.follow!==false;
  renderIndPicker();
  applyTheme(prefs.theme==='light'?'light':'dark');
  renderAccounts();
  connect();
  route();
  setInterval(()=>{if(page==='live')renderLive(false);},1000);
  loadPcr();  // P/C Ratio 一天只更新一次：網站開啟時讀取即可
}
init();
}
