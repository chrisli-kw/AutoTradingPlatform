'use strict';
// 回測設定 (頁首齒輪)：外觀、資料來源與快取。對應 Streamlit 版的「設定」對話框。
// 外觀 (UI 配色、按鈕與邊界風格、圓角、調色盤) 直接套用到整個網站；深色／淺色仍由網站的切換鈕決定。
(()=>{
const G=window.GUI;
if(!G)return;
const CACHE_KEY='gui-bt-appearance';

// ------------------------------------------------------------------ 色彩工具 (與回測平台 theme_options／palette.js 相同的算法)
const rgb=c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16));
const toHex=ch=>'#'+ch.map(c=>Math.round(c).toString(16).padStart(2,'0')).join('');
const mix=(a,b,f)=>toHex(rgb(a).map((c,i)=>c*(1-f)+rgb(b)[i]*f));
const lum=c=>rgb(c).reduce((s,ch,i)=>{const v=ch/255;return s+(v<=.04045?v/12.92:((v+.055)/1.055)**2.4)*[.2126,.7152,.0722][i];},0);
const ratio=(a,b)=>{const x=lum(a),y=lum(b);return (Math.max(x,y)+.05)/(Math.min(x,y)+.05);};
const clamp01=v=>Math.min(1,Math.max(0,v));
const isHex=v=>typeof v==='string'&&v.length===7&&v[0]==='#'&&[...v.slice(1)].every(ch=>'0123456789abcdefABCDEF'.includes(ch));
function colorToHSV(color){
  const [r,g,b]=rgb(color).map(c=>c/255);
  const max=Math.max(r,g,b),delta=max-Math.min(r,g,b);
  let sector=0;
  if(delta)sector=max===r?(g-b)/delta:max===g?(b-r)/delta+2:(r-g)/delta+4;
  return {h:(sector*60+360)%360,s:max?delta/max:0,v:max};
}
function hsvToColor({h,s,v}){
  const ch=o=>{const k=(o+h/60)%6;return 255*(v-v*s*Math.max(0,Math.min(k,4-k,1)));};
  return toHex([ch(5),ch(3),ch(1)]);
}
const clone=v=>JSON.parse(JSON.stringify(v));

// ------------------------------------------------------------------ 套用外觀
let theme=null;   // 伺服器資料：bases、geometry 與儲存的外觀
let saved=null;   // 已儲存的外觀 {color_scheme, ui_style, roundness, profile}
let state=null;   // 目前套用在網站上的外觀 (可能尚未儲存)

function palette(mode,scheme,overrides){
  const base=(theme.bases[scheme]||theme.bases.warm)[mode];
  const c={...base,...(overrides||{})};
  if(overrides&&Object.keys(overrides).length){
    c.soft=mix(c.surface,c.foreground,.07);
    c.grid=mix(c.surface,c.border,.42);
    c.tint=mix(c.surface,c.accent,.12);
    c.selected=mix(c.surface,c.accent,.25);
    c.on_accent=ratio('#000000',c.accent)>=ratio('#ffffff',c.accent)?'#000000':'#ffffff';
  }
  return c;
}
function geometry(style,roundness){
  const g=theme.geometry[style]||theme.geometry.floating;
  const level=Math.max(0,Math.min(100,Math.trunc(+roundness||0)));
  const corner=(base,max)=>{
    if(level===100)return max+'px';
    const v=level<=50?base*level/50:base+(48-base)*(level-50)/50;
    return +v.toPrecision(6)+'px';
  };
  return {radius:corner(parseFloat(g.radius),48),button:corner(parseFloat(g['button-radius']),999),
          shadow:String(g.shadow).split('var(--fg)').join('var(--ink)')};
}
function siteVars(c){
  return {'--bg':c.background,'--surface':c.surface,'--soft':c.soft,'--ink':c.foreground,'--muted':c.muted,
    '--line':mix(c.surface,c.border,.42),'--accent':c.accent,'--bt-border':c.border,'--bt-grid':c.grid,
    '--bt-on-accent':c.on_accent,'--bt-tint':c.tint,'--bt-selected':c.selected};
}
const block=(sel,vars)=>sel+'{'+Object.entries(vars).map(([k,v])=>k+':'+v).join(';')+'}';
// 介面縮放的 100% 基準 = 實際 103.5% (使用者指定)
const ZOOM_BASE=1.035;
function themeCss(s){
  const g=geometry(s.ui_style,s.roundness),p=s.profile||{};
  return block('html:root',siteVars(palette('oled',s.color_scheme,p.colors?.oled)))+
    block('html:root[data-theme=light]',siteVars(palette('light',s.color_scheme,p.colors?.light)))+
    block('html:root',{'--bt-radius':g.radius,'--bt-button-radius':g.button,'--bt-shadow':g.shadow,
      '--bt-zoom':(+p.scale||100)/100*ZOOM_BASE,'--bt-editor-font':(+p.editor_font||15)+'px'});
}
function styleEl(){
  let el=document.getElementById('btAppearanceVars');
  if(!el){el=document.createElement('style');el.id='btAppearanceVars';}
  document.head.append(el);  // 永遠在最後，蓋過 app.css 的預設值
  return el;
}
function paint(css,style,density,font){
  styleEl().textContent=css;
  const root=document.documentElement;
  root.dataset.btStyle=style;root.dataset.btDensity=density;
  const ed=document.getElementById('wsEditor')?.env?.editor;
  if(ed&&font){ed.setFontSize(font+'px');}
}
function apply(s){
  state=clone(s);
  const css=themeCss(s),density=s.profile?.density||'standard',font=+s.profile?.editor_font||15;
  paint(css,s.ui_style,density,font);
  try{localStorage.setItem(CACHE_KEY,JSON.stringify({css,style:s.ui_style,density,font}));}catch(_){}
  // 已畫好的圖表依新配色重畫 (節流，拖曳調色盤時不會每格都重畫)
  clearTimeout(apply.timer);apply.timer=setTimeout(()=>G.refreshTheme&&G.refreshTheme(),250);
}
// 先用上次的結果避免閃爍，再向伺服器讀取儲存的外觀
try{const c=JSON.parse(localStorage.getItem(CACHE_KEY)||'null');if(c&&c.css)paint(c.css,c.style,c.density,c.font);}catch(_){}
const designOf=t=>({color_scheme:t.color_scheme,ui_style:t.ui_style,roundness:t.roundness,profile:clone(t.profile)});
async function loadTheme(){
  try{
    theme=await G.api('/api/bt/settings/theme');
    saved=designOf(theme);
    apply(saved);
  }catch(error){console.error(error);}
}
const themeReady=loadTheme();

// ------------------------------------------------------------------ 對話框
const esc=G.esc;
const help=(text)=>`<span class="bts-help" tabindex="0" role="img" aria-label="說明：${esc(text)}" data-help="${esc(text)}">?</span>`;
const NUMBERS={
  history_limit:{min:1,max:100,step:1,dec:0},
  loss_threshold_pct:{min:.01,max:100,step:.1,dec:2},
  drawdown_threshold_pct:{max:-.01,step:1,dec:2},
  fee:{min:0,step:1,dec:2},tax_pct:{min:0,max:5,step:.001,dec:4},slippage:{min:0,step:1,dec:2},
};
const TEXTS=['workspace_path','snapshot_path','account_name','start_date','end_date','data_path'];
const FIELDS=[...TEXTS,...Object.keys(NUMBERS)];
function numberField(key,label,helpText){
  const n=NUMBERS[key];
  return `<label class="bts-field"><span>${esc(label)}${helpText?help(helpText):''}</span>
    <input type="number" data-k="${key}" step="${n.step}"${n.min!==undefined?` min="${n.min}"`:''}${n.max!==undefined?` max="${n.max}"`:''} inputmode="decimal" required></label>`;
}
const textField=(key,label,helpText,date=false)=>`<label class="bts-field"><span>${esc(label)}${helpText?help(helpText):''}</span>
  <input type="text" data-k="${key}" spellcheck="false" autocomplete="off"${date?' data-date':''}></label>`;
const range=(id,label,min,max,step,helpText)=>`<div class="bts-range" data-range="${id}">
  <span class="bts-label" id="${id}-label">${esc(label)}${helpText?help(helpText):''}</span>
  <div class="bts-range-row">
    <button type="button" class="btn small" data-step="-1" aria-label="減少${esc(label)}" title="減少${esc(label)}">−</button>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" aria-labelledby="${id}-label">
    <button type="button" class="btn small" data-step="1" aria-label="增加${esc(label)}" title="增加${esc(label)}">+</button>
    <input type="number" id="${id}-value" min="${min}" max="${max}" step="${step}" aria-label="手動輸入${esc(label)}">
  </div></div>`;

let dlg=null,data=null,form={},opener=null;
let mode='oled',field='accent',hsv={h:0,s:0,v:0},pointer;
const q=sel=>dlg.querySelector(sel);
const qa=sel=>[...dlg.querySelectorAll(sel)];

function build(){
  dlg=document.createElement('dialog');
  dlg.className='bts';dlg.setAttribute('aria-labelledby','btsTitle');
  dlg.innerHTML=`
  <div class="bts-head"><h2 id="btsTitle">設定</h2>
    <button type="button" class="icon-btn" data-close aria-label="關閉設定" title="關閉"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div>
  <div class="tabs" role="tablist" aria-label="設定分類">
    <button type="button" class="tab" role="tab" id="bts-tab-appearance" aria-controls="bts-appearance" data-tab="appearance">外觀</button>
    <button type="button" class="tab" role="tab" id="bts-tab-source" aria-controls="bts-source" data-tab="source">資料來源與快取</button>
  </div>
  <section class="bts-panel" role="tabpanel" id="bts-appearance" aria-labelledby="bts-tab-appearance" tabindex="0">
    <div class="bts-design">
      <label class="bts-field"><span>UI 配色</span><select id="btsScheme"></select></label>
      <label class="bts-field"><span>按鈕與邊界風格</span><select id="btsStyle"></select></label>
      ${range('btsRound','按鈕與邊界圓角程度',0,100,1,'0 為方形，100 為最大圓角。拖曳、點按或輸入數字後自動儲存。')}
    </div>
    <p class="bts-msg" id="btsDesignMsg" role="status" hidden></p>
    <div class="bts-palette">
      <section class="bts-box" aria-labelledby="btsPalTitle">
        <h3 id="btsPalTitle">UI 調色盤</h3>
        <div class="bts-modes" role="group" aria-label="編輯配色模式"><button type="button" class="chip" data-mode="light">淺色</button><button type="button" class="chip" data-mode="oled">OLED 深色</button></div>
        <div class="bts-swatches" id="btsSwatches"></div>
        <div class="bts-plane" id="btsPlane" role="slider" aria-label="飽和度與明度" tabindex="0"><span id="btsDot"></span></div>
        ${range('btsHue','色相',0,359,1)}
        <label class="bts-hex">HEX <input id="btsHex" maxlength="7" pattern="#[0-9a-fA-F]{6}" spellcheck="false" autocomplete="off"></label>
        <p class="bts-contrast" id="btsContrast" role="status" hidden></p>
      </section>
      <section class="bts-box" aria-labelledby="btsPrevTitle">
        <h3 id="btsPrevTitle">即時預覽</h3>
        <div class="bts-sample" id="btsSample">
          <div class="bts-sample-nav"><span class="bts-sample-tab">回測紀錄</span><span class="bts-sample-primary">執行回測</span></div>
          <div class="bts-sample-input">2025-01-01 ～ 2025-12-31</div>
          <svg class="bts-plot" viewBox="0 0 280 68" preserveAspectRatio="none" aria-hidden="true">
            <path d="M0 17H280M0 34H280M0 51H280M70 0V68M140 0V68M210 0V68" fill="none" stroke="var(--pv-border)" opacity=".4"/>
            <path d="M0 58L24 56 41 47 58 50 80 41 97 44 118 34 136 31 150 37 169 30 190 26 211 29 231 17 252 18 275 8" fill="none" stroke="currentColor" stroke-width="2"/>
          </svg>
          <table><thead><tr><th>年度</th><th>報酬率</th></tr></thead><tbody><tr><td>2025</td><td>+12.34%</td></tr></tbody></table>
        </div>
        <h3 class="bts-sub">顯示設定</h3>
        ${range('btsScale','介面縮放（%）',75,125,.1)}
        <label class="bts-field bts-inline"><span>表格密度</span><select id="btsDensity"><option value="compact">緊湊</option><option value="standard">標準</option><option value="comfortable">寬鬆</option></select></label>
        ${range('btsFont','編輯器字級（px）',11,24,1)}
        <pre class="bts-code" id="btsCode">strategy.run()</pre>
      </section>
    </div>
    <div class="bts-actions"><button type="button" class="btn" id="btsReset">還原目前配色</button>
      <span class="bts-unsaved" id="btsDesignDirty" hidden>外觀尚未儲存</span>
      <button type="button" class="btn primary" id="btsSaveDesign">儲存外觀</button></div>
  </section>
  <section class="bts-panel" role="tabpanel" id="bts-source" aria-labelledby="bts-tab-source" tabindex="0" hidden>
    <div class="bts-two">
      <button type="button" class="btn" id="btsReload">重新讀取快照</button>
      <button type="button" class="btn" id="btsRelease">釋放回測快取</button>
    </div>
    <p class="bts-msg" id="btsReleaseMsg" role="status" hidden></p>
    <form id="btsForm" novalidate>
      ${textField('workspace_path','策略工作區')}
      ${textField('snapshot_path','本地快照')}
      ${numberField('history_limit','保存回測次數','short／long 各自保留最多 N 次；按下方「儲存」記住設定，成功回測時按上限淘汰舊紀錄。')}
      <details data-x="risk"><summary>風險統計門檻</summary><div class="bts-body">
        ${numberField('loss_threshold_pct','虧損門檻（%，輸入正值）','依 exit_price / entry_price < 1 − 門檻 / 100 計算筆數，與工作區原公式一致。')}
        ${numberField('drawdown_threshold_pct','MDD 門檻（%，輸入負值）','依權益曲線回撤（佔初始資金 %）計算跌破門檻的區段數；回到高點才結束一個區段，未回復的末段也計入。舊紀錄沿用 Records.drawdown。')}
      </div></details>
      <details data-x="costs"><summary>交易成本</summary><div class="bts-body">
        <p class="bts-cap">回測期間與保留期起始日改在「滾動評估 → 保留期檢驗」設定。</p>
        <div class="bts-three">
          ${numberField('fee','單邊每口手續費')}
          ${numberField('tax_pct','交易稅率（%）','股價指數期貨法定稅率為 0.002%，按成交金額單邊計。')}
          ${numberField('slippage','單邊滑價（點）')}
        </div>
        <p class="bts-cap">每點金額使用 StrategyConfig.multipler；資金以 StrategyConfig.margin × 最大持倉口數計算（滿倉所需原始保證金），權益 MDD % 與回撤區段門檻都以它為分母。要改數字請直接編輯 StrategyConfig。</p>
        <p class="bts-cap">扣成本淨損益與權益 MDD 以每根 K 棒計價：持倉期間用 K 棒低點（空單用高點）計算浮動虧損。只影響之後的回測。</p>
      </div></details>
      <details data-x="engine"><summary>回測初始化設定</summary><div class="bts-body">
        ${textField('account_name','回測帳號')}
        ${textField('start_date','起始日期','YYYY-MM-DD；空白代表不限制。只截取短線資料 data_short；長線要指定期間，請直接修改策略編輯區長線開關旁的起訖日（不必重新初始化）。',true)}
        ${textField('end_date','結束日期','YYYY-MM-DD，或 today 代表執行當日。只截取短線資料 data_short。',true)}
        ${textField('data_path','回測資料目錄','空白沿用專案 DATA_PATH/train；相對路徑以專案根目錄為基準。')}
      </div></details>
      <p class="bts-cap">資料集與特徵變更需手動初始化。</p>
      <p class="bts-msg" id="btsFormMsg" role="alert" hidden></p>
      <div class="bts-foot"><span class="bts-unsaved" id="btsFormDirty" hidden>有未儲存的變更</span>
        <button type="submit" class="btn primary" id="btsSave">儲存</button></div>
    </form>
  </section>`;
  document.body.append(dlg);
  wire();
}

// ------------------------------------------------------------------ 分頁、開關
function showTab(name,focus=false){
  for(const t of qa('[role=tab]')){
    const on=t.dataset.tab===name;
    t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1;
    q('#'+t.getAttribute('aria-controls')).hidden=!on;
    if(on&&focus)t.focus();
  }
  G.setUi('btSettingsTab',name);
}
function message(el,text,kind){el.hidden=!text;el.textContent=text||'';el.className='bts-msg'+(kind?' '+kind:'');}
function close(){if(dlg?.open)dlg.close();}

// ------------------------------------------------------------------ 資料來源表單
function savedValues(){
  const e=data.engine||{};
  return {workspace_path:data.workspace_path,snapshot_path:data.snapshot_path,history_limit:data.history_limit,
    loss_threshold_pct:+data.loss_threshold_pct,drawdown_threshold_pct:+data.drawdown_threshold_pct,
    fee:+data.costs.fee,tax_pct:+data.costs.tax_pct,slippage:+data.costs.slippage,
    account_name:e.account_name||'',start_date:e.start_date||'',end_date:e.end_date||'',data_path:e.data_path||''};
}
function showNumber(key){const n=NUMBERS[key];q(`[data-k="${key}"]`).value=(+form[key]).toFixed(n.dec);}
function fillForm(){
  const base=savedValues(),draft=G.ui('btSettingsDraft',null)||{};
  form={};
  for(const k of FIELDS){
    const d=draft[k];
    form[k]=d!==undefined&&(k in NUMBERS?typeof d==='number'&&isFinite(d):typeof d==='string')?d:base[k];
  }
  for(const k of TEXTS)q(`[data-k="${k}"]`).value=form[k];
  for(const k of Object.keys(NUMBERS)){form[k]=clampNumber(k,form[k]);showNumber(k);}
  markDirty();
}
function clampNumber(key,value){
  const n=NUMBERS[key];
  if(n.min!==undefined)value=Math.max(n.min,value);
  if(n.max!==undefined)value=Math.min(n.max,value);
  return n.dec===0?Math.round(value):+value.toFixed(n.dec);
}
function markDirty(){
  const base=savedValues(),draft={};
  for(const k of FIELDS)if(form[k]!==base[k])draft[k]=form[k];
  const any=Object.keys(draft).length>0;
  q('#btsFormDirty').hidden=!any;
  const next=any?draft:null;
  if(JSON.stringify(next)!==JSON.stringify(G.ui('btSettingsDraft',null)))G.setUi('btSettingsDraft',next);
}
function onFormInput(e){
  const k=e.target.dataset.k;if(!k)return;
  if(k in NUMBERS){
    if(e.type!=='change')return;
    const v=e.target.value.trim()===''?NaN:+e.target.value;
    if(isFinite(v))form[k]=clampNumber(k,v);  // 空白或無效時沿用原值
    showNumber(k);
  }else form[k]=e.target.value;
  markDirty();
}
// 設定 API：失敗時 Error 帶 field (要修改的欄位)，GUI.api 只帶訊息所以這裡自己呼叫
async function post(path,body){
  const token=document.querySelector('meta[name="gui-token"]').content;
  const response=await fetch(path,{method:'POST',headers:{'X-GUI-Token':token,'Content-Type':'application/json'},body:JSON.stringify(body)});
  let data=null;try{data=await response.json();}catch(_){data=null;}
  if(!response.ok){const error=new Error(data?.detail||`${response.status} ${response.statusText}`);error.field=data?.field||null;throw error;}
  return data;
}
// 阻擋訊息：切到所在分頁、展開摺疊區並跳到欄位；沒有對應欄位時只顯示訊息
const PANEL_OF={roundness:'appearance'};
const TARGET_OF={roundness:'#btsRound-value'};
function blockAt(field,text,box='#btsFormMsg'){
  message(q(box),text,'error');
  const target=field&&q(TARGET_OF[field]||`[data-k="${field}"]`);
  if(!target)return;
  showTab(PANEL_OF[field]||'source');
  G.focusField(target,text);
}
const DATE=/^\d{4}-\d{2}-\d{2}$/;
function validDate(text){
  if(!DATE.test(text))return false;
  const d=new Date(text+'T00:00:00Z');
  return !isNaN(d)&&d.toISOString().slice(0,10)===text;
}
// 送出前先在瀏覽器檢查 (與後端相同的規則與訊息)，伺服器仍會再檢查一次
function precheck(){
  const fail=(field,text)=>({field,text:'設定未儲存，保留目前設定：'+text});
  const workspace=form.workspace_path.trim(),snapshot=form.snapshot_path.trim();
  if(!workspace||!snapshot)return fail(workspace?'snapshot_path':'workspace_path','策略工作區與本地快照路徑都不可空白');
  if(!form.account_name.trim())return fail('account_name','回測帳號不可空白');
  const start=form.start_date.trim(),end=form.end_date.trim();
  if(start&&start!=='today'&&!validDate(start))return fail('start_date',`起始日期格式錯誤：「${start}」，請輸入 YYYY-MM-DD；空白代表不限制`);
  if(end&&end!=='today'&&!validDate(end))return fail('end_date',`結束日期格式錯誤：「${end}」，請輸入 YYYY-MM-DD，或 today 代表執行當日`);
  const today=new Date(Date.now()-new Date().getTimezoneOffset()*60000).toISOString().slice(0,10);
  const day=v=>v==='today'?today:v;
  if(start&&end&&day(start)>day(end))return fail('start_date','起始日期不可晚於結束日期');
  return null;
}
async function submit(e){
  e.preventDefault();
  // 正在輸入的數字欄先提交
  const active=document.activeElement;
  if(active?.dataset?.k in NUMBERS)active.dispatchEvent(new Event('change',{bubbles:true}));
  message(q('#btsFormMsg'),'');
  const problem=precheck();
  if(problem){blockAt(problem.field,problem.text);return;}
  const button=q('#btsSave');button.disabled=true;
  const body={...form,appearance:G.prefs.theme==='light'?'light':'oled',
    engine:{account_name:form.account_name,start_date:form.start_date,end_date:form.end_date,data_path:form.data_path}};
  try{
    const result=await post('/api/bt/settings',body);
    G.setUi('btSettingsDraft',null);
    close();
    G.toast(result.notice);
    G.refreshResults();
    if(result.workspace_changed)G.editor.reload();
  }catch(error){
    blockAt(error.field,error.message);
  }finally{button.disabled=false;}
}
async function reloadSnapshot(){
  try{
    await G.api('/api/bt/settings/reload',{method:'POST'});
    close();G.refreshResults();G.toast('已重新讀取快照');
  }catch(error){G.toast(error.message,true);}
}
async function release(){
  const button=q('#btsRelease');button.disabled=true;
  try{
    const r=await G.api('/api/bt/settings/release',{method:'POST'});
    message(q('#btsReleaseMsg'),r.message,r.released?'ok':'warn');
  }catch(error){message(q('#btsReleaseMsg'),error.message,'error');}
  finally{button.disabled=false;}
}

// ------------------------------------------------------------------ 外觀
function sameDesign(a,b){return JSON.stringify([a.color_scheme,a.ui_style,a.profile])===JSON.stringify([b.color_scheme,b.ui_style,b.profile]);}
function effective(){return palette(mode,state.color_scheme,state.profile.colors[mode]);}
function paintPalette(){
  const c=effective(),g=geometry(state.ui_style,state.roundness);
  const sample=q('#btsSample');
  for(const [k,v] of Object.entries(c))sample.style.setProperty('--pv-'+k.replace('_','-'),v);
  sample.style.setProperty('--pv-radius',g.radius);sample.style.setProperty('--pv-button',g.button);
  sample.style.setProperty('--pv-pad',{compact:'.2em',standard:'.4em',comfortable:'.7em'}[state.profile.density]||'.4em');
  sample.style.zoom=state.profile.scale/100*ZOOM_BASE;
  for(const b of qa('[data-role]')){
    b.setAttribute('aria-pressed',b.dataset.role===field);
    b.querySelector('i').style.background=c[b.dataset.role];
  }
  for(const b of qa('[data-mode]'))b.setAttribute('aria-pressed',b.dataset.mode===mode);
  q('#btsPlane').style.setProperty('--hue',hsv.h);
  q('#btsDot').style.left=hsv.s*100+'%';q('#btsDot').style.top=(1-hsv.v)*100+'%';
  q('#btsPlane').setAttribute('aria-valuetext',`飽和度 ${Math.round(hsv.s*100)}%，明度 ${Math.round(hsv.v*100)}%`);
  const hex=q('#btsHex');if(document.activeElement!==hex)hex.value=c[field].toUpperCase();
  const weak=['foreground','muted'].some(r=>['background','surface'].some(bg=>ratio(c[r],c[bg])<4.5));
  const warn=q('#btsContrast');warn.hidden=!weak;warn.textContent=weak?'部分文字與背景對比偏低，建議調亮或調暗文字。':'';
  setRange('btsHue',Math.round(hsv.h)%360);setRange('btsScale',state.profile.scale);setRange('btsFont',state.profile.editor_font);
  setRange('btsRound',state.roundness);
  q('#btsDensity').value=state.profile.density;
  q('#btsScheme').value=state.color_scheme;q('#btsStyle').value=state.ui_style;
  q('#btsCode').style.fontSize=state.profile.editor_font+'px';
  q('#btsDesignDirty').hidden=sameDesign(state,saved);
}
function setRange(id,value){
  q('#'+id).value=value;
  const entry=q('#'+id+'-value');if(document.activeElement!==entry)entry.value=q('#'+id).value;
  const box=q('#'+id).closest('.bts-range');
  box.querySelector('[data-step="-1"]').disabled=+q('#'+id).value<=+q('#'+id).min;
  box.querySelector('[data-step="1"]').disabled=+q('#'+id).value>=+q('#'+id).max;
}
function resetPicker(){hsv=colorToHSV(effective()[field]);q('#btsHex').value=effective()[field].toUpperCase();paintPalette();}
function previewColor(){state.profile.colors[mode][field]=hsvToColor(hsv);paintPalette();}
// 調色盤的變更立即套用到網站 (本次工作階段)；「儲存外觀」才寫入偏好
function commit(){apply(state);paintPalette();}
let roundTimer=0;
async function saveRoundness(){
  const value=state.roundness;
  message(q('#btsDesignMsg'),'');
  try{
    await post('/api/bt/settings/roundness',{roundness:value});
    saved.roundness=value;
  }catch(error){blockAt(error.field,error.message,'#btsDesignMsg');}
}
async function saveDesign(){
  const button=q('#btsSaveDesign');button.disabled=true;
  try{
    const r=await G.api('/api/bt/settings/appearance',{method:'POST',body:designOf(state)});
    saved=designOf(r);state=designOf(r);apply(state);
    message(q('#btsDesignMsg'),'外觀已儲存','ok');
  }catch(error){message(q('#btsDesignMsg'),error.message,'error');}
  finally{button.disabled=false;paintPalette();}
}
function wireRange(id,onPreview,onCommit){
  const input=q('#'+id),entry=q('#'+id+'-value');
  input.addEventListener('input',()=>onPreview(+input.value));
  input.addEventListener('change',()=>onCommit());
  // −／+：點一下調一格；按住 0.35 秒後每 70ms 連續調整，放開時只提交一次 (同舊版圓角按鈕)
  for(const b of input.parentElement.querySelectorAll('[data-step]')){
    let timer=0,start=null;
    const step=()=>{const before=input.value;input.stepUp(+b.dataset.step);if(input.value===before)return false;onPreview(+input.value);return true;};
    const finish=()=>{
      clearTimeout(timer);timer=0;
      if(start===null)return;
      const changed=input.value!==start;start=null;
      if(changed)onCommit();
    };
    const repeat=()=>{if(step()&&!b.disabled)timer=setTimeout(repeat,70);else finish();};
    b.addEventListener('pointerdown',e=>{
      if(e.button!==0||b.disabled)return;
      e.preventDefault();finish();start=input.value;
      if(!step()){start=null;return;}
      timer=setTimeout(repeat,350);
    });
    for(const type of ['pointerup','pointerleave','pointercancel','blur'])b.addEventListener(type,finish);
    b.addEventListener('keydown',e=>{if(e.key==='Escape')finish();});
    // 鍵盤 (Enter／空白鍵) 觸發的 click：detail 為 0
    b.addEventListener('click',e=>{if(e.detail===0&&step())onCommit();});
  }
  const fromEntry=()=>{
    const before=input.value;
    if(entry.value.trim()!==''&&isFinite(+entry.value))input.value=entry.value;  // range 會自動夾在範圍內並對齊 step
    entry.value=input.value;
    if(input.value===before)return;
    onPreview(+input.value);onCommit();
  };
  entry.addEventListener('change',fromEntry);
  entry.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();fromEntry();}});
}

// 設定視窗可拖曳標題移動、拖曳右下角調整大小 (同舊版設定視窗)；Esc 取消拖曳中的移動
function wireMove(){
  const head=q('.bts-head');let drag=null;
  const fit=()=>{
    if(!dlg.style.left)return;
    const r=dlg.getBoundingClientRect();
    dlg.style.left=Math.max(12,Math.min(r.left,innerWidth-r.width-12))+'px';
    dlg.style.top=Math.max(12,Math.min(r.top,innerHeight-Math.min(r.height,innerHeight-24)-12))+'px';
  };
  head.addEventListener('pointerdown',e=>{
    if(e.button!==0||e.target.closest('button,input,select,a'))return;
    const r=dlg.getBoundingClientRect();
    drag={x:e.clientX,y:e.clientY,left:r.left,top:r.top,width:r.width,height:r.height,id:e.pointerId};
    head.setPointerCapture(e.pointerId);e.preventDefault();
  });
  head.addEventListener('pointermove',e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const left=Math.max(12,Math.min(innerWidth-12-drag.width,drag.left+e.clientX-drag.x));
    const top=Math.max(12,Math.min(innerHeight-12-Math.min(drag.height,innerHeight-24),drag.top+e.clientY-drag.y));
    Object.assign(dlg.style,{margin:'0',left:left+'px',top:top+'px'});
  });
  const end=()=>{drag=null;};
  for(const type of ['pointerup','pointercancel','lostpointercapture'])head.addEventListener(type,end);
  dlg.addEventListener('keydown',e=>{
    if(e.key!=='Escape'||!drag)return;
    e.preventDefault();e.stopPropagation();
    Object.assign(dlg.style,{left:drag.left+'px',top:drag.top+'px'});end();
  },true);
  dlg.addEventListener('cancel',e=>{if(drag)e.preventDefault();});
  addEventListener('resize',fit);
}

function wire(){
  wireMove();
  dlg.addEventListener('click',e=>{
    if(e.target===dlg){  // 點對話框外 (backdrop) 關閉
      const r=dlg.getBoundingClientRect();
      if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)close();
    }
    if(e.target.closest('[data-close]'))close();
  });
  dlg.addEventListener('close',()=>{G.hideTip?.();if(opener&&document.contains(opener))opener.focus();});
  const tabs=qa('[role=tab]');
  for(const t of tabs){
    t.addEventListener('click',()=>showTab(t.dataset.tab));
    t.addEventListener('keydown',e=>{
      const i=tabs.indexOf(t),n={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:tabs.length-1}[e.key];
      if(n===undefined)return;
      e.preventDefault();showTab(tabs[(n+tabs.length)%tabs.length].dataset.tab,true);
    });
  }
  for(const d of qa('details[data-x]'))d.addEventListener('toggle',()=>{
    G.setUi('btSettingsOpen',{...G.ui('btSettingsOpen',{}),[d.dataset.x]:d.open});
  });
  const f=q('#btsForm');
  f.addEventListener('input',onFormInput);f.addEventListener('change',onFormInput);f.addEventListener('submit',submit);
  f.addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.dataset?.k in NUMBERS){e.preventDefault();e.target.dispatchEvent(new Event('change',{bubbles:true}));}});
  q('#btsReload').onclick=reloadSnapshot;
  q('#btsRelease').onclick=release;

  // 外觀：配色、風格、圓角
  q('#btsScheme').onchange=e=>{state.color_scheme=e.target.value;resetPicker();commit();};
  q('#btsStyle').onchange=e=>{state.ui_style=e.target.value;commit();};
  wireRange('btsRound',v=>{state.roundness=Math.round(v);paintPalette();},()=>{
    apply(state);clearTimeout(roundTimer);roundTimer=setTimeout(saveRoundness,150);
  });
  // 調色盤
  for(const b of qa('[data-mode]'))b.onclick=()=>{mode=b.dataset.mode;G.setUi('btPaletteMode',mode);resetPicker();};
  const plane=q('#btsPlane');
  const fromPointer=e=>{const r=plane.getBoundingClientRect();hsv.s=clamp01((e.clientX-r.left)/r.width);hsv.v=clamp01(1-(e.clientY-r.top)/r.height);previewColor();};
  plane.addEventListener('pointerdown',e=>{if(e.button!==0||pointer!==undefined)return;pointer=e.pointerId;plane.setPointerCapture(pointer);fromPointer(e);});
  plane.addEventListener('pointermove',e=>{if(e.pointerId===pointer)fromPointer(e);});
  for(const type of ['pointerup','pointercancel','lostpointercapture'])plane.addEventListener(type,e=>{
    if(e.pointerId!==pointer)return;pointer=undefined;commit();
  });
  plane.addEventListener('keydown',e=>{
    const axis={ArrowLeft:['s',-.02],ArrowRight:['s',.02],ArrowDown:['v',-.02],ArrowUp:['v',.02]}[e.key];
    if(!axis)return;e.preventDefault();hsv[axis[0]]=clamp01(hsv[axis[0]]+axis[1]);previewColor();
  });
  plane.addEventListener('keyup',e=>{if(e.key.startsWith('Arrow'))commit();});
  wireRange('btsHue',v=>{hsv.h=v;if(hsv.s===0||hsv.v===0){hsv.s=.65;hsv.v=.8;}previewColor();},commit);
  const hex=q('#btsHex');
  hex.addEventListener('input',()=>{
    if(!isHex(hex.value))return;
    state.profile.colors[mode][field]=hex.value.toLowerCase();hsv=colorToHSV(hex.value);paintPalette();
  });
  hex.addEventListener('change',()=>{if(isHex(hex.value))commit();else resetPicker();});
  hex.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();hex.blur();}});
  wireRange('btsScale',v=>{state.profile.scale=v;paintPalette();},commit);
  wireRange('btsFont',v=>{state.profile.editor_font=Math.round(v);paintPalette();},commit);
  q('#btsDensity').onchange=e=>{state.profile.density=e.target.value;commit();};
  q('#btsReset').onclick=()=>{state.profile.colors[mode]={};resetPicker();commit();};
  q('#btsSaveDesign').onclick=saveDesign;
}

function fillAppearance(){
  q('#btsScheme').innerHTML=Object.entries(data.schemes).map(([k,v])=>`<option value="${esc(k)}">${esc(v)}</option>`).join('');
  q('#btsStyle').innerHTML=Object.entries(data.styles).map(([k,v])=>`<option value="${esc(k)}">${esc(v)}</option>`).join('');
  const box=q('#btsSwatches');
  if(!box.children.length)box.innerHTML=Object.entries(data.roles).map(([k,v])=>
    `<button type="button" class="bts-swatch" data-role="${esc(k)}"${k==='border'?' title="調整目前配色模式的卡片、表格與控制項邊框。"':''}>${esc(v)}<i></i></button>`).join('');
  for(const b of qa('[data-role]'))b.onclick=()=>{field=b.dataset.role;G.setUi('btPaletteField',field);resetPicker();};
  mode=G.ui('btPaletteMode',null);
  if(mode!=='light'&&mode!=='oled')mode=G.prefs.theme==='light'?'light':'oled';
  field=G.ui('btPaletteField','accent');
  if(!(field in data.roles))field='accent';
  resetPicker();
}

async function open(){
  const active=document.activeElement;
  opener=active&&active!==document.body?active:document.getElementById('btSettingsBtn');
  if(!dlg)build();
  await themeReady;
  try{data=await G.api('/api/bt/settings');}
  catch(error){G.toast('無法讀取設定：'+error.message,true);return;}
  theme={...theme,bases:data.bases,geometry:data.geometry};
  saved=designOf(data);
  if(!state)state=clone(saved);
  state.roundness=saved.roundness;
  message(q('#btsDesignMsg'),'');message(q('#btsReleaseMsg'),'');message(q('#btsFormMsg'),'');
  fillForm();fillAppearance();
  const openX=G.ui('btSettingsOpen',{});
  for(const d of qa('details[data-x]'))d.open=!!openX[d.dataset.x];
  const tab=G.ui('btSettingsTab','appearance');
  if(!dlg.open){
    for(const k of ['left','top','margin','width','height'])dlg.style.removeProperty(k);  // 每次開啟都回到置中的預設大小
    dlg.showModal();
  }
  showTab(tab==='source'?'source':'appearance',true);
}
G.registerSettings(open);
})();
