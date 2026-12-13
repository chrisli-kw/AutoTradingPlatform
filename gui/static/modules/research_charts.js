'use strict';
// ① 資料研究 & 分析：結果圖表 (SVG，滑鼠提示；時間走勢用 Lightweight Charts)
{
const G=window.GUI;
const RS=window.RS=window.RS||{};
const SERIES=['#4c9aff','#f0b44c','#a855f7','#22b8cf','#e0679f','#e09b53','#7c8cff','#5fbf6a'];
const seriesColor=(i,c)=>i===0?c.accent:SERIES[i%SERIES.length];
const f6=v=>v===null||v===undefined||!isFinite(v)?'—':(+v).toLocaleString('en-US',{maximumFractionDigits:6});
const short=v=>{if(v===null||!isFinite(v))return '—';const a=Math.abs(v);return a!==0&&(a<1e-3||a>=1e7)?(+v).toExponential(2):(+v).toLocaleString('en-US',{maximumFractionDigits:a<1?4:a<100?2:0});};
RS.f6=f6;RS.short=short;RS.seriesColor=seriesColor;

function linear(d0,d1,r0,r1){if(d0===d1){d0-=1;d1+=1;}const k=(r1-r0)/(d1-d0);const s=v=>r0+(v-d0)*k;s.inv=p=>d0+(p-r0)/k;return s;}
function extent(values,pad=0){let lo=Infinity,hi=-Infinity;for(const v of values)if(v!==null&&isFinite(v)){if(v<lo)lo=v;if(v>hi)hi=v;}
  if(lo===Infinity)return [0,1];if(lo===hi){lo-=Math.abs(lo)*.1||1;hi+=Math.abs(hi)*.1||1;}const p=(hi-lo)*pad;return [lo-p,hi+p];}
function ticks(lo,hi,n){try{return G.niceTicks(lo,hi,n);}catch(_){return [lo,hi];}}
const esc=G.esc;

// 共用外框：座標軸、格線、標題；body(ctx) 回傳 svg 片段，hover(ctx, svg) 綁定提示
function plot(el,opts,body,hover){
  const draw=()=>{
    const c=G.colors(),W=Math.max(260,el.clientWidth||600),H=opts.height||300;
    const pad={l:66,r:16,t:12,b:(opts.xTitle?40:22)+(opts.rotate?60:0)};
    const pw=W-pad.l-pad.r,ph=H-pad.t-pad.b;
    const [y0,y1]=opts.y||[0,1];const y=linear(y0,y1,pad.t+ph,pad.t);
    let x=null;if(opts.x)x=linear(opts.x[0],opts.x[1],pad.l,pad.l+pw);
    const ctx={c,W,H,pad,pw,ph,x,y};
    let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="${esc(opts.label||'')}">`;
    if(!opts.noYTicks)for(const t of ticks(y0,y1,5))svg+=`<line x1="${pad.l}" x2="${W-pad.r}" y1="${y(t)}" y2="${y(t)}" class="grid"/><text x="${pad.l-6}" y="${y(t)+4}" text-anchor="end" class="tick">${short(t)}</text>`;
    if(x&&!opts.noXTicks)for(const t of ticks(opts.x[0],opts.x[1],Math.max(2,Math.floor(pw/90))))if(t>=opts.x[0]&&t<=opts.x[1])svg+=`<text x="${x(t)}" y="${pad.t+ph+15}" text-anchor="middle" class="tick">${short(t)}</text>`;
    svg+=`<line x1="${pad.l}" x2="${W-pad.r}" y1="${pad.t+ph}" y2="${pad.t+ph}" class="axis"/>`;
    if(opts.yTitle)svg+=`<text transform="translate(13 ${pad.t+ph/2}) rotate(-90)" text-anchor="middle" class="tick">${esc(opts.yTitle)}</text>`;
    if(opts.xTitle)svg+=`<text x="${pad.l+pw/2}" y="${H-6}" text-anchor="middle" class="tick">${esc(opts.xTitle)}</text>`;
    svg+=body(ctx)+`<rect class="hover-zone" x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent"/><g class="guide"></g></svg>`;
    el.innerHTML=svg;
    // 圖例點一下顯示／隱藏該組資料 (圖中標 data-s 的元素；記住選擇)
    if(opts.legend)el.append(G.legendSvg(el,opts.legend.map(([color,label,dash])=>({name:label,color,dash})),legendStore(opts.label)));
    if(hover)hover(ctx,el.querySelector('svg'));
  };
  draw();RS.observe(el,draw);
}
RS.observe=(el,draw)=>{
  el._w=el.clientWidth;
  const ob=new ResizeObserver(()=>{if(!el.isConnected){ob.disconnect();return;}if(Math.abs((el._w||0)-el.clientWidth)>4){el._w=el.clientWidth;draw();}});
  ob.observe(el);
};
const legendStore=label=>'research.legend.'+(label||'');
const hid=(label,name)=>G.legendHidden(legendStore(label),name);
function svgPoint(svg,e){const r=svg.getBoundingClientRect(),vb=svg.viewBox.baseVal;return {x:(e.clientX-r.left)*vb.width/r.width,y:(e.clientY-r.top)*vb.height/r.height};}
function guide(svg,ctx,px){const g=svg.querySelector('g.guide');g.innerHTML=px===null?'':`<line x1="${px}" x2="${px}" y1="${ctx.pad.t}" y2="${ctx.pad.t+ctx.ph}" stroke="${ctx.c.muted}" stroke-dasharray="3 3"/>`;}
function nearest(xs,v){let lo=0,hi=xs.length-1;if(hi<0)return -1;while(hi-lo>1){const m=(lo+hi)>>1;if(xs[m]<v)lo=m;else hi=m;}return Math.abs(xs[lo]-v)<=Math.abs(xs[hi]-v)?lo:hi;}
function path(xs,ys,x,y,step){let d='',pen=false,prev=null;
  for(let i=0;i<xs.length;i++){const a=xs[i],b=ys[i];if(a===null||b===null||!isFinite(a)||!isFinite(b)){pen=false;continue;}
    const px=x(a).toFixed(1),py=y(b).toFixed(1);
    if(!pen){d+=`M${px},${py}`;pen=true;}else if(step){d+=`H${px}V${py}`;}else d+=`L${px},${py}`;prev=py;}
  return d;}

// 數值 X 的折線 (KDE、ECDF、密度比較)
RS.lines=(el,fig,{height=300}={})=>{
  if(fig.x_type==='category')return RS.catLines(el,fig,{height});
  const series=fig.series||[];if(!series.length){el.innerHTML='<p class="phase">沒有可繪製的資料。</p>';return;}
  const xs=extent(series.flatMap(s=>s.x),.02),ys=extent([0,...series.flatMap(s=>s.y)],.05);
  const c0=G.colors();
  plot(el,{height,x:xs,y:ys,xTitle:fig.x_title,yTitle:fig.y_title,label:fig.title,legend:series.length>1?series.map((s,i)=>[seriesColor(i,c0),s.name]):null},ctx=>{
    let out='';series.forEach((s,i)=>{const col=seriesColor(i,ctx.c);out+=`<g data-s="${esc(s.name)}">`;
      if(s.only_markers)out+=s.x.map((a,j)=>`<circle cx="${ctx.x(a)}" cy="${ctx.y(s.y[j])}" r="5" fill="${col}"/>`).join('');
      else out+=`<path d="${path(s.x,s.y,ctx.x,ctx.y,s.step)}" fill="none" stroke="${col}" stroke-width="1.8"/>`;out+='</g>';});
    return out;
  },(ctx,svg)=>{
    svg.addEventListener('mousemove',e=>{const p=svgPoint(svg,e);if(p.x<ctx.pad.l||p.x>ctx.W-ctx.pad.r){guide(svg,ctx,null);G.hideTip();return;}
      const v=ctx.x.inv(p.x);let html=`${esc(fig.x_title||'X')} ${f6(v)}`;
      series.forEach((s,i)=>{if(series.length>1&&hid(fig.title,s.name))return;const j=nearest(s.x,v);if(j<0)return;
        let yv=s.y[j];if(s.step){let k=0;while(k<s.x.length&&s.x[k]<=v)k++;yv=k?s.y[k-1]:0;}
        html+=`<br><i class="sw" style="--c:${seriesColor(i,ctx.c)}"></i>${esc(s.name)}：${f6(yv)}${s.step?'%':''}`;});
      guide(svg,ctx,p.x);G.showTip(html,e);});
    svg.addEventListener('mouseleave',()=>{guide(svg,ctx,null);G.hideTip();});
  });
};
// 類別 X 的折線＋點 (時間穩定性)
RS.catLines=(el,fig,{height=320}={})=>{
  const cats=fig.categories||[],series=fig.series||[];
  const ys=extent(series.flatMap(s=>s.y),.06);const c0=G.colors();
  plot(el,{height,y:ys,yTitle:fig.y_title,rotate:cats.length>8,label:fig.title,legend:series.map((s,i)=>[seriesColor(i,c0),s.name])},ctx=>{
    const step=ctx.pw/Math.max(1,cats.length),cx=i=>ctx.pad.l+step*(i+.5);ctx.cx=cx;ctx.step=step;
    let out='';const every=Math.max(1,Math.ceil(cats.length/Math.max(1,Math.floor(ctx.pw/(cats.length>8?18:70)))));
    cats.forEach((lab,i)=>{if(i%every)return;out+=cats.length>8?`<text transform="translate(${cx(i)} ${ctx.pad.t+ctx.ph+12}) rotate(-45)" text-anchor="end" class="tick">${esc(lab)}</text>`:`<text x="${cx(i)}" y="${ctx.pad.t+ctx.ph+15}" text-anchor="middle" class="tick">${esc(lab)}</text>`;});
    series.forEach((s,k)=>{const col=seriesColor(k,ctx.c);out+=`<g data-s="${esc(s.name)}"><path d="${path(cats.map((_,i)=>cx(i)),s.y,v=>v,ctx.y)}" fill="none" stroke="${col}" stroke-width="1.6"/>`;
      out+=s.y.map((v,i)=>v===null?'':`<circle cx="${cx(i)}" cy="${ctx.y(v)}" r="3" fill="${col}"/>`).join('')+'</g>';});
    return out;
  },(ctx,svg)=>{
    svg.addEventListener('mousemove',e=>{const p=svgPoint(svg,e);const i=Math.floor((p.x-ctx.pad.l)/ctx.step);if(i<0||i>=cats.length){guide(svg,ctx,null);G.hideTip();return;}
      guide(svg,ctx,ctx.cx(i));G.showTip(`<b>${esc(cats[i])}</b>`+series.map((s,k)=>hid(fig.title,s.name)?'':`<br><i class="sw" style="--c:${seriesColor(k,ctx.c)}"></i>${esc(s.name)}：${f6(s.y[i])}`).join(''),e);});
    svg.addEventListener('mouseleave',()=>{guide(svg,ctx,null);G.hideTip();});
  });
};
// 直方圖＋KDE
RS.histKde=(el,fig,{height=330}={})=>{
  const bars=fig.bars||[],line=fig.line;
  const xs=extent([...bars.flatMap(b=>[b[0],b[1]]),...(line?line.x:[])],.01),ys=extent([0,...bars.map(b=>b[2]),...(line?line.y:[])],.05);
  const c0=G.colors();
  plot(el,{height,x:xs,y:[0,ys[1]],xTitle:fig.x_title,yTitle:fig.y_title,label:'直方圖＋KDE',legend:[[G.alpha(c0.accent,.45),'直方圖密度'],...(line?[[c0.accent,'KDE']]:[])]},ctx=>{
    let out='';bars.forEach(([a,b,h],i)=>{const w=Math.max(1,(ctx.x(b)-ctx.x(a))*.94),x0=ctx.x(a)+(ctx.x(b)-ctx.x(a))*.03;
      out+=`<rect class="hb" data-s="直方圖密度" data-i="${i}" x="${x0}" y="${ctx.y(h)}" width="${w}" height="${Math.max(0,ctx.y(0)-ctx.y(h))}" fill="${G.alpha(ctx.c.accent,.35)}"/>`;});
    if(line)out+=`<path data-s="KDE" d="${path(line.x,line.y,ctx.x,ctx.y)}" fill="none" stroke="${ctx.c.accent}" stroke-width="2"/>`;
    return out;
  },(ctx,svg)=>{
    svg.addEventListener('mousemove',e=>{const p=svgPoint(svg,e),v=ctx.x.inv(p.x);
      const bin=bars.find(b=>v>=b[0]&&v<=b[1]);let html=`${esc(fig.x_title)} ${f6(v)}`;
      if(bin&&!hid('直方圖＋KDE','直方圖密度'))html+=`<br>直方圖 ${f6(bin[0])} ～ ${f6(bin[1])}：密度 ${f6(bin[2])}`;
      if(line&&!hid('直方圖＋KDE','KDE')){const j=nearest(line.x,v);if(j>=0)html+=`<br>KDE：${f6(line.y[j])}`;}
      guide(svg,ctx,p.x);G.showTip(html,e);});
    svg.addEventListener('mouseleave',()=>{guide(svg,ctx,null);G.hideTip();});
  });
};
// 箱型圖 (水平)
RS.box=(el,fig,{height=230}={})=>{
  const vals=[fig.lower,fig.upper,fig.q1,fig.q3,...(fig.dots||[])];const xs=extent(vals,.04);
  plot(el,{height,x:xs,y:[0,1],xTitle:fig.x_title,label:'箱型圖',noYTicks:true},ctx=>{
    const c=ctx.c,mid=ctx.pad.t+ctx.ph/2,h=Math.min(70,ctx.ph*.5),X=ctx.x;
    let out=`<g class="boxg"><line x1="${X(fig.lower)}" x2="${X(fig.q1)}" y1="${mid}" y2="${mid}" stroke="${c.accent}" stroke-width="1.5"/><line x1="${X(fig.q3)}" x2="${X(fig.upper)}" y1="${mid}" y2="${mid}" stroke="${c.accent}" stroke-width="1.5"/>`
      +`<line x1="${X(fig.lower)}" x2="${X(fig.lower)}" y1="${mid-h/4}" y2="${mid+h/4}" stroke="${c.accent}" stroke-width="1.5"/><line x1="${X(fig.upper)}" x2="${X(fig.upper)}" y1="${mid-h/4}" y2="${mid+h/4}" stroke="${c.accent}" stroke-width="1.5"/>`
      +`<rect x="${X(fig.q1)}" y="${mid-h/2}" width="${Math.max(1,X(fig.q3)-X(fig.q1))}" height="${h}" fill="${G.alpha(c.accent,.25)}" stroke="${c.accent}" stroke-width="1.5" rx="2"/>`
      +`<line x1="${X(fig.median)}" x2="${X(fig.median)}" y1="${mid-h/2}" y2="${mid+h/2}" stroke="${c.accent}" stroke-width="2.4"/></g>`;
    out+=(fig.dots||[]).map(v=>`<circle class="dot" data-v="${v}" cx="${X(v)}" cy="${mid}" r="2.6" fill="${c.accent}" fill-opacity=".7"/>`).join('');
    out+=`<text x="${ctx.pad.l-6}" y="${mid+4}" text-anchor="end" class="tick">${esc(fig.label)}</text>`;
    return out;
  },(ctx,svg)=>{
    const tip=`<b>${esc(fig.label)}</b><br>上鬚 ${f6(fig.upper)}<br>Q3 ${f6(fig.q3)}<br>中位數 ${f6(fig.median)}<br>Q1 ${f6(fig.q1)}<br>下鬚 ${f6(fig.lower)}`;
    svg.addEventListener('mousemove',e=>{const t=e.target;if(t.classList?.contains('dot'))G.showTip(`離群值 ${f6(+t.dataset.v)}`,e);else G.showTip(tip,e);});
    svg.addEventListener('mouseleave',G.hideTip);
  });
};
// 分組長條 (分位數 vs 報酬、樣本外、組合條件)
RS.grouped=(el,fig,{height=360,suffix=''}={})=>{
  const cats=fig.categories||[],series=fig.series||[];const all=series.flatMap(s=>s.values);
  const ys=extent([0,...all],.08);const c0=G.colors();const rotate=cats.some(s=>String(s).length>10)&&cats.length>3;
  plot(el,{height,y:ys,yTitle:fig.y_title,xTitle:fig.x_title,rotate,label:fig.title,legend:series.length>1||fig.legendAlways?series.map((s,i)=>[seriesColor(i,c0),s.name]):null},ctx=>{
    const step=ctx.pw/Math.max(1,cats.length),gw=step*.8,bw=gw/Math.max(1,series.length);ctx.step=step;
    let out=`<line x1="${ctx.pad.l}" x2="${ctx.W-ctx.pad.r}" y1="${ctx.y(0)}" y2="${ctx.y(0)}" class="axis"/>`;
    cats.forEach((lab,i)=>{const gx=ctx.pad.l+i*step+(step-gw)/2;
      out+=`<g class="bar" data-i="${i}"><rect x="${ctx.pad.l+i*step}" y="${ctx.pad.t}" width="${step}" height="${ctx.ph}" class="hit"/>`;
      series.forEach((s,k)=>{const v=s.values[i];if(v===null||v===undefined)return;const y0=ctx.y(0),y1=ctx.y(v);
        out+=`<rect data-s="${esc(s.name)}" x="${gx+k*bw+1}" y="${Math.min(y0,y1)}" width="${Math.max(1,bw-2)}" height="${Math.max(1,Math.abs(y1-y0))}" rx="2" fill="${seriesColor(k,ctx.c)}"/>`;});
      out+='</g>';
      const lx=ctx.pad.l+i*step+step/2;
      out+=rotate?`<text transform="translate(${lx} ${ctx.pad.t+ctx.ph+12}) rotate(-35)" text-anchor="end" class="tick">${esc(lab)}</text>`:`<text x="${lx}" y="${ctx.pad.t+ctx.ph+15}" text-anchor="middle" class="tick">${esc(lab)}</text>`;});
    return out;
  },(ctx,svg)=>{
    svg.querySelectorAll('g.bar').forEach(g=>{const i=+g.dataset.i;
      g.addEventListener('mousemove',e=>G.showTip(`<b>${esc(fig.x_title?fig.x_title+'：':'')}${esc(cats[i])}</b>`+series.map((s,k)=>series.length>1&&hid(fig.title,s.name)?'':`<br><i class="sw" style="--c:${seriesColor(k,ctx.c)}"></i>${esc(s.name)}：${f6(s.values[i])}${suffix}`).join(''),e));
      g.addEventListener('mouseleave',G.hideTip);});
  });
};
// 單組長條 (MAE／MFE 重點)
RS.bars=(el,fig,{height=244}={})=>{
  const c=G.colors(),items=fig.items||[];
  RS.grouped(el,{categories:items.map(i=>i.label),series:[{name:'值',values:items.map(i=>i.value)}],y_title:''},{height,suffix:fig.suffix||''});
  // 依項目上色 (MAE 綠、MFE 主色)
  el.querySelectorAll('g.bar').forEach((g,i)=>{const r=g.querySelectorAll('rect')[1];if(r)r.setAttribute('fill',items[i].color==='down'?c.down:c.accent);});
};
// 相關係數熱圖：與舊版 plotly 相同，圖高 350px、格子撐滿可用寬度 (格子不必是正方形)
RS.heatmap=(el,fig,{height=350}={})=>{
  const labels=fig.labels||[],z=fig.z||[],n=labels.length;
  const draw=()=>{
    const c=G.colors(),W=Math.max(260,el.clientWidth||500),padL=Math.min(160,12+Math.max(...labels.map(s=>String(s).length))*7),padB=Math.min(110,padL*.75);
    const H=Math.max(height,n*16+padB+16),cw=Math.max(12,(W-padL-60)/Math.max(1,n)),ch=(H-padB-16)/Math.max(1,n);
    const color=v=>{if(v===null)return c.soft;const t=Math.max(-1,Math.min(1,v));return t<0?mix(c.surface,c.down,-t):mix(c.surface,c.accent,t);};
    let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="相關係數熱圖">`;
    labels.forEach((lab,i)=>{svg+=`<text x="${padL-6}" y="${8+i*ch+ch/2+4}" text-anchor="end" class="tick">${esc(lab)}</text>`;
      svg+=`<text transform="translate(${padL+i*cw+cw/2} ${8+n*ch+12}) rotate(${cw>90?0:-40})" text-anchor="${cw>90?'middle':'end'}" class="tick">${esc(lab)}</text>`;
      labels.forEach((_,j)=>{const v=(z[i]||[])[j];svg+=`<rect class="cell" data-i="${i}" data-j="${j}" x="${padL+j*cw}" y="${8+i*ch}" width="${cw-1}" height="${ch-1}" fill="${color(v)}"/>`;
        if(cw>34&&ch>18&&v!==null)svg+=`<text x="${padL+j*cw+cw/2}" y="${8+i*ch+ch/2+4}" text-anchor="middle" class="tick" style="fill:${Math.abs(v)>.55?'#fff':c.ink};pointer-events:none">${v.toFixed(2)}</text>`;});});
    // 色階
    const lx=padL+n*cw+18,lh=Math.max(80,n*ch*.8);
    svg+=`<defs><linearGradient id="rsHeat" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="${c.down}"/><stop offset=".5" stop-color="${c.surface}"/><stop offset="1" stop-color="${c.accent}"/></linearGradient></defs><rect x="${lx}" y="8" width="12" height="${lh}" fill="url(#rsHeat)" stroke="${c.line}"/>`
      +`<text x="${lx+16}" y="16" class="tick">1</text><text x="${lx+16}" y="${8+lh/2+4}" class="tick">0</text><text x="${lx+16}" y="${8+lh}" class="tick">-1</text>`;
    el.innerHTML=svg+'</svg>';
    el.querySelectorAll('rect.cell').forEach(r=>{r.addEventListener('mousemove',e=>{const i=+r.dataset.i,j=+r.dataset.j;G.showTip(`${esc(labels[i])} / ${esc(labels[j])}<br>Spearman ${(z[i]||[])[j]===null?'—':(+z[i][j]).toLocaleString('en-US',{minimumFractionDigits:5,maximumFractionDigits:5})}`,e);});r.addEventListener('mouseleave',G.hideTip);});
  };
  draw();RS.observe(el,draw);
};
function hex(color){const m=String(color).trim();if(m.startsWith('#')){let h=m.slice(1);if(h.length===3)h=[...h].map(x=>x+x).join('');return [0,2,4].map(i=>parseInt(h.slice(i,i+2),16));}
  const r=m.match(/\d+(\.\d+)?/g);return r?r.slice(0,3).map(Number):[128,128,128];}
function mix(a,b,t){const x=hex(a),y=hex(b);return `rgb(${x.map((v,i)=>Math.round(v+(y[i]-v)*t)).join(',')})`;}
// 散佈圖
RS.scatter=(el,fig,{height=350}={})=>{
  const xs=fig.x||[],ys=fig.y||[];if(!xs.length){el.innerHTML='<p class="phase">沒有可繪製的資料。</p>';return;}
  plot(el,{height,x:extent(xs,.03),y:extent(ys,.05),xTitle:fig.x_title,yTitle:fig.y_title,label:fig.title},ctx=>{
    const col=ctx.c.accent;let out='';for(let i=0;i<xs.length;i++)if(xs[i]!==null&&ys[i]!==null)out+=`<circle cx="${ctx.x(xs[i]).toFixed(1)}" cy="${ctx.y(ys[i]).toFixed(1)}" r="${fig.tip==='mae'?2.8:2.2}" fill="${col}" fill-opacity="${fig.tip==='mae'?.8:.45}"/>`;
    return out;
  },(ctx,svg)=>{
    svg.addEventListener('mousemove',e=>{const p=svgPoint(svg,e);let best=-1,dist=196;
      for(let i=0;i<xs.length;i++){if(xs[i]===null||ys[i]===null)continue;const dx=ctx.x(xs[i])-p.x,dy=ctx.y(ys[i])-p.y,d=dx*dx+dy*dy;if(d<dist){dist=d;best=i;}}
      if(best<0){G.hideTip();return;}
      G.showTip(fig.tip==='mae'?`交易 ${esc(fig.text[best])}<br>MAE ${f6(xs[best])}%<br>MFE ${f6(ys[best])}%`:`${esc(fig.x_title)} ${f6(xs[best])}<br>${esc(fig.y_title)} ${f6(ys[best])}`,e);});
    svg.addEventListener('mouseleave',G.hideTip);
  });
};
// 各圖的高度與舊版 plotly 的 height 相同
const HEIGHTS={'直方圖＋KDE':330,'箱型圖 · 1.5 × IQR':230,'ECDF 累積分布':300,'分位數 vs 後續報酬':380,'全部／進場／獲利／虧損分布':380,
  '分位數隨時間變化':380,'指標相關性':350,'雙欄位散佈圖':350,'交易最大不利／有利走勢':380,'訓練與樣本外表現':360,'組合條件 vs 母體報酬':360};
RS.figureHeight=fig=>HEIGHTS[fig.title]||(fig.kind==='bars'?244:fig.kind==='box'?230:fig.kind==='heatmap'?350:360);
RS.figure=(el,fig,{height}={})=>{
  const kind=fig.kind,h=height||RS.figureHeight(fig);
  if(kind==='histkde')RS.histKde(el,fig,{height:h});
  else if(kind==='box')RS.box(el,fig,{height:h});
  else if(kind==='lines')RS.lines(el,fig,{height:h});
  else if(kind==='grouped')RS.grouped(el,fig,{height:h,suffix:'%'});
  else if(kind==='heatmap')RS.heatmap(el,fig,{height:h});
  else if(kind==='scatter')RS.scatter(el,fig,{height:h});
  else if(kind==='bars')RS.bars(el,fig,{height:h});
};

// 雷達圖：八項工具得分
RS.radar=(el,axes,scores)=>{
  const draw=()=>{
    // 與舊版 plotly 雷達圖相同：圖高 425px、寬度撐滿；座標範圍 x ±150、y ±133 等比例，100 分在半徑 100、軸名在 120
    const c=G.colors(),W=Math.max(280,el.clientWidth||420),H=425,k=Math.min((W-32)/300,(H-40)/266),cx=W/2,cy=H/2,R=100*k,n=axes.length;
    const ang=i=>i*2*Math.PI/n,px=(i,v)=>cx+Math.sin(ang(i))*R*v/100,py=(i,v)=>cy-Math.cos(ang(i))*R*v/100;
    let svg=`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="工具評分雷達圖">`;
    for(const lv of [25,50,75,100]){svg+=`<polygon points="${axes.map((_,i)=>`${px(i,lv)},${py(i,lv)}`).join(' ')}" fill="none" stroke="${c.line}"/><text x="${cx+3}" y="${cy-R*lv/100-2}" class="tick" style="font-size:10px">${lv}</text>`;}
    axes.forEach((_,i)=>{svg+=`<line x1="${cx}" y1="${cy}" x2="${px(i,100)}" y2="${py(i,100)}" stroke="${c.line}"/>`;});
    const vals=scores.map(s=>s.value===null?null:s.value),avail=vals.map((v,i)=>v===null?-1:i).filter(i=>i>=0);
    if(avail.length===n)svg+=`<polygon points="${vals.map((v,i)=>`${px(i,v)},${py(i,v)}`).join(' ')}" fill="${G.alpha(c.accent,.18)}" stroke="${c.accent}" stroke-width="2"/>`;
    else if(avail.length>=3){
      // 跨過未評分的軸用虛線，不填色
      avail.forEach((i,k)=>{const j=avail[(k+1)%avail.length],gap=((j-i)%n+n)%n>1;
        svg+=`<line x1="${px(i,vals[i])}" y1="${py(i,vals[i])}" x2="${px(j,vals[j])}" y2="${py(j,vals[j])}" stroke="${gap?c.muted:c.accent}" stroke-width="${gap?1.5:2}" ${gap?'stroke-dasharray="5 4"':''}/>`;});
    }
    avail.forEach(i=>{svg+=`<circle cx="${px(i,vals[i])}" cy="${py(i,vals[i])}" r="3.5" fill="${c.accent}"/>`;});
    axes.forEach((a,i)=>{const x=cx+Math.sin(ang(i))*R*1.2,y=cy-Math.cos(ang(i))*R*1.2,na=vals[i]===null;
      svg+=`<g class="ax" data-i="${i}" style="cursor:help"><circle cx="${x}" cy="${y}" r="26" fill="transparent"/><text x="${x}" y="${y+(na?-2:4)}" text-anchor="middle" style="font-size:13px;fill:${na?c.muted:c.ink}">${esc(a)}</text>${na?`<text x="${x}" y="${y+13}" text-anchor="middle" style="font-size:11px;fill:${c.muted}">N/A</text>`:''}</g>`;});
    el.innerHTML=svg+'</svg>';
    el.querySelectorAll('g.ax').forEach(g=>{const i=+g.dataset.i,s=scores[i];
      g.addEventListener('mousemove',e=>G.showTip(`<b>${esc(axes[i])} · ${s.value===null?'N/A':s.value.toFixed(1)+'／100'}</b><br>${RS.scoreLines(s).map(esc).join('<br>')}`,e));
      g.addEventListener('mouseleave',G.hideTip);});
  };
  draw();RS.observe(el,draw);
};
RS.scoreLines=s=>[s.evidence,...(s.parts||[]).map(([label,points,max])=>`${label} ${(+points).toFixed(1)}／${+max}`)];

// 全時段走勢：Lightweight Charts，所選區間底色；框選模式可拖曳選取時間範圍
RS.timeline=(el,data,{onBrush}={})=>{
  el.innerHTML='';
  const c=G.colors(),box=document.createElement('div');box.className='rs-tl-chart';el.append(box);
  const chart=G.lwChart(box,{height:300});
  chart.applyOptions({rightPriceScale:{scaleMargins:{top:.08,bottom:.06}},localization:{priceFormatter:v=>short(v)}});
  const shade=chart.addHistogramSeries({priceScaleId:'shade',priceLineVisible:false,lastValueVisible:false,color:G.alpha(c.accent,.14)});
  chart.priceScale('shade').applyOptions({scaleMargins:{top:0,bottom:0},visible:false});
  const line=chart.addLineSeries({color:c.accent,lineWidth:1.5,priceLineVisible:false,lastValueVisible:false});
  const pts=[],seen=new Set();
  data.t.forEach((t,i)=>{if(t===null||seen.has(t))return;seen.add(t);pts.push(data.v[i]===null?{time:t}:{time:t,value:data.v[i]});});
  line.setData(pts);
  if(data.spans&&data.spans.length){
    shade.setData(pts.map(p=>({time:p.time,value:data.spans.some(([a,b])=>p.time>=a&&p.time<=b)?1:0})));
  }
  chart.timeScale().fitContent();
  // 提示框
  chart.subscribeCrosshairMove(param=>{
    if(!param.time||!param.point){G.hideTip();return;}
    const v=param.seriesData.get(line);const r=box.getBoundingClientRect();
    G.showTip(`${RS.timeText(param.time)}<br>${esc(data.field)}：${v&&v.value!==undefined?f6(v.value):'—'}`,{clientX:r.left+param.point.x,clientY:r.top+param.point.y});
  });
  box.addEventListener('mouseleave',G.hideTip);
  // 框選
  const overlay=document.createElement('div');overlay.className='rs-brush';overlay.hidden=true;box.append(overlay);
  const sel=document.createElement('div');sel.className='rs-brush-sel';overlay.append(sel);
  let start=null;
  overlay.addEventListener('pointerdown',e=>{const r=overlay.getBoundingClientRect();start=e.clientX-r.left;sel.style.left=start+'px';sel.style.width='0px';sel.hidden=false;overlay.setPointerCapture(e.pointerId);});
  overlay.addEventListener('pointermove',e=>{if(start===null)return;const r=overlay.getBoundingClientRect(),x=Math.max(0,Math.min(r.width,e.clientX-r.left));sel.style.left=Math.min(start,x)+'px';sel.style.width=Math.abs(x-start)+'px';});
  overlay.addEventListener('pointerup',e=>{if(start===null)return;const r=overlay.getBoundingClientRect(),x=Math.max(0,Math.min(r.width,e.clientX-r.left));
    const a=Math.min(start,x),b=Math.max(start,x);start=null;if(b-a<4){sel.hidden=true;onBrush&&onBrush(null);return;}
    const ts=chart.timeScale(),t0=ts.coordinateToTime(a),t1=ts.coordinateToTime(b);
    if(t0===null||t1===null){sel.hidden=true;onBrush&&onBrush(null);return;}
    onBrush&&onBrush([Math.min(t0,t1),Math.max(t0,t1)]);});
  return {chart,brush(on){overlay.hidden=!on;sel.hidden=true;chart.applyOptions({handleScroll:!on,handleScale:!on});},remove(){chart.remove();}};
};
RS.timeText=t=>{const d=new Date(t*1000),p=v=>String(v).padStart(2,'0');return `${d.getUTCFullYear()}/${p(d.getUTCMonth()+1)}/${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())}:${p(d.getUTCSeconds())}`;};
}
