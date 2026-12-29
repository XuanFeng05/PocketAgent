"use strict";
const $=id=>document.getElementById(id),DAY=DB.dates,LAST=DAY.length-1;
const lookup=new Map(DB.catalog.map(([code],i)=>[code.slice(0,6),i]));
const overlays=new Map(Object.entries(DEMO.trades).map(([s,obj])=>[+s,obj]));
const prices=new Map(Object.entries(DEMO.prices).map(([s,src])=>[+s,src]));
const cache=new Map();
const color={up:"#be3830",down:"#087958",base:"#325fbe",cross:"#9661b3",entry:"#027465",extra:"#ac5f10",grid:"#dfe7e9",dim:"#526771"};
const short=s=>DB.catalog[s][0].slice(0,6),title=s=>DB.catalog[s][1]||"名称缺失";
const esc=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const date=t=>Number.isInteger(t)&&t>=0&&t<=LAST?DAY[t]:"—";
const num=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):"—";
const pct=(v,plus=true,n=2)=>Number.isFinite(v)?(plus&&v>0?"+":"")+(v*100).toFixed(n)+"%":"—";
const sign=v=>v>0?"pos":v<0?"neg":"";
const change=(v,n=2)=>`<span class="${sign(v)}">${pct(v,true,n)}</span>`;
const clip=(v,a,b)=>Math.max(a,Math.min(b,v));
const line=(x1,y1,x2,y2,col=color.grid,style="")=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" ${style}/>`;
const box=(x,y,w,h,col,style="")=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${col}" ${style}/>`;
const label=(x,y,msg,col=color.dim,align="start",size=10)=>`<text x="${x}" y="${y}" font-size="${size}" text-anchor="${align}" fill="${col}">${esc(msg)}</text>`;
const svg=(w,h,inner)=>`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${inner}</svg>`;
const dot=(x,y,col,r=4)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${col}" stroke="#fff" stroke-width="1.2"/>`;
const dash='stroke-dasharray="4 3"';
function path(points,c){
 let d="",on=false;
 for(const [x,y] of points){
  if(!Number.isFinite(y)){on=false;continue}
  d+=(on?"L":"M")+x.toFixed(2)+","+y.toFixed(2)+" ";on=true;
 }
 return `<path d="${d}" stroke="${c}" stroke-width="1.8" fill="none" stroke-linejoin="round"/>`;
}
window.stockPiece=v=>Object.entries(v).forEach(([s,item])=>prices.set(+s,item.candles));
window.loadOverlay=v=>Object.entries(v).forEach(([s,item])=>overlays.set(+s,item));
function local(src){
 return new Promise((yes,no)=>{
   const t=document.createElement("script");t.src=src;
   t.onload=()=>{t.remove();yes()};t.onerror=()=>{t.remove();no(new Error("本地行情包缺失。请保留本页的 replay 子目录，以及原版 stock_skill_20261127/ticker 目录。"))};
   document.head.appendChild(t);
 });
}
async function expand(s){
 const compressed=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate"));
 return new DataView(await new Response(stream).arrayBuffer());
}
async function stock(s){
 if(cache.has(s))return cache.get(s);
 const group=Math.floor(s/DB.width);
 if(!overlays.has(s))await local(`replay/${group}.js`);
 if(!prices.has(s))await local(`../stock_skill_20261127/ticker/${group}.js`);
 const info=overlays.get(s);
 const [k,vol]=await Promise.all([expand(prices.get(s)),expand(info.volume)]);
 if(k.byteLength!==DAY.length*DB.step||vol.byteLength!==DAY.length)throw Error("行情包与报告时间不一致。");
 const bars=DAY.map((d,t)=>{
  const j=DB.step*t,x=z=>k.getFloat32(j+4*z,true);
  return {d,t,o:x(0),h:x(1),l:x(2),c:x(3),rank:x(5),v:vol.getUint8(t)/20};
 });
 const obj={s,...info,bars};cache.set(s,obj);return obj;
}
function axes(w,h,first,last,x,y,min,max,base,top,bot,count,relative){
 let out="";
 for(let i=0;i<=count;i++){
   const tick=min+(max-min)*i/count;
   out+=line(4,y(tick),w,y(tick))+label(w+5,y(tick)+3,relative?pct(tick/base-1,true,0):num(tick,max>=500?1:2));
 }
 const n=Math.max(3,Math.min(8,Math.floor(w/99)));
 for(let j=0;j<n;j++){
   const k=Math.round(first+(last-first)*j/(n-1));
   out+=label(j===0?4:j===n-1?w:x(k),h-5,w<430?date(k).slice(2):date(k),color.dim,j===0?"start":j===n-1?"end":"middle");
 }
 return out;
}
function priceGraph(root,info,evt,start,end,options={}){
 const w=root.clientWidth,h=root.clientHeight,right=w-(options.relative?48:54),top=27;
 const bot=options.volume?h*.71:h-24,barbase=h-21,volsize=barbase-bot-16;
 if(w<100)return null;
 const arr=info.bars.slice(start,end+1),known=arr.filter(x=>Number.isFinite(x.c));
 if(!known.length){root.textContent="本段没有有效 K 线";return null}
 const step=(right-4)/arr.length,body=clip(step*.67,.8,10);
 const x=t=>4+(t-start+.5)*step;
 const old=evt.actions.base,v=options.other;
 const before=options.hide;
 const base=before?info.bars[evt.t].c:old[2];
 const ext=known.flatMap(b=>[b.l,b.h]);ext.push(base);
 if(evt.feat[5]>0&&Math.abs(evt.feat[5]/base-1)<.30)ext.push(evt.feat[5]);
 const low=Math.min(...ext),high=Math.max(...ext),gap=Math.max(.01,high-low);
 const a=low-.07*gap,b=high+.07*gap;
 const y=p=>bot-(bot-top)*(p-a)/(b-a);
 let part="";
 const left=clip(x(old[0])-step/2,4,right),stop=clip(x(old[3]??LAST+1)-step/2,4,right);
 if(!before&&stop>left)part+=box(left,top,stop-left,bot-top,"#eff4fc");
 part+=axes(right,h,start,end,x,y,a,b,base,top,bot,options.volume?5:4,options.relative);
 if(evt.feat[5]>a&&evt.feat[5]<b)part+=line(4,y(evt.feat[5]),right,y(evt.feat[5]),color.cross,dash);
 if(!before)part+=line(4,y(base),right,y(base),color.base,dash);
 if(options.volume){
   part+=line(4,barbase,right,barbase)+line(4,barbase-.5*volsize,right,barbase-.5*volsize,"#9eaeb2",dash);
   part+=label(right+4,barbase-.5*volsize+3,"3 倍");
 }
 for(const bar of known){
   const cx=x(bar.t),col=bar.c>=bar.o?color.up:color.down;
   part+=line(cx,y(bar.h),cx,y(bar.l),col)+box(cx-body/2,Math.min(y(bar.o),y(bar.c)),body,Math.max(.9,Math.abs(y(bar.o)-y(bar.c))),col);
   if(options.volume){
     const height=Math.min(bar.v,6)/6*volsize;
     part+=box(cx-body/2,barbase-height,body,height,col,'opacity=".65"');
   }
 }
 const marks=[];
 if(before)marks.push([evt.t,info.bars[evt.t].c,"告警",color.base]);
 else{
   marks.push([old[0],old[2],evt.initial?"暂缓":"卖出",color.base]);
   if(v&&v[0]!==null&&(v[0]!==old[0]||v[1]))marks.push([v[0],v[2],v[1]?"收盘":"晚卖",color.extra]);
   if(v&&v[3]!==old[3])marks.push([v[3],v[4],"早买",color.extra]);
   if(old[3]!==null&&v?.[0]!==null)marks.push([old[3],old[4],"买回",color.entry]);
 }
 let used=[];
 for(const [t,price,labelText,col] of marks){
   if(t===null||t<start||t>end)continue;
   let xx=x(t),mid=clip(xx,23,right-20);
   if(used.some(v=>Math.abs(mid-v)<42)){
     const spot=[-46,46,90,-90].map(k=>mid+k).find(a=>a>=22&&a<=right-22&&used.every(v=>Math.abs(v-a)>=42));
     if(spot!==undefined)mid=spot;
   }
   used.push(mid);
   part+=line(mid,20,xx,y(price),col,'stroke-dasharray="3 3" opacity=".78"')+dot(xx,y(price),col,3.8)+
    box(mid-18,0,36,20,col,'rx="4"')+label(mid,14,labelText,"white","middle",11);
 }
 part+=`<g class="cursor" visibility="hidden">${line(0,top,0,options.volume?barbase:bot,color.dim,'stroke-dasharray="2 3" opacity=".8"')}</g>`;
 root.innerHTML=svg(w,h,part);
 const pointer=root.querySelector(".cursor");
 const set=t=>{if(t<start||t>end){pointer.setAttribute("visibility","hidden");return}pointer.setAttribute("visibility","visible");pointer.setAttribute("transform",`translate(${x(t)} 0)`)};
 return {set,start,end,loc:e=>clip(start+Math.floor((e.clientX-root.getBoundingClientRect().left-4)/step),start,end)};
}
const labels=["迅速上涨","长期等待","先跌后弱"];
const colors=["#b34138","#2857b8","#14765e"];
let examples=[],horizon=60;
function showBar(info,t){
 const b=info.bars[t];if(!b||!Number.isFinite(b.c))return date(t)+"　无报价";
 return `${b.d}　开 ${num(b.o)}　高 ${num(b.h)}　低 ${num(b.l)}　收 ${num(b.c)}`;
}
function illustrate(){
 if(!examples.length||$("cases").hidden)return;
 const hidden=horizon===0,untilBack=horizon<0;
 document.querySelectorAll("#intervals button").forEach(n=>n.classList.toggle("on",+n.value===horizon));
 $("examples").innerHTML=examples.map(({info,evt},j)=>{
   const [out,,price,back,v]=evt.actions.base;
   const t=hidden?evt.t:untilBack?back:out+horizon-1;
   const r=untilBack?v/price-1:info.bars[t].c/price-1;
   const data=hidden?[["近五日涨幅",pct(evt.feat[0])],["当日涨幅",pct(evt.feat[6])],["前高",num(evt.feat[5])]]:
     [["参考卖价",num(price,3)],["观察日",date(t).slice(2)],[untilBack?"买回价":"观察日收盘",num(untilBack?v:info.bars[t].c,3)]];
   const state=hidden?"后市隐藏":untilBack?`空仓 ${back-out} 日`:horizon===60?labels[j]:`第 ${horizon} 日`;
   return `<article class="card">
    <div class="spread"><div class="stName"><strong>${esc(title(info.s))}</strong><small>${short(info.s)}</small></div><span class="badge${hidden?" plain":""}">${state}</span></div>
    <div class="features"><span>5 日涨幅<b>${pct(evt.feat[0])}</b></span><span>成交量<b>${num(evt.feat[1])} 倍</b></span><span>分位<b>${num(100*evt.feat[8],1)}</b></span></div>
    <div class="outcome"><small>${hidden?"告警收盘":untilBack?"原版空仓期间涨跌":`卖出开盘至第 ${horizon} 日收盘`}</small><strong>${hidden?num(info.bars[t].c):change(r)}</strong></div>
    <div class="graph" id="graph${j}" role="img" aria-label="${esc(title(info.s))} 日 K 线"></div>
    <div class="caseData" id="read${j}"></div>
    <div class="bands">${data.map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join("")}</div>
    <button class="cardLink" data-show="${short(info.s)}/${DB.signal}">查看这次卖出 ↗</button>
   </article>`;
 }).join("");
 const plots=examples.map(({info,evt},j)=>{
   const root=$("graph"+j);
   const start=evt.t-(hidden?62:26);
   const end=hidden?evt.t:untilBack?evt.actions.base[3]+6:evt.actions.base[0]+horizon-1;
   const plot=priceGraph(root,info,evt,start,end,{relative:!hidden,hide:hidden});
   const update=t=>{$("read"+j).textContent=showBar(info,t)};
   update(end-(untilBack?6:0));
   root.onpointermove=e=>{if(!plot)return;const t=plot.loc(e);for(const a of plots){if(a.plot){a.plot.set(t);if(a.plot.end>=t)a.update(t)}}};
   return {plot,update};
 });
 $("caseNote").innerHTML=hidden?"后市和卖点已经遮住。三个信号都来自同一晚，先比较此前的走势，再切换观察期限。":
    untilBack?"三只股票的买回日不同。<b>禾盛新材</b>等待最久，到 2026 年 7 月 14 日才买回，期间涨幅超过一倍。":
    horizon===60?"<b>三只看起来都很强，后续路径却不同。</b> 海马汽车第 20 日已涨超 20%。浙江仙通先跌超 10%。禾盛新材第 60 日仍只涨了约 5%，其后才出现更大涨幅。":
    "用同一交易日和同一卖出规则对照。蓝色底为原版空仓期，图中可以包含已经买回以后的行情。";
 plotLines();
}
function plotLines(){
 const node=$("lineView");node.parentElement.hidden=horizon===0;if(!horizon)return;
 const w=node.clientWidth,h=node.clientHeight,t0=examples[0].evt.actions.base[0],z=horizon>0?t0+horizon-1:Math.max(...examples.map(v=>v.evt.actions.base[3]));
 const a=examples.map(({info,evt})=>{
   const [out,,px,back]=evt.actions.base;
   return info.bars.slice(out,(horizon<0?back:z)+1).map(b=>[b.t,b.c/px-1]);
 });
 const values=a.flat().map(x=>x[1]).filter(Number.isFinite);
 const lo=Math.min(-.11,Math.min(...values)*1.06),hi=Math.max(.21,Math.max(...values)*1.08);
 const right=w-56,x=t=>8+(right-8)*(t-t0)/Math.max(1,z-t0),y=v=>h-25-(h-38)*(v-lo)/(hi-lo);
 let out="";
 const div=hi-lo>.8?.2:hi-lo>.4?.1:.05;
 for(let i=Math.ceil(lo/div);i<=Math.floor(hi/div);i++){
  const v=i*div;out+=line(8,y(v),right,y(v),i===0?"#6d8993":color.grid)+label(right+5,y(v)+3,pct(v,true,0));
 }
 for(let j=0;j<3;j++){
  const pts=a[j].map(([t,v])=>[x(t),y(v)]);out+=path(pts,colors[j]);
  if(Number.isFinite(pts.at(-1)[1]))out+=dot(...pts.at(-1),colors[j]);
 }
 for(let i=0,n=Math.min(6,Math.floor(w/92),z-t0+1);i<n;i++){
  const t=Math.round(t0+(z-t0)*i/(n-1));out+=label(x(t),h-5,dtShort(t),color.dim,i===0?"start":i===n-1?"end":"middle");
 }
 node.innerHTML=svg(w,h,out);
 $("lineLegend").innerHTML=examples.map(({info},j)=>`<span style="--color:${colors[j]}">${esc(title(info.s))}</span>`).join("");
 $("lineText").textContent="0% 为各自 9 月 16 日开盘价。线条按收盘计价，停牌处留空。"+(horizon<0?"每条线结束于各自买回日的收盘。卡片上方的实际回补按开盘价计算。":"三条线使用同一纵轴。");
}
function dtShort(t){return date(t).slice(2)}
$("intervals").onclick=e=>{if(e.target.tagName==="BUTTON"){horizon=+e.target.value;illustrate()}};
