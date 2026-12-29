const ink="#52676a",grid="#e3e9e7",up="#c9403b",down="#087c5c",blue="#3860ac",ochre="#af5b10";
const line=(a,b,c,d,color=grid,extra="")=>`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${color}" ${extra}/>`;
const label=(x,y,str,color=ink,align="start",size=11)=>`<text x="${x}" y="${y}" fill="${color}" text-anchor="${align}" font-size="${size}">${escape(str)}</text>`;
const rect=(x,y,w,h,fill,more="")=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" ${more}/>`;
const svg=(w,h,body)=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" preserveAspectRatio="none">${body}</svg>`;
function path(points,color,weight=1.4){
  let d="",broken=true;
  for(const p of points){
    if(!p||!Number.isFinite(p[1])){broken=true;continue}
    d+=(broken?"M":"L")+p[0].toFixed(2)+","+p[1].toFixed(2)+" ";broken=false;
  }
  return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${weight}" stroke-linejoin="round"/>`;
}
let view=null,cursor=-1;
function hover(t){
  if(!view)return;
  cursor=Math.min(view.end,Math.max(view.start,t));
  const r=page.bars[cursor],x=view.x(cursor);
  const node=$("locator");if(node)node.setAttribute("transform",`translate(${x} 0)`);
  $("strip").innerHTML=`<b>${r.date}</b>`+(Number.isFinite(r.c)?
    ["开 "+fmt(r.o),"高 "+fmt(r.h),"低 "+fmt(r.l),"收 "+fmt(r.c),"分位 "+fmt(100*r.score,1)].map(v=>`<span>${v}</span>`).join(""):"<span>未收录有效报价</span>");
}
function sizePriceChart(){
  const chart=$("plot"),detail=$("detail");
  const desktop=innerWidth>975;
  chart.style.height=(desktop?Math.max(390,detail.offsetHeight-221):innerWidth<740?340:415)+"px";
}
function priceChart(){
  const root=$("plot"),w=root.clientWidth,h=root.clientHeight;
  if(w<100)return;
  const e=current(),bars=page.bars;
  let i=lastDay-113,j=lastDay;
  if(!e&&!Number.isFinite(bars[j].c)){
    j=bars.findLastIndex(b=>Number.isFinite(b.c));
    i=j-113;
    $("chartTitle").textContent="最后有效报价";
  }
  if(e){
    let pad=innerWidth<740?18:27;
    if(page.mode==="full"){i=e.sig-pad;j=(e.back??lastDay)+pad}
    if(page.mode==="out"){i=e.sig-pad;j=e.sig+(innerWidth<740?38:62)}
    if(page.mode==="in"){i=e.back-pad;j=e.back+(innerWidth<740?38:60)}
  }
  i=Math.max(i,0);j=Math.min(j,lastDay);
  let v=bars.slice(i,j+1);
  const fair=v.filter(r=>Number.isFinite(r.l)&&r.h>0);
  $("chartRange").textContent=`${dt(i)} 至 ${dt(j)}　·　前复权日线`;
  if(!fair.length){root.innerHTML="<p>这一段缺少有效 K 线。</p>";view=null;$("strip").textContent="无报价";return}
  const x0=4,x1=w-(w>460?58:47),pitch=(x1-x0)/v.length;
  const x=t=>x0+(t-i+.5)*pitch;
  let vals=fair.flatMap(r=>[r.l,r.h,r.ema].filter(Number.isFinite));
  let lo=Math.min(...vals),hi=Math.max(...vals),span=Math.max(.01,hi-lo);
  hi+=span*.06;lo-=span*.03;
  const top=27,bottom=h*.66,floor=h-26,sep=bottom+34;
  const y=p=>bottom-(bottom-top)*(p-lo)/(hi-lo);
  const z=a=>floor-(floor-sep)*a;
  let body="",sticks="",events="";
  if(e){
    const a=Math.max(x0,x(e.out)-pitch/2),b=Math.min(x1,e.back===null?x1:x(e.back)-pitch/2);
    if(b>a)body+=rect(a,top,b-a,bottom-top,"#edf2fc")+rect(a,sep,b-a,floor-sep,"#edf2fc");
  }
  for(let k=0;k<=5;k++){
    let p=lo+(hi-lo)*k/5;
    body+=line(x0,y(p),x1,y(p))+label(x1+5,y(p)+4,fmt(p,hi>=500?1:2));
  }
  body+=label(x0,bottom+21,"当日全市场百分位",ink,"start",11);
  for(const a of [0,.1,.5,1]){
    if(a===0){body+=line(x0,floor,x1,floor);continue}
    const c=a===.1?blue:a===.5?ochre:grid;
    body+=line(x0,z(a),x1,z(a),c,a===1?"":'stroke-dasharray="4 4" opacity=".68"')+label(x1+5,z(a)+4,String(a*100),a===1?ink:c);
  }
  const n=Math.max(2,Math.min(8,Math.floor((x1-x0)/115)));
  for(let k=0;k<n;k++){
    const t=Math.round(i+(j-i)*k/(n-1));
    body+=label(k===0?x0:k===n-1?x1:x(t),h-5,dt(t),ink,k===0?"start":k===n-1?"end":"middle",10.5);
  }
  const candle=Math.max(.8,Math.min(12,pitch*.64));
  for(const r of fair){
    const px=x(r.t),col=r.c>=r.o?up:down,a=y(r.c),b=y(r.o);
    sticks+=line(px,y(r.l),px,y(r.h),col)+rect(px-candle/2,Math.min(a,b),candle,Math.max(1,Math.abs(a-b)),col);
  }
  body+=sticks+path(v.map(r=>[x(r.t),y(r.ema)]),"#9072b1",1.4);
  body+=path(v.map(r=>[x(r.t),z(r.score)]),"#215f57",1.65);
  if(e){
    let used=-999;
    for(const [t,u,txt,color] of [[e.out,e.sig,e.initial?"缓买":"卖出",blue],[e.back,e.back===null?null:e.back-1,"买回",ochre]]){
      if(t===null)continue;
      if(i<=t&&t<=j){
        const a=x(t),p=y(bars[t].o);
        let mid=Math.min(x1-21,Math.max(x0+21,a));
        if(mid-used<46)mid=Math.min(x1-21,used+47);
        const topY=mid-used<45?29:1;
        used=mid;
        events+=line(a,topY+19,a,bottom,color,'stroke-dasharray="3 3" opacity=".85"')+
           `<circle cx="${a}" cy="${p}" r="4.2" fill="${color}" stroke="white" stroke-width="1.5"/>`+
            rect(mid-20,topY,40,20,color,'rx="4"')+label(mid,topY+14,txt,"white","middle",11);
      }
      if(i<=u&&u<=j&&Number.isFinite(bars[u].score)){
        events+=`<circle cx="${x(u)}" cy="${z(bars[u].score)}" r="4.5" fill="${color}" stroke="white" stroke-width="1.3"/>`;
      }
    }
  }
  body+=events+`<g id="locator">${line(0,top,0,floor,"#596c71",'stroke-dasharray="2 4" opacity=".72"')}</g>`;
  root.innerHTML=svg(w,h,body);
  view={x,i,j,start:i,end:j,x0,pitch};
  hover(e?page.mode==="in"?e.back-1:e.sig:j);
}
$("plot").onpointermove=e=>{
  if(!view)return;
  const l=$("plot").getBoundingClientRect().left;
  hover(view.start+Math.floor((e.clientX-l-view.x0)/view.pitch));
};
$("plot").onkeydown=e=>{
  if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();hover(cursor+(e.key==="ArrowRight"?1:-1))}
};
function curve(){
  const root=$("curve"),w=root.clientWidth,h=root.clientHeight,d=page.item;
  const v=page.bars.slice(d.start);
  if(!v.length||w<100)return;
  const baseline=[];let previous=v[0].o;
  for(const r of v){if(Number.isFinite(r.c))previous=r.c;baseline.push(previous/v[0].o*.999/1.001)}
  const high=Math.max(...baseline,...v.map(b=>b.nav),1)*1.04;
  const x=t=>5+(w-56)*t/Math.max(1,v.length-1);
  const y=value=>h-24-(h-34)*value/high;
  let body="";
  for(let k=0;k<4;k++){
    const p=high*k/3;
    body+=line(x(0),y(p),w-51,y(p))+label(w-46,y(p)+4,fmt(p,2));
  }
  body+=line(x(0),y(1),w-51,y(1),ink,'stroke-dasharray="3 4" opacity=".45"');
  body+=path(baseline.map((p,i)=>[x(i),y(p)]),"#a1a7a8",1.35)+path(v.map((r,i)=>[x(i),y(r.nav)]),"#126151",1.65);
  body+=label(4,h-5,v[0].date)+label(w-51,h-5,v[v.length-1].date,ink,"end");
  root.innerHTML=svg(w,h,body);
}
function draw(){
  if($("single").hidden||!page.item||$("ticker").hidden)return;
  $("scope").querySelectorAll("button").forEach(x=>x.classList.toggle("on",x.value===page.mode));
  sizePriceChart();priceChart();curve();
}
let queued=0;
window.addEventListener("resize",()=>{clearTimeout(queued);queued=setTimeout(draw,90)});
