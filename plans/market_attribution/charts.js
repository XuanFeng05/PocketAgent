const idx={"000852_SH":"中证1000","000905_SH":"中证500","000300_SH":"沪深300","000001_SH":"上证综指","399001_SZ":"深证成指","399006_SZ":"创业板指"};
const subjects=[["2024-02-05","2024 年 2 月 · 下跌与集中开仓"],["2021-01-07","2021 年 1 月 · 被门槛拦下"],["2022-04-11","2022 年 4 月 · 两次探底"],["2023-04-25","2023 年 4 月 · 个股分化"],["2025-04-07","2025 年 4 月 · 恐慌反弹"],["2025-05-08","2025 年 5 月 · 错过上涨"],["2026-07-20","2026 年 7 月 · 最近完整片段"]];
const eventList=D.events.filter(x=>x.period==="test").sort((a,b)=>a.signal-b.signal);
$("example").innerHTML='<option value="">选择历史片段</option>'+subjects.map(([a,b])=>`<option value="${a}">${b}</option>`).join("");
$("index").innerHTML=Object.keys(idx).filter(a=>D.bars[a]).map(a=>`<option value="${a}">${idx[a]} · 日 K</option>`).join("");
const start=D.window.test[0],end=D.window.test[1];
$("date").min=D.dates[start];$("date").max=D.dates[end-1];
function drawEvent(){
  const t=focus,d=D.dates[t],heat=D.heat[t-D.start],n=D.count[t-D.start];
  const allowed=heat[0]>=.8;
  $("date").value=d;
  $("example").value=subjects.some(x=>x[0]===d)?d:"";
  $("next").disabled=!(eventList.some(x=>x.signal>t));$("prev").disabled=!(eventList.some(x=>x.signal<t));
  const v=eventList.find(x=>x.signal===t),code=$("index").value;
  $("dayHead").innerHTML=`<b>${idx[code]}　${d}</b><span class="tag">${num(heat[6])} 只有效　·　低于 EMA26 ${pct(heat[0])}　·　上涨 ${pct(heat[1])}</span>`;
  const lo=Math.max(start,t-24),hi=Math.min(end-1,t+32),l=89,r=1083,width=(r-l)/(hi-lo+1);
  const x=i=>l+(i-lo+.5)*width,cand=i=>D.bars[code][i-D.start],show=D.bars[code].slice(lo-D.start,hi-D.start+1).filter(a=>a[0]>0);
  const top=Math.max(...show.map(a=>a[1])),bottom=Math.min(...show.map(a=>a[2]));
  const y=price=>220-(price-bottom)/(top-bottom)*163,by=v=>367-v*104;
  let a=rect(x(t)+width/2,43,Math.max(0,r-x(t)-width/2),420,"#f2f7fb")+
    label(l,19,"指数开高低收　红涨绿跌",ink,"start",14,1)+label(r,19,"浅色区域为所选日期之后的行情",gray,"end",13);
  for(let k=0;k<=4;k++){
    let p=bottom+(top-bottom)*k/4;
    a+=line(l,y(p),r,y(p))+label(l-7,y(p),fmt(p,0),gray,"end");
  }
  a+=label(6,244,"均线下方占比",ink,"start",13,1);
  for(const level of [0,.5,.8,1]){
    a+=line(l,by(level),r,by(level),level===.8?gold:"#e4ebef",level===.8?1.8:1,level===.8?"6 4":"");
    a+=label(l-7,by(level),pct(level,0),level===.8?gold:gray,"end",12);
  }
  const pts=[];
  for(let i=lo;i<=hi;i++){
    const [o,h,low,c]=cand(i);
    if(!o)continue;
    let color=c>o?"#bb432f":c<o?"#07846b":gray,bar=width*.59;
    a+=line(x(i),y(h),x(i),y(low),color,1.3);
    a+=rect(x(i)-bar/2,Math.min(y(c),y(o)),bar,Math.max(Math.abs(y(c)-y(o)),1.3),color);
    pts.push([x(i),by(D.heat[i-D.start][0])]);
  }
  a+=curve(pts,blue,2.3)+line(x(t),38,x(t),465,ink,1.2,"4 4")+dot(x(t),by(heat[0]),blue);
  const mx=Math.min(r-67,Math.max(l+72,x(t)));
  a+=rect(mx-59,11,118,25,ink,5)+label(mx,24,d,"white","middle",13,1);
  let statuses=[];
  for(const [i,rule] of ["none","gap4"].entries()){
    const z=398+40*i,clr=i?blue:teal;
    const events=D.marks[`test-weak80-${cap}-${rule}`];
    const info=events.find(row=>row[0]===t);
    a+=label(l-8,z,i?"间隔 4 日":"不加间隔",clr,"end",13,1)+line(l,z,r,z,"#d5e5e8",1.4);
    for(const [j] of events)if(j>=lo&&j<=hi)a+=dot(x(j),z,clr,5.3);
    statuses.push((i?"间隔 4 日":"不设间隔")+(info?`出手，次开成交 ${num(info[1])} 只，整批回报 ${pct(info[2])}`:"未开新批次"));
  }
  for(let step=0;step<7;step++){
    const j=lo+Math.round((hi-lo)*step/6);
    a+=label(x(j),477,D.dates[j].slice(5),gray,step===0?"start":step===6?"end":"middle",13);
  }
  $("candle").innerHTML=svg(1100,493,a);
  $("candle").querySelector("svg").onclick=ev=>{
    const rect=ev.currentTarget.getBoundingClientRect(),px=(ev.clientX-rect.left)*1100/rect.width;
    const target=lo+Math.floor((px-l)/width);
    if(target>=lo&&target<=hi){focus=target;drawEvent()}
  };
  $("action").innerHTML=`<p><b>当时可见</b>　深度折价 ${pct(heat[2])}，低于 EMA26 减 3 ATR 的占比 ${pct(heat[3])}。${heat[4]?"达到":"未达到"}双重超跌。个股买点 ${n} 条，${allowed?"通过":"未通过"} 80% 门槛。</p>`+
    `<p><b>两个开仓时钟</b>　${statuses.join("。")}。</p>`+
    `<p><b>事后核对</b>　${v?`原逐股回放新增 ${v.n} 笔，均值 ${pct(v.net)}，相同时钟的市场 ${pct(v.market)}。`:"原逐股回放无可计价的新多单。"}${heat[7]==null?"固定 20 日观察尚未结束。":`若统一持有 20 日，市场篮子 ${pct(heat[7])}。`}</p>`;
}
$("example").onchange=e=>{if(e.target.value){focus=D.dates.indexOf(e.target.value);drawEvent()}};
$("index").onchange=drawEvent;
$("date").onchange=e=>{if(e.target.value){focus=Math.max(start,D.dates.findLastIndex(d=>d<=e.target.value));drawEvent()}};
$("prev").onclick=()=>{const d=eventList.findLast(x=>x.signal<focus);if(d){focus=d.signal;drawEvent()}};
$("next").onclick=()=>{const d=eventList.find(x=>x.signal>focus);if(d){focus=d.signal;drawEvent()}};
render();
