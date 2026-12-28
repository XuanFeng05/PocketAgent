function draw(e){
  const r=e.rows,div=e.mode==="div",w=510,h=330,l=51,R=w-9,step=(R-l)/r.length;
  const a=e.a,b=e.b,t=e.signal,X=n=>l+step*(n+.5);
  const L=Math.min(...r.map(z=>z[3])),H=Math.max(...r.map(z=>z[2]));
  const Y=u=>171-(u-L)/(H-L)*118;
  const vals=(div?r.slice(0,t+1):r).map(z=>z[div?6:5]),m=div?Math.min(...vals):0,M=div?Math.max(0,...vals):Math.max(2,...vals)*1.07;
  const F=u=>302-(u-m)/(M-m)*80;
  const line=(x,y,x2,y2,color="#e0e8ec",size=1,dash="")=>`<line x1="${x}" x2="${x2}" y1="${y}" y2="${y2}" stroke="${color}" stroke-width="${size}" stroke-dasharray="${dash}"/>`;
  const rect=(x,y,w,h,color,rx=0)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${color}" rx="${rx}"/>`;
  const text=(x,y,t,color=gray,anchor="middle",sz=12,bold=400)=>`<text x="${x}" y="${y}" dominant-baseline="middle" text-anchor="${anchor}" font-size="${sz}" fill="${color}" font-weight="${bold}">${t}</text>`;
  const dot=(x,y,color)=>`<circle cx="${x}" cy="${y}" r="4.2" fill="${color}" stroke="white" stroke-width="1.2"/>`;
  let body=rect(X(t)+step*.5,39,R-X(t)-step*.5,269,"#f3f8fc");
  let u1=X(a),u2=X(b),label1=div?"前低 ":"立即 ",label2=div?"新低 ":"等待 ";
  const px1=r[a][div?3:1],px2=r[b][div?3:1];
  const center=Math.max(114,Math.min(R-103,(u1+u2)/2));
  const x1=Math.max(57,Math.min(u1,center-51)),x2=Math.min(w-55,Math.max(u2,center+51));
  for(let i=0;i<4;i++){
    const price=L+(H-L)*i/3;
    body+=line(l,Y(price),R,Y(price))+text(l-6,Y(price),fmt(price),gray,"end");
  }
  body+=line(l,194,R,194)+line(l,F(div?0:2),div?X(t):R,F(div?0:2),div?"#8299a6":"#ae793a",1.1,"4 3");
  body+=text(l,207,div?"EFI13 · 万元":"当日量比 · 虚线为两倍",ink,"start",12,600);
  for(const v of [m,M])body+=text(l-5,F(v),fmt(v,div?0:1),gray,"end");
  if(div&&Math.min(Math.abs(F(0)-F(M)),Math.abs(F(0)-F(m)))>13)body+=text(l-5,F(0),"0",gray,"end");
  const bar=Math.min(step*.64,8);
  for(const [i,z] of r.entries()){
    const [date,o,hi,lo,c,v]=z,color=c>o?red:c<o?green:gray;
    const x=X(i);
    body+=line(x,Y(hi),x,Y(lo),color,1.2)+rect(x-bar/2,Y(Math.max(o,c)),bar,Math.max(1.2,Math.abs(Y(c)-Y(o))),color);
    if(!div)body+=rect(x-bar/2,F(v),bar,Math.max(.8,F(0)-F(v)),v>=2?gold:"#94afc5");
    if([0,t,r.length-1].includes(i))body+=text(x,320,date.slice(5),i===t?ink:gray,i===0?"start":i===r.length-1?"end":"middle",12,i===t?650:400);
  }
  for(const [i,x,price,title] of [[a,x1,px1,label1],[b,x2,px2,label2]]){
    body+=line(X(i),38,X(i),308,gold,1,"3 4");
    body+=line(x,28,X(i),38,gold,1)+rect(x-47,3,94,24,"#fff1d4",5)+text(x,15,title+fmt(price),gold,"middle",13,650);
    body+=dot(X(i),Y(price),gold);
  }
  if(div){
    const center=(X(t)+R)/2;
    body+=text(center,232,"截至信号日的两次低值",gray,"middle",13);
    body+=text(center,258,fmt(vals[e.i])+" → "+fmt(vals[e.j]),blue,"middle",15,650);
    body+=text(center,285,"绝对值缩小 "+pc(1-vals[e.j]/vals[e.i],1),ink,"middle",13);
    body+=line(u1,Y(px1),u2,Y(px2),gold,2,"5 3");
    body+=`<polyline points="${vals.map((v,i)=>X(i)+","+F(v)).join(" ")}" stroke="${blue}" fill="none" stroke-width="1.95" stroke-linejoin="round"/>`;
    body+=line(X(e.i),F(vals[e.i]),X(e.j),F(vals[e.j]),blue,2.5);
    body+=dot(X(e.i),F(vals[e.i]),blue)+dot(X(e.j),F(vals[e.j]),blue);
  }
  const intro=div?`两次低点 ${fmt(px1)} → ${fmt(px2)} 元，第二次收 ${fmt(r[b][4])} 元`:
    `普通提示次开 ${r[a][0]} · ${fmt(px1)} 元`;
  const note=div?`EFI13 低值 ${fmt(vals[e.i])} → ${fmt(vals[e.j])} 万元`:
    `${e.why==="high"?"等到放量卖点":e.why==="time"?"等到期满":"等到反向"}，${r[b][0]} · ${fmt(px2)} 元`;
  const footer=div?`次开 ${fmt(r[t+1][1])} 元，20 日后股价`:`晚 ${e.lag} 个交易日，卖价变化`;
  return `<div class="case"><h3>${e.name} ${e.code}　${e.date}</h3><p>${intro}<br>${note}</p><svg viewBox="0 0 ${w} ${h}" aria-label="前复权日线和${div?"EFI13":"量比"}">${body}</svg><div class="casefoot">${footer}　${gain(e.change)}</div></div>`;
}
function pair(k,id){$(id).innerHTML=D.cases[$(k).value].map(draw).join("")}
$("horizon").onclick=e=>{
  if(!e.target.dataset.h)return;
  h=+e.target.dataset.h;
  document.querySelectorAll("button[data-h]").forEach(b=>b.classList.toggle("active",Number(b.dataset.h)===h));
  data();
};
$("indicator").onchange=data;
$("pickDiv").onchange=()=>pair("pickDiv","compareDiv");
$("pickWait").onchange=()=>pair("pickWait","compareWait");
data();$("pickDiv").onchange();$("pickWait").onchange();
