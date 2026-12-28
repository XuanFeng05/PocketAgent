function example(){
  const e=D.cases[Number($("sampleCase").value)||0],a=e.rows;
  $("caseName").textContent=`${e.name}　${e.symbol} · ${e.date}`;
  $("caseTag").textContent=e.title;
  const prior=a.slice(10,13),link=k=>prior.map(z=>fmt(z[k])).join(" → ");
  $("caseHead").textContent=`三个收盘价　${link(4)} 元　　 EFI2　${link(5)} 万元`;
  const compact=$("priceFig").clientWidth<650,w=compact?420:1000,h=compact?440:416;
  const left=compact?52:73,right=w-15,dx=(right-left)/a.length,x=i=>left+dx*(i+.5);
  const bottom=compact?194:179,pmin=Math.min(...a.map(z=>z[3])),pmax=Math.max(...a.map(z=>z[2]));
  const y=p=>bottom-(bottom-41)*(p-pmin)/(pmax-pmin);
  const vm=Math.max(...a.map(z=>z[6])),volumeBase=bottom+58;
  const emax=Math.max(0,...a.map(z=>z[5])),emin=Math.min(0,...a.map(z=>z[5]));
  const ey=v=>h-35-(v-emin)/(emax-emin)*(h-35-volumeBase-37);
  let b=rect(x(10)-dx/2,26,dx*3,h-52,"#fff2d9")+rect(x(13)-dx/2,26,right-x(13)+dx/2,h-52,"#f4f9fc");
  b+=txt(left,12,"前复权日 K",ink,13,"start",true)+txt(x(11.5),12,"信号", "#8e5602",13,"middle",true)+txt(right,12,"次开后 20 个交易日",blue,13,"end",true);
  for(let i=0;i<4;i++){
    const v=pmin+i*(pmax-pmin)/3;
    b+=line(left,y(v),right,y(v))+txt(left-6,y(v),fmt(v),undefined,compact?11:12,"end");
  }
  b+=line(left,volumeBase,right,volumeBase)+txt(left-5,volumeBase-25,"成交量",ink,12,"end");
  b+=txt(left-6,volumeBase+22,"EFI2",blue,13,"end",true);
  for(const v of [emin,0,emax]){
    if(v!==0&&Math.abs(ey(v)-ey(0))<18)continue;
    b+=line(left,ey(v),right,ey(v),v===0?"#73909e":"#e2e8ec",v===0?1.6:1,v===0?"5 3":"")+
       txt(left-6,ey(v),fmt(v,0),undefined,compact?10:12,"end");
  }
  let path="";
  a.forEach((z,i)=>{
    const [day,o,hi,lo,c,f,v]=z,col=c>o?red:c<o?green:"#546c7d",barWidth=Math.min(dx*.6,14);
    const center=x(i);
    b+=line(center,y(hi),center,y(lo),col,1.3)+rect(center-barWidth/2,y(Math.max(o,c)),barWidth,Math.max(1.6,Math.abs(y(o)-y(c))),col);
    b+=rect(center-barWidth/2,volumeBase-v/vm*38,barWidth,v/vm*38,col+"96");
    if(i>=10&&i<=12)b+=dot(center,y(c),ink,compact?3.2:4);
    if((compact?[0,12,22,32]:[0,5,12,17,22,27,32]).includes(i)){
      b+=txt(center,h-11,day.slice(5),i===12?"#8e5602":undefined,12,i===0?"start":i===32?"end":"middle",i===12);
    }
    path+=(i?"L":"M")+center+" "+ey(f)+" ";
  });
  const step=x(12)+dx/2;
  b+=line(step,25,step,h-25,"#bb7a13",1.3,"4 3");
  b+=`<path d="${path}" stroke="${blue}" stroke-width="2.2" stroke-linejoin="round" fill="none"/>`;
  b+=`<polyline points="${[10,11,12].map(i=>x(i)+","+ey(a[i][5])).join(' ')}" stroke="#cc7400" stroke-width="3" fill="none"/>`;
  for(const i of [10,11,12])b+=dot(x(i),ey(a[i][5]),"#b96700",compact?3.6:4.7);
  b+=dot(x(13),y(a[13][1]),blue,4.5);
  $("priceFig").innerHTML=svg(w,h,b);
  $("caseFoot").innerHTML=`<div><strong>${e.side>0?"水下连升":"水上连降"}，今天距离为昨天的 ${pc(e.ratio)}</strong>收盘确认。${a[13][0]} 开盘 ${fmt(a[13][1])} 元</div>
  <div><strong>此后股价变化</strong>${[5,10,20].map((n,i)=>`<span class="${e.forward[i]>0?'up':'down'}">${n} 日 ${pp(e.forward[i])}%</span>`).join("　")}</div>`;
}
for(const id of ["sides","horizon"]){
  $(id).onclick=e=>{
    const btn=e.target.closest("button");if(!btn)return;
    $(id).querySelectorAll("button").forEach(b=>b.classList.toggle("on",b===btn));
    if(id==="sides")side=+btn.dataset.s;else horizon=+btn.dataset.h;
    render()
  };
}
$("sampleCase").innerHTML=D.cases.map((c,i)=>`<option value="${i}">${c.name} · ${c.side>0?"水下":"水上"} · ${c.date}</option>`).join("");
$("sampleCase").onchange=example;
window.addEventListener("resize",()=>{forest();example()});
render();example();
