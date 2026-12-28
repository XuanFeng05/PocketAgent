/* Indexed per trading session, with a vertical marker on the actual fill.
   Ex-date adjustments apply to the whole OHLC bar. Neutral blank sessions stay empty. */
function candlePanel(model,settings={}){
 const bars=model.bars, buy=model.buy,sell=model.sale;
 const W=Math.max(1140,bars.length*10+98),left=74,right=W-24,top=94,bottom=383,v0=405,v1=472,axis=501;
 const step=(right-left)/bars.length,x=i=>left+(i+.5)*step;
 const ink="#132f40",muted="#536d7c",orange="#b44d12",blue="#1656ad",purple="#7247b6";
 const up="#d3423d",down="#00816b",ema="#7f91a6",line="#718896";
 const pos=bars.filter(z=>z.quote);
 const vals=pos.flatMap(z=>[z.l,z.h,...(z.ema>0?[z.ema]:[])]);
 vals.push(model.entryPrice,model.exitPrice);
 const min=Math.min(...vals),max=Math.max(...vals);
 const scale=Math.max(max-min,max*.04);
 const low=Math.max(0,min-scale*.075),high=max+scale*.085;
 const y=v=>top+(high-v)/(high-low)*(bottom-top);
 const volume=Math.max(1,...pos.map(z=>z.vol||0));
 const p=n=>n.toFixed(2),pct=n=>(n>0?"+":"")+p(n*100)+"%";
 const money=v=>v>=0?up:down;
 const safe=s=>String(s??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
 const tx=(a,b,v,color=ink,fs=16,anchor="start",fw=500)=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'" fill="'+color+'" font-size="'+fs+'" font-weight="'+fw+'">'+safe(v)+'</text>';
 const ln=(a,b,c,d,color,width=1,dash="")=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>';
 const rect=(a,b,w,h,color,rx=0)=>'<rect x="'+a+'" y="'+b+'" width="'+w+'" height="'+h+'" rx="'+rx+'" fill="'+color+'"/>';
 const point=(a,b,color,r=5)=>'<circle cx="'+a+'" cy="'+b+'" r="'+r+'" stroke="white" stroke-width="1.7" fill="'+color+'"/>';
 const md=s=>s?s.slice(5).replace("-","/"):"";
 let s=rect(0,0,W,518,"white");
 const preEnd=x(buy)-step/2,afterStart=x(sell)+step/2;
 const phases=[
  [left,preEnd,settings.short?"开空前":"买入前",buy,"#f4f6f8",muted],
   [preEnd,afterStart,settings.short?"模拟空单":"模拟持有",sell-buy+1,"#eff6ff",blue],
   [afterStart,right,settings.short?"回补后":"卖出后",bars.length-sell-1,"#fff6e8",orange]];
 for(const [a,b,label,n,col,fg] of phases){
   if(b<=a)continue;
   s+=rect(a,8,b-a,v1-8,col);
   if(b-a>110)s+=tx((a+b)/2,34,label+(label.startsWith("模拟")?"":" "+n+" 日"),fg,17,"middle",650);
 }
 for(let j=0;j<=4;j++){
   const val=low+(high-low)*(.06+.22*j);
   s+=ln(left,y(val),right,y(val),"#d7e1e7",1);
   s+=tx(left-10,y(val)+5,p(val),muted,15,"end");
 }
 s+=tx(15,80,"元",muted,14);
 const volUnit=volume>=100000000?1e8:1e4;
 s+=ln(left,v0-7,right,v0-7,"#ccd8df")+ln(left,v1,right,v1,"#cbd8de");
 s+=tx(left-9,v0+9,(volume/volUnit).toFixed(volUnit===1e8?1:0),muted,13,"end");
 s+=tx(left-9,v0+34,"成交量",muted,14,"end")+tx(left-9,v0+55,volUnit===1e8?"亿股":"万股",muted,13,"end");
 s+=ln(x(buy),87,x(buy),v1,blue,1.3,"4 4");
 s+=ln(x(sell),87,x(sell),v1,orange,1.3,"4 4");
 if(!settings.pending)s+=ln(x(sell),y(model.exitPrice),right,y(model.exitPrice),orange,1.7,"5 4");
 let path="",gap=true;
 const bw=Math.max(.65,Math.min(11,step*.68));
 bars.forEach((z,i)=>{
   const a=x(i);
   if(!z.quote){
     gap=true;
     s+=rect(a-step*.43,top,step*.86,v1-top,"#dce4e9");
     if(!i||bars[i-1].quote)s+=tx(a,v0-15,settings.missingLabel||"停",muted,14,"middle",650);
     return;
   }
   const col=z.c>z.o?up:z.c<z.o?down:"#617582";
   s+=ln(a,y(z.h),a,y(z.l),col,Math.min(1.65,bw*.5));
   const hh=Math.max(1.8,Math.abs(y(z.o)-y(z.c)));
   s+=rect(a-bw/2,(y(z.o)+y(z.c)-hh)/2,bw,hh,col);
   if(z.vol>0){
    const vh=(v1-v0)*z.vol/volume;
    s+=rect(a-bw/2,v1-vh,bw,vh,col+"bc");
   }
   if(z.ema>0){path+=(gap?"M":"L")+a.toFixed(2)+" "+y(z.ema).toFixed(2);gap=false}else gap=true;
 });
 if(path)s+='<path d="'+path+'" stroke="'+ema+'" stroke-width="1.9" stroke-linejoin="round" fill="none"/>';
 const showPosition=(j,price,title,color)=>{
   const a=x(j),b=y(price);
   let xx=Math.min(right-221,Math.max(left,a-110));
   if(step*(sell-buy)<230)xx=j===buy?Math.max(left,Math.min(a-211,(a+x(sell))/2-225)):Math.min(right-220,Math.max(a-10,(a+x(buy))/2+5));
   if(step*(sell-buy)<230&&j===sell)xx=Math.min(right-220,Math.max(left+226,xx));
   if(step*(sell-buy)<230&&j===buy)xx=Math.max(left,Math.min(right-447,xx));
   s+=ln(xx+110,81,a,93,color,1.6)+ln(a,93,a,b-10,color,1.6)+point(a,b,color,6.1);
   s+='<path d="M '+(a-5)+' '+(b-16)+'h10l-5 7z" fill="'+color+'"/>';
   s+=rect(xx,46,220,35,color,6)+tx(xx+110,70,title,color==="#fff"?ink:"white",17,"middle",650);
 };
 showPosition(buy,model.entryPrice,(settings.short?"开空":"买入")+" "+md(bars[buy].date)+" 开 "+p(model.entryPrice),blue);
 showPosition(sell,model.exitPrice,(settings.pending?"估值":settings.short?"回补":"卖出")+" "+md(bars[sell].date)+(model.exit_style==="open"?" 开 ":" 收 ")+p(model.exitPrice),orange);
 const ref=model.decisionIndex;
 if(Number.isInteger(ref)&&bars[ref]?.quote&&ref>buy&&ref<sell){
  const a=x(ref),b=y(bars[ref].c),label="第 "+(ref-buy+1)+" 日";
  s+='<path fill="'+purple+'" d="M '+a+' '+(b-6)+'l6 6 -6 6 -6 -6z" stroke="#fff" stroke-width="1"/>';
  s+=ln(a,b+7,a,bottom+3,purple,1.25,"2 3")+ln(a,bottom+3,a-9,bottom+3,purple,1.3);
  s+=tx(a-13,bottom+8,label,purple,15,"end",700);
 }
 for(const n of [5,10,20]){
   const j=sell+n;
   if(settings.pending||!bars[j]?.quote)continue;
   s+=point(x(j),y(bars[j].c),orange,4.7);
   s+=tx(x(j),axis,"+"+n,orange,16,"middle",700);
 }
 const ticks=[0,buy,Math.round((buy+sell)*.5),sell];
 if(buy>17)ticks.splice(1,0,Math.floor(buy/2));
 let last=-120;
 for(const i of ticks){
   if(!bars[i]||x(i)-last<65||(i!==sell&&Math.abs(x(i)-x(sell))<68))continue;
   const a=i===sell?"end":i===0?"start":"middle";
   s+=tx(x(i),axis,md(bars[i].date),i===buy?blue:i===sell?orange:muted,15,a,600);
   last=x(i);
 }
 return {svg:s,width:W,height:518,nearest:axisX=>Math.min(bars.length-1,Math.max(0,Math.floor((axisX-left)/step))),x};
}
if(typeof module!=="undefined")module.exports={candlePanel};
