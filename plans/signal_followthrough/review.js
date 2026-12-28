const params=new URLSearchParams(location.search);
let collection=null,chosen=[],run=0,candleMode=true;
const cache=new Map();
const date=t=>D.dates[t]||"—";
const indexPrice=(a)=>100*(a.side===1?(a.net+1)*1.001/.999:(.999-a.net)/1.001);
function get(code){
 if(!cache.has(code)){
   const a=D.series[code],bin=Uint8Array.from(atob(a[3]),v=>v.charCodeAt(0));
   if(cache.size>8)cache.delete(cache.keys().next().value);
   cache.set(code,new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).json().then(data=>{
     const v=new Float32Array(Uint8Array.from(atob(data.prices),c=>c.charCodeAt(0)).buffer);
     const records=data.rows.map((r,k)=>({...Object.fromEntries(D.fields.map((f,j)=>[f,r[j]])),opening:data.op[k]}));
     const raw=new DataView(Uint8Array.from(atob(data.candles),c=>c.charCodeAt(0)).buffer);
     if(raw.byteLength!==data.indices.length*32)throw Error("OHLC 存档长度异常");
     const cells=new Map(data.indices.map((t,j)=>[t,32*j]));
     const readBar=t=>{
       const i=cells.get(t);if(i==null)return null;
       const unit=k=>raw.getUint32(i+k,true)/100;
       return {o:unit(0),h:unit(4),l:unit(8),c:unit(12),ema:unit(16)/100,
               flag:raw.getUint32(i+20,true),vol:raw.getFloat64(i+24,true)};
     };
     return {symbol:a[0]+"　"+a[1],clean:a[2],records,readBar,prices:new Map(data.indices.map((t,j)=>[t,v[j]]))};
   }))
 }
 return cache.get(code)
}
function drawLine(a,b){
 const values=Array.from({length:60},(_,j)=>100*(collection.prices.get(a.entry+j)||0)/a.opening);
 const linePrice=a.side===1?100*1.001/.999:100*.999/1.001;
 const list=[100,linePrice,...values.filter(t=>t>0),...[a,b].filter(r=>r&&r.mark-r.entry<60).map(indexPrice)];
 const hi=Math.max(...list)*1.045,lo=Math.min(...list)*.94;
 const X=d=>76+d*16.93,Y=y=>46+230*(hi-y)/(hi-lo);
 let g=text(73,24,"原股收盘 · 开仓 = 100",ink)+text(395,24,"深蓝 · 原基准",blue)+text(714,24,"橙色 · 所选退出",orange);
 for(let i=0;i<=4;i++){
  const v=lo+(hi-lo)*i/4;
  g+=line(70,Y(v),1109,Y(v))+text(59,Y(v)+4,val(v,1),ink,"end")
 }
 g+=line(70,Y(linePrice),1109,Y(linePrice),ink,1,"5 5");
 let series=[[X(0),Y(100)]];
 const flush=()=>{if(series.length>=2)g+=path(series,teal,2.3);series=[]};
 values.forEach((p,j)=>{if(p>0)series.push([X(j+1),Y(p)]);else flush()});flush();
 g+=dot(X(0),Y(100),ink,5);
 for(const [r,c] of [[b,blue],[a,orange]]){
   if(!r||r.mark-r.entry>=60)continue;
   const x=X(r.mark-r.entry+1);g+=line(x,40,x,279,c,1.4,"3 3")+dot(x,Y(indexPrice(r)),c,c===blue?7:4.5)
 }
 const rule=D.keys[a.key];
 const first=rule.startsWith("recover")?19:rule.startsWith("r30_")?29:null;
 if(first&&values[first-1]){
  g+=line(X(first),40,X(first),279,"#8d65ba",1.2,"6 4")+text(X(first)-7,40,"D"+first+" 判断","#7d53a1","end");
 }
 for(const d of [1,10,20,30,40,50,60]){
  const label=date(a.entry+d-1);
  g+=text(X(d),303,"D"+d,ink,"middle")+text(X(d),325,label==="—"?"":label.slice(5),ink,"middle");
 }
 $("stockChart").innerHTML=g+'<path id="cursor" stroke="#475866" stroke-dasharray="3 3"/>';
 function show(t){$("cursor").setAttribute("d","M"+X(t)+" 40V280");$("hint").textContent=date(a.entry+t-1)+"　D"+t+(values[t-1]>0?"　收盘折合 "+val(values[t-1])+"　相对开仓 "+pct(values[t-1]/100-1):"　暂无有效收盘价")}
 $("stockChart").onpointermove=e=>{const r=$("stockChart").getBoundingClientRect();show(Math.min(60,Math.max(1,Math.round(((e.clientX-r.left)*1130/r.width-76)/16.93))))};
 show(Math.min(60,a.mark-a.entry+1))
}
function contextFor(a){
 const pending=a.status_name!=="已平仓";
 const first=Math.max(0,a.entry-20),last=Math.min(D.dates.length-1,a.mark+(pending?0:20));
 const q=collection.readBar(a.mark);
 const anchor=q.c/collection.prices.get(a.mark);
 const buy=a.entry-first,sale=a.mark-first;
 const candles=[];
 let isolated=false,clipped=false;
 for(let t=first;t<=last;t++){
   const raw=collection.readBar(t);
   if(raw?.flag&32){
     if(t<a.entry)clipped=true;
     if(t>a.mark)isolated=true;
   }
   if(t<a.entry&&(raw?.flag&32)){
     for(const c of candles)c.quote=false;
   }
   const close=collection.prices.get(t)*anchor;
   const bar={date:date(t),quote:!isolated&&close>0&&raw?.c>0};
   if(bar.quote){
    const factor=close/raw.c;
    Object.assign(bar,{o:raw.o*factor,h:raw.h*factor,l:raw.l*factor,c:close,vol:raw.vol,ema:raw.ema*factor,original:raw.c});
   }
   candles.push(bar);
 }
 const k=D.keys[a.key],day=k.startsWith("recover")?19:k.startsWith("r30_")?29:null;
 const entryPrice=a.opening*anchor,exitPrice=a.style==="open"?q.o:q.c;
 return {bars:candles,entryPrice,exitPrice,exit_style:a.style,buy,sale,pending,isolated,clipped,
         decisionIndex:day==null?null:buy+day-1};
}
function draw(a,b){
 const model=contextFor(a),svg=$("stockChart"),short=a.side<0;
 $("candleView").classList.toggle("on",candleMode);$("lineView").classList.toggle("on",!candleMode);
 $("chartWrap").scrollLeft=0;
 if(candleMode){
   const fig=candlePanel(model,{short,pending:model.pending,missingLabel:"缺"});
   svg.setAttribute("viewBox","0 0 "+fig.width+" "+fig.height);
   svg.style.minWidth=(fig.width>1140?fig.width:850)+"px";
   svg.innerHTML=fig.svg+'<path id="khair" stroke="#304b63" opacity=".72" stroke-dasharray="4 4"/>';
   const seen=j=>{
     const z=model.bars[j];
     $("khair").setAttribute("d","M"+fig.x(j)+" 92V473");
     $("hint").textContent=z.date+(z.quote?"　开 "+val(z.o)+"　高 "+val(z.h)+"　低 "+val(z.l)+"　收 "+val(z.c)+"　原始收盘 "+val(z.original)+" 元　量 "+val(z.vol/1e4,2)+" 万股"+(z.ema>0?"　EMA26 "+val(z.ema):""):"　没有有效报价");
   };
   svg.onpointermove=event=>{const r=svg.getBoundingClientRect();seen(fig.nearest((event.clientX-r.left)*fig.width/r.width))};
   svg.onpointerleave=()=>seen(model.sale);seen(model.sale);
   $("chartName").textContent="日 K 与成交量 · "+model.bars[0].date+" 至 "+model.bars.at(-1).date;
   $("chartGuide").textContent="前复权图以退出或估值日为价格锚点。红涨绿跌，灰条为缺报或隔离，量柱按实际股数。"+(model.pending?"目前只有估值，未当成实际退出。":"橙色虚线为退出价，后面三个橙点标出第 5、10、20 个交易日收盘。");
 }else{
   svg.style.minWidth="820px";svg.setAttribute("viewBox","0 0 1130 348");svg.onpointerleave=null;
   $("chartName").textContent="收盘折线 · 原股方向";
   $("chartGuide").textContent="开仓价为 100，虚线是扣费保本价，橙点为所选规则，蓝点为原基准。显示开仓后至多 60 个交易日。";
   drawLine(a,b);
 }
 $("postHead").textContent=model.pending?"尚未退出，卖后表现留空":(short?"回补后":"卖出后")+"，相对 "+val(model.exitPrice)+" 元的股价涨跌";
 $("nextDays").innerHTML=model.pending?"":[5,10,20].map(h=>{
    const change=a["f"+h],stamp=date(a.mark+h);
    return "<div><b>第 "+h+" 日　"+stamp+"</b>"+(change==null?esc(a["state"+h]):pl(change)+"　收 "+val((1+change)*model.exitPrice)+" 元")+"</div>";
 }).join("");
 const after=model.bars.slice(model.sale+1).filter(x=>x.quote);
 let remark="";
 if(!model.pending&&after.length&&model.bars.length-model.sale-1===20&&!model.isolated){
  const h=after.reduce((x,y)=>x.h>y.h?x:y),l=after.reduce((x,y)=>x.l<y.l?x:y);
  remark="之后 20 个交易日内的有效报价中，最高 "+val(h.h)+" 元（"+h.date+"，"+pct(h.h/model.exitPrice-1)+"），最低 "+val(l.l)+" 元（"+l.date+"，"+pct(l.l/model.exitPrice-1)+"）。";
 }
 if(model.isolated||model.clipped)remark+=" 跨复权断点的行情已留空。";
 if(!model.pending&&a.jump20&&!a.jump)remark+=" 卖后区间出现异常跳价，需核实公司行为。";
 $("extremes").textContent=remark;
 const group=D.post.filter(z=>z.key===D.keys[a.key]);
 const reasonStats=D.reasonStats.filter(z=>z.key===D.keys[a.key]&&z.h===20);
 table("groupReasons",["退出原因","可计价 / 已退出","交易平均净收益","后来下跌","涨跌中位数","卖后平均涨跌","退出日等权"],
   reasonStats.map(z=>[z.why,num(z.n)+" / "+num(z.closed),pl(z.pnl),pct(z.down),pl(z.median),pl(z.mean),pl(z.by_date)]));
 table("groupStats",["退出后","可计价 / 已退出","后来下跌","后来上涨","涨跌中位数","按交易平均","退出日等权"],
   group.map(z=>[z.h+" 日",num(z.trades)+" / "+num(z.closed),pct(z.down),pct(z.up),pl(z.median),pl(z.price),pl(z.by_date)]));
}
function render(){
 const pos=+$("date").value,a=chosen[pos];if(!a)return;
 const peers=collection.records.filter(z=>z.side===a.side&&z.entry===a.entry);
 const baseline=a.side===1?"L20":"S60";
 const b=peers.find(z=>D.keys[z.key]===baseline);
 const term=D.keys[a.key];
 $("content").hidden=false;
 $("caption").textContent=collection.symbol+"　"+date(a.entry)+" 开"+(a.side===1?"多":"空");
 $("method").textContent=D.labels[term];
 $("cards").innerHTML=card("本笔净收益",pl(a.net),a.status_name)+
  card("原基准",b?pl(b.net):"—",b?D.labels[baseline]:"没有同日开仓")+
  card("相差百分点",b?pts(a.net-b.net):"—",a.days+" 个交易日")+
  card("持有期间最大亏损",pct(a.mae),"单笔回撤 "+pct(a.dd));
 const ext=term.startsWith("recover")||term.startsWith("r30_");
 let why="";
 if(ext){
  const test=term.startsWith("r30_")?29:19,late=Number(term.slice(-2));
  const decision=a.entry+test-1,ok=collection.prices.get(decision);
  if(decision<a.mark){
   why="第 "+test+" 日（"+date(decision)+"）"+(ok?"收盘扣费后 "+pct(ok/a.opening*.999/1.001-1):"缺报价")+"，";
   if(a.extend){
    why+="允许等至第 "+late+" 日。";
    if(a.exit==="达到收盘线"&&a.status_name==="已平仓")why+=date(a.mark-a.wait-1)+" 收盘达到扣费保本线，次开尝试卖出。";
    else if(a.exit==="预定时间")why+="延长期间没有提前退出，按最终期限处理。";
   }else if(a.exit==="预定时间")why+="按原第 "+(test+1)+" 日收盘退出。";
   else why+="未启动延期。";
  }
 }
 $("result").textContent=date(a.entry-1)+" 收盘提示。"+why+date(a.mark)+" "+a.status_name+"，"+a.exit+"。"+(a.wait?"退出受阻 "+a.wait+" 个市场日。":"")+(a.stale?"末价滞后 "+a.stale+" 日。":"");
 const warn=[];
 if(a.side<0)warn.push("按名义金额观察空单，没有模拟真实借券与强制平仓。");
 if(!collection.clean)warn.push("本地股本变迁表缺档，需要进一步核实复权。");
 if(a.jump)warn.push("这段行情存在异常跳价。");
 if(!candleMode&&a.mark-a.entry>=60)warn.push("由于受阻，实际退出或计价超出折线图中 60 个市场日。");
 $("caution").textContent=warn.join(" ");$("caution").hidden=warn.length===0;
 const row=r=>[date(r.mark),r.status_name,r.exit,r.days,pl(r.net),pct(r.mae),r.wait,pl(r.f20)];
 table("history",["信号日","开仓日","退出或计价","状态","原因","占用日数","净收益","最大亏损","受阻日","退出后20日"],chosen.map((z,j)=>['<button data-index="'+j+'">'+date(z.entry-1)+'</button>',date(z.entry),...row(z)]),pos);
 table("peers",["规则","退出或计价","状态","原因","占用日数","净收益","最大亏损","受阻日","退出后20日"],
 peers.map(z=>['<button data-other="'+z.key+'">'+esc(D.labels[D.keys[z.key]])+'</button>',...row(z)]),peers.indexOf(a));
 draw(a,b)
}
async function choose(dt){
 const id=++run,code=$("symbol").value;
 $("content").hidden=true;$("history").replaceChildren();$("date").replaceChildren();chosen=[];
 if(!D.series[code]){$("msg").textContent="没有该股号的逐笔记录。请检查六位代码。";return}
 try{
   const next=await get(code);if(id!==run)return;
   collection=next;
   chosen=next.records.filter(z=>D.keys[z.key]===$("rule").value).sort((a,b)=>b.entry-a.entry);
   if(!chosen.length){$("msg").textContent="该股在当前规则下没有可计价记录。尝试切换方向或规则。";return}
   $("msg").textContent=next.symbol+"　"+chosen.length+" 笔可计价记录。按日期点击复盘。";
   chosen.forEach((z,j)=>opt("date",j,date(z.entry-1)+" · "+z.status_name));
   const prefer=chosen.findIndex(z=>date(z.entry-1)===dt);
   $("date").value=Math.max(0,prefer);
   render()
 }catch(e){$("msg").textContent="请使用新版 Edge 或 Chrome 读取本地图表。"+e.message;throw e}
}
D.keys.forEach(k=>opt("rule",k,D.labels[k]));
$("rule").value=D.keys.includes(params.get("key"))?params.get("key"):"r30_50";
$("candleView").onclick=()=>{candleMode=true;render()};
$("lineView").onclick=()=>{candleMode=false;render()};
if(/^\d{6}$/.test(params.get("symbol")||""))$("symbol").value=params.get("symbol");
$("date").onchange=render;$("go").onclick=()=>choose();
$("symbol").onkeydown=e=>{if(e.key==="Enter")choose()};
$("symbol").oninput=()=>{if($("symbol").value.length===6)choose()};
$("rule").onchange=()=>choose(date((chosen[+$("date").value]?.entry||0)-1));
document.addEventListener("click",e=>{
 const btn=e.target.closest("button");if(!btn)return;
 const a=btn.dataset;
 if(a.code){$("symbol").value=a.code;$("rule").value=a.key;choose(a.day)}
 if(a.index!=null){$("date").value=a.index;render()}
 if(a.other!=null){const entry=chosen[+$("date").value].entry;$("rule").value=D.keys[+a.other];choose(date(entry-1))}
});
choose(params.get("date")||($("symbol").value==="002230"?($("rule").value==="r30_50"?"2015-08-27":"2016-01-08"):null));
