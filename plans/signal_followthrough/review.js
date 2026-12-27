const params=new URLSearchParams(location.search);
let collection=null,chosen=[],run=0;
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
     return {symbol:a[0]+"　"+a[1],clean:a[2],records,prices:new Map(data.indices.map((t,j)=>[t,v[j]]))};
   }))
 }
 return cache.get(code)
}
function draw(a,b){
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
 $("result").textContent=date(a.entry-1)+" 收盘提示。"+(ext?(a.extend?"当时未回本，启动延长观察。":"未启动延长观察。"):"")+date(a.mark)+" "+a.status_name+"，"+a.exit+"。"+(a.wait?"退出受阻 "+a.wait+" 个市场日。":"")+(a.stale?"末价滞后 "+a.stale+" 日。":"");
 const warn=[];
 if(a.side<0)warn.push("按名义金额观察空单，没有模拟真实借券与强制平仓。");
 if(!collection.clean)warn.push("本地股本变迁表缺档，需要进一步核实复权。");
 if(a.jump)warn.push("这段行情存在异常跳价。");
 if(a.mark-a.entry>=60)warn.push("由于受阻，实际退出或计价超出图中 60 个市场日。");
 $("caution").textContent=warn.join(" ");$("caution").hidden=warn.length===0;
 const row=r=>[date(r.mark),r.status_name,r.exit,r.days,pl(r.net),pct(r.mae),r.wait];
 table("history",["信号日","开仓日","退出或计价","状态","原因","占用日数","净收益","最大亏损","受阻日"],chosen.map((z,j)=>['<button data-index="'+j+'">'+date(z.entry-1)+'</button>',date(z.entry),...row(z)]),pos);
 table("peers",["规则","退出或计价","状态","原因","占用日数","净收益","最大亏损","受阻日"],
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
$("rule").value=D.keys.includes(params.get("key"))?params.get("key"):"recover0_60";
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
choose(params.get("date")||($("symbol").value==="002230"?"2016-01-08":null));
