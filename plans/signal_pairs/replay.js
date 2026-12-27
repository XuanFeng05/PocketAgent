const query=new URLSearchParams(location.search);
let mode=["long","short","switch"].includes(query.get("mode"))?query.get("mode"):"long";
let active=null,rows=[],turn=0;
const day=t=>D.calendar[t-D.lo]||"—";
const dir=v=>v>0?"多":"空";
const longCol="#007966",shortCol="#bd5330";
const cache=new Map();
function decode(code){
 if(!cache.has(code)){
   if(cache.size>18)cache.delete(cache.keys().next().value);
   const x=D.symbols[code];
   const bytes=Uint8Array.from(atob(x[3]),c=>c.charCodeAt(0));
   const value=new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).text().then(s=>{
     const d=JSON.parse(s);
     const t=d.trades.map((r,i)=>({...Object.fromEntries(D.cols.map((k,j)=>[k,r[j]])),open:d.price[i]}));
     const px=new Float32Array(Uint8Array.from(atob(d.px),c=>c.charCodeAt(0)).buffer);
     return {name:x[0]+"　"+x[1],meta:x[2],trades:t,px,events:d.events};
   });
   cache.set(code,value)
 }
 return cache.get(code);
}
const rule=()=>+$("rule").value;
function ord(a){
 if(a.status==="复权隔离")return "复权隔离";
 if(a.status!=="已平仓")return "期末估值";
 return "平"+dir(a.side);
}
function notes(a){
 const v=active.events.filter(([d,mask])=>d>=a.entry&&d<a.stop&&(mask&(a.side===1?1:2)));
 if(v.length!==a.repeat)throw Error("重复信号数与记录不符");
 return v;
}
function nextTrade(a){
 return active.trades.find(x=>x.rule===a.rule&&x.side!==a.side&&x.entry===a.stop&&a.status==="已平仓"&&a.style==="开盘");
}
function draw(a,repeats){
 const end=a.status==="复权隔离"?a.mark-1:a.mark;
 const size=Math.max(1,end-a.entry);
 const x=t=>90+(t-a.entry)*962/size;
 const prices=[];
 for(let t=a.entry;t<=end;t++){
   if(a.status==="已平仓"&&a.style==="开盘"&&t===a.mark)break;
   const px=active.px[t-D.lo];
   if(px>0)prices.push([t,px/a.open*100]);
 }
 const terminal=a.net==null?null:100*(a.side===1?(1+a.net)*1.001/.999:(.999-a.net)/1.001);
 if(terminal!==null)prices.push([a.mark,terminal]);
 const values=[100,...prices.map(s=>s[1])].map(v=>Math.log(v));
 const top=Math.max(...values)+.055,bottom=Math.min(...values)-.055;
 const y=v=>44+245*(top-Math.log(v))/(top-bottom);
 let g=text(78,22,"原股价格 · 开仓 = 100",ink)+text(356,22,"同向重复 "+a.repeat+" 次",ink)+text(1051,22,a.status,ink,"end");
 for(let i=0;i<=4;i++){
  const v=Math.exp(bottom+(top-bottom)*i/4);
  g+=line(80,y(v),1060,y(v))+text(70,y(v)+4,val(v,1),ink,"end");
 }
 g+=line(80,y(100),1060,y(100),ink,1,"4 5");
 const curve=[[x(a.entry),y(100)],...prices.map(([d,p])=>[x(d),y(p)])];
 g+=path(curve,blue,2);
 for(const [t] of repeats){
  const v=active.px[t-D.lo]/a.open*100;
  if(v>0)g+='<g><title>'+day(t)+' 重复，不加仓</title>'+dot(x(t),y(v),"#8493a2",4.2)+"</g>";
 }
 g+=dot(x(a.entry),y(100),a.side>0?longCol:shortCol,6)+text(x(a.entry)+6,y(100)-12,"开"+dir(a.side),ink);
 if(terminal!=null){
  g+=dot(x(end),y(terminal),orange,6);
  g+=text(x(end)-7,y(terminal)-11,ord(a)+" "+val(terminal,1),orange,"end");
 }
 for(let i=0;i<=Math.min(size,6);i++){
  const dt=a.entry+Math.round(i*size/Math.min(size,6));
  g+=text(x(dt),321,day(dt),ink,"middle",12)
 }
 g+=text(80,355,"蓝线 · 原股走势　　灰点 · 相同方向提示　　橙点 · 模拟退出或末价估值",ink);
 $("price").innerHTML=g+'<path id="cursor" stroke="#385465" stroke-dasharray="4 5"/>';
 function show(t){
  const value=t===end&&a.style==="开盘"?terminal:active.px[t-D.lo]/a.open*100;
  $("hover").textContent=day(t)+"　"+(value>0?(t===end&&a.style==="开盘"?"退出开盘":"日收盘")+" 折合 "+val(value)+"，相对开仓涨跌 "+pct(value/100-1):"无有效报价。");
  $("cursor").setAttribute("d","M"+x(t)+" 37V295");
 }
 $("price").onpointermove=e=>{
   const b=$("price").getBoundingClientRect();
   show(Math.min(end,Math.max(a.entry,a.entry+Math.round(((e.clientX-b.left)*1120/b.width-90)*size/962))));
 };
 show(end)
}
function display(){
 if(!active||!rows.length)return;
 const i=+$("entry").value,a=rows[i],extra=notes(a);
 const change=mode==="switch"?nextTrade(a):null;
 $("content").hidden=false;
 $("caption").textContent=active.name+"　·　"+day(a.entry)+" 开"+dir(a.side);
 $("tag").textContent=D.labels[a.rule];
 $("cards").innerHTML=card("开仓方向","开"+dir(a.side),day(a.signal)+" 提示")+
   card("扣费净收益",pl(a.net),a.status)+card("占用交易日",num(a.days),a.style+" · "+day(a.mark))+
   card("忽略同向提示",a.repeat+" 次",a.repeat?"保持原开仓价":"没有重复");
 $("message").textContent=day(a.signal)+" 确认看"+dir(a.side)+"，"+day(a.entry)+" 开盘入场。"+
   (a.opposite>=0?day(a.opposite)+" 收盘出现反向提示。":"")+
   (a.status==="已平仓"?day(a.mark)+" "+a.style+"因"+a.reason+"平仓。":a.status==="复权隔离"?"报价出现复权断点，隔离且不计入收益。":"未实际平仓，按 "+day(a.mark)+" 的收盘估值。")+
   (change?"同一开盘转为"+dir(change.side)+"单，两次操作分别计费。":"");
 const cautions=[];
 if(a.side<0)cautions.push("空单为名义模拟，不代表实际可以融券。股价上升时可能亏损超过 100%。");
 if(a.wait)cautions.push("退出受阻 "+a.wait+" 个市场日。");
 if(a.stale)cautions.push("末次报价已滞后 "+a.stale+" 个交易日。");
 if(a.jump)cautions.push("期间存在异常跳价，需核实公司行为或停复牌。");
 if(!active.meta)cautions.push("股本变迁表无此股资料，复权完整性存疑。");
 $("limit").textContent=cautions.join(" ");
 $("limit").hidden=!cautions.length;
 draw(a,extra);
 const timeline=[[day(a.signal),"收盘","看"+dir(a.side),"空仓或原方向已退出"],[day(a.entry),"开盘","开"+dir(a.side),"以开仓名义金额为基准"]];
 for(const [t] of extra)timeline.push([day(t),"收盘","重复看"+dir(a.side),"不加仓，不重设起点"]);
 if(a.opposite>=0)timeline.push([day(a.opposite),"收盘","反向提示","次一可成交开盘尝试退出"]);
 timeline.push([day(a.mark),a.style,ord(a),a.status==="已平仓"?a.reason:a.status]);
 if(change)timeline.push([day(a.mark),"开盘","开"+dir(change.side),"独立计算下一笔"]);
 table("timeline",["日期","时点","操作","处理"],timeline.sort((u,v)=>u[0].localeCompare(v[0])));
 table("list",["提示日","入场日","方向","平仓或估值日","状态","退出条件","天数","重复","净收益"],
   rows.map((r,j)=>['<button data-i="'+j+'">'+day(r.signal)+'</button>',day(r.entry),dir(r.side)+"单",day(r.mark),r.status,r.reason,num(r.days),r.repeat,pl(r.net)]),i);
}
async function lookup(){
 const id=++turn,c=$("stock").value.trim();
 active=null;rows=[];$("entry").replaceChildren();$("list").replaceChildren();$("content").hidden=true;
 for(const t of document.querySelectorAll("[data-mode]"))t.classList.toggle("on",t.dataset.mode===mode);
 if(!D.symbols[c]){$("notice").textContent="没有该代码的模拟开仓记录。请核对六位代码，或改查其他股票。";return}
 try{
  const a=await decode(c);
  if(id!==turn)return;
  active=a;
  rows=active.trades.filter(t=>t.rule===rule()&&(mode==="switch"||t.side===(mode==="long"?1:-1))).sort((a,b)=>b.entry-a.entry);
  for(const [i,t] of rows.entries())opt("entry",i,day(t.entry)+"　开"+dir(t.side)+"　"+t.status);
  $("notice").textContent=a.name+"　"+(rows.length?"显示 "+rows.length+" 笔。按开仓日从近到远，点击日期可逐笔核对。":"本方向没有开仓。可以切换方向或规则。");
  display();
 }catch(e){$("notice").textContent="请使用支持本地解压的新版 Edge 或 Chrome。"+e.message;throw e}
}
D.labels.forEach((v,i)=>opt("rule",i,v));
$("rule").value=Math.max(0,D.rule.indexOf(query.get("rule")));
if(/^\d{6}$/.test(query.get("symbol")||""))$("stock").value=query.get("symbol");
$("rule").onchange=$("lookup").onclick=lookup;
$("stock").onkeydown=e=>{if(e.key==="Enter")lookup()};
$("stock").oninput=()=>{if($("stock").value.length===6)lookup()};
$("entry").onchange=display;
document.addEventListener("click",e=>{
 const target=e.target.closest("button");if(!target)return;
 if(target.dataset.mode){mode=target.dataset.mode;lookup()}
 if(target.dataset.code){$("stock").value=target.dataset.code;if(target.dataset.code==="688256"){mode="short";$("rule").value=0}lookup()}
 if(target.dataset.i!=null){$("entry").value=target.dataset.i;display()}
});
lookup();
