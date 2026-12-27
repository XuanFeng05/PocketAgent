const C=D.config,K=C.before+C.after+1, params=new URLSearchParams(location.search);
const ids=new Map(D.stocks.map((s,j)=>[s.symbol.slice(0,6),j]));
const methods=["volume","mirror","inverse"];
const labels=["异常量超涨","原规则方向镜像","倒数图镜像"];
const byKey=methods.map(()=>new Map()),byDay=methods.map(()=>new Map());
const groups=D.rows.map((row,index)=>{
 const a=Object.fromEntries(D.cols.map((k,i)=>[k,row[i]]));
 a.index=index;
 for(const [arr,k] of [[byKey,a.s],[byDay,a.t]]){
  const slot=arr[a.method];
  if(!slot.has(k))slot.set(k,[]);
  slot.get(k).push(a);
 }
 return a;
});
let shown=true,flip=false,item=null,strip=null,turn=0;
const mode=()=>+$("which").value;
const day=t=>D.market[t]?.date||"—";
const input=()=>$("stock").value.trim();
const dataCache=new Map();
const rawTitle=a=>D.stocks[a.s].symbol+"　"+D.stocks[a.s].name;
const dateTitle=t=>day(t)+" · "+(byDay[mode()].get(t)||[]).length+" 只";
function decode(index){
 const key=Math.floor(index/C.chunk);
 if(!dataCache.has(key)){
  if(dataCache.size>=12)dataCache.delete(dataCache.keys().next().value);
  const raw=Uint8Array.from(atob(D.blocks[key]),c=>c.charCodeAt(0));
  const task=new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer().then(x=>new Float32Array(x));
  dataCache.set(key,task);
 }
 return dataCache.get(key).then(block=>{
   const start=(index%C.chunk)*K*C.fields;
   return Array.from({length:K},(_,i)=>block.slice(start+i*C.fields,start+(i+1)*C.fields));
 });
}
function outcome(a,h=20){
 if(!shown)return "已隐藏";
 const val0=a["net"+h];
 if(val0!=null)return pl(val0);
 if(a.t+h>=D.market.length)return "未到期";
 if(a.t<C.cut&&a.t+h>=C.cut)return "跨档案分段";
 return a.opening==null?"次开无报价":"无法计价";
}
function groupView(){
 const t=+$("day").value,sort=$("sort").value;
 const list=[...(byDay[mode()].get(t)||[])];
 $("label").textContent=day(t)+"　"+list.length+" 只。展开查看整批股票，点击名称切换";
 if(shown&&sort!=="rank")list.sort((a,b)=>{
   if(a.net20==null||b.net20==null)return (a.net20==null)-(b.net20==null);
   return sort==="best"?b.net20-a.net20:a.net20-b.net20;
 });
 table("group",["股票","名次","溢价","偏离 ATR","量比","量创新高","次开原价","20 日模拟收益"],
  list.map(a=>['<button data-i="'+a.index+'">'+esc(rawTitle(a))+'</button>',a.rank,pct(a.premium),val(a.atr),val(a.vol),a.record?"是":"否",shown?val(a.opening):"—",outcome(a)]),list.indexOf(item));
 $("dateTable").scrollTop=0;
}
function stockInfo(s){
 const q=D.stocks[s];
 $("snapshot").hidden=!shown||q==null;
 if(!q)return;
 $("currenttxt").textContent=q.symbol+"　"+(q.name||"")+"　"+q.reason;
 table("snap",["收盘原价","高于 EMA26","超出 ATR","量比","量创 60 日新高","组内排名","20 日提示","5 日提示","方向镜像","倒数图镜像"],[[val(q.price),pct(q.premium),val(q.atr_units),val(q.vol),q.record?"是":"否",q.rank?q.rank+" / "+D.ctx.pool:"—",...[q.alert20,q.alert5,q.mirror,q.inverse].map(v=>v?"触发":"—")]]);
}
function history(s){
 const v=[...(byKey[mode()].get(s)||[])].reverse();
 table("history",["信号日","名次","偏离均线","量比","5 日","10 日","20 日","60 日"],
 v.map(a=>['<button data-i="'+a.index+'">'+day(a.t)+'</button>',a.rank,pct(a.premium),val(a.vol),...[5,10,20,60].map(h=>outcome(a,h))]),v.indexOf(item));
}
function plot(){
 const a=item,t=a.t;
 const visible=x=>x[0]>0;
 const rows=strip.slice(0,shown?K:C.before+1);
 const bars=rows.map(x=>{
   const [o,h,l,c,e,inv,v,raw,jump]=x;
   if(!visible(x))return null;
   return flip?{o:10000/o,h:10000/l,l:10000/h,c:10000/c,e:inv,v,raw,jump}:{o,h,l,c,e,v,raw,jump};
 });
 // Frame the two orientations using the same price limits. Hidden bars never enter the scale.
 const prices=rows.filter(visible).flatMap(x=>[x[1],x[2],x[4],x[5]>0?10000/x[5]:0]).filter(u=>u>0).map(u=>Math.log(u/100));
 const low0=Math.min(...prices,0),hi0=Math.max(...prices,0),extra=Math.max(.025,(hi0-low0)*.075);
 const bottom=(flip?-hi0:low0)-extra,top=(flip?-low0:hi0)+extra;
 const X=j=>81+j*16.65,Y=p=>43+252*(top-Math.log(p/100))/(top-bottom);
 const ceiling=Math.max(3.5,...bars.filter(Boolean).map(z=>z.v)),V=v=>414-v*66/ceiling;
 let graph='<rect x="'+(X(C.before)+8)+'" y="38" width="333" height="376" fill="'+(shown?"#edf6f6":"#edf1f4")+'"/>';
 graph+=text(73,22,flip?"倒数图 · 上涨代表原股下跌":"原图 · 信号日收盘为 100",ink)+text(365,22,"蓝线为本图 EMA26",blue)+text(X(C.before),22,"信号日",orange,"middle");
 graph+=text(X(C.before)+165,22,shown?"后续 20 个市场日":"已隐藏后续行情",ink,"middle");
 for(let i=0;i<=4;i++){
   const p=100*Math.exp(bottom+i*(top-bottom)/4);
   graph+=line(67,Y(p),1160,Y(p))+text(60,Y(p)+5,val(p,1),ink,"end");
 }
 graph+=line(68,Y(100),1158,Y(100),"#698b99",1,"4 4");
 graph+=line(X(C.before),31,X(C.before),420,orange,1.25,"4 3");
 graph+=line(68,V(3),1160,V(3),"#a7b6be",1,"4 3")+text(61,V(3)+3,"3 倍",ink,"end");
 graph+=text(72,332,"成交量 / 此前 20 日均量",ink)+text(333,332,"最高 "+val(ceiling,1)+" 倍",ink);
 let ema=[];
 const flush=()=>{if(ema.length>=2)graph+=path(ema,blue,1.75);ema=[]};
 bars.forEach((b,j)=>{
   const x=X(j);
   if(!b){graph+='<rect x="'+(x-7)+'" y="41" width="14" height="256" fill="#dce4e7"/>';flush();return}
   const color=b.c>=b.o?red:green;
   graph+=line(x,Y(b.l),x,Y(b.h),color,1.35)+'<rect x="'+(x-4.4)+'" y="'+Y(Math.max(b.o,b.c))+'" width="8.8" height="'+Math.max(1.4,Math.abs(Y(b.c)-Y(b.o)))+'" fill="'+color+'"/>';
   graph+='<rect x="'+(x-4.4)+'" y="'+V(b.v)+'" width="8.8" height="'+Math.max(0,414-V(b.v))+'" fill="'+(j===C.before?orange:"#83a5b3")+'"/>';
   if(b.e>0)ema.push([x,Y(b.e)]);else flush();
   if(j===C.before)graph+=dot(x,Y(b.c),orange,5.6);
   if(j===C.before+1&&a.opening)graph+=dot(x,Y(b.o),teal,4.2);
   if(j===K-1&&a.net20!=null)graph+=dot(x,Y(b.c),ink,4.5);
 });
 flush();
 for(const j of [0,10,20,30,39,44,50,57,64]){
   if(!shown&&j>C.before)continue;
   const x=X(j),date=day(t+j-C.before);
   graph+=text(x,440,date==="—"?"":date.slice(5),j===44?orange:ink,"middle",12);
 }
 if(!shown)graph+=text(X(54),164,"点「揭开后续行情」查看结果",ink,"middle",16);
 graph+='<path id="cursor" stroke="#344f64" opacity=".7" stroke-dasharray="3 3"/>';
 $("price").innerHTML=graph;
 function hover(j){
   const r=bars[j];
   $("cursor").setAttribute("d","M"+X(j)+" 37V414");
   $("ohlc").textContent=day(t+j-C.before)+(r?"　图上开 "+val(r.o)+"　高 "+val(r.h)+"　低 "+val(r.l)+"　收 "+val(r.c)+"　EMA26 "+(r.e>0?val(r.e):"—")+"　量比 "+val(r.v)+"　真实收盘原价 "+val(r.raw)+" 元":"　无有效报价");
 }
 $("price").onpointermove=e=>{
   const r=$("price").getBoundingClientRect();
   hover(Math.max(0,Math.min(bars.length-1,Math.round(((e.clientX-r.left)*1170/r.width-X(0))/16.65))));
 };
 $("price").onpointerleave=()=>hover(C.before);hover(C.before);
}
function paint(){
 const a=item,q=D.market[a.t];
 $("normal").classList.toggle("on",!flip);$("invert").classList.toggle("on",flip);
 $("name").textContent=rawTitle(a)+"　·　"+q.date;
 $("top").innerHTML=card("原收盘价",val(a.price)+" 元","当时原始报价")+
   card(flip?"倒数图偏离":"相对 EMA26",pct(flip?a.inv_d:a.premium),"偏离 "+val(flip?a.inv_atr:a.atr)+" ATR")+
   card("量比",val(a.vol)+" 倍",a.record?"量创 60 日新高":"未创 60 日量新高")+
   card("当批溢价排序","第 "+a.rank+" 位","本批共 "+byDay[a.method].get(a.t).length+" 只");
 const desc=a.method===0?"收盘溢价至少 10%，成交量创 60 日新高或达到此前 20 日均量的 3 倍，再取放量组中溢价最高的五分之一。无需市场同时过热。":
    a.method===1?"市场双门槛已触发。在正常量超涨股中，按均线溢价取最高五分之一。":"在倒数图上满足原双重超跌规则，按翻转后的均线偏离取最深五分之一。";
 $("explain").textContent=desc+" 当时 20 日成交额代理为 "+val(a.amount/1e8)+" 亿元。";
 $("state").textContent="原图下市场溢价达到 10% 的股票占 "+pct(q.b)+"，偏离达到 3 ATR 的占 "+pct(q.a)+"。倒数图下分别有 "+pct(q.ib)+" 和 "+pct(q.ia)+" 达到原超跌要求。切换图形不会替换本批的选股规则。";
 const caveats=[];
 if(!a.metadata)caveats.push("这只股票缺少股本变迁档案，复权完整性存疑。");
 if(shown&&a.corrected)caveats.push("部分持有区间跨越已核实的送转，已按分派比例调整收益，原排名不变。修正后 100 日内不画未经重算的均线。");
 if(strip.slice(0,shown?K:C.before+1).some(x=>x[8]>0))caveats.push("图中存在超出常规波动范围的交易日，可能涉及公司行为或特殊交易日。");
 if(shown&&a.net20!=null&&(a.status20&8))caveats.push("次开接近跌停，不能假定实际可以卖出。");
 if(shown&&a.net20!=null&&(a.status20&16))caveats.push("计价日接近涨停，无法假定可以原价回补。");
 $("quality").hidden=!caveats.length;$("quality").textContent=caveats.join(" ");
 plot();
 $("after").hidden=!shown;
 if(shown){
   const sub=strip.slice(C.before+1).filter(x=>x[0]>0),start=strip[C.before+1][0];
   const ok=start>0&&sub.length>0&&a.net20!=null;
   $("claim").innerHTML=card("次日开盘原价",a.opening?val(a.opening)+" 元":"—",day(a.t+1))+
     card("20 日模拟净收益",outcome(a),a.net20==null?"未形成完整观测":day(a.t+20))+
     card("期间最大上冲",ok?pct(Math.max(...sub.map(x=>x[1]))/start-1):"—","对卖空方向不利")+
     card("期间最大下探",ok?pct(1-Math.min(...sub.map(x=>x[2]))/start):"—","对卖空方向有利");
   table("outcomes",["交易日","计价日","股票价格变动","模拟做空净收益"],[5,10,20,60].map(n=>{
     const out=a["net"+n];return [n+" 日",out==null?"—":day(a.t+n),out==null?"—":pct((.999-out)/1.001-1),outcome(a,n)]}));
 }
 history(a.s);groupView();stockInfo(a.s);
}
async function choose(row,expand=false){
 const id=++turn;
 if(!row)return;
 item=row;strip=null;
 $("stock").value=D.stocks[row.s].symbol.slice(0,6);
 const group=[...byKey[mode()].get(row.s)].reverse();
 $("case").replaceChildren();
 for(const v of group)opt("case",v.index,day(v.t)+" · 第 "+v.rank+" 位");
 $("day").value=row.t;
 $("case").value=row.index;
 $("detail").open=expand;
 $("status").textContent="读取本地价格图…";
 $("visible").hidden=true;
 try{
   const b=await decode(row.index);
   if(id!==turn)return;
   strip=b;
   $("status").textContent=rawTitle(row)+"　在该条件下入选 "+group.length+" 次。"+(shown?"可选择不同日期，或先隐藏后续行情。":"只展示截至信号日的行情，切换记录会继续隐藏。");
   $("visible").hidden=false;
   paint();
 }catch(e){$("status").textContent="图表加载失败，请用新版 Edge 或 Chrome 打开。"+e.message;throw e}
}
function query(date){
 const s=ids.get(input()),list=byKey[mode()].get(s)||[];
 if(!list.length){
   turn++;item=null;strip=null;
   $("status").textContent=s==null?"未找到该代码。请输入本地沪深档案的六位股号。":"该股票未在此条件下入选。可切换规则，或查看下方末日状态。";
   $("case").replaceChildren();$("visible").hidden=true;$("detail").open=false;
   stockInfo(s);groupView();return;
 }
 const target=list.find(x=>day(x.t)===date)||list.at(-1);
 choose(target);
}
function fill(){
 $("day").replaceChildren();
 for(const t of [...byDay[mode()].keys()].reverse())opt("day",t,dateTitle(t));
}
function goDate(t,expand=true){
 const v=byDay[mode()].get(t);
 if(!v)return;
 choose(v[0],expand)
}
function latest(t){
 $("which").value="0";fill();goDate(t);
}
function fromParams(){
 const k=methods.indexOf(params.get("mode"));$("which").value=k<0?0:k;
 fill();flip=mode()===2;
 const d=params.get("date"),t=D.market.findIndex(q=>q.date===d);
 if(params.has("symbol")){$("stock").value=params.get("symbol");query(d)}
 else if(byDay[mode()].has(t))goDate(t);
 else if(mode()===0)goDate(C.latest,false);
 else goDate(+$("day").value);
}
$("which").onchange=()=>{
 const prev=item?.t;fill();flip=mode()===2;
 if(byDay[mode()].has(prev))goDate(prev);
 else if(byKey[mode()].has(ids.get(input())))query();
 else goDate(+$("day").value);
};
$("go").onclick=()=>query();
$("stock").oninput=()=>{if(input().length===6)query()};
$("stock").onkeydown=e=>{if(e.key==="Enter")query()};
$("case").onchange=()=>choose(groups[+$("case").value]);
$("showDay").onclick=()=>goDate(+$("day").value);
$("day").onchange=$("showDay").onclick;
$("sort").onchange=groupView;
$("detail").ontoggle=()=>{if($("detail").open)groupView()};
$("latest").onclick=()=>latest(D.market.length-1);
$("latestDone").onclick=()=>latest(C.latest);
$("normal").onclick=()=>{flip=false;if(strip)paint()};
$("invert").onclick=()=>{flip=true;if(strip)paint()};
$("reveal").onclick=()=>{
 shown=!shown;
 $("reveal").textContent=shown?"隐藏后续行情":"揭开后续行情";
 $("sort").disabled=!shown;
 if(!shown)$("sort").value="rank";
 $("status").textContent=shown?"结果已展开，所有收益均为原股方向的空头模拟。":"只显示截至信号日的行情，纵轴已按当时价格区间重算。";
 if(strip)paint();
};
document.addEventListener("click",e=>{
 const el=e.target.closest("button");if(!el)return;
 if(el.dataset.code){$("which").value=0;fill();$("stock").value=el.dataset.code;query(el.dataset.date)}
 if(el.dataset.i!=null)choose(groups[+el.dataset.i]);
});
fromParams();
