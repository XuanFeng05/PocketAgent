"use strict";
(() => {
const $ = id => document.getElementById(id);
const number = (v,n=2)=>v==null?"—":v.toLocaleString("zh-CN",{minimumFractionDigits:n,maximumFractionDigits:n});
const signed = (v,n=2) => v==null?"—":(v>0?"+":"")+number(v,n);
const pct = v=>v==null?"—":number(v*100,1)+"%";
const sign = x=>x==null?"flat":x>0?"up":x<0?"down":"flat";
const tone = x=>x==null||Math.abs(x)<.2?"flat":sign(x);
const label = v=>v==null?"不足":v>=.5?"强力买入":v>=.2?"买入":v<=-.5?"强力卖出":v<=-.2?"卖出":"中性";
const badge=(v,txt)=>'<span class="chip '+sign(v)+'">'+(txt??(v==null?"—":v===0?"中性":v===1?"买入":"卖出"))+'</span>';
const word={buy:"买入",exit:"卖出",trim:"减仓",hold:"持有",none:"资料不足"};
const color={buy:"up",exit:"down",trim:"amber",hold:"flat",none:"flat"};
const sourceLabels=["经典","斐波那契","卡玛利拉","Woodie","DeMark"];
let data=null,catalog=null,period="day",horizon=5,barsToShow=80,requestId=0,pending;
let choices=[],index=-1, hover=-1, layout=null;
const params=new URLSearchParams(location.search);
const initial=params.get("symbol")||"002230";
const examples=["002230.SZ","002290.SZ","000001.SZ","601318.SH","600036.SH","600519.SH"];

async function api(path,signal){
 const response=await fetch("/api/signals/"+path,{cache:"no-store",signal});
 const json=await response.json();
 if(!response.ok||!json.ok)throw new Error(json.error||"读取行情失败");
 return json.data;
}
function fail(text){
 $("loading").hidden=true;$("analysis").hidden=true;$("message").hidden=false;
 $("message").textContent=text; $("notice").textContent="";
 $("title").textContent="个股信号";
 for(const k of ["ticker","quote","delta","stamp"])$(k).textContent="";
 data=null;
}
function symbolName(v){return v[0]+" "+v[1]}
function norm(text){return text.replace(/[\s.]/g,"").toUpperCase()}
function match(input){
 const t=norm(input);
 const hit=catalog.stocks.find(([s,n])=>[norm(s),s.slice(0,6),s.slice(-2)+s.slice(0,6),norm(n),norm(s+n)].includes(t));
 return hit?.[0]||input.trim();
}
function closeList(){
 $("options").hidden=true;$("code").setAttribute("aria-expanded","false");
 $("code").removeAttribute("aria-activedescendant");index=-1;
}
function options(){
 if(!catalog)return;
 const text=norm($("code").value);
 choices=(text?catalog.stocks.filter(([s,n])=>norm(s).startsWith(text)||norm(n).includes(text)||norm(s.slice(-2)+s.slice(0,6)).startsWith(text)):catalog.stocks.filter(r=>examples.includes(r[0]))).slice(0,10);
 const box=$("options");box.replaceChildren(); index=-1;
 choices.forEach(([code,name],i)=>{
  const b=document.createElement("button");b.type="button";b.setAttribute("role","option");b.id="choice"+i;b.tabIndex=-1;
  for(const v of [code,name]){const n=document.createElement("span");n.textContent=v;b.append(n)}
  b.addEventListener("mousedown",e=>e.preventDefault());
  b.onclick=()=>load(code,$("asof").value);
  box.append(b);
 });
 box.hidden=!choices.length;$("code").setAttribute("aria-expanded",String(!!choices.length));
}
$("code").addEventListener("focus",()=>{$("code").select()});
$("code").addEventListener("input",options);
$("code").addEventListener("keydown",e=>{
 if(e.key==="Escape"){closeList();return}
 if(e.key==="ArrowDown"||e.key==="ArrowUp"){
  e.preventDefault();
  if($("options").hidden)options();
  if(!choices.length)return;
  index=index<0?(e.key==="ArrowDown"?0:choices.length-1):(index+(e.key==="ArrowDown"?1:-1)+choices.length)%choices.length;
  [...$("options").children].forEach((b,i)=>b.setAttribute("aria-selected",String(i===index)));
  const b=$("choice"+index); b.scrollIntoView({block:"nearest"});$("code").setAttribute("aria-activedescendant",b.id);
 }
});
document.addEventListener("pointerdown",e=>{if(!e.target.closest(".lookup"))closeList()});
$("search").onsubmit=e=>{
 e.preventDefault();if(!catalog)return;
 const sym=index>=0&&!$("options").hidden?choices[index][0]:match($("code").value);
 load(sym,$("asof").value)
};
$("latest").onclick=()=>{if(catalog)load(match($("code").value||data?.symbol||initial),"")};
function clearHoldings(){
 for(const k of ["held","cash","sellable","guard"])$(k).value=k==="held"?"0":"";
}
async function load(symbol,day){
 closeList();const current=++requestId;
 pending?.abort();pending=new AbortController();
 $("loading").hidden=false;$("message").hidden=true;$("analysis").hidden=true;$("notice").textContent="";
 $("code").value=symbol;$("asof").value=day||catalog.last;
 try{
  const query=new URLSearchParams({symbol});if(day)query.set("asof",day);
  const d=await api("snapshot?"+query,pending.signal);
  if(current!==requestId)return;
  if(!data||data.symbol!==d.symbol||data.plan.asof!==d.plan.asof)clearHoldings();
  data=d;period="day";hover=-1;$("code").value=d.symbol.slice(0,6);
  document.title=(d.name||d.symbol)+" · PocketAgent 个股信号";
  $("title").textContent=d.name||"无本地名称";$("ticker").textContent=d.symbol;
  $("quote").textContent=number(d.plan.price);$("delta").textContent=signed(d.frames.day.change)+"%";
  $("quote").className=$("delta").className=sign(d.frames.day.change);
  const today=new Intl.DateTimeFormat("sv-SE",{timeZone:"Asia/Shanghai"}).format(new Date());
  const old=d.plan.asof!==today;
  $("stamp").textContent=d.source+" · 截至 "+d.frames.day.asof+" 北京时间 · "+number(catalog.stocks.length,0)+" 个历史代码";
  let warning=[];
  if(d.lag)warning.push(d.notes[0]);
  if(old||day)warning.push((day&&day!==catalog.last?"历史复盘":"离线快照")+"　以下结果只对应 "+d.plan.asof+" 收盘，不代表实时行情。");
  if(day&&d.session!==day)warning.push("所选日期非本地交易日，已回溯至 "+d.session+"。");
  $("notice").textContent=warning.join(" ");
  $("loading").hidden=true;$("analysis").hidden=false;
  for(const b of $("shortcuts").children)b.classList.toggle("selected",b.dataset.code===d.symbol);
  const q=new URLSearchParams({symbol:d.symbol});if(day)q.set("asof",day);
  history.replaceState(null,"","?"+q);
  renderPlan();renderOdds();renderFrame()
 }catch(err){if(current===requestId)fail(err.message)}
}
function field(name,v){return '<div><small>'+name+'</small><b>'+v+'</b></div>'}
function renderPlan(){
 const p=data.plan;
 $("since").textContent=data.lag?"行情缺口":p.signal==="none"?"未就绪":"状态始于 "+p.since;
 $("decision").innerHTML='<div class="split"><strong class="big '+color[p.signal]+'">'+(data.lag?"暂停":word[p.signal])+'</strong><span class="hint">'+
  (data.lag?"股票缺少最近交易日的有效报价，以下仅展示历史数据。":p.why)+'</span></div>';
 const trend=p.w13==null?"未就绪":p.w13>0&&p.w26>0?"双双向上":p.w13<0&&p.w26<0?"双双向下":"方向不一";
 $("levels").innerHTML='<div class="levels">'+field("周 EMA13 / 26",trend)+field("日 EMA13",number(p.e13))+field("日 EMA26",number(p.e26))+field("日 ATR14",number(p.atr))+'</div>';
 const efi=p.efi2==null?"—":(p.efi2>0?"正":p.efi2<0?"负":"零")+"值"+(p.efi_rising?"回升":"未升");
 $("confirm").textContent="周线截至 "+(p.week_end??"暂无")+"　·　EFI2 "+efi+"　·　日量比 "+number(p.volume_ratio)+"　·　前高 "+number(p.prior_high);
 $("quality").textContent="数据范围从 "+data.frames.day.first.slice(0,10)+" 到 "+p.asof+"，"+data.frames.day.n+" 根有量日线。"+
  "周 EMA13 / 26 较上一完整周分别变化 "+signed(p.w13,3)+"% / "+signed(p.w26,3)+"%。"+
  (data.notes.length?data.notes.join(" "):"");
 const box=$("timeline");box.replaceChildren();
 for(const v of p.changes.slice(0,6)){
  const btn=document.createElement("button");btn.className="change";
  btn.innerHTML='<span>'+v.date+'</span><span class="chip '+color[v.code]+'">'+word[v.code]+'</span><span>'+number(v.price)+'</span>';
  btn.onclick=()=>{load(data.symbol,v.date);window.scrollTo(0,0)};box.append(btn)
 }
 if(!box.childElementCount)box.textContent="暂无完整的日线信号变化。";
 renderSize()
}
function renderSize(){
 if(!data)return;
 const box=$("size"),p=data.plan;
 if(!data.enabled){box.textContent="当前数据不满足仓位测算条件。";return}
 const form=$("inputs");
 if(!form.checkValidity()){box.textContent="请检查参数，权益须大于零，比例在 0 到 100 之间，持股数用整数。";return}
 const params=Object.fromEntries([...form.querySelectorAll("input")].map(n=>[n.id,n.value===""?null:n.valueAsNumber]));
 const z=sizeSignal({...params,signal:p.signal,price:p.price,atr:p.atr,lot:data.lot});
 if(z.error){box.textContent=z.error;return}
 let action=z.action;
 if(z.action==="空仓"&&p.signal==="hold")action="观望";
 const gap=Math.abs(z.change);
 const plan=z.change===0?"无需调仓":(z.change>0?"拟增 ":"拟减 ")+number(gap,0)+" 股";
 let queue="";
 if(z.change<0){
   if(z.executable===null)queue="未填可卖股数，卖出前需核对 T+1。";
   else queue="可卖 "+number(z.executable,0)+" 股"+(gap>z.executable?"，余下 "+number(gap-z.executable,0)+" 股待核对。":"。");
 }
 const rule=z.breached?"已有保护线触发":z.stop==null?"保护价不可用":"保护参考 "+number(z.stop);
 box.innerHTML='<div class="targetline"><span class="big">'+number(z.weight,1)+'%</span><b class="chip '+(z.change>0?'up':z.change<0?'down':'flat')+'">'+action+'</b><span>'+plan+'</span><span class="sub">'+rule+'</span></div>'+
   '<div class="riskline" aria-hidden="true"><span style="width:'+Math.min(100,z.weight)+'%"></span><i style="left:'+params.cap+'%"></i></div>'+
   '<div class="stats">'+field("目标股数",number(z.target,0)+" 股")+field("参考市值","¥"+number(z.value,0))+field("目标风险 / 预算","¥"+number(z.used,0)+" / "+number(z.riskMoney,0))+'</div>'+
   '<p class="note">权益 '+number(params.equity,0)+' 元 · 风险 '+params.risk+'% · 上限 '+params.cap+'% · '+params.multiple+' ATR</p>'+
   '<p class="note">'+z.why+' '+(queue?'<span class="warn">'+queue+'</span>':'')+'</p>';
}
$("inputs").addEventListener("input",renderSize);
$("inputs").onsubmit=e=>e.preventDefault();
$("edit").onclick=()=>{
 $("settings").hidden=!$("settings").hidden;$("edit").textContent=$("settings").hidden?"调整参数":"收起参数";
 $("edit").setAttribute("aria-expanded",String(!$("settings").hidden))
};
$("reset").onclick=()=>{$("inputs").reset();renderSize()};
function renderOdds(){
 const prob=data.probability;const box=$("prob");box.replaceChildren();
 $("sampleState").textContent="日线 · "+word[data.plan.signal];
 $("oddsIntro").textContent="近 10 年同股、同信号。次日开盘买入，按下列期限持有，扣费后统计。";
 if(!data.enabled){
  $("oddsIntro").textContent="没有可用的当前信号，暂停展示条件统计。";
  $("oddsDetail").textContent="";$("oddsNote").textContent="";return
 }
 for(const z of prob){
  const q=z.same,u=z.market;
  const b=document.createElement("button");b.className="case";
  b.setAttribute("aria-pressed",String(z.horizon===horizon));b.dataset.days=z.horizon;
  b.innerHTML='<div class="row"><b>'+z.horizon+' 日</b><strong>'+(q.rate==null?'样本不足':pct(q.rate))+'</strong><small>'+q.wins+' / '+q.n+' 次为正</small></div>'+
   '<div class="oddsbar"><span style="width:'+((q.rate||0)*100)+'%"></span>'+(u.rate!=null?'<i style="left:'+u.rate*100+'%"></i>':'')+'</div>'+
   '<div class="row"><small>不筛信号 '+pct(u.rate)+'</small><small>平均净收益 <b class="'+sign(q.mean)+'">'+(q.mean==null?'—':signed(q.mean*100)+'%')+'</b></small></div>';
  b.onclick=()=>{horizon=z.horizon;renderOdds()};box.append(b)
 }
 const x=prob.find(v=>v.horizon===horizon).same;
 $("oddsDetail").textContent=x.rate==null?horizon+" 日只有 "+x.n+" 个样本，至少需 "+data.min_cases+" 个。":
  horizon+" 日频率的 95% 参考区间 "+pct(x.ci[0])+" – "+pct(x.ci[1])+"。收益中位 "+signed(x.median*100)+"%，第 10 百分位 "+signed(x.downside*100)+"%。";
 const weaker=data.plan.signal==="buy"&&prob.every(v=>v.same.rate!=null&&v.market.rate!=null&&v.same.rate<v.market.rate);
 $("oddsNote").textContent=(weaker?"注意，三个期限的历史正收益频率都低于该股对照。":"")+"横条为同信号频率，竖线为同期该股对照。区间去重，未模拟止损，不代表未来胜率。";
 $("oddsNote").classList.toggle("warn",weaker)
}
function voted(title,key,z){
 let [buy,n,sell]=z.votes[key],d=Math.max(1,buy+n+sell),s=z.score[key==="ta"?0:1];
 return '<section class="panel"><div class="metrichead"><h3>'+title+'</h3><b class="'+tone(s)+'">'+label(s)+'</b></div><div class="votebar">'+
 [buy,n,sell].map(x=>'<span style="width:'+x/d*100+'%"></span>').join("")+'</div>'+
 '<div class="meter-label"><span class="up">买 '+buy+'</span><span>中性 '+n+'</span><span class="down">卖 '+sell+'</span></div></section>'
}
function renderFrame(){
 const z=data.frames[period];
 const tabs=$("periods");tabs.replaceChildren();
 for(const [k,name] of Object.entries(data.periods)){
  const f=data.frames[k];
  const b=document.createElement("button");b.disabled=!f;b.setAttribute("aria-pressed",String(k===period));b.dataset.period=k;
  b.title=f?f.asof:"没有足够的完整数据";
  b.innerHTML='<span>'+name+'</span><b class="'+(f?tone(f.score[2]):"flat")+'">'+(f?label(f.score[2]):"暂无")+'</b>';
  b.onclick=()=>{period=k;hover=-1;renderFrame()};tabs.append(b)
 }
 const score=z.score[2];
 $("summary").innerHTML='<section class="panel"><div class="metrichead"><h3>'+z.name+'综合评级</h3><b class="'+tone(score)+'">'+label(score)+'</b></div>'+
 '<div class="votebar grad">'+(score!=null?'<i style="left:calc('+((score+1)*50)+'% - 2px)"></i>':'')+'</div>'+
 '<div class="meter-label"><span>强卖</span><span>净方向 '+signed(score)+'</span><span>强买</span></div></section>'+voted("技术指标","ta",z)+voted("移动均线","ma",z);
 $("taNote").textContent=z.name+" · ATR 不投方向票";
 const hints=["低于 45 卖，高于 55 买","低于 45 卖，高于 55 买","低于 45 卖，高于 55 买","快慢线之差，按正负","+DI "+number(z.di[0])+"　−DI "+number(z.di[1])+"，ADX 低于 20 中性","低于 −55 卖，高于 −45 买","低于 −50 卖，高于 50 买","与 20 根均值之比 "+number(z.atr_ratio),"相对 14 根高低中点","以 50 为分界","变化率 %，按正负","相对 EMA13 的多空力量"];
 $("ta").innerHTML=data.labels.map((v,i)=>'<tr><td>'+v+'<small>'+hints[i]+'</small></td><td>'+number(z.values[i],[3,7,8,11].includes(i)?4:2)+'</td><td>'+
 (i===7?badge(0,z.atr_ratio==null?'—':z.atr_ratio>1.2?'高波动':z.atr_ratio<.8?'低波动':'常态波动'):badge(z.signs[i]))+'</td></tr>').join('');
 $("maNote").textContent=z.name+" · 收盘 "+number(z.price);
 $("ma").innerHTML=z.ma.map(([s,st,e,et],i)=>'<tr><td>MA'+data.lengths[i]+'</td><td>'+number(s,3)+'</td><td>'+badge(st)+'</td><td>'+number(e,3)+'</td><td>'+badge(et)+'</td></tr>').join('');
 $("pivotTime").textContent=z.name+" · 上一根 "+z.prior;
 $("pivots").innerHTML=z.pivots.map((row,i)=>'<tr><td>'+sourceLabels[i]+'</td>'+row.map(v=>'<td>'+number(v)+'</td>').join("")+'</tr>').join("");
 $("chartTitle").textContent=z.name+" · 前复权";
 $("chartTime").textContent="截至 "+z.asof;
 $("chartNote").textContent=(period==="day"?"下方色点标记日线状态切换，红买、绿卖、橙减仓。":"当前图表不改变日线交易信号。")+(period==="5h"?"5 小时为跨日合成。":"")+" 共 "+number(z.n,0)+" 根，悬停或滑动查看。";
 renderChart()
}

function inspectBar(i){
 if(!layout)return;
 const {arr,dx,top,base,x,y,w,bottom}=layout;
 hover=Math.max(0,Math.min(arr.length-1,i));
 const [stamp,o,h,l,c,v,e1,e2,signal]=arr[hover];
 $("legend").innerHTML='<b style="color:#99591a">EMA13 '+number(e1)+'</b><b style="color:#3a60ae">EMA26 '+number(e2)+'</b><span>成交量 '+(v>=1e8?number(v/1e8)+' 亿股':v>=1e4?number(v/1e4)+' 万股':number(v,0)+' 股')+'</span>';
 $("cursor").innerHTML='<b>'+stamp.slice(0,period==="day"||period==="week"||period==="month"?10:16)+'</b>'+
 ["开","高","低","收"].map((k,j)=>'<span>'+k+' '+number([o,h,l,c][j])+'</span>').join('')+
 (word[signal]?'<b class="'+color[signal]+'">'+word[signal]+'</b>':"");
 const g=$("cross");if(!g)return;
 g.innerHTML='<path d="M'+x(hover)+' '+top+'V'+bottom+' M4 '+y(c)+'H'+w+'" stroke="#416372" stroke-dasharray="3 3" stroke-opacity=".65"/><circle cx="'+x(hover)+'" cy="'+y(c)+'" r="3" fill="#173543"/>';
}
function renderChart(){
 if(!data||$("analysis").hidden)return;
 const chart=$("graph"),arr=data.frames[period].candles.slice(-barsToShow);
 const width=chart.clientWidth,height=chart.clientHeight,w=width-57,bottom=height-22;
 if(w<90)return;
 const base=height-85, top=13,dx=(w-7)/arr.length;
 const lo=Math.min(...arr.map(b=>Math.min(b[3],b[6],b[7]))),hi=Math.max(...arr.map(b=>Math.max(b[2],b[6],b[7])));
 const spread=Math.max((hi-lo)*1.12,.02),min=(hi+lo-spread)/2;
 const x=i=>5+dx*(i+.5),y=v=>base-(v-min)/spread*(base-top),bw=Math.max(.9,dx*.62),vol=Math.max(...arr.map(b=>b[5]),1);
 layout={arr,dx,top,base,x,y,w,bottom};
 let svg='<svg width="'+width+'" height="'+height+'" viewBox="0 0 '+width+' '+height+'" xmlns="http://www.w3.org/2000/svg">';
 for(let i=0;i<5;i++){
  const n=min+spread*i/4;
  svg+='<path d="M4 '+y(n)+'H'+w+'" stroke="#dfe7eb" stroke-dasharray="3 3"/><text x="'+(width-1)+'" y="'+(y(n)+4)+'" fill="#5c7281" font-size="11" text-anchor="end">'+number(n)+'</text>'
 }
 svg+='<path d="M4 '+(base+17)+'H'+w+'" stroke="#dce4e8"/>';
 arr.forEach(([_,o,h,l,c,v,e1,e2,s],i)=>{
   const ink=c>=o?"#cc4646":"#118267",xx=x(i),vh=Math.max(1,v/vol*40);
   svg+='<path d="M'+xx+' '+y(h)+'V'+y(l)+'" stroke="'+ink+'"/><rect x="'+(xx-bw/2)+'" y="'+Math.min(y(c),y(o))+'" width="'+bw+'" height="'+Math.max(1,Math.abs(y(c)-y(o)))+'" fill="'+ink+'"/>';
   svg+='<rect x="'+(xx-bw/2)+'" y="'+(bottom-vh)+'" width="'+bw+'" height="'+vh+'" fill="'+ink+'" opacity=".58"/>';
   if(["buy","exit","trim"].includes(s)){
    svg+='<circle cx="'+xx+'" cy="'+(base+8)+'" r="3" fill="'+({buy:"#c6383d",exit:"#047958",trim:"#b57211"}[s])+'"/>'
   }
 });
 for(const [j,stroke] of [[6,"#c17c26"],[7,"#5279c4"]]){
   const points=arr.map((b,i)=>x(i)+","+y(b[j])).join(" ");
   svg+='<polyline points="'+points+'" fill="none" stroke="'+stroke+'" stroke-width="1.55" stroke-linejoin="round"/>'
 }
 const ticks=Math.min(arr.length,w<400?3:5);
 for(let j=0;j<ticks;j++){
    const i=Math.round(j*(arr.length-1)/(ticks-1));
    const date=arr[i][0],intraday=!["day","week","month"].includes(period);
    const text=intraday?date.slice(5,16):date.slice(0,10);
    svg+='<text x="'+(j===0?5:j===ticks-1?w:x(i))+'" y="'+(height-3)+'" text-anchor="'+(j===0?'start':j===ticks-1?'end':'middle')+'" font-size="'+(w<300?9:11)+'" fill="#627886">'+text+'</text>';
 }
 chart.innerHTML=svg+'<g id="cross"></g></svg>';
 inspectBar(hover<0?arr.length-1:hover)
}
$("graph").onpointermove=e=>{
 if(layout)inspectBar(Math.floor((e.clientX-$("graph").getBoundingClientRect().left-5)/layout.dx))
};
$("graph").onpointerleave=()=>{if(layout)inspectBar(layout.arr.length-1)};
$("graph").onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();inspectBar(hover+(e.key==="ArrowRight"?1:-1))}};
$("ranges").onclick=e=>{
 const b=e.target.closest("button");if(!b)return;
 for(const el of $("ranges").children)el.setAttribute("aria-pressed",String(el===b));
 barsToShow=Number(b.dataset.n);hover=-1;renderChart()
};
new ResizeObserver(()=>renderChart()).observe($("graph"));
async function init(){
 $("code").value=initial;
 try{
  catalog=await api('catalog');
  $("asof").max=catalog.last;$("asof").min=catalog.first;
  $("code").placeholder="股票代码 / 名称";
  for(const sym of examples){
   const row=catalog.stocks.find(r=>r[0]===sym);if(!row)continue;
   const b=document.createElement("button");b.textContent=row[1]||sym.slice(0,6);b.dataset.code=sym;
   b.onclick=()=>load(sym,$("asof").value);
   $("shortcuts").append(b);
  }
  await load(match(initial),params.get('asof')||"")
 }catch(e){fail(e.message)}
}
init()
})();
