const period=()=>$("period").value,dir=s=>s===1?"多单":"空单";
const label=k=>D.labels[k]||k;
const keyMap=new Map(D.summary.map(x=>[x.period+"/"+x.key,x]));
const outcome=(k,p=period())=>keyMap.get(p+"/"+k);
const range=(l,r)=>l==null?"—":"["+pts(l)+", "+pts(r)+"]";
const pretty=(k,href=false)=>href&&D.replayKeys.includes(k)?'<a href="review.html?key='+k+'">'+esc(label(k))+'</a>':esc(label(k));
let current="r30_50",factor="recover0_60",tile=[30,50];
const long=["L20","until_26","recover0_40","recover0_60","L30","r30_50","r30_60","until_35"];
const short=["S60","S20","sprofit20","net15_60","net20_40","clock_high_20","screen_notdual_50"];
function live(){
 const s=+$("side").value,era=$("era").value,view=$("view").value;
 const priority=s===1?long:short;
 const rows=D.live.filter(x=>x.period===era&&x.side===s&&x.view===view&&($("more").checked||priority.includes(x.key))).sort((a,b)=>{
   const ix=k=>priority.includes(k)?priority.indexOf(k):99;
   return ix(a.key)-ix(b.key)});
 const choose=rows.find(x=>x.key===current)||rows.find(x=>x.key===(s===1?"r30_50":"net20_40"));
 current=choose.key;
 const z=choose,b=rows.find(x=>x.key===(s===1?"L20":"S60"));
 $("topline").innerHTML=card("胜率",pct(z.win),"原方案 "+pct(b.win))+card("平均单笔净收益",pl(z.net),"原方案 "+pct(b.net))+
  card("平均占用",val(z.days,1)+" 日","原方案 "+val(b.days,1)+" 日")+card("最终亏损 ≥20%",pct(z.loss20),"原方案 "+pct(b.loss20));
 const row=x=>['<button data-live="'+x.key+'">'+esc(label(x.key))+'</button>',num(x.n),pct(x.win),pl(x.net),pl(x.median),val(x.days,1),val(x.bp_day,1),pct(x.loss20),pct(x.mae20)];
 table("live",["规则（点击比较）","笔数","胜率","平均净收益","中位收益","平均天数","基点 / 日","最终亏 ≥20%","曾亏 ≥20%"],rows.map(row),rows.indexOf(choose));
 const r=D.dynamic.find(a=>a.period===era&&a.key===current&&a.view==="marked");
 $("note").textContent=label(current)+"。全段开仓 "+num(r.opened)+" 笔，其中已平仓 "+num(r.closed)+" 笔，未平估值 "+num(r.live)+" 笔，隔离 "+num(r.isolated)+" 笔。与原方案相比，少参与原有 "+num(r.missed)+" 笔，另开了 "+num(r.extra)+" 笔。"+(view==="clean"?"当前上表仅计有股本资料、无异常跳价且没有使用过时末价的记录。":"");
 $("stock").href="review.html?key="+(D.replayKeys.includes(current)?current:s===1?"L20":"S60");
 table("tail",["规则","单笔回撤中位","最差 5% 均值","最差单笔","曾亏 ≥100%","最终亏 ≥100%"],rows.map(x=>[pretty(x.key,true),pct(x.med_dd),pl(x.tail),pl(x.worst),num(x.hard),num(x.wiped)]),rows.indexOf(z));
 $("riskNote").textContent=s===1?"高胜率不保证每笔都能回本。信号到达后仍可能跳空低开或跌停，时间上限也可能因停牌而延长。":"亏损以初始开仓名义金额计算。程序没有模拟强平。每笔风险包含可观察到的持有期收盘与实际回补价。";
 const f=D.annual.filter(a=>a.key===current),base=D.annual.filter(a=>a.key===b.key);
 const hi=Math.max(.03,...[...f,...base].map(x=>x.net)),lo=Math.min(-.03,...[...f,...base].map(x=>x.net));
 const X=y=>100+62.5*(y-2011),Y=r=>235-(r-lo)*188/(hi-lo);
 let graph=text(78,22,label(current),teal)+text(585,22,"原基准",ink)+text(1064,22,"按提示年份",ink,"end");
 for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;graph+=line(71,Y(v),1072,Y(v))+text(63,Y(v)+4,pct(v,1),ink,"end")}
 graph+=line(72,Y(0),1070,Y(0),ink);
 for(let i=2011;i<=2026;i++){
   graph+=text(X(i),262,i,ink,"middle",12);
   [base,f].forEach((arr,j)=>{const a=arr.find(x=>x.year===i);if(a)graph+='<rect x="'+(X(i)-20+20*j)+'" y="'+Math.min(Y(a.net),Y(0))+'" width="18" height="'+Math.max(1,Math.abs(Y(a.net)-Y(0)))+'" fill="'+(j?teal:"#adbec5")+'"><title>'+i+" 年　"+label(a.key)+"　"+a.n+" 笔　"+pct(a.net)+'</title></rect>'});
 }
 $("year").innerHTML=graph;
}
function grid(){
 const rows=D.grid.filter(x=>x.period===period()),dur=[44,47,50,53,56];
 const cell=(n,m)=>rows.find(x=>x.first===n&&x.limit===m);
 table("matrix",["初次 / 最终期限",...dur.map(v=>v+" 日")],[26,28,30,32,34].map(n=>[n+" 日",...dur.map(m=>{
   const x=cell(n,m),col=x.delta>0?"#056859":"#a83521",shade=Math.min(.29,Math.abs(x.delta)*15);
   return '<button data-row="'+n+'" data-col="'+m+'" style="background:rgba('+(x.delta>0?"10,154,132,":"210,80,54,")+shade+');color:'+col+';width:100%;'+(n===tile[0]&&m===tile[1]?"outline:2px solid #173f4b":"")+'">'+pts(x.delta)+'</button>';
 })]));
 const z=cell(...tile);
 $("gridText").textContent=z.first+" → "+z.limit+" 日。平均持有 "+val(z.observed,2)+" 日，均收益 "+pct(z.ret)+"，胜率 "+pct(z.win)+"，最终亏损至少 20% 的占 "+pct(z.loss20)+"。按早期平均时长匹配的固定 "+z.anchor+" 日方案，收益差 "+pts(z.vs_matched)+" 个百分点。";
 $("gridSummary").textContent=D.periods[period()]+"，25 组中 "+rows.filter(z=>z.delta>0).length+" 组高于初次上限，"+rows.filter(z=>z.vs_matched>0).length+" 组高于早期持有时长匹配的对照。相邻方案高度相关。";
}
function lengthTab(){
 const here=x=>x.period===period();
 const rows=D.length.filter(x=>here(x)&&["20/40","20/60","25/45","30/50","30/60","35/55"].includes(x.first+"/"+x.limit));
 table("limits",["初次 → 最终","笔数","胜率","原期限收益","延长后收益","收益差（点）","平均天数","亏 ≥20%","相近期限","与相近差（点）"],rows.map(x=>[x.first+" → "+x.limit,num(x.n),pct(x.win),pl(x.ref),pl(x.ret),pts(x.delta),val(x.days),pct(x.loss20),x.equal+" 日",pts(x.excess)]),rows.findIndex(x=>x.first===30&&x.limit===50));
 const ref=D.lengthStats.find(x=>here(x)&&x.key==="r30_50"&&x.refkey==="D34");
 const adj=D.corrected.find(x=>x.key==="r30_50"&&x.ref==="D34");
 $("matchedText").textContent=(ref?"30 → 50 日相对固定 34 日多出 "+pts(ref.delta)+" 个百分点。95% 分块参考区间 "+range(ref.gain_lo,ref.gain_hi)+"。":"此时段未单列 34 日区间检验。")+"2011 年起的期限组年度多重比较校正 p = "+val(adj.adjusted,3)+"，仍需新的未来样本。";
 grid();
 const r=D.matched.filter(x=>here(x)&&["keep_recent_high_60","keep_under_40","keep_under_60","recover0_40","recover0_60"].includes(x.key));
 table("random",["规则","原收益","同日分配延长名额","实际规则","选择贡献（点）","实际平均日数","对照平均日数"],r.map(x=>[pretty(x.key),pl(x.ret_cash),pl(x.ret_random),pl(x.ret),pts(x.own),val(x.days),val(x.days_random)]));
 table("switchTime",["交换退出时间","范围","原规则收益","交换时间后","差额（点）","平均天数（原 → 交换）"],D.blends.filter(here).map(x=>[x.first+" → "+x.limit,x.scope==="cohort"?"当时仍有资格":"仅延期组",pl(x.ret),pl(x.control),pts(x.delta),val(x.days)+" → "+val(x.matched_days)]));
 const tags={kept:"第 19 日决定延期",mild:"未盈利，亏损不超 5%",medium:"亏 5% 至 10%",deep:"亏 10% 至 20%",worst:"亏超过 20%",reached:"后来触及保本线",still:"走到时间上限",opposite:"原看空提示平仓"};
 table("buckets",["分组","笔数","原 20 日均值","延期均值","胜率","亏 ≥20%","变亏为盈","变盈为亏"],D.reasonsLong.filter(x=>here(x)&&x.cap===60&&tags[x.bucket]).map(x=>[tags[x.bucket],num(x.n),pl(x.base_ret),pl(x.ret),pct(x.win),pct(x.loss20),num(x.saved),num(x.worse)]));
}
function shorts(){
 const aa=["S60","S20","clock_lose_20","clock_high_20","admit_notdual","sprofit20","net20_40","net15_60","cstop30"];
 table("shortPanel",["方案","参与笔数","胜率","含跳过均收益","曾亏 ≥20%","净亏 ≥20%","曾亏 ≥100%","盘中 ≥100%","最终 ≥100%"],
 aa.map(k=>{const x=outcome(k);return [pretty(k,true),num(x.used),pct(x.win),pl(x.ret),pct(x.risk),pct(x.loss20),num(x.hard),num(x.hard_intra),num(x.wiped)]}));
 const b=outcome("S60"),r=outcome("net20_40");
 $("shortNote").textContent="加上跌 20% 止盈和涨 40% 保护，曾亏损达到名义金额的记录从 "+b.hard+" 笔变为 "+r.hard+" 笔。同时，最终净亏至少 20% 的比例从 "+pct(b.loss20)+" 变为 "+pct(r.loss20)+"。有的行情在回补后恢复了。";
 const limit=+$("target").value;
 const data=D.hazard.filter(z=>z.threshold===limit);
 const initial=D.before.find(z=>z.outcome==="loss"+limit&&z.variant==="technical"&&z.band===0);
 const simple=D.before.find(z=>z.outcome==="loss"+limit&&z.variant==="volatility"&&z.band===0);
 const rows=[["开仓前",num(initial.n),val(initial.auc,3),val(simple.auc,3)+"（ATR）","—","—","—","—"]];
 for(const age of [1,3,5,10,20]){
  const x=data.find(z=>z.age===age&&z.model==="logit"),y=data.find(z=>z.age===age&&z.model==="price");
  rows.push(["第 "+age+" 日",num(x.at_risk),val(x.auc,3),val(y.auc,3),pct(y.target_if_flagged),pct(y.target_if_not),num(y.hard),pl(y.ret)]);
 }
 table("aucTable",["时点","尚在风险中","多指标 AUC","单指标 AUC","按涨幅高风险组","其余组","回补后曾亏 100% 笔数","全部均收益"],rows);
 const y=data.find(z=>z.age===10&&z.model==="price");
 $("aucText").textContent="第 10 日按单一涨幅划分，"+num(y.called)+" 笔被标为高风险，若全部在次开尝试回补，原 11,309 笔的平均净收益从 "+pct(y.ref)+" 变为 "+pct(y.ret)+"，曾亏 100% 的交易从 "+y.ref_hard+" 笔变为 "+y.hard+" 笔。高风险组比例是之后首次出现目标风险的历史频率。";
}
function universe(){
 const side=+$("which").value,stage=$("stage").value,k=$("by").value,s=$("search").value.trim().toLowerCase();
 const rows=D.summary.filter(x=>x.period===period()&&x.side===side&&(!stage||x.stage===stage)&&(!s||(x.label+" "+x.key+" "+label(x.key)).toLowerCase().includes(s)));
 rows.sort((a,b)=>(["ret","win"].includes(k)?-1:1)*((a[k]??0)-(b[k]??0)));
 if(!rows.some(x=>x.key===factor)&&rows.length)factor=rows[0].key;
 $("found").textContent="当前显示 "+rows.length+" 组。点击规则名称展开下方的跨期比较。";
 table("ranking",["条件","阶段","参与数","胜率","均收益","变化（点）","曾亏 ≥20%","最终亏 ≥20%","平均回撤","平均天数","代码"],
 rows.map(x=>['<button data-pick="'+x.key+'">'+esc(x.label)+'</button>',x.stage==="first"?"首轮":"追加",num(x.used),pct(x.win),pl(x.ret),pts(x.delta),pct(x.risk),pct(x.loss20),pct(x.dd),val(x.days),x.key]),rows.findIndex(z=>z.key===factor));
 $("factor").textContent=rows.length?label(factor):"没有匹配条件";
 $("eras").hidden=$("interval").hidden=!rows.length;
 if(!rows.length)return;
 table("eras",["区间","笔数","胜率","原均值","均值","收益差（点）","日期等权差（点）","少亏或多赚","多亏或少赚"],
 Object.entries(D.periods).map(([e,n])=>{const x=outcome(factor,e);return [n,num(x.n),pct(x.win),pl(x.ref),pl(x.ret),pts(x.delta),pts(x.delta_day),pts(x.gain),pts(-x.cost)]}));
 const stat=D.interval.find(z=>z.key===factor&&z.period===period()&&z.refkey===(side===1?"L20":"S60"));
 const test=D.multiple.find(z=>z.key===factor&&z.metric==="ret");
 $("interval").textContent=(stat?"120 日分块的收益差 95% 参考区间 "+range(stat.gain_lo,stat.gain_hi)+" 个百分点。":"此项没有单列分块区间。")+(test?"2011 年起按年符号翻转，联合检查 "+test.n_tests+" 个比较，校正后 p = "+val(test.adjusted,4)+"。":"");
}
function checks(){
 const keys=["keep_recent_high_60","lost26_trend_40","clock_high_20","clock_lose_20","admit_notdual","combine10_30"];
 table("presel",["规则","性质","早期收益差","2019 起收益差","2022 起收益差","2011 起收益差","旧年段收益差"],keys.map(k=>[pretty(k),Object.values(D.choices).includes(k)?"早期筛选":"事前假设",...["early","test","late","full","old"].map(e=>pts(outcome(k,e).delta))]));
 table("annual",["方向","计价笔数","原基准","逐年重选","收益差（点）","基准曾亏 ≥20%","重选曾亏 ≥20%"],D.walkSum.map(z=>[dir(z.side),num(z.n),pl(z.ref),pl(z.ret),pts(z.delta),pct(z.ref_risk),pct(z.risk)]));
 table("samples",["区间","方向","原开仓","有 60 日历","复权断点","保留","第 60 日缺报价"],D.sample.map(z=>[D.periods[z.period],dir(z.side),num(z.entered),num(z.available),z.isolated,num(z.selected),num(z.unquoted)]));
}
function periodUpdate(){lengthTab();shorts();universe()}
for(const [k,v] of Object.entries(D.periods))opt("period",k,v);
for(const k of ["side","view","era","more"])$(k).onchange=live;
for(const k of ["which","stage","by"])$(k).onchange=universe;
$("search").oninput=universe;$("period").onchange=periodUpdate;$("target").onchange=shorts;
document.addEventListener("click",e=>{
 const t=e.target.closest("button");if(!t)return;const data=t.dataset;
 if(data.tab){
  for(const el of document.querySelectorAll(".panel"))el.hidden=el.id!==data.tab;
  for(const el of document.querySelectorAll("[data-tab]"))el.classList.toggle("on",el.dataset.tab===data.tab);
  $("periodBox").hidden=!["breakeven","hazard","universe"].includes(data.tab);window.scrollTo(0,0)
 }
 if(data.live){current=data.live;live()}
 if(data.row){tile=[+data.row,+data.col];grid()}
 if(data.pick){factor=data.pick;universe();$("factor").scrollIntoView({block:"center"})}
});
$("periodBox").hidden=true;
live();periodUpdate();checks();
