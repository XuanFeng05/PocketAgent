let mode="long",page="main";
const P=()=>$("era").value,V=()=>$("view").value,R=()=>$("rule").value;
const sides=()=>mode==="switch"?[1,-1]:[mode==="long"?1:-1];
const direction=s=>s===1?"多单":"空单";
const ruleNames=new Map(D.rules.map(q=>[q.name,q.label]));
const title=k=>esc(ruleNames.get(k));
const order=["reverse","asym","time20","cap20","time60","cap60","quiet3","soft","weak60","local"];
const keys=(k,a=1,v=V(),p=P())=>D.stats.find(x=>x.mode===mode&&x.side===a&&x.period===p&&x.rule===k&&x.view===v);
const type={closed:"仅已平仓",marked:"含期末估值",live:"仅未平仓"};
const byRule=k=>'<button data-key="'+k+'">'+title(k)+'</button>';
const score=x=>[direction(x.side),num(x.n),pct(x.win),pl(x.net),pl(x.median),val(x.med_days,1),val(x.mean_days,1),pct(x.loss20)];
const columns=["方向","笔数","胜率","平均净收益","中位收益","持有中位（日）","平均持有（日）","净亏 ≥20%"];
const menu=()=>[...new Set([...order,...D.rules.map(q=>q.name)])].filter(k=>D.stats.some(x=>x.mode===mode&&x.period===P()&&x.rule===k&&x.view==="marked"));
function rules(){
 const prior=R();
 $("rule").replaceChildren();
 const options=menu();
 for(const k of options)opt("rule",k,ruleNames.get(k));
 $("rule").value=options.includes(prior)?prior:"reverse";
}
function render(){
 const shortView=mode==="short";
 $("desc").textContent=(mode==="switch"?"双向允许同一开盘先平后开，两边独立计费。":shortView?"只有看空能开仓，看多只负责回补空单。":"只有看多能开仓，看空只负责平多。")+"未平仓单列估值。持有天数从开仓日起算，开盘离场不计离场日。";
 $("go").href="replay.html?mode="+mode+"&rule="+(D.available.includes(R())?R():"reverse");
 $("heading").textContent=ruleNames.get(R())+"　·　"+type[V()];
 $("summary").innerHTML=sides().map(s=>{
  const s0=keys(R(),s,"marked"),a=keys(R(),s);
  if(!a)return '<article><b>'+direction(s)+'</b><p>所选范围没有可计价的交易。</p></article>';
  return '<article><div class="row"><h3>'+direction(s)+'</h3><span class="tag">'+num(a.n)+' 笔计价　/　'+num(a.names)+' 只股票</span></div><div class="cards">'+
   card("盈利笔数占比",pct(a.win),"同日等权 "+pct(a.win_date))+
   card("平均单笔净收益",pl(a.net),"中位数 "+pct(a.median))+
   card("持有中位数",val(a.med_days,1)+" 日","平均 "+val(a.mean_days,1)+" 日")+
   card("净亏至少 20%",pct(a.loss20),"最差单笔 "+pct(a.worst))+'</div><div class="note">开仓 '+num(s0.total)+' 笔，已平 '+num(s0.closed)+' 笔，期末仍有 '+num(s0.open_count)+' 笔（其中末日缺报价 '+num(s0.stale_count)+' 笔）。另有 '+s0.unpriced+' 笔复权隔离。</div></article>';
 }).join("");
 const s=D.swt.find(z=>z.rule===R());
 $("reverseCount").textContent=(mode==="switch"&&P()==="full"&&s)?
  "对应全段共开 "+num(s.total)+" 笔。多转空 "+num(s.long_to_short)+" 次，空转多 "+num(s.short_to_long)+" 次。转向只在同一股票同一开盘先平后开时计数。":
  sides().map(i=>{const a=keys(R(),i,"marked");return a?direction(i)+"持有时忽略 "+num(a.repeated)+" 条同向提示，因信号平仓 "+num(a.by_signal)+" 笔，按上限退出 "+num(a.deadline)+" 笔。":""}).join(" ");
 const scopes=sides().flatMap(s=>["closed","live","marked"].map(v=>keys(R(),s,v))).filter(Boolean);
 table("scopes",["统计范围",...columns],scopes.map(x=>[type[x.view],...score(x)]),scopes.findIndex(a=>a.view===V()));
 const rows=menu().filter(k=>$("all").checked||order.includes(k)||k===R()).flatMap(k=>sides().map(s=>keys(k,s))).filter(Boolean);
 table("compare",["方案",...columns,"同日等权","按股票等权"],rows.map(x=>[byRule(x.rule),...score(x),pl(x.per_date),pl(x.per_name)]),rows.findIndex(z=>z.rule===R()));
 const eras=Object.keys(D.periods).flatMap(p=>sides().map(s=>keys(R(),s,V(),p))).filter(Boolean);
 table("eras",["区间",...columns],eras.map(x=>[D.periods[x.period],...score(x)]),eras.findIndex(x=>x.period===P()));
 const far=D.far.filter(x=>x.period===P()&&sides().includes(x.side));
 const labels={observed:"截至末日",known_end:"确认结束",repeated:"重复退出",repeat_known:"重复且已结束"};
 const comp=(x,y,fmt)=>fmt(x)+" → "+fmt(y);
 table("far",["范围","方向","同开仓笔数","日期不同","胜率（首 → 末）","收益（首 → 末）","持有中位（日）"],
  far.map(x=>[labels[x.option],direction(x.side),num(x.pairs),num(x.different),comp(x.first_win,x.far_win,pct),
    comp(x.first,x.far,pct),comp(x.first_days,x.far_days,z=>val(z,1))]));
 const reals=["reverse","quiet1","quiet3","cap20","cap60","asym"].flatMap(k=>sides().map(s=>keys(k,s,"marked"))).filter(Boolean);
 table("real",["做法",...columns],reals.map(x=>[title(x.rule),...score(x)]));
 const selected=x=>x.period===P()&&sides().includes(x.side);
 const pairs=D.fixed.filter(x=>selected(x)&&x.entries===$("entrySet").value);
 table("pairs",["方向","上限","反向条件","同批笔数","提前平仓","固定持有","遇反向即平","收益差（点）","95% 参考区间","胜率"],pairs.map(x=>{
  const ci=D.ci.find(z=>selected(z)&&z.side===x.side&&z.h===x.h&&z.alternative===x.alternative&&z.entries===x.entries&&z.length===120);
  return [direction(x.side),x.h+" 日",x.alternative==="weak"?"含普通量":"强反向",num(x.n),num(x.executed)+" · "+pct(x.share),pl(x.fixed),pl(x.net),pts(x.delta),ci?"["+pts(ci.lo)+", "+pts(ci.hi)+"]":"—",comp(x.fixed_win,x.win,pct)];
 }));
 table("same",["方向","上限","共同笔数","提前平仓数","胜率","平均收益","中位收益","净亏 ≥20%"],D.align.filter(selected).map(x=>[direction(x.side),x.h,num(x.n),num(x.switched),pct(x.win),pl(x.mean),pl(x.median),pct(x.loss20)]));
 const risks=D.risk.filter(x=>sides().includes(x.side)&&x.scope==="all"&&["reverse","soft","cap20","cap60","time20","time60","weak60"].includes(x.rule));
 table("exposure",["退出方式","方向","曾亏 ≥20%","曾亏 ≥50%","曾亏 ≥100% 笔数","最终亏 ≥100% 笔数","回撤中位","最差 5% 均值"],risks.map(x=>[title(x.rule),direction(x.side),pct(x.hit20),pct(x.hit50),num(x.broke),num(x.loss_all),pct(x.median_dd),pl(x.tail)]));
 table("after",["退出方式","方向","后续可计价","平仓有利","原股随后涨跌","多持 20 日的损益差（点）"],
  risks.filter(x=>x.extension_n&&["reverse","cap20","cap60"].includes(x.rule)).map(x=>[title(x.rule),direction(x.side),num(x.extension_n),pct(x.timely),pl(x.after20*x.side),pts(x.lift)]));
 table("stress",["退出方式","方向","主口径","严格子集均值","费用升至每边 0.3%","空头假设年费 6%"],
  risks.map(x=>{const a=D.risk.find(z=>z.rule===x.rule&&z.side===x.side&&z.scope==="clean");
    return [title(x.rule),direction(x.side),pl(x.mean),pl(a?.mean),pl(x.fee30),x.side===-1?pl(x.finance6):"—"]}));
}
function controls(){
 $("settings").hidden=page==="method";
 $("era").parentNode.hidden=page==="risk";
 $("view").parentNode.hidden=$("rule").parentNode.hidden=page!=="main";
 $("desc").hidden=page!=="main";
}
for(const [key,value] of Object.entries(D.periods))opt("era",key,value);
$("entrySet").onchange=$("rule").onchange=$("view").onchange=$("all").onchange=render;
$("era").onchange=()=>{rules();render()};
document.addEventListener("click",e=>{
 const el=e.target.closest("button");if(!el)return;
 if(el.dataset.tab){
   page=el.dataset.tab;
   for(const a of document.querySelectorAll(".page"))a.hidden=a.id!==page;
   for(const a of document.querySelectorAll("[data-tab]"))a.classList.toggle("on",a.dataset.tab===page);
   controls();window.scrollTo(0,0);
 }
 if(el.dataset.mode){
  mode=el.dataset.mode;
  for(const a of document.querySelectorAll("[data-mode]"))a.classList.toggle("on",a.dataset.mode===mode);
  rules();render();
 }
 if(el.dataset.key){$("rule").value=el.dataset.key;render();$("heading").scrollIntoView({block:"center"})}
});
rules();render();controls();
