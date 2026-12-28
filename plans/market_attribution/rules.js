function timing(){
  const obs=rows("table").filter(v=>v.subset==="all").sort((a,b)=>+b.above-+a.above);
  const g=gate("weak80"),d=rows("group").find(x=>x.scope==="all"&&x.selection==="first20");
  const same=gate("weak80","market");
  $("regime").textContent=`只看原策略实际开仓日。按日期等权，至少八成在均线下的日期比其余日期高 ${val(g.diff)} 个百分点。这是原交易的分组，不是改动策略后的结果。`;
  table("split",["当时环境","日期","多单笔数","组内均值 · 每日等权","同期市场","当组盈利的日期占比","期间一度亏两成的交易"],
    obs.map(v=>[v.above?"至少 80%":"不足 80%",v.dates,num(v.n),pct(v.date_net),pct(v.date_market),pct(v.positive_days),pct(v.mae20)]));
  $("evidence").innerHTML=`将原开仓日按至少相隔 20 日去重后，只剩 <b>${d.yes} 对 ${d.no} 天</b>，差额 ${val(d.diff)} 个百分点，95% 区间 [${val(d.lo)}, ${val(d.hi)}]。若完全不看个股信号，只要市场符合 80% 就观察未来 20 日，市场收益为 ${pct(same.left)}，对照 ${pct(same.right)}。${g.holm==null?"该时段只作跨期对照。":`复核期的 28 项比较中，原策略日期的校正 p 为 ${fmt(g.holm,4)}，全部市场日期为 ${fmt(same.holm,4)}。`}`;
  const z=rows("thresholds").filter(v=>v.bound===cap);
  table("levels",["按晚间收盘判断","原开仓日中满足","逐股回放笔数","笔均净收益","逐股胜率","资金年化","最大回撤","空仓日占比"],
    z.map(v=>[v.cut==="always"?"不加筛选":"至少 "+pct(+v.cut,1),v.yes??"全部",num(v.live_n),pct(v.live),pct(v.win),pct(v.annual),pct(v.mdd),pct(v.no_buy,1)]),z.findIndex(v=>Number(v.cut)===.8));
  const wait=rows("delay");
  table("delay",["等待方式","起始日期","最终进场日数","立即入场","等待后","等权差额（点）","差额区间（点）"],wait.map(v=>[
    (v.mode==="fixed"?"无条件延后 ":v.mode==="repair"?"含当天，最长等 ":"次日起等 ")+v.deadline+" 日",v.days,v.entry_days,pct(v.baseline),pct(v.waited),val(v.diff),`[${val(v.lo)}, ${val(v.hi)}]`]));
}
function stress(){
  const odds=rows("sparse");
  table("sample",["随机抽取","批数","年化中位","年化 5%—95%","最大回撤中位","回撤超过 15% 的比例"],
    odds.map(v=>[(v.policy==="always"?"原策略":"80% 门槛")+(v.gap>1?"＋间隔 4 日":""),v.batches,pct(v.annual_p50),
    `${pct(v.annual_p05)} 至 ${pct(v.annual_p95)}`,pct(v.dd_p50),pct(v.over15,1)]));
  const names=["old","early","middle","late","test","full"];
  table("periods",["五份资金 · 各段独立起算","不筛年化","80% 年化","80% ＋ 4 日年化","不筛回撤","80% 回撤","80% ＋ 4 日回撤"],
    names.map(p=>{const R=rows("frequency",p).filter(a=>a.bound===cap);
      const cards=[["always","none"],["weak80","none"],["weak80","gap4"]].map(([k,m])=>R.find(q=>q.key===k&&q.method===m));
      return [D.periods[p],...cards.map(x=>pct(x.annual)),...cards.map(x=>pct(x.mdd))];
    }),names.indexOf(period));
  const rules=rows("live");
  table("allGates",["其它择时条件 · 每批均分","回放笔数","笔均净收益","市场条件满足日","市场 20 日收益","校正 p","资金年化","最大回撤"],
      rules.map(v=>{
        const k=v.key,cmp=gate(k,"market"),money=rows("finite").find(z=>z.key===k&&z.slots===5);
        return [D.gates[k],num(v.n),pct(v.net),cmp?.yes??"—",pct(cmp?.left),fmt(cmp?.holm,4),pct(money.annual),pct(money.mdd)];
      }),1);
  const gs=rows("episodes");
  table("episodes",["开仓日期间隔超过","行情段","均值盈利段","市场上涨段","策略高于市场","每轮等权市场部分"],
        gs.map(x=>[x.gap+" 日",x.episodes,x.positive,x.market_up,x.outperform,pct(x.share,1)]));
  const orig=rows("finite").filter(x=>["always","weak80"].includes(x.key));
  table("slots",["每批均分 · 开关","资金份数","批次","年化","最大回撤","空仓日占比"],
     orig.map(v=>[v.key==="always"?"原节奏":"80% 门槛",v.slots,v.batches,pct(v.annual),pct(v.mdd),pct(v.no_buy,1)]));
}
function render(){
  for(const [id,key] of [["period",period],["weight",weight],["cap",cap]]){
    for(const b of $(id).querySelectorAll("button")){
      const selected=b.value===String(key);
      b.classList.toggle("on",selected);b.setAttribute("aria-pressed",String(selected));
    }
  }
  attribution();funds();timing();stress();drawEvent();
}
for(const name of ["period","cap","weight"])$(name).onclick=ev=>{
  const b=ev.target.closest("button");if(!b)return;
  if(name==="period")period=b.value;
  if(name==="cap")cap=Number(b.value);
  if(name==="weight")weight=b.value;
  render();
};
