function stats(){
  const p=$("period").value,scope=$("cohort").value,sideList=[1,-1],methods=["original","plus","balanced","watch"];
  const part=(name,s)=>D[name].filter(a=>a.period===p&&a.side===s);
  const find=(name,s,key,rule)=>part(name,s).find(a=>a.rule===rule&&a.scope===key);
  const compactName=k=>({original:"原始",plus:"加短期补报",balanced:"有条件延长",watch:"仅按价格延长",dense:"多报买点",extra:"只看短期新增",balanced_only:"只看条件延长新增",focus:"适中频率",wide:"高覆盖"}[k]||D.names[k]);
  const hitRows=[],ranges=[],cycles=[],market=[],directions=[],two=[],pairs=[],live=[];
  const align={enhanced_repeat:"repeat",enhanced_confirmed:"closed_repeat",enhanced_two:"equal_two",all:"all"}[scope];
  let html="";
  for(const s of sideList){
    const order=s>0?"买点":"卖点",title=s>0?"低点":"高点";
    const panel=find("matched",s,scope,"balanced");
    if(!panel)continue;
    const raw=find("matched",s,scope,"original");
    const timed=part("timing",s).find(x=>x.scope===align);
    const lines=[["原始至少一次",raw.hit_rate,"#95aabb"],
                 ["等量随机补报",timed?.random_same,"#758f9e"],
                 ["新方案末条",panel.last,"#3671bd"],
                 ["新方案任一条",panel.hit_rate,palette[tag(s)]]];
    html+=`<div class="bars"><b>${order}　${num(panel.hits)} / ${num(panel.n)} 串接近${title}</b>`+
      lines.filter(r=>r[1]!=null).map(([text,val,color])=>`<div class="mini"><span>${text}</span><i><em style="width:${pct(val)};background:${color}"></em></i><b>${pct(val)}</b></div>`).join("")+"</div>";
    for(const rule of methods){
      const m=find("matched",s,scope,rule);
      if(!m)continue;
      hitRows.push([order+" · "+compactName(rule),num(m.n),num(m.alerts),num(m.median_count),num(m.hits),pct(m.hit_rate),pct(m.first),pct(m.last),num(m.span)]);
    }
    const ci=part("intervals",s).find(x=>x.scope===align&&x.block===120&&x.measure==="edge");
    if(ci)ranges.push(`${order}比同向随机补报多 ${(100*ci.center).toFixed(2)} 个百分点，区间为 ${((ci.low)*100).toFixed(1)} 至 ${((ci.high)*100).toFixed(1)} 个百分点，共 ${num(ci.clusters)} 个非空时段`);
    for(const rule of methods){
      const a=find("waves",s,"all",rule);
      if(a)cycles.push([order+" · "+compactName(rule),num(a.n),num(a.length),pct(a.any_hit),pct(a.last),pct(a.price_only),pct(a.best_gap),pct(a.last_gap)]);
    }
    for(const rule of [...methods,"focus","wide"]){
      const a=part("coverage",s).find(x=>x.rule===rule);
      if(a)market.push([order+" · "+compactName(rule),num(a.n),num(a.targets),num(a.hits),pct(a.recall),pct(a.random_date),pct(a.precision),value(a.yield100*100)]);
    }
    const h=+$("hold").value||(s===1?20:60);
    for(const rule of ["original","extra","balanced_only","plus","balanced","watch","focus","wide"]){
      const a=part("direction",s).find(x=>x.rule===rule&&x.horizon===h);
      if(a)directions.push([order+" · "+compactName(rule),num(h),num(a.n),num(a.dates),show(a.gross),pct(a.win),show(a.net),show(a.median),show(a.date_net)]);
    }
    for(const key of ["two","three","more","repeat"]){
      const a=part("orders",s).find(x=>x.scope===key);
      if(a)two.push([order+" · "+({two:"恰好两条",three:"恰好三条",more:"四条以上",repeat:"全部重复"}[key]),num(a.denom),num(a.n),pct(a.better),pct(a.lower),pct(a.unchanged),delta(a.median),num(a.days)]);
    }
    for(const k of ["original","plus","balanced","dense"]){
      for(const scope2 of (k==="balanced"?["all","confirmed"]:["all"])){
        const a=part("pairs",s).find(x=>x.rule===k&&x.kind==="last"&&x.scope===scope2);
        if(a)pairs.push([leg(s)+" · "+compactName(k)+(scope2==="confirmed"?" · 已确认":""),num(a.n),num(a.rejected),num(a.provisional),pct(a.win),show(a.ret),show(a.median),num(a.median_days),num(a.later_lag)]);
      }
    }
    const choices=[["online","original","limits","原始 · 多20空60"],["online","plus","limits","短报 · 多20空60"],["online","balanced","limits","延长 · 多20空60"],["ranks","from2","limits","延长 · 第二条起 · 多20空60"],
      ["online","dense","limits","多报买点 · 多20空60"],
      ["online","balanced","live","延长 · 首次反向"],["ranks","from2","live","延长 · 第二条起反向"],
      ["online","balanced","quiet1","延长 · 静默1日"],["online","balanced","quiet3","延长 · 静默3日"],["online","balanced","quiet5","延长 · 静默5日"]];
    for(const [name,rule,m,label] of choices){
      const a=part(name,s).find(x=>x.rule===rule&&x.method===m&&x.scope===$("valuation").value);
      if(a)live.push([leg(s)+" · "+label,num(a.n),num(a.marked+a.stale_count),num(a.missed),pct(a.win),show(a.net),show(a.median),num(a.med_days),show(a.p05)]);
    }
  }
  $("hitbars").innerHTML=html;
  table("runTable",["信号","同一批串","提示数","每串中位条数","命中串","至少一次","首条","末条","跨度中位天数"],hitRows);
  const limits=[1,2,3,5,8,10,0],cells=limits.map(n=>{
    const data=sideList.map(s=>part("curve",s).find(x=>x.limit===n));
    return [n?"前 "+n+" 条":"全部保留",...data.flatMap(c=>[num(c.alerts),pct(c.rate),num(c.remaining)])];
  });
  table("countsTable",["保留上限","实际买入提示","买侧至少一次","仍错过的串","实际卖出提示","卖侧至少一次","仍错过的串"],cells);
  const criteria={"exact":"极值当日","tight":"前后 1 日 · 1%","primary":"前后 3 日 · 3%","loose":"前后 5 日 · 5%","intraday":"盘中极值 · 3 日 · 3%","intraday_loose":"盘中极值 · 5 日 · 5%"};
  table("criteriaTable",["参照标准","原始买","新方案买","只看末买","原始卖","新方案卖","只看末卖"],Object.entries(criteria).map(([key,text])=>[
    text,...sideList.flatMap(s=>{
      const a=part("checks",s).filter(x=>x.criterion===key),b=a.find(x=>x.rule==="balanced");
      return [pct(a.find(x=>x.rule==="original").rate),pct(b.rate),pct(b.last)];
    })]));
  $("bands").textContent="以有条件延长版本圈定同一批信号串，再回看各方案。空白日不断串。"+(ranges.length?ranges.join("。")+"。按首条日期每 120 个交易日分组，整组重抽 5,000 次，取中间 95%。仅供观察集中程度。":"随机对照及区间只在已计算的分组中显示。");
  const dense=part("dense",1).find(x=>x.scope==="repeat");
  $("denseInfo").textContent="这是看过各方向结果后再组合的探索。只放宽买侧的延长条件，按它自身的重复买点统计，共 "+num(dense.n)+" 串，任一条命中 "+pct(dense.hit)+"，同股同串等量随机补报 "+pct(dense.random)+"，只取末条命中 "+pct(dense.last)+"。每串中位 "+num(dense.median_count)+" 条。它的样本数与上方固定批次不同。";
  table("waveTable",["整段 · 全部双侧有界区间","区间数","中位天数","至少一次","末条","只限价格","最近价差中位","末条价差中位"],cycles);
  const waveRows=[];
  for(const s of sideList)for(const k of ["original","plus","balanced","dense"]){
    for(const type of k==="balanced"?["repeat","closed_repeat"]:["repeat"]){
      const a=find("own",s,type,k);
      if(a)waveRows.push([(s===1?"买点":"卖点")+" · "+compactName(k)+(type==="closed_repeat"?" · 已确认":""),num(a.n),num(a.length),pct(a.hit),pct(a.last),pct(a.price),pct(a.earlier),pct(a.later)]);
    }
  }
  table("ownTable",["各自配对","区间数","中位天数","至少一次","末条","只限价格","极值过早","极值过晚"],waveRows);
  table("marketTable",["提示","提示数","高低点数","独立命中","覆盖率","同日随机覆盖","每条命中率","每百条独立命中"],market);
  table("dirTable",["独立观察","交易日","笔数","提示日期数","股价平均","方向胜率","方向净均值","中位数","日期等权"],directions);
  table("twoTable",["末条对首条","完整串","可比较","改善","变差","持平","改善中位","中位间隔"],two);
  table("pairTable",["两端末条","计价笔数","不可计价","末端未定","胜率","笔均净收益","中位数","中位天数","确认等待"],pairs);
  table("liveTable",["逐日回放","计价笔数","全组期末估值","开仓未成","胜率","笔均净收益","中位数","中位天数","第5百分位"],live);
}
$("period").innerHTML=["test","full","early","middle","late","recent","old"].map(p=>`<option value="${p}">${D.periods[p]}</option>`).join("");
for(const id of ["period","cohort","hold","valuation"])$(id).onchange=stats;
stats();setup();
