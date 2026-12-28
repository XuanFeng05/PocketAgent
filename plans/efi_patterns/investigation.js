"use strict";
const $=id=>document.getElementById(id),fmt=(x,n=2)=>x==null?"—":Number(x).toFixed(n),
 pc=(x,n=2)=>x==null?"—":fmt(100*x,n)+"%",num=x=>x==null?"—":Number(x).toLocaleString("zh-CN"),
 pt=x=>x==null?"—":(x>0?"+":"")+fmt(x*100),ci=x=>`[${pt(x.lo)}, ${pt(x.hi)}]`,gain=x=>`<b class="${x>=0?'red':'green'}">${pt(x)}%</b>`,
 pval=v=>v<.001?"&lt;0.001":fmt(v,3),label=k=>({ef13:"EFI13",ef2:"EFI2",dp13:"价格 EMA13",dp2:"价格 EMA2"}[k]);
const red="#be422c",green="#08765f",blue="#175ca6",ink="#15394f",gold="#925200",gray="#546978";
function table(id,headers,rows,sel=-1){
  $(id).innerHTML='<table><thead><tr>'+headers.map(k=>`<th>${k}</th>`).join('')+'</tr></thead><tbody>'+
    rows.map((row,i)=>`<tr class="${i===sel?'selected':''}">${row.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")+"</tbody></table>";
}
let h=20;
function data(){
  const key=$("indicator").value;
  const pick=(ref,m="ret",n=h)=>D.bench.find(x=>x.key===key&&x.horizon===n&&x.metric===m&&x.ref===ref);
  const a=pick("no_div"),m=pick("market_common"),w=pick("no_div","win"),u=pick("market_common","win");
  $("context").textContent=`按 ${label(key)} 比较 ${num(a.days)} 个共同信号日。已形成底背离 ${num(a.left_n)} 次，同样破低收回但未背离 ${num(a.right_n)} 次。下面是第 ${h} 日收盘相对次开价格的平均变化。`;
  $("cards").innerHTML=[["有底背离",a.left,w.left],["同日随机",m.right,u.right],["未形成背离",a.right,w.right]].map(([k,r,win])=>`<div><strong>${k}</strong><b>${pt(r)}%</b><small>上涨 ${pc(win)}</small></div>`).join("");
  $("takeaway").innerHTML=`有背离比未背离差值 <b>${pt(a.diff)}</b> 个百分点。对随机买入的差值是 <b>${pt(m.diff)}</b> 个百分点，95% 区间 ${ci(m)}。${m.lo<=0&&m.hi>=0?"目前不能确认有超出随机的稳定收益。":"这是额外的历史观察，尚待新行情检验。"}`;
  table("bench",["观察期限","有背离","随机买入","未背离","与随机之差（百分点）","95% 区间","与未背离之差（百分点）"],[5,10,20,60].map(n=>{
    const v=pick("market_common","ret",n),z=pick("no_div","ret",n);
    return [n+" 日",pc(v.left),pc(v.right),pc(z.right),pt(v.diff),ci(v),pt(z.diff)];
  }),[5,10,20,60].indexOf(h));
  const items=D.probes.filter(x=>x.side===1&&["ef13","dp13","ef2","dp2"].includes(x.key));
  table("robust",["指标","期限","共同日期","有背离","未背离","差值（百分点）","校正 p"],items.map(x=>[label(x.key),x.horizon+" 日",num(x.days),pc(x.left),pc(x.right),pt(x.diff),pval(x.holm)]));
  const spike=(dir,k)=>D.levels.find(r=>r.key==="repeat_vs_first"&&r.side===dir&&r.metric===k);
  table("spikes",["EFI2 状态","首次样本","重复样本","首次收益","重复收益","首次跌一成","重复跌一成","风险差（百分点）"],[1,-1].map(s=>{
    const v=spike(s,"ret"),z=spike(s,"loss");
    return [s===1?"水下":"水上",num(v.right_n),num(v.left_n),pc(v.right),pc(v.left),pc(z.right),pc(z.left),pt(z.diff)]
  }));
  const method={day:"仅同日",atr:"再控制板块和波动",price:"再控制价格走势",volume:"再控制量比、振幅与规模"};
  table("controls",["重复与首次之差（百分点）","水下收益","水上收益","水下跌一成风险","水上跌一成风险"],Object.entries(method).map(([k,t])=>[t,...["ret","loss"].flatMap(metric=>[1,-1].map(s=>pt(D.stage.find(x=>x.metric===metric&&x.method===k&&x.side===s).diff)))]));
  const grade=D.screen.find(x=>x.horizon===h&&x.key==="volume"&&x.metric==="ret");
  $("sellDesc").textContent=`比较同日两倍量卖点与其余卖点，共 ${num(grade.days)} 个共同日期。第 ${h} 日股价分别变化 ${pc(grade.left)} 和 ${pc(grade.right)}，差 ${pt(grade.diff)} 个百分点。`;
  const name={normal:"普通",first:"首次两倍量",repeat:"重复两倍量",volume:"全部两倍量",all:"全部卖点"};
  table("grades",["当日状态","观察数","平均变化","中位变化","下跌比例","跌至少一成","涨至少一成"],D.grade.filter(x=>x.horizon===h).map(x=>[name[x.group],num(x.n),pc(x.mean),pc(x.median),pc(x.down),pc(x.loss10),pc(x.gain10)]));
  const waits=D.wait.filter(x=>x.scope==="all");
  table("waiting",["最多等待","可比较","等到放量","卖得更高","均价改善","中位改善","按日平均","按日 95% 区间（百分点）"],waits.map(x=>[x.horizon+" 日",num(x.n),pc(x.high_rate),pc(x.better),pc(x.event),pc(x.median),pc(x.diff),ci(x)]));
  const get=k=>D.wait.find(x=>x.horizon===20&&x.scope===k);
  $("waitNote").innerHTML=`以 20 日为例，${num(get("all").n)} 个可比较起点里，等到放量的 ${num(get("high").n)} 次平均改善 ${gain(get("high").event)}。到期仍未等到的 ${num(get("time").n)} 次平均变化 ${gain(get("time").event)}，另有 ${num(get("opposite").n)} 次出现反向信号。合计 ${gain(get("all").event)}。`;
  table("dailyTrade",["时期与模拟空头条件","计价笔数","胜率","笔均净收益","按日等权","第五百分位","名义亏损至少 100%"],D.simulation.filter(x=>["test","full","early","late"].includes(x.period)).map(x=>[
      ({test:"2019 年起",full:"2011 年起",early:"2011—18",late:"2022 年起"}[x.period])+" · "+({baseline:"原有提示",loud:"两倍量",cluster:"重复放量"}[x.rule]),num(x.n),pc(x.win),pc(x.net),pc(x.per_date),pc(x.p05),num(x.blown)]));
  table("original",["方向","检验","条件组","对照组","方向收益差（百分点）","95% 区间","校正 p"],[1,-1].flatMap(s=>["full_vs_rest","half_vs_slow"].map(k=>{
    const r=D.baseline.find(a=>a.pair===k&&a.horizon===h&&a.side===s&&a.metric==="ret");
    return [s>0?"水下买入":"水上卖出",k==="full_vs_rest"?"完整 vs 其余同侧":"减半 vs 未减半",pc(r.left),pc(r.right),pt(r.diff),ci(r),pval(r.holm)];
  })));
}
