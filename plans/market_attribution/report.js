"use strict";
const $=k=>document.getElementById(k);
const fmt=(x,n=2)=>x==null||!Number.isFinite(+x)?"—":(+x).toFixed(n);
const pct=(x,n=2)=>x==null||!isFinite(x)?"—":fmt(x*100,n)+"%";
const val=(x,n=2)=>x==null?"—":(x>0?"+":"")+fmt(x*100,n);
const num=x=>x==null?"—":Number(x).toLocaleString("zh-CN");
const ink="#18354a",teal="#097464",blue="#376baa",rust="#bd5a30",gray="#566e7b",gold="#9f6b15";
let period="test",weight="trade",cap=1,focus=D.dates.indexOf("2024-02-05");
const rows=(key,p=period)=>D[key].filter(a=>a.period===p);
const gate=(name,scope="live",p=period)=>rows("effects",p).find(a=>a.key===name&&a.scope===scope);
const selectSummary=(p=period,w=weight,s=1)=>rows("summary",p).find(a=>a.side===s&&a.scope==="priced"&&a.weight===w);
const timeLabel=w=>({trade:"每笔等权",date:"每日等权",wave:"每轮等权"}[w]);
function table(id,cols,lines,highlight=-1){
  $(id).innerHTML="<table><thead><tr>"+cols.map(c=>`<th>${c}</th>`).join("")+"</tr></thead><tbody>"+
    lines.map((line,i)=>`<tr class="${highlight===i?'active':''}">${line.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")+"</tbody></table>";
}
function card(k,v,s,color=teal){
  return `<div class="stat" style="border-color:${color}"><strong>${k}</strong><b>${v}</b>${s}</div>`;
}
function attribution(){
  const a=selectSummary(),mode=weight==="wave"?"date":weight;
  const part=rows("matching").find(z=>z.control==="near"&&z.scope==="all"&&z.weight===mode);
  const conf=rows("bounds").find(z=>z.weight===mode&&z.block==="120");
  $("count").textContent=`${D.periods[period]} · ${num(a.n)} 笔 · ${a.dates} 个开仓日 · ${a.waves} 轮`;
  $("total").innerHTML=`<strong>${pct(a.net)}</strong><span>多头净收益均值　同期市场 ${pct(a.market)}，占 ${pct(a.market_share,1)}　·　${timeLabel(weight)}</span>`;
  const data=[["普通市场漂移",a.normal,"同年任意可比日期","#8596a6"],
              ["择时差额",a.timing,"同日市场比平时多出的部分",teal],
              ["相对市场的选股差额",a.selection,"含超跌风格与个股差异",blue]];
  const pos=data.reduce((s,z)=>s+Math.max(0,z[1]),0);
  $("parts").innerHTML=(a.normal>=0?`<div class="splitbar">${data.map(z=>`<i style="width:${pct(z[1]/pos,5)};background:${z[3]}"></i>`).join("")}</div>`:"")+
    `<div class="pieces">${data.map(z=>card(z[0],val(z[1])+" 个百分点",z[2],z[3])).join("")}</div>`;
  $("style").innerHTML=`在能找到相似股票的 <b>${num(part.n)}</b> 笔交易中，策略 ${pct(part.net)}，相似股票 ${pct(part.ref)}，相差 <b>${val(part.edge)} 个百分点</b>，单项 95% 区间 [${val(part.lo)}, ${val(part.hi)}]。${weight==="wave"?"这一层按日等权。":""} `+
    (weight!=="wave"&&conf?.share_lo!=null?`按 120 日整段重抽，市场部分占比区间 ${pct(conf.share_lo,1)} 至 ${pct(conf.share_hi,1)}。`:"");
  const names={market:"同日合格股票等权",broad:"放宽至同期可报价股票",non_signals:"剔除当日所有买入提示",board:"相同板块",style:"相同板块、流动性与波动分组",dip:"分组再加折价和近期跌幅",near:"同板块最相似的 15 只无提示股票",own_clock:"同一只股票在同年任意可比日"};
  const all=rows("controls").filter(z=>z.weight===mode);
  $("ctrlTitle").textContent=timeLabel(mode)+" · 相同样本两边比较";
  table("peers",["参考组","交易覆盖","策略","参考组","相差（百分点）","策略领先比例"],
    all.map(r=>[names[r.control],pct(r.coverage,1),pct(r.strategy),pct(r.ref),val(r.edge),pct(r.outperform,1)]),all.findIndex(r=>r.control==="near"));
  table("indexTable",["价格指数","同钟样本","指数自然涨跌","同费用估值","策略","差额（点）"],
      rows("index").filter(x=>x.weight===weight).map(x=>[x.name,num(x.covered),pct(x.raw),pct(x.net),pct(x.strategy),val(x.edge)]));
  table("eraTable",["时期","日期数","多单均值","同期市场","择时差额（点）","选股差额（点）","市场占比"],
      ["old","early","middle","late","test","full"].map(p=>{const r=selectSummary(p);return [D.periods[p],r.dates,pct(r.net),pct(r.market),val(r.timing),val(r.selection),pct(r.market_share,1)]}));
  const fixed=rows("fixed").filter(x=>x.scope==="entries"&&x.weight===weight);
  table("fixed",["固定持有期","完成观察","策略","普通市场","同期市场","选股差额（点）","市场占比"],
         fixed.map(r=>[r.horizon+" 日",num(r.n),pct(r.net),pct(r.normal),pct(r.market),val(r.selection),pct(r.share,1)]));
  const place=rows("replica").find(x=>x.horizon===20&&x.weight===mode);
  $("shift").textContent=`将每年信号日期在该年可比较交易日内循环平移 20,000 次，保留同日聚集。${timeLabel(mode)}、统一 20 日时，实际市场 ${pct(place.market)}，随机日期平均 ${pct(place.normal)}，随机结果至少达到实际结果的比例约 ${pct(place.p_plus)}。这是历史对照。`;
  const s=selectSummary(period,weight,-1);
  $("shortSide").textContent=`独立模拟空头 ${num(s.n)} 笔，方向净收益 ${pct(s.net)}，同日市场模拟空头 ${pct(s.market)}。最长计划 60 日，未计券源、保证金和强平，未计入多头资金回放。`;
}
function funds(){
  const cas=rows("cap").filter(r=>r.capacity===cap);
  const pa=rows("frequency").filter(r=>r.bound===cap);
  const r=cas.find(z=>z.key==="always"),w=cas.find(z=>z.key==="weak80");
  const p=pa.find(z=>z.key==="weak80"&&z.method==="gap4");
  const a=[["原节奏",r,gray],["80% 门槛",w,teal],["80% ＋ 间隔 4 日",p,blue]];
  $("numbers").innerHTML=a.map(([k,z,c])=>card(k,"年化 "+pct(z.annual),`最大回撤 ${pct(z.mdd)}　·　${z.batches} 批`,c)).join("");
  $("cashText").innerHTML=`原策略在 ${D.periods[period]} 累计盈利 ${pct(r.total)}。按各批实际投入金额，市场共同贡献 <b>${val(r.market_credit)} 个百分点</b>，选股差额 <b>${val(r.picked)} 个百分点</b>，市场占利润 ${pct(r.share,1)}。其中不足 5 只成交的批次有 ${r.small_n} 批，贡献 ${val(r.small_gain)} 个百分点。`;
  table("funded",["开仓规则","投入批次","空仓日占比","累计收益","年化","回撤","市场篮子年化","最大回撤谷底"],
     a.map(([k,z])=>[k,z.batches,pct(z.no_buy,1),pct(z.total),pct(z.annual),pct(z.mdd),pct(z.market_annual),z.trough]));
  table("drawdown",["策略","收盘最大回撤","开收盘最大回撤","极端压力回撤","压力谷底日"],rows("session").filter(v=>v.bound===cap).map(v=>[v.key==="always"?"原节奏":v.method==="none"?"80% 门槛":"80% ＋ 间隔 4 日",pct(v.close_dd),pct(v.open_close),pct(v.stress),v.stress_date]));
  drawCurve();
}
