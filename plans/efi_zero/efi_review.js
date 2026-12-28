"use strict";
const $=k=>document.getElementById(k),fmt=(v,n=2)=>v==null?"—":Number(v).toFixed(n),
 pc=(v,n=2)=>v==null?"—":fmt(100*v,n)+"%",pp=(v,n=2)=>v==null?"—":(v>0?"+":"")+fmt(100*v,n),
 num=v=>v==null?"—":v.toLocaleString("zh-CN"),ci=a=>`[${pp(a.lo)}, ${pp(a.hi)}]`,
 pval=x=>x<.001?"<0.001":fmt(x,3),txt=(x,y,t,color="#516777",size=13,anchor="start",bold=false)=>`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${bold?650:400}" text-anchor="${anchor}" dominant-baseline="middle">${t}</text>`,
 line=(x,y,a,b,col="#e4ebed",w=1,d="")=>`<line x1="${x}" x2="${a}" y1="${y}" y2="${b}" stroke="${col}" stroke-width="${w}" stroke-dasharray="${d}"/>`,
 rect=(x,y,w,h,c,r=0)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" rx="${r}"/>`,
 dot=(x,y,c,r=5)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="1.4"/>`,
 svg=(w,h,code)=>`<svg xmlns="http://www.w3.org/2000/svg" class="fig" viewBox="0 0 ${w} ${h}">${code}</svg>`,
 red="#bf4931",green="#077660",blue="#195eac",ink="#153248";
const labels={full_vs_rest:"完整条件 vs 其余同侧",one_vs_away:"靠近一次 vs 其余同侧",twice_vs_one:"连续两次 vs 仅一次",half_vs_slow:"已减半 vs 未减半"};
let side=1,horizon=20;
function table(id,cols,rows,focus=-1){
  $(id).innerHTML="<table><thead><tr>"+cols.map(a=>`<th>${a}</th>`).join("")+"</tr></thead><tbody>"+rows.map((arr,i)=>`<tr class="${i===focus?'active':''}">${arr.map(a=>`<td>${a}</td>`).join("")}</tr>`).join("")+"</tbody></table>";
}
function forest(){
  const d=D.main.filter(a=>a.side===side&&a.horizon===horizon&&a.metric==="ret");
  const small=$("forest").clientWidth<650;
  const w=small?390:1000,H=small?274:225,L=small?10:210,R=w-(small?10:180),span=Math.ceil(Math.max(.001,...d.flatMap(a=>[Math.abs(a.lo),Math.abs(a.hi)]))*1000)/1000;
  const x=a=>(L+R)/2+(R-L)*a/(2*span);
  let body="";
  for(const v of [-span,-span*.5,0,span*.5,span]){
    body+=line(x(v),18,x(v),H-30,v===0?"#97abb3":"#e2e9ed",1,v===0?"":"4 4");
    body+=txt(x(v),H-14,v===0?"0":pp(v,2),ink,small?11:13,v===-span?"start":v===span?"end":"middle");
  }
  for(const [i,a] of d.entries()){
    const y=small?48+60*i:38+43*i,py=small?y-23:y,col=a.pair==="half_vs_slow"?green:blue;
    if(small)body+=rect(0,py-12,w,23,"#fff");
    body+=txt(3,py,labels[a.pair],ink,small?13:15,"start",true);
    body+=line(x(a.lo),y,x(a.hi),y,col,3)+line(x(a.lo),y-5,x(a.lo),y+5,col,1.5)+line(x(a.hi),y-5,x(a.hi),y+5,col,1.5)+dot(x(a.diff),y,col,6.5);
    body+=txt(w-2,py,`${pp(a.diff)}　p ${pval(a.holm).replace("<","&lt;")}`,col,small?13:15,"end",true);
  }
  $("forest").innerHTML=svg(w,H,body);
}
function render(){
  const filter=k=>D[k].filter(a=>a.side===side&&a.horizon===horizon);
  const m=(pair,metric="ret",h=horizon)=>D.main.find(a=>a.side===side&&a.horizon===h&&a.pair===pair&&a.metric===metric);
  const a=m("full_vs_rest"),b=m("half_vs_slow"),win=m("full_vs_rest","win");
  const word=side===1?"水下":"水上";
  $("primaryTitle").textContent=`${word} · 第 ${horizon} 个交易日`;
  $("sample").textContent=`${num(a.left_n)} 条完整提示　${num(a.days)} 个配对日`;
  const tile=(title,v,left,right,unit)=>`<div class="focus"><h3>${title}</h3><b>${pp(v)} 个百分点</b><div>${unit}　${pc(left)} 对 ${pc(right)}</div></div>`;
  $("summary").innerHTML=tile("完整条件相对其余"+word+"股票",a.diff,a.left,a.right,"方向收益")+tile("同样靠近两次后，距离减半的增量",b.diff,b.left,b.right,"方向收益");
  $("interpret").textContent=`${side>0?"买侧正值表示股价上涨":"卖侧用股价涨跌幅的相反数，正值表示股价下跌"}。完整提示的方向命中率 ${pc(win.left)}，对照 ${pc(win.right)}。减半一项的收益差 95% 区间为 ${ci(b)} 个百分点。`;
  forest();
  table("main",["右侧为对照组","共同日期","条件收益","对照收益","差值（百分点）","95% 区间","条件命中","对照命中","校正 p · 命中"],Object.entries(labels).map(([k,title])=>{
    const x=m(k),y=m(k,"win");
    return [title,num(x.days),pc(x.left),pc(x.right),pp(x.diff),ci(x),pc(y.left),pc(y.right),pval(y.holm).replace("<","&lt;")];
  }),3);
  const base=filter("perf").find(v=>v.state==="sign"),all=filter("perf").find(v=>v.state==="random"),rule=filter("perf").find(v=>v.state==="rule");
  $("basis").textContent=`两边都靠近两次时，减半组 ${num(b.left_n)} 条、未减半组 ${num(b.right_n)} 条。若不要求每天两边都有样本，全部${word}日方向收益 ${pc(base.date_ret)}，同期全市场可观察股票 ${pc(all.date_ret)}。完整条件扣两边各 0.10% 后方向收益 ${pc(rule.date_net)}。`;
  table("timeTable",["期限","条件方向收益","其余同侧","差值（百分点）","校正 p · 收益","条件命中率","其余同侧命中率"],[5,10,20,60].map(n=>{
    const v=m("full_vs_rest","ret",n),w=m("full_vs_rest","win",n);
    return [n+" 日",pc(v.left),pc(v.right),pp(v.diff),pval(v.holm).replace("<","&lt;"),pc(w.left),pc(w.right)];
  }),[5,10,20,60].indexOf(horizon));
  const parts=k=>filter("ratios").find(d=>d.condition===k);
  $("flat").textContent=`${word}完整提示里，${pc(parts("flat").share)} 在触发当天平收，其中连续两天平收的占完整提示 ${pc(parts("flat_twice").share)}。另有 ${pc(parts("adverse").share)} 当日${side>0?"还在下跌":"仍在上涨"}。`;
  const turns=D.pivots.filter(r=>r.side===side&&r.criterion==="main");
  table("turnTable",["靠近阶段"+(side>0?"低点":"高点"),"条件组","对照组","差值（百分点）","95% 区间"],turns.map(t=>[labels[t.pair],pc(t.left),pc(t.right),pp(t.diff),ci(t)]),3);
  const t=filter("crossing")[0];
  $("wait").textContent=`同一只股票刚进入${word}后，在这一段连续合格、未过零的行情中等待，${horizon} 日内只有 ${pc(t.entry_share)} 的片段等到完整条件并可次开成交。在这些少数片段里，${pc(t.better)} 可以${side>0?"买得更低":"卖得更高"}，中位等待 ${t.median_delay} 日。它衡量的是入场价格改善，不是未来盈利概率。`;
  const c=filter("trend").filter(x=>x.period==="test"&&x.pair==="full_vs_rest");
  const names={all:"全市场",weekly:"周线同向",expanded:"周线同向＋均线带含 1 ATR 延伸",band:"周线同向＋仅均线带内",outer:"周线同向＋只看带外 1 ATR"};
  table("trend",["场景","条件样本","条件方向收益","其余同侧","收益差（百分点）","95% 区间"],c.map(a=>[names[a.scene],num(a.left_n),pc(a.left),pc(a.right),pp(a.diff),ci(a)]),4);
  $("policy").textContent=side===1?"原始 OR 买点中，只要日线最低进入双均线带就可以满足价格分支。因此 EFI 真正改变选择的，是均线带下方 1 ATR 这部分。周 EMA13、26 都要上行，只采用收盘时已完成的周线。":"这是研究用镜像，周 EMA13、26 同降，日线最高进入均线带或高出上沿不超过 1 ATR。";
  const zz=filter("overlay"),orig=zz.find(z=>z.screen==="all"),full=zz.find(z=>z.screen==="full");
  $("over").textContent=`保留上一轮有条件延长方案中可核对 EFI 状态的提示，${num(orig.n)} 条中只剩 ${num(full.n)} 条符合完整条件。与同日被过滤掉的提示比较，共 ${num(full.paired_days)} 个配对日，方向收益差 ${pp(full.delta)} 个百分点，未校正 95% 区间 [${pp(full.ci_low)}, ${pp(full.ci_high)}]。`;
  const era={early:"2011—2018",middle:"2019—2021",late:"2022 年起",test:"2019 年起",old:"1997—2010",full:"2011 年起",recent:"最近四年"};
  const byPeriod=filter("trend").filter(x=>x.scene==="all"&&x.pair==="full_vs_rest");
  table("calendar",["信号所处时段","共同日期","条件收益","其余同侧","收益差（百分点）","95% 区间"],byPeriod.map(x=>[era[x.period],num(x.days),pc(x.left),pc(x.right),pp(x.diff),ci(x)]));
  const kind={date:"同日比较",move_vol:"同日涨跌幅、量比接近",position:"同日板块、均线位置、波动及动量接近",combined:"以上条件一起匹配",stock_and_date:"股票及日期固定效应",no_flat:"剔除当日平收",no_actions:"排除补过分派记录的股票",clean:"额外排除受限或可疑报价",nonoverlap:"同股触发后同期限内不再计入"};
  const rows=filter("match").concat(filter("check"),filter("paths")).filter(x=>x.pair==="full_vs_rest"&&x.metric==="ret");
  table("robust",["检验","匹配保留比例","收益差（百分点）","95% 区间"],rows.map(x=>[kind[x.model||x.variant],pc(x.share),pp(x.diff),ci(x)]));
}
