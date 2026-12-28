function eventTable(r){
  const sell=side<0,base=D.base[side],primary=r.verdict["20"];
  $("caption").textContent=(r.market?"市场条件按各自信号日期择时，两组日期不重叠。":"个股条件在同一天、同方向的提示中比较。")+
      `20 日原提示 ${num(r.h[20].n)} 条，状态成立 ${num(r.h[20].yes)} 条，不成立 ${num(r.h[20].no)} 条，无法判定 ${num(r.h[20].unknown)} 条。`;
  table("events",["期限",r.market?"日期数":"配对日","保留提示","方向胜率","股价涨跌","提示净均值","两组差（点）","95% 区间","同来源差（点）","校正 p"],[5,10,20,60].map(h=>{
    const v=r.h[h],check=r.verdict[h];
    return line([h+" 日",num(v.days),pct(v.retention),pct(v.kept_win),pct(v.kept_price),pct(v.kept_net),
           change(v.delta),ci(v.low,v.high),change(v.within),pval(check?.holm)],null,Boolean(check?.review));
  }));
  $("strength").innerHTML=`<details><summary>看状态成立和不成立两组的原始表现</summary><div class="scroll" id="groups"></div><p class="note">固定期限从次日开盘起算，第 N 日按收盘估值。两组原始表现只看有对照的日期。上面“提示净均值”用全部保留提示逐条等权。卖侧的方向净收益按成交价格之比模拟卖空，股价涨跌列则始终按自然涨跌计算。</p></details>`;
  table("groups",["期限","成立条数","不成立条数","成立方向收益","不成立方向收益","成立胜率","不成立胜率","成立股价变化","不成立股价变化"],
    [5,10,20,60].map(h=>{const o=r.h[h];return line([h+" 日",num(o.paired_left),num(o.paired_right),pct(o.yes_net),pct(o.no_net),pct(o.yes_win),pct(o.no_win),pct(o.yes_natural),pct(o.no_natural)])}));
  table("ranks",["每日上限","总名额","拥挤日","能改变排序的日期","随机期望","优先期望","差值（点）","95% 区间","排序校正 p"],[1,5,10].map(k=>{
    const t=r.rank[k]||{};return line([k,num(t.seats),num(t.crowded),num(t.split),pct(t.base),pct(t.net),change(t.diff),ci(t.lo,t.hi),pval(t.holm)],null,k===5);
  }));
  const p=r.turn,t=base.turn;
  $("turns").innerHTML=p.groups?`<p>单条提示接近阶段${sell?"高":"低"}点的比例由 ${pct(t.precision)} 变为 ${pct(p.precision)}，市场转折覆盖由 ${pct(t.recall)} 变为 ${pct(p.recall)}。固定原来的 ${num(t.groups)} 串重复提示，至少一次命中由 ${pct(t.rate)} 变为 ${pct(p.rate)}。原有 ${num(p.lost)} 串命中会被完全过滤。</p>`:"未定向，未做过滤。";
  $("last").textContent=r.last.n?`保留该条件以后重排全部同向串，两侧共用各自最后一个提示。右端也获得下一次反向确认的${sell?"模拟空头":"多单"}有 ${num(r.last.n)} 笔，笔均 ${pct(r.last.net)}，胜率 ${pct(r.last.win)}。事后才知道哪一条是最后一条，且未完结的长周期没有进入样本。此组仅用于复盘，绝不作为可交易成绩或选因子依据。`:"该组没有完整的末次复盘样本。";
}
function limits(){
  if(side===1){
    $("specific").textContent="拆开买侧的旧组合，逐一移除其中一个条件。以下属于初筛后的解释性检查。";
    const names={broad:"完整 · 市场超跌＋深折价＋正常量",without_gate:"拿掉市场双重超跌",without_discount:"拿掉个股折价门槛",without_volume:"拿掉异常量排除",discount:"只看个股折价超过 10%",breadth80:"另看市场 80% 低于 EMA26"};
    table("mechanism",["逐股回放","多单笔数","胜率","笔均净收益","笔均变化（点）","等额增量（点）"],D.variant.filter(x=>x.period==="test"&&x.side===1&&names[x.key]).map(x=>line([names[x.key],num(x.n),pct(x.win),pct(x.net),change(x.lift_net),change(x.contribution)])));
    $("equity").textContent="市场双重超跌要求低于 EMA26 超过 10% 的有效股占比至少 20%，下偏超过 3 ATR 的占比至少 10%。非异常量要求当天未创 60 日量新高且低于之前 20 日平均成交量的三倍。市场条件在同一天不能选择个股。";
  }else{
    $("specific").textContent="从信号收盘和从次开量起，收益差可以反向。下表是条件成立组相对其余卖点的 20 日股价差，单位为百分点。差值为负说明该组随后更弱。";
    const names={jump:"当日上涨至少 9.5%",high:"收盘位于顶部 10%",upper:"模型判为触及收盘上限",repeat:"5 日内重复"};
    table("mechanism",["条件","隔夜差","从信号收盘算","从次开算","从再下一开盘算","排除触及上限后次开差"],Object.keys(names).map(key=>{
      const f=(stage,sub="all")=>pp(D.detail.find(x=>x.horizon===20&&x.key===key&&x.stage===stage&&x.sub===sub)?.diff);
      return line([names[key],f("gap"),f("close_base"),f("open_base"),f("day2_open"),f("open_base","other")]);
    }));
    const x=D.limits.find(x=>x.key==="jump");
    $("equity").textContent=`按原价格边界近似，涨幅至少 9.5% 组里有 ${pct(x.at_limit)} 收在模型上限。信号收盘价只用于分解行情，所有交易仍在下一开盘尝试。再下一开盘的比较另要求当天可卖。模拟空头结果不能直接用作持股退出规则。`;
  }
}
function select(r,scroll=false){
  if(!r)return;
  current=r;overview();showCatalog();detail();limits();refreshTape();
  if(scroll)$("results").scrollIntoView({behavior:"instant"});
}
function reset(){
  $("status").value="";$("family").value="";$("sort").value="default";$("search").value="";
  $("catalog").scrollTop=0;
}
function activate(s){
  side=s;
  document.querySelectorAll("#sides button").forEach(el=>el.classList.toggle("active",+el.dataset.side===side));
  const families=[...new Set(D.rows.filter(r=>r.side===side).map(r=>r.family))].sort((a,b)=>a.localeCompare(b,"zh-CN"));
  $("family").innerHTML='<option value="">全部分类</option>'+families.map(f=>`<option>${esc(f)}</option>`).join("");
  reset();select(D.rows.find(r=>r.side===s));
}
$("status").innerHTML='<option value="">全部证据等级</option>'+D.tags.map(k=>`<option>${k}</option>`).join("");
$("sides").onclick=e=>{if(e.target.dataset.side)activate(+e.target.dataset.side)};
for(const id of ["overviewTable","catalog"])$(id).onclick=ev=>{
  const item=ev.target.closest("tr[data-code]");
  if(!item)return;
  const y=$("catalog").scrollTop;select(query(item.dataset.code),true);$("catalog").scrollTop=y;
};
for(const id of ["sort","status","family"])$(id).onchange=()=>{$("catalog").scrollTop=0;showCatalog()};
$("search").oninput=()=>{$("catalog").scrollTop=0;showCatalog()};
$("reset").onclick=()=>{reset();showCatalog()};
activate(1);
