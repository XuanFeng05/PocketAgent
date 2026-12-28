"use strict";
const $=id=>document.getElementById(id);
const esc=x=>String(x??"").replace(/[&<>"']/g,ch=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
const num=x=>x==null?"—":Number(x).toLocaleString("zh-CN");
const pct=(v,d=2)=>v==null||!Number.isFinite(+v)?"—":(v*100).toFixed(d)+"%";
const pp=x=>x==null?"—":(x>0?"+":"")+(x*100).toFixed(2);
const change=x=>x==null?"—":`<span class="${x>0?'up':x<0?'down':''}">${pp(x)}</span>`;
const ci=(a,b)=>a==null||b==null?"—":`[${pp(a)}, ${pp(b)}]`;
const pval=x=>x==null?"—":x<.0001?"&lt;0.0001":x.toFixed(4);
const state=r=>r.keep===1?"保留成立":r.keep===0?"跳过成立":"未定向";
const tag=r=>`<span class="tag g${D.tags.indexOf(r.tag)}">${r.tag}</span>`;
const periods=["test","early","middle","late","full","old"];
let side=1,current=null;
const query=k=>D.rows.find(r=>r.side===side&&r.code===k);
const getBase=()=>D.base[String(side)].trade.test;
function table(id,cols,rows){
  $(id).innerHTML="<table><thead><tr>"+cols.map(c=>`<th>${c}</th>`).join("")+"</tr></thead><tbody>"+
    rows.map(t=>`<tr class="${t.base?'base':t.code===current?.code?'focus':''}" ${t.code?'data-code="'+esc(t.code)+'"':''}>`+
    t.cells.map(x=>`<td>${x??"—"}</td>`).join("")+"</tr>").join("")+"</tbody></table>";
}
const line=(cells,code=null,base=false)=>({cells,code,base});
function overview(){
  const long=side===1,base=getBase();
  $("ovTitle").textContent=long?"买侧 · 先比较每笔质量和机会成本":"卖侧 · 方向提示和持股退出分开看";
  $("lead").textContent=long?"只有一条旧组合达到主候选标准。其主要作用是保留折价仍深的提示。下面还列出收益较高但受日期影响较大的对照。":"四条不同条件达到主候选标准。“收在顶部”与“创新高且收在顶部”高度重合。所有模拟空头结果只衡量方向，不代表实际可融券。";
  const list=long?["menu_buy_broad","market_down","prior_022","prior_051","prior_082"]:
      ["jump1","prior_093","menu_sell_latest_sideline","pulse_fast","menu_sell_new_r","menu_sell_v_rsi"];
  const rows=[line(["当前信号 · 无过滤","基准",num(base.n),pct(base.win),pct(base.net),pct(base.date_net),pct(base.p05),"—"],null,true)];
  for(const key of list){
    const r=query(key),a=r.tr;
    rows.push(line([(r.keep===0?"排除 · ":"")+esc(r.name),tag(r),num(a.n),pct(a.win),pct(a.net),pct(a.date_net),pct(a.p05),change(a.contribution)],key));
  }
  table("overviewTable",["点击查看明细","证据","计价笔数","胜率","笔均净收益","日期等权","最差 5% 分界","等额增量（点）"],rows);
  $("ovNote").textContent="等额增量为每笔同名义金额下，过滤后净收益合计减去基准合计，再除以基准笔数。正数表示总和改善，单位为百分点。没有资金复用、复利或仓位假设。第五百分位越低，左尾越差。";
}
function showCatalog(){
  const needle=$("search").value.trim().toLowerCase(),family=$("family").value,status=$("status").value,by=$("sort").value;
  const rows=D.rows.filter(r=>r.side===side&&(!family||family===r.family)&&(!status||status===r.tag)&&
         (!needle||[r.code,r.name,r.family,r.source].join(" ").toLowerCase().includes(needle)));
  if(by!=="default")rows.sort((a,b)=>(b.tr[by]??-Infinity)-(a.tr[by]??-Infinity));
  $("amount").textContent=`匹配 ${rows.length} / 433 项`;
  table("catalog",["结论","条件","分类","方向","交易数","胜率变化（点）","笔均变化（点）","等额增量（点）","左尾变化（点）"],rows.map(r=>{
    const t=r.tr;return line([tag(r),esc(r.name),esc(r.family),state(r),num(t.n),change(t.lift_win),change(t.lift_net),change(t.contribution),change(t.lift_p05)],r.code)
  }));
  if(!rows.length)$("catalog").innerHTML='<div class="strip">没有匹配项，请尝试其他关键词或重置筛选。下方保留上次选择。</div>';
}
function tile(title,val,info){
  return `<div class="tile">${title}<strong>${val}</strong>${info}</div>`;
}
function detail(){
  const r=current,b=getBase(),t=r.tr,live=t.n>0,w=r.wait;
  $("stage").innerHTML=tag(r);
  $("meta").textContent=`${side===1?"买侧":"卖侧"}　/　${r.family}　/　${r.source}　/　${r.code}`;
  $("name").textContent=r.name;
  const note=({主候选:"达到事先制定的事件和回放门槛，仍需核对集中度和机会成本。",
    低频观察:"通过方向检查，但保留的原提示不足 20%，仅列为低频观察。",
    探索线索:"只有部分证据成立，尚未通过全部主门槛。",
    未通过:"样本达到最低要求，但统计检验、跨期表现或交易回放未全部满足。",
    证据不足:"早段或复核段缺少足够配对日期或少数组样本。不能据此判定无效。",
    无法定向:"早期没有可比较的两组，或条件在既有信号中没有区分度，不用后期数据倒推方向。"}[r.tag]);
  let reason=`${state(r)}。${note}`;
  if(r.passed.length)reason+=` 主检验通过 ${r.passed.join("、")} 日。`;
  if(r.canonical!==r.code)reason+=` 与 ${r.canonical} 在本方向${r.same>0?"同义":"互补"}，只算一条线索。`;
  $("reason").textContent=reason;
  $("metrics").innerHTML=live?tile("计价交易",num(t.n)+" 笔",`相对基准笔数 ${pct(t.retention,1)}`)+
     tile("胜率",pct(t.win),`变化 ${change(t.lift_win)} 点`)+tile("笔均净收益",pct(t.net),`变化 ${change(t.lift_net)} 点`)+
     tile("日期等权收益",pct(t.date_net),`变化 ${change(t.lift_date_net)} 点`):"";
  $("flow").innerHTML=live?`<h3>原来 ${num(b.n)} 笔发生了什么？</h3>
    <div class="bar"><i style="width:${pct(t.same/b.n)};background:#4b8199"></i><i style="width:${pct(t.skip_loss/b.n)};background:#108674"></i><i style="width:${pct(t.skip_win/b.n)};background:#d6744c"></i></div>
    <p><b>保留 ${num(t.same)} 笔</b>　<span class="up">少做亏损 ${num(t.skip_loss)} 笔（${pct(t.skip_loss_pct,1)}）</span>　<span class="down">少做盈利 ${num(t.skip_win)} 笔（${pct(t.miss_win_pct,1)}）</span>　持平减少 ${num(t.skip_flat)} 笔。后续新开 ${num(t.added)} 笔，其中盈利 ${num(t.added_win)} 笔。</p>
    <p class="note">原有交易里，${num(t.left_by_admission)} 笔被条件直接拦下，另有 ${num(t.left_by_shift)} 笔因持仓时点改变而错过。等额增量 ${change(t.contribution)} 点。${num(t.marked)} 笔为期末估值。</p>`:"";
  $("warning").innerHTML=live?`<div class="strip warn">第五百分位 ${pct(t.p05)}，基准 ${pct(b.p05)}。持有期间曾逆向达到 20% 的比例 ${pct(t.path20)}，基准 ${pct(b.path20)}。${side<0?`模拟空头曾出现名义浮亏至少 100% 的有 ${num(t.path100)} 笔，终值仍亏至少 100% 的有 ${num(t.blown)} 笔。`:""}${r.bands.lo!=null?`按 120 日时间块重抽，笔均增量 95% 区间 ${ci(r.bands.lo,r.bands.hi)} 个百分点。`:""}</div>`:
    `<div class="strip">未得到足够的可计价交易。可查看下方状态成立和不成立组，或更换条件。</div>`;
  table("period",["时段","过滤后笔数","基准胜率","过滤胜率","基准笔均","过滤笔均","笔均增量（点）","等额增量（点）"],periods.map(k=>{
    const old=D.base[side].trade[k],u=r.p[k]||{};
    return line([D.periods[k],num(u.n),pct(old.win),pct(u.win),pct(old.net),pct(u.net),change(u.lift_net),change(u.contribution)],k,k==="test");
  }));
  const c=r.sum,sp=r.split;
  $("decomp").innerHTML=live?`<h3>选股与日期权重</h3>
    <p>笔均差 ${change(sp.diff)} 个百分点，其中 ${change(sp.dates)} 来自交易日期及其权重变化，${change(sp.within)} 为同日选股与持仓切换的剩余差异。这里用该日所有同向可入场提示的假设计价结果作共同参照。</p>
    <p>交易集中在 ${num(t.dates)} 个信号日。${c.big_day} 最密集，共 ${num(c.big_n)} 笔。笔数最多的五个日期合计占 ${pct(c.big5_pct)}。移除笔数最多的连续 60 个交易日后，剩余笔均 ${pct(c.omit60)}。</p>`:"";
  $("sale").innerHTML=side<0?`<h3>已有股票时，是否值得推迟卖出？</h3>`+
     (w.n?`<p>如果普通卖点未通过条件，最多等 20 个交易日。${num(w.n)} 个可比较起点中，${pct(w.better)} 卖得更高，平均卖价变化 ${change(w.net)}%，中位数 ${pct(w.median)}。按日期平均变化 ${change(w.diff)}%，区间 ${ci(w.lo,w.hi)} 个百分点。</p>
      <p class="note">原有多头 ${num(r.exits.held)} 笔中，只有 ${num(r.exits.by_signal)} 笔遇到提前反向退出，其中 ${num(r.exits.exit_rejected)} 笔会被该条件拦下。上面的等待检验独立假设持有股票，同一股票起点不重叠。原买点触发、到期或首个通过的卖点任一先到就退出，受限顺延。</p>`:"<p>此条件没有可比较的延迟卖出样本。</p>"):"";
  eventTable(r);
}
