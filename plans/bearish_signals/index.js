const p=()=>$("period").value,h=()=>+$("horizon").value;
const names=new Map(D.defs.map(z=>[z.key,z.label]));
const full=new Map(D.raw.map(z=>[[z.key,z.period,z.h].join("/"),z]));
const state=(key,era=p(),age=h())=>full.get([key,era,age].join("/"));
const main=(key="climax_q",gate="daily",era=p(),age=h())=>D.chosen.find(z=>z.gate===gate&&z.key===key&&z.period===era&&z.h===age);
const hd=["期限","信号日","可计价笔数","下跌率","扣费胜率","模拟净收益","同日随机","收益差（点）","盈亏比","盈利因子"];
const row=(a,label)=>[label,num(a.dates),num(a.n),pct(a.down),pct(a.win),pl(a.net),pl(a.random),pts(a.alpha),val(a.payoff),val(a.pf)];
const band=(x,y)=>x==null?"—":"["+pts(x)+", "+pts(y)+"]";
const codeLink=(s,dt)=>'<a href="replay.html?symbol='+s.symbol.slice(0,6)+'&date='+dt+'">'+esc(s.symbol)+" "+esc(s.name)+'</a>';
const countMean=arr=>arr.reduce((a,b)=>a+b,0)/arr.length;
function overview(){
 const a=main(),other=main("mirror","dual"),back=main("inverse","inverse");
 $("mainCards").innerHTML=card("扣费后胜率",pct(a.win),"同日随机 "+pct(a.random_win))+
   card(h()+" 日模拟做空收益",pl(a.net),"同日随机 "+pct(a.random))+
   card("相对随机的收益差",pts(a.alpha)+" 点","每边扣 0.10%")+
   card("平均盈利 / 平均亏损",val(a.payoff)+" 倍","总盈利 / 总亏损 "+val(a.pf)+" 倍");
 $("readout").textContent=D.periods[p()]+"，"+num(a.dates)+" 个信号日，"+num(a.n)+" 笔有完整起止价格。出现提示后，从次日开盘至第 "+h()+" 日收盘，价格下跌的比例为 "+pct(a.down)+"。"+(a.net<=0?(a.alpha>0?"相对同日股票较弱，但绝对模拟收益为负。":"本段没有显示看空优势。"):"同一股票可以反复入选。去重、费用及不确定性见「复验与数据」。");
 table("periods",hd,D.horizons.map(n=>row(main("climax_q","daily",p(),n),n+" 日")),D.horizons.indexOf(h()));
 table("aligned",["期限","相同记录数","胜率","净收益","同日随机","净亏 ≥20%"],D.aligned.filter(x=>x.period===p()).map(z=>[z.h+" 日",num(z.n),pct(z.win),pl(z.net),pl(z.random),pct(z.loss20)]));
 const choices=[[other,"原规则方向镜像"],[back,"倒数图直接重算"],[main("mirror"),"正常量超涨前五分之一，逐日"],[main("climax"),"异常量超涨，全部"],[a,"异常量超涨，前五分之一"]];
 table("chain",["条件",...hd.slice(1)],choices.filter(x=>x[0]).map(x=>row(...x)),choices.filter(x=>x[0]).length-1);
 $("warning").textContent="预警不等于见顶。固定看 2011 年以来的 20 日样本，约 59% 的记录在观察期内仍曾比次日开盘高出 10% 或更多。20 日结果最差的一笔模拟亏损超过初始名义金额的三倍。";
 table("eras",["区间",...hd.slice(1)],Object.entries(D.periods).map(([v,label])=>row(main("climax_q","daily",v),label)),Object.keys(D.periods).indexOf(p()));
 years();
}
function years(){
 const era=p()==="old"?"old":"full";
 const z=D.years.filter(y=>y.period===era&&y.h===h()).sort((a,b)=>a.year-b.year);
 const low=Math.min(-.01,...z.flatMap(y=>[y.net,y.net-y.alpha])),high=Math.max(.01,...z.flatMap(y=>[y.net,y.net-y.alpha]));
 const X=i=>80+1000*(i+.5)/z.length,Y=v=>244-191*(v-low)/(high-low),w=Math.min(19,370/z.length);
 let s=text(83,22,"蓝绿柱 · 模拟做空净收益",teal)+text(365,22,"灰柱 · 同日随机做空",ink)+text(1070,22,D.periods[era]+"  /  "+h()+" 日",ink,"end");
 for(let i=0;i<=4;i++){
   const v=low+(high-low)*i/4;
   s+=line(79,Y(v),1089,Y(v))+text(72,Y(v)+4,pct(v,1),ink,"end");
 }
 s+=line(79,Y(0),1089,Y(0),ink,1.2);
 z.forEach((v,i)=>{
   const vals=[v.net,v.net-v.alpha];
   s+='<g><title>'+v.year+" 年，模拟 "+pct(v.net)+"，随机 "+pct(vals[1])+"，差额 "+pts(v.alpha)+" 个百分点</title>";
   vals.forEach((u,j)=>s+='<rect x="'+(X(i)+w*(j-1))+'" y="'+Math.min(Y(u),Y(0))+'" width="'+(w-1)+'" height="'+Math.max(1,Math.abs(Y(0)-Y(u)))+'" fill="'+(j?"#9badb8":teal)+'"/>');
   s+=text(X(i),278,v.year,ink,"middle")+"</g>";
 });
 $("yearChart").innerHTML=s;
 $("yearText").textContent="图示 "+z.length+" 个信号年份中，"+z.filter(v=>v.net>0).length+" 年模拟收益为正，"+z.filter(v=>v.alpha>0).length+" 年跑赢同日随机空头。比较的是每年内信号的平均收益，窗口可能重叠。";
}
function mirroring(){
 const list=D.primary.filter(z=>z.period===p()&&z.h===h()&&z.method!=="aligned");
 const titles={mirror:"方向镜像",inverse:"倒数图"};
 table("mirrored",["方法","市场批次","可计价笔数","胜率","模拟净收益","随机做空","与随机差","去最佳批后","最差批","最佳批"],list.map(z=>[titles[z.key]+(z.method==="spaced"?" · 去重":" · 全部触发日"),z.events,num(z.obs),pct(z.win),pl(z.net),pl(z.random),pts(z.alpha),pl(z.ex_best),pl(z.min_day),pl(z.max_day)]));
 const key=$("mirrorMode").value;
 const a=list.find(z=>z.key===key&&z.method==="spaced");
 $("mirrorText").textContent=a?titles[key]+"的 "+a.events+" 批有效比较中，剔除最有利的一批后，模拟均收益从 "+pct(a.net)+" 变为 "+pct(a.ex_best)+"。同一天的股票共享行情，不能当作彼此独立的市场样本。":"这个区间没有足够的已到期事件。";
 const rows=D.events.filter(z=>z.key===key&&z.h===h()&&z.period===p());
 table("events",["信号日","观察起始","计价日","超 10% 占比","超 3ATR 占比","笔数","胜率","模拟收益","随机做空"],
   rows.reverse().map(z=>[h()===20?'<a href="replay.html?mode='+key+'&date='+z.date+'">'+z.date+'</a>':z.date,z.entry,z.end,pct(key==="mirror"?z.b:z.ib),pct(key==="mirror"?z.a:z.ia),z.n,pct(z.win),pl(z.net),pl(z.random)]));
 const checks=D.confirm.filter(z=>z.period===p()&&z.h===h()).sort((a,b)=>b.with_skips-a.with_skips);
 table("confirm",["等待条件","原始批次","已计价 / 原名单","胜率","确认后收益","同时随机","含跳过","立即对照","变化（点）"],checks.map(z=>[z.label,z.events,num(z.paired)+" / "+num(z.selected),pct(z.win),pl(z.net),pl(z.market),pl(z.with_skips),pl(z.original),pts(z.delta)]));
}
function selectFactor(){
 const k=$("factor").value;
 table("byEra",["期间","信号日","记录数","胜率","平均净收益","随机做空","同类做空","优于同类（点）","盈利年份"],
  Object.entries(D.periods).map(([e,label])=>{const a=state(k,e);return [label,a.dates,num(a.obs),pct(a.win),pl(a.net),pl(a.random),pl(a.peer),pts(a.style),a.net_years+" / "+a.years]}));
}
function ranking(){
 const q=$("lookup").value.toLowerCase().trim(),cat=$("family").value,k=$("sort").value;
 const z=D.defs.filter(a=>(!cat||a.family===cat)&&(!q||(a.key+a.family+a.label).toLowerCase().includes(q))).map(a=>({...a,...state(a.key)}))
   .filter(a=>!$("support").checked||(a.dates>=700&&a.obs>=5000)).sort((a,b)=>(b[k]??-999)-(a[k]??-999));
 $("count").textContent="显示 "+z.length+" / "+D.defs.length+" 组。点击名称在下方查看各时段。收益差单位为百分点。";
 table("all",["指标或条件","类别","日期","笔数","胜率","平均收益","随机","比随机","比同类","盈亏比","代码"],z.map(a=>['<button data-key="'+a.key+'">'+esc(a.label)+'</button>',esc(a.family),a.dates,num(a.obs),pct(a.win),pl(a.net),pl(a.random),pts(a.alpha),pts(a.style),val(a.payoff),a.key]),z.findIndex(a=>a.key===$("factor").value));
 selectFactor();
 table("walk",["期限","逐年所选规则数","信号日","胜率","平均净收益","随机做空","同类做空","正收益年数"],D.walk.map(a=>[a.h+" 日",a.num_rules,a.dates,pct(a.win),pl(a.net),pl(a.random),pl(a.peer),a.positive_years+" / 8"]));
 table("walkYears",["年份","当年选择","最近可用计价日","可计价笔数","胜率","模拟净收益","比随机（点）"],D.walkyears.filter(a=>a.h===h()).map(a=>[a.year,esc(names.get(a.key)),a.last_seen,num(a.obs),pct(a.win),pl(a.net),pts(a.alpha)]));
}
function risk(){
 const f=D.profiles.filter(a=>a.period===p()),a=f.find(z=>z.category==="all");
 $("riskCards").innerHTML=card("曾上涨 ≥10%",pct(a.up10),"按次开价至期间最高价")+card("曾下跌 ≥10%",pct(a.down10),"按次开价至期间最低价")+card("第 20 日仍净亏 ≥20%",pct(a.loss20),"含模拟双边费用")+card("最差单笔净收益",pl(a.worst),"以初始名义金额计，不设强平");
 const vals=D.paths.filter(z=>z.period===p()).sort((a,b)=>a.day-b.day);
 const X=i=>77+i*51,Y=v=>244-v*203;
 let s=text(77,23,"曾上涨 10% · 对空头不利",orange)+text(415,23,"曾下跌 10% · 对空头有利",teal);
 for(let j=0;j<=5;j++)s+=line(73,Y(j/5),1100,Y(j/5))+text(68,Y(j/5)+4,pct(j/5,0),ink,"end");
 for(const [k,col] of [["rise10",orange],["fall10",teal]]){
   s+=path([[X(0),Y(0)],...vals.map(z=>[X(z.day),Y(z[k])])],col,2.8);
   vals.forEach(z=>{s+='<g><title>第 '+z.day+' 日　'+pct(z[k])+'</title>'+dot(X(z.day),Y(z[k]),col)+"</g>"});
 }
 vals.forEach(z=>{s+=text(X(z.day),273,"D"+z.day,ink,"middle")});
 $("pathChart").innerHTML=s;
 $("pathNote").textContent="先涨 10% 的占 "+pct(a.up_first)+"，先跌 10% 的占 "+pct(a.down_first)+"，同日都碰到的占 "+pct(a.tie)+"，两边均未到的占 "+pct(a.neither)+"。即便到期看空有利，过程也可能先逆向大涨。";
 const tags={all:"全部",cooldown:"同股 20 日去重",main:"主板",growth:"创业板",star:"科创板",one:"当日仅 1 只提示",cool_market:"全市场溢价股 <5%",warm_market:"溢价股 5% 至不足 20%",hot_market:"溢价股 ≥20%",dual:"满足原市场过热双门槛",no_limit:"提示日和次开均未触边界",ex2015:"剔除 2015 年"};
 table("profiles",["分组","记录数","日期","胜率","模拟收益","随机做空","先涨 10%","先跌 10%","期末亏 ≥20%"],
    f.filter(z=>tags[z.category]).map(z=>[tags[z.category],num(z.n),z.dates,pct(z.win),pl(z.net),pl(z.random),pct(z.up_first),pct(z.down_first),pct(z.loss20)]));
 table("timing",["条件","可计价","平均等待","胜率","条件后收益","同股立即","含跳过","相对立即（点）"],D.timing.filter(z=>z.mode==="fixed"&&z.period===p()).map(z=>[z.label,num(z.n),val(z.days,1),pct(z.win),pl(z.net),pl(z.ref_match),pl(z.with_skips),pts(z.diff)]));
 const label={all:"同批开收有报价",ranged:"两边可卖、非一字、到期未涨停",common:"开收均不在涨跌停边界",gap_filter:"再要求开盘不低于参考价",attempt:"卖出受阻顺延",extra20:"顺延且收盘方案多扣 0.2%",extra50:"顺延且收盘方案多扣 0.5%",without2015:"不含 2015 年"};
 table("closeTest",["口径","笔数","开盘卖","收盘卖","差额（点）","差额 95% 参考区间","收盘更优年数"],D.close.filter(z=>z.period===p()).map(z=>[label[z.sample],num(z.n),pl(z.open),pl(z.close),pts(z.delta),band(z.lo,z.hi),z.pos_years+" / "+z.years]));
}
function audit(){
 const active=a=>a.period===p()&&a.h===h();
 const panels=D.matched.filter(z=>active(z)&&["normal_same","rest","premium","lim","tight","lim_meta"].includes(z.method));
 table("matches",["对照方式","入选笔数","共同日期","放量前 20%","对照组","差额（点）","20 日差额区间"],panels.map(z=>[z.label,num(z.n),z.dates,pl(z.net),pl(z.reference),pts(z.delta),band(z.lo,z.hi)]));
 let g=D.same.find(z=>z.period===p()&&z.weight==="day");
 $("same").textContent="固定 20 日的同股票复核。在同股同年另有至少 30 个未提示且有报价的日期时，提示后模拟收益 "+pct(g.net)+"，同股未提示日 "+pct(g.same)+"。这是事后参照，不参与选股。";
 const s=D.stress.filter(active);
 table("stress",["观察方式","可计价 / 入选","胜率","平均收益","逐笔等权","每边 0.30%","假设年费 6%","剔除边界成交","近似申报价筛选"],
 s.map(z=>[z.clock==="cooldown"?"同股按期限去重":"每天观察",num(z.n)+" / "+num(z.signals),pct(z.win),pl(z.net),pl(z.pooled),pl(z.fee30),pl(z.finance6),pl(z.regular_net),pl(z.eligible_net)]));
 const b=D.block.find(z=>active(z)&&z.clock==="daily"&&z.key==="climax_q"&&z.block===120);
 const test=k=>D.joint.find(z=>active(z)&&z.metric===k);
 $("uncertainty").textContent="连续 120 个市场日为块，保留同日所有股票，重采样 10,000 次。空头均收益的 95% 单项参考区间为 "+band(b.net_lo,b.net_hi)+" 个百分点，与同日随机差额的区间为 "+band(b.alpha_lo,b.alpha_hi)+" 个百分点。"+(test("net")?"按年符号翻转，联合检查 "+num(test("net").tests)+" 个方向、期限与对照。校正后的双侧 p 值，绝对收益 "+val(test("net").adjusted,4)+"，对随机优势 "+val(test("alpha").adjusted,4)+"，对同类优势 "+val(test("style").adjusted,4)+"。":"本段未单列多重检验。")+"这项压力检查依赖年度差异近似独立对称，不能消除所有研究选择偏差。";
 const notes={as_frozen:"原冻结行情",confirmed_step:"重估已核对的单次送转",metadata:"只留股本资料有档",applied:"只留 2010 年起有应用复权记录",zero_unknown_gains:"缺档盈利记零、亏损照计",zero_noaction_gains:"无应用记录的盈利记零",zero_jump_gains:"异常跳价盈利记零、亏损照计",normal_path:"剔除观察期异常跳价",all_alerts:"未计价提示按零记入"};
 table("quality",["处理","笔数","日期","胜率","模拟净收益","同口径随机","超额（点）"],D.quality.filter(active).map(z=>[notes[z.policy],num(z.n),z.dates,pct(z.win),pl(z.net),pl(z.random),pts(z.alpha)]));
}
function batch(){
 const d=D.demo;
 table("demo",["股票","溢价","量比","量创新高","次开原价","期末原价","20 日模拟收益"],d.map(z=>[codeLink(z,z.date),pct(z.premium),val(z.vol),z.record?"是":"否",val(z.opening),val(z.end_price),pl(z.net20)]));
 $("sampleText").textContent=d.length+" 只中有 "+d.filter(z=>z.net20>0).length+" 只模拟盈利，组均值 "+pct(countMean(d.map(z=>z.net20)))+"。单日成功不代表普遍胜率，可在复盘中查看其他日期。";
 $("lastText").textContent=D.ctx.valid+" 只有效，"+D.ctx.pool+" 只同时满足溢价、流动性和异常量条件，最终显示 "+D.ctx.alerts+" 只。";
 table("current",["股票","当日原价","相对 EMA26","量比","量创 60 日新高","20 日收益"],D.last.map(z=>[codeLink(z,z.date),val(z.price),pct(z.premium),val(z.vol),z.record?"是":"否","待观察"]));
}
function render(){overview();mirroring();ranking();risk();audit()}
for(const [k,v] of Object.entries(D.periods))opt("period",k,v);
for(const v of D.horizons)opt("horizon",v,v+" 个交易日");
for(const k of new Set(D.defs.map(z=>z.family)))opt("family",k,k);
for(const d of D.defs)opt("factor",d.key,d.family+" · "+d.label);
$("horizon").value=20;$("factor").value="climax_q";
for(const id of ["period","horizon"])$(id).onchange=render;
for(const id of ["family","sort","support","factor"])$(id).onchange=ranking;
$("lookup").oninput=ranking;$("mirrorMode").onchange=mirroring;
document.addEventListener("click",e=>{
 const t=e.target.closest("[data-tab],[data-key]");if(!t)return;
 if(t.dataset.key){$("factor").value=t.dataset.key;ranking();$("factor").scrollIntoView({block:"center"});return}
 const key=t.dataset.tab;
 for(const v of document.querySelectorAll("[data-tab]"))v.classList.toggle("on",v.dataset.tab===key);
 for(const el of document.querySelectorAll(".tab"))el.hidden=el.id!==key;
 $("filters").hidden=key==="batch";$("horizon").parentNode.hidden=key==="risk";
 window.scrollTo(0,0)
});
batch();render();
