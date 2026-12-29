"use strict";
const $=id=>document.getElementById(id);
const indexByCode=new Map(db.catalog.map(([x],i)=>[x.slice(0,6),i]));
const itemStore=new Map(Object.entries(direct).map(([s,x])=>[+s,x]));
const page={s:-1,i:-1,mode:"full",item:null,bars:[],request:0};
const days=db.dates,lastDay=days.length-1;
const fmt=(x,p=2)=>Number.isFinite(x)?x.toFixed(p):"—";
const pct=(x,sign=false,p=2)=>Number.isFinite(x)?(sign&&x>0?"+":"")+(100*x).toFixed(p)+"%":"—";
const dir=x=>Number.isFinite(x)?x>0?"rise":x<0?"fall":"":"";
const signed=x=>`<span class="${dir(x)}">${pct(x,true)}</span>`;
const nameOf=s=>db.catalog[s][1]||"未收录名称";
const escape=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const dt=i=>Number.isInteger(i)&&i>=0&&i<days.length?days[i]:"—";
const range=(n,k)=>Math.min(k-1,Math.max(0,n));
const current=()=>page.item?.events[page.i];
const onEnd=()=>page.i<0;
function message(s){
  $("notice").hidden=!s;$("notice").textContent=s;
}
function tab(to){
  for(const x of ["single","practice","all","method"]){
    $(x).hidden=x!==to;$(x+"Tab").classList.toggle("on",x===to);
  }
  if(to==="single"&&page.item)requestAnimationFrame(draw);
  if(to==="practice")practiceStart();
}
for(const key of ["single","practice","all","method"])$(key+"Tab").onclick=()=>tab(key);
window.stockPiece=obj=>Object.entries(obj).forEach(([k,v])=>itemStore.set(+k,v));
function chunk(id){
  return new Promise((resolve,reject)=>{
    const el=document.createElement("script");
    el.src="ticker/"+id+".js";
    el.onload=()=>{el.remove();resolve()};
    el.onerror=()=>{el.remove();reject(Error("无法读取个股包，请将 index.html 和 ticker 目录放在一起。"))};
    document.head.appendChild(el);
  });
}
async function bars(source){
  const compressed=Uint8Array.from(atob(source),c=>c.charCodeAt(0));
  const pipe=new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate"));
  const a=new DataView(await new Response(pipe).arrayBuffer());
  if(a.byteLength!==db.step*days.length)throw Error("K 线长度不符，请重新生成个股包。");
  return days.map((date,t)=>{
    let j=t*db.step,read=k=>a.getFloat32(j+4*k,true);
    return {date,t,o:read(0),h:read(1),l:read(2),c:read(3),ema:read(4),score:read(5),nav:read(6),flags:a.getUint16(j+28,true)};
  });
}
function suggestions(query){
  const x=query.trim().toUpperCase();
  if(!x)return [];
  const items=[];
  for(let s=0;s<db.catalog.length;s++){
    const [ticker,name]=db.catalog[s];
    if(ticker.startsWith(x)||name.toUpperCase().includes(x)){
      items.push(s);if(items.length===9)break;
    }
  }
  return items;
}
function list(){
  const v=suggestions($("search").value);
  $("results").innerHTML=v.map(s=>`<button type="button" data-s="${s}"><span>${escape(nameOf(s))}</span><small>${db.catalog[s][0]} ${db.catalog[s][2]===1?"":"· 无连续记录"}</small></button>`).join("");
  $("results").hidden=!v.length;
}
$("search").oninput=list;
$("search").onfocus=()=>{$("search").select();list()};
$("search").onkeydown=e=>{if(e.key==="Escape")$("results").hidden=true};
$("results").onclick=e=>{const op=e.target.closest("[data-s]");if(op)loadStock(+op.dataset.s)};
document.addEventListener("click",e=>{if(!e.target.closest("#searchForm"))$("results").hidden=true});
$("searchForm").onsubmit=e=>{
  e.preventDefault();const query=$("search").value.trim();
  const i=indexByCode.get(query.slice(0,6))??suggestions(query)[0];
  if(i===undefined){message("本地档案里没有匹配的股票。请用六位代码或名称查询。");return}
  loadStock(i);
};
function route(str){
  const [ticker,anchor]=str.split("/");
  loadStock(indexByCode.get(ticker)??indexByCode.get("002230"),anchor);
}
document.querySelectorAll("[data-case]").forEach(x=>x.onclick=()=>route(x.dataset.case));
async function loadStock(s,anchor){
  const seq=++page.request;
  const [symbol,,ready]=db.catalog[s];
  $("results").hidden=true;$("search").value=symbol.slice(0,6);$("filter").value="all";
  $("ticker").hidden=true;$("last").disabled=true;tab("single");
  if(ready!==1){
    page.item=null;
    message(`${symbol} ${nameOf(s)}　${ready===-1?"历史存在复权隔离，已从连续账户对照中剔除。":"没有满足条件的起始报价，无法连续回放。"}`);return;
  }
  try{
    message("正在读取本地行情…");
    if(!itemStore.has(s))await chunk(Math.floor(s/db.width));
    const data=itemStore.get(s);if(!data)throw Error("本地个股包与目录索引不一致。");
    const tape=await bars(data.candles);if(page.request!==seq)return;
    Object.assign(page,{s,item:data,bars:tape});
    $("ticker").hidden=false;$("last").disabled=false;message("");
    const e=data.events,latest=e.findLastIndex(v=>v.back!==null&&!v.initial);
    let pick=e.findIndex(v=>dt(v.sig)===anchor);
    if(anchor==="last")pick=-1;
    else if(pick<0)pick=latest>=0?latest:e.length-1;
    $("choose").innerHTML=[...e.map((r,i)=>`<option value="${i}">${dt(r.sig)} · ${r.initial?"暂缓":r.back===null?"未回补":r.shares>0?"多买回":"少买回"}</option>`).reverse(),`<option value="-1">样本末日</option>`].join("");
    profile();select(pick);
  }catch(e){if(seq===page.request)message(e.message)}
}
function select(i,scroll=false){
  page.i=i;page.mode="full";const e=current();
  $("choose").value=String(i);
  $("prev").disabled=i===0||!page.item.events.length;
  $("next").disabled=i<0;
  $("scope").hidden=!e;
  $("scope").querySelector('[value="in"]').disabled=!e||e.back===null;
  $("chartTitle").textContent=!e?"样本末日":e.initial?"首次暂缓买入":e.back===null?"卖出后仍在等待":"卖出与买回";
  $("scope").querySelector('[value="out"]').textContent=e?.initial?"暂缓附近":"卖出附近";
  $("detail").innerHTML=e?describe(e):endState();
  table();
  const code=db.catalog[page.s][0].slice(0,6);
  try{history.replaceState(null,"","#"+code+"/"+(e?dt(e.sig):"last"))}catch{}
  draw();
  if(scroll)$("metrics").scrollIntoView({block:"start"});
}
$("prev").onclick=()=>select(page.i===-1?page.item.events.length-1:page.i-1);
$("next").onclick=()=>select(page.i+1===page.item.events.length?-1:page.i+1);
$("choose").onchange=e=>select(+e.target.value);
$("last").onclick=()=>select(-1);
$("scope").onclick=e=>{const el=e.target.closest("button");if(el&&!el.disabled){page.mode=el.value;draw()}};
function profile(){
  const data=page.item,z=data.metrics,[symbol]=db.catalog[page.s],ret=z.middle[0],dd=z.middle[1];
  const done=data.events.filter(e=>!e.initial&&e.back!==null),winner=done.filter(e=>e.shares>0);
  $("metrics").innerHTML=`<div><h1>${escape(nameOf(page.s))}<small>${symbol}</small></h1><small>${dt(data.start)} 起 · ${fmt(data.years,1)} 年</small></div>
   <div class="${ret>z.hold[0]?"positive":""}"><small>恢复后买回 · 年化</small><b>${pct(ret,true)}</b><small>一直持有 ${pct(z.hold[0],true)}</small></div>
   <div><small>最大收盘回撤</small><b>${pct(dd)}</b><small>一直持有 ${pct(z.hold[1])}</small></div>
   <div><small>买回股数增加</small><b>${winner.length} / ${done.length} 次</b><small>日内持股时间 ${pct(z.middle[2],false,1)}</small></div>`;
  $("term").textContent=`${dt(data.start)} 至 ${dt(lastDay)}　·　每边 0.1%`;
  $("comparison").innerHTML=`<table><thead><tr><th>单股账户</th><th>年化</th><th>最大回撤</th><th>持股时间</th><th>累计收益</th></tr></thead><tbody>`+
    [["hold","一直持有"],["C_buy","只买前 10%"],["C_avoid","暂避 20 日"],["middle","恢复后买回"]].map(([k,label])=>{
      const [a,d,e,total]=z[k];
      return `<tr class="${k==="middle"?"focus":""}"><td>${label}</td><td>${signed(a)}</td><td>${pct(d)}</td><td>${pct(e,false,1)}</td><td>${signed(total)}</td></tr>`;
    }).join("")+"</tbody></table>";
  $("warning").textContent=(!data.last_quote?"末日无报价，沿用最后报价估值。":data.held&&!data.last_free?"末日收盘退出受限，按估值列示。":"")+
    (data.years<1?"观察不足一年，年化留空。":"")+"每只股票独立计算。持仓以收盘净值估值，含预计退出费用。提示后次开执行，卖出和买回可能受限。";
  $("counter").textContent=`完成 ${done.length} 次往返，其中 ${winner.length} 次多买回，${done.length-winner.length} 次未能多买回。另有 ${data.events.length-done.length} 条首次暂缓或期末未完成记录。`;
}
function rates(a){return `<div class="rates">${a.map((v,j)=>`<div><small>${[5,10,20,60][j]} 日</small><b>${signed(v)}</b></div>`).join("")}</div>`}
function describe(e){
  const ok=e.back!==null;
  const title=e.initial?"首次暂缓":!ok?"尚未买回":e.shares>0?"避开下跌":"错过上涨或费用损耗";
  const reason=`${dt(e.sig)} 收盘分位为 ${fmt(e.score*100)}，进入后 10%。`;
  const trigger=ok?`${dt(e.back-1)} 处于第 ${fmt(e.renew*100)} 百分位，下一开盘买回。`:"到期末仍未完成买回，期间涨跌按期末估值。";
  return `<div><div class="between"><h2>${e.days} 个交易日${ok?"空仓":"仍在等待"}</h2><span class="tag ${e.shares<=0?"bad":""}">${title}</span></div>
   <div class="tradepair" style="margin-top:12px"><div><small>${e.initial?"暂缓日开盘":"实际卖出"}</small><b>${fmt(e.sale,3)}</b><small>${dt(e.out)}</small></div>
    <div><small>${ok?"实际买回":"末日估值"}</small><b>${fmt(e.repurchase,3)}</b><small>${dt(e.back??lastDay)}</small></div></div></div>
   <div class="result"><small>空仓期间股价变化</small><div class="mainStat ${dir(e.change)}">${pct(e.change,true)}</div>
   <div>${ok?"同一笔钱可买回的股数 "+signed(e.shares):"尚未完成，不计往返胜负"}</div></div>
   <div><h3>${e.initial?"暂缓":"卖出"}后股价涨跌</h3>${rates(e.after)}</div>
   ${ok?`<div><h3>买回后股价涨跌</h3>${rates(e.forward)}</div>`:""}
   <div class="drivers"><p>${reason}${trigger}</p><h3 style="margin-top:10px">当日影响评分的主要因素</h3>`+
     e.drivers.map(([j,n])=>`<div class="between"><span>${escape(db.labels[j])}</span><b>${n>0?"+":""}${fmt(n,2)} 个百分点</b></div>`).join("")+
     `<small>模型相对收益分数的分项贡献。只用于解释排序，不能解读为未来涨跌幅。</small></div>`;
}
function endState(){
  const d=page.item,r=page.bars[lastDay].score;
  let msg=!Number.isFinite(r)?"当日没有有效评分。":d.held?(r<=Math.fround(.1)?d.cool?"在同向间隔内，暂不另发提示。":"触发暂避，样本内没有下一开盘。":"仍在持有，未触发新风险提示。"):r>.5?"重新超过中位数，下一开盘待确认。":"等待评分回到上半区。";
  return `<div><div class="between"><h2>${dt(lastDay)}</h2><span class="tag">历史终点</span></div><div class="result" style="margin-top:14px"><small>当日全市场百分位</small>
          <div class="mainStat">${Number.isFinite(r)?fmt(r*100):"缺失"}</div><p>${msg}</p></div></div>
          <div><h3>历史账户状态</h3><p>${d.held?"持股":"现金"}。此时只看得到当天收盘和更早的数据。</p></div>
          <div><h3>如何读取</h3><p>横向排在后 10% 才提示风险。每股 20 个市场日内只认第一次。暂避后，只有分位超过 50 才考虑买回。</p></div>
          <p>分数只表示相对排名。高分不提供独立的买入概率，低分也不能保证价格下跌。</p>`;
}
function table(){
  const f=$("filter").value;
  const rows=page.item.events.map((v,i)=>({...v,i})).reverse().filter(e=>f==="all"||(f==="wait"?e.back===null:
    !e.initial&&e.back!==null&&(f==="saved"?e.shares>0:e.shares<=0)));
  $("table").innerHTML=rows.length?`<table><thead><tr>${["信号日期","分位","卖出 / 暂缓","买回日","天数","期间股价","股数变化","卖后 5 日","10 日","20 日","60 日"].map(v=>`<th>${v}</th>`).join("")}</tr></thead><tbody>`+
   rows.map(e=>`<tr tabindex="0" data-i="${e.i}" class="${e.i===page.i?"chosen":""}"><td>${dt(e.sig)}</td><td>${fmt(e.score*100,1)}</td>
       <td>${e.initial?"暂缓 · ":""}${dt(e.out)}</td><td>${e.back===null?"待买回":dt(e.back)}</td><td>${e.days}</td><td>${signed(e.change)}</td>
       <td>${e.back===null?"—":signed(e.shares)}</td>${e.after.map(v=>`<td>${signed(v)}</td>`).join("")}</tr>`).join("")+"</tbody></table>":"<p>没有符合筛选条件的记录。</p>";
}
$("filter").onchange=table;
$("table").onclick=e=>{const r=e.target.closest("tr[data-i]");if(r)select(+r.dataset.i,true)};
$("table").onkeydown=e=>{if(e.key==="Enter")e.target.click()};
$("export").onclick=()=>{
  const columns=["证券","信号日期","百分位","开盘日期","是否首次暂缓","参考开盘","买回日期","买回价","间隔交易日","期间涨跌","已完成股数变化",
            ...[5,10,20,60].map(h=>"卖后"+h+"日"),...[5,10,20,60].map(h=>"买回后"+h+"日")];
  const code=db.catalog[page.s][0];
  const content=[columns,...page.item.events.map(e=>[code,dt(e.sig),fmt(e.score*100),dt(e.out),e.initial?"是":"否",e.sale,e.back===null?"":dt(e.back),
    e.back===null?"":e.repurchase,e.days,e.change,e.back===null?"":e.shares,...e.after,...e.forward])].map(r=>r.join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob(["\ufeff"+content],{type:"text/csv;charset=utf-8;"}));
  const a=document.createElement("a");a.href=url;a.download=code+"-暂避记录.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
