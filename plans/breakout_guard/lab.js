const choice={info:null,i:-1,kind:"twin",scale:"interval",loading:0};
const menus={twin:"主候选 · 两项调整",close_vol:"仅放量收弱改收盘",weak10:"仅普跌弱股暂缓",severe:"仅极端普跌早买回",triple:"主候选加极端回补",skip60:"突破 60 日高点免卖"};
$("policy").innerHTML=Object.entries(menus).map(([k,v])=>`<option value="${k}">${v}</option>`).join("");
function switchPage(id){
 for(const x of ["cases","replay","results","rules"])$(x).hidden=x!==id;
 document.querySelectorAll("[data-tab]").forEach(n=>n.classList.toggle("on",n.dataset.tab===id));
 if(id==="cases")illustrate();
 if(id==="replay"){
   if(choice.info)drawEpisode();
   else if(!choice.loading)inspect("600570/2025-06-13");
 }
}
function notifyError(msg){
 $("warning").textContent=msg;$("warning").hidden=!msg;
}
function matches(x){
 const q=x.trim().toUpperCase();
 if(!q)return [];
 const result=[];
 for(let i=0;i<DB.catalog.length;i++){
   const [symbol,name]=DB.catalog[i];
   if(symbol.startsWith(q)||name.toUpperCase().includes(q))result.push(i);
   if(result.length===9)break;
 }
 return result;
}
function matching(){
 const list=matches($("query").value);
 $("suggest").hidden=!list.length;
 $("suggest").innerHTML=list.map(i=>`<button data-show="${short(i)}" type="button">${esc(title(i))}<small>${DB.catalog[i][0]} ${DB.catalog[i][2]===1?"":"· 不在样本"}</small></button>`).join("");
}
$("query").oninput=matching;
$("query").onfocus=()=>{$("query").select();matching()};
$("query").onkeydown=e=>{if(e.key==="Escape")$("suggest").hidden=true};
$("find").onsubmit=e=>{e.preventDefault();inspect($("query").value)};
document.addEventListener("click",e=>{
 const nav=e.target.closest("[data-tab]"),link=e.target.closest("[data-show]");
 if(nav)switchPage(nav.dataset.tab);
 if(link)inspect(link.dataset.show);
 if(!e.target.closest("#find"))$("suggest").hidden=true;
});
async function inspect(text){
 const [code,anchor]=text.trim().split("/");
 const s=lookup.get(code.toUpperCase().replace(/\.(SZ|SH)$/,""))??matches(code)[0];
 const id=++choice.loading;
 $("selected").hidden=true;$("suggest").hidden=true;choice.info=null;
 switchPage("replay");window.scrollTo(0,0);
 if(s===undefined){notifyError("本机目录未匹配到这只股票。请核对代码或名称。");return}
 $("query").value=short(s);
 if(DB.catalog[s][2]!==1){notifyError(`${DB.catalog[s][0]}　${DB.catalog[s][2]===-1?"存在复权隔离，因此未加入连续对照。":"没有满足条件的完整账户记录。"}`);return}
 try{
   notifyError("正在加载本地复盘数据…");
   const info=await stock(s);
   if(id!==choice.loading)return;
   choice.info=info;choice.scale="interval";choice.kind="twin";$("policy").value=choice.kind;
   const rows=info.rows;
   let i=rows.findIndex(e=>date(e.t)===anchor);
   if(i<0)i=rows.findLastIndex(e=>e.actions.twin&&!e.initial&&e.actions.base[3]!==null);
   if(i<0)i=rows.findLastIndex(e=>!e.initial&&e.actions.base[3]!==null);
   if(i<0)i=rows.length-1;
   choice.i=i;$("filter").value="all";
   $("episode").innerHTML=rows.length?rows.map((e,k)=>`<option value="${k}">${date(e.t)} ${e.initial?"· 首次缓买":e.actions.twin?"· 主候选有调整":e.breakout?"· 突破":""}</option>`).reverse().join(""):`<option value="-1">没有暂避记录</option>`;
   notifyError("");$("selected").hidden=false;render();
 }catch(e){if(id===choice.loading)notifyError(e.message)}
}
function action(e,k=choice.kind){return e.actions[k]||e.actions.base}
function compare(e){
 const a=e.actions.base,b=action(e);
 if(e.initial)return "首次暂缓";
 if(!e.actions[choice.kind])return "原规则";
 if(b[0]===null)return "保留持仓";
 if(b[3]!==a[3])return "提前买回";
 if(b[1])return "改收盘卖";
 if(b[0]>a[0])return "延后卖出";
 return "按原日卖";
}
function profile(){
 const z=choice.info,{s,summary}=z;
 const old=summary.base,v=summary[choice.kind],sel=z.rows.filter(r=>r.actions[choice.kind]);
 $("profile").innerHTML=`<div><b>${esc(title(s))}</b><small>${DB.catalog[s][0]}　·　${date(z.start)} 起</small></div>
     <div><small>候选单股年化</small><b>${pct(v[0])}</b><small>原版 ${pct(old[0])}</small></div>
     <div><small>候选最大回撤</small><b>${pct(v[1],false)}</b><small>原版 ${pct(old[1],false)}</small></div>
     <div><small>符合调整条件</small><b>${sel.length} / ${z.rows.filter(r=>!r.initial).length} 笔</b><small>${z.quoted?"截止日有报价":"末日无报价，沿用最近估值"}</small></div>`;
 $("accounts").innerHTML=`<table><thead><tr><th>方案</th><th>年化</th><th>最高点至低点</th><th>累计收益</th><th>平均日内持股比例</th><th>卖出次数</th></tr></thead><tbody>`+
   Object.entries({hold:"一直持有",base:"原版低分暂避",...menus}).map(([k,v])=>{
    const [a,d,r,g,n]=summary[k];
    return `<tr class="${choice.kind===k?"marked":""}"><td>${v}</td><td>${change(a)}</td><td>${pct(d,false)}</td><td>${change(r)}</td><td>${pct(g,false,1)}</td><td>${n}</td></tr>`;
   }).join("")+"</tbody></table><small>首个可建仓日起按净值连续复利，满一年才显示年化。收盘卖出日计作有持仓。每只股票独立计算。</small>";
}
function premise(e){
 const [r5,vol,loc,below,bias,roof,d1,r20,score]=e.feat;
 const a=e.actions.base,b=action(e);
 let context=`${date(e.t)} 收盘时，技术评分落在第 ${num(score*100)} 百分位。`;
 if(e.initial)return context+"原版首次暂缓买入，各对照都保持这一处理。";
 if(e.breakout)context+=` 已站上此前 60 日盘中最高价 ${num(roof,3)}。`;
 const caution=below>=.80&&bias<0;
 if(choice.kind==="skip60")return context+(e.breakout?"此对照直接放弃本次卖出，一直持有。":"本次未突破，不改变卖出。");
 if(["twin","triple","weak10"].includes(choice.kind)&&caution&&e.actions[choice.kind]){
    return context+` 当时 ${pct(below,false,1)} 个股在 EMA26 下方，这只股票也已跌破均线，设十日等待。`+(b[0]===null?"本次到期前已撤单或未能成交。":"等候结束后才尝试卖出。");
 }
 if(["twin","triple","close_vol"].includes(choice.kind)&&e.actions[choice.kind]&&(b[1]||b[0]!==a[0])){
    return context+` 当日成交量为此前 20 日均量的 ${num(vol)} 倍，收盘距最低价为全天振幅的 ${num(loc*100,1)}%，满足改到收盘卖出的条件。`+
      (b[1]?"":b[0]===null?"收盘受限，后续卖单取消或到期。":"收盘卖出受限，顺延至下个可卖开盘。");
 }
 if(b[3]!==a[3])return context+` 后来出现极端普跌，${date(b[3]-1)} 收盘满足提前恢复条件，次开买回。`;
 return context+" 本次没有满足候选调整条件，执行与原版相同。";
}
function render(){
 const z=choice.info,e=z.rows[choice.i];
 $("episode").value=String(choice.i);
 $("replayTitle").textContent=`${title(z.s)}　·　${e?date(e.t)+" 告警":"没有可评估的暂避操作"}`;
 $("dateText").textContent=e?"同一持仓的两套操作，开盘与收盘按前复权价展示。":"可在下方查看持有结果。";
 $("zoom").hidden=!e;
 document.querySelector(".detailGrid").hidden=!e;
 $("position").innerHTML="";
 if(e){
   const a=e.actions.base,b=action(e),changed=e.actions[choice.kind];
   const exit=t=>t[0]===null?"未卖出":`${date(t[0]).slice(2)} ${t[1]?"收":"开"}`;
   const entry=t=>t[0]===null?"无需买回":t[3]===null?"尚未买回":date(t[3]).slice(2);
   const row=(key,left,right)=>`<span>${key}</span><span>${left}</span><span>${right}</span>`;
   const price=x=>x[0]===null||x[3]===null?"—":num(x[4],3);
   const net=x=>x[0]===null?"—":change(x[4]/x[2]-1,1);
   $("position").innerHTML=`<div class="note">${premise(e)}</div>`;
   $("actions").innerHTML=`<div class="spread"><h2>操作结果</h2><span class="badge ${changed?"":"plain"}">${compare(e)}</span></div>
      <div class="trade">${row("","原版","候选")}${row(e.initial?"暂缓":"卖出",exit(a),exit(b))}
      ${row("参考价",num(a[2],3),num(b[2],3))}${row("买回",entry(a),entry(b))}${row("买回价",price(a),price(b))}
      ${row("空仓涨跌",net(a),net(b))}</div>
      <div class="summary"><small>${a[3]===null?"期末等值股数差":"相对原版可持股数变化"}</small>
       <b class="num">${change(b[5])}</b><small>计入两侧成本。${a[3]===null?"未完成区间按期末估值。":"若未卖出则比较保留的股数。"}</small></div>
      <h3>原卖出后股价走势</h3><div class="bands">${[5,20,60].map((h,i)=>`<div><small>${h} 日</small><b>${change(e.future[[0,2,3][i]],1)}</b></div>`).join("")}</div>
      <p>5 日涨幅 ${change(e.feat[0])}，20 日涨幅 ${change(e.feat[7])}。成交量 ${num(e.feat[1])} 倍，${e.lock?"收盘触及涨停代理。":"未触及收盘涨停代理。"}</p>`;
 }
 profile();drawEpisode();historyRows();
 try{history.replaceState(null,"","#"+short(z.s)+(e?"/"+date(e.t):""))}catch{}
}
let pointer=null,at=0;
function readCandle(t){
 if(!pointer)return;
 at=clip(t,pointer.start,pointer.end);
 pointer.set(at);
 const z=choice.info,b=z.bars[at];
 $("detailOHLC").innerHTML=`<b>${b.d}</b>`+(Number.isFinite(b.c)?
   `<span>开 ${num(b.o)}</span><span>高 ${num(b.h)}</span><span>低 ${num(b.l)}</span><span>收 ${num(b.c)}</span><span>分位 ${num(b.rank*100,1)}</span>`:"无报价");
}
function drawEpisode(){
 if($("replay").hidden||!choice.info)return;
 const z=choice.info,e=z.rows[choice.i];if(!e)return;
 const a=e.actions.base,b=action(e),scale=choice.scale;
 const anchor=scale==="last"?(b[3]??a[3]??LAST):e.t;
 const start=Math.max(0,anchor-30),end=Math.min(LAST,scale==="interval"?(a[3]??LAST)+22:anchor+51);
 for(const x of $("zoom").querySelectorAll("button"))x.classList.toggle("on",x.value===scale);
 pointer=priceGraph($("candles"),z,e,start,end,{other:b,volume:true});
 if(pointer)readCandle(anchor);
}
$("candles").onpointermove=e=>{if(pointer)readCandle(pointer.loc(e))};
$("candles").onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();readCandle(at+(e.key==="ArrowRight"?1:-1))}};
$("zoom").onclick=e=>{if(e.target.tagName==="BUTTON"){choice.scale=e.target.value;drawEpisode()}};
function historyRows(){
 const z=choice.info,f=$("filter").value;
 const rs=z.rows.map((v,i)=>[v,i]).reverse().filter(([e,i])=>f==="all"||
   (f==="break"?e.breakout:f==="changed"?!!e.actions[choice.kind]:!e.initial&&e.actions.base[3]!==null&&e.actions.base[4]/e.actions.base[2]>=1.2-1.e-8));
 $("history").innerHTML=rs.length?`<table><thead><tr>${["告警日期","模拟处理","成交量倍数","60 日突破","原空仓涨跌","股数增减","卖后 5 日","20 日","60 日","60 日先到"].map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>`+
 rs.map(([e,i])=>{
   const a=e.actions.base,b=action(e),r=e.future;
   const hit=r[4]===null?"观察不足":r[4]===1?"+20%":r[5]===1?"−10%":"均未到";
   return `<tr data-index="${i}" tabindex="0" class="${i===choice.i?"chosen":""}"><td>${date(e.t)}</td><td>${compare(e)}</td><td>${num(e.feat[1])}</td>
      <td>${e.breakout?"是":"否"}</td><td>${change(a[4]/a[2]-1)}${a[3]===null?" *":""}</td><td>${change(b[5])}</td>
      <td>${change(r[0])}</td><td>${change(r[2])}</td><td>${change(r[3])}</td><td>${hit}</td></tr>`;
 }).join("")+"</tbody></table><small>* 截止日还在等待买回，以末次有效报价估值。</small>":"<p>没有符合条件的告警。</p>";
}
$("filter").onchange=historyRows;
$("history").onclick=e=>{const r=e.target.closest("tr[data-index]");if(r){choice.i=+r.dataset.index;choice.scale="interval";render();$("profile").scrollIntoView({block:"start"})}};
$("history").onkeydown=e=>{if(e.key==="Enter")e.target.click()};
$("episode").onchange=e=>{choice.i=+e.target.value;choice.scale="interval";render()};
$("policy").onchange=e=>{choice.kind=e.target.value;render()};
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(()=>{illustrate();drawEpisode()},90)});
async function boot(){
 examples=await Promise.all(DB.demo.slice(0,3).map(async s=>{
  const info=await stock(lookup.get(s.slice(0,6)));
  const evt=info.rows.find(e=>date(e.t)===DB.signal);
  return {info,evt};
 }));
 const target=location.hash.slice(1);
 if(target==="results"||target==="rules")switchPage(target);
 else if(/^\d{6}/.test(target))await inspect(target);
 else illustrate();
}
boot().catch(e=>{$("caseNote").textContent=e.message});
