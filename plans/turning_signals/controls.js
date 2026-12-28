function paint(){
  if(S.s<0)return;
  const [symbol,name]=D.stocks[S.s],e=S.chosen,group=e?.g,events=S.events;
  const replay=S.cut<upper,available=S.records.filter(b=>b.t<=S.cut&&(b.flag&16));
  const inRange=events.filter(b=>b.t>=S.lo&&b.t<=S.hi);
  $("status").textContent=available.length?`${day(available[0].t)} 至 ${day(available.at(-1).t)} 共 ${num(available.length)} 根日 K。`+
       (events.length?` 买 ${events.filter(v=>v.s>0).length} 条，卖 ${events.filter(v=>v.s<0).length} 条。当前图中有 ${inRange.length} 条收盘提示。`:" 有行情，尚未触发当前规则。"):
       "该代码在当前日期范围内没有有效日线。";
  $("caseTitle").textContent=S.title||`${replay?"回放至 "+day(S.cut):"历史复盘"} · ${$("version").selectedOptions[0].textContent}`;
  $("headline").textContent=`${name||symbol}  ${name?symbol:""}　日 K`;
  $("span").textContent=day(S.lo)+"  —  "+day(S.hi)+"　前复权";
  $("date").value=day(S.cut);$("cut").value=S.cut;
  $("timeHint").textContent=replay?`目前只展示截至 ${day(S.cut)} 收盘可见的行情。最右侧未结束的一串仍可能出现新提示。`:
       "点击“停在选中提示”遮住以后的 K 线。下方统计表为历史全段结果，不跟随回放。";
  $("cut").setAttribute("aria-valuetext",day(S.cut));
  $("prev").disabled=!events.length||events.indexOf(e)<=0;$("next").disabled=!events.length||events.indexOf(e)>=events.length-1;
  $("stopAt").disabled=!e;$("cycle").disabled=!e;$("plus").disabled=$("forward").disabled=S.cut===upper;
  $("minus").disabled=S.cut<=D.start;
  $("hover").style.display="none";
  const note=e?near(e):null;
  if(e){
    const quote=e.px?`${day(e.t+1)}　${value(e.px)} 元`:statusText(e);
    const reason=e===group.last?(group.closed?`末条由 ${day(group.confirm)} 的反向提示确认`:"暂定末条，仍可能更新"):"同串里还有后续提示";
    const pair=group.i>0?S.groups[group.i-1].last:null;
    const current=e.g.last===e?e:null;
    const complete=group.closed&&current&&pair&&legNet(pair,current)!=null;
    const first=group.list[0];
    const diff=first.px&&e.px&&first!==e?e.px/first.px-1:null;
    const comparison=diff!=null?`比${side(e.s)}①${diff>0?"高":diff<0?"低":"持平"}${diff?pct(Math.abs(diff)):""}`:"";
    const fwd=[5,10,20].map(n=>`<span>${n} 日 ${show(after(e,n))}</span>`).join("　");
    $("takeaway").innerHTML=`<div><b class="${tag(e.s)}">${e.label}　${quote}</b>　${comparison}<br>${day(e.t)} 收盘提示${complete?`　${leg(pair.s)}净收益 ${show(legNet(pair,current))}`:`　${reason}`}</div>
      <div><b>${side(e.s)}后股价变化</b>　从次开起算<br>${fwd}</div>`;
    $("facts").innerHTML=`<b>${day(e.t)}　${e.label} · ${src(e.tier)}</b>　${detail(e)}收盘 ${value(e.bar.c)} 元，偏离 EMA26 ${delta(e.bar.d)}，当日 ${delta(e.bar.move)}。<br>
        ${reason}。${note?`对应 ${day(note.t)} 的阶段${e.s>0?"低":"高"}点，开盘 ${value(note.o)} 元。`:note===false?"未同时满足时间和价格两项标准。":"当前可见数据不足以判定命中。"}${$("refs").checked?" 金色菱形表示右侧窗口已经走完的参考极值。":""}`;
  }else{
    $("facts").textContent="";$("takeaway").innerHTML="<div>当前没有已触发的提示。</div>";
  }
  const showEvents=S.filter==="one"?(group?.list||[]):S.filter==="end"?S.groups.map(g=>g.last):events;
  table("events",["收盘提示","同向序号","来源","次开日期 · 价格","5 日","10 日","20 日","60 日","接近转折","配对位置"],
      showEvents.map(v=>{
        const r=near(v),atEnd=v===v.g.last;
        return `<tr data-t="${v.t}" class="${e===v?'active':''}"><td>${day(v.t)}</td><td class="${tag(v.s)}">${v.label}</td><td>${src(v.tier)}</td><td>${statusText(v)}</td>`+
          [5,10,20,60].map(n=>`<td>${show(after(v,n))}</td>`).join("")+
          `<td>${r?"是 · "+md(r.t):r===false?"否":"—"}</td><td>${atEnd?(v.g.closed?"共用末条":"暂定末条"):"保留提示"}</td></tr>`;
      }));
  const legs=[];
  for(let i=1;i<S.groups.length;i++){
    const a=S.groups[i-1].last,b=S.groups[i].last;
    if(S.filter==="one"&&e&&a.g!==group&&b.g!==group)continue;
    const net=legNet(a,b);
    legs.push(`<tr data-t="${b.t}"><td>${leg(a.s)}</td><td>${a.label}　${day(a.t+1<=S.cut?a.t+1:-1)}</td><td>${value(a.px)}</td>
        <td>${b.label}　${day(b.t+1<=S.cut?b.t+1:-1)}</td><td>${value(b.px)}</td><td>${b.t-a.t}</td>
        <td class="mark">${show(net)}</td><td>${net==null?"未计价":b.g.closed?"已确认":"末条未定"}</td></tr>`);
  }
  table("legs",["方向","开仓次开","开仓价","平仓次开","平仓价","交易日","净收益","右端"],legs);
  for(const [id,mode] of [["around","one"],["showAll","all"],["endpoints","end"]]){
    $(id).classList.toggle("on",mode===S.filter);$(id).setAttribute("aria-pressed",String(mode===S.filter));
  }
  for(const area of ["legs","events"]){
    const container=$(area),row=container.querySelector("tr.active");
    container.scrollTop=row?Math.max(0,row.offsetTop-container.clientHeight*.45):0;
  }
  draw();
}
function showCase(index){
  const item=D.examples[index];
  if(item){$("version").value="balanced";return pick(item.s,item)}
}
function panTo(n){
  const i=S.events.indexOf(S.chosen);
  const e=S.events[i+n];
  if(e){focus(e);S.title="";paint()}
}
function zoom(f){
  const width=Math.max(25,Math.min(upper-D.start+1,Math.round((S.hi-S.lo+1)*f)));
  const target=S.chosen?.t;
  const pivot=target>=S.lo&&target<=S.hi?target:(S.lo+S.hi)*.5;
  windowOf(pivot-width/2,pivot+width/2-1);paint();
}
function handleSearch(){
  const str=$("stock").value.trim().toUpperCase().split(/\s+/)[0];
  if(!str){$("status").textContent="输入六位代码或股票名称。";return}
  const matches=[];
  D.stocks.forEach(([symbol,name],s)=>{
    if(symbol.startsWith(str)||name?.toUpperCase().includes(str))matches.push(s)
  });
  const exact=matches.find(s=>D.stocks[s][0].split(".")[0]===str||D.stocks[s][1].toUpperCase()===str);
  if(exact!=null||matches.length===1)pick(exact??matches[0]);
  else $("status").textContent=matches.length?"有多个匹配，请从候选列表选股。":"本地档案没有匹配的证券代码或名称。";
}
function setup(){
  $("symbols").innerHTML=D.stocks.map(([symbol,name])=>`<option value="${esc(symbol.slice(0,6))}">${esc(name||symbol)}</option>`).join("");
  $("cases").innerHTML='<option value="">选择历史实例</option>'+D.examples.map((a,i)=>`<option value="${i}">${a.name} · ${a.caption}</option>`).join("");
  $("cases").onchange=ev=>{if(ev.target.value!=="")showCase(+ev.target.value)};
  $("find").onsubmit=ev=>{ev.preventDefault();handleSearch()};
  $("version").onchange=changeMethod;
  $("refs").onchange=paint;
  $("prev").onclick=()=>panTo(-1);$("next").onclick=()=>panTo(1);
  $("zoomIn").onclick=()=>zoom(.68);$("zoomOut").onclick=()=>zoom(1.52);
  $("cycle").onclick=()=>{
    if(!S.chosen)return;
    const i=S.chosen.g.i;
    const a=S.groups[i-1]?.last.t??S.chosen.g.list[0].t;
    const b=S.groups[i+1]?.last.t??S.chosen.g.last.t;
    windowOf(a-20,b+21);paint();
  };
  $("latest").onclick=()=>{
    const hi=S.records.filter(b=>b.t<=S.cut&&(b.flag&16)).at(-1)?.t??S.cut;
    S.title="";focus(S.events.at(-1),false);windowOf(hi-99,hi);paint()
  };
  $("cut").min=D.start;$("cut").max=upper;
  $("cut").oninput=ev=>cutoff(+ev.target.value);
  $("date").min=day(D.start);$("date").max=day(upper);
  $("date").onchange=ev=>{
    const date=ev.target.value;
    if(!date)return;
    const t=D.days.findLastIndex(d=>d<=date);
    cutoff(t)
  };
  $("stopAt").onclick=()=>{if(S.chosen)cutoff(S.chosen.t)};
  $("minus").onclick=()=>cutoff(S.cut-1);
  $("plus").onclick=()=>cutoff(S.cut+1);
  $("forward").onclick=()=>cutoff(S.cut+5);
  $("end").onclick=()=>{
    const t=S.chosen?.t;S.cut=upper;rebuild();const selected=S.events.find(e=>e.t===t);
    S.chosen=selected||S.events.at(-1)||null;
    if(S.chosen)focus(S.chosen);else windowOf(upper-109,upper);
    paint();
  };
  for(const [id,mode] of [["around","one"],["showAll","all"],["endpoints","end"]])$(id).onclick=()=>{S.filter=mode;paint()};
  for(const area of ["events","legs"])$(area).addEventListener("click",ev=>{
    const row=ev.target.closest("[data-t]");if(!row)return;
    const t=+row.dataset.t;S.title="";
    focus(S.events.find(v=>v.t===t));paint();
  });
  let sizeWait=null;
  window.addEventListener("resize",()=>{clearTimeout(sizeWait);sizeWait=setTimeout(()=>draw(),55)});
  return showCase(0);
}
