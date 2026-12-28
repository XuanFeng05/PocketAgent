const db=D.tape;
const tap={s:-1,rows:[],bars:[],t:null,request:0,desired:null};
const alertsByCode=new Map(Object.entries(db.alerts).map(([k,v])=>[+k,v]));
const pricesByCode=new Map(Object.entries(db.series).map(([k,v])=>[+k,v]));
window.readAlertBlock=rows=>Object.entries(rows).forEach(([k,v])=>alertsByCode.set(+k,v));
window.receiveLocalBars=(start,rows)=>rows.forEach((v,j)=>pricesByCode.set(start+j,v));
function localPiece(path){
  return new Promise((resolve,reject)=>{
    const el=document.createElement("script");
    el.src=path;
    el.onload=()=>{el.remove();resolve()};
    el.onerror=()=>{el.remove();reject(Error("找不到本地数据。请保留同级 signals 文件夹和上轮 K 线的 book 文件夹。"))};
    document.head.append(el);
  })
}
async function unroll(source){
  const bytes=Uint8Array.from(atob(source),z=>z.charCodeAt(0));
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new DataView(await new Response(stream).arrayBuffer());
}
async function openTicker(s,desired){
  const request=++tap.request;
  try{
    $("tickerStatus").textContent="正在读取本地行情…";
    const b=Math.floor(s/db.batch);
    if(!alertsByCode.has(s))await localPiece("signals/"+b+".js");
    if(!pricesByCode.has(s))await localPiece("../turning_signals_20261127/book/"+b+".js");
    const data=await unroll(alertsByCode.get(s)),q=await unroll(pricesByCode.get(s));
    if(request!==tap.request)return;
    if(data.byteLength%db.size!==0||q.byteLength%52!==0)throw Error("本地报价格式异常");
    const bars=[],rows=[];
    for(let i=0;i<q.byteLength;i+=52){
      if(!(q.getUint16(i+2,true)&16))continue;
      const o=q.getFloat64(i+4,true),c=q.getFloat64(i+12,true);
      bars.push({t:q.getUint16(i,true),o,c,h:Math.max(o,c,q.getFloat32(i+20,true)),
          l:Math.min(o,c,q.getFloat32(i+24,true)),v:q.getFloat64(i+28,true),ema:q.getFloat32(i+36,true)})
    }
    for(let i=0;i<data.byteLength;i+=db.size){
      const bit=(level,id)=>(data.getUint8(i+54+level*db.width+Math.floor(id/8))&(1<<(id%8)))!==0;
      rows.push({t:data.getUint16(i,true),side:data.getInt8(i+2),src:data.getUint8(i+3),rank:data.getUint8(i+4),
        old:data.getUint8(i+5)>0,px:data.getFloat64(i+6,true),out:data.getFloat64(i+14,true),
        move:data.getFloat64(i+38,true),bit})
    }
    tap.s=s;tap.rows=rows;tap.bars=bars;tap.t=desired;
    $("ticker").value=db.stocks[s][0].slice(0,6);
    $("example").value=Object.hasOwn(db.alerts,s)?String(s):"";
    refreshTape();
  }catch(err){$("tickerStatus").textContent=err.message;console.error(err)}
}
function describe(e){
  const flag=Boolean(e.bit(0,current.id)),missing=e.bit(1,current.id),active=e.bit(2,current.id);
  const selected=missing||flag===Boolean(current.keep),valid=current.keep>=0;
  const note=!valid?"未定向":missing?"资料不足，保留":selected?"保留":"过滤";
  const moved=!e.px?"次开未成交":!valid?"未回放":active?(e.old?"原单保留":"替补开仓"):e.old?"原单减少":selected?"已有持仓":"原已持仓，未新增";
  return {...e,flag,missing,selected,active,valid,note,moved,col:!valid||missing?"#64798a":selected?"#08745f":"#bc5530"};
}
function price(x){return x&&Number.isFinite(x)?x.toFixed(2):"—"}
function drawPrice(e,choices){
  const bars=tap.bars;
  if(!bars.length){$("chart").textContent="没有可用的本地日线";return}
  const center=e?.t??bars.at(-1).t;
  const left=Math.max(db.start||0,center-34),right=Math.min(db.days.length-1,center+30);
  const range=bars.filter(b=>b.t>=left&&b.t<=right);
  if(!range.length){$("chart").textContent="期间没有有效报价";return}
  const w=1100,h=356,l=59,R=w-13,gap=(R-l)/(right-left+1),x=t=>l+(t-left+.5)*gap;
  const low=Math.min(...range.map(d=>d.ema>0?Math.min(d.ema,d.l):d.l)),high=Math.max(...range.map(d=>Math.max(d.h,d.ema||0)));
  const y=p=>228-(p-low)*171/Math.max(.001,high-low),volume=Math.max(1,...range.map(z=>z.v||0));
  const ln=(a,b,g,j,c="#e2e9ec",n=1,dash="")=>`<line x1="${a}" y1="${b}" x2="${g}" y2="${j}" stroke="${c}" stroke-width="${n}" stroke-dasharray="${dash}"/>`;
  const label=(a,b,z,c="#506775",size=13,align="middle",weight=400)=>`<text x="${a}" y="${b}" text-anchor="${align}" dominant-baseline="middle" font-size="${size}" font-weight="${weight}" fill="${c}">${z}</text>`;
  const box=(a,b,g,j,c)=>`<rect x="${a}" y="${b}" width="${g}" height="${j}" fill="${c}" rx="1"/>`;
  let str="";
  if(e)str+=box(x(e.t)+gap/2,46,Math.max(0,R-x(e.t)-gap/2),280,"#f1f7fa");
  for(let j=0;j<=4;j++){
    const v=low+(high-low)*j/4;
    str+=ln(l,y(v),R,y(v))+label(l-8,y(v),v.toFixed(2),undefined,12,"end");
  }
  str+=ln(l,266,R,266)+label(l-8,286,"成交量",undefined,12,"end");
  str+=label(l,19,"前复权日 K　红涨绿跌　蓝线 EMA26",undefined,14,"start");
  str+=label(R,19,"● 保留　× 过滤　灰色表示资料不足或未定向",undefined,13,"end");
  for(const a of range){
    const xx=x(a.t),u=a.o>a.c?"#088367":a.o<a.c?"#c44330":"#567289",bar=Math.min(13,gap*.68);
    str+=ln(xx,y(a.h),xx,y(a.l),u,1.3)+box(xx-bar/2,Math.min(y(a.o),y(a.c)),bar,Math.max(1,Math.abs(y(a.o)-y(a.c))),u);
    str+=box(xx-bar/2,324-a.v*53/volume,bar,a.v*53/volume,u+"99");
  }
  str+=`<polyline points="${range.filter(a=>a.ema>0).map(a=>x(a.t)+","+y(a.ema)).join(" ")}" fill="none" stroke="#336fb1" stroke-width="1.75"/>`;
  const ticks=[left,Math.round((left+center)/2),center,Math.round((center+right)/2),right];
  for(const t of [...new Set(ticks)]){
    if(t!==center&&Math.abs(t-center)<7)continue;
    str+=label(x(t),341,db.days[t],t===center?"#0c536a":undefined,13,t===left?"start":t===right?"end":"middle",t===center?650:400)
  }
  for(const item of choices){
    const k=describe(item),t=k.px?k.t+1:k.t;
    if(t<left||t>right)continue;
    const candle=range.find(b=>b.t===t);
    if(!candle)continue;
    const pos=x(t),v=y(k.px||candle.c);
    if(item.t===e?.t){
      str+=ln(pos,44,pos,325,k.col,1.2,"4 3");
      const c=Math.max(285,Math.min(w-295,pos));
      str+=label(c,19,(side===1?"买":"卖")+k.rank+" · "+k.note+" · "+(k.px?"次开 "+price(k.px):"无次开"),k.col,15,"middle",650);
    }
    if(k.selected||!k.valid)str+=`<circle cx="${pos}" cy="${v}" r="5.2" stroke="${k.col}" stroke-width="2.5" fill="white"/>`;
    else str+=ln(pos-5,v-5,pos+5,v+5,k.col,3)+ln(pos+5,v-5,pos-5,v+5,k.col,3);
  }
  $("chart").innerHTML=`<svg style="display:block;min-width:680px;width:100%" viewBox="0 0 ${w} ${h}">${str}</svg>`;
}
function refreshTape(){
  if(tap.s<0){if(!tap.request)openTicker(db.stocks.findIndex(a=>a[0]==="002290.SZ"),db.days.indexOf("2026-07-30"));return}
  const [symbol,name]=db.stocks[tap.s],rows=tap.rows.filter(r=>r.side===side);
  const e=rows.find(z=>z.t===tap.t)||rows.at(-1),i=rows.indexOf(e);
  tap.t=e?.t??null;
  $("tickerName").textContent=(name||"")+" "+symbol;
  $("tickerRule").textContent=state(current)+" · "+current.name;
  $("tickerStatus").textContent=tap.bars.length?`2019 年以来有 ${rows.length} 条${side===1?"买入":"卖出"}提示。`+(rows.length?"":"这个方向没有提示。"):"该代码在本地档案中没有可显示的日线。";
  $("priorSignal").disabled=i<=0;$("nextSignal").disabled=i>=rows.length-1;$("lastSignal").disabled=!rows.length;
  drawPrice(e,rows);
  const k=e?describe(e):null;
  $("tickerDetail").innerHTML=k?`<b style="color:${k.col}">${db.days[e.t]}　${side===1?"买":"卖"}${e.rank} · ${k.note}</b>　${e.px?db.days[e.t+1]+" 开盘 "+price(e.px)+" 元":"无可用次开"}　${k.moved}　20 日后股价变化 ${pct(Number.isFinite(e.move)?e.move:null)}`:"";
  const names=["原始","短期补报","有条件延长"];
  $("stockRows").innerHTML=rows.length?"<table><thead><tr>"+["信号日","序号","来源","条件","次开价","基准开仓","过滤后","20 日股价","回放净收益"].map(t=>`<th>${t}</th>`).join("")+"</tr></thead><tbody>"+
    rows.map(describe).map(a=>`<tr data-t="${a.t}" class="${a.t===e.t?'focus':''}"><td>${db.days[a.t]}</td><td>${a.rank}</td><td>${names[a.src]}</td><td style="color:${a.col}">${a.note}</td><td>${price(a.px)}</td><td>${a.old?"是":"否"}</td><td>${a.moved}</td><td>${pct(Number.isFinite(a.move)?a.move:null)}</td><td>${a.active?pct(a.out):"—"}</td></tr>`).join("")+"</tbody></table>":"";
  const line=$("stockRows").querySelector(".focus");
  if(line)$("stockRows").scrollTop=Math.max(0,line.offsetTop-105);
}
$("tickerForm").onsubmit=ev=>{
  ev.preventDefault();
  const code=$("ticker").value.trim().toUpperCase();
  const idx=db.stocks.findIndex(a=>a[0]===code||a[0].split(".")[0]===code||(code&&a[1].toUpperCase()===code));
  if(idx>=0)openTicker(idx);else $("tickerStatus").textContent="找不到这个代码或简称，请输入六位股票代码。";
};
$("example").innerHTML='<option value="">快速切换示例</option>'+Object.keys(db.alerts).map(i=>`<option value="${i}">${esc(db.stocks[i][1])} ${esc(db.stocks[i][0])}</option>`).join("");
$("example").onchange=ev=>{if(ev.target.value!=="")openTicker(+ev.target.value)};
$("stockRows").onclick=ev=>{const row=ev.target.closest("tr[data-t]");if(row){tap.t=+row.dataset.t;refreshTape()}};
function nearSignal(n){
  const list=tap.rows.filter(r=>r.side===side),now=list.findIndex(v=>v.t===tap.t);
  tap.t=list[now+n]?.t;refreshTape();
}
$("nextSignal").onclick=()=>nearSignal(1);$("priorSignal").onclick=()=>nearSignal(-1);
$("lastSignal").onclick=()=>{tap.t=null;refreshTape()};
