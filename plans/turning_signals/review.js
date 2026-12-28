"use strict";
const $=id=>document.getElementById(id);
const num=n=>n==null?"—":Number(n).toLocaleString("zh-CN");
const pct=(x,d=2)=>x==null||!Number.isFinite(+x)?"—":(100*x).toFixed(d)+"%";
const delta=(x,d=2)=>x==null||!isFinite(x)?"—":(x>0?"+":"")+pct(x,d);
const value=x=>x==null||!isFinite(x)?"—":(+x).toFixed(2);
const day=t=>D.days[t]||"—",md=t=>day(t).slice(5);
const tone=x=>x>0?'up':x<0?'down':'';
const show=x=>`<span class="${tone(x)}">${delta(x)}</span>`;
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const side=s=>s>0?"买":"卖",arrow=s=>s>0?"▲":"▼",tag=s=>s>0?"buy":"sell";
const leg=s=>s>0?"多头":"模拟空头";
const circ=n=>n<=20?String.fromCodePoint(9311+n):"·"+n;
const upper=D.days.length-1;
const palette={ink:'#18364c',buy:'#c53d2b',sell:'#007a61',muted:'#526c7b',blue:'#3368bd',grid:'#e5ecef'};
const src=t=>['','原始','短期补报','有条件延长','价格延长'][Math.abs(t)]||'—';
const S={s:-1,map:new Map(),records:[],cut:upper,lo:D.start,hi:upper,events:[],groups:[],chosen:null,filter:"one",title:"",request:0};
const packs=new Map(Object.entries(D.samples).map(([k,v])=>[Number(k),v])),pending=new Map();
function table(id,heads,rows){
  $(id).innerHTML=rows.length?`<table><thead><tr>${heads.map(c=>`<th>${c}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>Array.isArray(row)?`<tr>${row.map(v=>`<td>${v??'—'}</td>`).join('')}</tr>`:row).join("")}</tbody></table>`:'<p class="note" style="padding:9px">当前范围没有可列出的记录。</p>';
}
window.receiveLocalBars=(base,values)=>values.forEach((v,k)=>packs.set(base+k,v));
function payload(s){
  if(packs.has(s))return Promise.resolve(packs.get(s));
  const bucket=Math.floor(s/D.size);
  if(!pending.has(bucket))pending.set(bucket,new Promise((resolve,reject)=>{
    const el=document.createElement('script');
    el.src='book/'+bucket+'.js';
    el.onload=()=>{el.remove();resolve()};
    el.onerror=()=>{pending.delete(bucket);el.remove();reject(Error("未找到本地图表分片，请保留 index.html 同目录下的 book 文件夹。"))};
    document.head.append(el);
  }));
  return pending.get(bucket).then(()=>packs.get(s));
}
async function decode(src){
  if(!src)throw Error("该股票的本地分片不存在");
  const bytes=Uint8Array.from(atob(src),c=>c.charCodeAt(0));
  const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const v=new DataView(await new Response(reader).arrayBuffer()),r=[];
  if(v.byteLength%D.row_size!==0)throw Error("行情记录长度不完整");
  for(let i=0;i<v.byteLength;i+=D.row_size){
    const t=v.getUint16(i,true),flag=v.getUint16(i+2,true),o=v.getFloat64(i+4,true),c=v.getFloat64(i+12,true);
    r.push({t,flag,o,c,h:Math.max(v.getFloat32(i+20,true),o,c),l:Math.min(v.getFloat32(i+24,true),o,c),v:v.getFloat64(i+28,true),ema:v.getFloat32(i+36,true),
      tier:v.getInt8(i+40),ref:v.getInt8(i+41),local:v.getInt8(i+42),watch:v.getInt8(i+43),move:v.getFloat32(i+44,true),d:v.getFloat32(i+48,true)});
  }
  return r;
}
function signal(q){
  const v=$("version").value,m=Math.abs(q.tier);
  if(v==="dense"&&q.tier<0)return q.tier;
  if(v==="watch"||v==="dense")return m<=2&&m?q.tier:(v==="dense"&&q.watch<0?0:q.watch*4);
  return m<=(v==="original"?1:v==="plus"?2:3)?q.tier:0;
}
function price(t,s){
  if(t+1>S.cut)return null;
  const b=S.map.get(t+1);
  return b&&b.flag&(s>0?1:2)?b.o:null;
}
function after(e,n){
  if(!e.px||e.t+n>S.cut)return null;
  const end=S.map.get(e.t+n);
  if(!end||!(end.flag&16))return null;
  for(let t=e.t+2;t<=e.t+n;t++)if((S.map.get(t)?.flag||0)&32)return null;
  return end.c/e.px-1;
}
function near(e){
  if(!e.px||e.t<D.start+20||e.t>=upper-20)return null;
  if(e.t+1+23>S.cut)return null;
  for(let t=e.t+1-3;t<=e.t+1+3;t++){
    const r=S.map.get(t);
    if(r&&r.ref===e.s&&e.s*(e.px/r.o-1)<=.030000001)return r;
  }
  return false;
}
function rebuild(){
  const out=[],groups=[];let group=null;
  for(const bar of S.records){
    if(bar.t>S.cut)break;
    const tier=signal(bar);
    if(!tier)continue;
    const s=Math.sign(tier),t=bar.t;
    if(!group||group.s!==s){
      if(group){group.closed=true;group.confirm=t}
      group={s,i:groups.length,list:[],closed:false};groups.push(group);
    }
    const e={s,t,tier,r:group.list.length+1,g:group,bar,px:price(t,s)};
    e.label=side(s)+circ(e.r);
    group.list.push(e);group.last=e;out.push(e);
  }
  S.events=out;S.groups=groups;
}
function lookup(t){
  let answer=null;
  for(const e of S.events)if(e.t<=t)answer=e;
  return answer;
}
function windowOf(a,b){
  const n=Math.max(16,Math.round(b-a+1));
  S.hi=Math.min(S.cut,Math.max(D.start+n-1,Math.round(b)));
  S.lo=Math.max(D.start,S.hi-n+1);
}
function focus(e,around=true){
  if(!e)return;
  S.chosen=e;
  if(around)windowOf(e.t-42,e.t+37);
}
function cutoff(t){
  const target=S.chosen?.t;
  S.cut=Math.max(D.start,Math.min(upper,t));rebuild();
  S.chosen=S.events.find(e=>e.t===target)||S.events.at(-1)||null;
  const width=Math.min(180,Math.max(48,S.hi-S.lo));
  windowOf(S.cut-width,S.cut);S.title="";paint();
}
async function pick(s,example=null){
  if(!Number.isInteger(s)||!D.stocks[s])return;
  const request=++S.request;
  $("status").textContent="正在读取本地 K 线…";
  try{
    const rec=await decode(await payload(s));
    if(request!==S.request)return;
    S.s=s;S.records=rec;S.map=new Map(rec.map(row=>[row.t,row]));
    S.cut=upper;S.filter="one";S.title=example?.caption||"";
    $("stock").value=D.stocks[s][0].slice(0,6);
    $("cases").value=example?String(D.examples.indexOf(example)):"";
    rebuild();
    if(example){
      const t=D.days.indexOf(example.date);
      S.chosen=lookup(t);windowOf(t-example.pre,t+example.post)
    }else{
      S.chosen=S.events.at(-1)||null;
      const finish=Math.max(D.start,rec.at(-1)?.t||upper);
      windowOf(finish-109,finish);
    }
    paint();
  }catch(e){$("status").textContent="无法打开。"+e.message;console.error(e)}
}
function changeMethod(){
  const t=S.chosen?.t??S.hi;
  rebuild();S.chosen=lookup(t)||S.events.at(-1)||null;
  S.title="";paint();
}
function detail(e){
  const c=D.calendar[e.t],buy=e.s>0;
  const first=buy?`市场折价超 10% 的占比 ${pct(c[0])}，下偏 3 ATR 的占比 ${pct(c[1])}，该股属于正常量、折价最深的约五分之一。`:
        "价格高出 EMA26 至少 10%，出现异常量，并处于该组偏离最高的约五分之一。";
  const follow=buy?"20 日观察中收盘再创新低，低于上次提示，已间隔至少 2 日。":"20 日观察中收盘高于前次且单日上涨至少 3%。";
  const longer=buy?"市场双重超跌，收盘刷新 60 日低点，较此前整串最低提示收盘再低至少 3%。":"收盘刷新 60 日高点，比此前整串最高提示收盘再高至少 3%，且高出 EMA26 至少 20%。";
  const plain=buy?"收盘刷新 60 日低点，较整串最低提示收盘再低至少 3%。":"收盘创本串新高，比此前最高提示收盘再高至少 15%。";
  return [null,first,follow,longer,plain][Math.abs(e.tier)];
}
function statusText(e){
  if(e.t+1>S.cut)return "尚未到次开";
  if(!e.px)return (S.map.get(e.t+1)?.flag&16)?"开盘受限":"无有效次开";
  return `${md(e.t+1)}　${value(e.px)}`;
}
function legNet(a,b){
  if(!a?.px||!b?.px||a.s===b.s||a.t>=b.t)return null;
  for(let t=a.t+2;t<=b.t+1;t++)if((S.map.get(t)?.flag||0)&32)return null;
  const k=b.px/a.px;
  return a.s>0?k*.999/1.001-1:.999-1.001*k;
}
