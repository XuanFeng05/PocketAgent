const quiz={s:-1,t:-1,q:20,id:0,marked:false,scores:new Map(),tape:[],shown:[],lastSource:-1};
function messageQuiz(msg){
 $("exerciseAlert").textContent=msg;$("exerciseAlert").hidden=!msg;
}
function practiceStart(){
 const from=page.s>=0?page.s:indexByCode.get("002230");
 if(quiz.lastSource!==from||quiz.s<0){
   quiz.lastSource=from;
   $("practiceCode").value=db.catalog[from][0].slice(0,6);
   startQuestion(true);
 }else paintQuestion();
}
function drawTally(){
 const data=[...quiz.scores.values()];
 $("marks").innerHTML=`已计分 ${data.length} 次<br>你的判断正确 ${data.filter(x=>x.user).length} 次　·　模型正确 ${data.filter(x=>x.model).length} 次`;
}
async function startQuestion(random){
 const seq=++quiz.id;
 $("round").hidden=true;
 try{
  const x=$("practiceCode").value.trim(),s=indexByCode.get(x)??indexByCode.get(x.slice(0,6))??suggestions(x)[0];
  if(s===undefined||db.catalog[s][2]!==1)throw Error("请填写有连续账户的沪深股票代码。");
  if(!itemStore.has(s))await chunk(Math.floor(s/db.width));
  const it=itemStore.get(s),b=await bars(it.candles);
  if(seq!==quiz.id)return;
  const q=+$("horizon").value;
  const list=b.filter(v=>v.t>=it.start&&v.t+q<=lastDay&&Number.isFinite(v.score)&&Number.isFinite(v.c));
  if(!list.length)throw Error("这只股票在当前期限下没有足够的可评分日期。");
  let t=days.indexOf($("practiceDate").value);
  if(random){
    const pool=list.filter(v=>v.t!==quiz.t||s!==quiz.s);
    t=(pool.length?pool[Math.floor(Math.random()*pool.length)]:list[0]).t;
  }
  if(!list.some(v=>v.t===t))throw Error(`该日未开市、没有评分或观察期不足。可选范围 ${dt(list[0].t)} 至 ${dt(list.at(-1).t)}，也可点“随机一天”。`);
  Object.assign(quiz,{s,t,q,tape:b,marked:false,shown:b.slice(Math.max(0,t-69),t+1)});
  $("practiceCode").value=db.catalog[s][0].slice(0,6);
  $("practiceDate").value=dt(t);
  $("exerciseName").textContent=nameOf(s)+" · "+db.catalog[s][0];
  $("exercisePeriod").textContent=`观察日 ${dt(t)}　·　只展示截至收盘的行情`;
  $("exerciseMode").textContent="后市已遮住";
  $("prompt").innerHTML=`<p>今天收盘后做一次选择。你会继续持有，还是在下一开盘卖出，等到第 ${q} 个交易日收盘再买回？</p><p class="muted">本题从明天算第 1 日。选好后再看未来行情与当晚评分。</p>`;
  $("options").hidden=false;$("verdict").hidden=true;$("verdict").innerHTML="";
  $("round").hidden=false;
  messageQuiz("");drawTally();paintQuestion();
 }catch(e){if(seq===quiz.id)messageQuiz(e.message)}
}
function quizResult(b,t,q){
 const out=t+1;
 if(!(b[out].flags&2))return {ok:false,last:t+q,txt:"下一开盘卖出受限，本题不计分。"};
 let k=t+q;
 const close=!!(b[k].flags&4);
 if(!close){
  k++;
  while(k<b.length&&!(b[k].flags&1))k++;
 }
 if(k>=b.length)return {ok:false,last:b.length-1,txt:"截至样本末日仍未能买回，本题不计分。"};
 const sell=b[out].o,back=close?b[k].c:b[k].o,delta=sell/back*.999/1.001-1;
 if(Math.abs(delta)<1.e-6)return {ok:false,last:k,txt:"两种选择扣费后几乎相同，本题不计分。"};
 return {ok:true,last:k,close,sell,back,delta,avoid:delta>0};
}
function reveal(avoid){
 if(quiz.marked||$("round").hidden)return;
 quiz.marked=true;
 const {s,t,q,tape:b}=quiz,r=quizResult(b,t,q),rank=b[t].score;
 const model=rank<=Math.fround(.1);
 const id=[s,t,q].join("_"),duplicate=quiz.scores.has(id);
 if(r.ok&&!duplicate)quiz.scores.set(id,{user:r.avoid===avoid,model:r.avoid===model});
 $("options").hidden=true;$("verdict").hidden=false;
 $("exerciseMode").textContent="已揭晓";
 $("exercisePeriod").textContent=`观察日 ${dt(t)}　·　观察到 ${dt(r.last)}　·　蓝色底为后市`;
 quiz.shown=b.slice(Math.max(0,t-69),r.last+1);
 const pick=x=>x?"卖出暂避":"继续持有";
 $("prompt").innerHTML=`<p>你的选择为<b>${pick(avoid)}</b>。模型分位为 ${fmt(rank*100)}，单日判断为<b>${pick(model)}</b>。</p>`;
 $("verdict").innerHTML=(r.ok?`<h3>${pick(r.avoid)}较好</h3><p>${dt(t+1)} 开盘卖价 ${fmt(r.sell,3)}，${dt(r.last)} ${r.close?"收盘":"顺延开盘"}买回价 ${fmt(r.back,3)}。</p>
    <p>期间股价 ${signed(r.back/r.sell-1)}。暂避扣费后可持有的股数变化 ${signed(r.delta)}。</p>`:`<p>${r.txt}</p>`)+
    (duplicate?"<small>这道题已做过，不重复计分。</small>":"")+`<div class="decision"><button class="accent" id="another">下一道随机题</button></div>`;
 $("another").onclick=()=>startQuestion(true);
 drawTally();paintQuestion();
}
function pointQuiz(i){
 const v=quiz.shown;
 if(!v.length||!quiz.x)return;
 i=range(i,v.length);quiz.cursor=i;
 const a=v[i];
 $("candleRead").innerHTML=`<b>${dt(a.t)}</b>`+(Number.isFinite(a.o)?
   `<span>开 ${fmt(a.o)}</span><span>高 ${fmt(a.h)}</span><span>低 ${fmt(a.l)}</span><span>收 ${fmt(a.c)}</span><span>EMA26 ${fmt(a.ema)}</span>`:"<span>无有效报价</span>");
 $("quizLine")?.setAttribute("transform",`translate(${quiz.x(i)} 0)`);
}
function paintQuestion(){
 if($("practice").hidden||$("round").hidden)return;
 const v=quiz.shown,root=$("blindChart"),w=root.clientWidth,h=root.clientHeight;
 if(!v.length||w<=40)return;
 const values=v.flatMap(r=>[r.l,r.h,r.ema]).filter(Number.isFinite);
 let lo=Math.min(...values),hi=Math.max(...values),a=Math.max(.02,hi-lo);
 lo-=.05*a;hi+=.06*a;
 const top=24,bot=h-27,right=w-47,step=(right-4)/v.length;
 const x=j=>4+(j+.5)*step,y=r=>bot-(bot-top)*(r-lo)/(hi-lo);
 const k=v.findIndex(r=>r.t===quiz.t);
 let out="";
 if(quiz.marked)out+=rect(x(k)+step/2,top,Math.max(0,right-x(k)-step/2),bot-top,"#e9f0fb");
 for(let j=0;j<=5;j++){
  const p=lo+(hi-lo)*j/5;
  out+=line(4,y(p),right,y(p))+label(right+4,y(p)+4,fmt(p,hi>500?1:2));
 }
 for(let j=0;j<v.length;j++){
  const r=v[j];if(!Number.isFinite(r.c))continue;
  const c=r.c>=r.o?up:down,width=Math.max(.75,step*.65);
  out+=line(x(j),y(r.l),x(j),y(r.h),c)+rect(x(j)-width/2,Math.min(y(r.o),y(r.c)),width,Math.max(1,Math.abs(y(r.o)-y(r.c))),c);
 }
 out+=path(v.map((r,j)=>[x(j),y(r.ema)]),"#9072b1",1.35);
 out+=line(x(k),19,x(k),bot,blue,'stroke-dasharray="4 4"')+label(Math.max(22,Math.min(x(k),right-20)),14,"观察日",blue,"middle");
 const marks=w>500?5:3;
 for(let j=0;j<marks;j++){
  const k=Math.round((v.length-1)*j/(marks-1));
  out+=label(x(k),h-6,dt(v[k].t),ink,j===0?"start":j===marks-1?"end":"middle",10.5);
 }
 out+=`<g id="quizLine">${line(0,top,0,bot,ink,'stroke-dasharray="2 4" opacity=".75"')}</g>`;
 root.innerHTML=svg(w,h,out);
 Object.assign(quiz,{x,step});pointQuiz(k);
}
$("exerciseForm").onsubmit=e=>{e.preventDefault();startQuestion(false)};
$("horizon").onchange=()=>startQuestion(false);
$("random").onclick=()=>startQuestion(true);
$("stay").onclick=()=>reveal(false);$("leave").onclick=()=>reveal(true);
$("blindChart").onpointermove=e=>pointQuiz(Math.floor((e.clientX-$("blindChart").getBoundingClientRect().left-4)/quiz.step));
$("blindChart").onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();pointQuiz(quiz.cursor+(e.key==="ArrowRight"?1:-1))}};
window.addEventListener("resize",paintQuestion);
route(location.hash.slice(1)||"002230/2022-03-15");
