function draw(cursor=null){
  if(S.s<0)return;
  const el=$("canvas"),w=el.clientWidth,h=el.clientHeight,dpr=Math.min(3,Math.max(window.devicePixelRatio||1,1));
  if(w<100||h<100)return;
  el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
  const c=el.getContext("2d");
  c.scale(dpr,dpr);
  const compact=w<620, left=compact?42:57,right=w-10,base=h-(compact?82:104),height=base-45,axis=h-25;
  const cols=S.hi-S.lo+1,inc=(right-left)/cols,cw=Math.min(13,Math.max(.65,inc*.64));
  const xx=t=>left+(t-S.lo+.5)*inc;
  const text=(txt,x,y,col=palette.muted,sz=12,align="left",bold=false)=>{
    c.fillStyle=col;c.textAlign=align;c.textBaseline="middle";
    c.font=(bold?"600 ":"")+sz+'px "Segoe UI", "Microsoft YaHei", sans-serif';
    c.fillText(txt,x,y);
  };
  function line(x,y,x2,y2,color=palette.grid,px=1,dash=[]){
    c.strokeStyle=color;c.lineWidth=px;c.setLineDash(dash);c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.stroke();c.setLineDash([]);
  }
  function box(x,y,b,d,bg,r=5){
    c.fillStyle=bg;c.beginPath();c.roundRect(x,y,b,d,r);c.fill();
  }
  c.fillStyle="#fff";c.fillRect(0,0,w,h);
  const bars=S.records.filter(b=>b.t>=S.lo&&b.t<=S.hi&&(b.flag&16));
  S.geometry={left,right,inc,xx};
  if(!bars.length){
    text("这段时间没有有效日线",w/2,h/2,palette.muted,16,"center");
    return;
  }
  const top=compact?42:48;
  const low=Math.min(...bars.map(b=>b.ema>0?Math.min(b.ema,b.l):b.l));
  const high=Math.max(...bars.map(b=>Math.max(b.h,b.ema||0)));
  const spread=Math.max(high-low,.02),floor=low-.035*spread,ceiling=high+.04*spread;
  const yy=p=>height-(p-floor)*(height-top)/(ceiling-floor);
  const mv=Math.max(...bars.map(b=>b.v||0),1),vh=axis-base-8;
  const xlabels=compact?3:Math.min(8,Math.floor(w/136));
  const lastBar=bars.at(-1);
  for(let k=0;k<=5;k++){
    let v=floor+(ceiling-floor)*k/5,y=yy(v);
    line(left,y,right,y);
    text(v.toFixed(v>999?0:2),left-7,y,palette.muted,compact?10:12,"right");
  }
  for(let i=0;i<xlabels;i++){
    const t=S.lo+Math.round((cols-1)*i/(xlabels-1));
    const x=xx(t),label=(cols>220||i===0||i===xlabels-1)?day(t):md(t);
    line(x,top,x,axis,"#ebeff2",1,[3,5]);
    text(label,x,axis+15,palette.muted,compact?10:12,i===0?"left":i===xlabels-1?"right":"center");
  }
  line(left,base+2,right,base+2);line(left,axis,right,axis);
  text("成交量",left-7,base+10,palette.muted,compact?10:12,"right");
  text("万股",left-7,base+26,palette.muted,compact?10:12,"right");
  text(num(Math.round(mv/10000)),left-7,base+43,palette.muted,compact?10:12,"right");
  const now=S.chosen;
  if(now&&now.t+1>=S.lo&&now.t+1<=S.hi&&now.px){
    const xx0=xx(now.t+1),color=palette[tag(now.s)];
    c.fillStyle=color+"0f";
    c.fillRect(xx0-Math.max(inc/2,3.5),top,Math.max(inc,7),axis-top);
    line(xx0,top,xx0,axis,color+"8a",1,[3,4]);
    line(xx0,yy(now.px),right,yy(now.px),color+"95",1,[5,4]);
  }
  for(const b of bars){
    const x=xx(b.t),col=b.c>b.o?palette.buy:b.c<b.o?palette.sell:"#687e8d";
    line(x,yy(b.h),x,yy(b.l),col,Math.max(.7,Math.min(inc*.3,1.2)));
    c.fillStyle=col;
    c.fillRect(x-cw/2,yy(Math.max(b.o,b.c)),cw,Math.max(1.1,Math.abs(yy(b.o)-yy(b.c))));
    c.fillStyle=col+"ad";c.fillRect(x-cw/2,axis-(b.v||0)/mv*vh,cw,(b.v||0)/mv*vh);
  }
  c.beginPath();c.lineWidth=1.65;c.strokeStyle=palette.blue;
  let lastTime=-2;
  for(const b of bars){
    if(!Number.isFinite(b.ema)||b.ema<=0)continue;
    const x=xx(b.t),y=yy(b.ema);
    if(b.t-lastTime===1)c.lineTo(x,y);else c.moveTo(x,y);
    lastTime=b.t;
  }
  c.stroke();
  if($("refs").checked){
    for(const b of bars){
      if(!b.ref||b.t+20>S.cut)continue;
      const x=xx(b.t),y=yy(b.o);
      c.save();c.translate(x,y);c.rotate(Math.PI/4);c.strokeStyle="#995e00";c.fillStyle="#ffe8a7";c.lineWidth=1.35;c.fillRect(-4,-4,8,8);c.strokeRect(-4,-4,8,8);c.restore();
    }
    text("◆ 参考开盘",left,base+16,"#946200",11,"left",true);
  }
  const visible=S.events.filter(e=>e.t+1>=S.lo&&e.t+1<=S.hi);
  const priority=e=>e===now?-2:e.g.last===e?-1:0;
  const labels=[];
  for(const e of visible){
    const t=e.t+1,b=S.map.get(t),x=xx(t),buy=e.s>0,dir=buy?1:-1;
    const active=e.g.last===e,color=palette[tag(e.s)],shade=active?color:buy?"#fce7e2":"#def3ed";
    const ok=e.px!=null&&b;
    const name=(e.g.list.length===1?side(e.s):e.label)+(ok?" "+value(e.px):" 受限");
    c.font='600 '+(compact?11:13)+'px "Segoe UI", "Microsoft YaHei", sans-serif';
    const width=Math.ceil(c.measureText(name).width)+(compact?10:20);
    const dim=compact?20:24;
    const yTip=ok?yy(buy?b.l:b.h)+dir*5:buy?height:top;
    const yText=buy?height+29:21;
    labels.push({e,x,yTip,dir,yText,width,dim,color,shade,active,name});
    c.fillStyle=color;c.globalAlpha=active?1:.70;c.beginPath();
    const r=active?5.6:4.5;
    c.moveTo(x,yTip);c.lineTo(x-r,yTip+dir*8);c.lineTo(x+r,yTip+dir*8);c.closePath();c.fill();c.globalAlpha=1;
    if(ok&&inc>3){
      c.beginPath();c.arc(x,yy(e.px),inc>6?3.6:2.2,0,Math.PI*2);
      c.fillStyle="#fff";c.fill();c.lineWidth=1.65;c.strokeStyle=color;c.stroke();
    }
  }
  for(const dir of [1,-1]){
    const pool=labels.filter(l=>l.dir===dir).sort((a,b)=>priority(a.e)-priority(b.e)||a.x-b.x);
    const lineLabels=[];let used=4;
    for(const item of pool){
      if(used+item.width+6>w)continue;
      lineLabels.push(item);used+=item.width+6;
    }
    // Fit adjacent labels in chronological order using pooled least-squares centres.
    const groups=[];let offset=2;
    for(const item of lineLabels.sort((a,b)=>a.x-b.x)){
      item.base=offset+item.width/2;
      groups.push({items:[item],offset:item.x-item.base});
      offset+=item.width+6;
      while(groups.length>1&&groups.at(-1).offset<groups.at(-2).offset){
        const b=groups.pop(),a=groups.pop(),n=a.items.length,m=b.items.length;
        groups.push({items:a.items.concat(b.items),offset:(n*a.offset+m*b.offset)/(n+m)});
      }
    }
    for(const group of groups)for(const l of group.items){
      const fit=l.base+Math.max(0,Math.min(w-offset,group.offset));
      line(l.x,l.yTip+dir*9,fit,l.yText-dir*l.dim/2,l.active?l.color:l.color+"b8",l.active?1.3:1,[3,2]);
      box(fit-l.width/2,l.yText-l.dim/2,l.width,l.dim,l.shade);
      text(l.name,fit,l.yText+.3,l.active?"white":l.color,compact?11:13,"center",true);
    }
  }
  const pending=S.events.at(-1);
  if(pending&&pending.t===S.cut&&S.cut===S.hi){
    const y=yy(pending.bar.c),x=xx(S.cut);
    const note=pending.label+" 收盘提示 · 待次开";
    const by=Math.min(height-13,Math.max(top+14,y-25));
    const color=palette[tag(pending.s)];
    line(x,y,x-19,by,color,1.25,[2,2]);
    c.beginPath();c.arc(x,y,4,0,2*Math.PI);c.strokeStyle=color;c.lineWidth=2;c.stroke();
    box(x-166,by-12,148,24,color);
    text(note,x-92,by,"white",12,"center",true);
  }
  if(cursor!=null){
    const x=xx(cursor);
    line(x,top,x,axis,"#233c54",1,[3,3]);
  }
}
$("canvas").addEventListener("pointermove",ev=>{
  const g=S.geometry;if(!g)return;
  const rect=ev.currentTarget.getBoundingClientRect(),x=ev.clientX-rect.left;
  if(x<g.left||x>g.right){$("hover").style.display="none";draw();return}
  const t=Math.max(S.lo,Math.min(S.hi,S.lo+Math.floor((x-g.left)/g.inc)));
  const b=S.map.get(t),el=$("hover"),e=S.events.find(r=>r.t===t),fill=S.events.find(r=>r.t+1===t);
  let html=`<b>${day(t)}</b><br>`;
  if(b?.flag&16){
    html+=`开 ${value(b.o)}　高 ${value(b.h)}<br>低 ${value(b.l)}　收 ${value(b.c)}<br>成交量 ${num(Math.round(b.v/1e4))} 万股<br>EMA26 ${value(b.ema||null)}`;
    if(e)html+=`<br>收盘 ${e.label} · ${src(e.tier)}`;
    if(fill)html+=`<br>${fill.label}次开 ${fill.px?value(fill.px):"受限"}`;
  }else html+="无有效行情";
  el.innerHTML=html;el.style.display="block";el.style.top="36px";
  el.style.left=Math.max(2,Math.min(rect.width-el.offsetWidth-3,x>rect.width*.55?x-el.offsetWidth-16:x+16))+"px";
  draw(t);
});
$("canvas").addEventListener("pointerleave",()=>{$("hover").style.display="none";draw()});
$("canvas").addEventListener("click",ev=>{
  const g=S.geometry;if(!g)return;
  const t=S.lo+Math.floor((ev.clientX-ev.currentTarget.getBoundingClientRect().left-g.left)/g.inc);
  const e=S.events.find(e=>e.t+1===t)||S.events.find(e=>e.t===t);
  if(e){focus(e,false);S.title="";paint()}
});
