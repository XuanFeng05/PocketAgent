const line=(x,y,a,b,color="#d9e4e8",px=1,dash="")=>`<line x1="${x}" x2="${a}" y1="${y}" y2="${b}" stroke="${color}" stroke-width="${px}" stroke-dasharray="${dash}"/>`;
const label=(x,y,text,c=gray,at="middle",size=13,bold=0)=>`<text x="${x}" y="${y}" fill="${c}" text-anchor="${at}" font-size="${size}" font-weight="${bold?650:400}" dominant-baseline="middle">${text}</text>`;
const rect=(x,y,w,h,c,rad=0)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" rx="${rad}"/>`;
const dot=(x,y,c,r=5)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="#fff" stroke-width="1.5"/>`;
const curve=(z,col,sw=2)=>`<polyline points="${z.map(pair=>pair.join(",")).join(" ")}" stroke="${col}" stroke-width="${sw}" fill="none" stroke-linejoin="round" stroke-linecap="round"/>`;
const svg=(w,h,z)=>`<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">${z}</svg>`;
function drawCurve(){
  const paths=[["always","none",gray,"原节奏"],["weak80","none",teal,"80% 门槛"],["weak80","gap4",blue,"80% ＋ 间隔 4 日"]];
  const tapes=paths.map(([a,b])=>D.paths[`${period}-${a}-${cap}-${b}`].map(v=>v[0]));
  const lo=D.window[period][0],n=tapes[0].length;
  const low=Math.min(...tapes.map(r=>Math.min(...r))),high=Math.max(...tapes.map(r=>Math.max(...r)));
  const l=61,r=1079,x=i=>l+(r-l)*i/(n-1),y=v=>224-(v-low)/(high-low)*162;
  let b=label(l,20,"净值　初始为 1",ink,"start",14,1);
  for(let i=0;i<=4;i++){
    const v=low+(high-low)*i/4;
    b+=line(l,y(v),r,y(v))+label(l-7,y(v),fmt(v),gray,"end");
  }
  const dd=v=>259+Math.abs(v)*315;
  b+=label(l,246,"回撤",ink,"start",13,1);
  for(const v of [0,.15,.30])b+=line(l,dd(v),r,dd(v),v===.15?"#d2a359":"#dde5ec",1,v===.15?"5 3":"")+label(l-7,dd(v),pct(-v,0),gray,"end",12);
  for(let i=0;i<9;i++){
    const p=Math.round(i*(n-1)/8),a=x(p);
    b+=label(a,384,D.dates[lo+p].slice(0,7),gray,i===0?"start":i===8?"end":"middle",12)+line(a,54,a,365,"#e4ecef",1,"3 4");
  }
  tapes.forEach((t,j)=>{
    const C=paths[j][2];let peak=1;
    const pts=t.map((v,i)=>{peak=Math.max(peak,v);return [x(i),dd(v/peak-1)]});
    b+=curve(t.map((v,i)=>[x(i),y(v)]),C,1.95)+curve(pts,C,1.55);
    const a=270+j*234;
    b+=line(a,20,a+21,20,C,3)+label(a+29,20,paths[j][3]+" · "+fmt(t.at(-1),3),C,"start",14,1);
  });
  $("curve").innerHTML=svg(1100,399,b);
}
