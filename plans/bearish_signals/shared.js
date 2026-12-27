"use strict";
const D=/*PAYLOAD*/null;
const $=id=>document.getElementById(id);
const val=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):"—";
const pct=(v,d=2)=>Number.isFinite(v)?val(100*v,d)+"%":"—";
const pts=v=>Number.isFinite(v)?(v>1.e-7?"+":"")+val(v*100):"—";
const num=v=>Number.isFinite(v)?v.toLocaleString("zh-CN"):"—";
const pl=v=>Number.isFinite(v)?'<span class="'+(v>0?"pos":v<0?"neg":"")+'">'+(v>0?"+":"")+pct(v)+'</span>':"—";
const esc=v=>String(v??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const opt=(id,v,t)=>$(id).add(new Option(t,v));
const card=(k,v,note)=>"<div><small>"+k+"</small><b>"+v+"</b><small>"+note+"</small></div>";
const table=(id,cols,rows,highlight=-1)=>{
 $(id).innerHTML="<thead><tr>"+cols.map(x=>"<th>"+x+"</th>").join("")+"</tr></thead><tbody>"+rows.map((a,i)=>'<tr'+(i===highlight?' class="sel"':"")+'>'+a.map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")+"</tbody>";
};
const line=(x,y,a,b,color="#dce7ec",w=1,dash="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+color+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
const text=(x,y,label,color="#526a79",align="start",size=13)=>'<text x="'+x+'" y="'+y+'" font-size="'+size+'" text-anchor="'+align+'" fill="'+color+'">'+esc(label)+'</text>';
const path=(p,c,w=2)=>'<polyline points="'+p.map(q=>q.join(",")).join(" ")+'" stroke-width="'+w+'" stroke="'+c+'" fill="none"/>';
const dot=(x,y,col,r=4)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+col+'" stroke="white"/>';
const ink="#183d50",teal="#007970",orange="#bc6227",green="#007c63",red="#c44a40",blue="#2669ac";
