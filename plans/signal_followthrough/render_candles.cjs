"use strict";
/* Real dated candles rendered to shareable offline figures; no network artwork. */
const {chromium}=require("playwright"),path=require("node:path"),fs=require("node:fs");
const {candlePanel}=require("./candles.js");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/signal_followthrough_20261127/candles");
const cards=JSON.parse(fs.readFileSync(path.join(folder,"examples.json"),"utf8"));
const p=v=>v.toFixed(2),pc=v=>(v>0?"+":"")+p(v*100)+"%";
const color=v=>v>=0?"#b63030":"#00705b";
function html(a){
 const chart=candlePanel({...a,decisionIndex:a.buy+28});
 const prefix=a.signal.slice(0,4);
 const after=a.post.map(z=>'<article><div>卖后第 '+z.day+' 日　'+z.date.slice(5).replace("-","/")+'</div><b style="color:'+color(z.change)+'">'+pc(z.change)+'</b><span>收 '+p(z.price)+' 元</span></article>').join("");
 return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>*{box-sizing:border-box}body{margin:0;background:#fff;color:#142f42;font-family:"Microsoft YaHei","Segoe UI",sans-serif;font-variant-numeric:tabular-nums}main{width:1164px;padding:0 12px 10px;border-top:6px solid #12374d}header{display:flex;align-items:center;justify-content:space-between;padding:12px 14px 5px}h2{font-size:27px;margin:0;letter-spacing:.4px}small{font-weight:500;font-size:19px;color:#436179}header strong{font-size:30px;padding-left:12px}svg{display:block}.row{display:flex;gap:12px;margin:2px 12px 0}article{flex:1;background:#f2f6f8;padding:9px 20px 10px;border-radius:8px}article div{color:#344e5e;font-size:17px}article b{display:inline-block;font-size:27px;line-height:1.35;min-width:146px}article span{font-size:18px;color:#395667}footer{font-size:15px;color:#506c7c;display:flex;justify-content:space-between;padding:12px 13px 0}.ema{color:#5f778a}</style><main>'+
   '<header><h2>'+a.name+'　'+a.symbol.slice(0,6)+'　<small>'+prefix+' 年 · '+a.action+'</small></h2><div><small>本笔净收益</small><strong style="color:'+color(a.net)+'">'+pc(a.net)+'</strong></div></header>'+
   '<svg width="1140" height="518" viewBox="0 0 1140 518" xmlns="http://www.w3.org/2000/svg">'+chart.svg+'</svg>'+
   '<div class="row">'+after+'</div><footer><span>前复权日 K　'+a.bars[0].date+' 至 '+a.bars.at(-1).date+'　<span class="ema">灰蓝线 EMA26</span>　<span style="color:#7247b6">紫点为判断日收盘</span></span><span>橙色虚线为卖价，卖后涨跌相对卖价计算</span></footer></main></html>';
}
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
 args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
   const page=await browser.newPage({offline:true,viewport:{width:1164,height:805},deviceScaleFactor:1.5,locale:"zh-CN"});
   for(const row of cards){
     const base=row.symbol.slice(0,6)+"_"+row.signal;
     await page.setContent(html(row));await page.evaluate(()=>document.fonts.ready);
     if(await page.evaluate(()=>document.documentElement.scrollWidth>1164))throw Error(base+" horizontal overflow");
     await page.locator("main").screenshot({path:path.join(folder,base+".png")});
     console.log(base,row.quoteCount,pc(row.net),row.post.map(z=>pc(z.change)).join(" / "));
   }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
