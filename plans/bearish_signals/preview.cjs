"use strict";
/* Side-by-side logic is derived from the actual offline chart, not a second price feed. */
const {chromium}=require("playwright");
const path=require("node:path"),{pathToFileURL}=require("node:url");
const out=path.resolve(__dirname,"../../runtime_layer/reports/bearish_signals_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const p=await browser.newPage({offline:true,viewport:{width:1120,height:950},deviceScaleFactor:1});
  await p.goto(pathToFileURL(path.join(out,"replay.html")).href+"?symbol=001219&date=2026-10-30");
  await p.waitForFunction(()=>!document.querySelector("#visible").hidden&&document.querySelector("#name").innerText.includes("001219"));
  async function frame(){
   return p.locator("#price").evaluate(svg=>{
    const el=svg.cloneNode(true);
    el.id="";
    el.setAttribute("viewBox","0 0 1170 317");
    for(const t of el.querySelectorAll("text"))t.setAttribute("font-size","16");
    return el.outerHTML
   });
  }
  const a=await frame();
  await p.locator("#invert").click();
  const b=await frame();
  const label=await p.locator("#name").innerText();
  const cards=await p.locator("#claim").evaluate(el=>[...el.querySelectorAll("div")].map(c=>[c.firstChild.innerText,c.querySelector("b").innerText]));
  const sheet=await browser.newPage({offline:true,viewport:{width:1120,height:940},deviceScaleFactor:1.25});
  await sheet.setContent('<meta charset="utf-8"><style>*{box-sizing:border-box}body{margin:0;font:16px "Segoe UI","Microsoft YaHei",sans-serif;color:#123346}main{width:1120px;background:white;border-top:5px solid #11a294}header{padding:20px 30px;color:#e7faf7;background:#10313f}h1{font-size:26px;margin:0 0 8px}svg{display:block;width:1080px;margin:12px 20px 0;border-bottom:1px solid #e8edef}.stats{display:flex;gap:10px;margin:14px 26px}.stats div{flex:1;background:#ebf4f5;padding:14px 18px;color:#315767;border-radius:6px}strong{font-size:24px;display:block;margin-top:6px;color:#10313f}footer{color:#526d78;padding:0 26px 18px;font-size:15px}</style><main><header><h1>'+label+'　｜　同一只股票，两种观察方向</h1>信号日收盘为 100，按对数比例上下翻转。橙点为信号，蓝绿点为次日开盘，深色点为第 20 日收盘。</header>'+a+b+'<div class="stats">'+cards.map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join("")+'</div><footer>2026-11-02 至 2026-11-27　·　空头收益仍用前复权原股价格计算，每边扣 0.1%。单批示例，未计融券可得性。</footer></main>');
  await sheet.locator("main").screenshot({path:path.join(out,"paired.png")});
  console.log("Paired original and reflected SVG charts exported from local record.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
