"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path");
const {pathToFileURL,fileURLToPath}=require("node:url");
const assert=require("node:assert/strict");
const dst=path.resolve(__dirname,"../../runtime_layer/reports/signal_pairs_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,
  executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
   const p=await browser.newPage({viewport:{width:1370,height:1200},locale:"zh-CN",offline:true});
   const issues=[];
   p.setDefaultTimeout(12000);
   p.on("pageerror",e=>{issues.push(e.message);console.error(e.message)});
   p.on("request",r=>{if(!r.url().startsWith("file:"))issues.push(r.url())});
   const txt=k=>p.locator("#"+k).innerText();
   const choose=(k,t)=>p.locator("#"+k).selectOption(t);
   const tap=(k,v)=>p.locator("[data-"+k+'="'+v+'"]').click();
   const shot=k=>p.screenshot({path:path.join(dst,k+".png")});
   const validate=async()=>{
     assert.deepEqual(issues,[]);
     assert.ok(!/NaN|undefined|Infinity/.test(await p.locator("main").innerText()));
     assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
     const links=await p.evaluate(()=>[...document.links].map(a=>a.href));
     assert.ok(links.every(z=>fs.existsSync(fileURLToPath(z))));
   };
   await p.goto(pathToFileURL(path.join(dst,"index.html")).href);
   await validate();
   assert.match(await txt("summary"),/29.25%/);
   assert.match(await txt("scopes"),/73.09%/);
   assert.equal(await p.locator("#summary article").count(),1);
   await tap("mode","short");assert.match(await txt("summary"),/-0.25%/);
   await tap("mode","switch");assert.equal(await p.locator("#summary article").count(),2);
   assert.match(await txt("reverseCount"),/7,385/);assert.match(await txt("reverseCount"),/8,094/);
   await shot("primary");
   await choose("view","closed");assert.match(await txt("summary"),/44.24%/);assert.match(await txt("summary"),/-3.21%/);
   await choose("rule","asym");await choose("view","marked");
   assert.match(await txt("summary"),/8.33%/);assert.match(await txt("summary"),/3.87%/);
   await shot("limited");
   await tap("tab","repeat");await validate();assert.match(await txt("far"),/84.87%/);
   await tap("tab","matched");assert.match(await txt("pairs"),/10,247/);await choose("entrySet","time60");await validate();
   await tap("tab","risk");assert.match(await txt("exposure"),/2,929/);await validate();
   await tap("tab","main");
   for(const e of ["old","early","middle","late","recent","full"]){
     await choose("era",e);
     for(const m of ["long","short","switch"]){
       await tap("mode",m);await validate();
       await choose("view","live");await validate();await choose("view","marked");
     }
   }
   await p.setViewportSize({width:390,height:834});
   for(const page of ["repeat","matched","risk","method","main"]){
     await tap("tab",page);await validate();
   }
   await p.setViewportSize({width:1370,height:1160});
   await choose("rule","reverse");await p.locator("#go").click();
   await p.waitForFunction(()=>!document.querySelector("#content").hidden&&document.querySelectorAll("#list button").length===7);
   await validate();assert.match(await txt("cards"),/-34.38%/);
   await choose("entry","2");assert.match(await txt("cards"),/90.94%/);
   assert.match(await txt("message"),/同一开盘转为空单/);assert.match(await txt("timeline"),/不加仓/);
   await shot("example");
   await choose("entry","1");assert.match(await txt("cards"),/-180.63%/);
   await tap("mode","short");assert.equal(await p.locator("#list tbody tr").count(),3);
   await tap("mode","long");assert.equal(await p.locator("#list tbody tr").count(),4);
   await tap("mode","switch");await validate();
   for(let i=0;i<6;i++){await choose("rule",String(i));await validate()}
   await tap("code","688256");await p.waitForFunction(()=>document.querySelector("#caption").innerText.includes("688256"));
   assert.match(await txt("cards"),/-1917.62%/);
   await p.locator("#stock").fill("123456");assert.match(await txt("notice"),/没有/);
   await p.setViewportSize({width:391,height:817});
   await tap("code","002290");await p.waitForFunction(()=>!document.querySelector("#content").hidden);
   await validate();
   console.log("Validated both offline pages, all six date ranges, direction filters, open marks, six replays, reversal example, local links and small screens.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
