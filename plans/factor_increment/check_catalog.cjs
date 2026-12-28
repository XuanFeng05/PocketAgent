"use strict";
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const {fileURLToPath,pathToFileURL}=require('node:url');
const dir=path.resolve(__dirname,"../../runtime_layer/reports/factor_increment_20261127");
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
   const page=await browser.newPage({offline:true,viewport:{width:1320,height:1050},locale:"zh-CN"});
   const issues=[];page.setDefaultTimeout(10000);
   page.on("pageerror",err=>issues.push(err.message));
   page.on("request",r=>{if(!r.url().startsWith("file:"))issues.push(r.url())});
   await page.goto(pathToFileURL(path.join(dir,"index.html")).href);
   await page.waitForFunction(()=>tap.s>=0);
   const check=async()=>{
     assert.deepEqual(issues,[]);
     assert.doesNotMatch(await page.locator("main").innerText(),/NaN|undefined|Infinity/);
     assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
   };
   const shot=(section,name)=>page.locator("#"+section).screenshot({path:path.join(dir,name+".png")});
   await check();
   const ticker=async code=>{
     await page.locator("#ticker").fill(code);
     await page.locator("#ticker").press("Enter");
     await page.waitForFunction(code=>document.getElementById("tickerName").textContent.includes(code),code);
     await check();
   };
   await shot("figure","buy_example");
   for(const code of ["600519","000001","000003","002230","002290"])await ticker(code);
   await page.locator("#priorSignal").click();
   const t0=await page.evaluate(()=>tap.t);
   await page.locator("#nextSignal").click();
   assert.ok(await page.evaluate(t=>tap.t>t,t0));
   let audited=0;
   for(const [s,slug,focus] of [[1,"buy","menu_buy_broad"],[-1,"sell","jump1"]]){
     await page.locator('button[data-side="'+s+'"]').click();
     assert.equal(await page.locator("#catalog tbody tr").count(),433);
     assert.equal(await page.evaluate(()=>current.code),focus);
     if(s===-1){
       await ticker("300554");
       await page.evaluate(()=>{tap.t=D.tape.days.indexOf("2024-05-22");refreshTape()});
       assert.match(await page.locator("#tickerDetail").innerText(),/2024-05-22/);
       await shot("figure","sell_example");
       await ticker("002290");
     }
     await shot("overview",slug);
     await shot("detail",slug+"_detail");
     await shot("limits",slug+"_boundary");
     await page.locator("#status").selectOption("主候选");
     assert.equal(await page.locator("#catalog tbody tr").count(),s===1?1:4);
     await page.locator("#reset").click();
     await page.locator("#search").fill("RSI");
     assert.ok(await page.locator("#catalog tbody tr").count()>=7);
     await page.locator("#catalog tbody tr").first().click();
     assert.ok((await page.locator("#name").innerText()).length);
     await page.locator("#reset").click();
     await page.locator("#family").selectOption("MACD");
     assert.ok(await page.locator("#catalog tbody tr").count()>=6);
     await page.locator("#reset").click();
     await page.locator("#sort").selectOption("lift_net");
     const all=await page.evaluate(()=>{
       let n=0;
       for(const r of D.rows.filter(v=>v.side===side)){
         current=r;detail();
         const text=$("detail").textContent+$("signals").textContent;
         if(/NaN|undefined|Infinity/.test(text)||$("name").textContent!==r.name)throw Error(r.code);
         if(r.tr.n>0&&!$("metrics").textContent.includes(pct(r.tr.net)))throw Error("trade "+r.code);
         if($("events").querySelectorAll("tbody tr").length!==4)throw Error("table "+r.code);
         n++;
       }
       activate(side);
       return n
     });
     audited+=all;
     await check();
   }
   await page.locator("#overviewTable tr[data-code='pulse_fast']").click();
   assert.equal(await page.evaluate(()=>current.code),"pulse_fast");
   await ticker("300554");
   await page.evaluate(()=>{tap.t=D.tape.days.indexOf("2024-05-22");refreshTape()});
   assert.ok(await page.evaluate(()=>{
      const prior=tap.rows.find(r=>r.t===D.tape.days.indexOf("2024-05-20"));
      const next=tap.rows.find(r=>r.t===D.tape.days.indexOf("2024-05-22"));
      return !describe(prior).selected&&describe(next).selected;
   }));
   await shot("figure","repeated_example");
   assert.ok((await page.locator("#sale").innerText()).includes("延"));
   for(const href of await page.evaluate(()=>[...document.links].map(a=>a.href)))assert.ok(fs.existsSync(fileURLToPath(href)),href);
   await page.setViewportSize({width:390,height:880});
   await check();
   await shot("detail","mobile");
   console.log("Offline browser verification passed",audited,"detail views audited");
   fs.writeFileSync(path.join(dir,"browser.json"),JSON.stringify({audited,issues,offline:true,mobile:true}));
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
