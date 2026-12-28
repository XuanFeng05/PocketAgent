"use strict";
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {fileURLToPath,pathToFileURL}=require("node:url"),{chromium}=require("playwright");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/market_attribution_20261127");
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
   const p=await browser.newPage({locale:"zh-CN",offline:true,viewport:{width:1260,height:1080}});
   p.setDefaultTimeout(8500);
   const errors=[];
   p.on('pageerror',e=>errors.push(e.message));p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
   await p.goto(pathToFileURL(path.join(folder,"index.html")).href);
   const txt=id=>p.locator("#"+id).innerText();
   const pick=(key,v)=>p.locator("#"+key+" button[value='"+v+"']").click();
   const snap=(id,file)=>p.locator('#'+id).screenshot({path:path.join(folder,file+".png")});
   const check=async()=>{
      assert.deepEqual(errors,[]);
      const body=await p.locator("main").textContent();
      assert.doesNotMatch(body,/NaN|undefined|Infinity/);
      assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      assert.equal(await p.locator("#allGates tbody tr").count(),15);
      assert.equal(await p.locator("#levels tbody tr").count(),9);
      assert.equal(await p.locator("#fixed tbody tr").count(),4);
      assert.equal(await p.locator("#indexTable tbody tr").count(),6);
      assert.ok(await p.evaluate(()=>[...document.querySelectorAll("svg")].every(x=>!/NaN|Infinity|undefined/.test(x.outerHTML))));
   };
   await check();
   await snap("attribution","parts");await snap("fund","capital");await snap("historic","feb2024");
   await snap("timing","rule");await p.screenshot({path:path.join(folder,"overview.png")});
   for(const link of await p.evaluate(()=>[...document.links].map(a=>a.href))){
      assert.ok(fs.existsSync(fileURLToPath(link)),link)
   }
   let count=0;
   for(const a of ["early","full","test"])for(const b of ["wave","date","trade"])for(const k of [1,5]){
     await pick("period",a);await pick("weight",b);await pick("cap",k);
     await check();
     assert.ok(await p.evaluate(()=>$("total").innerText.includes(pct(selectSummary().net))));
     count++;
   }
   await snap("fund","capital_cap5");
   for(const value of await p.locator("#index option").evaluateAll(a=>a.map(v=>v.value))){
     await p.locator("#index").selectOption(value);await check()
   }
   await p.locator("#index").selectOption("000852_SH");
   for(const t of await p.locator("#example option").evaluateAll(a=>a.map(v=>v.value).filter(Boolean))){
     await p.locator("#example").selectOption(t);await check();
     assert.ok((await txt("dayHead")).includes(t));
   }
   await p.locator("#example").selectOption("2021-01-07");
   await snap("historic","jan2021");
   await p.locator("#example").selectOption("2024-02-05");
   await p.locator("#prev").click();
   assert.equal(await p.locator("#date").inputValue(),"2024-02-02");
   await p.locator("#next").click();assert.equal(await p.locator("#date").inputValue(),"2024-02-05");
   const verified=await p.evaluate(()=>{
     for(const z of [start,...eventList.map(x=>x.signal),end-1]){
       focus=z;drawEvent();
       if(!$("dayHead").innerText.includes(D.dates[z])||/NaN|undefined|Infinity/.test($("historic").innerHTML))throw Error("date "+z);
     }
     return eventList.length;
   });
   await p.setViewportSize({width:390,height:855});
   await check();await snap("attribution","mobile");
   console.log("Offline controls",count,"dates",verified,"indices",await p.locator("#index option").count());
   fs.writeFileSync(path.join(folder,"browser.json"),JSON.stringify({count,verified,errors,offline:true,mobile:true}));
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
