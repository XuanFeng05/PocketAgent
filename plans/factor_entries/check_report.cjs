"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"), path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require("node:url");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/factor_entries_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,
   executablePath:process.env.EDGE_BIN || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
   args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const page=await browser.newPage({viewport:{width:1350,height:1110},offline:true});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",req=>{if(!req.url().startsWith("file:"))errors.push(req.url())});
  await page.goto(pathToFileURL(path.join(folder,"index.html")).href);
  assert.deepEqual(errors,[]);
  assert.equal(await page.locator("#items tr").count(),100);
  assert.match(await page.locator("#title").innerText(),/>10%/);
  assert.match(await page.locator("#ep").innerText(),/51 个/);
  await page.screenshot({path:path.join(folder,"preview.png")});
  await page.locator("#flag").selectOption("robust");
  assert.equal(await page.locator("#items tr").count(),3);
  await page.locator("#items tr").last().locator("button").click();
  assert.match(await page.locator("#title").innerText(),/布林线/);
  await page.locator("#flag").selectOption("");
  await page.locator("#search").fill("EFI13");
  assert.equal(await page.locator("#items tr").count(),10);
  await page.locator("#search").fill("");
  for(const value of ["worst","best","win","family","review"]){
    await page.locator("#sort").selectOption(value);
    const values=await page.locator("#items tr").evaluateAll((rows,mode)=>
      rows.map(r=>mode==="family"?Number(r.dataset.id):Number(r.cells[mode==="win"?4:7].textContent)),value);
    if(value!=="review")assert.ok(values.slice(1).every((v,i)=>
       ["worst","family"].includes(value)?v>=values[i]:v<=values[i]));
  }
  const checks=await page.evaluate(()=>{
   let n=0;
   const set=(key,v)=>document.getElementById(key).value=v;
   function verify(){
     if(/NaN|undefined/.test(document.body.innerText))throw Error("bad metric");
     n++;
   }
   for(const p of ["full","early","recent"])for(const r of ["day","peer","sy"])
   for(const k of [5,10,20,60]){
     set("period",p);set("benchmark",r);
     document.querySelector('[data-h="'+k+'"]').click();
     verify();
     if(p!=="early")for(const i of [22,30,51,76,86])for(const t of ["first","all"]){
       set("which",i);set("when",t);document.getElementById("when").dispatchEvent(new Event("change"));
       if(document.querySelectorAll("#regimes tr").length!==6)throw Error("context");
       verify();
     }
   }
   return {n,links:Array.from(document.links).map(a=>a.href)};
  });
  assert.ok(checks.links.every(s=>fs.existsSync(fileURLToPath(s))));
  await page.setViewportSize({width:390,height:840});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log(checks.n,"offline view checks passed");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
