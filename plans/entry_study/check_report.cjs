"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"), path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require("node:url");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/entry_study_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,
   executablePath:process.env.EDGE_BIN || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
   args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const page=await browser.newPage({viewport:{width:1240,height:1050},offline:true});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",req=>{if(!req.url().startsWith("file:"))errors.push(req.url())});
  await page.goto(pathToFileURL(path.join(folder,"index.html")).href);
  assert.deepEqual(errors,[]);
  assert.match(await page.locator("#main").innerText(),/635,393/);
  assert.match(await page.locator("#main").innerText(),/1.385%/);
  await page.screenshot({path:path.join(folder,"preview.png")});
  await page.locator("#ref").selectOption("trend");
  assert.match(await page.locator("#both").innerText(),/15 \/ 16/);
  const states=await page.evaluate(()=>{
   const checks=[];
   for (const period of ["recent","comparison","full"])
   for (const ref of ["stockyear","date","trend"])
   for (const fee of ["gross","net"])
   for (const horizon of [5,10,20,60]){
     for (const [id,value] of Object.entries({period,ref,fee}))document.getElementById(id).value=value;
     document.querySelector('[data-h="'+horizon+'"]').click();
     const complete=!/NaN|undefined/.test(document.body.innerText)&&
       document.querySelectorAll("#main tr").length===4&&document.querySelectorAll("#triggers tr").length===4;
     checks.push({complete,href:document.getElementById("stock").href});
   }
   return checks;
  });
  assert.ok(states.every(s=>s.complete && fs.existsSync(fileURLToPath(s.href))));
  await page.setViewportSize({width:390,height:840});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log(states.length,"offline report combinations verified");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
