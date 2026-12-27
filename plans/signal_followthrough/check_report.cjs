"use strict";
const path=require("node:path"),fs=require("node:fs");
const {chromium}=require("playwright");
const {pathToFileURL,fileURLToPath}=require("node:url");
const assert=require("node:assert/strict");
const out=path.resolve(__dirname,"../../runtime_layer/reports/signal_followthrough_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const p=await browser.newPage({offline:true,viewport:{width:1360,height:1180},locale:"zh-CN"});
  const errors=[];
  p.setDefaultTimeout(12000);
  p.on("pageerror",e=>{console.log(e.message);errors.push(e.message)});
  p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
  const txt=id=>p.locator("#"+id).innerText();
  const sel=(k,v)=>p.locator("#"+k).selectOption(v);
  const tab=k=>p.locator('[data-tab="'+k+'"]').click();
  const shot=name=>p.screenshot({path:path.join(out,name+".png")});
  const check=async()=>{
    assert.deepEqual(errors,[]);
    assert.ok(!/NaN|undefined|Infinity/.test(await p.locator("main").innerText()));
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    const links=await p.evaluate(()=>[...document.links].map(a=>a.href));
    assert.ok(links.every(z=>fs.existsSync(fileURLToPath(z))),"missing link");
  };
  await p.goto(pathToFileURL(path.join(out,"index.html")).href);
  await check();assert.match(await txt("topline"),/11\.16%/);await shot("overview");
  await sel("side","-1");assert.match(await txt("topline"),/2\.62%/);
  for(const e of ["full","old"])for(const view of ["closed","clean","marked"]){
    await sel("era",e);await sel("view",view);await check()
  }
  await tab("breakeven");await check();
  assert.equal(await p.locator("#matrix button").count(),25);
  await p.locator('[data-row="28"][data-col="47"]').click();assert.match(await txt("gridText"),/28 → 47/);
  await shot("terms");
  for(const era of ["early","middle","late","test","recent","old","full"]){
    await sel("period",era);await check();
  }
  await tab("hazard");await check();assert.match(await txt("aucTable"),/12\.95%/);
  await sel("target","20");await check();await sel("target","100");
  await tab("universe");assert.equal(await p.locator("#ranking button").count(),207);
  await sel("which","-1");assert.equal(await p.locator("#ranking button").count(),198);
  await p.locator("#search").fill("sprofit20");assert.equal(await p.locator("#ranking button").count(),1);
  await p.locator("#ranking button").first().click();await check();await p.locator("#search").fill("");
  await p.setViewportSize({width:390,height:835});
  for(const page of ["overview","breakeven","hazard","universe","checks"]){await tab(page);await check()}
  await p.setViewportSize({width:1370,height:1200});
  await p.goto(pathToFileURL(path.join(out,"review.html")).href);
  const ready=async v=>p.waitForFunction(w=>!document.querySelector("#content").hidden&&document.querySelector("#caption").innerText.includes(w),v);
  await ready("002230");await check();assert.match(await txt("cards"),/7\.07%/);
  await p.locator('[data-code="002290"]').click();await ready("002290");await check();
  await p.locator('[data-code="003004"]').click();await ready("003004");await check();await shot("rebound");
  await p.locator('[data-code="300125"]').click();await ready("300125");await check();await shot("loss");
  await p.locator('[data-code="605255"]').click();await ready("605255");assert.match(await txt("result"),/29 个市场日/);await check();await shot("blocked");
  await p.setViewportSize({width:391,height:850});await check();
  await p.locator("#symbol").fill("123456");assert.match(await txt("msg"),/没有/);
  console.log("Offline reports verified, 405 rule rows, 25 time pairs, 7 periods, 2 directions, risk filters and 5 symbol cases.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
