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
  const chooseCase=async(code,key="r30_50")=>{
    await p.locator('[data-code="'+code+'"][data-key="'+key+'"]').first().click();
    await ready(code);await check();
  };
  await ready("002230");await check();assert.match(await txt("cards"),/23\.45%/);
  assert.match(await txt("nextDays"),/23\.98%/);
  assert.match(await txt("nextDays"),/15\.55%/);
  assert.match(await txt("groupStats"),/15,486/);
  assert.match(await txt("groupStats"),/56\.94%/);
  assert.match(await txt("groupReasons"),/64\.05%/);
  assert.match(await txt("result"),/第 29 日（2015-10-16）/);
  await p.locator("#lineView").click();assert.match(await txt("chartName"),/收盘折线/);
  await p.locator("#candleView").click();assert.match(await txt("chartName"),/日 K/);
  await chooseCase("002230","recover0_60");assert.match(await txt("cards"),/7\.07%/);
  await chooseCase("002290");assert.match(await txt("cards"),/42\.00%/);
  await sel("date","0");assert.match(await txt("postHead"),/尚未退出/);
  assert.equal((await txt("nextDays")).trim(),"");
  await chooseCase("003004");await shot("rebound");
  assert.match(await txt("result"),/2024-03-18 收盘达到扣费保本线/);
  assert.match(await txt("nextDays"),/-26\.82%/);
  assert.match(await txt("extremes"),/2024-03-21/);
  const panel=await p.locator("#stockChart").textContent();
  assert.match(panel,/买入 01\/24 开 24\.02/);
  assert.match(panel,/卖出 03\/19 开 28\.93/);
  await chooseCase("300125");await shot("loss");assert.match(await txt("cards"),/-38\.36%/);
  assert.match(await txt("nextDays"),/-48\.30%/);
  assert.match(await p.locator("#stockChart").textContent(),/缺/);
  await chooseCase("002230","r30_50");await sel("date","1");
  assert.match(await txt("caption"),/2016-01/);
  assert.match(await txt("nextDays"),/缺报价/);
  await p.locator('[data-code="605255"]').click();await ready("605255");assert.match(await txt("result"),/29 个市场日/);await check();await shot("blocked");
  await p.setViewportSize({width:391,height:850});await check();
  await p.locator("#symbol").fill("123456");assert.match(await txt("msg"),/没有/);
  console.log("Offline reports verified, including the 30/50 candles, original line view, post-exit marks, pending exit, gaps and blocked cover.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
