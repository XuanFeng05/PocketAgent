"use strict";
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require("node:url");
const {chromium}=require("playwright");
const out=path.resolve(__dirname,"../../runtime_layer/reports/bearish_signals_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
 args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
 const pg=await browser.newPage({offline:true,viewport:{width:1390,height:1170},locale:"zh-CN"});
 const errors=[];
 pg.setDefaultTimeout(18000);
 pg.on("pageerror",e=>{console.error(e.message);errors.push(e.message)});
 pg.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
 const txt=id=>pg.locator("#"+id).innerText();
 const click=id=>pg.locator("#"+id).click();
 const select=(id,v)=>pg.locator("#"+id).selectOption(v);
 const go=id=>pg.locator('[data-tab="'+id+'"]').click();
 const wide=()=>pg.setViewportSize({width:1390,height:1170});
 const small=()=>pg.setViewportSize({width:391,height:844});
 const check=async()=>{
   assert.deepEqual(errors,[]);
   assert.ok(!/NaN|undefined|Infinity/.test(await pg.locator("main").innerText()));
   const targets=await pg.evaluate(()=>[...document.links].map(x=>x.href));
   for(const url of targets)assert.ok(fs.existsSync(fileURLToPath(url)),url.slice(0,140));
   assert.ok(await pg.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),"unexpected overflow");
 };
 const shot=(file,fullPage=false)=>pg.screenshot({path:path.join(out,file+".png"),fullPage});
 await pg.goto(pathToFileURL(path.join(out,"index.html")).href);
 await check();
 assert.match(await txt("mainCards"),/65\.23%/);assert.match(await txt("mainCards"),/3\.16%/);
 assert.match(await txt("chain"),/-1\.56%/);assert.match(await txt("chain"),/0\.08%/);
 await shot("overview");
 await go("mirror");assert.equal(await pg.locator("#events tbody tr").count(),17);
 await select("mirrorMode","inverse");assert.equal(await pg.locator("#events tbody tr").count(),12);
 await go("browse");assert.equal(await pg.locator("#all tbody tr").count(),268);
 await pg.locator("#lookup").fill("climax_q");
 assert.equal(await pg.locator("#all tbody tr").count(),1);
 await pg.locator("#all button").first().click();
 await pg.locator("#lookup").fill("");
 for(const period of ["old","early","middle","late","recent","full"]){
   await select("period",period);
   for(const h of ["5","10","60","20"]){
     await select("horizon",h);assert.deepEqual(errors,[]);
     assert.ok(!/NaN|undefined|Infinity/.test(await pg.locator("main").textContent()));
   }
 }
 await go("risk");await check();assert.match(await txt("riskCards"),/59\.29%/);await shot("risk");
 await go("audit");await check();assert.match(await txt("quality"),/2\.65%/);
 await small();
 for(const id of ["mirror","browse","risk","audit","start","batch"]){await go(id);await check()}
 await wide();
 assert.equal(await pg.locator("#demo tbody tr").count(),5);assert.equal(await pg.locator("#current tbody tr").count(),10);
 const ready=async term=>pg.waitForFunction(t=>!document.querySelector("#visible").hidden&&document.querySelector("#name").textContent.includes(t),term);
 await pg.locator("#demo a").first().click();
 await ready("001219");await check();await shot("replay_original");
 assert.match(await txt("name"),/2026-10-30/);
 assert.match(await txt("claim"),/15.40%/);
 const bars=await pg.locator("#price rect").count();
 await click("invert");
 assert.match(await pg.locator("#price").textContent(),/倒数图/);assert.match(await txt("claim"),/15.40%/);
 await shot("replay_flip");await click("reveal");
 assert.ok(await pg.locator("#after").isHidden());assert.ok((await pg.locator("#price rect").count())<bars);
 assert.ok(!/15.40%/.test(await pg.locator("main").innerText()));
 await shot("hidden");
 await click("reveal");await click("latest");await ready("2026-11-27");
 assert.equal(await pg.locator("#group tbody tr").count(),10);
 assert.match(await txt("outcomes"),/未到期/);await check();
 await click("latestDone");await ready("2026-10-30");
 assert.equal(await pg.locator("#group tbody tr").count(),5);
 await pg.locator("#group button").nth(1).click();await ready("301079");
 await select("which","1");await pg.waitForFunction(()=>!document.querySelector("#visible").hidden);
 await check();await select("which","2");await pg.waitForFunction(()=>!document.querySelector("#visible").hidden);await check();
 await pg.locator('[data-code="002583"]').click();await ready("2024-09-25");
 assert.match(await txt("claim"),/-345.68%/);
 await pg.locator('#stock').fill("002230");await ready("002230");assert.equal(await pg.locator("#history tbody tr").count(),10);
 await pg.locator('#stock').fill("123456");assert.match(await txt("status"),/未找到/);
 await small();await pg.locator('[data-code="002290"]').click();await ready("002290");await check();
 await pg.locator("#detail summary").click();await check();
 console.log("Verified local reports, 24 period/horizon pairs, three signal types, key examples, blind mode, reversed prices, mobile width and all links.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
