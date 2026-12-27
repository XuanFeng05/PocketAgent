"use strict";
const {chromium}=require("playwright"),path=require("node:path"),fs=require("node:fs");
const {pathToFileURL,fileURLToPath}=require("node:url");
const assert=require("node:assert/strict");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/breadth_exits_20261127");
(async()=>{
 const browser=await chromium.launch({headless:true,
   executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
   args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const page=await browser.newPage({viewport:{width:1330,height:1180},locale:"zh-CN",offline:true});
  const issues=[];
  page.setDefaultTimeout(5500);
  page.on("pageerror",e=>issues.push(e.message));page.on("request",x=>{if(!x.url().startsWith("file:"))issues.push(x.url())});
  const tab=id=>page.locator('[data-page="'+id+'"]').click();
  const txt=id=>page.locator("#"+id).innerText();
  const choose=(id,value)=>page.locator("#"+id).selectOption(value);
  async function check(){
    assert.deepEqual(issues,[]);
    assert.ok(!/NaN|undefined|Infinity/.test(await page.locator("main").innerText()));
    const links=await page.evaluate(()=>[...document.links].map(a=>a.href));
    assert.ok(links.every(x=>fs.existsSync(fileURLToPath(x))),"missing local link");
    return true;
  }
  await page.goto(pathToFileURL(path.join(folder,"index.html")).href);
  await check();
  assert.match(await txt("head"),/4.15%/);
  assert.match(await txt("reading"),/19 批收益更高，43 批回撤更小/);
  await tab("timing");await check();
  assert.match(await txt("timeText"),/31 \/ 44/);
  assert.match(await txt("timeDetails"),/2.38% → 4.15%/);
  assert.match(await txt("tailDetails"),/-21.64%/);
  assert.match(await txt("allocation"),/-1.68/);
  await page.screenshot({path:path.join(folder,"duration.png")});
  await choose("historySize","12");assert.match(await txt("timeText"),/28 \/ 44/);
  await choose("period","old");assert.ok(await page.locator("#timeDetails").isHidden());await check();
  await choose("period","full");await choose("historySize","0");
  await tab("main");
  assert.equal(await page.locator("#scatter circle").count(),368);
  await page.screenshot({path:path.join(folder,"summary.png")});
  await tab("universe");
  await choose("limit","same");
  assert.equal(await page.locator("#rank tbody tr").count(),4);
  await choose("limit","drawdown");
  assert.equal(await page.locator("#rank tbody tr").count(),3);
  await choose("limit","all");
  await page.locator("#search").fill("userATR");
  await page.locator("#rank button").first().click();
  assert.match(await txt("era"),/0.98%/);
  await page.locator("#search").fill("");
  await tab("events");await choose("rule","sl10");
  assert.match(await txt("countCards"),/1,525/);
  await page.locator("#bad").click();
  assert.match(await txt("eventLabel"),/2015-06-29/);
  await page.screenshot({path:path.join(folder,"events.png")});
  await choose("rule","box15_10");await tab("main");assert.match(await txt("head"),/18.35%/);
  for (const era of ["old","recent","early","middle","late","full"]){
    await choose("period",era);
    for(const order of ["high_first","low_first"]){
      await choose("order",order);await check();
    }
  }
  await tab("longer");assert.match(await txt("capEra"),/6.55%/);
  await page.locator("summary").first().click();
  assert.match(await txt("capExecution"),/6.20%/);await check();
  await choose("sample","spaced");assert.match(await txt("longText"),/33 次/);
  await choose("cap","60");await check();
  await tab("checks");assert.ok((await page.locator("#minute tbody tr").count())>=12);
  assert.match(await txt("minute"),/264 → 10/);
  assert.match(await txt("walk"),/5.61%/);assert.match(await txt("walk"),/4.83%/);
  assert.match(await txt("delayed"),/376/);
  await choose("rule","tp10");assert.match(await txt("resampleText"),/19.87%/);
  await page.screenshot({path:path.join(folder,"checks.png"),fullPage:true});
  await page.setViewportSize({width:390,height:840});
  for(const id of ["main","events","checks","longer","universe","timing"]){
    await tab(id);assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),id);await check();
  }
  await page.setViewportSize({width:1330,height:1180});
  await page.goto(pathToFileURL(path.join(folder,"replay.html")).href);
  await page.waitForFunction(()=>document.querySelectorAll("#history button").length===5);
  await check();
  assert.match(await txt("totals"),/14.78%/);assert.match(await txt("totals"),/-11.95%/);
  assert.match(await txt("totals"),/\+26.73/);
  assert.match(await txt("bounds"),/止盈 45.425/);
  assert.match(await txt("bounds"),/止损 35.550/);
  assert.match(await txt("action"),/2026-11-12/);
  assert.equal(await page.locator("#daily tbody tr").count(),20);
  await page.screenshot({path:path.join(folder,"trade.png")});
  await page.locator("#batch summary").click();
  assert.equal(await page.locator("#cohort option").count(),79);
  await page.waitForFunction(()=>document.querySelectorAll("#byStock tbody button").length>100);
  await choose("by","better");await check();
  const issue=page.locator("#byStock button").first();
  const ex=(await issue.innerText()).slice(0,6);
  await issue.click();
  await page.waitForFunction(v=>document.querySelector("#caption").innerText.includes(v)&&document.querySelector("#caption").innerText.includes("2026-10-30"),ex);
  assert.equal(await page.locator("#sym").inputValue(),ex);
  await page.locator('[data-sym="300799"]').click();
  await page.waitForFunction(()=>document.getElementById("caption").textContent.includes("300799"));
  const dt=page.locator("#history button").filter({hasText:"2024-01-22"});
  await dt.click();
  assert.match(await txt("action"),/16.88/);
  assert.match(await txt("action"),/5 个市场日/);
  await page.locator("#sym").fill("002230");
  await page.waitForFunction(()=>document.getElementById("caption").textContent.includes("002230"));
  assert.equal(await page.locator("#history button").count(),1);
  await page.locator("#sym").fill("123456");
  assert.match(await txt("message"),/没有找到/);
  await page.locator("#sym").fill("002290");
  await page.waitForFunction(()=>document.getElementById("caption").textContent.includes("002290"));
  await choose("rule","userATR");
  await page.waitForFunction(()=>document.getElementById("action").textContent.includes("0.25"));
  assert.match(await txt("bounds"),/跟踪启动/);
  await choose("order","high_first");
  await page.setViewportSize({width:390,height:810});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await check();
  await page.goto(pathToFileURL(path.join(folder,"replay.html")).href+"?rule=tp10&order=high_first&group=2015-06-29");
  await page.waitForFunction(()=>document.querySelectorAll("#byStock button").length>100);
  assert.match(await txt("caption"),/2015-06-29/);
  assert.equal(await page.locator("#rule").inputValue(),"tp10");
  assert.equal(await page.locator("#order").inputValue(),"high_first");await check();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  console.log("Verified two offline documents, 368 rules, dates, intraday paths, caps, three symbols, blocked sells and mobile width.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
