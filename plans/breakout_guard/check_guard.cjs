"use strict";
const path=require("node:path"),fs=require("fs"),assert=require("node:assert/strict");
const {chromium}=require("playwright"),{pathToFileURL}=require("url");
const out=path.resolve(__dirname,"../../runtime_layer/reports/breakout_guard_20261127");
const target=pathToFileURL(path.join(out,"index.html")).href;
const data=JSON.parse(fs.readFileSync(path.join(out,"guard_catalog.json"),"utf8"));
const examples=JSON.parse(fs.readFileSync(path.join(out,"guard_examples.json"),"utf8")).trades;
const expected=(x,n=2)=>(x*100).toFixed(n)+"%";
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
 const p=await browser.newPage({locale:"zh-CN",offline:true,viewport:{width:1360,height:1080}}),errors=[];
 p.setDefaultTimeout(8000);p.on("pageerror",e=>errors.push(e.message));
 p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("external request")});
 const shot=(id,key)=>p.locator("#"+id).screenshot({path:path.join(out,key+".png")});
 const txt=id=>p.locator("#"+id).innerText();
 const tab=key=>p.locator('nav [data-tab="'+key+'"]').click();
 const ready=async code=>p.waitForFunction(c=>!document.querySelector("#selected").hidden&&document.querySelector("#profile").innerText.includes(c),code);
 async function layout(){
  assert.deepEqual(errors,[]);
  const ok=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,/NaN|undefined/.test(document.body.innerText)]);
  assert(ok[0]<=ok[1]+1,JSON.stringify(ok));assert(!ok[2]);
 }
 try{
  await p.goto(target);await p.waitForSelector("#graph2 svg");await layout();
  const first=await txt("examples");
  for(const symbol of data.demo.slice(0,3)){
    const id=data.catalog.findIndex(x=>x[0]===symbol);
    const r=examples[id].rows.find(v=>data.dates[v.t]===data.signal);
    assert(first.includes(expected(r.future[3])));
  }
  await shot("caseCapture","same_day");
  await p.click('#intervals [value="0"]');assert((await txt("examples")).includes("后市隐藏"));
  assert(!await p.locator("#lineView").isVisible());
  await p.click('#intervals [value="20"]');await layout();
  await p.click('#intervals [value="-1"]');await layout();
  await p.click("#examples article:nth-child(2) button");await ready("002290");
  assert((await txt("actions")).includes("原规则"));await layout();
  await p.selectOption("#policy","severe");await shot("tradeCapture","delayed_return");
  await p.selectOption("#policy","twin");
  for(const [who,which] of [["600570/2025","saved"],["002290/2022","worse"],["002230/2022","focus"],["300466/2024","breadth"]]){
    await p.click('#shortcuts [data-show^="'+who+'"]');await ready(who.slice(0,6));
    await p.waitForFunction(year=>document.querySelector("#replayTitle").textContent.includes(year),who.slice(7));
    assert(await p.locator("#candles svg").isVisible());await layout();await shot("tradeCapture",which);
  }
  await p.click('#zoom [value="first"]');await p.locator("#candles").press("ArrowRight");
  await p.click('#zoom [value="last"]');await p.selectOption("#filter","changed");await layout();
  await p.fill("#query","600519");await p.locator("#query").press("Enter");await ready("600519");
  await p.fill("#query","平安银行");await p.locator("#suggest button").first().click();await ready("000001");
  await p.fill("#query","999999");await p.locator("#query").press("Enter");assert(await p.locator("#warning").isVisible());
  const bad=data.catalog.find(v=>v[2]<0);
  await p.fill("#query",bad[0]);await p.locator("#query").press("Enter");assert.match(await txt("warning"),/隔离/);
  await p.click('#shortcuts [data-show^="600570"]');await ready("600570");
  await tab("results");await layout();await p.screenshot({path:path.join(out,"results.png")});
  await tab("rules");await layout();
  await p.setViewportSize({width:390,height:870});await p.waitForTimeout(200);
  for(const name of ["cases","replay","results","rules"]){
      await tab(name);await p.waitForTimeout(125);await layout();
      if(name==="cases")await p.screenshot({path:path.join(out,"phone.png")});
  }
  await p.goto(target+"#002290/2025-09-15");await p.reload();await ready("002290");await layout();
  console.log("OK: offline, 3 cases, search, missing and quarantined codes, policy and horizon changes, event filter, keyboard, desktop, mobile.");
 }catch(e){await p.screenshot({path:path.join(out,"failure.png")});console.error(errors);throw e}
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
