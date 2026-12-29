"use strict";
const {chromium}=require("playwright"),{pathToFileURL}=require("url"),assert=require("assert/strict");
const fs=require("fs"),path=require("path");
const out=path.resolve(__dirname,"../../runtime_layer/reports/stock_skill_20261127");
const target=pathToFileURL(path.join(out,"index.html")).href;
const database=JSON.parse(fs.readFileSync(path.join(out,"catalog.json"),"utf8"));
const inline=JSON.parse(fs.readFileSync(path.join(out,"inline.json"),"utf8"));
const a=inline[database.catalog.findIndex(k=>k[0]==="002230.SZ")];
const b=inline[database.catalog.findIndex(k=>k[0]==="002290.SZ")];
const expected=x=>Math.abs(100*x).toFixed(2)+"%";
const example=(item,date)=>item.events.find(r=>database.dates[r.sig]===date);
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const errors=[];
  const p=await browser.newPage({locale:"zh-CN",offline:true,viewport:{width:1380,height:990}});
  p.setDefaultTimeout(9500);
  p.on("pageerror",ex=>errors.push(ex.message));
  p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
  p.on("console",x=>{if(x.type()==="error")errors.push(x.text().slice(0,180))});
  const snap=async file=>p.screenshot({path:path.join(out,file+".png")});
  const txt=async id=>p.locator("#"+id).innerText();
  const ready=async code=>p.waitForFunction(c=>document.querySelector("#metrics").innerText.includes(c)&&
      document.querySelector("#plot svg")!==null&&!document.querySelector("#ticker").hidden,code,{timeout:9000});
  async function testWidth(){
    const b=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,
      document.body.innerText.includes("undefined"),document.body.innerText.includes("NaN")]);
    assert(b[0]<=b[1]+1,JSON.stringify(b));assert(!b[2]&&!b[3]);assert.deepEqual(errors,[]);
  }
  try{
   await p.goto(target);await ready("002230");await snap("review");
   const save=example(a,"2022-03-15");
   assert((await txt("detail")).includes(expected(save.change)));
   assert((await txt("metrics")).includes(expected(a.metrics.middle[0])));
   const height=()=>p.locator("#plot").evaluate(e=>e.clientHeight);
   const baseHeight=await height();
   await testWidth();
   await p.click('#scope [value="in"]');
   assert.match(await txt("strip"),/2022/);
   await p.locator("#plot").press("ArrowRight");assert.match(await txt("strip"),/2022-05-05/);
   await p.click("#prev");await p.click("#next");
   assert(Math.abs(await height()-baseHeight)<24,"Chart height drifts between selections");
   await p.click('[data-case^="002290"]');await ready("002290");await snap("miss");
   const miss=example(b,"2025-09-15");
   assert((await txt("detail")).includes(expected(miss.change)));
   assert((await txt("detail")).includes(expected(miss.forward[0])));
   await p.selectOption("#filter","miss");assert.equal(await p.locator("#table tr[data-i]").count(),b.events.filter(r=>!r.initial&&r.back&&r.shares<=0).length);
   await p.locator("#table tr[data-i]").first().click();await p.click("#last");
   assert.match(await txt("detail"),/历史终点/);
   const file=p.waitForEvent("download");await p.click("#export");const dl=await file;
   const data=fs.readFileSync(await dl.path(),"utf8");assert.equal(data.split("\r\n").length,b.events.length+1);
   assert.match(data,/002290\.SZ/);assert.match(data,/2025-09-15/);
   await p.locator("#search").fill("600519");await p.locator("#search").press("Enter");await ready("600519");
   await testWidth();
   await p.locator("#search").fill("平安银行");await p.locator("#results button").first().click();await ready("000001");
   await p.locator("#search").fill("000418");await p.locator("#search").press("Enter");await ready("000418");
   await p.click("#last");await testWidth();assert.match(await txt("detail"),/历史终点/);
   const excluded=database.catalog.find(v=>v[2]===-1)[0];
   await p.fill("#search",excluded);await p.locator("#search").press("Enter");
   assert.match(await txt("notice"),/隔离/);assert(!await p.locator("#ticker").isVisible());
   await p.locator("#search").fill("999999");await p.locator("#search").press("Enter");assert.match(await txt("notice"),/没有匹配/);
   await p.locator("#search").fill("科大讯飞");await p.locator("#search").press("Enter");await ready("002230");
   await p.click("#practiceTab");await p.waitForSelector("#blindChart svg");
   await p.fill("#practiceDate","2022-03-15");await p.click('#exerciseForm button[type="submit"]');
   await p.waitForFunction(()=>document.querySelector("#exercisePeriod").textContent.includes("2022-03-15")&&!document.querySelector("#round").hidden);
   await p.locator("#blindChart").press("ArrowRight");
   assert.match(await txt("candleRead"),/2022-03-15/);
   assert(!(await txt("round")).includes("分位"));
   assert(!await p.locator("#verdict").isVisible());
   assert.equal(await p.evaluate(()=>quiz.shown.at(-1).t),save.sig);
   await snap("blind");
   await p.click("#leave");
   assert.match(await txt("marks"),/已计分 1 次/);
   assert((await txt("verdict")).includes(expected(save.after[2])));
   await snap("revealed");
   await p.click('#exerciseForm button[type="submit"]');await p.click("#stay");
   assert.match(await txt("marks"),/已计分 1 次/);
   await p.click("#another");await p.waitForSelector("#stay");
   await p.fill("#practiceCode","600519");await p.click("#random");
   await p.waitForFunction(()=>document.querySelector("#exerciseName").textContent.includes("600519"));
   await p.click("#stay");await testWidth();
   await p.click("#allTab");assert.match(await txt("all"),/年化中位数/);await snap("all_results");
   await p.click("#methodTab");assert.match(await txt("method"),/Holm/);
   await p.click("#singleTab");await p.click('[data-case^="002230"]');await ready("002230");
   await p.setViewportSize({width:390,height:910});await p.waitForTimeout(200);await testWidth();await snap("phone");
   await p.click("#allTab");await testWidth();
   await p.click("#methodTab");await testWidth();
   await p.click("#practiceTab");await p.waitForSelector("#blindChart svg");await testWidth();
   await p.goto(target+"#002290/2025-09-15");await p.reload();await ready("002290");await testWidth();
   console.log("OK offline, 6 stock paths, stale prices, isolation, keyboard, filter, CSV, blind/reveal, duplicate scoring, tabs, 390px");
  }catch(ex){await snap("failure");console.error(errors,await txt("notice"));throw ex}
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
