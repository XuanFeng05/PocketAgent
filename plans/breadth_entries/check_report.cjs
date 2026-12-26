"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require("node:url");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/breadth_entries_20261127");
(async()=>{
  const browser=await chromium.launch({headless:true,
    executablePath:process.env.EDGE_BIN || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
  try{
    const page=await browser.newPage({viewport:{width:1300,height:1110},locale:"zh-CN",offline:true});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",req=>{if(!req.url().startsWith("file:"))errors.push(req.url())});
    await page.goto(pathToFileURL(path.join(folder,"index.html")).href);
    assert.deepEqual(errors,[]);
    assert.match(await page.locator("#cards").innerText(),/5.87%/);
    assert.equal(await page.locator("#bars button").count(),44);
    await page.screenshot({path:path.join(folder,"preview.png")});
    const view=async k=>page.locator('[data-view="'+k+'"]').click();
    await page.locator("#period").selectOption("old");
    assert.equal(await page.locator("#bars button").count(),35);
    await page.locator("#period").selectOption("recent");
    await page.locator("#rel").click();
    assert.equal(await page.locator("#bars button").count(),10);
    await view("lookup");
    assert.equal(await page.locator("#personal tbody tr").count(),5);
    assert.match(await page.locator("#personal").innerText(),/2010-04-30/);
    assert.match(await page.locator("#personal").innerText(),/-11.95%/);
    await page.locator("#code").fill("002230");
    assert.equal(await page.locator("#personal tbody tr").count(),1);
    await page.locator("#personal button").first().click();
    assert.equal(await page.locator("#date").inputValue(),"2015-06-29");
    assert.match(await page.locator("#why").innerText(),/进入候选/);
    await page.locator("#code").fill("123456");
    assert.match(await page.locator("#name").innerText(),/六位/);
    await page.locator("#code").fill("002290");
    await page.locator("#date").selectOption("2026-10-30");
    await page.evaluate(()=>window.scrollTo(0,0));
    await page.screenshot({path:path.join(folder,"symbol.png")});
    await view("history");
    await page.locator("#order").selectOption("dd");
    assert.match(await page.locator("#eventTable tbody tr").first().innerText(),/2015-06-29/);
    await page.locator("#era").selectOption("old");
    assert.equal(await page.locator("#eventTable tbody tr").count(),35);
    await view("research");
    assert.equal(await page.locator("#learn tbody tr").count(),13);
    const checked=await page.evaluate(()=>{
      let n=0;
      for(const e of Array.from(document.getElementById("date").options)){
        document.getElementById("date").value=e.value;
        document.getElementById("date").dispatchEvent(new Event("change"));
        if(/NaN|undefined/.test(document.getElementById("lookup").textContent))throw Error("invalid "+e.value);
        n+=document.querySelectorAll("#members tbody tr").length;
      }
      if(/NaN|undefined/.test(document.querySelector("main").textContent))throw Error("metric");
      return {n,links:Array.from(document.links).map(a=>a.href)};
    });
    assert.equal(checked.n,10403);
    assert.ok(checked.links.every(x=>fs.existsSync(fileURLToPath(x))));
    await page.setViewportSize({width:390,height:820});
    for(const k of ["overview","history","lookup","research"]){
       await view(k);
       assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),k);
    }
    assert.deepEqual(errors,[]);
    console.log(checked.n,"member rows checked, offline page, dates, lookup, tabs, references and mobile width passed.");
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
