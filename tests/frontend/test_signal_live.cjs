/* Optional browser smoke test with the local, read-only A-share fixture and dashboard running. */
const { chromium }=require("playwright");
const path=require("path"),fs=require("fs"),assert=require("assert/strict");
(async()=>{
 const base="http://127.0.0.1:8000", out=path.resolve("runtime_layer/tmp/individual-signals");
 fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
   args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1060},locale:'zh-CN'});
  const errors=[],external=[],log=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.route("**/*",r=>{
    const u=r.request().url();
    log.push(u);
    if(u.startsWith(base+"/"))return r.continue();
    external.push(u);return r.abort()
  });
  const text=async(sel)=>page.locator(sel).innerText();
  const screen=async(name)=>page.screenshot({path:path.join(out,name+".png"),fullPage:true});
  const ready=async()=>{await page.locator('#loading').waitFor({state:"hidden",timeout:16000});await page.locator('#analysis').waitFor({state:"visible",timeout:1800})};
  const go=async(value)=>{
   await page.fill('#code',value);await page.press('#code','Enter');await ready();
  };
  await page.goto(base+'/signals.html');
  await ready();await screen("desktop");
  assert.match(await text("#title"),/科大讯飞/);
  assert.equal(await page.locator("#ta tr").count(),12);
  assert.equal(await page.locator("#ma tr").count(),6);
  assert.equal(await page.locator("#pivots tr").count(),5);
  assert.equal(await page.locator("#periods button").count(),8);
  assert.equal(await page.locator("#prob button").count(),3);
  const orig=await text("#size"),pr=await text("#prob");
  for (const f of ["5m","15m","30m","60m","5h","week","month","day"]){
   await page.locator('[data-period="'+f+'"]').click();
   assert.equal(await page.locator(".panel #graph svg").count(),1);
   assert.doesNotMatch(await text("main"),/undefined|NaN|Infinity/);
   assert.equal(orig,await text("#size"));assert.equal(pr,await text("#prob"));
  }
  await page.locator('[data-n="40"]').click();
  await page.locator('#graph').focus();const tip=await text('#cursor');
  await page.keyboard.press('ArrowLeft');assert.notEqual(tip,await text("#cursor"));
  await page.locator('[data-days="20"]').click();assert.match(await text("#oddsDetail"),/20 日/);
  await page.locator('#edit').click();
  let count=log.length;
  await page.fill("#held","1000");await page.fill("#sellable","300");
  assert.match(await text("#size"),/300/);assert.match(await text("#size"),/700/);
  await page.fill("#risk","-1");assert.match(await text("#size"),/检查/);
  await page.fill("#risk","0.5");assert.equal(log.length,count);
  await page.setViewportSize({width:390,height:884});await screen('mobile');
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#edit').click();
  await go('平安银行');
  assert.match(await text('#ticker'),/000001/);assert.equal(await page.inputValue('#held'),'0');
  await go('601318');
  assert.match(await text('#decision'),/买入/);
  assert.match(await text('#size'),/拟增 200 股/);
  assert.match(await text('#oddsNote'),/三个期限/);
  console.log('Historical buy sample',await text('#size'));
  await page.setViewportSize({width:1390,height:1000});
  await screen("buy");
  await page.setViewportSize({width:390,height:884});
  await go('sh600519');assert.match(await text('#decision'),/买入/);assert.match(await text('#size'),/最低买入量/);
  await page.locator("#edit").click();await page.fill("#equity","3000000");
  assert.match(await text("#size"),/拟增/);
  await page.locator('#reset').click();await page.locator('#edit').click();
  await go('600036.SH');
  await page.setViewportSize({width:1330,height:950});
  await page.fill("#asof","2025-02-11");await go("002230");
  assert.match(await text('#stamp'),/2025-02-11/);
  await page.locator('[data-period="week"]').click();assert.match(await text('#chartTime'),/2025-02-07/);
  await page.locator("#latest").click();await ready();assert.match(await text('#stamp'),/2026-11-27/);
  await page.locator('#timeline button').first().click();await ready();assert.equal(await page.inputValue('#asof'),'2026-11-16');
  await page.fill("#code","000000");await page.press('#code','Enter');
  await page.locator("#message").waitFor({state:"visible",timeout:5000});assert.ok(await page.locator("#analysis").isHidden());
  await go('002290');assert.match(await text("#title"),/禾盛新材/);
  await page.locator('#latest').click();await ready();
  await go('688827');assert.match(await text("#size"),/不满足/);
  assert.ok(await page.locator('#prob button').count()===0);
  await go('000003');assert.match(await text('#notice'),/缺少/);
  assert.match(await text('#decision'),/暂停/);
  await page.goto(base+'/');
  await page.locator('a[href="signals.html"]').click();await ready();
  assert.match(await text("#title"),/科大讯飞/);
  await page.setViewportSize({width:1360,height:935});
  await page.screenshot({path:path.join(out,'preview.png')});
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
  console.log("UI OK",log.length,"local requests");
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
