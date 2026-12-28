"use strict";
const {chromium}=require("playwright"),fs=require('node:fs'),path=require('node:path'),assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require('node:url');
const out=path.resolve(__dirname,"../../runtime_layer/reports/efi_patterns_20261127");
async function launch(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--no-first-run","--disable-component-update","--disable-background-networking"]});
  try{
    const page=await browser.newPage({offline:true,locale:"zh-CN",viewport:{width:1240,height:1010}});
    const errors=[];
    page.setDefaultTimeout(8000);
    page.on("pageerror",e=>errors.push(e.message));page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
    await page.goto(pathToFileURL(path.join(out,"index.html")).href);
    async function validate(){
      assert.deepEqual(errors,[]);
      const text=await page.locator("main").innerText();
      assert.doesNotMatch(text,/undefined|NaN|Infinity/);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      assert.equal(await page.locator(".case svg").count(),4);
      assert.equal(await page.locator("#bench tbody tr").count(),4);
      assert.equal(await page.locator("#waiting tbody tr").count(),3);
    }
    await validate();
    for(const link of await page.evaluate(()=>[...document.links].map(a=>a.href))){
      assert.ok(fs.existsSync(fileURLToPath(link)),link);
    }
    const shot=(id,name)=>page.locator("#"+id).screenshot({path:path.join(out,name+".png")});
    await shot("buy","comparison");await shot("divCases","divergences");await shot("waitCases","waiting");await shot("sell","decision");
    for(const el of ["pickDiv","pickWait"]){
      await page.locator("#"+el).selectOption({index:1});await validate();
      await shot(el==="pickDiv"?"divCases":"waitCases",el==="pickDiv"?"ifly":"meiri");
      await page.locator("#"+el).selectOption({index:0});
    }
    for(const name of ["ef2","dp13","dp2","ef13"]){
      await page.locator("#indicator").selectOption(name);
      for(const h of [5,10,60,20]){
        await page.locator('button[data-h="'+h+'"]').click();await validate();
        assert.ok(await page.evaluate(([key,n])=>{
          const expected=D.bench.find(v=>v.key===key&&v.horizon===n&&v.ref==="market_common"&&v.metric==="ret");
          return $("cards").innerText.includes(pc(expected.left))&&$("cards").innerText.includes(pc(expected.right));
        },[name,h]));
      }
    }
    await page.setViewportSize({width:390,height:851});await validate();await shot("divCases","mobile");
    console.log("Verified 16 scenario selections, 8 charts, offline links and mobile width.");
  }finally{await browser.close()}
}
launch().catch(e=>{console.error(e);process.exitCode=1});
