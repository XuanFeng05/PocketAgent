"use strict";
const path=require('node:path'),{chromium}=require("playwright"),assert=require("node:assert/strict"),fs=require('node:fs');
const {pathToFileURL,fileURLToPath}=require("node:url");
const out=path.resolve(__dirname,"../../runtime_layer/reports/efi_zero_20261127");
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try{
   const page=await browser.newPage({offline:true,viewport:{width:1200,height:1040},locale:'zh-CN'}),errors=[];
   page.setDefaultTimeout(8000);
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
   await page.goto(pathToFileURL(path.join(out,"index.html")).href);
   const txt=id=>page.locator("#"+id).innerText();
   const check=async()=>{
     assert.deepEqual(errors,[]);
     assert.ok(!/NaN|undefined|Infinity/.test(await page.locator("main").innerText()));
     assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
     assert.ok((await txt("wait")).length>50);
     assert.equal(await page.locator("#timeTable tbody tr").count(),4);
     assert.equal(await page.locator("#turnTable tbody tr").count(),4);
     assert.ok(await page.locator("#priceFig svg circle").count()>=7);
     for(const href of await page.evaluate(()=>[...document.links].map(l=>l.href)))assert.ok(fs.existsSync(fileURLToPath(href)));
   };
   await check();
   await page.locator("section").first().screenshot({path:path.join(out,"primary.png")});
   for(const [i,key] of ["flat","ifly_buy","ifly_sell","hesheng"].entries()){
      await page.locator("#sampleCase").selectOption(String(i));
      await check();
      await page.locator("#caseFrame").screenshot({path:path.join(out,key+".png")});
   }
   for(const s of [-1,1]){
     await page.locator('button[data-s="'+s+'"]').click();
     for(const h of [5,10,60,20]){
       await page.locator('button[data-h="'+h+'"]').click();
       await check();
       assert.ok((await txt("primaryTitle")).includes(h+" 个交易日"));
       assert.ok((await txt("primaryTitle")).includes(s===1?"水下":"水上"));
       assert.ok(await page.evaluate(()=>D.main.filter(x=>x.side===side&&x.horizon===horizon&&x.metric==="ret").every(z=>$("main").innerText.includes(pc(z.left)))));
     }
   }
   await page.locator("#sampleCase").selectOption("0");
   await page.setViewportSize({width:390,height:860});
   await page.evaluate(()=>{example();forest()});
   await check();
   await page.locator("#caseFrame").screenshot({path:path.join(out,"mobile.png")});
   console.log("Verified offline switches, eight comparisons, four examples, links and mobile layout.");
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
