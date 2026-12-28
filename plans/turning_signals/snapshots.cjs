"use strict";
const {chromium}=require("playwright"),path=require("node:path"),fs=require("node:fs");
const {pathToFileURL}=require("node:url");
const output=path.resolve(__dirname,"../../runtime_layer/reports/turning_signals_20261127");
async function open(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.EDGE_BIN||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
  const page=await browser.newPage({offline:true,viewport:{width:1280,height:1050},locale:"zh-CN"});
  page.setDefaultTimeout(8000);
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",d=>{if(d.type()==="error")errors.push(d.text())});
  page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
  await page.goto(pathToFileURL(path.join(output,"index.html")).href,{waitUntil:'load'});
  await page.waitForFunction(()=>document.getElementById("takeaway").innerText.trim().length>5).catch(()=>console.log(errors));
  return {browser,page,errors};
}
async function snap(){
 const {browser,page,errors}=await open();
 try{
   const shot=async name=>page.locator('#box').screenshot({path:path.join(output,name+".png")});
   for(const [i,name] of ["sanchao","weitang","meiri","youde","hesheng","ifly"].entries()){
     await page.evaluate(i=>showCase(i),i);
     await shot(name);
     console.log(name,await page.locator("#takeaway").innerText());
   }
   await page.evaluate(()=>showCase(0));
   await page.screenshot({path:path.join(output,"overview.png")});
   await page.locator("#study").screenshot({path:path.join(output,"study.png")});
   if(errors.length)throw Error(errors.join("|"));
 }finally{await browser.close()}
}
module.exports={open,output};
if(require.main===module)snap().catch(e=>{console.error(e);process.exitCode=1});
