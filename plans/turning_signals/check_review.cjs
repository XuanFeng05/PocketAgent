"use strict";
const path=require("node:path"),fs=require("node:fs"),assert=require("node:assert/strict");
const {fileURLToPath}=require("node:url");
const {open,output}=require("./snapshots.cjs");
async function main(){
  const {browser,page:p,errors}=await open();
  const txt=id=>p.locator("#"+id).innerText();
  const select=(id,v)=>p.locator("#"+id).selectOption(v);
  const click=id=>p.locator("#"+id).click();
  const check=async()=>{
    assert.deepEqual(errors,[]);
    assert.ok(!/NaN|undefined|Infinity/.test(await p.locator('main').innerText()));
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),"overflow");
    for(const url of await p.evaluate(()=>[...document.links].map(a=>a.href))){
      assert.ok(fs.existsSync(fileURLToPath(url)),"missing link "+url);
    }
  };
  const search=async(code)=>{
    await p.locator("#stock").fill(code);await p.locator("#stock").press("Enter");
    await p.waitForFunction(code=>document.getElementById("headline").innerText.includes(code),code)
  };
  try{
    await check();
    assert.match(await txt("headline"),/300554/);
    const sample=await p.evaluate(()=>{
      const e=S.chosen,idx=e.g.i;
      return {first:value(e.g.list[0].px),last:value(e.px),
        long:delta(legNet(S.groups[idx-1].last,e)),short:delta(legNet(e,S.groups[idx+1].last)),
        d5:delta(after(e,5)),d20:delta(after(e,20)),
        hit:D.timing.filter(t=>t.scope==="repeat"&&t.period==="test").map(x=>pct(x.hit))};
    });
    assert.ok((await txt("events")).includes(sample.first)&&(await txt("events")).includes(sample.last));
    assert.equal((await txt("legs")).split(sample.last).length,3);
    assert.ok((await txt("legs")).includes(sample.long)&&(await txt("legs")).includes(sample.short));
    const hitText=await txt("hitbars");
    assert.ok(sample.hit.length===2&&sample.hit.every(h=>hitText.includes(h)));
    await click("stopAt");
    assert.match(await txt("takeaway"),/尚未到次开/);
    assert.ok(!(await txt("box")).includes(sample.last)&&!(await txt("box")).includes(sample.d20));
    assert.ok(await p.evaluate(()=>S.events.every(x=>x.t<=S.cut&&(!x.px||x.t+1<=S.cut))&&!S.chosen.g.closed));
    await p.locator("#box").screenshot({path:path.join(output,"replay.png")});
    await click("plus");
    assert.ok((await txt("takeaway")).includes(sample.last)&&!(await txt("takeaway")).includes(sample.d5));
    await click("forward");assert.ok((await txt("takeaway")).includes(sample.d5));
    await click("end");await click("refs");await click("cycle");
    assert.ok(await p.evaluate(()=>S.lo<D.days.indexOf("2024-04-16")&&S.hi>D.days.indexOf("2025-04-08")));
    await p.locator("#box").screenshot({path:path.join(output,"whole.png")});
    await click("refs");await click("prev");assert.match(await txt("facts"),/2024-05-20/);
    await click("next");assert.match(await txt("facts"),/2024-05-22/);
    await click("endpoints");assert.doesNotMatch(await txt("events"),/2024-05-20/);
    await click("showAll");assert.match(await txt("events"),/2024-05-20/);
    await click("zoomIn");await click("zoomOut");await click("latest");
    for(let j=0;j<6;j++){
      await p.evaluate(j=>showCase(j),j);
      assert.ok(await p.evaluate(j=>day(S.chosen.t)===D.examples[j].date&&S.s===D.examples[j].s,j));
      await check();
    }
    await select("cases","1");
    await p.waitForFunction(()=>document.getElementById("headline").innerText.includes("300707"));
    assert.match(await txt("facts"),/2022-08-02/);
    await select("version","plus");
    assert.match(await txt("facts"),/2022-06-28/);
    for(const v of ["original","watch","dense","balanced"])await select("version",v);
    for(const symbol of ["000001","000028","000003","002230","002290","600519"]){
      await search(symbol);await check();
      assert.ok(await p.evaluate(()=>S.events.length===D.stocks[S.s][3]+D.stocks[S.s][4]));
      if(symbol==="000028")assert.match(await txt("status"),/尚未触发/);
      if(symbol==="000003")assert.match(await txt("status"),/没有有效日线/);
    }
    for(const id of ["period","cohort","hold","valuation"]){
      for(const v of await p.locator("#"+id+" option").evaluateAll(items=>items.map(a=>a.value))){
        await select(id,v);await check();
        for(const area of ["hitbars","runTable","waveTable","marketTable","dirTable","twoTable","pairTable","liveTable","countsTable","criteriaTable","ownTable"]){
          assert.ok((await txt(area)).length>32,area+" "+v);
        }
      }
    }
    await p.evaluate(()=>showCase(4));await p.setViewportSize({width:390,height:900});
    await p.evaluate(()=>draw());await check();
    await p.locator("#box").screenshot({path:path.join(output,"mobile.png")});
    const note={verified:true,examples:6,periods:7,symbols:5563,offline:true,errors};
    fs.writeFileSync(path.join(output,"browser_check.json"),JSON.stringify(note));
    console.log(note);
  } finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
