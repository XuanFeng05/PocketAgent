// Smoke-test the self-contained report with a real headless browser via its debugging pipe.
const assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const {mkdtempSync, readFileSync, rmSync} = require("node:fs");
const {tmpdir} = require("node:os");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

async function main() {
  const profile = mkdtempSync(path.join(tmpdir(), "pocket-stock-review-"));
  const exe = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
  const child = spawn(exe, ["--headless","--disable-gpu","--no-first-run","--disable-extensions",
    "--disable-background-networking","--remote-debugging-address=127.0.0.1","--remote-debugging-port=0",
    "--user-data-dir="+profile,"about:blank"], {windowsHide:true,stdio:"ignore"});
  let ws;
  try {
    let port;
    for (let i=0;i<100 && !port;i++) {
      try {port=readFileSync(path.join(profile,"DevToolsActivePort"),"utf8").split(/\r?\n/)[0];}
      catch {await wait(100);}
    }
    assert.ok(port, "Edge debug port");
    const targets=await (await fetch("http://127.0.0.1:"+port+"/json/list")).json();
    ws=new WebSocket(targets.find(t=>t.type==="page").webSocketDebuggerUrl);
    await new Promise((res,rej)=>{ws.onopen=res;ws.onerror=rej;});
    const pending=new Map();let id=0;
    ws.onmessage=event=>{const msg=JSON.parse(event.data);if(!pending.has(msg.id))return;
      const resolve=pending.get(msg.id);pending.delete(msg.id);resolve(msg);};
    const send=(method,params={})=>new Promise(resolve=>{pending.set(++id,resolve);ws.send(JSON.stringify({id,method,params}));});
    const evalPage=async expression=>{
      const msg=await send("Runtime.evaluate",{expression,returnByValue:true});
      assert.ok(!msg.error && !msg.result.exceptionDetails,JSON.stringify(msg));return msg.result.result.value;
    };
    await send("Page.navigate",{url:pathToFileURL(path.resolve(process.argv[2])).href});
    for(let i=0;i<100;i++){if(await evalPage("document.getElementById('rows')?.children.length===6"))break;await wait(100);}
    assert.equal(await evalPage("byId('current').textContent"),"002290.SZ");
    const mainCell="byId('rows').children[3].children[1].textContent";
    const [net,dd,loss]=process.argv.length===6?process.argv.slice(3):["+89.11%","8.60%","-14.50%"];
    assert.equal(await evalPage(mainCell),net);
    assert.equal(await evalPage("byId('metric').value='1';show();"+mainCell),dd);
    assert.equal(await evalPage("byId('metric').value='0';byId('code').value='688599';show();"+mainCell),loss);
    assert.equal(await evalPage("byId('metric').value='2';show();byId('rows').children[4].children[1].textContent"),"—");
    assert.equal(await evalPage("byId('code').value='999999';show();byId('rows').children.length"),0);
    await send("Emulation.setDeviceMetricsOverride",{width:375,height:700,deviceScaleFactor:1,mobile:true});
    assert.ok(await evalPage("byId('code').value='002290';show();document.documentElement.scrollWidth<=innerWidth"));
    console.log("Verified ticker search, net return, drawdown, partial-year annualization, empty results and mobile width.");
  } finally {
    if(ws)ws.close();child.kill();
    await new Promise(resolve=>child.exitCode!==null?resolve():child.once("exit",resolve));
    assert.equal(path.dirname(path.resolve(profile)),path.resolve(tmpdir()));
    assert.ok(path.basename(profile).startsWith("pocket-stock-review-"));
    try {rmSync(profile,{recursive:true,force:true,maxRetries:3});} catch { /* Edge may still be releasing cache files. */ }
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
