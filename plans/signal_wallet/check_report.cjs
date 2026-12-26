"use strict";
const { chromium }=require("playwright");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
const folder=path.resolve(__dirname,"../../runtime_layer/reports/signal_wallet_20261127");
(async()=>{
    const browser=await chromium.launch({headless:true,
        executablePath:process.env.EDGE_BIN || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
        args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
    try{
        const page=await browser.newPage({viewport:{width:1250,height:1000},offline:true});
        const errors=[];
        page.on("pageerror",err=>errors.push(err.message));
        page.on("request",req=>{if(!req.url().startsWith("file:"))errors.push(req.url());});
        await page.goto(pathToFileURL(path.join(folder,"index.html")).href);
        assert.deepEqual(errors,[]);
        assert.match(await page.locator("#metrics").innerText(),/22.64%/);
        assert.equal(await page.locator("#variants tr").count(),11);
        await page.locator("#chart").hover();
        assert.match(await page.locator("#hint").innerText(),/2024/);
        await page.screenshot({path:path.join(folder,"preview.png")});
        for (const k of ["comparison","full","ytd","recent"]){
            await page.locator('[data-period="'+k+'"]').click();
            assert.equal(await page.locator("#stockPanel").isVisible(),k!=="ytd");
        }
        await page.locator("#symbol").fill("000001");
        assert.match(await page.locator("#stock").innerText(),/000001/);
        await page.locator("#symbol").fill("002230");
        assert.match(await page.locator("#stock").innerText(),/26.67%/);
        await page.setViewportSize({width:390,height:820});
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
        assert.deepEqual(errors,[]);
        console.log("Verified offline report, four windows, chart, symbol lookup and mobile width.");
    }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
