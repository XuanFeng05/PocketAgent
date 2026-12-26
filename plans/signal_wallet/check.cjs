"use strict";
const {test}=require("node:test");
const assert=require("node:assert/strict");
const {simulate,unfilled,lots}=require("./replay.cjs");
const {sizeSignal}=require("../../app_layer/frontend/signal_sizing.js");
function replay(series, opt={}) {
    const dates=series.map((_,t)=>"2025-04-"+String(10+t).padStart(2,"0"));
    const bars=series.flatMap(([signal,open=10,close=10,gap=0,f=1])=>
        [open,close,f,.5,1,signal,gap]);
    const feed={symbols:["000001.SZ"], dates, bars, width:7,
        buys:series.map(([sig])=>sig===1?[0]:[])};
    return simulate(feed, dates[0], dates.at(-1),opt,-1,true);
}
test("close signal, next open, partial sale and exit make one complete episode",()=>{
    const r=replay([[1],[3],[4],[2,10.2]]);
    const s=sizeSignal({signal:"buy",equity:100000,price:10,atr:.5,multiple:2,risk:.5,cap:20});
    assert.deepEqual(r.fills.map(x=>x.qty),[s.target,200,200]);
    assert.equal(r.trades.length,1);
    assert.ok(Math.abs(r.trades[0].pnl-25)<1e-7);
    assert.equal(r.summary.nav,100025);
    assert.equal(r.summary.wins,1);
});
test("raised protection is close-only, next sell may be locked and gapped",()=>{
    const r=replay([[1],[2,10,11],[2,10.1,9.9],[2,8.91,9,-.1],[2,8.9,9]]);
    const last=r.fills.at(-1);
    assert.equal(last.why,"guard");
    assert.equal(last.date,"2025-04-14");
    assert.equal(last.signal_date,"2025-04-12");
    assert.equal(r.summary.locks,1);
    assert.equal(r.summary.nav,99550);
});
test("one lot cannot be split by a half trim",()=>{
    const r=replay([[1,30,30],[3,30,30],[2,30,30]]);
    assert.equal(r.summary.open,1);
    const one=replay([[1,110,110],[3,110,110],[2,110,110]]);
    assert.equal(one.fills[0].qty,100);
    assert.equal(one.summary.open,0);
    assert.equal(one.summary.closed,1);
});
test("split equivalent leaves value and prior stop invariant",()=>{
    const r=replay([[1],[2],[4,5,5,0,.5],[2,5,5,0,.5]]);
    assert.equal(r.fills.at(-1).why,"exit");
    assert.equal(r.fills.at(-1).qty,800);
    assert.equal(r.summary.nav,99990);
});
test("unfilled buys expire and open episodes have no win-rate denominator",()=>{
    assert.equal(replay([[1],[0,0,0],[2]]).summary.entries,0);
    assert.equal(replay([[1],[2,11,11,.1],[2]]).summary.entries,0);
    const r=replay([[1],[2,10,11]]);
    assert.equal(r.summary.win,null);
    assert.equal(r.summary.open,1);
    assert.equal(r.summary.nav,100395);
});
test("opening bands and share increments",()=>{
    assert.equal(lots(287,200),287);
    assert.equal(lots(287,100),200);
    assert.equal(unfilled("300001.SZ","2020-08-21",.1,11,1,false),true);
    assert.equal(unfilled("300001.SZ","2020-08-24",.1,11,1,false),false);
});
