"use strict";
// Offline replay. The UI remains the single source for target position sizes.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {sizeSignal} = require("../../app_layer/frontend/signal_sizing.js");
const out = path.resolve(__dirname, "../../runtime_layer/reports/signal_wallet_20261127");
const initial = 100000;
const names = ["none","buy","hold","trim","exit"];
const fee = amount => amount > 0 ? Math.max(5, amount*.001) : 0;
const lot = symbol => /^68[89]/.test(symbol) ? 200 : 100;
function lots(n, minimum) {
    const step = minimum === 200 ? 1 : 100;
    return n < minimum-1e-7 ? 0 : step*Math.floor((n+1e-7)/step);
}
function unfilled(symbol, date, gap, open, side, conservative) {
    // Pre-open approximation only. No filtering by later high/low or volume rank.
    const band = conservative ? .05 : (lot(symbol)===200 ||
        (symbol[0]==="3" && date>="2020-08-24")) ? .20 : .10;
    const limit = Math.round(100*open/(1+gap)*(1+side*band)+1e-7)/100;
    return side*(open-limit)>=-1e-7;
}
function hash(i,t,seed) {
    let h = Math.imul(i+1,0x9e3779b1)^Math.imul(t+1,0x85ebca6b)^Math.imul(seed,0x27d4eb2d);
    h = Math.imul(h ^ h>>>16,0x7feb352d);
    h = Math.imul(h ^ h>>>15,0x846ca68b);
    return (h ^ h>>>16)>>>0;
}
function readFeed() {
    const meta = JSON.parse(fs.readFileSync(path.join(out,"bars.json"),"utf-8"));
    assert.equal(meta.width,7);
    const buf = fs.readFileSync(path.join(out,"bars.bin"));
    const bars = new Float64Array(buf.buffer,buf.byteOffset,buf.byteLength/8);
    const {symbols,dates,width} = meta;
    assert.equal(bars.length,dates.length*symbols.length*width);
    const buys = dates.map(()=>[]);
    for (let i=0; i<symbols.length; i++) {
        for(let t=0, k=i*dates.length*width; t<dates.length; t++, k+=width)
            if (bars[k+5]===1) buys[t].push(i);
    }
    return {bars, symbols, dates, width, buys};
}
function simulate(feed, start, end, opt={}, single=-1, details=false) {
    const {bars:b, symbols, dates, width, buys} = feed;
    const lo = dates.findIndex(d=>d>=start), hi = dates.findLastIndex(d=>d<=end);
    assert(lo>=0 && hi>lo);
    const offset = (i,t) => (i*dates.length+t)*width;
    const openPositions = new Map(), daily=[], trades=[], fills=[];
    let cash=initial, nav=initial, peak=initial, dd=0, top=lo, dd0=lo, dd1=lo;
    let deals=0,wins=0,flat=0,gains=0,losses=0,fees=0,entries=0,amount=0;
    let buysFilled=0,sellsFilled=0, locks=0,writtenOff=0, first=-1;
    let invest=0,maxHeld=0,heldDays=0;
    let orders=[], totalClosed=0, buysSeen=0;
    const charge = x => opt.free ? 0 : fee(x) + (opt.slip||0)*x;
    function fill(p,t,direction,qty,value,why,stamped) {
        const cost = charge(value);
        const flow = direction*value-cost; // positive direction = sale
        p.flow += flow;
        cash += flow;
        fees += cost;
        amount += value;
        if (direction===1) sellsFilled++;
        else {buysFilled++;p.paid+=value+cost;}
        assert(cash>=-1e-5 && Number.isFinite(cash));
        if(details) fills.push({signal_date:dates[stamped],date:dates[t],symbol:symbols[p.i],
            side:direction===1?"sell":"buy",qty,value,cost,why,cash});
    }
    function close(p,t,why) {
        deals++;
        totalClosed+=p.flow;
        if (p.flow>1e-6) {wins++;gains+=p.flow;}
        else if(p.flow< -1e-6) losses-=p.flow;
        else flat++;
        openPositions.delete(p.i);
        if(details) trades.push({symbol:symbols[p.i],entry:dates[p.start],end:dates[t],
            bars:t-p.start,paid:p.paid,pnl:p.flow,reason:why});
    }
    for(let t=lo; t<=hi; t++) {
        const deferred=[];
        for (const o of orders) {
            const i=o.i, k=offset(i,t), code=symbols[i], min=lot(code);
            const open=b[k], f=b[k+2], side=o.sell ? -1 : 1;
            let p=openPositions.get(i);
            if (!open || unfilled(code,dates[t],b[k+6],open,side,opt.tight)) {
                if(open) locks++;
                if (o.sell && p) deferred.push(o);
                continue; // unfilled buys expire
            }
            if(o.sell) {
                assert(p && p.start<t);
                const remaining = p.units/f;
                const n=o.all ? remaining : Math.min(remaining,lots(o.units/f,min));
                if (n>0) {
                    fill(p,t,1,n,open*n,o.why,o.t);
                    p.units -= n*f;
                    if (p.units/f<1e-6) close(p,t,o.why);
                }
            } else {
                let n=lots(Math.min(o.units/f,cash/open),min);
                while(n>0 && n*open+charge(n*open)>cash+1e-7)
                    n=lots(n-(min===200?1:100),min);
                if (!n) continue;
                if (!p) {
                    p={i,start:t,units:0,flow:0,paid:0,guard:o.guard};
                    openPositions.set(i,p);
                    entries++;
                }
                p.units+=n*f;
                fill(p,t,-1,n,n*open,p.start===t?"entry":"add",o.t);
            }
        }
        orders=[];
        let value=0;
        for (const p of openPositions.values()) {
            const k=offset(p.i,t);
            if(b[k+1]>0) {
                p.mark=b[k+1]/b[k+2];
                p.last=t;
            } else if (b[k+5]===-1 || ((opt.earlyLoss || t===hi) && t-p.last>=60)) {
                writtenOff++;
                close(p,t,b[k+5]===-1?"quarantine":"missing60");
                continue;
            }
            value+=p.mark*p.units;
        }
        nav=cash+value;
        assert(Number.isFinite(nav) && nav>=-1e-6);
        if(nav>=peak) {peak=nav;top=t;}
        if(1-nav/peak>dd) {dd=1-nav/peak;dd0=top;dd1=t;}
        const weight=nav>0 ? value/nav : 0;
        invest+=weight;
        maxHeld=Math.max(maxHeld,openPositions.size);
        if(openPositions.size)heldDays++;
        if(details) daily.push({date:dates[t],nav,cash,exposure:weight,held:openPositions.size,
            drawdown:1-nav/peak,closed:deals,wins,fees});
        if(single>=0 && first<0 && b[offset(single,t)+5]>0) first=t;
        if (t===hi || nav<.01) continue;
        // Pending sells survive a suspended or limit-locked opening. Never queue
        // a second order for a symbol with a pending sell.
        const waiting=new Set();
        for (const o of deferred) if(openPositions.has(o.i)) {
            orders.push(o);
            waiting.add(o.i);
        }
        const additions=[];
        let available=Math.max(0,cash);
        function plan(i,p) {
            const k=offset(i,t), action=b[k+5];
            const price=b[k+1],f=b[k+2],atr=b[k+3];
            if(action<=0 || !price || !(atr>0))return;
            const held=p ? Math.floor(p.units/f+1e-7) : 0;
            const guard=p && !opt.blank ? Math.round(p.guard*f*1e8)/1e8 : null;
            const balance=Math.max(0,Math.min(available,nav-held*price));
            if (!(balance>=0 && held*price<=nav+1e-6))
                throw Error("invalid mark "+symbols[i]+" "+dates[t]);
            const override=(action===3 && opt.noTrim) || (action===1 && p && opt.noAdd);
            const z=sizeSignal({equity:nav,cash:balance,signal:override?"hold":names[action],risk:.5,cap:20,
                price,atr,multiple:2,lot:lot(symbols[i]),held,guard});
            if (z.error) {
                if (price<=2*atr+.01) return;
                throw Error(symbols[i]+" "+dates[t]+" "+z.error);
            }
            if(p && z.stop) p.guard=z.stop/f;
            if(z.change<0) {
                const why=z.breached?"guard":action===4?"exit":action===3&&!opt.noTrim?"trim":"limit";
                orders.push({i,t,sell:true,all:z.target===0,units:-z.change*f,why});
            } else if(z.change>0) {
                const reserve=z.change*price;
                available-=reserve+fee(reserve);
                additions.push({i,t,sell:false,units:z.change*f,guard:z.stop/f});
            }
        }
        // Plan reductions first; proceeds are not reserved for new purchases.
        // Existing buys are prioritized, then fresh buys by known close data.
        for (const p of openPositions.values())
            if(!waiting.has(p.i) && b[offset(p.i,t)+5]!==1) plan(p.i,p);
        let fresh;
        if(single===-1) fresh=buys[t];
        else fresh=b[offset(single,t)+5]===1 ? [single] : [];
        buysSeen+=fresh.length;
        if(available>0 && fresh.length) {
            const candidates=fresh.map(i=>({
                i,held:openPositions.has(i),
                score:opt.seed ? hash(i,t,opt.seed) : b[offset(i,t)+4]*(opt.reverse?-1:1)
            }));
            candidates.sort((a,b)=>b.held-a.held || b.score-a.score || a.i-b.i);
            for (const item of candidates) {
                const i=item.i;
                if (waiting.has(i)) continue;
                if (available<5 && !item.held) break;
                plan(i,openPositions.get(i));
            }
        } else {
            for (const p of openPositions.values())
                if(!waiting.has(p.i) && b[offset(p.i,t)+5]===1) plan(p.i,p);
        }
        orders.push(...additions);
    }
    let unrealized=0;
    for(const p of openPositions.values())unrealized+=p.flow+p.mark*p.units;
    assert(Math.abs(nav-initial-totalClosed-unrealized)<1e-4);
    assert.equal(entries,deals+openPositions.size);
    const years=(Date.parse(end)-Date.parse(start)+86400000)/(365.2425*86400000);
    const summary={symbol:single<0?"account":symbols[single],start,end,days:hi-lo+1,
        first:first<0?"":dates[first],nav,total:nav/initial-1,cagr:(nav/initial)**(1/years)-1,
        dd,peak:dates[dd0],trough:dates[dd1],entries,closed:deals,wins,flat,
        win:deals?wins/deals:null,gains,losses,unrealized,fees,amount,buysFilled,sellsFilled,
        open:openPositions.size,exposure:invest/(hi-lo+1),heldDays,maxHeld,locks,writtenOff,buysSeen};
    return {summary,daily,trades,fills};
}

function csv(file,rows) {
    if(!rows.length)return;
    const cols=Object.keys(rows[0]);
    fs.writeFileSync(path.join(out,file+".csv"),
        [cols.join(","),...rows.map(r=>cols.map(k=>r[k]??"").join(","))].join("\n")+"\n");
}
const periods = [
    ["full","2011-01-04","2026-11-27"],
    ["comparison","2022-01-01","2025-12-31"],
    ["recent","2022-11-28","2026-11-27"],
    ["ytd","2026-01-01","2026-11-27"],
];
function main() {
    const feed=readFeed();
    if(process.argv.includes("--single")) {
        for(const [period,start,end] of periods.slice(0,3)) {
            const results=feed.symbols.map((_,i)=>simulate(feed,start,end,{},i).summary);
            csv(period+"_stocks",results);
            console.log(period,results.filter(r=>r.first).length,results.reduce((v,r)=>v+r.closed,0));
        }
        return;
    }
    const accounts=[];
    const tests = [
        ["base",{}],["blank",{blank:true}],["reverse",{reverse:true}],
        ["free",{free:true}],["slip",{slip:.001}],["earlyLoss",{earlyLoss:true}],
        ["tight",{tight:true}],["noTrim",{noTrim:true}],["noAdd",{noAdd:true}],
        ["noTrimAdd",{noTrim:true,noAdd:true}],
        ...Array.from({length:20},(_,j)=>["seed"+(j+1),{seed:j+1}]),
    ];
    for(const [period,start,end] of periods) {
        for(const [variant,opt] of tests) {
            const details=variant==="base";
            const r=simulate(feed,start,end,opt,-1,details);
            accounts.push({period,variant,...r.summary});
            if(details) {
                console.log(period,r.summary);
                for(const key of ["daily","trades","fills"])csv(period+"_"+key,r[key]);
            }
        }
        csv("accounts",accounts);
    }
}
if(require.main===module) main();
module.exports={simulate,unfilled,lots,fee};
