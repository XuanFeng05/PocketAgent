/* A-share research calculator. Pure function, no storage, no account or network access. */
"use strict";
function sizeSignal(options) {
  const {signal, equity, risk, cap, atr, price, multiple, held=0, lot=100, sellable=null, cash=null, guard=null}=options;
  const fail=error=>({error});
  if(!["buy","hold","trim","exit"].includes(signal) || !(atr>0) || !(price>0)) return fail("指标历史不足，暂不测算。");
  if(![equity,price,atr,multiple,risk,cap,held].every(Number.isFinite) ||
    equity<=0||equity>1e10||risk<0||risk>100||cap<0||cap>100||multiple<0.1||multiple>20) return fail("请检查总权益、风险比例、仓位上限及 ATR 倍数。");
  if(!Number.isSafeInteger(held)||held<0||held*price>equity+1e-6) return fail("持有股数须为非负整数，持仓市值不能超过总权益。");
  if(sellable!==null && (!Number.isSafeInteger(sellable)||sellable<0||sellable>held)) return fail("可卖数量应为 0 至当前持股数之间的整数。");
  if(guard!==null&&(!Number.isFinite(guard)||guard<=0)) return fail("已有保护价应大于 0，或留空。");
  const maxCash=Math.max(0,equity-held*price);
  if(cash!==null&&(!Number.isFinite(cash)||cash<0||cash>maxCash+1e-5)) return fail("可用现金加持仓市值不能超过总权益。");
  const fee=v=>v<=0?0:Math.max(5,v*.001);
  const riskMoney=equity*risk/100;
  const stop=Math.max(Math.floor((price-multiple*atr)*100+1e-7)/100,guard||0);
  const breached=guard!==null&&guard>=price;
  const per=price-stop;
  const loss=n=>n*per+fee(n*price)+fee(n*stop);
  const star=lot===200;
  const units=star?1:100;
  const roundNew=n=>n<lot?0:Math.floor(n/units)*units;
  const roundSale=n=>n>=held?held:roundNew(n);
  const targetValue=equity*cap/100;
  let byRisk=0, byCap=Math.floor((targetValue+1e-7)/price);
  if(!breached&&stop>0&&per>0){
    let l=0,h=Math.min(Math.floor(riskMoney/per),Math.floor(equity/price));
    while(l<h){
      const mid=Math.ceil((l+h)/2);
      if(loss(mid)<=riskMoney+1e-7) l=mid;else h=mid-1;
    }
    byRisk=l;
  }
  let limit=Math.min(byRisk,byCap);
  const balance=cash??maxCash;
  let additional=roundNew(Math.min(Math.max(0,limit-held),Math.floor(balance/(price*1.001))));
  if(additional*price+fee(additional*price)>balance+1e-7)additional=roundNew(additional-units);
  let target=held,why="";
  if(breached||signal==="exit") {
    target=0;
    why=breached?"参考收盘已触及已有保护价。":"日线触发退出条件。";
  } else if(stop<=0){
    return fail("ATR 距离已达到参考价，无法生成有效保护价。");
  } else if(signal==="trim" || held>limit) {
    const max=signal==="trim"?Math.min(limit,Math.floor(held/2)):limit;
    const sell=held-max;
    const cut=sell>0?Math.min(held,Math.max(lot,Math.ceil(sell/units)*units)):0;
    target=held-cut;
    why=held===0?"空仓不新开。":signal==="trim"?"趋势转弱，持仓降至原来的一半以内。":"已有仓位超出当前风险或集中度上限。";
  } else if(signal==="buy"){
    target=held+additional;
    why=additional>0?"由风险预算、单股上限与可用现金共同限仓。":
      (limit<lot&&held===0?"预算或仓位上限不足最低买入量。":"可用额度不足以再买一个申报单位。");
  } else {
    why=held?"保持现有仓位，不主动加仓。":"尚无新开仓信号。";
  }
  const change=target-held;
  let executable=null;
  if(change<0 && sellable!==null){
    executable=roundSale(Math.min(-change,sellable));
  }
  const action=change>0?(held?"加仓":"买入"):change<0?(target?"减仓":"卖出"):(held?"持有":"空仓");
  return {price,stop:stop>0?stop:null,breached,riskMoney,byRisk,byCap,lot,limit:roundNew(limit),target,change,action,why,
    value:target*price,weight:target*price/equity*100,executable,
    used:target&&!breached?loss(target):0,heldWeight:held*price/equity*100};
}
if(typeof module!=="undefined")module.exports={sizeSignal};
