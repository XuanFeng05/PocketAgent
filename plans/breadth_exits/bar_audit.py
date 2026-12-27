"""Independent, single-instrument price-path replay; optionally replace one daily candle with 48 bars."""
import math
from tape import np,pd,OUT,COST
from rules import LOOKUP


def one(rule,b,k,low_first=True,subbars=None):
    """Returns (day, liquidation ratio, reason) without using vector simulator signals.

    Price orders only. Treat each bar as straight segments between open, extremes
    and close. Check gap before updating the high-water mark. Daily sell limits
    apply to all segments; no sell is permitted during the entry session.
    """
    if not b["active"][k]:return 0,1.,1
    atr=b["signal_atr"][k]
    activation=1+rule.arm+rule.arm_atr*atr
    if rule.take or rule.take_atr:target=1+rule.take+atr*rule.take_atr
    elif rule.logic=="mean":target=b["original_mean"][k]
    else:target=None
    # Keep the entry-day peak even when the very next day has no quote.
    high=max(1.,b["h"][0,k])
    pending=0
    for t in range(1,b["o"].shape[0]):
        if b["blocked"][t,k]:return len(b["o"]),0.,0
        if not b["quoted"][t,k]:continue
        opening=b["o"][t,k]
        floor=b["limit"][t,k]
        tick=b["tick"][t,k]
        if pending:
            if opening>floor+1e-9:return t+1,opening,pending
            continue
        day_high=max(high,b["h"][t-1,k])
        high=day_high
        cap=math.ceil(target/tick-1e-7)*tick if target is not None else float("inf")
        if subbars and t in subbars:candles=subbars[t]
        else:candles=[(opening,b["h"][t,k],b["l"][t,k],b["c"][t,k])]
        def protective_bound():
            bound=0.;reason=3
            if rule.stop:bound=1-rule.stop
            if rule.stop_atr:bound=1-rule.stop_atr*atr
            if rule.trail or rule.trail_atr or rule.breakeven:
                seen=day_high if rule.previous else high
                if seen>=activation:
                    alternative=1/COST if rule.breakeven else seen*(1-rule.trail)-rule.trail_atr*atr
                    if alternative>bound:
                        bound=alternative;reason=5 if rule.breakeven else 4
            return math.floor(max(bound,0.)/tick+1e-7)*tick,reason
        for o,h,l,c in candles:
            if pending:break
            end1,end2=(l,h) if low_first else (h,l)
            for step,price in enumerate((o,end1,end2,c)):
                stop,trigger=protective_bound()
                if price<=stop+1.e-10:
                    fill=price if step==0 else stop
                    if fill<=floor+1e-9:
                        pending=trigger
                        break
                    return t+1,fill,trigger
                if price>=cap-1e-10:
                    return t+1,(price if step==0 else cap),(20 if rule.logic=="mean" else 2)
                high=max(high,price)
        high=max(high,b["h"][t,k])
    return len(b["o"]),b["valuation"][-1,k],0


def audit():
    from evaluate import Ledger
    s=Ledger()
    keys=["tp10","tp20","sl5","sl10","box10_15","box15_10","box20_10","tpA6",
        "tr10_8","prior10_8","tr20_3","userATR","atr1_25","atrdual2_100","be10","fixedmean","trailstop10_8"]
    rows=[]
    for key in keys:
        rule=LOOKUP[key]
        for low in [True,False]:
            order="low_first" if low else "high_first"
            _,z=s.run(rule,order)
            all_res=np.array([one(rule,s.t,k,low) for k in range(len(s.e))])
            d,q,why=all_res.T
            mask=(d!=z.day)|(why!=z.reason)|(s.active&(np.abs(q-z.price)>1.e-7))
            if mask.any():
                ids=np.flatnonzero(mask)[:6]
                print(key,order,int(mask.sum()),ids,all_res[ids],z.day[ids],z.price[ids],z.reason[ids])
                raise ValueError("independent path mismatch")
            rows.append(dict(rule=key,order=order,observations=len(d),
                        max_error=np.max(np.abs(q[s.active]-z.price[s.active]))))
        print(key,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"path_audit.csv",index=False)


if __name__=="__main__":audit()
