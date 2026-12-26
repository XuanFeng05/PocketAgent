"""Generate the offline event ledger and the retrospective symbol lookup. Never fetch a quote."""
import base64,json
from archive import np,pd,OUT,Market,library,COST,HORIZONS,bit
from market import market,signals,anchors
from engine import dates,screen,shock,tradable,executable
from dense import picks
from risk import horizon,drawdown
from session_limits import guard


def calendar(m,f,period):
    l,r=dates(m,period)
    eligible=signals(f,"dual")
    next_day=l
    for t in range(l,r):
        if eligible[t] and t>=next_day:
            next_day=t+20
            if t+20<r or period=="full":yield t


def reason(a,mask):
    # Priority is first failure. 0 is inside, 1-6 are a single readable reason.
    return np.select([a["valid"]==0,~bit(a,22),a["px"]<2,a["amt"]<3e7,shock(a),~mask],
                     [1,2,3,4,5,6],default=0).astype("u1")


def build():
    m=Market()
    f=market(m)
    names=[str(library().names.get(s,"")) for s in m.names]
    events=[]
    stocks=[]
    risk=pd.read_csv(OUT/"risk_events.csv")
    for period in ["old","full"]:
        lo,hi=dates(m,period)
        for t in calendar(m,f,period):
            guard()
            a=m.bar[t]
            z=picks(m,t)
            choice=z["discount_q"]
            status=reason(a,choice)
            assert ((status==0)==choice).all()
            ids=np.flatnonzero(choice)
            ids=ids[np.argsort(a["d"][ids],kind="stable")]
            ready=t+20<hi
            trade=t+1<hi
            if trade:can=executable(m,t+1)
            rows=[]
            if ready:
                curve,active,valid=horizon(m,t,20)
                v=valid&choice
                k=valid&(a["valid"]>0)
                ret=curve[-1,v].mean()
                win=(curve[-1,v]>0).mean()
                ref=curve[-1,k].mean()
                kept=curve[:,choice].mean(1)
                matched=risk[(risk.period==period)&(risk.t==t)&(risk.gate=="dual")&
                             (risk.group=="discount_q")&(risk.h==20)].iloc[0]
                assert abs(ret-matched.ret)<1e-9 and abs(kept[-1]-matched.carry)<1e-9
            for rank,i in enumerate(ids,1):
                e=a[i]
                st="unfilled" if trade and not can[i] else "pending" if not ready else "priced" if valid[i] else "unpriced"
                observation=float(curve[-1,i]) if st=="priced" else None
                dd=float(drawdown(1+curve[:,i])) if ready and active[i] else None
                info=dict(period=period,date=m.days[t],symbol=m.names[i],name=names[i],rank=rank,
                    parent=int(z["normal"].sum()),close=e["px"],ema26=e["px"]/(1+float(e["d"])),
                    d=e["d"],atr14=e["atr"]*e["px"],z=e["z"],v20=e["vol"],turnover=e["amt"],
                    status=st,entry=m.days[t+1] if trade else "",initial=m.bar[t+1,i]["op"] if trade and can[i] else None,
                    mark=m.days[t+20] if ready else "",ret=observation,dd=dd)
                stocks.append(info)
                def clean(x):
                    return round(float(x),6) if x is not None and np.isfinite(x) else None
                rows.append([int(i),rank,st]+[clean(info[x]) for x in ["close","ema26","d","z","v20","turnover","initial","ret","dd"]])
            events.append(dict(period=period,t=t,date=m.days[t],entry=m.days[t+1] if trade else "",
                 end=m.days[t+20] if ready else "",ready=ready,b=round(f.b.iat[t],7),a=round(f.a.iat[t],7),
                 n=int(f.n.iat[t]),pool=int(z["normal"].sum()),size=len(ids),
                 ret=round(float(ret),7) if ready else None,win=round(float(win),7) if ready else None,
                 benchmark=round(float(ref),7) if ready else None,
                 dd=round(float(drawdown(1+kept)),7) if ready else None,
                 path=kept.round(6).tolist() if ready else [],
                 market_path=curve[:,a["valid"]>0].mean(axis=1).round(6).tolist() if ready else [],
                 test=base64.b64encode(status.tobytes()).decode("ascii"),rows=rows))
    d=pd.DataFrame(stocks)
    d.to_csv(OUT/"members.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    print(d.groupby(["period","status"]).size())
    print("latest",events[-1]["date"],events[-1]["size"],events[-1]["ready"])
    out=dict(symbols=m.names.tolist(),names=names,events=events)
    (OUT/"lookup.json").write_text(json.dumps(out,ensure_ascii=False,separators=(",",":"),allow_nan=False),
                                   encoding="utf8")


if __name__=="__main__":build()
