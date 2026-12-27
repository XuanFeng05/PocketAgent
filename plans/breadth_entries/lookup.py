"""Generate the offline event ledger and the retrospective symbol lookup. Never fetch a quote."""
import base64,json
from archive import np,pd,OUT,Market,library,COST,HORIZONS,bit
from market import market,anchors
from engine import dates,shock,executable
from dense import picks
from risk import horizon,drawdown
from session_limits import guard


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
        for h,t in ((h,t) for h in HORIZONS for t in anchors(f,lo,hi,h,0,"dual")):
            guard()
            a=m.bar[t]
            z=picks(m,t)
            choice=z["discount_q"]
            status=reason(a,choice)
            assert ((status==0)==choice).all()
            ids=np.flatnonzero(choice)
            ids=ids[np.argsort(a["d"][ids],kind="stable")]
            assert t+h<hi
            can=executable(m,t+1)
            rows=[]
            curve,active,valid=horizon(m,t,h)
            v=valid&choice
            ready=bool(v.any())
            k=valid&(a["valid"]>0)
            ref=curve[-1,k].mean()
            kept=curve[:,choice].mean(1) if choice.any() else np.zeros(h)
            if ready:
                ret=curve[-1,v].mean()
                win=(curve[-1,v]>0).mean()
                matched=risk[(risk.period==period)&(risk.t==t)&(risk.gate=="dual")&
                             (risk.group=="discount_q")&(risk.h==h)].iloc[0]
                assert abs(ret-matched.ret)<1e-9 and abs(kept[-1]-matched.carry)<1e-9
            for rank,i in enumerate(ids,1):
                e=a[i]
                st="unfilled" if not can[i] else "priced" if valid[i] else "unpriced"
                observation=float(curve[-1,i]) if st=="priced" else None
                dd=float(drawdown(1+curve[:,i])) if active[i] else None
                info=dict(period=period,h=h,date=m.days[t],symbol=m.names[i],name=names[i],rank=rank,
                    parent=int(z["normal"].sum()),close=e["px"],ema26=e["px"]/(1+float(e["d"])),
                    d=e["d"],atr14=e["atr"]*e["px"],z=e["z"],v20=e["vol"],turnover=e["amt"],
                    status=st,entry=m.days[t+1],initial=m.bar[t+1,i]["op"] if can[i] else None,
                    mark=m.days[t+h],ret=observation,dd=dd)
                stocks.append(info)
                def clean(x):
                    return round(float(x),6) if x is not None and np.isfinite(x) else None
                rows.append([int(i),rank,st]+[clean(info[x]) for x in ["close","ema26","d","z","v20","turnover","initial","ret","dd"]])
            events.append(dict(period=period,h=h,t=t,date=m.days[t],entry=m.days[t+1],
                 end=m.days[t+h],ready=ready,b=round(f.b.iat[t],7),a=round(f.a.iat[t],7),
                 n=int(f.n.iat[t]),pool=int(z["normal"].sum()),size=len(ids),
                 ret=round(float(ret),7) if ready else None,win=round(float(win),7) if ready else None,
                 benchmark=round(float(ref),7),
                 dd=round(float(drawdown(1+kept)),7),
                 path=kept.round(6).tolist(),
                 market_path=curve[:,a["valid"]>0].mean(axis=1).round(6).tolist(),
                 test=base64.b64encode(status.tobytes()).decode("ascii"),rows=rows))
    d=pd.DataFrame(stocks)
    d.to_csv(OUT/"members_all.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    d[d.h.eq(20)].drop(columns="h").to_csv(OUT/"members.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    print(d.groupby(["period","h","status"]).size())
    print("latest",events[-1]["date"],events[-1]["size"],events[-1]["ready"])
    out=dict(symbols=m.names.tolist(),names=names,events=events)
    (OUT/"lookup.json").write_text(json.dumps(out,ensure_ascii=False,separators=(",",":"),allow_nan=False),
                                   encoding="utf8")


if __name__=="__main__":build()
