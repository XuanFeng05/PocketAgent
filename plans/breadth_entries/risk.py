"""Stress forward observations through actual close paths; no sell signals or sizing."""
from archive import np,pd,OUT,HORIZONS,bit,COST
from engine import Study,dates,executable,shock,tradable
from dense import picks,best
from market import anchors
from overview import GATES
from session_limits import guard


def drawdown(v,axis=0):
    peak=np.maximum(1,np.maximum.accumulate(v,axis=axis))
    return (1-v/peak).max(axis=axis)


def horizon(m,t,h,delay=0,close_in=False,strict=False):
    a=m.bar[t+delay+1]
    active=executable(m,t+delay+1,strict)
    if close_in:
        x=a["c"]
        active=(x>0)&(a["move"]<.048)
    else:
        x=a["o"]
    # No decision uses any of the information below.
    w=m.bar[t+delay+1:t+delay+h+1]
    close=w["c"].copy()
    blocked=np.maximum.accumulate(w["blocked"],axis=0)>0
    available=(close[-1]>0)&active&~blocked[-1]
    last=x
    for i in range(h):
        last=np.where(close[i]>0,close[i],last)
        close[i]=last
    curve=close*COST/np.where(x>0,x,1.)-1
    curve[blocked]=-1.
    curve[:,~active]=0.
    return curve,active,available


def aligned(s,t,h):
    """Return a risk and a chronology trace for the entire market and frozen screens."""
    m=s.m
    a=m.bar[t]
    masks=picks(m,t)
    view={k:masks[k] for k in ["market","dip","base","normal","discount_q","discount_bottom",
                                "discount_20","strength_20","depth_q","rsi_q","three","dr","highshock"]}
    view["deep_all"]=best(-a["d"],masks["dip"],int(np.ceil(masks["dip"].sum()*.2)))
    liquid=masks["tradable"]&masks["dip"]
    view["deep_unfiltered"]=best(-a["d"],liquid,int(np.ceil(liquid.sum()*.2)))
    curve,active,valid=horizon(m,t,h)
    delayed,_,_=horizon(m,t,h,delay=1) if t+h+1<m.end else (None,None,None)
    close_in,_,_=horizon(m,t,h,close_in=True)
    strict=executable(m,t+1,True)
    down=np.where(m.star|(m.gem&(m.days[t+h]>="2020-08-24")),.20,.10)
    endpoint=m.bar[t+h]
    locked=(endpoint["move"]<=-down+.001)&(endpoint["c"]>0)
    halted=(m.bar[t+1:t+h+1]["c"]<=0).any(0)
    stressed=np.where(valid,curve[-1],np.where(active,-1.,0.))
    conservative=np.where(strict&~locked,curve[-1],0.)
    # Equivalent liquidation mark at 30 bps per leg. Unfilled orders remain cash.
    costly=np.where(active,(1+curve[-1])*(.997/1.003)/COST-1,0.)
    dayopen=m.bar[t+1]["gap"]
    tight_gap=np.where(abs(dayopen)<.03,curve[-1],0.)
    stress_gap=np.where(dayopen<.02,curve[-1],0.)
    liqval=np.where(active,(1+curve[-1])*(.995/1.005)/COST-1,0.)
    q=s.mark(t,h)
    assert np.array_equal(q.ok,valid&(a["valid"]>0))
    assert np.allclose(q.carry[a["valid"]>0],curve[-1,a["valid"]>0])
    rows=[];daily=[]
    for group,z in view.items():
        if not z.any():continue
        nav=1+curve[:,z].mean(1)
        own=curve[:,valid&z]
        terminal=own[-1]
        if not len(terminal):continue
        unit=1+own
        mdd=drawdown(unit)
        mae=np.minimum(0,own.min(0))
        clean=valid&z&~halted
        rows.append(dict(t=t,date=m.days[t],entry=m.days[t+1],end=m.days[t+h],h=h,group=group,
            n=int(z.sum()),filled=int((z&active).sum()),marked=len(terminal),
            ret=terminal.mean(),wins=(terminal>0).mean(),median=np.median(terminal),
            bottom=np.quantile(terminal,.10),ploss=(terminal<-.1).mean(),
            worst=terminal.min(),best=terminal.max(),
            carry=nav[-1]-1,mae=min(0,nav.min()-1),dd=drawdown(nav),bottom_day=m.days[t+1+int(nav.argmin())],
            missed_while_held=(mae<-.10).mean(),draw10=(mdd>.10).mean(),
            draw15=(mdd>.15).mean(),draw20=(mdd>.20).mean(),avg_maxdd=mdd.mean(),
            writeoff=stressed[z].mean(),costly=costly[z].mean(),fee50=liqval[z].mean(),
            nextclose=close_in[-1,z].mean(),late=delayed[-1,z].mean() if delayed is not None else np.nan,
            strict=conservative[z].mean(),gap3=tight_gap[z].mean(),avoid2=stress_gap[z].mean(),
            close_locked=int((valid&locked&z).sum()),clean=int(clean.sum()),
            clean_ret=curve[-1,clean].mean() if clean.any() else np.nan))
        if group in ("market","normal","discount_q","discount_20","strength_20"):
            daily.extend(dict(t=t,date=m.days[t],h=h,group=group,age=u+1,asof=m.days[t+1+u],ret=x-1)
                         for u,x in enumerate(nav))
    return rows,daily


def run():
    s=Study()
    logs=[];curves=[]
    for period in ["full","recent","old"]:
        for h in HORIZONS:
            for gate in (["dual","b20","atr","b30","rsi"] if h==20 else ["dual"]):
                for t in anchors(s.f,*dates(s.m,period),h,0,*GATES[gate]):
                    guard()
                    rows,daily=aligned(s,t,h)
                    logs.extend(dict(period=period,gate=gate,**x) for x in rows)
                    if gate in ["dual","b20"]:
                        curves.extend(dict(period=period,gate=gate,**x) for x in daily)
            print(period,h,flush=True)
    df=pd.DataFrame(logs)
    df.to_csv(OUT/"risk_events.csv",index=False,float_format="%.12g")
    pd.DataFrame(curves).to_parquet(OUT/"paths.parquet",index=False)
    key=["period","gate","h","group"]
    g=df.groupby(key)
    a=g.mean(numeric_only=True)
    a["events"]=g.size()
    a["sum_n"]=g.n.sum()
    a["sum_marked"]=g.marked.sum()
    a["sum_filled"]=g.filled.sum()
    a["max_dd"]=g.dd.max()
    a["breach15"]=g.dd.apply(lambda d:(d>.15).mean())
    a["min_carry"]=g.carry.min()
    a["min_path"]=g.mae.min()
    a["median_carry"]=g.carry.median()
    a["overall_hit"]=g.carry.apply(lambda c:(c>0).mean())
    a.reset_index().to_csv(OUT/"risk.csv",index=False,float_format="%.12g")


if __name__=="__main__":run()
