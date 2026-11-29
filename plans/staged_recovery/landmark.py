"""Compare fourth-open forward payoffs at a fixed, observable third close; balance event date and prior risk."""
import numpy as np
import pandas as pd
from study_stage import HERE,OUT,PRIOR,PREVIOUS,BASE,PERIODS
from old_data import load


def build():
    sy,dates,p=load(BASE/"lifetime")
    raw=np.memmap(PREVIOUS/"raw_lifetime.bin",dtype="<f8",mode="r",shape=(len(dates),len(sy)))
    tape=pd.read_csv(PRIOR/"failure_lifetime.txt",sep=" ")
    assert pd.DatetimeIndex(pd.to_datetime(tape.date)).equals(dates)
    idx=tape["index"].to_numpy()
    events=pd.read_csv(OUT/"episodes_lifetime.csv",parse_dates=["entry","exit"]);g=events.groupby("symbol")
    groups=[]
    for j,name in enumerate(sy):
        if name not in g.groups:continue
        e=g.get_group(name)
        en=dates.get_indexer(e.entry);ex=dates.get_indexer(e.exit)
        valid=p["volume"][j]>0;trades=np.flatnonzero(valid);k=trades.searchsorted(en)
        keep=k+2<len(trades);e=e[keep];en=en[keep];ex=ex[keep];k=k[keep]
        if not len(e):continue
        day=trades[k+2];fourth=day+1
        # At the third close the position must exist, and a market-break sell
        # already ordered there disqualifies both hypothetical buy groups.
        live=(day<ex)&(fourth<len(dates))
        floor=np.minimum(idx[en-1],idx[en-2])
        for pos in range(len(en)):
            if not live[pos]:continue
            past=trades[k[pos]:k[pos]+3]
            if np.min(idx[en[pos]:day[pos]+1])<floor[pos] or np.min(p["low"][j,past])<=.92*p["open"][j,en[pos]]:
                live[pos]=False
        e=e[live];en=en[live];ex=ex[live];k=k[live];day=day[live];fourth=fourth[live]
        if not len(e):continue
        c=p["close"][j];o=p["open"][j];h=p["high"][j];low=p["low"][j]
        advance=c[day]/o[en]-1;market=idx[day]/idx[en-1]-1
        # On a gap stop, the prior campaign exits before an add can fill.
        can=valid[fourth]&(o[fourth]>.92*o[en])&~((ex==fourth)&(e.open_exit.to_numpy()==1))
        flat=(abs(h[fourth]-low[fourth])<1e-9)&(o[fourth]>1.047*c[day])
        sigmas=[]
        for a,b in zip(k,day):
            v=np.diff(np.log(c[trades[max(0,a-21):a]]))
            sigmas.append(np.std(v,ddof=1) if len(v)>1 else np.nan)
        can&=~flat
        for back in range(3):
            ti=trades[k+back]
            can&=np.rint(100*raw[ti,j]*c[ti]/o[ti])>100
        price=o[en]*e.exit_price_relative.to_numpy()
        forward=np.zeros(len(e))
        forward[can]=price[can]*np.where(e.closed.to_numpy()[can]==1,.999,1.)/(o[fourth[can]]*1.001)-1.
        groups.append(pd.DataFrame(dict(symbol=name,entry=dates[en],decision=dates[day],gain=advance,market=market,
                       sigma=sigmas,positive=advance>=.03,above_market=advance>market, market_positive=market>0,
                       fill=can,closed=e.closed.to_numpy(),future=forward)))
    return pd.concat(groups,ignore_index=True)


def matched(d,closed_only=True):
    # Restrict to the exact same pilot-entry and decision dates, a rising market,
    # completed outcomes and similar pre-entry daily volatility.
    s=d[d.market_positive & (d.closed.eq(1) if closed_only else True)].copy()
    comparisons=[]
    for (entry,day),group in s.groupby(["entry","decision"]):
        if len(group)<25:continue
        bins=pd.qcut(group.sigma,3,labels=False,duplicates="drop")
        for bucket,z in group.groupby(bins,observed=True):
            win=z[z.positive];other=z[~z.positive]
            if min(len(win),len(other))<5:continue
            comparisons.append(dict(entry=entry,decision=day,bucket=int(bucket),confirmed=len(win),others=len(other),
                  confirmed_median=win.future.median(),other_median=other.future.median(),confirmed_mean=win.future.mean(),
                  other_mean=other.future.mean(),difference=win.future.median()-other.future.median()))
    return pd.DataFrame(comparisons)


def summary(m):
    rows=[]
    for tag,(a,b,y) in PERIODS.items():
        z=m[m.entry.between(pd.Timestamp(a),pd.Timestamp(b))];events=[]
        for dt,g in z.groupby("entry"):
            w=g.confirmed.to_numpy()
            events.append((dt,np.average(g.confirmed_median,weights=w),np.average(g.other_median,weights=w)))
        if not events:continue
        x=pd.DataFrame(events,columns=["entry","matched_yes","matched_no"]);x["delta"]=x.matched_yes-x.matched_no
        rows.append(dict(period=tag,market_events=len(x),bins=len(z),confirmed=int(z.confirmed.sum()),
                    matched_yes=x.matched_yes.mean(),matched_no=x.matched_no.mean(),difference=x.delta.mean(),
                    dates_favoring_confirm=int((x.delta>0).sum()),median_date_difference=x.delta.median()))
    return pd.DataFrame(rows)


def main():
    d=build();d.to_parquet(OUT/"third_close.parquet",index=False)
    m=matched(d);m.to_csv(HERE/"matched_groups.csv",index=False,encoding="utf-8-sig")
    result=summary(m);result.to_csv(HERE/"landmark_summary.csv",index=False,encoding="utf-8-sig")
    summary(matched(d,False)).to_csv(HERE/"landmark_with_open_marks.csv",index=False,encoding="utf-8-sig")
    print(result.round(4).to_string(index=False))


if __name__=="__main__":main()
