"""Event study of the unaltered dashboard buy state; no exit rule and no sizing."""
from pathlib import Path
from triggers import np, pd, inputs, FEE, OUT

HORIZONS = (5,10,20,60)
PERIODS = {"full":("2011-01-04","2026-11-27"),
           "recent":("2022-11-28","2026-11-27"),
           "comparison":("2022-01-01","2025-12-31")}
COST = (1-FEE)/(1+FEE)


def executable(raw,dates,names,n):
    """Same opening limit approximation as signal_wallet/replay.cjs."""
    op, gap = raw[:,1:n+1,0], raw[:,1:n+1,6]
    star = np.array([s.startswith(("688","689")) for s in names])
    chinext = np.array([s.startswith("3") for s in names])
    wide = star[:,None] | (chinext[:,None] & (dates[1:n+1] >= "2020-08-24"))
    ceiling = np.floor(op/(1+gap)*np.where(wide,120,110)+.5+1e-7)/100
    return (op>0)&(op<ceiling-1e-7)


def window_counts(x, h, n):
    # Rows after the signal through the day at offset h, inclusive.
    cum = np.cumsum(x[:,:n+h],axis=1,dtype=np.int32)
    return cum[:,h:h+n]-cum[:,:n]


def spaced(mask, start, h, earliest):
    # Prevent another observation on the same stock until the preceding mark.
    # Select in date order before inspecting end prices.
    ids, t = np.nonzero(mask)
    keep = np.zeros_like(mask)
    for i,j in zip(ids.tolist(),t.tolist()):
        if start+j>=earliest[i]:
            keep[i,j] = True
            earliest[i]=start+j+h
    return keep


def chance(pool,values,ix,axis):
    """Exact expectation when sampling with replacement from each matched set."""
    counts = pool.sum(axis=axis)
    index = ix[1-axis]
    assert (counts[index]>0).all()
    val = np.sum(values,axis=axis,where=pool)
    win = ((values>0)&pool).sum(axis=axis)
    gross_win = ((values>COST-1)&pool).sum(axis=axis)
    return counts[index],val[index]/counts[index],win[index]/counts[index],gross_win[index]/counts[index]


def add_random(frame, label, pool, net, ix, axis):
    for suffix, values in zip(("n","ret","win","gross_win"),chance(pool,net,ix,axis)):
        frame[label+"_"+suffix] = values


def year_events(names,dates,bars,types,first,limit,start,stop,h,earliest):
    # [start, stop) are signal dates in this calendar year with a matured horizon.
    n=stop-start
    raw=bars[:,start:stop+h]
    tag=types[:,start:stop+h]
    assert start>=first and stop+h<=limit and n>0
    label=raw[:,:n,5]
    signals=label==1
    opens=executable(raw,dates[start:stop+h],names,n)
    feasible=(label>0)&opens
    close=raw[:,h:,1]
    valid=(close>0)&(window_counts(raw[:,:,5]<0,h,n)==0)
    use=feasible&valid
    take=signals&use
    ix=np.nonzero(take)
    i,j=ix
    assert len(i)>0
    # raw / (raw-close / adjusted-close) gives quote in adjusted units.
    with np.errstate(invalid="ignore",divide="ignore"):
        net=(close/raw[:,h:,2])/(raw[:,1:n+1,0]/raw[:,1:n+1,2])*COST-1
    assert np.isfinite(net[use]).all() and (net[use]>-1).all()
    selected=spaced(signals&opens,start,h,earliest)
    ev=pd.DataFrame(dict(i=i.astype("i4"),t=(j+start).astype("i4"),net=net[ix],
                         kind=((tag[:,:n][ix]&6)>>1),spaced=selected[ix]))
    assert ev.kind.between(1,3).all()
    add_random(ev,"date",use,net,ix,0)
    add_random(ev,"stockyear",use,net,ix,1)
    add_random(ev,"trend",use&((tag[:,:n]&8)!=0),net,ix,0)
    # Robustness: on both legs require non-flat high/low and no missing day.
    # This is conditional on the subsequent path, hence a sensitivity test only.
    clean=use & ((tag[:,1:n+1]&1)!=0) & ((tag[:,h:]&1)!=0)
    clean &= window_counts(raw[:,:,1]==0,h,n)==0
    ev["clean"]=clean[ix]
    for label,axis in [("date",0),("stockyear",1)]:
        sub=ev.clean.to_numpy()
        for suffix,x in zip(("n","ret","win","gross_win"),chance(clean,net,(i[sub],j[sub]),axis)):
            if suffix in ("ret","win"):
                ev.loc[sub,"clean_"+label+"_"+suffix]=x
    ev["gap"] = raw[:,1:n+1,6][ix]
    ev["same_close"] = (close[ix]/raw[:,h:,2][ix])/(raw[:,:n,1][ix]/raw[:,:n,2][ix])*COST-1
    assert np.allclose(ev.same_close+1,(ev.net+1)*(ev.gap+1),rtol=.0002,atol=1e-6)
    pool=dict(signals=int(signals.sum()),blocked=int((signals&~opens).sum()),
              missing=int((signals&opens&~valid).sum()),usable=len(i),
              random_pool=int(use.sum()),random_wins=int(((net>0)&use).sum()),
              random_sum=float(net[use].sum()))
    assert pool["signals"]==pool["blocked"]+pool["missing"]+len(i)
    return ev, pool

def main():
    names,dates,bars=inputs()
    types=np.load(OUT/"triggers.npy",mmap_mode="r")
    assert types.shape==bars.shape[:2]
    (OUT/"parts").mkdir(exist_ok=True)
    pd.Series(names,name="symbol").to_csv(OUT/"symbols.csv",index_label="i")
    pd.Series(dates,name="date").to_csv(OUT/"calendar.csv",index_label="t")
    annual=[]
    for period,(a,b) in PERIODS.items():
        first,limit=dates.searchsorted(a),dates.searchsorted(b,side="right")
        earliest={h:np.full(len(names),first) for h in HORIZONS}
        for year in range(dates[first].year,dates[limit-1].year+1):
            start=max(first,dates.searchsorted(str(year)+"-01-01"))
            end=min(limit,dates.searchsorted(str(year+1)+"-01-01"))
            for h in HORIZONS:
                stop=min(end,limit-h)
                if stop<=start:
                    continue
                ev,pool=year_events(names,dates,bars,types,first,limit,start,stop,h,earliest[h])
                ev.to_parquet(OUT/"parts"/f"{period}_{h}_{year}.parquet",index=False)
                annual.append(dict(period=period,year=year,h=h,first=str(dates[start].date()),
                                   last=str(dates[stop-1].date()),**pool))
            print(period,year,flush=True)
    pd.DataFrame(annual).to_csv(OUT/"coverage.csv",index=False)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
