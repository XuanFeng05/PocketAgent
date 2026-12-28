"""Cross-sectional opportunities at the same opening and same pricing clock. Price-only diagnostics."""
from timing_data import *
from benchmarks import candidates


def avg_parts(y,valid):
    return y[valid].mean() if valid.any() else np.nan


def pctile(x):
    good=np.isfinite(x)
    a=np.sort(x[good])
    if not len(a):return np.full(len(x),np.nan)
    return np.where(good,(np.searchsorted(a,x,"left")+np.searchsorted(a,x,"right"))/(2*len(a)),np.nan)


def broad_path(P,t,end,style,side):
    allow=candidates(P,t,t+1,side)
    mark=allow&(P["barrier"][t+1]==P["barrier"][end])
    field="open" if style else "close"
    start=P["open"][t+1];stop=P[field][end]
    ratio=np.divide(stop,start,out=np.full(start.shape,np.nan),where=start>0)
    value=profit(side,ratio)
    whole=((P["flag"][t]&VALID)!=0)&((P["flag"][t+1]&(BUY if side==1 else SELL))!=0)&(
           P["barrier"][t+1]==P["barrier"][end])
    quoted=(P["flag"][end]&VALID)>0
    bit=(SELL if side==1 else BUY) if style else (SELL_C if side==1 else BUY_C)
    executable=(P["flag"][end]&bit)>0
    return value,allow,mark,whole,quoted,executable


def matched(y,members,code,held,exclude,k=5):
    n=np.bincount(code[members],minlength=code.max()+1)
    sums=np.bincount(code[members],weights=y[members],minlength=len(n))
    at=code[held]
    num=n[at]-members[held].astype(int)
    mean=safe(sums[at]-np.where(members[held],y[held],0.),num)
    mean[num<k]=np.nan
    return mean,num


def nearest(y,rank,board,securities,offered,k=15):
    """Compare to non-signals on the same board only. Exclude large rank gaps, no extrapolation."""
    r=np.full(len(securities),np.nan);dist=r.copy()
    complete=np.isfinite(rank).all(axis=0)
    for b in np.unique(board[securities]):
        selected=np.flatnonzero((board[securities]==b)&complete[securities])
        pool=np.flatnonzero(complete&offered&(board==b))
        if len(pool)<k or len(selected)==0:continue
        ref=rank[:,pool].astype("f8")
        for start in range(0,len(selected),64):
            pick=selected[start:start+64]
            target=rank[:,securities[pick]].astype("f8")
            # Explicit bounded blocks keep memory use independent of the number of signals that day.
            metric=np.zeros((len(pick),len(pool)))
            for u,v in zip(target,ref):metric+=(u[:,None]-v[None,:])**2
            loc=np.argpartition(metric,k-1,axis=1)[:,:k]
            d=np.sqrt(np.take_along_axis(metric,loc,axis=1)/rank.shape[0]).mean(axis=1)
            r[pick]=y[pool[loc]].mean(axis=1)
            dist[pick]=d
    return r,dist


def on_clock(q,P,t,end,style,side,sids,triggered,knn=True):
    y,start,valid,all_sh,quoted,executable=broad_path(P,t,end,style,side)
    assert valid[sids].all()
    no_signal=valid&~triggered
    ranks=np.stack([pctile(np.where(start,P[k][t],np.nan)) for k in ["atr","liq","bias","r5","r20"]])
    tags=np.where(np.isfinite(ranks),np.minimum(2,np.nan_to_num(ranks)*3),3).astype(int)
    board=q.stocks.board.to_numpy(int)
    group=board*16+tags[0]*4+tags[1]
    momentum=group*16+tags[2]*4+tags[3]
    value=avg_parts(y,valid)
    result=pd.DataFrame(dict(s=sids,actual=y[sids],market_check=value,count=int(valid.sum()),
            broad=avg_parts(y,all_sh),non_signals=avg_parts(y,no_signal),count_rest=no_signal.sum(),
            end_quoted=avg_parts(y,valid & quoted),end_free=avg_parts(y,valid&executable),
            stale_rate=np.mean(~quoted[valid]),unfilled_rate=np.mean(~executable[valid]),
            isolated_rate=np.sum(start&~valid)/np.sum(start),
            l1=(np.sum(y[valid])-y[sids])/max(valid.sum()-1,1) if valid.sum()>1 else np.nan))
    for key,code,subset in [("board",board,valid),("style",group,valid),("style_out",group,no_signal),
                            ("dip",momentum,valid),("dip_out",momentum,no_signal)]:
        result[key],result[key+"_n"]=matched(y,subset,code,sids,triggered,k=5)
    if knn:result["near"],result["distance"]=nearest(y,ranks,board,sids,no_signal)
    return result


def main():
    q=Study();P=panel()
    ref=pd.read_parquet(OUT/"reference.parquet")
    frames=[]
    for p in DATES:
        a=tape(p,0)
        frames.append(a[a.net.notna()].rename(columns={"style":"execution"}).assign(period=p))
    df=pd.concat(frames,ignore_index=True)
    keys=["period","id","s","side","signal","offset","clock"]
    d=df.merge(ref,on=keys,validate="one_to_one")
    assert len(d)==len(df)
    data=d.drop_duplicates(["id","mark","clock"])
    labels=load_sets(True,longer=True)["balanced"]
    lookup=np.zeros((q.S,q.T),"i1")
    for side,z in zip(SIDES,labels):lookup.reshape(-1)[z]=side
    parts=[];start=time.monotonic()
    for idx,((t,end,style,s),r) in enumerate(data.groupby(["signal","mark","clock","side"])):
        ids=r.s.to_numpy()
        observed=on_clock(q,P,t,end,style,s,ids,lookup[:,t]==s,knn=True)
        observed["id"]=r.id.to_numpy();observed["mark"]=end;observed["clock"]=style
        parts.append(observed.drop(columns="s"))
        if idx%1500==0:print("clocks",idx,round(time.monotonic()-start,1),flush=True)
    out=d.merge(pd.concat(parts,ignore_index=True),how="left",on=["id","mark","clock"],validate="many_to_one")
    np.testing.assert_allclose(out.market,out.market_check,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(out.net,out.actual,atol=1.e-11,rtol=0)
    assert (out["count"]==out.names).all()
    out["timing"]=out.market-out.normal
    out["selection"]=out.net-out.market
    out["own_edge"]=out.net-out.own_clock
    out.to_parquet(OUT/"attributed.parquet",index=False)
    print(out[(out.period=="test")].groupby("side")[["net","market","normal","timing","selection","broad","non_signals","style","dip","near"]].mean().round(5).to_string())


if __name__=="__main__":main()
