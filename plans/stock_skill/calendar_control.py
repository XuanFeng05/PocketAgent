"""Ex-ante controls. A schedule made before the year and independent clocks of peer stocks."""
from accounts import *
from sensitivity import MAIN


def donors(scores,liq,atr,board,sort_key):
    """Eight nearby stock clocks. Pairing must happen before next-open eligibility is known."""
    x=pd.DataFrame(dict(score=scores,liq=liq,atr=atr,board=board))
    u=x.groupby("board")["liq"].rank(method="first",pct=True).to_numpy()
    v=x.groupby("board")["atr"].rank(method="first",pct=True).to_numpy()
    a=np.floor(u*5);b=np.floor(v*3)
    # A long-run rank proxy identifies costly, frequently flagged stocks without future information.
    order=np.lexsort([sort_key,scores,b,a,board])
    result=[]
    for delta in (1,-1,2,-2,3,-3,4,-4):
        out=np.empty_like(order)
        for k in np.unique(board):
            keep=order[board[order]==k]
            if len(keep)>1:
                gap=delta if delta%len(keep) else 1
                out[keep]=np.roll(keep,gap)
            else:
                out[keep]=(keep+1)%len(board)
        result.append(out)
    return np.stack(result)


def rules_for_control():
    rules=[Rule("hold","hold")]
    for action in ("avoid","buy"):
        rules.append(Rule("C_"+action,action))
        for group in ("blind","peer"):
            for j in range(8):rules.append(Rule(group+str(j)+"_"+action,action))
    return rules


def evaluate_control(q):
    lo,hi=q.span("test");p=panel();h=load("history")
    rng=np.random.default_rng(694027)
    rules=rules_for_control()
    summaries=[];controls=[]
    for yr in range(2019,2027):
        start,first,end,s,notes=cohort(q,p,h,yr)
        names=np.flatnonzero(np.isfinite(h[start-lo,:,2]));idx=np.searchsorted(names,s)
        hist=h[max(0,start-lo-119):start-lo+1,names,2]
        paired=donors(np.nanmean(hist,0),p["liq"][start,names],p["atr"][start,names],
                      q.stocks.board.to_numpy()[names],rng.random(len(names)))
        assert not np.any(paired==np.arange(len(names)))
        neighbors=names[paired[:,idx]]
        phase=(rng.integers(0,80,len(names))[idx][None,:]+np.arange(8)[:,None]*10)%80
        book=Accounts(len(s),rules)
        for t in range(first,end+1):
            j=t-1-lo
            b=np.zeros(book.shape,bool);w=b.copy()
            w[1]=h[j,s,2]<=.1;b[18]=h[j,s,2]>=.9
            b[19:27]=w[2:10]=((t-first)%80)==phase
            ref=h[j,neighbors,2]
            w[10:18]=ref<=.1;b[27:35]=ref>=.9
            value=book.step(t,p["open"][t,s],p["close"][t,s],p["flag"][t,s],b,w)
        f=book.details(value)
        for key,ii in [("avoid",1),("buy",18)]:
            for name,begin in [("blind",ii+1),("peer",ii+9)]:
                sel=slice(begin,begin+8)
                item=dict(year=yr,action=key,ref=name,n=len(s),hold=f["ret"][0].mean())
                for field in ["ret","dd","exposure","buys","sells","signals"]:
                    item[field]=f[field][ii].mean()
                    item["ref_"+field]=f[field][sel].mean()
                gap=f["ret"][ii]-f["ret"][sel].mean(axis=0)
                item.update(diff=gap.mean(),diff_med=np.median(gap),beat=(gap>1.e-10).mean(),
                   lose=(gap< -1.e-10).mean(),draw_gain=item["dd"]-item["ref_dd"])
                if name=="peer":
                    controls.append(pd.DataFrame(dict(s=s,year=yr,action=key,
                         actual=f["ret"][ii],peer=f["ret"][sel].mean(0),
                         blind=f["ret"][ii+1:ii+9].mean(0),passive=f["ret"][0])))
                summaries.append(item)
        print("blind",yr,len(s),flush=True)
    y=pd.DataFrame(summaries)
    base=read("accounts_years")
    for _,r in y.iterrows():
        v=base[(base.year==r.year)&(base.rule=="C_"+r.action)].iloc[0]
        np.testing.assert_allclose([r.ret,r.exposure],[v["mean"],v.invest],atol=1.e-10)
    save(y,"blind_years")
    pd.concat(controls,ignore_index=True).to_parquet(OUT/"blind_by_stock.parquet",index=False)
    a=y.drop(columns=["year","n"]).groupby(["action","ref"]).mean().reset_index()
    stats=[]
    for (action,name),u in y.groupby(["action","ref"]):
        z=u["diff"].to_numpy();res=rng.choice(z,size=(30000,len(z))).mean(1)
        stats.append(dict(action=action,ref=name,up=int((z>0).sum()),low=np.quantile(res,.025),
                    high=np.quantile(res,.975),drop_best=(z.sum()-z.max())/(len(z)-1),
                    drop_worst=(z.sum()-z.min())/(len(z)-1)))
    a=a.merge(pd.DataFrame(stats),on=["action","ref"])
    save(a,"blind")
    print(a[["action","ref","ret","ref_ret","diff","beat","up","low","high","exposure","ref_exposure"]].round(5).to_string(index=False))


if __name__=="__main__":evaluate_control(Study())
