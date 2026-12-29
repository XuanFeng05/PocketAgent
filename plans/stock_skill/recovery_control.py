"""Compare risk signals to the same stock using pre-assigned neighbors' clocks."""
from calendar_control import donors
from old_window import Historical
from accounts import *


def experiment(q,history,name):
    p=panel();lo,hi=q.span("test")
    rng=np.random.default_rng(694027)
    rules=[Rule("hold","hold"),Rule("middle","avoid",recovery=.5)]
    rules+= [Rule("peer"+str(i),"avoid",recovery=.5) for i in range(8)]
    rules+= [Rule("clock"+str(i),"avoid") for i in range(8)]
    rows=[];parts=[]
    for yr in range(q.years[lo],q.years[hi-1]+1):
        start,first,end,s,notes=cohort(q,p,history,yr);n=len(s)
        names=np.flatnonzero(np.isfinite(history[start-lo,:,2]));idx=np.searchsorted(names,s)
        hist=history[max(0,start-lo-119):start-lo+1,names,2]
        paired=donors(np.nanmean(hist,0),p["liq"][start,names],p["atr"][start,names],
                      q.stocks.board.to_numpy()[names],rng.random(len(names)))
        peers=names[paired[:,idx]]
        phases=(rng.integers(0,80,len(names))[idx][None,:]+np.arange(8)[:,None]*10)%80
        book=Accounts(n,rules)
        for t in range(first,end+1):
            tt=t-1-lo
            ranks=np.zeros(book.shape,"f4")
            ranks[1]=history[tt,s,2];ranks[2:10]=history[tt,peers,2]
            b=np.zeros(book.shape,bool);w=b.copy()
            w[1:10]=ranks[1:10]<=.1
            w[10:]=phases==((t-first)%80)
            value=book.step(t,p["open"][t,s],p["close"][t,s],p["flag"][t,s],b,w,quality=ranks)
        info=book.details(value)
        for ref,comp in [("hold",slice(0,1)),("other",slice(2,10)),("blind",slice(10,18))]:
            diff=info["ret"][1]-info["ret"][comp].mean(0)
            item=dict(year=yr,ref=ref,n=n,diff=diff.mean(),better=(diff>1.e-10).mean(),worse=(diff< -1.e-10).mean(),
                      median=np.median(diff),avg_clip=np.mean(np.clip(diff,-.30,.30)))
            for key in ("ret","dd","exposure","buys","sells"):
                item[key]=info[key][1].mean()
                item[key+"_ref"]=info[key][comp].mean()
            rows.append(item)
        parts.append(pd.DataFrame(dict(year=yr,s=s,board=q.stocks.board.to_numpy()[s],actual=value[1]-1,
                  hold=value[0]-1,peer=value[2:10].mean(0)-1,blind=value[10:].mean(0)-1,dd=info["dd"][1],
                  base_dd=info["dd"][0],active=info["exposure"][1],exits=info["sells"][1],
                  start_liquid=p["liq"][start,s],start_atr=p["atr"][start,s])))
    y=pd.DataFrame(rows)
    old=read("reentry_years" if name=="later" else "reentry_past_years")
    u=y[y.ref=="hold"].merge(old[old.rule=="middle"],on="year")
    np.testing.assert_allclose(u["mean"],u.ret,atol=1.e-10)
    np.testing.assert_allclose(u.invest,u.exposure,atol=1.e-10)
    return y.assign(period=name),pd.concat(parts,ignore_index=True).assign(period=name)


def estimates(year):
    table=[]
    rng=np.random.default_rng(11981)
    for (period,ref),r in year.groupby(["period","ref"]):
        x=r["diff"].to_numpy()
        bs=rng.choice(x,(30000,len(x))).mean(1)
        # Enumerate every year-level sign flip. Regime dependence remains a limitation.
        signs=(np.arange(1<<len(x))[:,None]>>np.arange(len(x)))%2*2-1
        tail=(np.abs(signs@x)>=abs(x.sum())-1.e-11).mean()
        table.append(dict(period=period,ref=ref,years=len(x),n=r.n.sum(),ret=r.ret.mean(),control=r.ret_ref.mean(),
              edge=x.mean(),better=r.better.mean(),exposure=r.exposure.mean(),other_exposure=r.exposure_ref.mean(),
              reduction=(r.dd-r.dd_ref).mean(),years_better=(x>0).sum(),drop_best=(x.sum()-x.max())/(len(x)-1),
              boot_low=np.quantile(bs,.025),boot_high=np.quantile(bs,.975),sign_flip=tail,avg_clip=r.avg_clip.mean()))
    return pd.DataFrame(table)


def detail(a):
    rows=[]
    for era,u in a.groupby("period"):
        v=u.copy()
        tags={"all":v.s>=0,"board_main":v.board==0,"board_gem":v.board==1,"board_star":v.board==2}
        for attr in ("start_liquid","start_atr"):
            levels=v.groupby("year")[attr].rank(method="average",pct=True)
            for x in range(3):tags[attr+str(x+1)]=(levels>x/3)&(levels<=(x+1)/3)
        for k,b in tags.items():
            if not b.any():continue
            m=v[b].copy()
            m["wins"]=m.actual>m.hold+1.e-10
            m["ahead"]=m.actual>m.peer+1.e-10
            group=m.groupby("year")[["actual","hold","peer","blind","dd","base_dd","active","wins","ahead"]].mean()
            stats=group.mean()
            rows.append(dict(period=era,group=k,n=len(m),years=len(group),diff=stats.actual-stats.hold,
                    edge=stats.actual-stats.peer,up=int((group.actual>group.peer).sum()),**stats.to_dict()))
    save(pd.DataFrame(rows),"recovery_groups")


if __name__=="__main__":
    q=Study()
    later,a=experiment(q,load("history"),"later")
    early,b=experiment(Historical(q,2014,2019),load("past_scores"),"earlier")
    y=pd.concat([early,later],ignore_index=True)
    v=pd.concat([b,a],ignore_index=True)
    v.to_parquet(OUT/"recovery_year_pairs.parquet",index=False)
    detail(v)
    save(y,"recovery_control_years");z=estimates(y);save(z,"recovery_control")
    print(z[["period","ref","years","n","ret","control","edge","years_better","sign_flip","exposure","other_exposure"]].round(5).to_string(index=False))
