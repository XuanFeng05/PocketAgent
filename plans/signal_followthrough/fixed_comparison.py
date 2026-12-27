"""Report all tests and an expanding-window replay, with a 60-session maturity embargo."""
import time,json
from frozen import np,pd,OUT,MODES,Tape,load_batch,save,read,PERIODS,doc
from simulate import Engine,summarize
from catalogue import PLANS,BY_ID,BASE,PRIOR
from discovery import choose


def locked():
    x=json.loads((OUT/"locked.json").read_text(encoding="utf8"))
    assert [x[k]["key"] for k in ["long","short","screen","guard"]]==[
        "keep_recent_high_60","clock_high_20","admit_notdual","combine10_30"]
    return {k:v["key"] for k,v in x.items()}


def focus(side):
    v=locked()
    if side==1:
        return ["L20",PRIOR["long"],v["long"],"L40","L60","keep_recent_high_40","keep_pay_60",
            "keep_trend_60","keep_lead_60","keep_lag_60","keep_weak_recovery_60"]
    return ["S60",PRIOR["short"],v["short"],v["screen"],v["guard"],"S20","S40","S10",
        "admit_cool","admit_not_limit","admit_notrich","admit_early","admit_both",
        "admit_noheat","ceil20","cstop20","cstop30","clock_high_10","clock_lose_10","clock_high_30"]


def periods(b,tape):
    t=b["t"]
    start=tape.periods["middle"][0]
    d0={p:b.period(tape,p) for p in PERIODS}
    d0.update(test=t>=start)
    return d0


def load_arrays(side):
    with np.load(OUT/(MODES[side]+"_actions.npz")) as f:
        labels=f["labels"].tolist()
        data={k:f[k] for k in f.files if k!="labels"}
    return {key:{name:a[i] for name,a in data.items()} for i,key in enumerate(labels)}


def simulate_all(b):
    selected=[p for p in PLANS if p.side==b.side]
    model=Engine(b);base=model.go(BASE[b.side])
    arrays={k:np.empty((len(selected),b.n),dtype=values.dtype) for k,values in base.items()}
    items={}
    for i,plan in enumerate(selected):
        x=model.go(plan)
        for k,values in arrays.items():values[i]=x[k]
        items[plan.key]={k:values[i] for k,values in arrays.items()}
    np.savez(OUT/(MODES[b.side]+"_actions.npz"),labels=np.array(list(items)),**arrays)
    return items


def summarize_fast(b,arr,mask):
    base=arr[BASE[b.side]]
    t=b["t"][mask];cnt=np.bincount(t)
    w=1./cnt[t]/(cnt>0).sum()
    rows=[]
    for k,x in arr.items():
        delta=x["net"][mask]-base["net"][mask]
        rows.append(dict(key=k,group=BY_ID[k].group,side=b.side,delta=delta.mean(),delta_day=w@delta,
            risk=(x["mae"][mask]<=-.2).mean(),ref_risk=(base["mae"][mask]<=-.2).mean(),
            loss20=(x["net"][mask]<=-.2).mean(),ref_loss20=(base["net"][mask]<=-.2).mean(),
            retained=x["entered"][mask].mean(),dd=x["dd"][mask].mean(),ref_dd=base["dd"][mask].mean(),
            change=((x["day"][mask]!=base["day"][mask])|(x["sale"][mask]!=base["sale"][mask])|
                    (x["entered"][mask]!=base["entered"][mask])).mean()))
    return pd.DataFrame(rows)


def stepwise(tape,books):
    results=[];picked=[];mix={}
    for side,(b,arr) in books.items():
        mix[side]={k:v.copy() for k,v in arr[BASE[side]].items()}
    choices=locked()
    calendar=tape.days
    for year in range(2019,2027):
        begin=int(np.searchsorted(calendar,f"{year}-01-01"))
        finish=int(np.searchsorted(calendar,f"{year+1}-01-01"))
        ranks=[]
        for side,(b,arr) in books.items():
            prior=(b["t"]>=tape.periods["full"][0])&(b["t"]+60<begin)
            ranks.append(summarize_fast(b,arr,prior))
        winners=choose(pd.concat(ranks,ignore_index=True))
        if year==2019:assert {k:r["key"] for k,r in winners.items()}==choices
        for side,(b,arr) in books.items():
            test=(b["t"]>=begin)&(b["t"]<finish)
            prior=(b["t"]+60<begin)&(b["t"]>=tape.periods["full"][0])
            last=tape.days[b["t"][prior].max()+60]
            assert last<f"{year}-01-01"
            role=MODES[side];key=winners[role]["key"]
            base=arr[BASE[side]]
            actual=arr[key]
            desc=dict(year=year,side=side,key=key,train_n=int(prior.sum()),last_seen=last,passed=winners[role]["passed"],
                      eligible=winners[role]["qualified"])
            if test.any():
                results.append(dict(**desc,**summarize(b,actual,base,test)))
                for k in mix[side]:mix[side][k][test]=actual[k][test]
            else:results.append(dict(**desc,n=0))
    save(pd.DataFrame(results),"walk")
    for side,(b,arr) in books.items():
        test=b["t"]>=tape.periods["middle"][0]
        picked.append(dict(side=side,**summarize(b,mix[side],arr[BASE[side]],test)))
        np.savez(OUT/f"walk_{MODES[side]}.npz",**mix[side])
    save(pd.DataFrame(picked),"walk_summary")


def main():
    tape=Tape()
    discovery=read("discovery").set_index("key")
    t0=time.monotonic();rows=[];books={};annual=[]
    for side in (1,-1):
        b=load_batch(side)
        masks=periods(b,tape)
        arr=simulate_all(b)
        books[side]=(b,arr)
        base=arr[BASE[side]]
        for key,x in arr.items():
            for name,test in masks.items():
                s=summarize(b,x,base,test)
                if name=="early":
                    np.testing.assert_allclose([s[k] for k in ["ret","delta","loss20","dd","risk","n"]],
                        discovery.loc[key,["ret","delta","loss20","dd","risk","n"]].to_numpy(float),rtol=0,atol=1.e-10)
                rows.append(dict(period=name,**BY_ID[key].export(),**s))
            if key in focus(side):
                y=tape.days[b["t"]].astype("datetime64[Y]").astype(int)+1970
                for year in np.unique(y):
                    annual.append(dict(side=side,year=year,key=key,**summarize(b,x,base,y==year)))
        print(MODES[side],len(arr),round(time.monotonic()-t0,1),flush=True)
    frame=pd.DataFrame(rows)
    save(frame,"summary")
    save(pd.DataFrame(annual),"annual")
    use=[*locked().values(),*PRIOR.values(),*BASE.values()]
    print(frame.loc[frame.key.isin(use)&frame.period.isin(["full","test","old"]),
         "period key n ret delta delta_day win risk loss20 hard days".split()].round(5).to_string(index=False),flush=True)
    stepwise(tape,books)


if __name__=="__main__":main()
