"""Price-only buy extensions paired with conditional sells. Descriptive after the main study."""
from turns import *
from pairing import combined,load_sets,chain,aggregate,PERIODS
from run_controls import compare
from realtime import replay


def run():
    q=Study()
    sets=load_sets(True,longer=True)
    pair=(sets["watch"][0],sets["balanced"][1])
    joined={**sets,"balanced":pair}
    rows=[];live=[];pnl=[]
    for period in PERIODS:
        x=compare(q,period,joined)
        for s in (1,-1):
            y=x[x.side==s]
            for scope,a in [("all",y),("repeat",y[y.repeat]),("closed_repeat",y[y.repeat&y.closed])]:
                rows.append(dict(period=period,side=s,scope=scope,n=len(a),hits=int(a.hit.sum()),
                  hand=a.raw.mean(),random=a.random_same.mean(),first=a["first"].mean(),
                  hit=a.hit.mean(),last=a["last"].mean(),prompts=int(a["count"].sum()),
                  median_count=a["count"].median(),dates=a.start.nunique()))
        z,d=combined(*(q.restrict(r,period) for r in pair))
        v=chain(q,z,d,period,"last","dense")
        for side in (1,-1):
            for scope,part in [("all",v),("confirmed",v[v.confirmed])]:
                pnl.append(dict(period=period,side=side,scope=scope,rule="dense",kind="last",
                         **aggregate(part[part.side==side])))
        if period=="full":v.to_parquet(OUT/"dense_pairs.parquet",index=False)
        for case in ("limits","live"):
            live.extend(replay(q,pair,period,"dense",case))
        print(period,len(x),flush=True)
    a=pd.DataFrame(rows);b=pd.DataFrame(live)
    save(a,"dense_timing");save(b,"dense_online");save(pd.DataFrame(pnl),"dense_results")
    print(a.query("period=='test'").round(4).to_string(index=False))
    print(b.query("period=='test' and scope=='priced'")[["method","side","n","net","win","median","med_days"]].round(4).to_string(index=False))


if __name__=="__main__":run()
