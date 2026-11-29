"""Same-stock sleeves, event attribution and exact omission replays."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from old_data import HIST,load
from market import HERE,J,R,OUT,loadpan
from run import WINDOWS,tables

CASES={**WINDOWS,"old":("2004","2013-12-31",10)}


def wire(dates,folder):
    original=pd.read_csv(folder/"holiday.txt",sep=" ")
    first=original.spring_post.to_numpy();extra=np.zeros((len(dates),4),int)
    for i in np.flatnonzero(first==1):
        for k,n in enumerate((3,5,10)):
            extra[i,k]=1
            if i+n<len(dates):extra[i+n,k]=-1
        if i+1<len(dates):extra[i+1,3]=1
        end=np.flatnonzero(first[i+1:]==-1)
        if len(end):extra[i+1+end[0],3]=-1
    f=pd.DataFrame(extra,columns=["three","five","ten","delay"]);f.insert(0,"spring",first);f.insert(0,"day",original.date)
    f.to_csv(folder/"pair_days.txt",index=False,sep=" ")


def run_case(name,skip="none",tag=None):
    a,b,yrs=CASES[name];old=name=="old";folder=HIST if old else J/"all";signals=HIST if old else OUT
    target=OUT/f"pair_{name}_{tag or skip}"
    subprocess.run([str(R/"runtime_layer/tmp/universal_dual.exe"),str(folder),str(folder/"bars.bin"),str(signals/"market.txt"),
                   str(signals/"pair_days.txt"),a,b,str(target),skip],check=True)
    x=pd.read_csv(str(target)+"_stocks.csv");return x,target


def main():
    wire(loadpan("all")[1],OUT);wire(load()[1],HIST)
    results=[];contrib=[];omitted=[];checks=[]
    def base_run(name):
        x,path=run_case(name);x.to_parquet(OUT/f"pair_{name}.parquet",index=False)
        orig=pd.read_parquet(OUT/f"{name}.parquet");cal=pd.read_parquet(OUT/f"cal_{name}.parquet")
        for rule,other in [("wash_target",orig),("spring_post",cal)]:
            a=x[x.rule==rule].sort_values(["symbol","mode"]).reset_index(drop=True)
            b=other[other.rule==rule].sort_values(["symbol","mode"]).reset_index(drop=True)
            for k in ("nav","mdd","buys","sells","wins","exposed","blocked"):np.testing.assert_allclose(a[k],b[k],rtol=1e-11,atol=1e-12)
        h=orig[orig.rule=="hold"]
        return name,tables(pd.concat([x,h]),name,CASES[name][2]),path,int(len(x[x.rule.isin(["spring_post","wash_target"])]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name,metrics,path,count in pool.map(base_run,CASES):
            results+=metrics;checks.append(dict(period=name,verified_legs=count))
            tr=pd.read_csv(str(path)+"_trades.csv")
            tr=tr[tr.leg.isin(["spring_post","wash_target"])]
            # Omission candidates chosen by average per-stock terminal contribution (including no-trade zeros).
            stocks=pd.read_parquet(OUT/f"pair_{name}.parquet").query("mode==0 and rule=='pair_spring_post' and start_ready==1")
            tr=tr[tr.symbol.isin(stocks.symbol)].sort_values(["symbol","leg","buy"])
            tr["before"]=tr.groupby(["symbol","leg"]).gross_factor.transform(lambda v:v.cumprod().shift(1,fill_value=1.))
            tr["pnl"]=.5*tr.before*(tr.gross_factor-1)
            assert abs(tr.pnl.sum()/len(stocks)-(stocks.nav.mean()-1))<1e-9
            dates=tr.groupby("buy").pnl.sum()/len(stocks)
            ys=tr.groupby(tr.buy.str[:4]).pnl.sum()/len(stocks)
            for date,v in dates.items():contrib.append(dict(period=name,entry=date,mean_contribution=v))
            for reason,skip in [("best_event",dates.idxmax()),("best_year",ys.idxmax())]:omitted.append((name,reason,skip))
    pd.DataFrame(results).to_csv(HERE/"pair_summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(contrib).to_csv(HERE/"event_contributions.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(HERE/"leg_checks.csv",index=False)
    def ablation(job):
        name,reason,skip=job;x,_=run_case(name,skip,tag=reason);h=pd.read_parquet(OUT/f"{name}.parquet").query("rule=='hold'")
        r=tables(pd.concat([x[x.rule.eq("pair_spring_post")],h]),name,CASES[name][2])
        return [dict(omit=reason,removed=skip,**v) for v in r if v["rule"]!="hold"]
    with ThreadPoolExecutor(max_workers=2) as pool:data=[r for group in pool.map(ablation,[q for q in omitted if q[0]!="screen"]) for r in group]
    pd.DataFrame(data).to_csv(HERE/"omission.csv",index=False,encoding="utf-8-sig")
    q=pd.DataFrame(results);print(q[q.rule.eq("pair_spring_post")&q["mode"].eq(0)&q["sample"].eq("inception")][["period","n","positive_rate","median","q10","median_mdd","negative","zero_trades"]].round(4).to_string(index=False))


if __name__=="__main__":main()
