from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import sys
import numpy as np
import pandas as pd
from study_policy import HERE,OUT,PERIODS,inputs,event_list,prepare,schedule,replay,summarize,REPS,annual_span


def omissions():
    dates,_,core=inputs();e=event_list();enter=dates.searchsorted(e.announcement,side="right")
    mask=np.zeros(len(dates),np.uint64);schedule_all=np.zeros(len(dates),np.uint64)
    for j,t in enumerate(enter):
        mask[t]=np.uint64(((1<<len(e))-1)^(1<<j));schedule_all[t]=1
    schedule(core,mask,"omit");schedule(core,schedule_all,"actual_single")
    a,b=PERIODS["all"];d=replay(a,b,"omit_all","omit",len(e))
    rows=[]
    for r in summarize(d,"all",a,b):
        if r["account"]=="base":continue
        rows.append(dict(omitted=e.announcement.iloc[int(r["rule"][1:])].date(),**r))
    pd.DataFrame(rows).to_csv(HERE/"omissions.csv",index=False,encoding="utf-8-sig")
    # Keep RRR trades in 2024; independently prevent holiday entries on the incumbent leg.
    x=core.copy();x.loc[x.date.str.startswith("2024") & x.nat_pre_both.gt(0),"nat_pre_both"]=0
    schedule(x,schedule_all,"no_holidays")
    a,b=PERIODS["main"];d=replay(a,b,"no_holidays_main","no_holidays",1)
    out=pd.DataFrame(summarize(d,"main",a,b));out.to_csv(HERE/"no_holidays.csv",index=False,encoding="utf-8-sig")


def event_summary():
    outcomes=pd.read_parquet(OUT/"all_entry_outcomes.parquet");links=pd.read_csv(OUT/"matched_dates.csv")
    actual=outcomes.query("kind=='actual'").copy()
    actual["year"]=pd.to_datetime(actual.entry).dt.year
    rows=[];rng=np.random.default_rng(909718)
    for h,v in actual.groupby("horizon"):
        x=outcomes[outcomes.horizon==h].set_index("entry")["median"]
        for group,tag in [(v,"all"),(v[v.announcement!="2024-09-24"],"no_sep24"),(v[v.year!=2024],"no_2024")]:
            # Controls whose pre-set horizon would extend past study close cannot form pairs.
            g=links[links.entry.isin(group.entry)].copy()
            g["outcome"]=g.control.map(x);g["true"]=g.entry.map(x)
            years=pd.to_datetime(g.entry).dt.year
            matched=g.groupby("entry").outcome.mean();z=group.set_index("entry").copy()
            z["diff"]=z["median"]-matched
            dy=z.groupby("year")["diff"].mean().dropna()
            boot=rng.choice(dy.to_numpy(),(5000,len(dy)),replace=True).mean(1)
            null=g.assign(year=years).groupby(["seed","year"]).outcome.mean().groupby("seed").mean()
            obs=z.groupby("year")["median"].mean().mean()
            rows.append(dict(scope=tag,horizon=h,events=len(z),positive_events=z["median"].gt(0).sum(),years=len(dy),
                     equal_event=z["median"].mean(),middle_event=z["median"].median(),equal_year=obs,
                     previous_close_to_open=z.gap.mean(),matched_equal_year=null.median(),placebo_at_least_real=int((null>=obs).sum()),
                     permutations=len(null),mean_difference=dy.mean(),year_resample_lo=np.quantile(boot,.025),year_resample_hi=np.quantile(boot,.975)))
    pd.DataFrame(rows).to_csv(HERE/"event_evidence.csv",index=False,encoding="utf-8-sig")


def window(tag,year=None):
    if year is None:a,b=PERIODS[tag]
    else:
        a=max("2008-03-01",f"{year}-01-01");b=f"{year}-12-31"
    d=replay(a,b,f"annual_{year}","actual",option="quick")
    return [r for r in summarize(d,str(year),a,b) if r["sample"]=="inception"]


def main():
    omissions();event_summary()
    with ThreadPoolExecutor(max_workers=2) as ex:rows=[r for g in ex.map(lambda y:window("all",y),range(2008,2026)) for r in g]
    pd.DataFrame(rows).to_csv(HERE/"annual.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
