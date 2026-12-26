"""Calendar sampling, paired comparisons and risk summaries on precomputed point-in-time cohorts."""
from engine import np,pd,dates,Market,OUT,HORIZONS,market,anchors
from overview import GATES,save,intervals
from session_limits import guard
import sys
from functools import lru_cache

CORE=["market","dip","base","tradable","normal","three","rsi","dr","shock","cashflow",
      "avoid","dry","highshock","noheavy","size_free","accessible"]
DIAGNOSTICS=["b20","dual","atr","rsi","b30"]
@lru_cache(2)
def load(h,old=False):
    years=range(1997,2011) if old else range(2011,2027)
    a=pd.concat([pd.read_parquet(OUT/"dense"/f"{y}.parquet",filters=[("h","=",h)],use_threads=False)
                 for y in years],ignore_index=True)
    return a


def sample(d,ts):
    x=d[d.t.isin(ts)].copy()
    for ctl in ["dip","base","normal"]:
        y=x.loc[x.group.eq(ctl)].set_index("t")
        for col in ["ret","cash","wins"]:
            x[f"{ctl}_{col}"]=x.t.map(y[col])
        x[f"gain_{ctl}"]=x.ret-x[f"{ctl}_ret"]
        x[f"extra_{ctl}"]=x.cash-x[f"{ctl}_cash"]
        x[f"win_{ctl}"]=x.wins-x[f"{ctl}_wins"]
    return x


def stats(x):
    a=x.copy()
    a["hit"]=a.ret.gt(0).where(a.ret.notna()).astype(float)
    a["beat"]=a.edge.gt(0).where(a.edge.notna()).astype(float)
    a["positive"]=a.gain_normal.gt(0).where(a.gain_normal.notna()).astype(float)
    by=a.groupby("group")
    cols="n filled marked wins daywins ret market edge peeredge wingap neg10 cash carry writeoff strict_gap clean_gap clip_gap hit beat positive gain_dip gain_base gain_normal extra_dip extra_base extra_normal win_dip win_base win_normal".split()
    q=by[cols].mean()
    q["events"]=by.t.size()
    q["valid"]=by.ret.count()
    q["observed"]=by.marked.sum()
    q["missing"]=(by.filled.sum()-by.marked.sum())/by.filled.sum().replace(0,np.nan)
    q["unfilled"]=1-by.filled.sum()/by.n.sum().replace(0,np.nan)
    q["median"]=by.ret.median()
    q["worst"]=by.ret.min()
    q["q10"]=by.ret.quantile(.1)
    q["best"]=by.ret.max()
    q["edge_median"]=by.edge.median()
    q["omit_best"]=(by.ret.sum()-by.ret.max())/(q.valid-1).where(q.valid>1)
    q["omit_best_edge"]=(by.edge.sum()-by.edge.max())/(q.valid-1).where(q.valid>1)
    return q.reset_index()


def run():
    m=Market()
    f=market(m)
    res=[];raw=[];daily=[]
    old="--old" in sys.argv
    for h in HORIZONS:
        d=load(h,old)
        for period in intervals():
            left,right=dates(m,period)
            for gate,(key,level) in GATES.items():
                guard()
                if h!=20 and gate not in DIAGNOSTICS:continue
                ts=anchors(f,left,right,h,0,key,level)
                if not ts:continue
                x=sample(d,ts)
                summary=stats(x)
                summary["period"]=period;summary["gate"]=gate;summary["h"]=h
                res.append(summary)
                if gate in DIAGNOSTICS:
                    x["date"]=m.days[x.t.to_numpy()]
                    x["gate"]=gate;x["period"]=period
                    raw.append(x)
            # Distinct per-signal day benchmark (including overlapping horizons).
            here=d[(d.t>=left)&(d.t+h<right)]
            x=sample(here,here.t.unique())
            for gate in ["b20","dual","atr","rsi","b30"]:
                key,level=GATES[gate]
                from market import signals
                idx=np.flatnonzero(signals(f,key,level))
                y=x[x.t.isin(idx)]
                if len(y):
                    daily.append(stats(y).assign(period=period,gate=gate,h=h))
        print("summarized",h,flush=True)
        load.cache_clear()
    save(pd.concat(res,ignore_index=True),"baskets")
    save(pd.concat(daily,ignore_index=True),"all_dates")
    pd.concat(raw,ignore_index=True).to_parquet(OUT/("past_windows.parquet" if old else "windows.parquet"),index=False)


if __name__=="__main__":run()
