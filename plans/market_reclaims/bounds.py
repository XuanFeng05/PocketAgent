from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd
from market_recovery import HERE,OUT,BASE,PERIODS,R,sources,load,dump
from study import loadpan

EXE=R/"runtime_layer/tmp/reclaim_bound.exe"


def exhaustive(bars,cap):
    # Enumerate all eligible paths; a same-day round trip in newly acquired shares is forbidden.
    def path(day,cash,units,used):
        if day==len(bars):return cash+units*bars[-1,3]
        _,high,low,_,_=bars[day]
        best=path(day+1,cash,units,used)
        if units>0:
            after=units*high*.999
            best=max(best,path(day+1,after,0.,used))
            if used<cap:best=max(best,path(day+1,0.,after/(low*1.001),used+1))
        elif used<cap:best=max(best,path(day+1,0.,cash/(low*1.001),used+1))
        return best
    return path(0,1.,0.,0)


def synthetic():
    rng=np.random.default_rng(95021);n=14;days=pd.bdate_range("2019-01-01",periods=107)
    vals=rng.uniform(8,16,(len(days),n,4))
    high=vals.max(axis=2);low=vals.min(axis=2);bars=np.stack((vals[:,:,0],high,low,vals[:,:,3],np.ones_like(low)),axis=2)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        f=Path(td);(f/"names.txt").write_text("\n".join(map(str,range(n))))
        bars.astype("<f8").tofile(f/"bars.bin")
        pd.DataFrame({"date":days}).to_csv(f/"calendar.txt",index=False)
        subprocess.run([str(EXE),str(f),str(f/"calendar.txt"),str(days[100].date()),str(days[-1].date()),str(f/"result.csv")],check=True)
        d=pd.read_csv(f/"result.csv")
        errors=[]
        for j in range(n):
            for k in (1,2,4):
                errors.append(abs(exhaustive(bars[100:,j,:],k)-np.exp(d.at[j,"cap"+str(k)])))
        assert max(errors)<1e-10
    return errors


def run(tag):
    a,b,y=PERIODS[tag];f,_,clock=sources(tag)
    path=OUT/f"bound_{tag}.csv"
    subprocess.run([str(EXE),str(f),str(OUT/f"days_{clock}.txt"),a,b,str(path)],check=True)
    d=pd.read_csv(path,low_memory=False);d.to_parquet(OUT/f"bound_{tag}.parquet",index=False)
    all_caps=[f"cap{k}" for k in range(1,33)]+["unlimited"]
    limits=d[all_caps].to_numpy();assert np.min(np.diff(limits,axis=1))>=-1e-9 and np.min(limits)>=-1e-10
    if not y and tag!="lifetime":return [],[]
    years=np.full(len(d),y,dtype=float) if y else ((pd.Timestamp(b)-pd.to_datetime(d.anchor)).dt.days/365.2425).to_numpy()
    usable=np.ones(len(d),bool) if y else years>=1
    threshold=np.log(1.2)*years
    rows=[];examples=[]
    for label,eligible in [("inception",d.ready.eq(1)),("observed",d.quoted.gt(0)),("inception_90pct",d.ready.eq(1)&d.quoted.ge(.9*d.sessions))]:
        m=np.array(eligible)&usable
        if not m.any():continue
        for cap in [1,2,4,8,16,32,"unlimited"]:
            lim=d["unlimited" if cap=="unlimited" else f"cap{cap}"].to_numpy()
            good=lim>threshold
            rows.append(dict(period=tag,sample=label,cap=cap,n=m.sum(),can_exceed20=int((good&m).sum()),cannot=int((~good&m).sum())))
            if label=="inception" and cap in (4,"unlimited"):
                for idx in np.flatnonzero(~good&m)[:12]:
                    examples.append(dict(period=tag,cap=cap,symbol=d.symbol[idx],quoted=d.quoted[idx],sessions=d.sessions[idx],
                                         optimal_cagr=np.expm1(lim[idx]/years[idx])))
    return rows,examples


def single_trade_check():
    sy,dates,p=loadpan("all");a=dates.searchsorted("2022");b=dates.searchsorted("2025-12-31",side="right")
    ref=pd.read_parquet(OUT/"bound_main.parquet").set_index("symbol")
    errors=[]
    for name in ("002290.SZ","000001.SZ","300750.SZ","688599.SH","600695.SH","000587.SZ"):
        j=list(sy).index(name);days=np.flatnonzero(p["volume"][j,a:b]>0)+a
        best=1.;lows=p["low"][j,days];highs=p["high"][j,days]
        for i in range(len(days)-1):best=max(best,highs[i+1:].max()*.999/(lows[i]*1.001))
        if not (p["flags"][j,days[-1]:b]==2).any():best=max(best,p["close"][j,days[-1]]/(lows.min()*1.001))
        error=abs(np.log(best)-ref.at[name,"cap1"]);assert error<1e-10;errors.append(error)
    return errors


def main():
    exact=synthetic()
    with ThreadPoolExecutor(max_workers=2) as pool:parts=list(pool.map(run,PERIODS))
    pd.DataFrame([v for rows,_ in parts for v in rows]).to_csv(HERE/"opportunity_bounds.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([v for _,items in parts for v in items]).to_csv(HERE/"bound_examples.csv",index=False,encoding="utf-8-sig")
    checks=single_trade_check();dump(HERE/"bound_checks.json",dict(enumerated=len(exact),max_error=max(exact),real_paths=len(checks),max_log_error=max(checks)))


if __name__=="__main__":main()
