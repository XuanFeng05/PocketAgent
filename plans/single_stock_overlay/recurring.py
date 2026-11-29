"""A market-wide calendar learned by a fixed count/median rule from prior completed years."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import numpy as np
import pandas as pd
import subprocess
from study import HERE,OUT,BASE,J,R,PERIODS,loadpan
from old_data import HIST,load

def ordinal(ts):
    return (ts.month.to_numpy()-1)*2+(ts.day.to_numpy()>15).astype(int)

def history(dates,p):
    code=ordinal(dates)+dates.year.to_numpy()*24
    starts=np.flatnonzero(np.r_[True,np.diff(code)!=0])
    prior=np.zeros(p["close"].shape[0]);count=prior.copy();rows=[];start=None
    last=-1
    for end in starts:
        if last>=0:
            for t in range(last,end):
                trad=p["volume"][:,t]>0
                prior[trad]=p["close"][trad,t];prior[p["flags"][:,t]==2]=0;count+=trad
        trad=p["volume"][:,end]>0
        if start is not None and ok.any():
            mark=np.where(trad,p["open"][:,end],prior);mark[p["flags"][:,end]==2]=0
            ret=mark[ok]/entry*.999/1.001-1
            rows.append(dict(year=dates[start].year,slot=int(code[start]%24),known=str(dates[end].date()),n=len(ret),median=np.median(ret)))
        start=end;ok=trad&(count>=100);entry=p["open"][ok,end].copy();last=end
    return pd.DataFrame(rows)

def selections(h,years):
    result={};logs=[]
    for y in years:
        ready=h[h.known<str(y)]
        sel={}
        for method in ("A","B","C"):
            scores=[]
            for k,g in ready.groupby("slot"):
                a=g[g.year>=y-(8 if method=="B" else 11)].sort_values("year").iloc[-(8 if method=="B" else 10):]["median"].to_numpy()
                if method=="C" and len(a):a=np.delete(a,np.argmax(a))
                if len(a)<(6 if method=="B" else 5):continue
                win=(a>0).mean();med=np.median(a)
                if (method=="B" and win>=.75 and med>0) or (method!="B" and win>=.70 and med>=.01 and min(a)>=-.10):
                    scores.append((-(win if method=="B" else med),-med,k))
            sel[method]=[int(x[-1]) for x in sorted(scores)[:(2 if method=="B" else 4)]]
        for i in range(10):
            sel[f"hash{i}"]=sorted(range(24),key=lambda k:hashlib.sha256(f"calendar:{i}:{y}:{k}".encode()).digest())[:len(sel["A"])]
        result[y]=sel
        for key,slots in sel.items():logs.append(dict(year=y,rule=key,slots=" ".join(map(str,slots)),count=len(slots)))
    return result,pd.DataFrame(logs)

def calendar_inputs(selections):
    for tag,folder in [("old",HIST),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime"),("present",None)]:
        p=pd.read_csv((folder or BASE)/"pair_days.txt",sep=" ")
        ds=pd.DatetimeIndex(pd.to_datetime(p.day));slots=ordinal(ds);spring=p.ten.cumsum().to_numpy()>0
        inputs={"date":p.day,"spring":p.ten}
        for name in ["A","B","C",*(f"hash{k}" for k in range(10))]:
            mask=np.array([k in selections.get(y,{}).get(name,[]) for y,k in zip(ds.year,slots)])
            inputs[name]=np.diff(np.r_[0,mask.astype(int)])
            inputs["union_"+name]=np.diff(np.r_[0,(mask|spring).astype(int)])
        pd.DataFrame(inputs).to_csv(OUT/f"rec_{tag}.txt",index=False,sep=" ")

def main():
    sy,dates,p=load(BASE/"lifetime")
    h=history(dates,p);h.to_csv(HERE/"market_halfmonths.csv",index=False,encoding="utf-8-sig")
    sel,log=selections(h,range(1997,2027));log.to_csv(HERE/"yearly_windows.csv",index=False,encoding="utf-8-sig")
    for y in [2004,2014,2022,2026]:
        cut=pd.Timestamp(y-1,12,31);off=dates.searchsorted(cut,side="right")
        bounded=history(dates[:off],{k:v[:,:off] for k,v in p.items()})
        b,_=selections(bounded,[y]);assert sel[y]==b[y]
    calendar_inputs(sel)
    def run(item):
        tag,(a,b,years)=item;sp=tag in ("old","reserved","lifetime")
        folder=HIST if tag=="old" else BASE/tag if sp else J/"all";sig=folder if sp else BASE
        if tag=="lifetime":a="2004"
        path=OUT/f"rec_{tag}_stocks.csv"
        subprocess.run([str(R/"runtime_layer/tmp/reopen_rule.exe"),str(folder),str(folder/"bars.bin"),str(sig/"market.txt"),
                         str(OUT/f"rec_{tag if sp else 'present'}.txt"),a,b,str(path)],check=True)
        g=pd.read_csv(path,low_memory=False);g.to_parquet(OUT/f"rec_{tag}.parquet",index=False)
        original=g[g.rule.eq("spring")&g["style"].eq(1)].set_index(["symbol","mode"])
        if tag!="lifetime":
            old=pd.read_parquet(BASE/f"pair_{tag}.parquet");v=old[old.rule=="pair_post10"].set_index(["symbol","mode"]).sort_index()
            np.testing.assert_allclose(v.nav,original.sort_index().nav,rtol=1e-11,atol=1e-11)
        rows=[]
        for (r,s,m),f in g.groupby(["rule","style","mode"]):
            for sample,z in [("observed",f[f.quoted>0]),("inception",f[f.ready==1])]:
                z=z.set_index("symbol");ref=original.xs(m,level=1).loc[z.index]
                pos=z.nav.gt(1+1e-10);neg=z.nav.lt(1-1e-10)
                rows.append(dict(period=tag,rule=r,style=s,mode=m,sample=sample,n=len(z),positive=int(pos.sum()),negative=int(neg.sum()),
                    zero=int(z.orders.eq(0).sum()),positive_rate=pos.mean(),median=z.nav.median()-1,median_cagr=z.nav.median()**(1/years)-1 if years else None,
                    q10=z.nav.quantile(.1)-1,worst=z.nav.min()-1,median_mdd=z.mdd.median(),orders_median=z.orders.median(),
                    rescued=int((ref.nav.lt(1-1e-10)&pos).sum()),lost=int((ref.nav.gt(1+1e-10)&neg).sum())))
        return rows
    with ThreadPoolExecutor(max_workers=2) as ex:data=[r for group in ex.map(run,[(k,v) for k,v in PERIODS.items() if k!="reserved"]) for r in group]
    out=pd.DataFrame(data);out.to_csv(HERE/"recurring_results.csv",index=False,encoding="utf-8-sig")
    print(out.query("period=='main' and mode==0 and sample=='inception' and style==1 and rule in ['union_A','union_B','union_C','spring']")[["rule","positive_rate","median","median_mdd","rescued","lost"]].round(3).to_string(index=False))

if __name__=="__main__":main()
