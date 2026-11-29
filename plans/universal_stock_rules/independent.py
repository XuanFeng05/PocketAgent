"""Independent NumPy single-stock ledger, including entry-limit and rolling start tests."""
import numpy as np
import pandas as pd
from market import HERE,OUT,loadpan
from old_data import HIST,load
from pairs import CASES
from run import describe

class Book:
    def __init__(self,n):
        self.cash=np.ones(n);self.units=np.zeros(n);self.entry=np.zeros(n);self.kind=np.zeros(n,int)
        self.force=np.zeros(n,bool);self.days=np.zeros(n,int);self.buys=np.zeros(n,int);self.exposed=np.zeros(n,int)
        self.peak=np.ones(n);self.dd=np.zeros(n);self.nav=np.ones(n);self.sells=np.zeros(n,int)
    def sell(self,mask,px,fee):
        self.cash[mask]+=self.units[mask]*px[mask]*(1-fee)
        self.units[mask]=0;self.kind[mask]=0;self.force[mask]=False;self.sells[mask]+=1
    def step(self,kind,discount,weight,fee,stress,op,hi,lo,mark,prior,atr,valid,ready,flag,h, wash,prev_valid):
        was=self.units>0
        upper=stress&(abs(hi-lo)<1e-9)&(prior>0)&(op>1.047*prior)
        lower=stress&(abs(hi-lo)<1e-9)&(prior>0)&(op<.953*prior)
        self.sell(was&flag,np.zeros_like(op),fee)
        self.force|=(self.kind==1)&(h==-1)
        pp=self.kind==2;stop=self.entry*.92;target=self.entry*1.06
        exitopen=self.force | (pp&((op<=stop)|(op>=target)))
        self.force|=pp&(op<=stop)&lower
        self.sell((self.units>0)&valid&~lower&exitopen,op,fee)
        hbuy=h==1 and kind!="panic"
        if kind!="spring" and wash:
            if discount is None:admit=prev_valid;price=op
            else:
                limit=prior-discount*atr;admit=prev_valid&(lo<=limit)&(limit>0);price=np.minimum(op,limit)
        else:admit=False;price=op
        if hbuy:price=op
        enter=(~was)&ready&valid&~upper&(hbuy|admit)&(self.cash>0)
        budget=self.cash[enter]*weight;self.units[enter]=budget/(price[enter]*(1+fee));self.cash[enter]-=budget
        self.entry[enter]=price[enter];self.kind[enter]=1 if hbuy else 2
        self.days[enter]=0;self.force[enter]=False;self.buys[enter]+=1
        stay=was&(self.units>0)&valid&(self.kind==2)
        loss=stay&(lo<=stop);take=stay&~loss&(hi>=target)
        self.sell(loss&~lower,stop,fee);self.sell(take&~lower,target,fee)
        self.force|=loss&lower
        self.force|=enter&(self.kind==2)&(lo<=self.entry*.92)
        self.days+=(self.units>0)&valid
        self.force|=(self.kind==2)&(self.days>=10)
        self.nav=self.cash+self.units*mark
        self.peak=np.maximum(self.peak,self.nav);self.dd=np.maximum(self.dd,1-self.nav/self.peak)
        self.exposed+=self.units>0


def inputs(old,calendar_column="spring",archive=None):
    folder=(archive or HIST) if old else OUT
    sy,ds,p=load(folder) if old else loadpan("all")
    market=pd.read_csv(folder/"market.txt",sep=" ");cal=pd.read_csv(folder/"pair_days.txt",sep=" ")
    assert np.array_equal(ds.strftime("%Y-%m-%d"),market.date) and np.array_equal(market.date,cal.day)
    atr=np.zeros((len(sy),len(ds)),dtype="float32");ready=np.full(len(sy),len(ds),int)
    for j in range(len(sy)):
        ix=np.flatnonzero(p["volume"][j]>0)
        if len(ix)<100:continue
        ready[j]=ix[99];c=p["close"][j,ix];prev=np.r_[c[0],c[:-1]]
        true=np.maximum(p["high"][j,ix]-p["low"][j,ix],np.maximum(abs(p["high"][j,ix]-prev),abs(p["low"][j,ix]-prev)))
        atr[j,ix]=pd.Series(true).rolling(14).mean().fillna(0).to_numpy()
    return sy,ds,p,market.wash.to_numpy().astype(bool),cal[calendar_column].to_numpy(),atr,ready


def simulate(inp,a,b,fee=.001,stress=False,rich=True):
    sy,dates,p,wash,hol,atr,warm=inp;n=len(sy)
    start=dates.searchsorted(pd.Timestamp(a));end=dates.searchsorted(pd.Timestamp(b),side="right")
    settings=[("spring","spring",None,1.),("panic","panic",None,1.),("wallet","wallet",None,1.)]
    discounts=[0.,.5,1.] if rich else []
    for d in discounts:
        settings.extend([(f"panic_L{d}","panic",d,1.),(f"wallet_L{d}","wallet",d,1.),(f"wallet_half_L{d}","wallet",d,.5)])
    books={k:Book(n) for k,*_ in settings}
    dd={d:np.zeros(n) for d in [None,*discounts]};peak={d:np.ones(n) for d in dd};expos={d:np.zeros(n,int) for d in dd}
    count=np.zeros(n,int);anchored=np.zeros(n,bool);prev=np.zeros(n);age=np.full(n,10000)
    core=(p["volume"][:,start]>0)&(warm<=start)
    for i in range(start,end):
        op=p["open"][:,i];hi=p["high"][:,i];lo=p["low"][:,i];valid=p["volume"][:,i]>0
        age=np.where(valid,0,age+1);flag=p["flags"][:,i]==2
        mark=np.where(valid,p["close"][:,i],np.where(flag,0.,prev));valuation=np.where(stress&(age>=60),0.,mark)
        for k,kind,d,w in settings:
            books[k].step(kind,d,w,fee,stress,op,hi,lo,valuation,prev,atr[:,i-1],valid,anchored,flag,
                         hol[i],wash[i-1],p["volume"][:,i-1]>0)
        for d in dd:
            s=books["spring"];q=books["panic" if d is None else f"panic_L{d}"]
            nav=.5*(s.nav+q.nav);peak[d]=np.maximum(peak[d],nav);dd[d]=np.maximum(dd[d],1-nav/peak[d]);expos[d]+=(s.units>0)|(q.units>0)
        anchored|=valid&(warm<=i);count+=valid;prev=mark
    frames=[]
    for k,kind,d,w in settings:
        z=books[k];frames.append(pd.DataFrame(dict(symbol=sy,rule=k,nav=z.nav,mdd=z.dd,buys=z.buys,sells=z.sells,exposed=z.exposed)))
    for d in dd:
        s=books["spring"];q=books["panic" if d is None else f"panic_L{d}"]
        frames.append(pd.DataFrame(dict(symbol=sy,rule="pair" if d is None else f"pair_L{d}",nav=.5*(s.nav+q.nav),
                                      mdd=dd[d],buys=s.buys+q.buys,sells=s.sells+q.sells,exposed=expos[d])))
    out=pd.concat(frames,ignore_index=True);out["start_ready"]=np.tile(core,len(frames));out["quoted"]=np.tile(count,len(frames))
    return out


def main():
    results=[];annual=[];audit=[]
    for old in (True,False):
        inp=inputs(old)
        for tag,(a,b,y) in CASES.items():
            if old!=(tag=="old"):continue
            hold=pd.read_parquet(OUT/f"{tag}.parquet");pair=pd.read_parquet(OUT/f"pair_{tag}.parquet");wallet=pd.read_parquet(OUT/f"wallet_{tag}.parquet")
            for mode,fee,stress in [(0,.001,False),(1,.002,False),(2,.001,True)]:
                d=simulate(inp,a,b,fee,stress,rich=mode==0)
                ref=pd.concat([pair[pair.rule.isin(["spring_post","wash_target","pair_spring_post"])],wallet[wallet.rule.eq("spring_wallet")]])
                expected=ref[ref["mode"]==mode].copy()
                expected["rule"]=expected.rule.map({"spring_post":"spring","wash_target":"panic","pair_spring_post":"pair","spring_wallet":"wallet"})
                both=d.merge(expected,on=["symbol","rule"],suffixes=("","_old"))
                err=max((both.nav-both.nav_old).abs().max(),(both.mdd-both.mdd_old).abs().max())
                assert err<1e-9,(tag,mode,err,both.nlargest(1,'mdd').symbol.to_list())
                assert (both.buys==both.buys_old).all() and (both.exposed==both.exposed_old).all()
                audit.append(dict(period=tag,mode=mode,rows=len(both),max_error=err))
                if mode==0:d.to_parquet(OUT/f"limits_{tag}.parquet",index=False)
                d=d.join(hold[hold.rule.eq("hold")&hold["mode"].eq(mode)].set_index("symbol").nav.rename("hold_nav"),on="symbol")
                for rule,g in d[d.start_ready].groupby("rule"):results.append(dict(period=tag,rule=rule,mode=mode,**describe(g,y)))
        for yr in range(2004 if old else 2014,2014 if old else 2027):
            g=simulate(inp,str(yr),f"{yr}-12-31",rich=False)
            for rule,z in g[g.start_ready].groupby("rule"):
                annual.append(dict(year=yr,rule=rule,n=len(z),positive=int(z.nav.gt(1+1e-10).sum()),loss=int(z.nav.lt(1-1e-10).sum()),
                           zero_trades=int(z.buys.eq(0).sum()),positive_rate=z.nav.gt(1+1e-10).mean(),median=z.nav.median()-1,q10=z.nav.quantile(.1)-1,
                           median_mdd=z.mdd.median(),worst=z.nav.min()-1,median_buys=z.buys.median()))
    pd.DataFrame(results).to_csv(HERE/"limits.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(annual).to_csv(HERE/"annual.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(HERE/"independent_checks.csv",index=False)
    print("Verified",sum(x["rows"] for x in audit),max(x["max_error"] for x in audit))


if __name__=="__main__":main()
