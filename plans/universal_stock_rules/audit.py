"""Independent price/ledger checks, coverage, families with censoring and difficult counterexamples."""
import json
import numpy as np
import pandas as pd
from market import HERE,OUT,J,loadpan,dump,make
from old_data import HIST,load
from independent import inputs,simulate
from pairs import CASES
from run import describe

def main():
    evidence=[];rolling=[];full=[];annual=[];examples=[];cross=[]
    names,dates,p=loadpan("all")
    for tag,old in [("early","early"),("main","four_years"),("screen","screen_year")]:
        x=pd.read_parquet(OUT/f"{tag}.parquet")
        archive=pd.read_csv(J/"stock_indicator_replay"/(old+"_stocks.csv"))
        a=x[x.rule.isin(["ma60","macd"])&x.anchor.notna()].copy();a["rule"]=a.rule.replace({"ma60":"long_ma"});a["mode"]=a["mode"].map({0:1,1:2,2:3})
        b=archive[archive.rule.isin(["long_ma","macd"])&archive["mode"].isin([1,2,3])]
        pair=a.merge(b,on=["symbol","rule","mode"]);assert len(pair)==len(a)==len(b)
        err=max((pair.nav_x-pair.nav_y).abs().max(),(pair.mdd_x-pair.mdd_y).abs().max());assert err<1e-9,(tag,err)
        assert (pair.buys_x==pair.buys_y).all() and (pair.sells_x==pair.sells_y).all()
        evidence.append(dict(test="archived original rules",period=tag,rows=len(pair),max_error=err))
    oldsy,oldd,oldp=load();ix=oldd.get_indexer(dates[:dates.searchsorted("2014")])
    errors=[];pairs=0
    for j,s in enumerate(oldsy):
        if s not in names:continue
        c=p["close"][np.flatnonzero(names==s)[0],:len(ix)];z=oldp["close"][j,ix]
        ok=np.isfinite(c[1:])&np.isfinite(z[1:])&np.isfinite(c[:-1])&np.isfinite(z[:-1])
        if ok.any():
            errors.append(np.max(abs(c[1:][ok]/c[:-1][ok]-z[1:][ok]/z[:-1][ok])));pairs+=ok.sum()
    assert max(errors)<1e-9
    evidence.append(dict(test="independent archive 2011–2013 daily returns",rows=int(pairs),max_error=max(errors)))
    for source,periods in [("recent",["early","main","continuous","screen","extension"]),("old",["old"]),("reserved",["reserved"])]:
        folder=OUT/"reserved" if source=="reserved" else HIST
        inp=inputs(source!="recent","ten",folder)
        for tag in periods:
            a,b,y=CASES.get(tag,("1997","2003-12-31",7))
            ref=pd.read_parquet(OUT/f"pair_{tag}.parquet");wallet=pd.read_parquet(OUT/f"wallet_{tag}.parquet")
            hold=pd.read_parquet(OUT/f"{tag}.parquet")
            for m,fee,stress in [(0,.001,False),(1,.002,False),(2,.001,True)]:
                d=simulate(inp,a,b,fee,stress,rich=False)
                z=pd.concat([ref[ref.rule.isin(["post10","wash_target","pair_post10"])],wallet[wallet.rule=="post10_wallet"]])
                z=z[z["mode"]==m].copy();z["rule"]=z.rule.map({"post10":"spring","wash_target":"panic","pair_post10":"pair","post10_wallet":"wallet"})
                both=d.merge(z,on=["symbol","rule"],suffixes=("","_orig"))
                err=max((both.nav-both.nav_orig).abs().max(),(both.mdd-both.mdd_orig).abs().max())
                assert err<1e-9 and (both.buys==both.buys_orig).all() and (both.exposed==both.exposed_orig).all()
                evidence.append(dict(test="post10 independent NAV, trades, position days",period=tag,mode=m,rows=len(both),max_error=err))
            d=ref[(ref["mode"]==0)&(ref.rule=="pair_post10")].copy()
            d=d.join(hold[hold["mode"].eq(0)&hold.rule.eq("hold")].set_index("symbol").nav.rename("hold_nav"),on="symbol")
            c=d[d.start_ready==1];cross.append(c.set_index("symbol").nav.rename(tag))
            examples.extend(dict(period=tag,symbol=r.symbol,net=r.nav-1,mdd=r.mdd,buys=r.buys,days_exposed=r.exposed,
                                 reason="ordinary coverage") for r in c[c.quoted>=int(.95*(inp[1].searchsorted(pd.Timestamp(b),side="right")-inp[1].searchsorted(pd.Timestamp(a))))].nsmallest(2,"nav").itertuples())
            if len(d[d.symbol=="002290.SZ"]):
                r=d[d.symbol=="002290.SZ"].iloc[0];examples.append(dict(period=tag,symbol=r.symbol,net=r.nav-1,mdd=r.mdd,buys=r.buys,days_exposed=r.exposed,reason="previous example"))
            for sample,z in [("all_files",d),("observed",d[d.quoted>0]),("inception",c),("later",d[(d.start_ready==0)&d.anchor.notna()])]:
                if len(z):full.append(dict(period=tag,sample=sample,**describe(z,y)))
        first,last=(1997,2003) if source=="reserved" else (2004,2013) if source=="old" else (2014,2026)
        for yr in range(first,last+1):
            d=simulate(inp,str(yr),str(yr)+"-12-31",rich=False)
            z=d[(d.rule=="pair")&d.start_ready]
            annual.append(dict(year=yr,n=len(z),positive=int((z.nav>1+1e-10).sum()),loss=int((z.nav<1-1e-10).sum()),
                flat=int((z.buys==0).sum()),median=z.nav.median()-1,positive_rate=z.nav.gt(1+1e-10).mean(),worst=z.nav.min()-1,
                mdd=z.mdd.median(),q90_mdd=z.mdd.quantile(.9)))
    joined=pd.concat(cross,axis=1);cs=[]
    for periods in [["early","main"],["old","early","main"],["old","early","main","extension"],
                    ["reserved","old","early","main","extension"]]:
        m=joined[periods].dropna();cs.append(dict(periods=" + ".join(periods),n=len(m),all_positive=int((m>1+1e-10).all(axis=1).sum()),rate=(m>1+1e-10).all(axis=1).mean()))
    pd.DataFrame(full).to_csv(HERE/"primary_coverage.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(annual).to_csv(HERE/"primary_years.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(cs).to_csv(HERE/"primary_same_names.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(examples).to_csv(HERE/"primary_cases.csv",index=False,encoding="utf-8-sig")
    dump(HERE/"validation.json",evidence);print("verified",sum(r["rows"] for r in evidence),"max absolute error",max(r["max_error"] for r in evidence))


if __name__=="__main__":main()
