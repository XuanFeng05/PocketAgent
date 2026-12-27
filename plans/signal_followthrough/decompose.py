"""Additional challenges to breakeven recovery: decision jitter, carry, fees and holding length."""
from frozen import np,pd,OUT,Tape,load_batch,save,read,profit,VALID,BLOCK,FEE
from catalogue import Plan
from follow import More,all_outcomes
from simulate import summarize
from fixed_comparison import periods
from evidence import REPORT,chain_ci,aggregate


def substitute(on,x,y):
    return {k:np.where(on,x[k],y[k]) for k in x}


def timing(b,tape,actions):
    eng=More(b)
    rows=[];details=[]
    spans=periods(b,tape)
    for deadline in [10,15,20,25,30]:
        base=eng.go(Plan("ref",1,"control","",cap=deadline))
        for extra in [10,20,40]:
            cap=deadline+extra
            if cap>60:continue
            wait=eng.go(Plan("go",1,"control","",cap=cap,guard="return_to",level=0.,start=deadline))
            for lag in ([1,2,3,5] if deadline==20 else [1]):
                j=deadline-lag
                lose=(profit(1,b["c"][:,j])<=0)&b["q"][:,j]
                x=substitute(lose,wait,base)
                if deadline==20 and cap in (30,40,60) and lag==1:
                    orig=actions[f"recover0_{cap}"]
                    for k in ["days","net","mae","dd"]:
                        np.testing.assert_allclose(x[k],orig[k],atol=1e-12,rtol=0)
                for period in ("full","old","early","middle","late","test"):
                    use=spans[period]
                    rows.append(dict(period=period,deadline=deadline,cap=cap,decision=j,lag=lag,**summarize(b,x,base,use)))
    save(pd.DataFrame(rows),"jitter")
    for cap in [40,60]:
        y=actions[f"recover0_{cap}"];ref=actions["L20"]
        eligible=~b.opp[:,1:20].any(1)&b["q"][:,19]
        decision=profit(1,b["c"][:,19])
        choose=eligible&(decision<=0)
        data={
         "all":np.ones(b.n,bool),"kept":choose,"untouched":~choose,"extended":y["days"]>ref["days"],
         "mild":choose&(decision>=-.05),"medium":choose&(decision>=-.10)&(decision<-.05),
         "deep":choose&(decision>=-.20)&(decision<-.10),"worst":choose&(decision<-.20),
         "already20":choose&(ref["net"]>=0),"miss20":choose&(ref["net"]<0),
         "reached":choose&(y["reason"]==3),"still":choose&(y["reason"]==0),
         "opposite":choose&(y["reason"]==1),
         "clean":choose&b.df.metadata.to_numpy()&~b.df.jump60.to_numpy()&b["q"][:,60]
        }
        for span,test in spans.items():
            for name,part in data.items():
                idx=test&part
                if not idx.any():continue
                v=y["net"][idx]
                r=ref["net"][idx]
                delta=v-r
                details.append(dict(period=span,cap=cap,bucket=name,n=len(v),dates=len(np.unique(b["t"][idx])),
                             ret=v.mean(),base_ret=r.mean(),base_win=(r>1e-12).mean(),win=(v>1e-12).mean(),
                             delta=delta.mean(),impact=delta.sum()/test.sum(),
                             best=v.max(),worst=v.min(),med=np.median(v),loss20=(v<=-.20).mean(),
                             base_loss20=(r<=-.20).mean(),added=(y["days"][idx].astype(float)-ref["days"][idx]).mean(),
                             saved=((r<0)&(v>0)).sum(),worse=((r>0)&(v<0)).sum()))
    save(pd.DataFrame(details),"recovery_buckets")


def sources(tape):
    record=pd.read_parquet(OUT/"replay.parquet")
    rows=[];gaps=[];examples=[]
    for key in ["recover0_60","recover0_40","keep_under_40","keep_recent_high_60","L40","until_26","sprofit20",
                "net20_40","net20_50","net15_60","clock_high_20","admit_notdual"]:
        a=record[(record.period=="full")&(record.key==key)].copy()
        side=int(a.side.iloc[0])
        refkey="L20" if side==1 else "S60"
        b=record[(record.period=="full")&(record.key==refkey)].copy()
        m=a.merge(b,on=["s","signal","entry"],how="outer",suffixes=("","_base"),indicator=True,validate="one_to_one")
        same=m._merge=="both"
        matched=m[same&m.net.notna()&m.net_base.notna()].copy()
        def group_row(sub,tag):
            v=sub.net.dropna()
            if not len(v):return
            rows.append(dict(key=key,side=side,bucket=tag,n=len(v),ret=v.mean(),
                win=(v>1e-12).mean(),med=v.median(),loss20=(v<=-.20).mean(),mean_days=sub.days.mean(),
                worst=v.min(),best=v.max(),deep=(v<=-1.).sum()))
        group_row(a,"all")
        group_row(a[a.status=="closed"],"closed")
        group_row(a[a.status.isin(["stale","marked"])],"marked")
        group_row(a[a.extend],"extension")
        group_row(a[~a.extend],"no_extension")
        group_row(a[a.extend&(a.reason=="time")&(a.status=="closed")],"expired_extension")
        group_row(a[(a.reason=="guard")&(a.status=="closed")],"guard_filled")
        group_row(a[(a.reason=="protect")&(a.status=="closed")],"stop_filled")
        group_row(a[(a.reason=="take")&(a.status=="closed")],"profit_filled")
        unique=m.loc[m._merge.eq("right_only")&m.net_base.notna(),"net_base"]
        added=m.loc[m._merge.eq("left_only")&m.net.notna(),"net"]
        gaps.append(dict(key=key,base=refkey,both=len(matched),missed=len(unique),extra=len(added),
            missed_net=unique.mean(),extra_net=added.mean(),delta=(matched.net-matched.net_base).mean(),
            matched=matched.net.mean(),base_net=matched.net_base.mean(),total=a.net.sum()-b.net.sum(),
            changes=(matched.net-matched.net_base).sum(),missed_total=unique.sum(),added_total=added.sum()))
        if key in ("recover0_60","net20_40","sprofit20"):
            matched["delta"]=matched.net-matched.net_base
            valid=(matched.jump==0)&(matched.jump_base==0)&(matched.status=="closed")&(matched.status_base=="closed")
            eligible=matched[valid&tape.symbols.metadata.to_numpy()[matched.s]].copy()
            for k,g in (("improved",eligible.nlargest(5,"delta")),("worsened",eligible.nsmallest(5,"delta"))):
                for r in g.itertuples():
                    examples.append(dict(key=key,effect=k,s=r.s,symbol=tape.symbols.symbol.iat[r.s],
                        name=tape.symbols.name.iat[r.s],date=tape.days[r.signal],entry=tape.days[r.entry],
                        initial_exit=tape.days[int(r.mark_base)],new_exit=tape.days[int(r.mark)],base=r.net_base,
                        ret=r.net,delta=r.delta,days=r.days,reason=r.reason))
    save(pd.DataFrame(examples),"examples")
    save(pd.DataFrame(rows),"live_buckets")
    save(pd.DataFrame(gaps),"opportunity")


def placebo_bands(tape):
    d=pd.read_parquet(OUT/"wait_attribution.parquet").merge(pd.read_parquet(OUT/"fixed.parquet",
                columns=["uid","signal"]),on="uid",validate="many_to_one")
    rows=[]
    for period in ["full","old","late","recent","test"]:
        start,end=tape.periods[period] if period!="test" else (tape.periods["middle"][0],tape.periods["full"][1])
        view=d[(d.signal>=start)&(d.signal+60<end)]
        for key,g in view.groupby("key"):
            blocks=aggregate(g.signal.to_numpy(),[g.selection,g.random_effect,g.increment],start,end-60)
            ci,trials=chain_ci(blocks,120)
            rows.append(dict(period=period,key=key,delta=g.selection.mean(),low=ci[0,0],high=ci[1,0],
                    carry_low=ci[0,1],carry_high=ci[1,1],total_low=ci[0,2],total_high=ci[1,2],trials=trials))
    save(pd.DataFrame(rows),"random_ci")


def main():
    tape=Tape()
    b=load_batch(1);arr=all_outcomes(1)
    timing(b,tape,arr)
    sources(tape)
    placebo_bands(tape)
    print(read("recovery_buckets").query("cap==60 & period=='full'")[
        ["bucket","n","base_ret","ret","win","delta","impact","loss20","saved","worse"]].round(5).to_string(index=False))


if __name__=="__main__":main()
