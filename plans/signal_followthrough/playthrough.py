"""Independent event-time replay for representative decisions; no reusing an occupied slot."""
from frozen import (np,pd,Tape,OUT,PAIR,data,MODES,save,read,VALID,LONG,SHORT,HOT,
                    BUY,SELL,SHORT_OK,BLOCK,FEE,profit,load_batch)
from follow import CAT as INITIAL,all_outcomes,More
from catalogue import Plan
from pair_engine import Path,close_leg,next_item
from pair_study import measures
import time

LIVE={1:["L20","L40","L60","until_26","keep_recent_high_60","lost26_trend_40",
         "keep_under_40","keep_under_60","long_soft10_40","recover0_30","L30","until_35","r25_45","r30_50","r30_60","r35_55",
         "recover0_40","recover0_60","recover5_40","recover5_60","recover10_40"],
     -1:["S60","S20","S40","clock_lose_20","clock_high_20","combine10_30","admit_notdual",
          "sprofit10","sprofit15","sprofit20","sprofit30","cstop30","net15_60","net20_40","net20_50",
          "net20_60","net20_70","screen_notdual_50"]}


EXTENDED={f"r{j}_{k}":Plan(f"r{j}_{k}",1,"length",f"第 {j-1} 日未盈利则延至最多 {k} 日，回本次开退",
                            test="under",when=j-1,cap=k,guard="return_to",start=j) for j,k in [(25,45),(30,50),(30,60),(35,55)]}
CAT={**INITIAL,**EXTENDED}


def logic_inputs(tape):
    source=data()
    above=np.zeros(tape.bars.shape,bool)
    for t in range(0,source.end,96):
        price=source.bar[t:t+96]
        above[:,t:t+96]=((price["d"]>=0)&(price["op"]>0)).T
    np.save(OUT/"above.npy",above)
    return above


def ma13(v):
    data=np.where((v.flags&VALID)>0,v.c,np.nan)
    start=0;ema=np.full(len(data),np.nan)
    bad=(v.flags&BLOCK)>0
    for stop in np.r_[np.flatnonzero(bad&~np.r_[bad[1:],False])+1,len(data)]:
        if start<stop:
            ema[start:stop]=pd.Series(data[start:stop]).ewm(span=13,adjust=False,ignore_na=True).mean()
        start=stop
    return ema


def sell_signal(v,level,e,hi,p,ema):
    """Return first requested sale, using electronic-market day indices, not sample-relative labels."""
    exit_limit=p.cap
    opp=next_item(v.raw[SHORT],e,hi)
    if p.test:
        check=e+p.when-1
        if check>=hi:return hi,False,"waiting",False
        if opp<check+1:return opp+1,False,"opposite",False
        live=bool(v.flags[check]&VALID)
        price=v.c[check]/v.o[e]
        ret=profit(1,price)
        if p.test=="recent_high":
            # Match the market-day clock: on a missing D15 quote the D15
            # valuation is its last observed price. D19 itself must be quoted.
            first=v.trading.searchsorted(check-4,side="right")-1
            last=v.trading.searchsorted(check,side="right")
            allow=live and v.c[check]>=v.c[v.trading[first:last]].max()
        elif p.test=="trend":allow=live and level[check] and ema[check]>ema[check-5]
        elif p.test=="under":allow=live and ret<=0
        elif p.test=="soft10":allow=live and -.10<=ret<=0
        else:raise KeyError(p.test)
        if not allow:exit_limit=p.when+1
    extended=bool(p.test and exit_limit>p.when+1)
    timeout=e+exit_limit-1
    first=opp;why="opposite"
    if extended and p.guard:
        lo=e+p.when;end=min(timeout,opp,hi)
        if lo<end:
            if p.guard=="return_to":hit=profit(1,v.c[lo:end]/v.o[e])>=p.level
            elif p.guard=="lost26":hit=~level[lo:end]
            else:raise KeyError(p.guard)
            z=np.flatnonzero(hit&((v.flags[lo:end]&VALID)>0))
            if len(z):first=lo+int(z[0]);why="guard"
    if first<min(timeout,hi):return first+1,False,why,extended
    if timeout<hi:return timeout,True,"time",extended
    return hi,False,"waiting",extended


def cover_signal(v,level,e,hi,p):
    timeout=e+p.cap-1
    first=next_item(v.raw[LONG],e,hi)
    why="opposite"
    if p.when:
        j=e+p.when-1
        if j<min(first,timeout,hi) and v.flags[j]&VALID:
            if p.test=="lose":test=profit(-1,v.c[j]/v.o[e])<=0
            elif p.test=="high":test=bool(level[j])
            else:raise KeyError(p.test)
            if test:first=j;why="review"
    if p.guard and e<min(first,timeout,hi):
        end=min(first,timeout,hi)
        rel=v.c[e:end]/v.o[e]
        if p.guard=="profit":hit=rel<=1.-p.level
        elif p.guard=="close_stop":hit=rel>=1.+p.level
        elif p.guard in ("screen_band","two_sided"):
            target=int(p.test[4:])*.01 if p.guard=="two_sided" else .20
            hit=(rel>=1+p.level)|(rel<=1-target)
        else:raise KeyError(p.guard)
        z=np.flatnonzero(hit&((v.flags[e:end]&VALID)>0))
        if len(z):first=e+int(z[0]);why="take" if rel[z[0]]<1 else "protect"
    if first<min(timeout,hi):return first+1,False,why,False
    if timeout<hi:return timeout,True,"time",False
    return hi,False,"waiting",False


def replay(v,sid,lo,hi,level,ema,key,prices=False):
    p=CAT[key];side=p.side
    signals=v.raw[LONG if side==1 else SHORT]
    start=lo;records=[]
    for t in signals:
        if t<start:continue
        e=int(t)+1
        if e>=hi:break
        if p.group=="screen" and (v.sign[t]&HOT):continue
        if not v.flags[e]&(BUY if side==1 else SELL):continue
        if prices and side<0 and not v.flags[e]&SHORT_OK:continue
        due,cl,cause,extend=sell_signal(v,level,e,hi,p,ema) if side==1 else cover_signal(v,level,e,hi,p)
        z=close_leg(v,e,side,hi,due,cl,cause,due-1)
        stop,mark,status,style,ratio,net,days,blocked,wait,stale,jump=z
        records.append((key,side,sid,t,e,stop,mark,status,style,cause,extend,ratio,net,days,blocked,wait,stale,jump))
        # A new signal can be considered at the close of the exit day.
        start=stop
    return records


COLS="key side s signal entry stop mark status style reason extend ratio net days blocked wait stale jump".split()


def paired_check(tape,df):
    # Independent per-symbol engine must reproduce all chronological baseline trades.
    original=pd.read_parquet(OUT/"original.parquet")
    for side,key in [(1,"L20"),(-1,"S60")]:
        left=df[(df.side==side)&df.key.eq(key)].sort_values(["entry","s"])
        right=original[original.side==side].sort_values(["entry","s"])
        for k in ["entry","s","stop","mark","style","status","days"]:
            assert np.array_equal(left[k],right[k]),(side,k)
        np.testing.assert_allclose(left.net,right.net,rtol=0,atol=1.e-11,equal_nan=True)
    verified=0
    for side in (1,-1):
        b=load_batch(side)
        arr=all_outcomes(side)
        if side==1:
            from length_check import strategy
            agent=More(b)
            for name,r in EXTENDED.items():
                d=r.when+1
                ctrl=agent.go(Plan("t",1,"control","",cap=d))
                arr[name]=strategy(b,agent,ctrl,d,r.cap)[0]
        for key in LIVE[side]:
            q=df[df.key==key]
            m=q.merge(b.df[["s","entry"]].assign(ix=np.arange(b.n)),on=["s","entry"],validate="one_to_one")
            i=m.ix.to_numpy()
            # A blocked order still waiting at 60 may later obtain a real fill in the replay.
            j=~arr[key]["marked"][i]
            np.testing.assert_allclose(m.net.to_numpy()[j],arr[key]["net"][i[j]],atol=1.e-10,rtol=0)
            assert np.array_equal(m.days.to_numpy()[j],arr[key]["days"][i[j]]),(key,len(i))
            verified+=int(j.sum())
    return verified


def summary(tape,df):
    out=[]
    for (period,key),g in df.groupby(["period","key"]):
        base_name="L20" if g.side.iat[0]==1 else "S60"
        base=df[(df.period==period)&(df.key==base_name)]
        x=set(zip(g.s,g.entry))
        y=set(zip(base.s,base.entry))
        for scope in ("marked","closed"):
            a=g[g.net.notna() if scope=="marked" else g.status.eq("closed")]
            field=dict(period=period,key=key,side=int(g.side.iat[0]),view=scope,
             opened=len(g),closed=int(g.status.eq("closed").sum()),
             live=int(g.status.isin(["stale","marked"]).sum()),isolated=int(g.net.isna().sum()),
             extra=len(x-y),missed=len(y-x),changed=int(g.extend.sum()),days_total=int(a.days.sum()),
             forced=int(a.reason.isin(["review","protect","take","guard"]).sum()))
            out.append(dict(**field,**measures(a.rename(columns={"blocked":"stuck"}).assign(repeat=0))))
    return pd.DataFrame(out)


def main():
    tape=Tape();above=logic_inputs(tape)
    rows=[];ask=[]
    t0=time.monotonic()
    for sid,quotes in enumerate(tape.bars):
        v=Path(quotes)
        if not len(v.raw[LONG]) and not len(v.raw[SHORT]):continue
        ema=ma13(v);level=above[sid]
        for period in ("full","old"):
            lo,hi=tape.periods[period]
            for side in (1,-1):
                for key in LIVE[side]:
                    records=replay(v,sid,lo,hi,level,ema,key)
                    rows.extend((period,*r) for r in records)
                    if period=="full" and key in ("S60","net20_40","sprofit20","net15_60","clock_high_20"):
                        ask.extend((period,*r) for r in replay(v,sid,lo,hi,level,ema,key,True))
        if sid%1200==0:print("replay",sid,len(rows),round(time.monotonic()-t0,1),flush=True)
    df=pd.DataFrame.from_records(rows,columns=["period"]+COLS)
    stricter=pd.DataFrame.from_records(ask,columns=["period"]+COLS)
    del rows,ask
    df.to_parquet(OUT/"replay.parquet",index=False)
    n=paired_check(tape,df)
    print("reconciled",n,flush=True)
    d=summary(tape,df)
    save(d,"replay")
    save(summary(tape,stricter),"ask")
    print(d.query("period=='full' and view=='marked' and key in ['L20','L40','recover0_60','keep_under_40','S60','sprofit20','net20_40']")[
        ["key","opened","n","extra","missed","win","net","mean_days","loss20","blown"]].round(5).to_string(index=False))


if __name__=="__main__":main()
