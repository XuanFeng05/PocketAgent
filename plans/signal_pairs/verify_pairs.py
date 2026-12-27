"""Independent date-driven engine for the two main simulations. All outputs stay local."""
from pair_data import np,pd,Tape,OUT,BUY,SELL,BUY_C,SELL_C,VALID,BLOCK,LONG,SHORT,save_json,frame
from pair_engine import MODES


def daily(tape,lo,hi,mode,policy):
    """Day by day update, without any future signal index or search for a fill."""
    n=tape.bars.shape[0]
    side=np.zeros(n,dtype=np.int8)
    held=np.full(n,-1,int)
    px=np.ones(n,float)
    waiting=np.zeros(n,bool)
    last=np.full(n,-1,int)
    indices=np.arange(n)
    records=[]
    def settle(mask,how,j,field):
        i=indices[mask]
        if not len(i):return
        rate=field[i]/px[i]
        if how=="isolated":rate[:]=np.nan
        net=np.where(side[i]>0,rate*.999/1.001-1,.999-rate*1.001)
        records.extend(zip(i,side[i],held[i],np.full(len(i),j),[how]*len(i),net))
        side[i]=0
        waiting[i]=False
        held[i]=-1
    # Process time-major stripes without allocating another all-market data set.
    for a in range(lo+1,hi,48):
        end=min(a+48,hi)
        x=tape.bars[:,a-1:end].T.copy()
        for j in range(a,end):
            b=x[j-a+1];flag=b["flag"];sig=x[j-a]["signal"]
            wish=np.where((sig&LONG)!=0,1,np.where((sig&SHORT)!=0,-1,0))
            bad=(flag&BLOCK)!=0
            available=(flag&VALID)!=0
            last[available]=j
            was=side.copy()
            settle((side!=0)&bad,"isolated",j,b["op"])
            waiting|=(side!=0)&(wish==-side)
            can=np.where(side==1,(flag&SELL)>0,(flag&BUY)>0)
            settle(waiting&can,"closed",j,b["op"])
            permitted=(wish==MODES[mode]) if mode!="switch" else (wish!=0)
            enter=(side==0)&~bad&permitted&((was==0)|(wish==-was))
            enter&=np.where(wish==1,(flag&BUY)>0,(flag&SELL)>0)
            side[enter]=wish[enter]
            held[enter]=j;px[enter]=b["op"][enter]
            if policy=="asym":
                due=(side!=0)&~waiting&(j-held+1==np.where(side==1,20,60))
                possible=np.where(side==1,(flag&SELL_C)>0,(flag&BUY_C)>0)
                waiting|=due&~possible
                settle(due&possible,"closed",j,b["cl"])
    f=tape.bars["cl"][indices,np.maximum(last,0)]
    settle((side!=0)&(last==hi-1),"marked",hi,f)
    settle(side!=0,"stale",hi,f)
    return pd.DataFrame(records,columns="s side entry stop status net".split()).sort_values(["s","entry"]).reset_index(drop=True)


def verify():
    tape=Tape()
    lo,hi=tape.periods["full"]
    counts=0
    for rule,source in (("reverse","legs"),("asym","variants")):
        table=pd.read_parquet(OUT/(source+".parquet"),filters=[("rule","==",rule),("period","==","full")])
        for mode in MODES:
            d=daily(tape,lo,hi,mode,rule)
            g=table[table["mode"]==mode].sort_values(["s","entry"]).reset_index(drop=True)
            assert len(d)==len(g),(rule,mode,len(d),len(g))
            for k in ["s","entry","side","stop","status"]:
                if not np.array_equal(d[k],g[k]):
                    i=np.flatnonzero(d[k].to_numpy()!=g[k].to_numpy())[0]
                    raise ValueError((rule,mode,k,d.iloc[i].to_dict(),g.iloc[i].to_dict()))
            np.testing.assert_allclose(d.net,g.net,atol=1.e-11,rtol=0,equal_nan=True)
            counts+=len(g)
            print(rule,mode,len(g),"match",flush=True)
        # Independent modes must match the two sides of the switch for these rules only.
        a=table[table["mode"]!="switch"].drop(columns="mode").sort_values(["s","entry"]).reset_index(drop=True)
        b=table[table["mode"]=="switch"].drop(columns="mode").sort_values(["s","entry"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b)
    total=0
    for file in ("legs","variants"):
        ledger=pd.read_parquet(OUT/(file+".parquet"))
        for period,group in ledger.groupby("period"):
            lo,hi=tape.periods[period]
            assert (group.entry==group.signal+1).all()
            assert (group.entry<hi).all() and (group.stop<=hi).all() and (group.entry>=lo+1).all()
        assert (ledger.entry<ledger.stop).all()
        assert not ledger.duplicated(["period","rule","mode","s","entry"]).any()
        assert not ((ledger["mode"]=="long")&(ledger.side<0)).any()
        assert not ((ledger["mode"]=="short")&(ledger.side>0)).any()
        assert ((ledger.status=="isolated")==ledger.net.isna()).all()
        selected=(ledger.reason=="opposite")&(ledger.status=="closed")
        assert (ledger.loc[selected,"opposite"]<ledger.loc[selected,"stop"]).all()
        assert not (ledger.status.eq("closed")&ledger["style"].eq("mark")).any()
        total+=len(ledger)
    doses=frame("summary").query("period=='full' and rule=='reverse' and view=='marked' and mode!='switch'")
    assert sorted(doses.total.tolist())==[10278,10512]
    assert sorted(doses.closed.tolist())==[7546,8157]
    assert sorted(doses.unpriced.tolist())==[32,52]
    checks=frame("endpoint_summary")
    z=checks.query("period=='full' & option=='observed'")
    assert set(z.pairs)=={7539,8156}
    assert np.allclose(z.far-z["first"],z.delta)
    matched=frame("paired_summary")
    assert np.allclose(matched.net-matched.fixed,matched.delta)
    assert (matched.executed<=matched.triggered).all() and (matched.n>=matched.triggered).all()
    print("verified",counts,total)
    save_json("verified",dict(independent_comparisons=counts,leg_checks=total,passed=True))


if __name__=="__main__":verify()
