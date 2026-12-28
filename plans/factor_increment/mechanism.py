"""Attribution: remove one component at a time, and decompose the sell window at actual quote times."""
from rank_check import pool,rank
from increment_checks import LOW10,UPVOL
from factor_replay import *
from effects import totals,subset
from types import SimpleNamespace
from efi_stats import contrast
from pair_data import SHORT_OK

MAIN_KEYS={1:["broad","without_gate","without_discount","without_volume","discount","gate","ordinary","breadth80"],
           -1:["jump","high","both","upper","jump_open","repeat","after_upper","new_r"]}


def plans(q,x,labels,v):
    get=lambda k:v[labels.key.to_list().index(k)]==1
    flag=q.f["mask"][x.s,x.t]
    gate=get("market_dual");disc=(flag&LOW10)!=0;ordinary=(flag&UPVOL)==0
    upper=(q.flat["flag"][x.z]&BUY_C)==0
    jump=get("jump1");high=get("prior_093")
    r=get("pulse_fast")
    data={(1,"broad"):gate&disc&ordinary,(1,"without_gate"):disc&ordinary,
       (1,"without_discount"):gate&ordinary,(1,"without_volume"):gate&disc,
       (1,"discount"):disc,(1,"gate"):gate,(1,"ordinary"):ordinary,(1,"breadth80"):get("market_down"),
       (-1,"jump"):jump,(-1,"high"):high,(-1,"both"):jump&high,(-1,"upper"):upper,(-1,"jump_open"):jump&~upper,
       (-1,"repeat"):r,(-1,"after_upper"):r&upper,(-1,"new_r"):~get("menu_sell_new_r")}
    assert np.array_equal(data[1,"broad"][x.d>0],get("menu_buy_broad")[x.d>0])
    order=[SimpleNamespace(side=s,key=name,id=i,keep=1) for i,(s,name) in enumerate(data)]
    return order,np.asarray(list(data.values()),dtype="i1")


def replay_components(q,x,rules,v):
    raw=[];rows=[]
    for p in SPANS:
        part,base=batch_alt(q,p,v,rules)
        raw.extend(part)
        lo,hi=q.span(p)
        for s in SIDES:
            f,_=pool(q,x,p,s)
            for r in rules:
                if r.side!=s:continue
                flag=v[r.id,f.id.to_numpy()]>0
                for k in (1,5,10):
                    d=rank(f.signal.to_numpy()-lo,f.net.to_numpy(),f["fill"].to_numpy(),flag,k,hi-lo,
                              20 if s==1 else 60)
                    rows.append(dict(side=s,key=r.key,period=p,k=k,**d))
    save(pd.DataFrame(raw),"replay_variants");save(pd.DataFrame(rows),"variant_ranks")


def batch_alt(q,period,v,rules):
    """A separate batch which must not replace the full study's stored activation matrix."""
    legs=load_legs(period);matrix=[];bases=[]
    allowed=admit(legs,v,rules)
    taken=engine(legs,allowed,q)
    for side in SIDES:
        use=taken[:,0]&(legs.side.to_numpy()==side)&np.isfinite(legs.net.to_numpy())
        b=legs[use]
        base=path_stats(b.net.to_numpy(),b.signal.to_numpy(),b.s.to_numpy(),b.worst.to_numpy(),
                 b.days.to_numpy(),b.ratio.to_numpy(),side,b.status.to_numpy()=="closed",q.T)
        bases.append(dict(period=period,side=side,**base))
        for k,a in enumerate(rules,1):
            if a.side==side:matrix.append(evaluate(q,period,legs,taken,allowed,a,k,base))
    return matrix,bases


def mode_rows(q,x,book,rules,v):
    comparisons=[];means=[];samples=[]
    for p in SPANS:
        lo,hi=q.span(p)
        for h in [5,10,20,60]:
            ids,t,net,raw,tier,n=subset(x,book,-1,p,h)
            z=x.z[ids];s=x.s[ids]
            day=q.flat["cl"][z];opening=q.flat["op"][z+1];close=q.flat["cl"][z+1]
            plus=q.flat["op"][z+2];final=q.flat["cl"][z+h]
            available=(q.flat["flag"][z+2]&SELL)!=0
            price=(q.flat["flag"][z+1]&SHORT_OK)!=0
            upper=(q.flat["flag"][z]&BUY_C)==0
            reg=(q.stocks.board.to_numpy()[s]==2)|((q.stocks.board.to_numpy()[s]==1)&(q.days[x.t[ids]]>="2020-08-24"))
            # A positive signed simple spread below is a more favorable SELL (a lower subsequent stock return).
            for r in rules:
                if r.side!=-1:continue
                keep=v[r.id,ids]>0
                key=dict(key=r.key,period=p,horizon=h)
                if p=="test" and h==20:
                    on=era(x,q,p,h)&(x.d==-1)&(v[r.id]>0)
                    before=x.z[on]
                    samples.append(dict(**key,attempts=on.sum(),correct=keep.sum(),
                              at_limit=upper[keep].mean(),upper_board=reg[keep].mean(),
                              quote_ok=price[keep].mean(),week_open_blocked=(~q.traded(before,-1)).sum()))
                for name,sub in [("all",np.ones(len(z),bool)),("other",~upper),("upper",upper),
                                 ("main",~reg),("growth",reg),("other_main",~reg&~upper),
                                 ("other_growth",reg&~upper),("quote",price)]:
                    if not (keep&sub).any() or not (~keep&sub).any():continue
                    if p!="test" and name not in ("all","other"):continue
                    for stage,values in [("gap",opening/day-1.),("intraday",close/opening-1.),
                        ("later",final/close-1.),("close_base",final/day-1.),("open_base",final/opening-1.),
                        ("day2_open",np.divide(final,plus,out=np.ones_like(final),where=available)-1.)]:
                        mask=sub&available if stage=="day2_open" else sub
                        a=mask&keep;b=mask&~keep
                        l=totals(t[a],values[a],values[a],n)
                        m=totals(t[b],values[b],values[b],n)
                        e,_=contrast(l,m,1,h)
                        if e["days"]>0:
                            comparisons.append(dict(**key,sub=name,stage=stage,**e))
                if h in (20,60):
                    mask=available
                    a=mask&keep;b=mask&~keep
                    for name,return0 in [("at_next",final/opening-1.),("at_later",np.divide(final,plus,
                          out=np.ones_like(final),where=available)-1.)]:
                        e,_=contrast(totals(t[a],return0[a],return0[a],n),totals(t[b],return0[b],return0[b],n),1,h)
                        means.append(dict(**key,stage=name,**e))
    save(pd.DataFrame(comparisons),"sell_decomposition")
    save(pd.DataFrame(means),"delay_open")
    save(pd.DataFrame(samples),"limit_exposure")


if __name__=="__main__":
    q,x=inputs();rules,v=plans(q,x,*features())
    replay_components(q,x,rules,v)
    print("compared",len(rules),flush=True)
    mode_rows(q,x,pd.read_parquet(OUT/"alerts.parquet"),rules,v)
    print(read("sell_decomposition").query(
      "period=='test' and sub=='all' and horizon==20 and key in ['jump','upper','high']")[
         "key stage left right diff lo hi".split()].round(4).to_string(index=False))
