"""Post-selection transfer, price-limit, overlap and attribution checks on fixed prompts."""
from effects import *
from stress import selected_rules
from pair_data import SHORT_OK
from turns import LOW10,UPVOL
from efi_stats import contrast


def cross(q,x,labels,v):
    book=pd.read_parquet(OUT/"alerts.parquet");lookup=labels.key.tolist()
    overlap=[];parts=[];details=[];robust=[];cycles=[];board=[];mark=[]
    focus={1:["menu_buy_broad","market_down","market_dual","prior_022","amount_shock","origin_original","menu_buy_far_calm"],
         -1:["prior_093","jump1","menu_sell_latest_sideline","pulse_fast","menu_sell_new_r","menu_sell_near_r",
             "menu_sell_new5_r","menu_sell_v_rsi","amount_two"]}
    keep={(a.side,a.key):a.keep for a in selected_rules()}
    for key in ("menu_buy_far_calm",):keep[1,key]=1
    for side in SIDES:
        for horizon in [20,60]:
            for p in ["test","early","late","middle","old"]:
                lo,hi=q.span(p);n=hi-lo-horizon
                ids,t,net,raw,tier,_=subset(x,book,side,p,horizon)
                z=x.z[ids];sym=x.s[ids];st=x.t[ids]
                control=book.iloc[ids]["locked"+str(horizon)].to_numpy()
                money=q.f["vol"][sym,st]
                mv=q.f["move"][sym,st]
                sector=q.stocks.board.to_numpy()[sym]
                limit20=(sector==2)|((sector==1)&(q.days[st]>="2020-08-24"))
                reach=(q.flat["flag"][z]&BUY_C)==0
                next_both=(q.flat["flag"][z+1]&(BUY|SELL))==(BUY|SELL)
                next_price=(q.flat["flag"][z+1]&SHORT_OK)!=0
                qtag=q.stocks.metadata.to_numpy()[sym]
                hist=q.flat["flag"][z]
                unsafe=~qtag|control|(hist&JUMP!=0)|~next_both
                for g in range(1,horizon+1):unsafe|=(q.flat["flag"][z+g]&JUMP)!=0
                base=dict(side=side,horizon=horizon,period=p)
                flags={k:v[lookup.index(k),ids] for k in focus[side]}
                known={k:a>=0 for k,a in flags.items()}
                chosen={k:flags[k]==keep[side,k] for k in flags}
                if side==1:
                    real=(q.f["mask"][sym,st]&LOW10)!=0
                    vol=(q.f["mask"][sym,st]&UPVOL)==0
                    gate=chosen["market_dual"]
                    assert np.array_equal(chosen["menu_buy_broad"],gate&real&vol)
                    triple=gate.astype(int)*4+real.astype(int)*2+vol.astype(int)
                    for g in range(8):
                        pick=triple==g
                        if not pick.any():continue
                        tab=totals(t[pick],net[pick],raw[pick],n)
                        parts.append(dict(**base,gate=g//4,discount=(g%4)//2,ordinary=g%2,n=pick.sum(),
                            dates=np.sum(tab[:,0]>0),win=(net[pick]>1e-12).mean(),avg=net[pick].mean(),
                            date=np.nanmean(safe(tab[:,1],tab[:,0]))))
                if side==-1:
                    for k in [0,1]:
                        for j in [0,1]:
                            for i in [0,1]:
                                take=(chosen["jump1"]==k)&(chosen["prior_093"]==j)&(chosen["pulse_fast"]==i)
                                if not take.any():continue
                                tab=totals(t[take],net[take],raw[take],n)
                                board.append(dict(**base,up=k,high=j,repeat=i,n=take.sum(),
                                   dates=np.sum(tab[:,0]>0),win=(net[take]>1.e-12).mean(),net=net[take].mean(),
                                   date=np.nanmean(safe(tab[:,1],tab[:,0])),price=raw[take].mean(),
                                   large=(raw[take]>=.1).mean(),upper=reach[take].mean()))
                if p!="test":continue
                for key in flags:
                    allow=known[key];pick=chosen[key]
                    for other in flags:
                        if other==key:continue
                        common=allow&known[other]
                        right=chosen[other]
                        joint=pick&right
                        n_union=((pick|right)&common).sum()
                        if not n_union:continue
                        both=(joint&common).sum()
                        overlap.append(dict(**base,key=key,other=other,n=common.sum(),intersection=both,
                             kept=pick[common].sum(),other_kept=right[common].sum(),
                             jaccard=both/n_union,within=both/max(1,pick[common].sum())))
                        for when in [True,False]:
                            sample=common&(right==when)
                            a=totals(t[sample&pick],net[sample&pick],raw[sample&pick],n)
                            b=totals(t[sample&~pick],net[sample&~pick],raw[sample&~pick],n)
                            res,_=contrast(a,b,1,horizon)
                            if res["days"]>=2:details.append(dict(**base,key=key,other=other,other_held=when,**res))
                    t0=x.z[x.subset(side,p)]
                    thin=np.isin(z,throttle(t0,q.T,horizon,maximum=0,window=horizon))
                    modes={"normal":allow,"strict":allow&~unsafe,
                        "unrestricted_close":allow&~reach,"main":allow&~limit20,"growth":allow&limit20,
                        "next_open":allow&next_both,"short_price":allow&next_price,
                        "thin":allow&thin,"original":allow&(tier==0),"short":allow&(tier==1),
                        "extend":allow&(tier==2),"new_run":allow&(x.rank[ids]==1),"repeat":allow&(x.rank[ids]>1)}
                    for name,select in modes.items():
                        if side==1 and name in ("short_price","unrestricted_close"):continue
                        if key.startswith("market_"):continue
                        a=totals(t[select&pick],net[select&pick],raw[select&pick],n)
                        b=totals(t[select&~pick],net[select&~pick],raw[select&~pick],n)
                        for j,label in [(1,"ret"),(2,"win")]:
                            e,series=contrast(a,b,j,horizon,name in ("normal","strict","thin"))
                            if e["days"]<2:continue
                            robust.append(dict(**base,key=key,mode=name,metric=label,**e))
                    if key.startswith("market_"):continue
                    # Daily paired spread with the 1% most extreme returns limited.
                    clip=np.clip(net,*np.quantile(net,[.01,.99]))
                    for tag,field in [("trim",clip),("fees30",profit(side,1+raw,.003))]:
                        a=totals(t[allow&pick],field[allow&pick],raw[allow&pick],n)
                        b=totals(t[allow&~pick],field[allow&~pick],raw[allow&~pick],n)
                        e,_=contrast(a,b,1,horizon)
                        robust.append(dict(**base,key=key,mode=tag,metric="ret",**e))
                    a=totals(t[allow&pick],net[allow&pick],raw[allow&pick],n)
                    b=totals(t[allow&~pick],net[allow&~pick],raw[allow&~pick],n)
                    diff=safe(a[:,1],a[:,0])-safe(b[:,1],b[:,0])
                    live=np.isfinite(diff);at=np.flatnonzero(live);year=q.years[lo:hi-horizon]
                    if not live.any():continue
                    for y in np.unique(year[at]):
                        dates=live&(year==y)
                        cycles.append(dict(**base,key=key,year=y,dates=int(dates.sum()),lift=diff[dates].mean(),
                                 non_year=diff[live&~dates].mean()))
                    z1=np.flatnonzero(live)
                    k=np.r_[0,(np.diff(z1)>20).cumsum()]
                    chunks_=np.bincount(k,weights=diff[live])/np.bincount(k)
                    mark.append(dict(**base,key=key,dates=len(z1),episodes=len(chunks_),
                       effective=(chunks_>0).sum(),mean=chunks_.mean(),median=np.median(chunks_)))
            print(side,horizon,flush=True)
    for name,r in [("overlap",overlap),("components",parts),("pair_checks",details),("robust",robust),
         ("by_signal_year",cycles),("clusters",mark),("sell_cells",board)]:
        save(pd.DataFrame(r),name)
    print(pd.DataFrame(robust).query("metric=='ret' and horizon==20 and mode in ['normal','unrestricted_close','main','growth','thin'] and key in ['jump1','prior_093','menu_buy_broad']")[
        "side key mode days left_n right_n diff lo hi".split()].round(5).to_string(index=False))


if __name__=="__main__":
    q,x=inputs();cross(q,x,*features())
