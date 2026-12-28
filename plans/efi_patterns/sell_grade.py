"""Separate time, tier and volume grade; assess strength of declines and proximity to highs."""
from force_bench import *
from sell_clock import grade_clock,throttle,load_sets
from force_match import grids,att
from landmarks import Frame
from force_clusters import daily


def score(q,a,b,x,sets):
    z,all_grades,kind,loc=grade_clock(q,a,b,sets)
    rows=[];summary=[];near=[]
    for period in ("test","early","late","middle","full","old"):
        lo,hi=q.span(period)
        use=(all_grades>=0)&(z%q.T>=lo)&(z%q.T<hi)
        zz=z[use];grade=all_grades[use];tier=kind[use]
        unique=np.isin(zz,throttle(zz,q.T,20,maximum=0,window=20))
        r=a[loc[use]];v=b[loc[use]];feat=x[loc[use]]
        assert np.array_equal(zz,r["s"].astype(int)*q.T+r["t"])
        f=Frame(q,period,-1)
        scopes={"all":np.ones(len(grade),bool),"original":tier==1,"short":tier==2,"continuing":tier==3,
                "thin":unique}
        labels={"normal":grade==0,"first":grade==1,"repeat":grade==2,"all":grade>=0,"volume":grade>=1}
        near_state=np.full(len(r),-1,dtype="i1")
        ok=(r["t"]>=f.left)&(r["t"]<f.right)
        near_state[ok]=f.match(zz[ok])>=0
        for scope,m in scopes.items():
            for name,sel in labels.items():
                result=f.score(zz[sel&m])
                near.append(dict(period=period,scope=scope,group=name,**result))
        if period=="full":
            s=r["s"].astype(int);t=r["t"].astype(int)
            table=pd.DataFrame({"证券":q.stocks.symbol.to_numpy()[s],"名称":q.stocks.name.to_numpy()[s],
                "提示日":q.days[t],"来源":np.array(["原始","短期补报","有条件延长"])[tier-1],
                "量能":np.array(["普通","首次两倍","重复两倍"])[grade],"量比":v["vol"],
                "此前20日放量次数":v["v_time20"],"EFI2万元":feat["a"]/1.e4,
                "EFI2方向":np.where(r["code"]>0,"水下",np.where(r["code"]<0,"水上","零")),
                "EFI2接近零轴":abs(r["code"])>=2,"连续两日且减半":abs(r["code"])==4,
                "近局部高点":np.where(near_state<0,"未评分",np.where(near_state==1,"是","否"))})
            for j,h in enumerate(H):
                table[f"第{h}日后股价涨跌幅"]=np.where(clock(r,-1,j,hi),r["ret"][:,j],np.nan)
            save(table,"卖点量能与后续表现")
        del f
        for j,h in enumerate(H):
            live=clock(r,-1,j,hi);n=hi-lo-h
            t=r["t"].astype(int)-lo
            val=r["ret"][:,j]
            for scope,m in scopes.items():
                meta=dict(period=period,horizon=h,scope=scope)
                where=live&m
                for name,sel in labels.items():
                    u=where&sel
                    if not u.any():continue
                    yy=val[u]
                    dt=daily(t[u],yy,n)
                    good=dt[:,0]>0
                    means=(dt[good,1:]/dt[good,0,None]).mean(0)
                    summary.append(dict(**meta,group=name,n=len(yy),days=good.sum(),mean=yy.mean(),median=np.median(yy),
                         down=(yy< -1.e-12).mean(),up=(yy>1.e-12).mean(),gain10=(yy>=.1).mean(),
                         loss10=(yy<=-.1).mean(),p95=np.quantile(yy,.95),p05=np.quantile(yy,.05),
                         date_mean=means[0],date_loss=means[1],date_gain=means[2],date_up=means[3]))
                for key,left,right in [("volume","volume","normal"),("repeat","repeat","normal"),
                                        ("timing","repeat","first"),("first","first","normal")]:
                    l=labels[left]&where;rr=labels[right]&where
                    if not l.any() or not rr.any():continue
                    g=daily(t[l],val[l],n);o=daily(t[rr],val[rr],n)
                    for col,metric in ((1,"ret"),(2,"loss"),(3,"gain"),(4,"up")):
                        result,_=contrast(g,o,col,h)
                        rows.append(dict(**meta,key=key,metric=metric,method="day",**result))
                    if h!=20 or scope!="all":continue
                    ids=l|rr
                    level=tier[ids]-1
                    blocks=grids(q,r[ids],feat[ids],v[ids])
                    controls={"tier":[(level,3)],"tier_move":[(level,3)]+blocks["move"],
                          "tier_coarse":[(level,3),(np.searchsorted([0,.05,.09],r["move"][ids]),4),
                               (np.searchsorted([.1,.2,.3],r["d"][ids]),4)]}
                    for method,fields in controls.items():
                        g,o=att(t[ids],val[ids],n,l[ids],fields)
                        for col,metric in [(1,"ret"),(2,"up")]:
                            result,_=contrast(g,o,col,h)
                            rows.append(dict(**meta,key=key,metric=metric,method=method,
                                             coverage=g[:,0].sum()/l.sum(),**result))
        print(period,len(summary),flush=True)
    data=pd.DataFrame(rows)
    save(pd.DataFrame(summary),"grades")
    save(pd.DataFrame(near),"grade_pivots")
    save(data,"grade_contrasts")
    print(data.query("scope=='all' and period=='test' and horizon==20 and metric=='ret'")[
        "key method days left_n coverage diff lo hi".split()].round(4).to_string(index=False))


if __name__=="__main__":score(Study(),events(),bench(),lab(),load_sets(True,True,True))
