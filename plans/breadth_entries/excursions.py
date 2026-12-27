"""Describe potential and adverse moves, including ambiguous daily OHLC order. No exits."""
from archive import Market,np,pd,HORIZONS,OUT,COST
from engine import Study,dates
from market import anchors
from dense import picks
from session_limits import guard


def measures(opening,close,hi,lo,last_day,barriers):
    upper=hi/opening[None,:]-1
    lower=lo/opening[None,:]-1
    high=upper.max(0);low=lower.min(0)
    end=close[-1,:]/opening*COST-1
    y=dict(best=high.mean(),worst=low.mean(),avg=end.mean(),wins=(end>0).mean(),
             med_high=np.median(high),med_low=np.median(low))
    out=[]
    for k,distance in barriers.items():
        u=upper>=distance
        d=lower<=-distance
        up=np.r_[u,np.ones((1,len(opening)),bool)].argmax(0)
        down=np.r_[d,np.ones((1,len(opening)),bool)].argmax(0)
        hit_up=up<last_day
        hit_down=down<last_day
        good=up<down
        bad=down<up
        tie=(up==down)&hit_up
        neither=~hit_up&~hit_down
        assert (good.astype(int)+bad+tie+neither==1).all()
        out.append(dict(level=k,n=len(end),**y,up=hit_up.mean(),down=hit_down.mean(),
                    positive_first=good.mean(),negative_first=bad.mean(),tied=tie.mean(),neither=neither.mean(),
                    bestcase=(good|tie).mean(),target_then_loss=(good&(end<0)).mean(),
                    adverse_then_profit=(bad&(end>0)).mean(),
                    opening_only=(up==0).mean(),down_opening=(down==0).mean()))
    return out


def main():
    s=Study()
    f=s.f;m=s.m
    rows=[]
    for period in ("full","old","recent"):
        for h in HORIZONS:
            for t in anchors(f,*dates(m,period),h,0,"dual"):
                guard()
                targets=picks(m,t)
                clean=s.mark(t,h).clean
                a=m.bar[t]
                seq=m.bar[t+1:t+h+1]
                for key in ("market","normal","discount_q","discount_bottom","strength_20"):
                    ids=targets[key]&clean
                    if not ids.any():continue
                    prices=seq[:,ids]
                    op=prices[0]["o"]
                    atr_rel=a["c"][ids]*a["atr"][ids]/op
                    barriers={"5%":.05,"10%":.1,"15%":.15,"1ATR":atr_rel,"2ATR":2*atr_rel}
                    v=measures(op,prices["c"],prices["h"],prices["l"],h,barriers)
                    rows.extend(dict(period=period,h=h,t=t,date=m.days[t],group=key,**item) for item in v)
            print(period,h,flush=True)
    x=pd.DataFrame(rows)
    x.to_parquet(OUT/"excursion_events.parquet",index=False)
    g=x.groupby(["period","h","group","level"])
    r=g.mean(numeric_only=True)
    r["events"]=g.size()
    r["n_total"]=g.n.sum()
    r.reset_index().to_csv(OUT/"excursions.csv",index=False)


if __name__=="__main__":main()
