"""Position-level one-at-a-time admission tests. Exit signals and clocks are frozen."""
from trade_clock import *
from event_study import lock


def admit(legs,v,rules):
    """Only filter *opening* the chosen direction. Unknowns retain baseline handling."""
    idx=legs.id.to_numpy()
    sign=legs.side.to_numpy()
    allowed=np.ones((len(legs),len(rules)+1),bool)
    for j,a in enumerate(rules,1):
        if a.keep not in (0,1):continue
        test=v[a.id,idx]
        allowed[:,j]=~((sign==a.side)&(test>=0)&(test!=a.keep))
    return allowed


def day_mean(t,v,n):
    c=np.bincount(t,minlength=n)
    return safe(np.bincount(t,weights=v,minlength=n),c)


def path_stats(y,t,s,worst,days,ratio,direction,closed,cap):
    n=len(y)
    if not n:return dict(n=0)
    dates=day_mean(t,y,cap)
    names=day_mean(s,y,1)
    q=np.quantile(y,[.01,.05,.50,.95])
    after=profit(direction,ratio,.003)
    return dict(n=n,dates=int(np.isfinite(dates).sum()),names=int(np.isfinite(names).sum()),
             mean=y.mean(),net=y.mean(),win=(y>1.e-12).mean(),median=q[2],p05=q[1],p01=q[0],p95=q[3],
             date_net=np.nanmean(dates),name_net=np.nanmean(names),extreme=(y<=-.2).mean(),
             loss10=(y<=-.1).mean(),big_win=(y>=.2).mean(),blown=int((y<=-1).sum()),
             worst=y.min(),path10=(worst<=-.1).mean(),path20=(worst<=-.2).mean(),
             path05=np.quantile(worst,.05),path100=int((worst<=-1).sum()),
             avg_days=days.mean(),med_days=np.median(days),per_day=y.sum()/days.sum(),
             closed=closed.sum(),marked=int((~closed).sum()),realized=y[closed].mean() if closed.any() else np.nan,
             n_win=int((y>1.e-12).sum()),n_loss=int((y< -1.e-12).sum()),cash=y.sum(),
             fees30=after.mean())


def evaluate(q,period,legs,taken,allowed,a,j,base_stats):
    s=a.side;side=legs.side.to_numpy()==s;net=legs.net.to_numpy()
    live=np.isfinite(net)&side
    base=live&taken[:,0];trades=live&taken[:,j]
    same=base&trades
    removed=base&~trades
    added=trades&~base
    refused=base&~allowed[:,j]
    shifted=base&allowed[:,j]&~trades
    assert np.array_equal(removed,refused|shifted)
    positive=net>1.e-12;negative=net< -1.e-12
    t=legs.signal.to_numpy();stock=legs.s.to_numpy()
    paid=net[trades]
    other=np.isfinite(net)&~side
    alternative=other&taken[:,j]
    original=other&taken[:,0]
    result=path_stats(paid,t[trades],stock[trades],legs.worst.to_numpy()[trades],
         legs.days.to_numpy()[trades],legs.ratio.to_numpy()[trades],s,
         legs.status.to_numpy()[trades]=="closed",q.T)
    if len(paid):
        for k in ("net","win","p05","median","date_net","name_net","path20","path05","extreme",
                  "loss10","per_day","realized","fees30"):
            result["lift_"+k]=result[k]-base_stats[k]
    avoided_loss=-net[removed&negative].sum()
    missed_profit=net[removed&positive].sum()
    delta=net[added].sum()-net[removed].sum()
    assert np.isclose(delta,net[trades].sum()-net[base].sum())
    return dict(period=period,side=s,key=a.key,id=a.id,keep=a.keep,**result,
      attempts=int((side&taken[:,j]).sum()),retention=len(paid)/base.sum(),same=same.sum(),
      left_by_admission=refused.sum(),left_by_shift=shifted.sum(),skipped=removed.sum(),
      skip_loss=int((removed&negative).sum()),skip_win=int((removed&positive).sum()),
      skip_flat=int((removed&~negative&~positive).sum()),skip_loss_pct=(removed&negative).sum()/(base&negative).sum(),
      miss_win_pct=(removed&positive).sum()/(base&positive).sum(),saved_loss=avoided_loss,missed_profit=missed_profit,
      added=int(added.sum()),added_win=int((positive&added).sum()),added_loss=int((negative&added).sum()),
      added_net=net[added].sum(),pnl_change=delta,contribution=delta/base.sum(),
      opposite_changed=int(np.count_nonzero(alternative^original)),
      opposite_delta=net[alternative].sum()-net[original].sum())


def batch(q,period,v,rules):
    legs=load_legs(period);matrix=[];bases=[]
    active=admit(legs,v,rules)
    taken=engine(legs,active,q)
    for side in SIDES:
        ix=taken[:,0]&(legs.side.to_numpy()==side)&np.isfinite(legs.net.to_numpy())
        b=legs[ix]
        ref=path_stats(b.net.to_numpy(),b.signal.to_numpy(),b.s.to_numpy(),b.worst.to_numpy(),
                 b.days.to_numpy(),b.ratio.to_numpy(),side,b.status.to_numpy()=="closed",q.T)
        bases.append(dict(period=period,side=side,**ref))
        for j,a in enumerate(rules,1):
            if a.side==side and a.keep in (0,1):
                matrix.append(evaluate(q,period,legs,taken,active,a,j,ref))
    if period=="test":
        np.save(OUT/"test_positions.npy",np.packbits(taken.T,axis=1,bitorder="little"))
    return matrix,bases


def judge(replays):
    primary=read("tests")
    columns=["side","key","n","win","net","p05","retention","lift_net","lift_date_net","lift_win","lift_p05",
             "contribution","skip_loss","skip_win","added","lift_realized","lift_path20","lift_fees30"]
    df=primary.copy()
    for period in ["early","test","middle","late","old","full"]:
        use=replays[replays.period==period][columns]
        v=use.rename(columns={k:"trade_"+period+"_"+k for k in columns[2:]})
        df=df.merge(v,on=["side","key"],how="left",validate="many_to_one")
    df["path_ok"]=(df.trade_test_lift_net>0)&(df.trade_test_lift_date_net>0)&(df.trade_late_lift_net>0)&(
           df.trade_middle_lift_net>0)&(df.trade_test_lift_p05>=-.01)&(df.trade_test_retention>=.2)
    df["review"]=df.path_ok&df.qualified
    save(df,"verdict")
    print(df.query("qualified and distinct")[["side","horizon","key","trade_test_n","trade_test_lift_net",
         "trade_test_lift_win","trade_test_lift_p05","trade_test_contribution","trade_middle_lift_net",
         "trade_late_lift_net","review"]].round(5).to_string(index=False))


def main():
    q=Study();labels,v=features();rules=lock()
    allrows=[];baseline=[];t0=time.monotonic()
    for period in ["test","early","middle","late","old","full"]:
        results,bases=batch(q,period,v,rules)
        allrows+=results;baseline+=bases
        save(pd.DataFrame(allrows),"replays");save(pd.DataFrame(baseline),"replay_base")
        print(period,len(results),round(time.monotonic()-t0,1),flush=True)
    judge(pd.DataFrame(allrows))


if __name__=="__main__":main()
