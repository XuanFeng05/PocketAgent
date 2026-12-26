"""Stock-level subdivisions and separate local confirmation on matched event sets."""
from engine import Study,OUT,np,pd,dates,anchors,confirm,screen,shock,confirm_names,HORIZONS,bit
from overview import summarize,save,intervals

GROUPS=("all","dip","pass","active","ordinary","deep","oversold","shallow","extreme",
        "sudden","slow","streak","weakEfi","noEfi","shock","dry","noHigh","no3x",
        "under15","lowATR","highATR","weak60","newLow","down","atrdip","rsi")
LOCAL=("first","efi","efi_cross","rsiback","bollback","band","above_high",
       "green","advance","finish_high","inside","efi_turn","macd","volume","market",
       "any_efi","rsi_lift","strong_recovery")


def local_test(name,m,t,j,passed,market_ok):
    """Signals available at close j; first qualifying date in a five-day watch."""
    a=m.bar[j]
    prev=m.bar[j-1]
    if name=="first":return passed
    if name=="efi":return passed&bit(a,33)
    if name=="efi_cross":return passed&bit(a,37)
    if name=="any_efi":return passed&(bit(a,33)|bit(a,37))
    if name=="rsiback":return passed&bit(a,58)
    if name=="rsi_lift":return passed&bit(a,60)
    if name=="bollback":return passed&bit(a,76)
    if name=="band":return passed&(a["z"]>=-2)&(prev["z"]< -2)
    if name=="above_high":return passed&(prev["valid"]>0)&(a["c"]>prev["h"])
    if name=="green":return passed&(a["c"]>a["o"])
    if name=="advance":return passed&(a["move"]>0)
    if name=="finish_high":return passed&(2*a["c"]>=a["h"]+a["l"])
    if name=="inside":return passed&~bit(a,22)
    if name=="efi_turn":return passed&(bit(a,33)|bit(a,37))&(a["move"]>0)
    if name=="macd":return passed&bit(a,68)
    if name=="volume":return passed&(a["vol"]<1)
    if name=="market":return passed&market_ok
    if name=="strong_recovery":return passed&market_ok&(a["move"]>0)
    raise ValueError(name)


def screen_rows(s,t,h,mode,probe):
    m=s.m
    j=confirm(s.f,t,mode)
    for selection in GROUPS:
        test="frozen" if mode=="now" or selection=="all" else "under"
        yield dict(**s.scheduled(t,h,mode,selection,test),subgroup=selection)
    if j is None or not probe:return
    # These masks, within identical shock dates, let us see if indicators
    # discriminated among already-discounted names. Conditional, exploratory.
    primer=confirm_names(m,t,j,"dip","frozen")
    for k in range(99):
        seed=primer&bit(m.bar[t],k)
        row=dict(t=t,date=m.days[t],h=h,mode=mode,selection="dip",test="factor",
                 lag=j-t,signal=m.days[j],subgroup=f"state_{k}")
        row.update(s.evaluate(seed,j,h))
        yield row


def local_rows(s,t,h):
    m=s.m
    f=s.f
    base=screen(m.bar[t],"pass")
    seen={k:np.zeros_like(base) for k in LOCAL}
    results={k:[] for k in LOCAL}
    for j in range(t+1,t+6):
        market_ok=f.b.iat[j]<f.b.iat[j-1] and f.inc.iat[j]>=.60
        eligible=confirm_names(m,t,j,"pass","under")
        for k in LOCAL:
            mask=local_test(k,m,t,j,eligible,market_ok)&~seen[k]
            seen[k]|=mask
            if not mask.any():continue
            y=s.evaluate(mask,j,h)
            # Same unfiltered cohort at matched signal dates for selection attribution.
            pool=s.mark(j,h)
            ctl=pool.ret[(base&pool.ok)]
            y.update(lag=j-t,time_matched=ctl.mean() if len(ctl) else np.nan)
            results[k].append(y)
    for k,rows in results.items():
        row=dict(t=t,date=m.days[t],h=h,plan=k,universe=int(base.sum()))
        for col in ("proposed","filled","marked"):
            row[col]=sum(y[col] for y in rows)
        assert row["proposed"]<=row["universe"]
        n=row["marked"]
        row["traded"]=int(n>0)
        for col in ("ret","wins","peer","market","mwin","edge","wedge","tail","local_strict",
                    "strict_edge","clean_edge","clip_edge","lag","time_matched"):
            row[col]=sum(y[col]*y["marked"] for y in rows if y["marked"])/n if n else np.nan
        for col in ("cash","carry","writeoff"):
            amt=sum(y[col]*y["proposed"] for y in rows)
            row[col]=amt/max(row["proposed"],1)
            row["fixed_"+col]=amt/max(row["universe"],1)
        row["coverage"]=row["proposed"]/max(row["universe"],1)
        row["local_edge"]=row["ret"]-row["time_matched"]
        yield row


def run():
    s=Study()
    rows=[]
    local=[]
    for period in intervals():
        for h in HORIZONS:
            for t in anchors(s.f,*dates(s.m,period),h,5):
                probe=h==20 and period in ("full","old","recent")
                for mode in ["now","recover"]:
                    rows.extend(dict(period=period,**r) for r in screen_rows(s,t,h,mode,probe))
                local.extend(dict(period=period,**r) for r in local_rows(s,t,h))
        print(period,len(rows),len(local),flush=True)
    x=pd.DataFrame(rows)
    save(x,"screen_events")
    g=x[x.test!="factor"]
    save(summarize(g,["period","h","mode","subgroup"]),"screen")
    f=x[x.test=="factor"].copy()
    keys=["period","mode","t"]
    f=f.merge(g.loc[g.subgroup.eq("dip")&g["mode"].eq("now")&g.h.eq(20),["period","t","ret"]].rename(
        columns={"ret":"entry_base"}),on=["period","t"],how="left",validate="many_to_one")
    same=f[f.subgroup=="state_22"][keys+["ret"]].rename(columns={"ret":"same_pool"})
    f=f.merge(same,on=keys,how="left",validate="many_to_one")
    f["local_edge"]=f.ret-f.same_pool
    f["id"]=f.subgroup.str[6:].astype(int)
    result=f.groupby(["period","mode","id"]).agg(dates=("ret","count"),mean_names=("marked","mean"),
        ret=("ret","mean"),win=("wins","mean"),edge=("edge","mean"),
        excess=("local_edge","mean"),beat=("local_edge",lambda x:(x.dropna()>0).mean()),
        median=("local_edge","median")).reset_index()
    pdnames=pd.read_csv(OUT.parent/"factor_entries_20261127/labels.csv")
    save(result.merge(pdnames,on="id"),"conditional")
    y=pd.DataFrame(local)
    save(y,"local_events")
    keys=["period","h","plan"]
    q=summarize(y,keys)
    other=y.groupby(keys)[["coverage","fixed_cash","local_edge"]].mean().reset_index()
    save(q.merge(other,on=keys),"local")


if __name__=="__main__":
    run()
