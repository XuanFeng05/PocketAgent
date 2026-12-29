"""Summarize matched event returns and flag findings under the fixed protocol."""
from measure import ALL, inputs, OUT, HORIZONS, COST, np, pd, div


def summary(rows,labels,h,period):
    raw=rows.sum(axis=0)
    s={name:v for name,v in zip(ALL,raw.T)}
    n=s["n"]
    f=labels.copy()
    f["h"]=h
    f["period"]=period
    f["samples"]=n.astype(int)
    f["days"]=(rows[:,:,0]>0).sum(0)
    f["missing"]=s["missing"].astype(int)
    for key in ["ret","wins","day_ret","day_wins","peer_ret","peer_wins","sy_ret","sy_wins",
                "gross_wins","day_gross_wins","grossloss","tail","peer_n"]:
        f[key]=div(s[key],n)
    f["gross_ret"]=(1+f.ret)/COST-1
    f["day_gross_ret"]=(1+f.day_ret)/COST-1
    for ref in ["day","peer","sy"]:
        f[ref+"_edge"]=f.ret-f[ref+"_ret"]
        f[ref+"_win_delta"]=f.wins-f[ref+"_wins"]
    f["spaced_n"]=s["sn"].astype(int)
    f["spaced_edge"]=div(s["sr"]-s["sdr"],s["sn"])
    f["spaced_win_delta"]=div(s["sw"]-s["sdw"],s["sn"])
    f["clean_n"]=s["clean_n"].astype(int)
    f["clean_edge"]=div(s["clean_ret"]-s["clean_base"],s["clean_n"])
    f["clipped_edge"]=div(s["winsor"]-s["d_winsor"],n)
    f["date_equal_edge"]=div(div(rows[:,:,2]-rows[:,:,4],rows[:,:,0]).sum(0),f.days.to_numpy())
    return f


def bands(daily,length=120,draws=5000):
    # Circular blocks use the SAME calendar indices for every tested state and horizon.
    # Recompute event-weighted means inside draws. Rows past each maturity are zero.
    nday=len(daily)
    counts=daily[:,:,:,0].reshape(nday,-1)
    sums=(daily[:,:,:,2]-daily[:,:,:,4]).reshape(nday,-1)
    center=sums.sum(0)/counts.sum(0)
    z=np.concatenate([counts,sums],axis=1)
    cs=np.vstack((np.zeros(z.shape[1]),np.cumsum(np.vstack((z,z[:length])),axis=0)))
    rng=np.random.default_rng(20261127+length)
    nb=(nday+length-1)//length
    sizes=np.minimum(length,nday-length*np.arange(nb))
    reps=[]
    for i in range(0,draws,50):
        j=rng.integers(nday,size=(min(draws-i,50),nb))
        x=(cs[j+sizes]-cs[j]).sum(1)
        assert (x[:,:len(center)]>0).all()
        reps.append(x[:,len(center):]/x[:,:len(center)])
    boot=np.vstack(reps)
    std=boot.std(0,ddof=1)
    assert (std>0).all()
    exclude_baseline=(np.arange(len(center))+1)%daily.shape[2]!=0
    t=np.abs((boot-center)/std)
    cutoff=np.quantile(t[:,exclude_baseline].max(1),.95)
    print("block",length,"max-t",cutoff,flush=True)
    return pd.DataFrame(dict(edge=center,lo=center-cutoff*std,hi=center+cutoff*std,
                     se=std,uncorrected_lo=np.quantile(boot,.025,axis=0),
                     uncorrected_hi=np.quantile(boot,.975,axis=0)))


def save(df,name):
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def main():
    labels=pd.read_csv(OUT/"labels.csv")
    _,dates,_=inputs()
    full=np.load(OUT/"full.npy",mmap_mode="r")
    recent=np.load(OUT/"recent.npy",mmap_mode="r")
    assert len(labels)==100 and len(full)==len(dates)
    assert len(dates)-len(recent)==dates.searchsorted("2022-11-28")
    annual=[]
    frames={}
    for period in ["full","early","recent"]:
        out=[]
        for k,h in enumerate(HORIZONS):
            arr={"full":full,"recent":recent,"early":full[:dates.searchsorted("2022-01-01")-h]}[period]
            part=summary(arr[:,k],labels,h,period)
            if period=="early":
                # The last year is truncated for maturation. Do not use full-year
                # conditional timing means in the early-period output.
                part[["sy_ret","sy_wins","sy_edge","sy_win_delta"]]=np.nan
            out.append(part)
            if period=="full":
                for year in sorted(set(dates.year)):
                    annual.append(summary(arr[dates.year==year,k],labels,h,year))
        frames[period]=pd.concat(out,ignore_index=True)
    yearly=pd.concat(annual,ignore_index=True)
    save(yearly,"yearly")
    save(pd.concat(list(frames.values()),ignore_index=True),"metrics")
    f=frames["full"].copy()
    bands120=bands(full)
    assert np.allclose(bands120.edge,f.day_edge)
    f=f.join(bands120.drop(columns="edge"))
    f["lo60"]=bands(full,60,3000).lo
    f["lo240"]=bands(full,240,3000).lo
    f["years_positive"]=yearly.groupby(["h","id"],sort=True).day_edge.apply(lambda x:int((x>0).sum())).to_numpy()
    for key in ["early","recent"]:
        for col in ["samples","ret","wins","day_ret","day_wins","day_edge","day_win_delta",
                    "peer_edge","spaced_edge","date_equal_edge","clipped_edge","sy_edge"]:
            f[key+"_"+col]=frames[key][col]
    enough=(f.samples>=10000)&(f.days>=1000)&(f.recent_samples>=1000)&(f.family!="基准")
    f["replicated"]=(enough&(f.ret>0)&(f.recent_ret>0)&(f.day_edge>0)&(f.recent_day_edge>0)&
                     (f.early_day_edge>0)&(f.day_win_delta>0)&(f.recent_day_win_delta>0)&(f.years_positive>=10))
    f["passed"]=f.replicated&(f.lo>0)
    f["robust"]=f.passed&(f.peer_edge>0)&(f.recent_peer_edge>0)&(f.spaced_edge>0)&(f.recent_spaced_edge>0)
    save(f,"screen")
    print(f.groupby("h")[["replicated","passed","robust"]].sum())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
