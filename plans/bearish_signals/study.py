"""Report the fixed market mirror in parallel with daily, standalone technical warnings."""
from core import OUT, data, np, pd, save, HORIZONS, SPANS, dates, spaced, csv
from matrix import Matrix, C, FIELDS
import json, hashlib


def locked():
    a=json.loads((OUT/"choices.json").read_text(encoding="utf8"))
    assert hashlib.sha256((OUT/"early_choices.csv").read_bytes()).hexdigest()==a.pop("digest")
    return {int(k):v for k,v in a.items()}


def sample_keys(chosen):
    return list(dict.fromkeys(["mirror","inverse","prem","strong","pool","both","climax","high_weak",
        "record_up","extreme_vol","wide_low","recent_break","trend_mirror","iv99",*chosen.values()]))


def windows(q,period,h,gate="dual",policy="spaced",shift=0):
    lo,hi=dates(q.m,period)
    if policy=="aligned":
        end=hi-60
        step=20
    else:
        end=hi-h
        step=h
    allowed=q.gates[gate]
    ids=np.flatnonzero(allowed[lo+shift:end])+lo+shift
    if policy=="every":return ids
    return np.array(list(spaced(ids,step)),dtype=int)


def time_frame(q,idx,h,keys):
    # Long-format matched event sheets for all focal cases.
    if not len(idx):return pd.DataFrame()
    k=HORIZONS.index(h)
    cols=q.ids(keys)
    mat=q.x[idx[:,None],cols[None,:],k,:].reshape(-1,len(FIELDS))
    sel=q.counts[idx[:,None],cols].ravel()
    baseline=q.x[idx,0,k,:]
    control=np.repeat(baseline,len(keys),axis=0)
    time=np.repeat(idx,len(keys))
    n=mat[:,0]
    div=np.where(n>0,n,np.nan)
    return pd.DataFrame(dict(key=np.tile(keys,len(idx)),t=time,h=h,date=q.m.days[time],entry=q.m.days[time+1],
            end=q.m.days[time+h],selected=sel,n=n.astype(int),net=mat[:,C["net"]]/div,
            down=mat[:,C["fall"]]/div,win=mat[:,C["win"]]/div,gross=mat[:,C["raw"]]/div,
            random=control[:,C["net"]]/control[:,0],random_win=control[:,C["win"]]/control[:,0],
            peer=mat[:,C["peer"]]/div,peer_win=mat[:,C["peer_win"]]/div,
            b=q.cal.b.to_numpy()[time],a=q.cal.a.to_numpy()[time],
            ib=q.cal.ib.to_numpy()[time],ia=q.cal.ia.to_numpy()[time]))


def main():
    chosen=locked()
    data=Matrix(revised=True)
    allkeys=sample_keys(chosen)
    daily=data.all_rules(SPANS)
    save(daily,"daily")
    verified=daily[daily.period=="early"]
    np.testing.assert_array_equal(verified.obs,csv("discovery").obs)
    from select_early import choose
    rank=choose(verified)
    save(rank[rank.admit].drop_duplicates("h"),"postcheck_selection")
    save(daily[daily.apply(lambda r:chosen[r.h]==r.key,axis=1)],"chosen")
    rows=[];grid=[];calendar=[]
    keys=[k for k in data.keys if not k.startswith(("iv","raw"))]+["iv99"]
    for period in SPANS:
        for h in HORIZONS:
            full=data.times(period,h)
            market=data.calc(full,h,["valid"]).iloc[0]
            for gate in ("dual","inverse","premium","atr","fade","first"):
                for method in ("spaced","every","aligned"):
                    ix=windows(data,period,h,gate,method)
                    if not len(ix):continue
                    use=keys if (method=="spaced" and gate in ["dual","inverse"]) else allkeys
                    group=data.calc(ix,h,use)
                    rows.append(group.assign(h=h,gate=gate,method=method,period=period,events=len(ix),
                        all_date_short=market.net,all_date_win=market.win))
                    if method=="spaced" and gate in ["dual","inverse"]:
                        calendar.append(time_frame(data,ix,h,allkeys).assign(gate=gate,period=period))
            # Change only horizon de-duplication start, never decide using returns.
            for gate,key in [("dual","mirror"),("inverse","inverse")]:
                starts=data.gates[gate]
                raw=full[starts[full]]
                for k in range(min(h,len(raw))):
                    ix=np.array(list(spaced(raw[k:],h)),dtype=int)
                    cell=data.calc(ix,h,[key])
                    grid.append(cell.assign(period=period,h=h,gate=gate,offset=k,events=len(ix)))
    a=pd.concat(rows,ignore_index=True).merge(data.defs,on="key",validate="many_to_one")
    save(a,"breadth")
    save(pd.concat(grid,ignore_index=True),"start_switch")
    save(pd.concat(calendar,ignore_index=True),"events")
    keep=((a.gate=="dual")&(a.key=="mirror"))|((a.gate=="inverse")&(a.key=="inverse"))
    primary=a[keep]
    save(primary,"primary")
    print(primary.query("period=='full' & method=='spaced'")[
        "key h events obs win down net gross random random_win peer payoff pf all_date_short".split()
        ].round(5).to_string(index=False))
    print("chronological picks")
    print(csv("chosen").query("period in ['early','middle','late'] & weight=='date'")[
        "h key period obs dates win net random peer".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
