import json
from pathlib import Path
import numpy as np
import pandas as pd

from peer_data import HERE,OUT,R,J,BASE,PREVIOUS,PERIODS,sources,load,dump,sha


def evidence():
    reference=json.loads((HERE.parent/"ordinary_pullbacks/verification.json").read_text(encoding="utf-8"))
    input_hash={}
    for tag in ("main","old","reserved","lifetime"):
        folder,mkt,clock=sources(tag)
        actual={field:sha(path) for field,path in [("price_wire",folder/"bars.bin"),("climate",mkt/"market.txt"),
                  ("calendar",folder/"calendar.txt"),("symbols",folder/"names.txt")]}
        assert all(reference["inputs"][tag][k]==v for k,v in actual.items())
        actual["holiday"]=sha(PREVIOUS/f"before_{clock}.txt")
        actual["up"]=sha(OUT/f"signals_{clock}.bin");actual["down"]=sha(OUT/f"sale_{clock}.bin")
        actual["prior_votes"]=sha(OUT/f"votes_{clock}.bin");input_hash[tag]=actual
    for typ,name,bits in [("signals","matched",(0,1,5,6)),("sale","sale_matched",(0,1,2,3))]:
        actual=np.load(OUT/f"{typ}.npy",mmap_mode="r");control=np.load(OUT/f"{name}.npy",mmap_mode="r")
        for t in range(0,actual.shape[1],128):
            for bit in bits:np.testing.assert_array_equal(np.count_nonzero(actual[:,t:t+128]&(1<<bit),axis=0),
                            np.count_nonzero(control[:,t:t+128]&(1<<bit),axis=0))
    old=pd.read_parquet(BASE/"ordinary_pullbacks/main.parquet").set_index(["symbol","rule","mode","account"]).sort_index()
    new=pd.read_csv(OUT/"legacy_main.csv",low_memory=False).set_index(old.index.names).sort_index()
    assert old.index.equals(new.index)
    for k in ("nav","mdd","buys","extra_buys"):np.testing.assert_allclose(old[k],new[k],atol=1e-11,rtol=1e-11)
    return input_hash,len(old)


def cases():
    names,ds,p=load(BASE/"lifetime");groups=np.load(OUT/"groups.npz")
    m=pd.read_csv(BASE/"lifetime/market.txt",sep=" ").ew_return.to_numpy()
    events=pd.read_csv(OUT/"trades_main.csv")
    z=events[(events.symbol=="002290.SZ")&(events.rule=="sync")].sort_values("net")
    rows=[]
    for label,e in [("worst",z.iloc[0]),("best",z.iloc[-1])]:
        j=list(names).index(e.symbol);t=ds.get_loc(e.signal);quarter=ds[t].to_period("Q")
        ids=groups[str(quarter.ordinal)+"p"][j];ids=ids[ids>=0];ids=ids[(p["volume"][ids,t-5:t+1]>0).all(axis=1)]
        market=np.prod(1+m[t-4:t+1]);ret=p["close"][ids,t]/p["close"][ids,t-5]/market-1
        own=p["close"][j,t]/p["close"][j,t-5]/market-1
        assert own>=.03 and np.median(ret)>=.04 and np.mean(ret>0)>=.7
        rows.append(dict(selection=label,quarter=str(quarter),symbol=e.symbol,signal=e.signal,entry=e.entry,exit=e.exit,
                    valid_peers=" ".join(names[ids]),peer_5d_relative=np.median(ret),fraction_peer_outperform=np.mean(ret>0),
                    own_5d_relative=own,net=e.net,best=e.best))
    pd.DataFrame(rows).to_csv(HERE/"stock_cases.csv",index=False,encoding="utf-8-sig")


def main():
    cases();cards=[]
    stages=["reserved","old","early","main"]
    for tag,file in [("up","results"),("down","sale_results"),("exits","dynamic_exits")]:
        d=pd.read_csv(HERE/f"{file}.csv")
        s=d[d.period.isin(stages)&d["sample"].eq("inception")&d["mode"].eq(0)]
        orig=s[s.account=="base"].set_index("period").loc[stages]
        for (rule,acct),group in s[s.account.isin(["quarter","rotated"])].groupby(["rule","account"]):
            g=group.set_index("period").loc[stages];higher=g.median_cagr>orig.median_cagr+1e-10;lower=g.median_mdd<=orig.median_mdd+1e-10
            cards.append(dict(family=tag,rule=rule,account=acct,higher_yearly_return=int(higher.sum()),no_extra_drawdown=int(lower.sum()),
                              improved_both_periods=int((higher&lower).sum()),joint_all_every_period=bool((g.joint==g.n).all())))
    frontier=pd.DataFrame(cards);frontier.to_csv(HERE/"frontier.csv",index=False,encoding="utf-8-sig")
    for f in ["years","sale_years","leg_years"]:assert len(pd.read_csv(HERE/f"{f}.csv").iloc[:,0].unique())==30
    stats=pd.read_csv(HERE/"leg_periods.csv");s=stats.query("period=='main' and rule=='holiday_full'").iloc[0]
    assert (s.n,s.positive,s.joint,s.dd_above15)==(4375,4258,1072,1012)
    omit=pd.read_csv(HERE/"leg_omissions.csv");ctrl=omit[(omit.case=="none")&(omit.rule=="holiday_full")].iloc[0]
    np.testing.assert_allclose([ctrl["median"],ctrl.mdd],[s["median"],s.mdd],atol=1e-10)
    assert len(pd.read_csv(HERE/"merger_check.csv"))==6
    raw=pd.read_csv(HERE/"price_results.csv").query("period=='main' and mode==3 and rule=='recent_exit'").iloc[0]
    adjusted=pd.read_csv(HERE/"merger_sensitivity.csv").query("rule=='recent_exit' and case=='three_successors_at_first_open'").iloc[0]
    assert raw.loss50==5 and adjusted.loss50==2
    assert (OUT/"allocation_lookup.html").stat().st_size>1000000
    hashes,legacy=evidence()
    checks={s:json.loads((HERE/f"{s}.json").read_text(encoding="utf-8")) for s in
            ["independent","sale_audit","sync_checks","size_audit","price_audit","selloff_raw_counts"]}
    dump(HERE/"verification.json",dict(source_universe=sha(J/"universe.csv"),inputs=hashes,checks=checks,
          prior_account_rows_replayed=legacy,paired_policy_cases=len(frontier),improve_four=int(frontier.improved_both_periods.eq(4).sum()),
          tables={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}))
    print("Verified primary numbers, all date controls, source identities, legacy accounts, and 3 corporate actions.")


if __name__=="__main__":main()
