"""Independent replay via the original date-order path engine plus panel and summary validation."""
from factor_replay import *
from pair_engine import run
from stress import selected_rules
from effects import holm
from efi_stats import hac
from turns import UPVOL,LOW10


class OriginalClock(History):
    def clocks(self,policy):
        return self.new_buy,self.new_sell,self.baseline_sell,self.baseline_buy


def replicate(q,x,v):
    rules=lock()
    keys={"menu_buy_broad","market_down","prior_093","jump1","pulse_fast",
          "menu_sell_latest_sideline","menu_sell_new_r","menu_sell_v_rsi","prior_082","prior_051"}
    selected=[(j,a) for j,a in enumerate(rules,1) if a.key in keys and a.keep>=0]
    lo,hi=q.span("test")
    legs=load_legs("test")
    winners=np.unpackbits(np.load(OUT/"test_positions.npy"),bitorder="little",axis=1)[:,:len(legs)].astype(bool)
    all_results=[[] for _ in selected]
    for s in range(q.S):
        start,end=x.cuts[s:s+2]
        ix=np.arange(start,end)
        ix=ix[(x.t[ix]>=lo)&(x.t[ix]<hi)]
        if not len(ix):continue
        path=OriginalClock(q.bars[s])
        time0=x.t[ix].astype(int);sides=x.d[ix]
        path.baseline_buy=time0[sides==1];path.baseline_sell=time0[sides==-1]
        for k,(j,a) in enumerate(selected):
            flags=v[a.id,ix]
            allowed=(sides!=a.side)|(flags==a.keep)|(flags<0)
            path.new_buy=time0[(sides==1)&allowed]
            path.new_sell=time0[(sides==-1)&allowed]
            z,_=run(path,s,lo,hi,CAPPED,"switch",False)
            all_results[k].extend((row[0],row[3],row[4],row[5],row[12],row[13],row[14],row[17]) for row in z)
    rows=[]
    for k,(j,a) in enumerate(selected):
        expected=pd.DataFrame(all_results[k],columns=["s","side","signal","entry","stop","mark","status","net"])
        result=legs[winners[j]]
        assert len(expected)==len(result)
        for name in expected.columns:
            np.testing.assert_array_equal(expected[name],result[name])
        rows.append(dict(key=a.key,side=a.side,records=len(result),distinct_stocks=result.s.nunique()))
    save(pd.DataFrame(rows),"independent")
    return len(rows),sum(r["records"] for r in rows)


def validate_stats(q,x,labels,v):
    lock_info=obj("lock");d=pd.read_parquet(OUT/"alerts.parquet")
    assert len(x.z)==len(d) and x.n==lock_info["hashes"]["n"]
    assert hashlib.sha256(x.z.tobytes()+x.d.tobytes()).hexdigest()==lock_info["hashes"]["baseline"]
    assert hashlib.sha256(v.tobytes()).hexdigest()==lock_info["hashes"]["catalog"]
    assert np.array_equal(d.z,x.z)
    summary=read("tests");replay=read("replays")
    assert len(summary)==1299 and len(labels)==539
    np.testing.assert_allclose(holm(summary.p.fillna(1.).to_numpy()),summary.holm,rtol=0,atol=4.e-13)
    assert (summary.yes+summary.no+summary.unknown==summary.n).all()
    assert (replay.same+replay.added==replay.n).all()
    assert (replay.skipped==replay.skip_loss+replay.skip_win+replay.skip_flat).all()
    assert (replay.left_by_admission+replay.left_by_shift==replay.skipped).all()
    yes=replay.n>0
    base=read("replay_base")
    merged=replay[yes].merge(base,on=["side","period"],suffixes=("","_base"))
    np.testing.assert_array_equal(merged.n_base,merged.same+merged.skipped)
    np.testing.assert_allclose(merged.cash-merged.cash_base,merged.pnl_change,atol=5e-10)
    np.testing.assert_allclose(merged.added_net+merged.saved_loss-merged.missed_profit,
                               merged.pnl_change,atol=5e-10)
    np.testing.assert_allclose(merged.net-merged.net_base,merged.lift_net,atol=1e-10)
    assert len(merged)==yes.sum()
    assert (merged.n_loss+merged.n_win<=merged.n).all()
    assert np.all((v>=-1)&(v<=1))
    # Confirm the original alert source rather than a recomputation of eventual terminal nodes.
    assert np.array_equal((v[labels.index[labels.key=="origin_original"][0]]==1),x.tier==0)
    q0=q.f["mask"][x.s,x.t]
    accurate=((q0&LOW10)>0)&((q0&UPVOL)==0)&q.tape.cal.gate.to_numpy()[x.t]
    baseline=v[labels.index[labels.key=="menu_buy_broad"][0]]
    np.testing.assert_array_equal(accurate[x.d==1],baseline[x.d==1]>0)
    assert (d.groupby(["s","group"]).side.nunique()==1).all()
    assert (d.groupby(["s","group"]).cumcount()+1==d["rank"]).all()
    rng=np.random.default_rng(20261228)
    additional=summary.loc[summary.support].sample(48,random_state=2001)
    joint=pd.concat([summary[summary.qualified],additional],ignore_index=True)
    for row in joint.itertuples():
        h=row.horizon
        lo,hi=q.span("test")
        name="net"+str(h)
        eligible=(x.d==row.side)&era(x,q,"test",h)&d[name].notna().to_numpy()
        g=d.loc[eligible,["s","t",name]].copy()
        g["yes"]=v[row.id,eligible]
        g=g[g.yes>=0]
        data=g.groupby(["t","yes"])[name].mean().unstack()
        if row.market:expected=data[1].mean()-data[0].mean()
        else:expected=(data[1]-data[0]).mean()
        np.testing.assert_allclose(expected,row.diff,rtol=0,atol=1.e-12)
    selected=np.sort(rng.choice(x.n,20000,replace=False))
    for h in HORIZONS:
        r=d.iloc[selected].dropna(subset=["net"+str(h)])
        ix=r.z.to_numpy()
        gross=q.flat["cl"][ix+h]/q.flat["op"][ix+1]-1
        np.testing.assert_allclose(gross,r["move"+str(h)],atol=1.e-12)
        np.testing.assert_allclose(np.where(r.side==1,(1+gross)*.999/1.001-1,.999-(1+gross)*1.001),
                                    r["net"+str(h)],atol=1.e-12)
    return dict(features=len(labels),observations=x.n,hypotheses=len(summary),
                repeated_contrasts=len(joint),replay_rows=len(replay),return_sample=len(selected))


def main():
    q,x=inputs();labels,v=features()
    tests=validate_stats(q,x,labels,v)
    print("table checks",tests,flush=True)
    n,count=replicate(q,x,v)
    tests.update(independent_variants=n,independent_legs=count)
    doc("verified",tests)
    print(tests,flush=True)


if __name__=="__main__":main()
