"""Portable tests + checks against the original entry study and independent quotes."""
from factors import np,pd,states,OUT,inputs,build,library,WALLET
from measure import one_day,HORIZONS,ALL,COST
from unittest import TestCase,main
import sys,json


class Integrity(TestCase):
    def test_matched_sets(self):
        ok=np.array([1,1,1,0],dtype=bool)
        x=one_day(np.ones(4,bool),ok,np.array([.02,-.04,.03,0]),
                  ok,ok*.6,ok*.1,np.array([1,1,2,2]))
        self.assertAlmostEqual(x[0,ALL.index("peer_ret")],-.01)
        self.assertAlmostEqual(x[1,ALL.index("peer_wins")],.5)
        self.assertAlmostEqual(x[2,ALL.index("peer_ret")],.03)
        self.assertAlmostEqual(x[0,ALL.index("day_ret")],.01/3)
        self.assertEqual(x[3,ALL.index("missing")],1)
        self.assertEqual(x[3,ALL.index("n")],0)

    def test_signs_and_streaks(self):
        d=pd.DataFrame(dict(close=np.arange(1.,221.)))
        d["high"]=d.close+.1
        d["low"]=d.close-.1
        d["open"]=d.close-.05
        d["volume"]=1.
        d.index=pd.bdate_range("2016-01-04",periods=len(d))
        from triggers import daily_signals
        s=daily_signals(d,d.resample("W-FRI").last())
        labels,z=states(d,s)
        self.assertEqual(z.shape,(len(d),100))
        self.assertTrue(z[-1,[0,6,8,31,41,57,62,95,97]].all())
        self.assertFalse(z[-1,[1,7,9,32,42,51,63,96,98]].any())
        self.assertTrue((z[s.eligible.values,51:58].sum(1)==1).all())
        d2=d.copy()
        d2.iloc[-1,:4]*=2
        _,z2=states(d2,daily_signals(d2,d2.resample("W-FRI").last()))
        self.assertTrue(np.array_equal(z[:-1],z2[:-1]))


def audit():
    m=pd.read_csv(OUT/"metrics.csv")
    f=pd.read_csv(OUT/"screen.csv")
    y=pd.read_csv(OUT/"yearly.csv")
    assert len(f)==400 and len(y)==6400 and len(m)==1200
    assert (f.samples>=f.spaced_n).all() and (f.spaced_n>0).all()
    assert (f.lo<f.day_edge).all() and (f.day_edge<f.hi).all()
    assert not f[["day_edge","peer_edge","sy_edge","spaced_edge","lo","hi"]].isna().any().any()
    prev=WALLET.parent/"entry_study_20261127"
    base=pd.read_csv(prev/"summary.csv")
    subsets=pd.read_csv(prev/"subgroups.csv")
    count=0
    for r in m[(m.id==99)&(m.period!="early")].itertuples():
        ref=base[(base.period==r.period)&(base.h==r.h)].iloc[0]
        sub=subsets[(subsets.period==r.period)&(subsets.h==r.h)&(subsets.group=="nonoverlap")].iloc[0]
        assert r.samples==ref.samples and r.spaced_n==sub.samples
        assert np.allclose([r.wins,r.ret,r.day_edge,r.sy_edge,r.spaced_edge],
             [ref.win,ref.ret,ref.delta_date_ret,ref.delta_stockyear_ret,sub.delta_date_ret],atol=1e-10,rtol=0)
        count+=1
    for h in HORIZONS:
        x=f[f.h==h].set_index("id")
        pool=int(base[(base.period=="full")&(base.h==h)].iloc[0].pool)
        for ids in [range(15,23),range(23,31),range(51,58)]:
            assert x.loc[list(ids),"samples"].sum()==pool
        assert x.loc[97,"samples"]<=x.loc[95,"samples"]
        assert x.loc[98,"samples"]<=x.loc[96,"samples"]
    names,dates,bars=inputs()
    flags=np.load(OUT/"states.npy",mmap_mode="r")
    sample=0
    for sym in ("002230.SZ","002290.SZ","600519.SH","000001.SZ","300750.SZ","688981.SH"):
        for cutoff in ("2014-06-26","2021-09-10","2024-11-22","2026-08-24"):
            t=dates.searchsorted(cutoff)
            i=names.index(sym)
            if bars[i,t,5]<1:continue
            frame=next(q for p in library().panels if (q:=p.day(sym,dates[t])) is not None)
            frame[["open","high","low","close"]]*=bars[i,t,2]
            _,z=build(frame)
            assert np.array_equal(z[-1],np.unpackbits(flags[i,t],bitorder="little")[:100])
            sample+=1
    results=dict(replayed_baselines=count,partition_checks=12,asof_snapshots=sample,states=99,horizons=4)
    print(results)
    (OUT/"audit.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__=="__main__":
    if "--audit" in sys.argv: audit()
    else: main()
