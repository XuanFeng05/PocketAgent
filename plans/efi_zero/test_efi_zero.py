"""Synthetic checks, no market files or network required."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from efi_daily import groups
from efi_events import *
from efi_stats import hac,holm,blocks,contrast
from efi_match import att,demean
from efi_paths import ix_runs


class Shape(unittest.TestCase):
    def test_user_and_mirror(self):
        for side in [1,-1]:
            e=-side*np.array([100.,60.,29.,15.,7.5,0.])
            code,r=points(e)
            self.assertEqual((code*side).tolist(),[1,2,4,3,3,0])
            self.assertEqual(r[4],.5)

    def test_two_slopes_required(self):
        e=np.array([-10.,-20.,-6.,-6.,-2.,1.,.1])
        self.assertEqual(points(e)[0].tolist(),[1,1,2,1,2,-1,-2])

    def test_decay_without_up_day(self):
        c=np.array([11.,10.,10.,10.])
        v=np.full(4,135.)
        e=avg(np.diff(c,prepend=c[0])*v,2)
        np.testing.assert_allclose(e,[0.,-90.,-30.,-10.])
        self.assertEqual(points(e)[0][-1],4)
        self.assertEqual(points(-e)[0][-1],-4)

    def test_price_can_drop_further(self):
        e=avg(np.array([0.,-135.,0.,-6.]),2)
        self.assertAlmostEqual(e[-1],-14.)
        self.assertEqual(points(e)[0][-1],4)

    def test_same_day_information_only(self):
        dt=Calendar(pd.bdate_range("2019-02-01",periods=310))
        rng=np.random.default_rng(1627)
        close=20+np.cumsum(rng.normal(0,.1,310));v=rng.uniform(1.e5,5.e6,len(close))
        def r(n):return one(np.arange(n),close[:n],close[:n]+.2,close[:n]-.3,v[:n],dt)
        full=r(310)
        for n in [48,151,152,185,248,306]:
            short=r(n)
            for name in DT.names:
                np.testing.assert_allclose(full[0][name][:n],short[0][name],equal_nan=True,rtol=0,atol=0)

    def test_incomplete_week_never_used(self):
        dt=Calendar(pd.bdate_range("2022-01-03",periods=180))
        t=np.arange(170);c=np.arange(170,dtype=float)+.15
        prev=dt.trend(t,c)
        self.assertEqual(prev[133],0)
        self.assertEqual(prev[134],1)
        rev=c.copy();rev[136:140]=3.
        now=dt.trend(t,rev)
        self.assertTrue((now[135:139]==1).all())
        self.assertEqual(now[139],-1)

    def test_run_boundaries(self):
        s=np.array([2,2,2,2,2,2,2,5]);t=np.array([0,1,2,4,5,6,7,8])
        i,a,rank=ix_runs(s,t,np.array([1,2,4,1,-1,-2,-4,-4]))
        self.assertEqual(i.tolist(),[0,3,4,7])
        self.assertEqual(a.tolist(),[2,8,6,7])
        self.assertEqual(rank.tolist(),[1,2,3,1,1,2,3,1])

    def test_price_and_band_mirror(self):
        a=np.zeros(6,REC)
        a["flags"]=[UP|BAND,UP|OUTSIDE,UP,DOWN|SELL_BAND,DOWN|SELL_EXT,DOWN]
        self.assertEqual(level(a,1).tolist(),[2,3,1,0,0,0])
        self.assertEqual(level(a,-1).tolist(),[0,0,0,2,3,1])

    def test_ledger_timing(self):
        from pair_data import DT as BAR
        q=Study.__new__(Study);q.S=1;q.T=70
        q.bars=np.zeros((1,70),BAR)
        q.bars["flag"]=VALID|BUY|SELL|BUY_C|SELL_C
        q.bars["op"]=11.;q.bars["cl"]=13.;q.bars["cl"][0,7]=12.
        q.bars["flag"][0,3]=VALID|SELL
        q.bars["flag"][0,8]=BLOCK
        st=np.zeros((1,70),DT);st["flags"][0,[2,66]]=MASK
        a=pack(q,st,slice(0,1))
        self.assertAlmostEqual(a["ret"][0,0],12/11-1.)
        self.assertFalse(clock(a,1,0,70)[0])
        self.assertTrue(clock(a,-1,0,70)[0])
        self.assertTrue(np.isnan(a["ret"][0,1]))
        self.assertFalse(clock(a,-1,0,7)[0])
        self.assertTrue(np.isnan(a["ret"][1]).all())


class Statistics(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([.006,.001,.3,.04]),[.018,.004,.3,.08])
        np.testing.assert_allclose(holm([.02,.025,.031]),[.06,.06,.06])

    def test_hac_zero_lag_and_gaps(self):
        a=np.array([1.,2.,np.nan,4.,3.])
        v=hac(a,0)
        self.assertAlmostEqual(v["se"],np.nanstd(a,ddof=1)/2)
        self.assertAlmostEqual(v["diff"],2.5)
        e=np.nan_to_num(a-2.5)
        self.assertAlmostEqual(hac(a,1)["se"]**2,(e@e+e[:-1]@e[1:])/12)
        self.assertEqual(blocks(np.ones(8),3,100)["block_lo"],1.)

    def test_weights_and_common_dates(self):
        a=np.zeros((3,3));b=a.copy()
        a[:,0]=[100,1,1];a[:,1]=[200,4,10]
        b[:,0]=[2,4,0];b[:,1]=[2,8,0]
        result,delta=contrast(a,b,1,20)
        self.assertAlmostEqual(result["diff"],1.5)
        self.assertEqual(result["days"],2)
        self.assertTrue(np.isnan(delta[-1]))

    def test_control_group_disjoint(self):
        d=np.arange(5,dtype=float).reshape(1,5,1)
        g=groups(d)
        self.assertEqual(g["rest"][0,0],6)
        self.assertEqual(g["slow"][0,0],3)
        self.assertEqual(g["rule"][0,0],4)
        self.assertEqual(g["twice"][0,0],7)

    def test_exact_strata(self):
        t=np.array([0,0,0,0,1,1,1])
        y=np.array([.3,.7,-.1,-.3,.5,-.7,.33])
        arm=np.array([True,True,False,False,True,True,False])
        x=np.array([0,0,0,0,0,1,0])
        a,b=att(t,y,2,arm,[(x,2)])
        np.testing.assert_allclose(a[:,0],[2,1]);np.testing.assert_allclose(b[:,1],[-.4,.33])
        u=demean(np.repeat([0,1],2),np.tile([0,1],2),np.array([1,3,2,4]))
        np.testing.assert_allclose(u,np.zeros(4),atol=1.e-9)


if __name__=="__main__":unittest.main()
