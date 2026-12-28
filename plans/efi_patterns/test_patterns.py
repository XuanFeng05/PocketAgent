import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from force_bench import *
from force_screen import arms
from force_clusters import split
from sell_clock import delayed
from volume_controls import wls
from probe_data import probes,classify
from pair_data import DT as BAR
from efi_data import DT


class Indicator(unittest.TestCase):
    def test_mirror_higher_low(self):
        c=np.full(48,11.)
        c[25]=10;c[26:35]=10.6;c[35]=9.9
        good=np.ones(len(c),bool)
        t,p,r=reference(c,c,1,good)
        self.assertTrue(35 in t)
        self.assertEqual(p[t==35].item(),25)
        self.assertAlmostEqual(r[t==35].item(),.06)
        a=np.zeros(len(c));a[[25,35]]=[-100.,-65.]
        self.assertEqual(classify(a,t,p,1)[t==35].item(),1)
        self.assertEqual(classify(-a,t,p,-1)[t==35].item(),1)
        self.assertEqual(classify(np.zeros(len(c)),t,p,1)[t==35].item(),-1)
        self.assertEqual(classify(a*.9,t,p,1)[t==35].item(),1)
        c[26:35]=10.3
        self.assertFalse(35 in reference(c,c,1,good)[0])

    def test_last_tie_and_reclaim(self):
        c=np.full(60,11.)
        c[[25,27]]=10.
        l=c.copy();l[38]=9.90
        ok=np.ones(60,bool)
        t,p,r=reference(l,c,1,ok,intraday=True)
        self.assertEqual(p[t==38].item(),27)
        c[38]=9.99
        self.assertFalse(38 in reference(l,c,1,ok,intraday=True)[0])
        high=30-l
        self.assertTrue(38 in reference(high,30-c,-1,ok)[0])
        ok[38]=False
        self.assertFalse(38 in reference(high,30-c,-1,ok)[0])

    def test_prefix_for_every_field(self):
        rng=np.random.default_rng(448)
        c=np.exp(np.cumsum(rng.normal(0,.052,300)))
        vol=rng.integers(1e5,1e6,len(c)).astype(float)
        def calc(n):
            v=c[:n];return signals(np.arange(n),v,v*1.03,v*.97,vol[:n])
        all_=calc(len(c))
        for n in (30,49,58,100,136,195,277,298):
            x=calc(n)
            for key in FD.names:np.testing.assert_allclose(x[key],all_[key][:n],rtol=0,atol=0,equal_nan=True)

    def test_price_only_equal_volume(self):
        rng=np.random.default_rng(441)
        c=25+rng.normal(0,1,100)
        out=signals(np.arange(len(c)),c,c*1.01,c*.99,np.full(len(c),3.e4))
        np.testing.assert_array_equal(out["price"],out["continuous"])
        np.testing.assert_array_equal(out["fpos"],out["ppos"])

    def test_outside_day_can_reclaim_both_sides(self):
        close=np.full(60,10.)
        close[[27,30,40,41]]=[9.3,10.7,9.7,10.3]
        low=close-.1;high=close+.1
        low[42]=9.;high[42]=11.
        out=signals(np.arange(len(close)),close,high,low,np.ones(60))
        self.assertGreater(out["reclaim_low"][42],0)
        self.assertGreater(out["reclaim_high"][42],0)
        alt=probes(np.arange(60),close,high,low,np.ones(60))
        sides={int(d["side"][0]) for d in alt if d["window"][0]==20 and 42 in d["t"]}
        self.assertEqual(sides,{-1,1})

    def test_sub_tick_noise_is_a_tie(self):
        low=np.full(60,10.);close=low+.1
        low[25]=9.;low[29]=9.+1.e-13;low[42]=8.9
        close[42]=9.+1.e-13
        ok=np.ones(60,bool)
        i,p,_=reference(low,close,1,ok)
        self.assertEqual(p[i==42].item(),29)
        self.assertFalse(42 in reference(low,close,1,ok,intraday=True)[0])
        close[42]=9.01
        self.assertTrue(42 in reference(low,close,1,ok,intraday=True)[0])

    def test_volume_windows(self):
        hit=np.zeros(90,bool);hit[[20,23,65]]=True
        x=previous_count(hit,20)
        for t in range(90):self.assertEqual(x[t],hit[max(0,t-20):t].sum())
        self.assertEqual(x[20],0);self.assertEqual(x[23],1)
        self.assertEqual(x[40],2);self.assertEqual(x[44],0)
        vol=np.full(90,100.);vol[25]=200;vol[27]=210
        c=np.linspace(30,31,90)
        r=features(np.arange(90),c,vol,c,np.zeros(90,DT),hit.astype(int))
        self.assertTrue(r["shock"][25]);self.assertTrue(r["shock"][27])
        self.assertEqual(r["v_time20"][27],1)
        self.assertFalse(r["complete40"][39]);self.assertTrue(r["complete40"][40])

    def test_no_signal_during_gap(self):
        c=np.linspace(8,12,60);t=np.arange(60);t[34:]+=1
        v=signals(t,c,c+.1,c-.1,np.ones(60))
        self.assertFalse(v["ready"][34]);self.assertFalse(v["ready"][56])
        self.assertTrue(v["ready"][57])

    def test_two_comparison_arms_do_not_overlap(self):
        r=np.zeros(16,DT);r["code"]=np.tile(np.array([-4,-2,1,4]),4)
        v=np.zeros(16,FD);v["price"]=np.tile(np.array([-1,-2,4,4]),4)
        for side in [1,-1]:
            m=arms(r,v,side)
            for left,right in m.values():self.assertFalse(np.any(left&right))
            self.assertEqual(len(m),10)
        for left,right in split(r["code"]>0,r["code"]==4).values():
            self.assertFalse(np.any(left&right))


class Verification(unittest.TestCase):
    def test_equal_date_wls(self):
        t=np.array([0,0,0,1,1,1,1,2])
        d=np.array([1,1,0,0,0,0,1,0],bool)
        y=np.array([2,4,2,1,3,2,5,-20.],float)
        row=wls(t,d,3,[],[y])[0]
        self.assertAlmostEqual(row["diff"],2.)
        self.assertEqual(row["days"],2)
        self.assertEqual(row["left_n"],3)
        self.assertEqual(row["right_n"],4)

    def test_control_effect(self):
        t=np.repeat(np.arange(50),4)
        d=np.tile([False,False,True,True],50)
        cov=np.tile([1.,2.,2.,4.],50)
        y=cov*2.+.75*d+t
        self.assertAlmostEqual(wls(t,d,50,[cov],[y])[0]["diff"],.75)

    def test_delayed_never_crosses_stock_or_original_time_cap(self):
        q=Study.__new__(Study);q.S=2;q.T=50
        q.bars=np.zeros((q.S,q.T),BAR);q.flat=q.bars.reshape(-1);q.periods={"a":(0,50)}
        q.flat["op"]=10.
        q.flat["flag"]=VALID|SELL|BUY
        q.flat["op"][[6,9,19,38,52]]=[11.,12.,10.,14.,15.]
        z=np.array([5,8,15,32,51])
        gate=np.array([0,2,0,0,2])
        buys=np.array([18,58])
        a=delayed(q,"a",buys,z,gate,5,1)
        self.assertEqual(a.why.tolist(),["high","opposite","time"])
        self.assertEqual(a.exit.tolist(),[9,19,38])
        self.assertAlmostEqual(a.change.iloc[0],12/11-1)
        q.flat["flag"][9]=VALID|BUY
        b=delayed(q,"a",buys,z,gate,5,1)
        self.assertEqual(b.exit.iloc[0],10)
        q.flat["flag"][8]=BLOCK
        self.assertFalse(delayed(q,"a",buys,z,gate,5,1).valid.iloc[0])


if __name__=="__main__":unittest.main()
