"""Small deterministic tests, runnable without proprietary data or network."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from accounts import Accounts,Rule,BUY,SELL,BUY_C,SELL_C,VALID,np
from selection import weights
from own_history import prior_pct
from build_features import characteristics
from standalone import hits,nearest,marks
from recovery_audit import chronological,spaced
from pulse import CommonPulse
from within_stock import orthogonal,other_days
from time_control import attribution,roll_gain
from delta import Deviations
from calendar_control import donors
from price_guard import advance,TRIALS
from risk_check import test_paths as replay_stress
from types import SimpleNamespace

Q=VALID|BUY|SELL|BUY_C|SELL_C


class Causality(unittest.TestCase):
    def test_input_prefix(self):
        gen=np.random.default_rng(500);n=365
        o=10+gen.normal(size=(n,3));c=o+gen.normal(size=o.shape)*.2
        rate=gen.uniform(-.03,.03,(n,1))
        good=np.ones_like(c,bool)
        factors={k:gen.random(c.shape) for k in ("vol","rsi","d","atr")}
        def get(j):
            return characteristics(o[:j],np.maximum(o,c)[:j]+.1,np.minimum(o,c)[:j]-.1,c[:j],good[:j],good[:j],
              ~good[:j],{k:v[:j] for k,v in factors.items()},o[:j]*1.e7,rate[:j])
        v,f=get(n);z,g=get(283)
        np.testing.assert_array_equal(v[:283],z)
        self.assertEqual(len(f),41)
        for k,y in g.items():np.testing.assert_allclose(y,f[k][:283],err_msg=k,atol=1.e-10)

    def test_own_ranks(self):
        a=np.array([1.,2.,2.,np.nan,2.,5.,0.,9.])[:,None]
        v=prior_pct(a,4,2).ravel()
        self.assertTrue(np.isnan(v[1]) and np.isnan(v[3]))
        np.testing.assert_allclose(v[[2,4,5,6,7]],[.75,2/3,1,0,1])

    def test_deviations_use_past(self):
        z=Deviations(2,2);s=np.array([1])
        z.add(s,np.array([[3.,2.]]),1)
        ok,v=z.get(s,np.array([[16.,18.]]),1)
        self.assertTrue(ok[0])
        np.testing.assert_allclose(v,[[13,16]])
        z.add(s,np.array([[3.,2.]]),-1)
        self.assertFalse(z.get(s,np.array([[1.,1.]]),1)[0][0])

    def test_peers(self):
        x=np.arange(9.)[:,None]
        board=np.array([0,0,1,1,0,0,0,0,0]);v=np.arange(9.)
        v[1]=np.nan
        forbidden=np.array([True,False,True,False,True,False,False,False,False])
        y,_=nearest(x,board,v,np.array([0,2]),forbidden,k=2)
        self.assertAlmostEqual(y[0],5.5)
        self.assertTrue(np.isnan(y[1]))

    def test_same_day_ties_and_missing(self):
        t=np.array([5,5,5,5,6,6,8,8,8])
        s=np.array([1.,.5,.5,np.nan,0.,1.,2.,np.nan,np.nan])
        np.testing.assert_allclose(weights(t,s,2),[1,.5,.5,0,1,1,1,.5,.5])

    def test_cooldown(self):
        block=np.full((3,2),-1000)
        for t in (50,69,70):
            _,mask=hits(np.array([[.9,.91]],"f4"),np.array([2]),t,1,block)
            self.assertEqual(mask.all(),t!=69)
        self.assertEqual(spaced([0,19,20,21,39,40]),[0,20,40])

    def test_pulse_does_not_move(self):
        c=CommonPulse();r=[Rule("test","buy","exclude","b80")]
        for t in range(21):
            buy,_=c({"C":np.array([.03 if not t else .8])},r,.9,False)
            self.assertEqual(buy[0,0],t==20)

    def test_pairing_does_not_use_own_clock(self):
        a=np.arange(30);j=donors(a,a,a,a%3,a)
        self.assertTrue(np.all(j!=a))
        np.testing.assert_array_equal(j%3,np.broadcast_to(a%3,j.shape))

    def test_matching_excludes_near_dates(self):
        y=np.arange(10.)[:,None];y[1]=np.nan
        r,n=other_days(y,np.array([3]),np.array([0]),exclude=2,minimum=1)
        self.assertEqual(n[0],5)
        self.assertAlmostEqual(r[0],np.mean([0,6,7,8,9]))

    def test_two_way(self):
        rng=np.random.default_rng(15);v=rng.random((42,13))>.2
        y=rng.random((42,1))+rng.random((1,13))
        self.assertLess(abs(orthogonal(y,v)).max(),1.e-8)

    def test_valuation_requires_permission_and_clear_window(self):
        p=np.zeros((4,3),dtype=[("open","f8"),("close","f8"),("flag","u2"),("barrier","u2")])
        p["open"]=5;p["close"]=6;p["flag"]=Q;p["flag"][1,1]=VALID|SELL;p["barrier"][3,2]=1
        fill,ok,y,_,_=marks(p,0,np.arange(3),3,1)
        np.testing.assert_array_equal(fill,[True,False,True])
        np.testing.assert_allclose(y,[.2,np.nan,np.nan],equal_nan=True)


class Funds(unittest.TestCase):
    def begin(self,rule):
        self.f=Accounts(1,[rule])
    def step(self,t,warning=False,quality=.6,buy=False,op=10.,cl=10.,flag=Q):
        return self.f.step(t,np.array([op]),np.array([cl]),np.array([flag]),
              np.array([[buy]]),np.array([[warning]]),quality=np.array([quality]))[0,0]

    def test_scheduled_sell_tplusone(self):
        self.begin(Rule("s","early"))
        self.step(1,buy=True,warning=True)
        self.assertEqual(self.f.sells[0,0],0)
        cash=self.step(2,warning=True,op=12.,cl=7.)
        self.assertAlmostEqual(cash,1.2*.999/1.001)
        self.assertEqual(self.f.sells[0,0],1)

    def test_sell_lock_continues(self):
        self.begin(Rule("s","avoid"))
        self.step(1);self.step(2,warning=True,flag=Q^SELL)
        self.assertEqual(self.f.sells[0,0],0)
        self.step(3,op=8.)
        self.assertEqual(self.f.sells[0,0],1)
        self.assertAlmostEqual(self.f.cash[0,0],.8*.999/1.001)

    def test_only_one_exit_per_warning(self):
        self.begin(Rule("s","avoid",recovery=.5))
        self.step(1);self.step(2,warning=True,quality=.01)
        self.step(3,quality=.5)
        self.assertEqual(self.f.shares[0,0],0.)
        self.step(4,quality=.51,flag=Q^BUY)
        self.step(5,quality=.52)
        self.step(6,quality=.8);self.step(7,warning=True,quality=.05)
        self.assertGreater(self.f.shares[0,0],0.)
        self.assertEqual(self.f.sells[0,0],1)
        self.assertEqual(self.f.buys[0,0],2)

    def test_cash_initial(self):
        self.begin(Rule("s","avoid",recovery=.5))
        self.step(1,warning=True,quality=.06)
        self.step(2,quality=np.nan)
        self.assertEqual(self.f.cash[0,0],1.)
        self.step(3,quality=.7)
        self.assertEqual(self.f.buys[0,0],1)
        self.assertEqual(self.f.sells[0,0],0)

    def test_buy_back_at_close_and_retry(self):
        self.begin(Rule("s","avoid",cap=3))
        self.step(1);self.step(2,warning=True)
        self.step(3);self.step(4,flag=Q^BUY_C)
        self.assertEqual(self.f.shares[0,0],0.)
        self.step(5,op=8.)
        self.assertEqual(self.f.buys[0,0],2)
        self.assertAlmostEqual(self.f.shares[0,0],(.999/1.001)/(8*1.001))

    def test_exit_at_fixed_close(self):
        self.begin(Rule("s","buy",cap=3))
        self.step(1,buy=True)
        self.step(2)
        self.assertGreater(self.f.shares[0,0],0.)
        self.assertAlmostEqual(self.step(3,cl=13.),1.3*.999/1.001)
        self.assertEqual(self.f.shares[0,0],0.)

    def test_alert_at_float32_boundary(self):
        v=np.array([.80,.10,.50,.51,.07,.07,.40],"f4")
        a,n,events=chronological(1,v,np.full(7,Q),np.ones(7),np.ones(7),0,7)
        self.assertEqual(n,1)
        self.assertEqual(events[0][:3],(1,2,4))
        self.assertAlmostEqual(a,(.999/1.001)**2)

    def test_shift_and_attribution(self):
        rng=np.random.default_rng(8);x=rng.normal(0,.02,(37,3));b=x>0
        part=attribution(x,b)
        np.testing.assert_allclose(part.sum(0),((b.astype(float)-1)*x).sum(0),atol=1.e-13)
        v=roll_gain(x,x,b,b,np.zeros(3))
        np.testing.assert_allclose(v[0],np.expm1(2*(x*b).sum(0)),atol=1.e-13)

    def test_price_guard_waits_for_following_open(self):
        p=np.zeros((8,1),dtype=[("close","f8"),("flag","u2")])
        p["flag"]=Q;p["close"][:,0]=[9,10,11,12,13,12,13,15]
        p["flag"][4,0]=Q^BUY
        self.assertEqual(advance(p,0,1,7,11.),5)
        self.assertEqual(advance(p,0,1,4,11.),4)
        self.assertEqual(advance(p,0,1,2,9.),2)

    def test_rebound_replay_uses_original_atr(self):
        # The risk signal is at index 1. Sale at 10 and known ATR=1 imply a
        # close above 11 can cause a fresh purchase, but not on the same day.
        p=np.zeros((8,1),dtype=[("open","f8"),("close","f8"),("flag","u2"),("atr","f8")])
        p["flag"]=Q;p["open"][:,0]=[10,10,10,10,12,15,16,17]
        p["close"][:,0]=[10,10,10,11.5,11.9,15.5,16.5,17]
        p["atr"][:]=.9;p["atr"][2,0]=.1
        h=np.zeros((8,1,6),dtype="f4")
        h[:,0,2]=[.6,.1,.15,.2,.2,.6,.4,.5]
        a=replay_stress(SimpleNamespace(span=lambda period:(0,8)),p,h,h,np.array([0]),np.array([1]),7,TRIALS).set_index("rule")
        self.assertEqual(a.loc["middle","sells"],1)
        self.assertAlmostEqual(a.loc["atr1","value"]/a.loc["middle","value"],16/12)
        self.assertAlmostEqual(a.loc["atr2","value"],a.loc["middle","value"])


if __name__=="__main__":unittest.main()
