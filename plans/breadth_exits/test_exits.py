"""Deterministic unit cases. No market files needed."""
import unittest
from rules import LOOKUP,Rule
from sell import simulate
from bar_audit import one
from tape import np,COST,drawdown
from linked import curve_details
from duration import left_tail, mature, schedules
from tape import pd


def fake():
    a={k:np.ones((20,1)) for k in ("o","h","l","c","valuation","ema13","ema26","rsi")}
    a.update(active=np.ones(1,bool),signal_atr=np.array([.05]),original_mean=np.array([1.2]),
             strict=np.full((20,1),.75),limit=np.full((20,1),.70),tick=np.full((20,1),.0001),
             B=np.full((21,1),.4),quoted=np.ones((20,1),bool),blocked=np.zeros((20,1),bool))
    return a


def bar(x,k,o,h,l,c):
    for key,v in zip(("o","h","l","c","valuation"),(o,h,l,c,c)):x[key][k-1]=v


def run(x,k,**kw):
    return simulate(LOOKUP[k] if isinstance(k,str) else k,x,**kw)


class ExitTests(unittest.TestCase):
    def test_expected_shortfall_fractional_mass(self):
        loss=np.array([.5,-.4,-.1,.1])
        weights=np.array([.2,.02,.10,.68])
        self.assertAlmostEqual(left_tail(loss, weights),-.22)
        self.assertAlmostEqual(left_tail(loss, weights,1.),weights@loss)
    def test_matured_history_does_not_depend_on_outcome(self):
        cal=pd.DataFrame(dict(event=np.arange(15),t=np.arange(15)*20,
            date=np.arange(15)*20, mark=np.arange(1,16)*20))
        prior=mature(cal,14,12)
        self.assertEqual(prior.tolist(),list(range(2,14)))
        cal.loc[13,"mark"]=281
        prior=mature(cal,14,0)
        self.assertEqual(prior.tolist(),list(range(13)))
        age=np.full(15,12.5)
        self.assertEqual(schedules(age,[prior])[0],13)
        age[13:]=2
        self.assertEqual(schedules(age,[prior])[0],13)
    def test_T1(self):
        x=fake()
        bar(x,1,1.,1.25,.65,.99)
        self.assertEqual(run(x,"box15_10").day[0],20)
        self.assertEqual(run(x,"box15_10").reason[0],0)
        self.assertAlmostEqual(run(x,"hold20").path[0,0],.99*COST-1)
    def test_first_peak_survives_no_quote(self):
        x=fake()
        bar(x,1,1.,1.25,.9,1.10)
        x["quoted"][1:5]=False
        x["h"][1:5]=x["c"][1:5]=x["l"][1:5]=x["o"][1:5]=0
        z=run(x,"tr10_8")
        self.assertEqual(z.day[0],6)
        self.assertEqual(one(LOOKUP["tr10_8"],x,0)[0],6)
        self.assertEqual(run(x,"tr10_8",peak_start=2).day[0],20)
    def test_both_touch_and_gap(self):
        x=fake()
        bar(x,2,1,1.21,.89,1.01)
        for mode,expected in (("low_first",.9),("high_first",1.15)):
            z=run(x,"box15_10",mode=mode)
            self.assertEqual(z.day[0],2)
            self.assertAlmostEqual(z.price[0],expected)
            np.testing.assert_allclose(z.path[1:],expected*COST-1)
        bar(x,2,.81,.9,.75,.84)
        self.assertAlmostEqual(run(x,"sl10").price[0],.81)
        bar(x,2,1.2,1.22,1.05,1.1)
        self.assertAlmostEqual(run(x,"tp15").price[0],1.2)
    def test_unfilled_is_cash(self):
        x=fake()
        x["active"][0]=False
        bar(x,2,.5,2,.4,1.9)
        z=run(x,"box15_10")
        self.assertEqual(z.reason[0],1)
        self.assertTrue((z.path==0).all())
    def test_locked_stop_queues_over_suspension(self):
        x=fake()
        bar(x,2,.85,.85,.85,.85)
        x["limit"][1]=.85
        x["quoted"][2]=False
        bar(x,4,.8,.9,.79,.81)
        z=run(x,"sl10")
        self.assertEqual((z.day[0],z.signal[0],z.locked[0]),(4,2,2))
        self.assertAlmostEqual(z.price[0],.80)
        self.assertEqual(z.execution[0],1)
    def test_last_day_unavailable(self):
        x=fake()
        x["quoted"][-1]=False
        x["valuation"][-1]=1.05
        z=run(x,"hold20")
        self.assertTrue(z.residual[0])
        self.assertAlmostEqual(z.path[-1,0],1.05*COST-1.)
    def test_suspended_time_exit(self):
        x=fake();x["quoted"][4]=False
        z=run(x,"time5")
        self.assertEqual((z.day[0],z.reason[0]),(6,6))
    def test_trailing_order_is_causal(self):
        x=fake()
        bar(x,2,1,1.2,.98,1.16)
        bar(x,3,1.08,1.11,1.,1.07)
        slow=run(x,"tr10_8")
        fast=run(x,"tr10_8",mode="high_first")
        self.assertEqual(slow.day[0],3)
        self.assertAlmostEqual(slow.price[0],1.08)
        self.assertEqual(fast.day[0],2)
        self.assertAlmostEqual(fast.price[0],1.104)
        bar(x,2,1,1.2,.98,1.04)
        self.assertAlmostEqual(run(x,"tr10_8").price[0],1.104)
        self.assertEqual(run(x,"prior10_8").day[0],3)
    def test_fee_and_tick(self):
        x=fake();x["tick"][:]=.003
        bar(x,2,1,1.18,.8,1.05)
        self.assertAlmostEqual(run(x,"tp15").price[0],1.152)
        z=run(x,"tp15",friction=.002)
        self.assertAlmostEqual(z.path[-1,0],1.152*.997/1.001-1)
    def test_close_to_next_open_and_prior_intent(self):
        x=fake()
        bar(x,1,1,1.2,.88,1.16)
        bar(x,2,.9,.99,.89,.97)
        z=run(x,"closeTP10")
        self.assertEqual(z.day[0],2)
        self.assertAlmostEqual(z.price[0],.9)
        self.assertEqual(z.signal[0],1)
        self.assertEqual(z.reason[0],7)
    def test_never_reinvest_or_see_future(self):
        x=fake()
        bar(x,4,1,1.25,.97,1.05)
        a=run(x,"tp10")
        bar(x,5,.5,1.,.1,.3)
        bar(x,19,7.,11.,6.,10.)
        b=run(x,"tp10")
        np.testing.assert_array_equal(a.path,b.path)
        self.assertEqual(b.reason[0],2)
    def test_conditions_prior_to_exit(self):
        x=fake()
        x["ema26"][:]=1.01
        z=run(x,"failure26")
        self.assertEqual(z.day[0],4)
        x["B"][1:4]=.08
        z=run(x,"brelapse")
        self.assertEqual(z.day[0],5)
    def test_chained_drawdown(self):
        marks=np.array([[.10,-.02],[-.10,-.10]])
        dates=np.array([["1","2"],["3","4"]])
        stats,q=curve_details(marks,dates,"0")
        self.assertAlmostEqual(q[-1],.81)
        self.assertAlmostEqual(stats["drawdown"],1-.81/1.1)
        self.assertGreater(stats["drawdown"],max(drawdown(1+marks)))


if __name__=="__main__":unittest.main()
