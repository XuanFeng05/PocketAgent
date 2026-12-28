"""Fixtures for rules and controls. No quote files are needed."""
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from increment_data import *
from effects import measure,market_effect,bh
from event_study import details
from factor_replay import engine,admit
from rank_check import budgets,rank
from split_lift import anchored
from snapshot_states import make,ict
from slow_frames import context,time_fields
from last_pair import last_nodes
from freeze_catalog import alias
from sell_exit import delay,next_open
from pair_data import DT
from types import SimpleNamespace


class Statistics(unittest.TestCase):
    def test_day_clusters_not_trade_weighted(self):
        t=np.array([0]*10+[1]*2+[2],int)
        label=np.array([1]*9+[0,1,0,1])
        net=np.array([.1]*9+[0,.4,0,-.8])
        g=measure(t,net,net,label,t*0,10,20)
        self.assertAlmostEqual(g["diff"],.25)
        self.assertEqual(g["days"],2)
        self.assertEqual(g["paired_left"],10)

    def test_market_clock_disjoint(self):
        y=np.array([1.,np.nan,3.,np.nan]);z=np.array([np.nan,6.,np.nan,4.])
        r=market_effect(y,z,5)
        self.assertAlmostEqual(r["diff"],-3.)
        self.assertEqual(r["days"],4)
        with self.assertRaises(AssertionError):market_effect(y,y,5)

    def test_unknown_untouched(self):
        t=np.repeat(np.arange(3),3);net=np.tile([1.,-.5,2.],3)
        mask=np.tile([1,0,-1],3)
        a=details(t,net,net,mask,t*0,1,4,5,False,True)
        self.assertEqual(a["kept_n"],6)
        self.assertAlmostEqual(a["kept_net"],1.5)
        self.assertEqual(a["skip_loss"],3)
        self.assertEqual(a["miss_win"],0)
        self.assertAlmostEqual(a["within"],1.5)

    def test_holm_and_bh(self):
        p=np.array([.012,.005,.020,.4])
        np.testing.assert_allclose(holm(p),[.036,.020,.04,.4])
        np.testing.assert_allclose(bh(p),[.024,.020,.08/3.,.4])

    def test_alias(self):
        z=np.array([[-1,1,0],[-1,0,1],[-1,1,0],[0,0,1]],"i1")
        self.assertEqual(alias(z),[(0,1),(0,-1),(0,1),(3,1)])

    def test_capacity(self):
        n,p0,p1=budgets(np.array([2,2,0,5]),np.array([1,5,3,0]),2)
        np.testing.assert_allclose(n,2)
        np.testing.assert_allclose(p0,[.5,0.,0.,.4])
        np.testing.assert_allclose(p1,[1.,.4,2/3.,0.])

    def test_equal_slot_pnl(self):
        t=np.array([0,0,1,1]);y=np.array([.4,.2,.5,-.2])
        a=rank(t,y,np.ones(4),np.array([1,0,1,0],bool),1,6,20)
        self.assertAlmostEqual(a["net"],.45)
        self.assertAlmostEqual(a["base"],.225)
        self.assertEqual(a["seats"],2)
        full=rank(t,y,np.ones(4),np.array([1,1,0,0],bool),1,6,20)
        self.assertAlmostEqual(full["diff"],0.)

    def test_attribution(self):
        x=np.array([0,0,1,1]);y=np.array([0.,2.,-1.,1.])
        new=np.array([0,1,0,0],bool)
        d,t,s=anchored(x,y,new,np.ones(4,bool),np.array([1.,1.,0.,0.]))
        self.assertAlmostEqual(d,1.5);self.assertAlmostEqual(t,.5);self.assertAlmostEqual(s,1.)


class Causal(unittest.TestCase):
    def test_earlier_entry_changes_later_admission(self):
        offers=pd.DataFrame(dict(s=[0,0,0,0,1],id=np.arange(5),signal=[1,2,5,8,2],
                              next_t=[5,8,8,9,7],side=[1,1,-1,1,-1]))
        a=SimpleNamespace(side=1,id=0,keep=1)
        allow=admit(offers,np.array([[0,-1,0,1,0]]),[a])
        np.testing.assert_array_equal(allow[:,1],[0,1,1,1,1])
        taken=engine(offers,allow,SimpleNamespace(T=10))
        np.testing.assert_array_equal(taken[:,0],[1,0,1,1,1])
        np.testing.assert_array_equal(taken[:,1],[0,1,0,1,1])

    def test_indicators_prefix_invariance(self):
        rng=np.random.default_rng(52301)
        c=100+np.cumsum(rng.normal(0,1.,350));o=c+rng.normal(0,.8,len(c))
        h=np.maximum(o,c)+.5;l=np.minimum(o,c)-.5;v=rng.integers(100,5000,len(c)).astype(float)
        def calculate(n):
            return make(*[a[:n] for a in [o,h,l,c,v]])
        labels,full=calculate(350)
        for n in [56,105,237,289,334]:
            names,before=calculate(n)
            self.assertEqual(names,labels)
            np.testing.assert_array_equal(full[:n],before)

    def test_week_not_visible_early(self):
        d=pd.bdate_range("2011-01-03",periods=705)
        c=np.arange(len(d),dtype=float)+50;changed=c.copy()
        changed[609]=1.
        for tf in ("W-SUN","M"):
            f=context(d,tf)
            a=time_fields(np.arange(len(c)),c,c,f)
            b=time_fields(np.arange(len(c)),changed,c,f)
            np.testing.assert_allclose(a[:609],b[:609],equal_nan=True)
        self.assertEqual(a.shape[1],7)

    def test_original_ict_confirmation(self):
        from research_layer.ict_daily import detect_ict_setups
        rng=np.random.default_rng(55)
        c=50+np.cumsum(rng.normal(0,.7,2500));o=np.r_[c[0],c[:-1]]
        h=np.maximum(o,c)+.02;l=np.minimum(o,c)-.02
        a,b=ict(o,h,l,c)
        df=pd.DataFrame(dict(datetime=pd.bdate_range("2010-01-01",periods=len(c)),
                        open=o,high=h,low=l,close=c,volume=np.ones(len(c))))
        setups,sweeps=detect_ict_setups(df)
        self.assertTrue(len(sweeps)>0)
        np.testing.assert_array_equal(np.flatnonzero(a),[r["index"] for r in sweeps])
        np.testing.assert_array_equal(np.flatnonzero(b),[r["confirm_index"] for r in setups])

    def test_latest_node_and_delayed_exit(self):
        q=Study.__new__(Study);q.S=1;q.T=28
        q.bars=np.zeros((1,28),DT);q.flat=q.bars.reshape(-1)
        q.flat["flag"]=VALID|BUY|SELL;q.flat["op"]=10.
        q.flat["op"][5]=15.;q.flat["op"][8]=12.
        x=SimpleNamespace(z=np.array([1,4,7,10]),d=np.array([1,-1,-1,1]))
        barrier=np.zeros(q.T,int)
        d,days,net,closed,_=last_nodes(q,x,np.ones(4,bool),q.T,barrier)
        self.assertEqual(list(d),[1,-1])
        np.testing.assert_allclose(net,[profit(1,1.2),profit(-1,10/12.)])
        q.flat["flag"][8]=VALID|BUY
        q.flat["op"][9]=14.
        z=delay(q,x,x.z,np.array([1,0,1,1],bool),np.array([4]),q.T,20,next_open(q),barrier)
        self.assertTrue(z[0][0]);self.assertAlmostEqual(z[1][0],14/15-1)
        self.assertEqual(z[2][0],4);self.assertEqual(z[3][0],1);self.assertTrue(z[4][0])


if __name__=="__main__":unittest.main()
