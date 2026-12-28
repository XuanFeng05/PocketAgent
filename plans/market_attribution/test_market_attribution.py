import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from timing_data import *
from market_gates import definitions,compare,exposure_dates
from benchmarks import market_path
from cash_clock import market_marks,Book,drawdown
from match_universe import broad_path,nearest
from sample_five import lottery,schedule,equity
from attribution import weights,group_index
from pacing import acceptable
from placebo import circular
from wait_entry import find_confirmed,mark
from types import SimpleNamespace


def make(n=80,m=5):
    panel=np.zeros((n,m),dtype=DT)
    panel["valid"]=1;panel["flag"]=VALID|BUY|SELL|BUY_C|SELL_C
    panel["open"]=10;panel["close"]=10
    q=SimpleNamespace(T=n,S=m,days=np.array(pd.bdate_range("2018-01-01",periods=n).strftime("%Y-%m-%d")),
                      span=lambda p:(0,n))
    return q,panel


class Matched(unittest.TestCase):
    def test_close_vs_open(self):
        q,p=make()
        p["close"][20]=12;p["open"][20]=11
        close=market_path(p,0,10,20,0,1)[0]
        op=market_path(p,0,10,20,1,1)[0]
        self.assertAlmostEqual(close[0],profit(1,1.2))
        self.assertAlmostEqual(op[0],profit(1,1.1))
        self.assertAlmostEqual(market_path(p,0,10,20,1,-1)[0][0],profit(-1,1.1))
        self.assertAlmostEqual(close[1],profit(1,1.))

    def test_daily_membership_and_eligibility(self):
        q,p=make()
        p["valid"][0,0]=0
        p["flag"][1,1]=VALID|SELL
        p["close"][20]=[50,50,10,11,12]
        p["barrier"][10:,2]=1
        y,n=market_path(p,0,4,20,0,1)
        self.assertEqual(n[0],2)
        self.assertAlmostEqual(y[0],profit(1,1.15))
        val,start,valid,broad,quoted,exec_=broad_path(p,0,20,0,1)
        self.assertEqual(start.sum(),3)
        self.assertEqual(valid.sum(),2)
        self.assertEqual(broad.sum(),3)

    def test_freeze_on_unknown_action(self):
        q,p=make()
        p["close"][39]=15
        p["barrier"][40:,0]=1
        p["close"][40:,0]=700
        a=market_marks(p,0,60)
        self.assertAlmostEqual(a[39,0],1.1)
        self.assertAlmostEqual(a[40,0],1.1)
        self.assertAlmostEqual(a[-1,0],1.1)
        self.assertAlmostEqual(a[-1,1],1.1)

    def test_matches_same_board(self):
        y=np.arange(7,dtype=float)
        features=np.array([[0.,1.,2.,3.,4.,5.,6.]])
        stocks=np.array([2,5])
        board=np.array([0]*4+[1]*3)
        peers=np.ones(7,bool);peers[stocks]=False
        result,_=nearest(y,features,board,stocks,peers,k=2)
        np.testing.assert_allclose(result,[2.,5.])
        peers[4]=False
        self.assertTrue(np.isnan(nearest(y,features,board,stocks,peers,k=2)[0][1]))

    def test_three_weightings(self):
        t=np.array([2,2,2,4,25])
        v=np.array([1.,1.,1.,3.,8.])
        self.assertAlmostEqual(np.average(v,weights=weights(t,"date")),4.)
        self.assertAlmostEqual(np.average(v,weights=weights(t,"trade")),2.8)
        self.assertAlmostEqual(np.average(v,weights=weights(t,"wave")),5.)
        self.assertEqual(group_index(t).tolist(),[0,0,0,0,1])

    def test_synthetic_signal_days(self):
        y=np.array([.4,.2,np.nan,-.2,-.4,np.nan])
        d=compare(y,np.array([True]*3+[False]*3))
        self.assertAlmostEqual(d["diff"],.6)
        self.assertEqual((d["yes"],d["no"]),(2,2))
        self.assertEqual(exposure_dates([1,1,4,21,22,41]),[1,21,41])

    def test_calendar_shift(self):
        w=np.array([.5,.25,.25,0]);f=np.array([1.,0,3.,5.])
        z=circular(f,w)
        self.assertAlmostEqual(z[0],1.25)
        self.assertAlmostEqual(z.mean(),f.mean())


class Allocation(unittest.TestCase):
    def test_empty_eligibility(self):
        q,p=make()
        p["flag"][1]=SELL|VALID
        y,buys,blocked=equity(p,np.arange(q.S),0)
        self.assertEqual(buys,0);self.assertFalse(y.any())

    def test_no_substitution_and_delay(self):
        q,p=make()
        p["flag"][2,0]=SELL|VALID
        p["close"][21]=12.
        p["open"][3]=12.
        y,n=mark(p,1,1,np.arange(q.S))
        self.assertEqual(n,4)
        self.assertAlmostEqual(y[:,-1].mean(),profit(1,1.2)*.8)
        z,n=mark(p,1,2,np.arange(q.S))
        self.assertAlmostEqual(z[:,-1].mean(),profit(1,1.))
        self.assertEqual(find_confirmed(1,3,[1,0,0,0,1,0]),4)
        self.assertEqual(find_confirmed(1,2,[1,0,0,0,1,0]),-1)

    def test_random_subset_without_replacement(self):
        for n in [1,4,5,6,100]:
            picks=lottery(n,400,5,300,2)
            self.assertTrue((picks>=0).all() and (picks<n).all())
            self.assertTrue((np.diff(np.sort(picks,axis=1),axis=1)>0).all())
        ctr=np.bincount(lottery(10,12000,5,300,2).reshape(-1))
        self.assertLess(np.abs(ctr-6000).max(),240)

    def test_cycle_spacing(self):
        q,p=make()
        obj=SimpleNamespace(t=np.array([0,1,3,5,6,7,20,21,22]),s=np.array([0,1,2,3,4,1,2,1,3]),
                  d=np.ones(9))
        dates=schedule(q,obj,"test",np.ones(q.T,bool),gap=4)
        self.assertEqual([t for t,l,s in dates],[0,5,20])
        self.assertTrue(acceptable(41,37,None,None,None,None,"gap4"))
        self.assertFalse(acceptable(40,37,None,None,None,None,"gap4"))

    def test_funded_cash(self):
        q,p=make();bk=Book.__new__(Book)
        bk.P=p;bk.lo=0;bk.hi=80;bk.q=q;bk.p="demo";bk.cache={};bk.markets={}
        bk.days=[0,1,2,3];bk.groups={}
        for t in bk.days:
            bk.groups[t]=dict(stock=np.array([0,1]),ok=np.array([True,False]),filled=np.array([0]),
                 release=np.array([t+3]),endpoint=np.array([t+3]),kind=np.array([False]),
                 ratio=np.array([1.1]),marked=np.array([False]))
        a,f,nav,_,_=bk.apply(np.ones(80,bool),1,min_names=5)
        self.assertEqual(a["batches"],2)
        self.assertEqual(f.t.tolist(),[0,3])
        self.assertAlmostEqual(a["end"],(1+.2*profit(1,1.1))**2)
        self.assertAlmostEqual(nav[3],1+.2*profit(1,1.1))

    def test_drawdown(self):
        self.assertEqual(drawdown(np.array([1.,1.2,1.15,.6,.7,2.])) ,(.5,1,3))

    def test_gates_are_point_in_time(self):
        u=np.arange(460)
        d=pd.DataFrame(dict(b=.1*(1+np.sin(u)),a=.1+np.cos(u)*.05,net=np.cos(u)*.3,inc=(1+np.cos(u))/2,
            below=(1+np.sin(u))/2,wide=(u%17)/100.,ret=.06*np.sin(u),strength=(1+np.sin(2*u))/2))
        d["gate"]=(d.b>=.2)&(d.a>=.1)
        full=definitions(d)
        for n in (37,252,351):
            for k,a in definitions(d.iloc[:n]).items():np.testing.assert_array_equal(a,full[k][:n])


if __name__=="__main__":unittest.main()
