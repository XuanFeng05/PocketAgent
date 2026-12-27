"""No market files needed for the methodological checks."""
import unittest
from types import SimpleNamespace
from archive import np,pd,DT
from engine import confirm_names,screen,shock,tradable,executable
from risk import drawdown,horizon
from market import anchors,confirm,signals
from dense import best
from inference import calendar_draws,rademacher
from bootstrap_clock import clock_sum
from dispersion import draw


def model(n=5,days=10):
    b=np.zeros((days,n),dtype=DT)
    for k in ("c","o","op","px"):b[k]=10
    b["valid"]=1;b["amt"]=3.e7;b["vol"]=1.
    b["flags"][:,:,2]|=64
    return SimpleNamespace(bar=b,star=np.zeros(n,bool),gem=np.zeros(n,bool),
        names=[str(i) for i in range(n)],days=["2020-01-01"]*days)


class TestRules(unittest.TestCase):
    def test_causal_schedule(self):
        from itertools import product
        from when import take_probability
        q=np.array([.2,.7,1.,0.,.4,.8,.2])
        for h in (1,3,5):
            exact=np.zeros(len(q))
            for outcome in product((False,True),repeat=len(q)):
                prob=np.prod(np.where(outcome,q,1-q))
                next_free=0
                for t,y in enumerate(outcome):
                    if y and t>=next_free:
                        exact[t]+=prob
                        next_free=t+h
            actual=take_probability(q,h)
            np.testing.assert_allclose(exact,actual)
            np.testing.assert_allclose(take_probability(q[:4],h),actual[:4])

    def setUp(self):
        self.f=pd.DataFrame(dict(b=[.2,.2,.21,.4,.2,.19,.18,.21,.2,.15],
                                 a=[.1,.09,.2,.15,.21,.15,.09,.2,.3,.3],
                                 inc=[.5,.55,.4,.5,.59,.60,.80,.21,.18,.19],
                                 ret=[.0]*10))
    def test_clock(self):
        self.assertEqual(anchors(self.f,0,10,3,0,"dual"),[0,3])
        self.assertEqual(anchors(self.f,0,10,2,1,"dual"),[0,3])
        self.assertEqual(anchors(self.f,0,10,2,0,"dual"),[0,2,4,7])
        self.assertIsNone(confirm(self.f,0,"recover",4))
        self.assertEqual(confirm(self.f,0,"recover",5),5)
        self.assertTrue(signals(self.f,"dual")[0])
    def test_selection(self):
        m=model()
        a=m.bar[0]
        a["vol"][0]=3
        a["amt"][1]=29_999_990
        a["flags"][2,10]|=64
        a["px"][3]=1.99
        a["px"][4]=2
        z=screen(a,"ordinary")
        self.assertEqual(np.flatnonzero(z).tolist(),[4])
        a["d"]=[-.21,-.15,-.1,-.3,-.3]
        self.assertEqual(np.flatnonzero(best(-a["d"],np.ones(5,bool),1)).tolist(),[3])
        a["flags"][4,2]=0
        self.assertFalse(screen(a,"ordinary").any())
    def test_no_future(self):
        m=model()
        v=confirm_names(m,0,2,"pass","frozen")
        m.bar["c"][3:]=30000
        m.bar["flags"][3:]=0
        self.assertTrue(np.array_equal(v,confirm_names(m,0,2,"pass","frozen")))
    def test_entry_and_marks(self):
        m=model()
        m.bar["op"][1,0]=11;m.bar["gap"][1,0]=.1
        m.bar["op"][1,1]=0
        m.bar["c"][2,2]=0
        m.bar["c"][1,2]=12
        m.bar["blocked"][2,3]=1
        m.bar["c"][2,4]=9
        out,buy,marked=horizon(m,0,2)
        self.assertEqual(buy.tolist(),[False,False,True,True,True])
        self.assertEqual(marked.tolist(),[False,False,False,False,True])
        np.testing.assert_allclose(1+out[-1],[1,1,1.2*.999/1.001,0,.9*.999/1.001])
        self.assertAlmostEqual(drawdown(np.array([.9,1.25,.75])),.4)
        self.assertAlmostEqual(drawdown(np.array([.8,.9,.9])),.2)
    def test_permutation(self):
        # One same sign partition out of four (fixing a common sign).
        p,p_adj=rademacher(np.ones((3,1)))
        self.assertEqual(p[0],.25)
        self.assertAlmostEqual(p_adj[0],.25)
        data=draw(np.random.default_rng(1),40,10,2000)
        self.assertTrue(np.all(np.diff(np.sort(data),axis=1)>0))
    def test_random_calendar(self):
        possible=np.ones((2,5),bool)
        draws=calendar_draws(possible,2,np.random.default_rng(2),30000)
        self.assertTrue((np.diff(draws,axis=0)>=2).all())
        choices,counts=np.unique(draws,axis=1,return_counts=True)
        self.assertEqual(choices.shape[1],6)
        self.assertTrue((np.abs(counts-5000)<300).all())
    def test_block_clock(self):
        ids=np.array([[0,1,2,3,4,5],[5,4,3,2,1,0]],dtype=np.int32)
        count,res=clock_sum(ids,np.array([1,1,0,1,1,0],bool),np.arange(6)[:,None],3)
        np.testing.assert_array_equal(count,[2,2])
        np.testing.assert_allclose(res[:,0],[1.5,2.5])


if __name__=="__main__":unittest.main()
