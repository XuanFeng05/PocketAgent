"""Offline deterministic tests for the inversion, payoffs and signal clocks."""
import unittest
from core import np,pd,net_short,spaced
from screens import take,gates
from matrix import C,features,reduce_events
from mirror import invert
from outcomes import OUTCOME,PAIR,NO_OPEN,UP_END,DOWN_OPEN,NO_END,QUARANTINE
from checks import diagnostics,IDX
from uncertainty import segments


class IndependentBearish(unittest.TestCase):
    def test_flip(self):
        a=pd.DataFrame(dict(open=[25.,10.],close=[20.,13.],high=[26.,14.],
                       low=[18.,9.],volume=[1000,500]),index=pd.date_range("2000-05-10",periods=2))
        b=invert(a)
        self.assertEqual(b.high.iat[0],1./18)
        self.assertEqual(b.low.iat[0],1./26)
        self.assertTrue(b.index.equals(a.index))
        self.assertTrue(b.volume.equals(a.volume))
        self.assertTrue((np.sign(b.close-b.open)==-np.sign(a.close-a.open)).all())
        np.testing.assert_allclose(invert(b).to_numpy(),a.to_numpy())
    def test_change_scale_and_fee(self):
        self.assertAlmostEqual(net_short(.9,0),.10)
        self.assertAlmostEqual(net_short(.9),.0981)
        self.assertAlmostEqual(net_short(1.),-.002)
        self.assertAlmostEqual(net_short(2.5,0),-1.5)
        self.assertNotAlmostEqual(net_short(.9,0),1/.9-1.)
    def test_top_fifth_and_ties(self):
        x=np.array([.90,.23,.35,.23,.23,.20,.21])
        allowed=x<.9
        self.assertEqual(np.flatnonzero(take(x,allowed)).tolist(),[1,2])
        pieces=[take(x,allowed,offset=i) for i in range(5)]
        np.testing.assert_array_equal(np.sum(pieces,axis=0),allowed)
        self.assertFalse(take(x,~np.ones_like(allowed)).any())
    def test_no_future_gate(self):
        clock=pd.DataFrame(dict(b=[.21,.20,.10,.10],a=[.09,.10,.12,.22],ib=[.2]*4,ia=[.15]*4))
        g=gates(clock)
        self.assertEqual(g["dual"].tolist(),[False,True,False,False])
        self.assertEqual(g["fade"].tolist(),[False,False,True,False])
        clock.loc[2:,["b","a"]]=.99
        np.testing.assert_array_equal(gates(clock)["dual"][:2],g["dual"][:2])
        self.assertEqual(list(spaced([0,1,8,9,10,24],5,end=29)),[0,8])
    def test_groups_and_misses(self):
        q=np.array([[1.1],[.9],[np.nan],[.8]])
        f=features(q,np.array([0,0,0,1]))
        self.assertEqual(f[2,0,C["n"]],0.)
        self.assertAlmostEqual(f[0,0,C["peer"]],-.002)
        self.assertAlmostEqual(f[3,0,C["peer"]],net_short(.8))
        self.assertAlmostEqual(f[0,0,C["peer_win"]],.5)
    def test_paired_and_illiquid(self):
        z=np.zeros(6,dtype=OUTCOME)
        z["ratio"]=np.array([1.1,.8,1.2,np.nan,np.nan,np.nan])[:,None]
        z["last"]=np.array([1.1,.8,1.2,np.nan,np.nan,1.2])[:,None]
        z["status"]=np.array([PAIR,DOWN_OPEN|PAIR,UP_END|PAIR,QUARANTINE,NO_OPEN,NO_END])[:,None]
        f=diagnostics(z)
        self.assertEqual(f[:,0,IDX["n"]].sum(),3.)
        self.assertEqual(f[:,0,IDX["regular"]].sum(),1.)
        self.assertEqual(f[:,0,IDX["unknown"]].sum(),1.)
        self.assertEqual(f[3,0,IDX["carry_sum"]],0.)
        self.assertEqual(f[1,0,IDX["carry_sum"]],0.)
        self.assertLess(f[5,0,IDX["carry_sum"]],0.)
    def test_resample_keeps_dates(self):
        z=np.array([[.04,.01],[np.nan,np.nan],[.08,.02],[.12,.03]])
        mean,ci,n=segments(z,4,100)
        self.assertEqual(n,100)
        np.testing.assert_allclose(mean,[.08,.02])
        np.testing.assert_allclose(ci,np.stack([mean,mean]))


if __name__=="__main__":unittest.main()
