"""Synthetic clocks for the repeat study. No local archive is required."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from turns import (np,pd,Study,VALID,BUY,SELL,BLOCK,ELIG,FEATURE,LONG,SHORT,profit)
from pair_data import DT
from pairing import combined,bounds,group_points,chain,silence
from repeat_windows import Episodes,episode_starts
from long_watch import extend
from direction import forward,isolated
from turn_coverage import no_hit
from landmarks import pivots,Frame
from prompts import throttle
from ordinal import minimum,number


def tape(n=80,stocks=2):
    q=Study.__new__(Study)
    q.T=n;q.S=stocks
    q.stocks=pd.DataFrame({"metadata":[True]*stocks})
    q.periods={"x":(0,n)}
    q.bars=np.zeros((stocks,n),dtype=DT)
    q.flat=q.bars.reshape(-1)
    q.f=np.zeros(q.bars.shape,dtype=FEATURE)
    q.f["mask"]=ELIG
    q.bars["op"]=q.bars["cl"]=10.
    q.bars["flag"]=VALID|BUY|SELL
    return q


class Clocks(unittest.TestCase):
    def test_shared_last(self):
        q=tape()
        q.bars["op"][0,[3,8,11,51]]=[10.,14.,12.,8.]
        z,d=combined(np.array([2,50]),np.array([7,10]))
        legs=chain(q,z,d,"x","last","toy")
        self.assertEqual(list(legs.side),[1,-1])
        self.assertEqual(list(legs.entry),[3,11])
        self.assertEqual(list(legs.exit),[11,51])
        self.assertEqual(legs.exit_price[0],12.)
        self.assertEqual(legs.entry_price[1],legs.exit_price[0])
        self.assertAlmostEqual(legs.net[0],profit(1,1.2))
        self.assertAlmostEqual(legs.net[1],profit(-1,8./12))
        self.assertEqual(legs.confirmed.tolist(),[True,False])
        self.assertEqual(legs.lag[0],40)

    def test_both_sides_and_blank_days(self):
        q=tape()
        z,d=combined(np.array([1,27,55,62,87]),np.array([31,49,86]))
        a=group_points(q,z,d)
        self.assertEqual(a.t.tolist(),[27,49,62,6,7])
        self.assertEqual(a["count"].tolist(),[2,2,2,1,1])
        self.assertEqual(a.confirmed.tolist(),[True,True,False,True,False])
        self.assertEqual(group_points(q,z,d,False).t.tolist(),[1,31,55,6,7])
        self.assertEqual(bounds(z,d,q.T,20)[0].tolist(),[0,1,2,4,6,7])
        self.assertEqual(chain(q,z,d,"x","last","toy").s.tolist(),[0,0,1])

    def test_unavailable_last_cannot_fall_back(self):
        q=tape()
        q.bars["flag"][0,9]=VALID|BUY
        z,d=combined(np.array([0,13]),np.array([3,8]))
        x=chain(q,z,d,"x","last","toy")
        self.assertEqual(x.entry.tolist(),[1,9])
        self.assertEqual(x.exit.tolist(),[9,14])
        self.assertFalse(x.ok.any())
        self.assertTrue(x.net.isna().all())
        self.assertTrue(chain(q,z,d,"x","first","toy").ok.all())

    def test_barrier_no_skip(self):
        q=tape();q.bars["flag"][0,6]=BLOCK
        z,d=combined(np.array([0,15]),np.array([4,9]))
        x=chain(q,z,d,"x","last","toy")
        self.assertEqual(x.ok.tolist(),[False,True])
        self.assertEqual(x.isolated.tolist(),[True,False])

    def test_empty_last_day_and_duplicate(self):
        q=tape()
        z=np.array([],dtype=int)
        self.assertTrue(group_points(q,z,z).empty)
        self.assertFalse(group_points(q,np.array([79]),np.array([1])).valid[0])
        self.assertEqual(silence(z,z,80,3,80)[0].size,0)
        with self.assertRaises(AssertionError):combined(np.array([1]),np.array([1]))

    def test_delayed_switch_prefix(self):
        q=tape()
        z,d=combined(np.array([4,11,23,79]),np.array([6,7,21]))
        zz,dd=silence(z,d,q.T,3,80)
        self.assertEqual(zz.tolist(),[10,14,26])
        self.assertEqual(dd.tolist(),[-1,1,1])
        for hi in range(1,80):
            hit=z<hi
            a,b=silence(z[hit],d[hit],80,3,hi)
            np.testing.assert_array_equal(a,zz[zz<hi])
            np.testing.assert_array_equal(b,dd[zz<hi])

    def test_order_counter_is_causal(self):
        pair=(np.array([0,1,14,18,82]),np.array([3,4,5,12,23]))
        z,d=combined(*pair)
        rank,counts=number(z,d,80)
        self.assertEqual(rank.tolist(),[1,2,1,2,3,4,1,2,1,1])
        a,b=minimum(pair,80,2)
        self.assertEqual(a.tolist(),[1,18])
        self.assertEqual(b.tolist(),[4,5,12])
        for i in range(len(z)):
            np.testing.assert_array_equal(number(z[:i],d[:i],80)[0],rank[:i])


class RepeatRules(unittest.TestCase):
    def test_cooldown(self):
        z=np.array([1,2,3,5,8,9,11,15,19,20,21,23,80,81,82])
        self.assertEqual(throttle(z,80,2).tolist(),[1,3,5,21,23,80,82])

    def test_episode_stops_at_opposite(self):
        z,d=combined(np.array([0,2,20,60,84]),np.array([21,33,90]))
        i,e=episode_starts(z,d,80)
        self.assertEqual(z[i].tolist(),[0,20,21,60,84,90])
        self.assertEqual(e.tolist(),[20,21,41,80,90,110])

    def test_repeat_prices_and_prefix(self):
        q=tape()
        q.bars["signal"][0,[22,31,48]]=[LONG,SHORT,LONG]
        q.bars["cl"][0,22:31]=[9,8.9,8.8,9,8.6,8.5,8.4,8.3,8.2]
        q.bars["cl"][0,31:36]=[12,11,12.3,13,14]
        q.f["d"][0,22:31]=-.12
        q.f["d"][0,31:48]=.15
        q.f["move"][0,31:36]=[.04,.08,.04,.05,.06]
        specs=[(1,("fresh20",2,0),[22,24,26,48]),(-1,("fast",1,0),[31,33,34])]
        for side,spec,expected in specs:
            e=Episodes(q,side,"x")
            z=e.ids[e.emit(*spec)]
            self.assertEqual(z.tolist(),expected)
            for hi in range(23,55):
                q.periods["prefix"]=(0,hi)
                f=Episodes(q,side,"prefix")
                np.testing.assert_array_equal(f.ids[f.emit(*spec)],z[z<hi])

    def test_extension_updates_only_at_received_quotes(self):
        d=pd.DataFrame(dict(id=[0,1,2,3,4,6,20,23],gi=[0]*6+[2,2],
              c=[100,110,104,118,102,108,90,95],base=[True,False,False,False,True,False,True,False],
              allow=True,large=True))
        z=extend(d,"allow",3,False)
        self.assertEqual(z.tolist(),[2,6,23])
        for i in range(1,len(d)):
            self.assertEqual(extend(d[:i],"allow",3,False).tolist(),z[z<=d.id.iloc[i-1]].tolist())


class Reference(unittest.TestCase):
    def test_tie_uses_earliest_and_barrier(self):
        q=tape(15,1)
        a=np.array([[12,12,12,12,12,10,10,12,12,12,12,12,12,12,12]],float)
        args=(np.ones_like(a,bool),q.bars["flag"],a,a,1,4,.1)
        self.assertEqual(pivots(*args)[1].tolist(),[5])
        q.bars["flag"][0,7]=BLOCK
        self.assertEqual(len(pivots(*args)[1]),0)

    def test_probabilities(self):
        n=np.array([10,3,4,0]);k=np.array([3,1,4,0]);m=np.array([2,1,1,0])
        np.testing.assert_allclose(no_hit(n,k,m),[7/10*6/9,2/3,0.,1.])

    def test_horizon_includes_first_day(self):
        q=tape(13,1)
        q.bars["op"][0,3]=11.
        q.bars["cl"][0,[7,8]]=[12.,22.]
        v,counts=forward(q,isolated(q),np.array([2,9]),1,5)
        self.assertEqual(counts["censored"],1)
        self.assertAlmostEqual(v.net.iloc[0],profit(1,12./11))
        q.bars["flag"][0,4]=BLOCK
        v,counts=forward(q,isolated(q),np.array([2]),1,5)
        self.assertTrue(v.empty)
        self.assertEqual(counts["unknown_exit"],1)
