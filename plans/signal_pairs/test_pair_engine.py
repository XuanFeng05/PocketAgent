"""Tiny artificial paths with known trade sequences. These tests read no market data."""
import unittest
from pair_data import DT,np,BUY,SELL,BUY_C,SELL_C,VALID,BLOCK,LONG,SHORT,NORMAL,SHORT_OK,FEE
from pair_engine import BASE,CAT,Policy,Path,run,profit,frame_legs
from endpoints import analyze
from supplement import EXTRA_BY_NAME


def fixture(n=12):
    a=np.zeros(n,DT)
    a["flag"]=BUY|SELL|BUY_C|SELL_C|VALID|SHORT_OK
    a["op"]=np.arange(100.,100+n);a["cl"]=a["op"]+.5
    return a


def use(a,rule=BASE,mode="switch",end=None):
    p=Path(a)
    legs,_=run(p,0,0,len(a) if end is None else end,rule,mode,True)
    return frame_legs(legs)


class SignalPairs(unittest.TestCase):
    def test_streaks(self):
        a=fixture()
        a["signal"][[0,1,3,9]]=LONG
        a["signal"][[5,7]]=SHORT
        sw=use(a)
        self.assertEqual(sw.side.tolist(),[1,-1,1])
        self.assertEqual(sw.entry.tolist(),[1,6,10])
        self.assertEqual(sw.stop.tolist(),[6,10,12])
        self.assertEqual(sw.repeat.tolist(),[2,1,0])
        self.assertEqual(sw.status.tolist(),["closed","closed","marked"])
        self.assertEqual(use(a,mode="long").entry.tolist(),[1,10])
        self.assertEqual(use(a,mode="short").entry.tolist(),[6])
        self.assertAlmostEqual(sw.net.iat[0],106*.999/(101*1.001)-1)
        self.assertAlmostEqual(sw.net.iat[1],.999-110*1.001/106)
        self.assertAlmostEqual(sw.net.iat[2],111.5*.999/(110*1.001)-1)

    def test_no_unrequested_short(self):
        a=fixture()
        a["signal"][[0,3,6]]=NORMAL
        a["signal"][[1,4]]=LONG
        self.assertEqual(use(a,CAT["soft"]).side.tolist(),[1,1])
        self.assertEqual(use(a,CAT["soft"]).stop.tolist(),[4,7])
        self.assertTrue(use(a,CAT["soft"],"short").empty)

    def test_missing_open_requires_new_signal(self):
        a=fixture();a["signal"][[0,2]]=LONG
        a["flag"][1]=0
        self.assertEqual(use(a).entry.tolist(),[3])
        a["signal"][2]=0
        self.assertTrue(use(a).empty)

    def test_sell_queue_no_implicit_reverse(self):
        a=fixture();a["signal"][[0,1,4]]= [LONG,SHORT,LONG]
        a["flag"][2]=BUY|VALID|BUY_C
        a["flag"][3]=0
        b=use(a)
        self.assertEqual(b.side.tolist(),[1,1])
        self.assertEqual(b.stop.iat[0],4)
        self.assertEqual(b.wait.iat[0],2)

    def test_fresh_opposite_at_unblock(self):
        a=fixture();a["signal"][[0,1,2]]= [SHORT,LONG,LONG]
        a["flag"][2]=SELL|VALID|SELL_C
        b=use(a)
        self.assertEqual(b.stop.iat[0],3)
        self.assertEqual(b.entry.iat[1],3)
        self.assertEqual(b.side.tolist(),[-1,1])

    def test_same_day_cannot_exit(self):
        a=fixture();a["signal"][:2]=[LONG,SHORT]
        b=use(a)
        self.assertEqual(b.entry.tolist(),[1,2])
        self.assertEqual(b.days.iat[0],1)
        self.assertEqual(b.stop.iat[0],2)

    def test_ends_first_and_last_are_separate(self):
        a=fixture();a["signal"][[0,3,4,6,9]]= [LONG,LONG,SHORT,SHORT,LONG]
        d=analyze(Path(a),0,0,len(a))
        self.assertEqual((d[0]["entry"],d[0]["first_stop"],d[0]["far_stop"]),(1,5,7))
        self.assertTrue(d[0]["known_end"])
        self.assertFalse(d[1]["known_end"])
        self.assertEqual(use(a,CAT["quiet1"]).stop.iat[0],6)

    def test_causal_wait_resets(self):
        a=fixture();a["signal"][[0,1,3]]= [LONG,SHORT,SHORT]
        b=use(a,CAT["quiet3"])
        self.assertEqual(b.stop.iat[0],7)
        self.assertEqual(use(a,CAT["quiet3"],end=6).status.iat[0],"marked")

    def test_time_close_and_reentry(self):
        a=fixture(70);a["signal"][[0,2,19,20,21]]=[LONG,LONG,LONG,LONG,SHORT]
        b=use(a,EXTRA_BY_NAME["asym"])
        self.assertEqual(b.stop.tolist(),[20,22,70])
        self.assertEqual(b["style"].tolist(),["close","open","mark"])
        self.assertEqual(b.days.tolist(),[20,1,48])
        self.assertEqual(b.repeat.iat[0],2)

    def test_suspended_time_close(self):
        a=fixture(30);a["signal"][0]=LONG
        a["flag"][20]=VALID|SELL|BUY
        self.assertEqual(use(a,CAT["cap20"]).stop.iat[0],21)
        self.assertEqual(use(a,CAT["cap20"]).days.iat[0],20)
        self.assertEqual(use(a,CAT["cap20"])["style"].iat[0],"open")

    def test_end_stale_and_isolation(self):
        a=fixture();a["signal"][0]=SHORT
        a["flag"][-2:]=0
        self.assertEqual(use(a).stale.iat[0],2)
        a["flag"][5]=BLOCK
        b=use(a)
        self.assertEqual(b.status.iat[0],"isolated")
        self.assertTrue(np.isnan(b.net.iat[0]))

    def test_future_holds_cannot_change_first_exit(self):
        a=fixture();a["signal"][[1,4]]=[LONG,SHORT]
        v=use(a).iloc[0]
        a["signal"][6:]=SHORT
        a["op"][6:]*=4
        a["cl"][6:]*=4
        nextv=use(a).iloc[0]
        self.assertEqual(v.net,nextv.net)
        self.assertEqual(v.stop,nextv.stop)
        self.assertLess(profit(-1,2.),-1.)


if __name__=="__main__":unittest.main()
