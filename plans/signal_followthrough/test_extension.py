"""Small artificial price paths. No private quote access required."""
from frozen import (np,pd,N,Batch,BUY,SELL,SELL_C,BUY_C,SHORT_OK,VALID,LONG,SHORT,NORMAL,
                    HOT,profit)
import unittest
from follow import More
from risk_score import fit,score,auc


def fixture(side):
    n=1
    d={k:np.ones((n,N+1)) for k in ["c","close","o","l","h","vol","ema13","amt"]}
    d.update(q=np.ones((n,N+1),bool),bits=np.zeros((n,N+1,13),"u1"),
        flags=np.full((n,N+1),VALID|BUY|SELL|BUY_C|SELL_C|SHORT_OK,"u2"),
        sig=np.zeros((n,N+1),"u1"),s=np.array([0]),t=np.array([0]),prior5=np.array([0]))
    for k in ["d","r5","r20","r60","atr","rsi","upper"]:d[k]=np.zeros((n,N+1))
    d["px"]=np.full((n,N+1),10.)
    d["ceiling"]=np.full((n,N+1),1.5)
    mc=pd.DataFrame({k:np.zeros(N+1) for k in
        "m5 m20 breadth hot panic panic20 sigma sigma75 hot5 market".split()})
    return Batch(pd.DataFrame({"t":[0]}),d,mc,side)


def close(b,j,x):
    b["c"][0,j]=b["close"][0,j]=x
    b["px"][0,j]=x*10


class ExtensionTest(unittest.TestCase):
    def test_d19_loss_recover(self):
        b=fixture(1)
        close(b,19,.90);close(b,20,.93)
        close(b,24,1.003);b["o"][0,25]=.97
        a=More(b).go("recover0_60")
        self.assertEqual(a["day"][0],25)
        self.assertEqual(a["days"][0],24)
        self.assertEqual(a["sale"][0],1)
        self.assertAlmostEqual(a["net"][0],profit(1,.97))

    def test_decision_not_day20(self):
        b=fixture(1)
        close(b,19,1.18);close(b,20,.75);close(b,21,1.35)
        a=More(b).go("recover0_60")
        self.assertEqual((a["day"][0],a["sale"][0]),(20,2))
        self.assertAlmostEqual(a["net"][0],profit(1,.75))

    def test_opposite_wins_on_deadline(self):
        b=fixture(1);close(b,19,.85);close(b,20,1.3)
        b.opp[0,19]=True
        a=More(b).go("recover0_60")
        self.assertEqual((a["day"][0],a["sale"][0],a["reason"][0]),(20,1,1))
        self.assertLess(a["net"][0],0.)

    def test_expiry_at_limit(self):
        b=fixture(1);close(b,19,.90);close(b,20,.95)
        b["flags"][0,20]=VALID|BUY
        b["flags"][0,21]=0
        b["o"][0,22]=.84
        a=More(b).go("L20")
        self.assertEqual(a["days"][0],21)
        self.assertAlmostEqual(a["net"][0],profit(1,.84))

    def test_short_skip(self):
        b=fixture(-1);b["sig"][0,0]=HOT
        r=More(b).go("admit_notdual")
        self.assertFalse(r["entered"][0])
        self.assertEqual((r["net"][0],r["mae"][0],r["days"][0]),(0.,0.,0))

    def test_limit_up_queues(self):
        b=fixture(-1);close(b,3,1.42)
        b["flags"][0,4]=VALID|SELL
        b["flags"][0,5]=VALID|SELL
        b["o"][0,6]=1.75
        r=More(b).go("net20_40")
        self.assertEqual((r["due"][0],r["day"][0]),(4,6))
        self.assertTrue(r["blocked"][0])
        self.assertAlmostEqual(r["net"][0],profit(-1,1.75))

    def test_first_close_cannot_fill_itself(self):
        b=fixture(-1);close(b,1,.68);b["o"][0,2]=.73
        m=More(b).go("sprofit20")
        self.assertEqual(m["day"][0],2)
        self.assertAlmostEqual(m["net"][0],profit(-1,.73))

    def test_overnight_gap_not_guaranteed(self):
        b=fixture(-1);b["h"][0,1]=1.8
        b["o"][0,6]=1.36;b["h"][0,6]=1.39
        x=More(b).go("ceil20")
        self.assertEqual((x["day"][0],x["sale"][0]),(6,1))
        self.assertAlmostEqual(x["net"][0],profit(-1,1.36))

    def test_only_held_prices_matter(self):
        b=fixture(-1);b["h"][0,2]=1.33;close(b,3,4.)
        x=More(b).go("ceil20")
        self.assertEqual(x["sale"][0],3)
        self.assertAlmostEqual(x["net"][0],profit(-1,1.2))
        self.assertAlmostEqual(x["adverse"][0],profit(-1,1.2))

    def test_missing_exit_marked(self):
        b=fixture(-1);b["flags"][0,-1]=0
        close(b,60,.78)
        x=More(b).go("S60")
        self.assertTrue(x["marked"][0])
        self.assertEqual(x["sale"][0],0)
        self.assertAlmostEqual(x["net"][0],profit(-1,.78))

    def test_fit_and_direction(self):
        x=np.column_stack([np.arange(-10.,11),np.ones(21)])
        label=x[:,0]>0
        model=fit(x,label.astype(float));prob,band=score(x,model)
        self.assertTrue(np.all(np.diff(prob)>0))
        self.assertEqual(auc(label,prob),1.)
        self.assertEqual(auc(label,np.zeros(21)),.5)
        self.assertEqual((band[0],band[-1]),(1,5))


if __name__=="__main__":unittest.main()
