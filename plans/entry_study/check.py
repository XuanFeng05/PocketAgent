"""Small deterministic checks, independent of private market data."""
from events import year_events, spaced, COST, np, pd
from unittest import TestCase, main


class EntryCases(TestCase):
    def setUp(self):
        self.names=["000001.SZ","600001.SH","688001.SH"]
        self.dates=pd.bdate_range("2024-01-01",periods=9)
        self.raw=np.zeros((3,9,7))
        self.raw[:,:,[0,1]]=10
        self.raw[:,:,2]=1
        self.raw[:,:,5]=2
        self.types=np.full((3,9),9,dtype="u1")
        for i,j in [(0,0),(0,1),(1,0),(2,2)]:
            self.raw[i,j,5]=1
            self.types[i,j]+=2

    def run_window(self):
        return year_events(self.names,self.dates,self.raw,self.types,0,9,0,4,5,np.zeros(3))

    def test_mark_and_control(self):
        self.raw[0,5,1]=11
        self.raw[1,5,1]=9
        self.raw[2,5,1]=12
        self.raw[0,1,0]=9.5
        self.raw[0,1,6]=-.05
        e,c=self.run_window()
        self.assertEqual(len(e),4)
        self.assertEqual(c["random_pool"],12)
        self.assertAlmostEqual(e.iloc[0].net,11/9.5*COST-1)
        self.assertAlmostEqual(e.iloc[0].date_ret,(11/9.5+.9+1.2)/3*COST-1)
        self.assertAlmostEqual(e.iloc[0].date_win,2/3)
        self.assertAlmostEqual(e.iloc[0].stockyear_ret,(11/9.5+3)/4*COST-1)
        self.assertFalse(e.iloc[1].spaced)

    def test_unavailable_open_or_mark(self):
        self.raw[0,1,0]=11
        self.raw[0,1,6]=.1
        self.raw[1,5,1]=0
        self.raw[2,4,5]=-1
        _,c=self.run_window()
        self.assertEqual((c["blocked"],c["missing"],c["usable"]),(1,2,1))

    def test_split_between_open_and_mark(self):
        self.raw[0,4:,0:2]=5
        self.raw[0,4:,2]=.5
        e,_=self.run_window()
        self.assertAlmostEqual(e.iloc[0].net,COST-1)

    def test_nonoverlap_across_year(self):
        end=np.zeros(1)
        a=np.array([[True,True,True]])
        self.assertEqual(spaced(a,0,5,end).tolist(),[[True,False,False]])
        self.assertEqual(spaced(a,3,5,end).tolist(),[[False,False,True]])


if __name__=="__main__":
    main()
