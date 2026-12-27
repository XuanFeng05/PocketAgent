"""Publicly documented stock distributions absent from the local action table.

Inputs are per ten shares, before tax. Applies to relative-price observation only.
Dates refer to the first post-action trading session with a local quote. Corporate
action source links are for human review. The study never fetches these links.
"""
from core import np,pd

CN="https://static.cninfo.com.cn/finalpage/"
# symbol, first adjusted bar in archive, extra shares/10, cash/10, verification reference
EVENTS=[
("600466.SH","2011-04-08",15,0.,"https://msn.finance.sina.com.cn/gdxw/20120331/0206811371.html"),
("002118.SZ","2011-05-23",10,0.,"https://disc.static.szse.cn/disc/disk01/finalpage/2012-02-03/e8943162-e861-48b0-8cc9-83c062ead346.PDF"),
("000939.SZ","2011-06-30",6,1.,CN+"2011-12-15/60326071.PDF"),
("002288.SZ","2012-03-22",6,.2,CN+"2012-05-17/61006859.PDF"),
("002325.SZ","2012-05-18",10,1.5,"https://www.p5w.net/stock/ssgsyj/sme/201205/t4248495.htm"),
("600070.SH","2012-06-04",3,0.,CN+"2012-08-21/61452574.PDF"),
("300262.SZ","2012-06-07",10,0.,"https://disc.static.szse.cn/disc/disk01/finalpage/2012-05-31/6592810f-9c1b-4e91-b91e-abbed3ffb1bc.PDF"),
("600321.SH","2012-06-28",10,0.,CN+"2014-03-18/63687313.PDF"),
("002018.SZ","2013-04-16",6,1.2,"https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=1059536&stockid=002018"),
("300104.SZ","2013-06-05",9,.5,CN+"2013-08-09/62924099.PDF"),
("300116.SZ","2014-05-09",5,.1,CN+"2014-06-19/64154693.PDF"),
("600317.SH","2014-06-16",20,2.,CN+"2014-06-10/64119683.PDF"),
("002684.SZ","2015-03-09",12,0.,"https://epaper.cs.com.cn/zgzqb/html/2015-03/04/nw.D110000zgzqb_20150304_3-A33.htm?div=-1"),
("002260.SZ","2015-03-26",7,.2,CN+"2016-03-05/1202023564.PDF"),
("000540.SZ","2015-04-01",15,2.,CN+"2015-08-28/1201508407.PDF"),
("300178.SZ","2015-04-24",12,.6,CN+"2015-11-27/1201790038.PDF"),
("300392.SZ","2015-04-27",10,2.1,CN+"2015-04-20/1200863835.PDF"),
("300216.SZ","2015-04-28",10,1.,"https://www.chinasun.com.cn/resource/files/1431920205350.pdf"),
("300104.SZ","2015-05-13",12,.46,CN+"2015-05-06/1200968345.PDF"),
("300336.SZ","2015-05-26",12,1.,CN+"2016-03-17/1202051227.PDF"),
("002610.SZ","2015-05-29",10,0.,"https://epaper.stcn.com/paper/zqsb/page/1/2015-05/23/B040/20150523B040_pdf.pdf"),
("600823.SH","2015-06-04",5,1.7,CN+"2015-05-16/1201021662.PDF"),
("600070.SH","2015-06-19",3,.5,"https://finance.sina.com.cn/stock/s/20150615/064422431309.shtml"),
("300309.SZ","2015-06-19",10,1.09,CN+"2016-02-26/1202000030.PDF"),
("300116.SZ","2015-07-03",5,.18,"https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESZ_STOCK/2015/2015-7/2015-07-21/1887232.PDF"),
("002280.SZ","2016-03-28",15,1.5,CN+"2017-04-28/1203411616.PDF"),
("002740.SZ","2016-04-11",20,1.1,CN+"2016-10-18/1202763886.PDF"),
("002770.SZ","2016-04-29",10,.54,CN+"2017-04-08/1203260772.PDF"),
("002619.SZ","2016-06-02",15,0.,CN+"2016-05-25/1202336902.PDF"),
("002113.SZ","2016-09-01",30,0.,"https://qccdata.qichacha.com/ReportData/PDF/3cd24d08319d6e87f5307ffc3cb1143c.pdf"),
("300116.SZ","2017-04-18",10,.1,"https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESZ_STOCK/2017/2017-10/2017-10-28/3836210.PDF"),
("002464.SZ","2019-06-13",6,0.,"https://notice.10jqka.com.cn/api/pdf/6b70a059844e204e.pdf"),
]


class Adjustments:
    def __init__(self,m):
        self.slots=np.zeros(len(m.names),dtype=int)
        self.scale=np.ones((m.end,len(EVENTS)+1))
        self.disputed=np.zeros_like(self.scale,dtype=bool)
        self.events=[]
        series={}
        for symbol,day,extra,cash,url in EVENTS:
            j=list(m.names).index(symbol)
            slot=series.setdefault(j,len(series)+1)
            self.slots[j]=slot
            ex=m.index(day)
            assert m.days[ex]==day
            prev=np.flatnonzero(m.bar["px"][max(0,ex-300):ex,j]>0)
            u=int(max(0,ex-300)+prev[-1])
            a,b=m.bar[u,j],m.bar[ex,j]
            assert b["px"]>0 and b["gap"]<-.11, (day,symbol,b["gap"])
            # Fail safe if a future archive has since repaired this step.
            assert np.isclose(a["c"]/a["px"],b["c"]/b["px"],atol=1e-7,rtol=0),(symbol,day)
            multiplier=(a["px"]-cash/10)/((1.+extra/10)*a["px"])
            self.scale[:ex,slot]*=multiplier
            self.disputed[ex:ex+100,slot]=True
            self.events.append(dict(symbol=symbol,day=day,code=j,ex=ex,extra_per10=extra,cash_per10=cash,
                previous=m.days[u],prev_price=float(a["px"]),factor=multiplier,gap=float(b["gap"]),
                corrected_gap=(1.+b["gap"])/multiplier-1,source=url))
        assert len(set((s,d) for s,d,*_ in EVENTS))==len(EVENTS)
        self.table=pd.DataFrame(self.events)

    def __call__(self,t,s):
        return self.scale[t,self.slots[s]]

    def ratio(self,t,s,h):
        return self(t+h,s)/self(t+1,s)

    def span(self,t,ids):
        return self.scale[t[:,None]+np.arange(1,61),self.slots[ids,None]]/self(t+1,ids)[:,None]
