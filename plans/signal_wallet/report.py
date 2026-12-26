"""Render a standalone report. The report and the stock-level files stay local."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"runtime_layer/reports/signal_wallet_20261127"
PERIODS=["recent","comparison","full","ytd"]


def build():
    a=pd.read_csv(OUT/"accounts.csv")
    audits=json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    assert sum(audits["snapshots"].values()) >= 70
    table=[]
    panels={}
    for period in PERIODS:
        d=pd.read_csv(OUT/f"{period}_daily.csv")
        f=pd.read_csv(OUT/f"{period}_fills.csv")
        t=pd.read_csv(OUT/f"{period}_trades.csv")
        variants=a[a.period==period].set_index("variant")
        base=variants.loc["base"]
        random=variants[variants.index.str.startswith("seed")]
        assert len(random)==20 and len(d)==base.days and len(t)==base.closed
        summary=dict(period=period,start=base.start,end=base.end,
                     nav=base.nav,win=base.win,total=base.total,cagr=base.cagr if period!="ytd" else None,
                     drawdown=base.dd,exposure=base.exposure,closed=int(base.closed),wins=int(base.wins),
                     fees=base.fees,fills=len(f),symbols=f.symbol.nunique(),random_cagr_med=random.cagr.median()
                     if period!="ytd" else None,random_dd_med=random.dd.median())
        panel=dict(base=base.dropna().to_dict(),daily=d[["date","nav","drawdown","exposure","held"]].round(6).values.tolist(),
                   fees_min=int((f.cost==5).sum()), min_share=(f.cost==5).mean(),
                   fills=len(f),symbols=f.symbol.nunique(),hold=t.bars.median(),
                   rand_min=random.total.min(), rand_max=random.total.max(),rand_loss=int((random.total<0).sum()),
                   variants={k:v[["win","total","cagr","dd","exposure"]].tolist()
                             for k,v in variants.iterrows() if not k.startswith("seed")})
        panel["variants"]["random"]=random[["win","total","cagr","dd","exposure"]].median().tolist()
        if period!="ytd":
            s=pd.read_csv(OUT/f"{period}_stocks.csv")
            x=s[s.entries>0]
            summary.update(catalog=len(s),ready=int(s["first"].notna().sum()),active=len(x),
                    stock_trades=int(x.closed.sum()),stock_wins=int(x.wins.sum()),
                    stock_win=x.wins.sum()/x.closed.sum(),stock_cagr=x.cagr.median(),
                    stock_dd=x.dd.median(),stock_profit=int((x.cagr>0).sum()),
                    stock_exposure=x.exposure.median(),joint=int(((x.cagr>.2)&(x.dd<=.15)).sum()))
            panel["stockStats"]=summary
            cols=["symbol","entries","closed","wins","total","cagr","dd","exposure","nav"]
            panel["stocks"]={sym[:6]:rest for sym,*rest in s[cols].round(7).values.tolist()}
        table.append(summary)
        panels[period]=panel
    pd.DataFrame(table).to_csv(OUT/"summary.csv",index=False)
    text=(HERE/"template.html").read_text(encoding="utf8")
    data=json.dumps(panels,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"index.html").write_text(text.replace("/*PAYLOAD*/null",data),encoding="utf8")
    print(pd.DataFrame(table).round(6).to_string(index=False))


if __name__=="__main__":
    build()
