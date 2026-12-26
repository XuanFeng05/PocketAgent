"""Reconcile executed trades, daily wallet marks and sampled as-of UI snapshots."""
import json

from prepare import CODES, OUT, library, np, pd


def verify():
    meta = json.loads((OUT/"bars.json").read_text(encoding="utf8"))
    symbols, dates = meta["symbols"], meta["dates"]
    data = np.memmap(OUT/"bars.bin", "<f8", "r", shape=(len(symbols),len(dates),7))
    idx = {s:i for i,s in enumerate(symbols)}
    days = {d:i for i,d in enumerate(dates)}
    records = []
    accounts = pd.read_csv(OUT/"accounts.csv")
    samples = {("002230.SZ",dates[-1]),("600519.SH",dates[-1]),("000792.SZ","2025-07-11")}
    for tag in ["full","comparison","recent","ytd"]:
        a = accounts.query("variant=='base' and period==@tag").iloc[0]
        f = pd.read_csv(OUT/(tag+"_fills.csv"))
        d = pd.read_csv(OUT/(tag+"_daily.csv"))
        t = pd.read_csv(OUT/(tag+"_trades.csv"))
        assert (f.signal_date < f.date).all()
        assert (t.bars>=1).all() and t.pnl.gt(.000001).sum() == a.wins
        assert len(t)==a.closed
        assert np.allclose(f.cost, np.maximum(5, .001*f.value))
        assert np.isclose(a.fees,f.cost.sum())
        assert abs(t.pnl.sum()+a.unrealized-a.nav+100000)<1e-4
        assert abs(a.dd-(1-d.nav/d.nav.cummax()).max())<1e-9
        assert abs(a.win-a.wins/a.closed)<1e-10
        assert abs(a.cagr-(a.nav/1e5)**(365.2425/((pd.Timestamp(a.end)-pd.Timestamp(a.start)).days+1))+1)<1e-10
        assert (d.cash>=-1e-6).all() and (d.exposure<=1.00000001).all()
        cash = 1e5
        holdings = {}
        by_date = {key:list(z.itertuples()) for key,z in f.groupby("date")}
        losses = t[t.reason.isin(["missing60","quarantine"])]
        errors = []
        for day in d.itertuples():
            j=days[day.date]
            for x in by_date.get(day.date,()):
                i=idx[x.symbol]
                op,_,factor = data[i,j,:3]
                assert abs(x.qty*op-x.value)<1e-5
                if x.side=="buy":
                    assert data[i,days[x.signal_date],5]==1
                    assert x.qty>=200 if x.symbol.startswith(("688","689")) else x.qty%100==0
                    cash -= x.value+x.cost
                    qty = holdings.get(i,(0,0))[0]+x.qty*factor
                else:
                    qty = holdings[i][0]-x.qty*factor
                    cash += x.value-x.cost
                assert qty>-1e-5 and abs(cash-x.cash)<1e-5
                if abs(qty)<1e-6:
                    del holdings[i]
                else:
                    holdings[i]=(qty,0)
            for s in losses.loc[losses.end==day.date,"symbol"]:
                del holdings[idx[s]]
            for i,(qty,last) in holdings.items():
                _,px,ratio = data[i,j,:3]
                if px>0:
                    holdings[i]=(qty,px/ratio)
            assert len(holdings)==day.held
            errors.append(abs(day.nav-cash-sum(n*p for n,p in holdings.values())))
        assert max(errors)<1e-4
        for x in f.groupby("why").sample(n=3,random_state=309).itertuples():
            samples.add((x.symbol,x.signal_date))
        records.append(dict(period=tag,days=len(d),fills=len(f),max_abs_error=max(errors)))
    print(records,flush=True)
    counts={k:0 for k in CODES}
    for sym,date in sorted(samples):
        plan=library().load(sym,date)["plan"]
        row=data[idx[sym],days[date]]
        assert plan["asof"]==date and CODES[plan["signal"]]==row[5],(sym,date,plan,row)
        assert abs(plan["price"]-row[1])<1e-5 and abs(plan["atr"]-row[3])<1.1e-5,(sym,date,plan,row)
        counts[plan["signal"]]+=1
    print("point-in-time snapshots",counts)
    (OUT/"audit.json").write_text(json.dumps(dict(ledger=records,snapshots=counts),indent=2),encoding="utf8")


if __name__=="__main__":
    verify()
