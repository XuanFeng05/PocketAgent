"""Paired event statistics. No resampling of entrants across exit choices."""
from tape import np,pd,OUT,ENTRY,H,drawdown,original,tape
from rules import RULES,LOOKUP,PRIMARY
from sell import simulate,WHY,EXEC
import json,sys,time
from dataclasses import asdict

SLICES=("full","early","middle","late","recent","old")
PATHS=("low_first","high_first")


class Ledger:
    def __init__(self):
        self.t=tape()
        self.y=original()
        self.events=pd.read_csv(OUT/"events.csv")
        self.e=self.t["event"]
        self.n=self.events.n.to_numpy()
        self.idx=np.r_[0,self.n.cumsum()[:-1]]
        self.active=self.t["active"]
        self.priced=self.t["terminal"]
        self.reference=simulate(LOOKUP["hold20"],self.t)
        self.cost=self.reference.path[-1]
        self.base=self.cost
        self.ref_rows=self.rows(self.reference)
        self.verify()
    def add(self,v):
        return np.add.reduceat(np.asarray(v),self.idx,axis=-1)
    def mean(self,v,mask=None):
        if mask is None:return self.add(v)/self.n
        return self.add(v*mask)/np.maximum(1,self.add(mask))
    def rows(self,z):
        net=z.path[-1]
        path=self.mean(z.path)
        pnl=net-self.base
        exit_mask=(z.reason>=2)&self.active
        before_end=exit_mask&(z.day<H)
        dd=drawdown(1+path)
        individual=drawdown(1+z.path)
        lost=self.base< -1e-8
        profitable=self.base>1e-8
        better=np.maximum(0,pnl)
        worse=np.maximum(0,-pnl)
        table=dict(
            event=self.events.event.to_numpy(),ret=path[-1],win=self.mean(net>1e-8,self.active),
            priced_ret=self.mean(net,self.priced),priced_win=self.mean(net>1e-8,self.priced),
            dd=dd,max_loss=np.minimum(0,path.min(0)),stock_dd=self.mean(individual,self.active),
            stock_dd15=self.mean(individual>.15,self.active),
            stock_loss10=self.mean(net<-.10,self.active),below15=(dd>.15),profit=(path[-1]>1e-8),
            average_days=self.mean(z.day,self.active),earlier=self.mean(before_end,self.active),
            sold=self.add(exit_mask),n_early=self.add(before_end),stuck=self.add(z.locked>0),
            residual=self.add(z.residual),gap=self.add(z.gap),win_count=self.add((net>1e-8)&self.active),
            win_to_loss=self.add(profitable&(net< -1e-8)),loss_to_win=self.add(lost&(net>1e-8)),
            helped=self.add(pnl>1e-8),hurt=self.add(pnl< -1e-8),saved=self.mean(better),
            lost_gain=self.mean(worse),saved_loss=self.mean(better*lost),
            lost_on_winners=self.mean(worse*profitable),
            locked_worse=self.mean(worse*lost),gains_faster=self.mean(better*profitable),
            terminal_misses=self.add(exit_mask&~self.priced))
        df=pd.DataFrame(table)
        if hasattr(self,"ref_rows"):
            for k in ["ret","win","priced_ret","priced_win","dd","stock_dd","stock_loss10","stock_dd15"]:
                df["delta_"+k]=df[k]-self.ref_rows[k]
            df["outperform"]=df.delta_ret>1e-8
            df["risk_reduced"]=df.delta_dd< -1e-8
            df["both"]=df.outperform&df.risk_reduced
            assert np.allclose(df.delta_ret,df.saved-df.lost_gain,atol=1e-10)
        return df
    def verify(self):
        t=self.t
        assert np.array_equal(np.repeat(self.events.event,self.n),self.e)
        # Reconcile every name and every day of the untouched baseline, not just its average.
        ref=pd.read_csv(ENTRY/"risk_events.csv")
        ref=ref[(ref.group=="discount_q")&(ref.gate=="dual")&(ref.h==20)&ref.period.isin(["full","old"])].set_index("t")
        assert len(ref)==len(self.events)
        original=ref.loc[self.events.t]
        for k,prev in [("ret","carry"),("dd","dd"),("priced_ret","ret"),("priced_win","wins")]:
            np.testing.assert_allclose(self.ref_rows[k],original[prev],rtol=0,atol=1e-9)
        prior=pd.read_parquet(ENTRY/"paths.parquet",filters=[
            ("group","==","discount_q"),("h","==",20),("gate","==","dual")])
        prior=prior[prior.period.isin(["full","old"])].pivot(index="t",columns="age",values="ret")
        np.testing.assert_allclose(self.mean(self.reference.path).T,prior.loc[self.events.t],rtol=0,atol=1e-9)
        np.testing.assert_allclose(self.base[self.priced],self.y.ret[self.priced],rtol=0,atol=1e-7)
        assert not (self.base[~self.active]!=0).any()
    def run(self,policy,order="low_first",**kwargs):
        x=simulate(policy,self.t,mode=order,**kwargs)
        tab=self.rows(x)
        tab["rule"]=policy.key
        tab["order"]=order
        return tab,x


TOTALS="sold n_early stuck residual gap win_count win_to_loss loss_to_win helped hurt terminal_misses".split()
COLS="ret win priced_ret priced_win dd stock_dd max_loss stock_loss10 stock_dd15 below15 profit average_days earlier saved lost_gain saved_loss lost_on_winners locked_worse gains_faster delta_ret delta_win delta_priced_ret delta_priced_win delta_dd delta_stock_dd delta_stock_dd15 delta_stock_loss10 outperform risk_reduced both".split()


def summarize(events,frame,extra=()):
    keys=["rule","order",*extra]
    tables=[]
    for period in SLICES:
        ts=events[events["is_"+period]].event
        subset=frame[frame.event.isin(ts)]
        grp=subset.groupby(keys)
        t=grp[COLS].mean().join(grp[TOTALS].sum())
        t["n"]=grp.size()
        t["maxdd"]=grp.dd.max()
        t["risk15"]=grp.below15.sum()
        t["median"]=grp.ret.median()
        t["worst"]=grp.ret.min()
        t["best"]=grp.ret.max()
        t["worst_dip"]=grp.max_loss.min()
        t["delta_med"]=grp.delta_ret.median()
        t["p10"]=grp.ret.quantile(.1)
        t["omitbest"]=(grp.delta_ret.sum()-grp.delta_ret.max())/(t.n-1)
        t["gain10"]=grp.outperform.sum()
        t["both_n"]=grp.both.sum()
        t["period"]=period
        t=t.reset_index()
        t["family"]=t.rule.map(lambda k:LOOKUP[k].family)
        t["label"]=t.rule.map(lambda k:LOOKUP[k].label)
        baseline=t[t.rule=="hold20"].iloc[0]
        t["delta_maxdd"]=t.maxdd-baseline.maxdd
        t["dominate"]=(t.delta_ret>1e-8)&(t.delta_dd< -1e-8)&(t.delta_maxdd< -1e-8)
        tables.append(t)
    return pd.concat(tables,ignore_index=True)


def main():
    s=Ledger()
    t0=time.monotonic()
    tables=[]
    per_stock=[]
    pd.DataFrame([p.record() for p in RULES]).to_csv(OUT/"rules.csv",index=False,encoding="utf-8-sig")
    for i,rule in enumerate(RULES):
        results=[]
        for path in PATHS:
            tab,z=s.run(rule,path)
            tables.append(tab);results.append(z.path[-1])
            if path==PATHS[0]:
                x=pd.DataFrame(dict(index=np.arange(len(s.y)),event=s.e,policy=i,day=z.day,reason=z.reason,
                      style=z.execution,intent=z.signal,delay=z.locked,gap=z.gap,residual=z.residual,payout=z.path[-1],
                      dd=drawdown(1+z.path),adverse=np.minimum(0,z.path.min(0))))
                per_stock.append(x)
        diff=np.abs(results[0]-results[1])
        for frame in tables[-2:]:
            frame["ambiguous"]=s.add(diff>1e-8)
            frame["path_span"]=s.mean(diff)
            frame["pessimistic"]=s.mean(np.minimum(results[0],results[1]))
            frame["optimistic"]=s.mean(np.maximum(results[0],results[1]))
        if i%25==0:print(i,rule.key,round(time.monotonic()-t0,2),flush=True)
    full=pd.concat(tables,ignore_index=True)
    summary=summarize(s.events,full)
    full.to_parquet(OUT/"windows.parquet",index=False)
    pd.concat(per_stock,ignore_index=True).to_parquet(OUT/"exits.parquet",index=False)
    summary.to_csv(OUT/"metrics.csv",index=False,encoding="utf-8-sig")
    details=[]
    for part in SLICES:
        subset=full[full.event.isin(s.events[s.events["is_"+part]].event)&(full.order=="low_first")]
        g=subset.groupby("rule")
        a=g[["pessimistic","optimistic","path_span"]].mean()
        a["ambiguous"]=g.ambiguous.sum()
        a["period"]=part
        details.append(a.reset_index())
    pd.concat(details,ignore_index=True).to_csv(OUT/"intraday.csv",index=False)
    print("reconciled %d days, %d name windows, %d paired exit rows"%(79*H,len(s.y),len(full)),flush=True)


if __name__=="__main__":main()
