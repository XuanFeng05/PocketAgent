"""Finite-cash diagnostics. One batch per signal date, never more than one holding per symbol."""
from market_gates import *
from collections import defaultdict

SLOTS=(1,5,20)


def drawdown(z):
    peak=np.maximum.accumulate(z)
    d=z/peak-1
    low=int(np.argmin(d));high=int(np.argmax(z[:low+1]))
    return float(-d[low]),high,low


def performance(q,p,nav):
    lo,hi=q.span(p)
    dd,peak,trough=drawdown(nav)
    years=(pd.Timestamp(str(q.days[hi-1]))-pd.Timestamp(str(q.days[lo]))).days/365.2425
    return dict(end=nav[-1],total=nav[-1]-1,annual=nav[-1]**(1./years)-1,mdd=dd,
                  peak=q.days[lo+peak],trough=q.days[lo+trough])


def market_marks(P,t,last):
    """Valuation path, retaining names at their last known level after an unresolved action."""
    e=t+1
    pool=np.flatnonzero((P["valid"][t]>0)&((P["flag"][e]&BUY)>0))
    if not len(pool):raise ValueError(("no market",t))
    start=P["open"][e,pool]
    ix=np.arange(e,last+1)
    out=np.zeros((len(ix),2))
    for step in range(0,len(ix),40):
        dates=ix[step:step+40]
        ok=P["barrier"][dates[:,None],pool]==P["barrier"][e,pool]
        for k,key in enumerate(("close","open")):
            prices=P[key][dates[:,None],pool]
            if not ok.all():
                known=np.where(ok,np.arange(len(dates))[:,None],-1)
                at=np.maximum.accumulate(known,axis=0)
                prices=prices[np.maximum(at,0),np.arange(len(pool))[None,:]]
                if (at<0).any():
                    prices[at<0]=np.broadcast_to(previous,(len(dates),len(pool)))[at<0]
                if k==1:
                    held=tracked
                    prices=np.where(ok,prices,held)
                else:tracked=prices
            elif k==0:tracked=prices
            out[step:step+len(dates),k]=(prices/start).mean(axis=1)
        previous=tracked[-1].copy()
    return out


class Book:
    def __init__(self,q,P,x,p):
        self.q=q;self.P=P;self.p=p;self.lo,self.hi=q.span(p)
        legs=load_legs(p)
        a=legs[legs.side==1]
        self.groups={}
        self.offer=a.set_index("id")
        ids=x.subset(1,p)
        ids=ids[x.t[ids]<self.hi-1]
        self.days=np.unique(x.t[ids])
        self.x=x
        for t in self.days:
            idx=ids[x.t[ids]==t]
            loc=self.offer.index.get_indexer(idx)
            available=loc>=0
            stock=x.s[idx]
            entries=stock[available]
            subset=self.offer.iloc[loc[available]]
            release=np.minimum(subset.stop.to_numpy(),self.hi-1)
            endpoint=subset.mark.to_numpy()
            kind=subset["style"].to_numpy()=="open"
            assert not subset.status.eq("isolated").any()
            assert (endpoint>=t+1).all()
            self.groups[t]=dict(ids=idx,stock=stock,ok=available,filled=entries,release=release,endpoint=endpoint,
                    kind=kind,ratio=subset.ratio.to_numpy(),marked=subset.status.ne("closed").to_numpy())
        self.cache={};self.markets={}

    def path(self,t,mask):
        # The set of names is fixed before any next-day quote is read.
        g=self.groups[t];amt=int(mask.sum())
        picked=mask[g["ok"]]
        if not picked.any():return None
        key=(int(t),np.packbits(picked).tobytes(),amt)
        if key in self.cache:return self.cache[key]
        s=g["filled"][picked];release=g["release"][picked];last=release.max()
        mark=g["endpoint"][picked];kind=g["kind"][picked]
        p0=self.P["open"][t+1,s];price=g["ratio"][picked]
        u=np.arange(t+1,last+1)
        matrix=self.P["close"][u[:,None],s]/p0
        sold=u[:,None]>=mark[None,:]
        matrix=np.where(sold,price,matrix)
        np.testing.assert_allclose(matrix[-1],price,rtol=0,atol=1.e-11)
        if t not in self.markets:self.markets[t]=market_marks(self.P,t,g["release"].max())
        market=self.markets[t]
        twin=market[mark-t-1,kind.astype(int)]
        other=np.where(sold,twin,market[:len(u),0,None])
        open_pos=(u[:,None]<np.where(kind,release,release+1)[None,:])
        result=dict(last=int(last),net=matrix.sum(1)/amt,mkt=other.sum(1)/amt,
             held=open_pos.sum(1)/amt,fill=len(s),requested=amt,marked=int(g["marked"][picked].sum()))
        self.cache[key]=result
        return result

    def apply(self,gate,k,fee=.001,trace=False,min_names=1,guard=None):
        lo,hi=self.lo,self.hi;T=hi-lo
        accounts=np.ones((k,T));twin=np.ones_like(accounts);exposure=np.zeros_like(accounts)
        released=np.full(k,lo-1);busy=np.zeros(self.q.S,int)
        factors=(1.-fee)/(1.+fee)
        rows=[];locked=0;previous=None;veto=0
        for t in self.days:
            if not gate[t]:continue
            slot=int(np.argmin(released))
            if released[slot]>t:locked+=1;continue
            if guard is not None and previous is not None and not guard(t,*previous):
                veto+=1;continue
            g=self.groups[t]
            take=busy[g["stock"]]<=t
            if not take.any():continue
            path=self.path(t,take)
            if path is None:continue
            picked=take[g["ok"]]
            busy[g["filled"][picked]]=g["release"][picked]
            previous=(t,g["filled"][picked],g["release"][picked])
            end=path["last"]
            released[slot]=end
            now=t-lo;start=now+1;stop=end-lo+1
            prior=accounts[slot,now];premium=twin[slot,now]
            used=path["requested"]/max(path["requested"],min_names)
            unfilled=1-used*path["fill"]/path["requested"]
            accounts[slot,start:stop]=prior*(unfilled+path["net"]*factors*used)
            twin[slot,start:stop]=premium*(unfilled+path["mkt"]*factors*used)
            accounts[slot,stop:]=accounts[slot,stop-1]
            twin[slot,stop:]=twin[slot,stop-1]
            exposure[slot,start:stop]=prior*path["held"]*used
            rows.append(dict(t=int(t),date=self.q.days[t],out=self.q.days[end],lane=slot+1,
                      requested=path["requested"],fill=path["fill"],marked=path["marked"],
                      stock=accounts[slot,stop-1]/prior-1,market=twin[slot,stop-1]/premium-1,
                      duration=end-t,allocation=1-unfilled))
            if trace:
                rows[-1]["ids"]=g["ids"][g["ok"]][picked]
                rows[-1]["principal"]=prior/k
                rows[-1]["twin_principal"]=premium/k
        price=accounts.mean(0);market=twin.mean(0)
        assert np.all(price>0) and price[0]==market[0]==1.
        invested=exposure.sum(0)>0
        obs=performance(self.q,self.p,price);other=performance(self.q,self.p,market)
        outcome=dict(**obs,**{"market_"+m:v for m,v in other.items()},batches=len(rows),
              deployed=sum(r["fill"] for r in rows),unknown=sum(r["marked"] for r in rows),locked=locked,veto=veto,
              no_buy=(1.-invested.mean()),flat=int((~invested).sum()),trading=T,
              average_alloc=(exposure.sum(0)/accounts.sum(0)).mean())
        return outcome,pd.DataFrame(rows),price,market,invested


def main():
    q,x=inputs();P=panel();states=definitions(read("market_daily"))
    rows=[];cases=[];paths=[];years=[]
    for p in ["test","early","late","middle","full","old"]:
        bk=Book(q,P,x,p)
        for key,c in states.items():
            for k in SLOTS:
                for fee in ([.001,.003] if p in ("test","full") and k==5 else [.001]):
                    tag=dict(period=p,key=key,slots=k,cost=fee)
                    out,batch,nav,mark,risk=bk.apply(c,k,fee)
                    rows.append(dict(**tag,**out))
                    if fee==.001 and p in ("test","full"):
                        cases.append(batch.assign(**tag))
                        yr=q.years[bk.lo:bk.hi]
                        if k==5:
                            paths.append(pd.DataFrame(dict(t=np.arange(bk.lo,bk.hi),date=q.days[bk.lo:bk.hi],nav=nav,
                                         market=mark,holding=risk,**tag)))
                        for y in np.unique(yr):
                            at=np.flatnonzero(yr==y)
                            start=max(0,at[0]-1)
                            years.append(dict(year=y,ret=nav[at[-1]]/nav[start]-1,market=mark[at[-1]]/mark[start]-1,
                               mdd=drawdown(nav[start:at[-1]+1])[0],active=int(risk[at].sum()),**tag))
        print(p,len(rows),len(bk.cache),flush=True)
        save(pd.DataFrame(rows),"capital")
        del bk
    save(pd.concat(cases,ignore_index=True),"funded_batches")
    save(pd.concat(paths,ignore_index=True),"funded_daily")
    save(pd.DataFrame(years),"funded_years")
    print(pd.DataFrame(rows).query("period=='test' and cost==0.001 and slots==5")[
        "key batches deployed no_buy annual mdd market_annual market_mdd".split()].round(4).to_string(index=False))


if __name__=="__main__":main()
