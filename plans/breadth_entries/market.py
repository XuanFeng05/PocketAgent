"""Compute observable market inputs once. No forward columns, prices or returns in exports."""
from archive import np,pd,OUT,Market,bit


def fields(a):
    use=a["valid"]>0
    d=a[use]
    # Include one-price days and shorter histories only as a denominator stress.
    extra=(a["px"]>0)&np.isfinite(a["r60"])
    if len(d)==0:
        raise ValueError("no eligible securities")
    return dict(n=len(d),b=bit(d,22).mean(),a=bit(d,30).mean(),
                r=(bit(d,51)|bit(d,52)).mean(),below=(d["d"]<0).mean(),
                both=(bit(d,22)&bit(d,30)).mean(),e=(bit(d,22)|bit(d,30)).mean(),
                inc=(d["move"]>0).mean(),ret=d["move"].astype(float).mean(),
                median=np.median(d["move"]),strength=(d["c"]>=(d["h"]+d["l"])/2).mean(),
                panic=(d["move"]<=-.05).mean(),alt=(a["d"][extra]<-.10).mean(),
                big=(d["vol"]>=3).mean(),wide=(d["move"]<=-.09).mean(),
                quoted=int((a["px"]>0).sum()))


def make(m):
    days=[]
    for t in range(m.end):
        days.append(dict(date=m.days[t],**fields(m.bar[t])))
    f=pd.DataFrame(days)
    f.to_csv(OUT/"calendar.csv",index=False)
    print(f.iloc[[0,m.cut,-1]].to_string(index=False))
    return f


def market(m):
    f=pd.read_csv(OUT/"calendar.csv",float_precision="round_trip")
    assert np.array_equal(f.date.to_numpy(),m.days)
    return f


def signals(clock,gate="base",level=.20):
    # The remaining gates are contrasts, not additional requirements.
    b=clock.b.to_numpy()
    if gate=="base": x=b>=level
    elif gate=="alt": x=clock.alt.to_numpy()>=level
    elif gate=="atr": x=clock.a.to_numpy()>=.10
    elif gate=="rsi": x=clock.r.to_numpy()>=.20
    elif gate=="below": x=clock.below.to_numpy()>=.80
    elif gate=="selloff": x=clock.ret.to_numpy()<=-.03
    elif gate=="decline": x=clock.inc.to_numpy()<=.10
    elif gate=="dual": x=(b>=level)&(clock.a.to_numpy()>=.10)
    elif gate=="two": x=(b>=level)&(np.r_[0,b[:-1]]>=level)
    elif gate=="reset":
        x=np.zeros(len(b),bool)
        armed=True
        for t,p in enumerate(b):
            if p<.10:armed=True
            if p>=level and armed:
                x[t]=True;armed=False
    else: raise ValueError(gate)
    return x


def anchors(clock,start,end,h=20,delay=0,gate="base",level=.20):
    """First eligible market date, independent of whether names/marks are available."""
    out=[]
    available=start
    for t in np.flatnonzero(signals(clock,gate,level)):
        if t<available or t+h+delay>=end:continue
        out.append(int(t))
        available=t+h+delay
    return out


def confirm(clock,t,mode,days=5):
    if mode=="now":return t
    if mode.startswith("lag"):return t+int(mode[3:])
    B=clock.b.to_numpy()
    up=clock.inc.to_numpy()
    ret=clock.ret.to_numpy()
    peak=B[t]
    for j in range(t+1,min(t+days+1,len(B))):
        peak=max(B[j],peak)
        shrink=B[j]<B[j-1]
        if mode=="recover":yes=shrink and up[j]>=.60
        elif mode=="narrow":yes=shrink
        elif mode=="majority":yes=up[j]>=.5
        elif mode=="up60":yes=up[j]>=.60
        elif mode=="turn2":yes=j>=t+2 and shrink and B[j-1]<B[j-2]
        elif mode=="third":yes=B[j]<=peak*2/3
        elif mode=="rally":yes=ret[j]>=.02
        elif mode=="strong":yes=up[j]>=.70 and clock.strength.iat[j]>=.60
        elif mode=="rebound":yes=shrink and ret[j]>=.01
        else:raise ValueError(mode)
        if yes:return j
    return None


if __name__=="__main__":
    make(Market())
