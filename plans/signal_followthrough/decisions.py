"""State functions use only the decision close. Their inputs end at that close."""
from frozen import np, LONG, SHORT, NORMAL, HOT, profit


def ok_long(b,day=19):
    j=day
    price=b["c"][:,j]
    r=profit(1,price)
    d=b["d"][:,j]
    above=d>=0
    ma=b["ema13"][:,j]
    up=ma>b["ema13"][:,j-5]
    advance=b["r5"][:,j]
    hist=b["close"][:,1:j+1]
    strength=price>=.97*np.max(hist,axis=1)
    breadth=b.env("breadth",j)>.5
    cool=b.env("hot",j)<.05
    shock=b.factor(86)[:,j]|(b["vol"][:,j]>=3)
    atlow=price>=np.max(b["close"][:,j-4:j+1],axis=1)
    valid=b["q"][:,j]
    options={
        "always":valid,"pay":r>0,"under":r<=0,"pay10":r>=.10,"mid":(r>0)&(r<.1),
        "ma26":above,"ma13":price>=ma,"below":d<0,"slope":up,"trend":above&up,
        "both":above&b.factor(6)[:,j],"week":b.factor(0)[:,j],"rest":~b.factor(0)[:,j],
        "firm":strength,"recover":(d<0)&(advance>0),"fade":(hist.max(1)-price)>=.05,
        "strong":advance>0,"slowing":advance<=0,"vol":b["vol"][:,j]<1,"efi":b.factor(41)[:,j],
        "rsi":(b["rsi"][:,j]>=50)&(b["rsi"][:,j]<70),"lead":advance>b.env("m5",j),
        "lag":advance<=b.env("m5",j),"broad":breadth,"calm":b.env("panic",j)<.05,
        "cool":cool,"healthy":breadth&cool,"riskon":b.env("m5",j)>0,"thrust":above&up&breadth,
        "nohot":above&up&~shock,"weak_recovery":(r<=0)&(advance>0),"recent_high":atlow,
        "near":np.abs(d)<=.05}
    return {k:v&valid for k,v in options.items()}


def ok_short(b):
    # All filtering data are known before the opening price. No ex-post flags.
    hot=b.env("hot",0)
    d=b["d"][:,0];atr=b["atr"][:,0]
    upper=b["upper"][:,0]>0
    climb=b.factor(95)[:,0]
    improving=b.factor(0)[:,0]
    noheat=hot<.20
    quiet=b.env("m5",0)<.05
    both=b.factor(86)[:,0]&(b["vol"][:,0]>=3.)
    return {
        "noheat":noheat,"cool":hot<.05,"notdual":(b.sign[:,0]&HOT)==0,
        "steady":quiet,"quiet":b.env("m20",0)<.10,"no_relief":b.env("panic20",0)<.20,
        "less_vol":b.env("sigma",0)<b.env("sigma75",0),"stable_day":b.env("market",0)<=.02,
        "notup":b.env("breadth",0)<.70,"moderate":b.env("hot5",0)<.20,
        "stock_calm":atr<.06,"notrich":d<.50,"normal_d":(d>=.2)&(d<.5),
        "notstrong":~improving,"weak":b["c"][:,0]<(b["h"][:,0]+b["l"][:,0])*.5,
        "not_limit":~upper,"no_run":~climb,"avoid_top":~b.factor(93)[:,0],
        "normal_speed":b["r5"][:,0]<.40,"triple":b["vol"][:,0]>=3.,"both":both,
        "active":b["amt"][:,0]>=1.e8,"no_efi":~b.factor(39)[:,0],
        "not_both":~(improving&upper),"weak52":(1+b["r60"][:,0])/(1+b["r5"][:,0])<1.30,
        "panic_gate":noheat&quiet,"avoid_crowd":noheat&~upper,"cold_slow":noheat&~climb,
        "tame":noheat&(d<.5),"not_violent":noheat&(atr<.06),"no_surge":~(upper|climb),
        "early":b["prior5"]==0,"late":b["prior5"]>0}


def recheck(b,day,test):
    c=b["c"][:,day]
    r=profit(-1,c)
    lose=r<=0
    high=b["d"][:,day]>=0
    cond={
        "lose":lose,"bad5":r<=-.05,"bad10":r<=-.10,
        "high":high,"run":b["r5"][:,day]>0,"failed":lose&high,
        "giveback":r>=.10,"never":np.min(b["close"][:,1:day+1],axis=1)>.95}
    return cond[test]&b["q"][:,day]


def close_guard(b,p):
    c=b["c"]
    if p.guard=="lost26":armed=b["d"]<0
    elif p.guard=="lost13":armed=c<b["ema13"]
    elif p.guard=="trail8":
        high=np.maximum.accumulate(b["close"][:,1:],axis=1)
        armed=c<=.92*np.c_[np.ones(b.n),high]
    elif p.guard in ("lost5","break"):
        count=5 if p.guard=="lost5" else int(p.level)
        field=b["l"] if p.guard=="lost5" else b["h"]
        win=np.lib.stride_tricks.sliding_window_view(field[:,1:],count,axis=1)[:,:-1]
        armed=np.zeros(c.shape,bool)
        if p.guard=="lost5":armed[:,1+count:]=c[:,1+count:]<win.min(2)
        else:armed[:,1+count:]=(c[:,1+count:]>win.max(2))&(profit(-1,c[:,1+count:])<0)
    elif p.guard=="close_stop":armed=c>=1+p.level
    elif p.guard=="profit":armed=c<=1-p.level
    elif p.guard=="atr_stop":
        atr=b["atr"][:,0]*c[:,0]
        armed=c>=1+atr[:,None]*p.level
    else:raise KeyError(p.guard)
    armed &= b["q"]
    armed[:,:p.start]=False
    return armed
