"""Close-only technical dashboard, MA, price structure and FVG states. No outcomes."""
from increment_data import *
from feature_layer.technical_snapshot import indicators,NAMES,WINDOWS
from factors import states,daily_signals
from archive import closed_periods,library
from efi_data import atr14


def shift(x,n=1):
    a=np.empty(len(x),float);a[:n]=np.nan;a[n:]=x[:-n]
    return a


def ict(o,h,l,c):
    """Project's daily sweep/structure/FVG confirmation with all observed rows tradeable."""
    n=len(c)
    prev=np.r_[c[0],c[:-1]]
    tr=np.maximum(h,prev)-np.minimum(l,prev)
    ref=pd.Series(l).shift().rolling(20).min().to_numpy()
    structure=pd.Series(h).shift().rolling(5).max().to_numpy()
    event=(l<ref)&(c>ref)
    result=np.zeros(n,bool);accepted=np.zeros(n,bool)
    ptr=-1
    for s in np.flatnonzero(event):
        if s<ptr:continue
        accepted[s]=True;ptr=s+7
        for i in range(s+1,min(s+7,n)):
            if l[i]<=l[s]:
                ptr=i;break
            if i>=s+2 and l[i]>h[i-2] and l[i-1]<=h[i-2] and h[i-1]>=l[i] and c[i-1]>structure[s]:
                if c[i-1]-o[i-1]>=np.mean(tr[i-15:i-1]):
                    result[i]=True;ptr=i;break
    return accepted,result


def make(o,h,l,c,v):
    daily=pd.DataFrame(dict(open=o,high=h,low=l,close=c,volume=v))
    u=indicators(daily)
    row=[];labels=[]
    def add(key,group,title,yes,ok=True,src="看板"):
        data=np.where(ok,yes,-1).astype("i1")
        labels.append((key,group,title,src));row.append(data)
    for j,name in enumerate(NAMES):
        if j==7:continue
        y=u["t"+str(j)].to_numpy()
        for side,desc in [(1,"看多"),(-1,"看空")]:
            add("snap"+str(j)+desc,"技术投票",name+" "+desc,y==side,np.isfinite(y))
    for ma in WINDOWS:
        for tag,display in [("s","SMA"),("e","EMA")]:
            y=u["m"+tag+str(ma)].to_numpy()
            add("ma"+tag+str(ma),"移动平均",f"收盘高于 {display}{ma}",y>0,np.isfinite(y))
    atr=u.atr_ratio.to_numpy()
    for label,vote in [("ta","技术指标"),("ma","均线"),("total","综合")]:
        score=u[label+"_score" if label!="total" else label].to_numpy()
        known=np.isfinite(score)&(np.arange(len(c))>=199)
        for j,desc in [(1,"净看多"),(-1,"净看空")]:
            add(label+desc,"技术投票",vote+" "+desc,score*j>0,known)
            add(label+"half"+desc,"技术投票",vote+" "+desc+" 分值达一半",score*j>=.5,known)
    add("atr_heating","波动","ATR14 高于近 20 日均值",atr>1,np.isfinite(atr))
    adx=u.v4.to_numpy()
    for level in [20,25]:
        add("adx"+str(level),"波动",f"ADX14 ≥ {level}",adx>=level,np.isfinite(adx))
    series=pd.Series(c)
    ma60=series.rolling(60).mean().to_numpy()
    spread=u["s5"].to_numpy()-u["s20"].to_numpy()
    k0=(c-daily.low.rolling(9,min_periods=1).min())/(daily.high.rolling(9,min_periods=1).max()-daily.low.rolling(9,min_periods=1).min()).replace(0,np.nan)
    k=avg(np.r_[50.,k0.fillna(.5).to_numpy()*100],5)
    dk=avg(k,5);kd=(k-dk)[1:];jj=(3*k-2*dk)[1:]
    for idx,(title,a) in enumerate([("收盘与 MA60",c-ma60),("MA5 与 MA20",spread),("KDJ 的 K 与 D",kd),
                     ("收盘与 MA10",c-u["s10"].to_numpy())]):
        prior=shift(a)
        add("classic"+str(idx),"经典指标",title+" 前者更高",a>1.e-10,np.isfinite(a))
        for side,label in [(1,"上穿"),(-1,"下穿")]:
            add(f"classic{idx}cross{side}","经典指标",title+" "+label,
              (a*side>1.e-10)&(prior*side<=1.e-10),np.isfinite(prior))
    add("kdj_low","经典指标","KDJ 的 J < 0",jj<0)
    add("kdj_high","经典指标","KDJ 的 J > 100",jj>100)
    a0=atr14(c,l,h);spot=(np.arange(len(c))>=26)
    prev=shift(c);pivot=(shift(h)+shift(l)+prev)/3
    for key,title,price in [("axis","经典枢轴",pivot),("R1","经典 R1",2*pivot-shift(l)),
          ("S1","经典 S1",2*pivot-shift(h)),("prev_high","昨日最高",shift(h)),("prev_low","昨日最低",shift(l))]:
        add("pivot_"+key,"价格结构","收盘高于"+title,c>price,np.isfinite(price))
    for side,phrase in [(1,"上"),(-1,"下")]:
        add(f"gap{side}","跳空",phrase+"跳空超过 1 ATR",side*(o-prev)>shift(a0),spot)
        add(f"body{side}","价格结构",phrase+"行实体超过 1 ATR",(c-o)*side>a0,spot)
        add(f"jump{side}","价格结构",("当日上涨" if side>0 else "当日下跌")+"至少 9.5%",(c/prev-1)*side>=.095,spot)
    for n in [5,20,60,120,250]:
        r=c/shift(c,n)-1
        add("momentum"+str(n),"价格动量",f"最近 {n} 日上涨",r>0,np.isfinite(r))
        a=daily.close.rolling(n).max().to_numpy()
        b=daily.close.rolling(n).min().to_numpy()
        add("hi"+str(n),"新高新低",f"收盘距 {n} 日最高收盘不超过 3%",c>=.97*a,np.isfinite(a))
        add("lo"+str(n),"新高新低",f"收盘距 {n} 日最低收盘不超过 3%",c<=1.03*b,np.isfinite(b))
    prev_year=c/shift(c,250);near=series.rolling(250).max().to_numpy()
    add("mom12_1","价格动量","过去一年剔除最近一月后仍上涨",shift(c,20)>shift(c,250),np.isfinite(prev_year))
    add("near52","新高新低","收盘距 52 周高点 ≤ 10%",c>=.90*near,np.isfinite(near))
    for side,txt in [(1,"看多"),(-1,"看空")]:
        oo=side*o;cc=side*c;hh=h if side==1 else -l;ll=l if side==1 else -h
        gap=(ll>shift(hh,2))&(shift(ll)<=shift(hh,2))&(shift(hh)>=ll)
        sweep,confirm=ict(oo,hh,ll,cc)
        for code,name,z in [("gap","三根日线 FVG",gap),("sweep","扫过 20 日极值后收回",sweep),
                            ("confirmed","ICT 扫低高后结构及缺口确认",confirm)]:
            add(f"ict_{side}_{code}","结构与缺口",txt+" "+name,z,spot,"形态")
            if code!="sweep":
                recent=pd.Series(z).rolling(5,min_periods=1).max().to_numpy()>0
                add(f"ict_{side}_{code}5","结构与缺口",txt+" 近 5 日有"+name,recent,spot,"形态")
    return labels,np.stack(row,axis=1)


def build():
    q,x=inputs();files=raw_map();cal=Calendar(q.days)
    labels=None;panel=None
    timer=time.monotonic()
    fixes={sym for sym,*_ in ACTIONS}
    amended=[]
    for s in range(q.S):
        a,b=x.cuts[s:s+2]
        if b==a:continue
        t,c,h,l,v,ok=prices(q,s,files,cal)
        for g in chunks(q,s,t,ok):
            if len(g)<27:continue
            ts=t[g]
            on=np.isin(x.t[a:b],ts)
            if not on.any():continue
            ii=np.flatnonzero(on)+a
            row=np.searchsorted(ts,x.t[ii])
            o=q.bars["op"][s,ts]
            keys,z=make(o,h[g],l[g],c[g],v[g])
            if labels is None:
                labels=keys;panel=np.full((x.n,len(labels)),-1,"i1")
            assert labels==keys
            panel[ii]=z[row]
            if q.stocks.symbol[s] in fixes:
                daily=pd.DataFrame(dict(open=o,high=h[g],low=l[g],close=c[g],volume=v[g]),
                            index=cal.date[ts]+pd.Timedelta(hours=15))
                sr=daily_signals(daily,closed_periods(daily,library().calendar,"W-FRI"))
                found,marks=states(daily,sr)
                assert list(map(tuple,LABELS))==found
                readable=sr.eligible.to_numpy()[row]
                if readable.any():amended.append((ii[readable],marks[row[readable]]))
        if (s+1)%600==0:print("snapshot",s+1,round(time.monotonic()-timer,1),flush=True)
    assert (panel>=0).any(axis=1).mean()>.99
    lib=Library(x)
    for j,(key,group,title,src) in enumerate(labels):
        lib.add(key,group,title,panel[:,j]==1,panel[:,j]>=0,src=src)
    lib.export("dashboard")
    if amended:
        np.savez(OUT/"corrected.npz",idx=np.concatenate([a[0] for a in amended]),marks=np.concatenate([a[1] for a in amended]))
    else:np.savez(OUT/"corrected.npz",idx=np.empty(0,int),marks=np.empty((0,100),bool))
    print("done",len(labels),len(amended),round(time.monotonic()-timer,1),flush=True)


if __name__=="__main__":build()
