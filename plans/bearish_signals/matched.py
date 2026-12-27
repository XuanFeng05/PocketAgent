"""Explanatory nearest controls. Choose by contemporaneous attributes, never by a later return."""
from checks import Samples
from core import OUT,np,pd,save,HORIZONS,SPANS,dates,net_short,shock,tradable,bit
from quality import Adjustments,sources
from uncertainty import segments
import time

LABELS={"premium":"同板块，溢价差 ≤2 个百分点",
        "lim":"再匹配涨跌幅、ATR 和成交额",
        "tight":"四项更严格匹配",
        "inc":"同样超涨，正常量最高组，限偏离与当日涨跌",
        "rest":"同日异常放量但溢价排名不在前 20%",
        "normal_same":"同日正常量溢价最高 20%",
        "normal":"同日正常量的全部溢价股",
        "all":"同日全部异常放量的溢价股"}


def matches(row,focus,normal,board):
    """Only same-date numeric attributes. Every allowed comparison is deterministic with replacement."""
    exposed=np.flatnonzero(focus)
    available=np.flatnonzero(normal)
    if not len(exposed) or not len(available):return {}
    a=row[exposed];b=row[available]
    same=board[exposed,None]==board[available][None,:]
    def gap(k):return np.abs(a[k].astype(float)[:,None]-b[k].astype(float)[None,:])
    d=gap("d");move=gap("move");v=gap("atr")
    liq=np.abs(np.log(a["amt"].astype(float)[:,None]/b["amt"].astype(float)[None,:]))
    near=same&(d<=.02)
    good=near&(move<=.05)&(v<=.02)&(liq<=np.log(3.))
    tight=good&(d<=.01)&(move<=.025)&(v<=.01)&(liq<=np.log(2.))
    best=np.zeros(len(available),bool)
    best[np.argsort(-b["d"],kind="stable")[:int(np.ceil(len(b)*.2))]]=True
    inc=near&(move<=.05)&best[None,:]
    result={}
    for key,allow in [("premium",near),("lim",good),("tight",tight),("inc",inc)]:
        score=d/.02 if key=="premium" else d/.02+move/.05+v/.02+liq/np.log(3.)
        i=np.flatnonzero(allow.any(1))
        if len(i):
            j=np.where(allow,score,np.inf)[i].argmin(1)
            result[key]=(exposed[i],available[j],d[i,j],move[i,j],v[i,j],liq[i,j])
    return result


def compare():
    q=Samples();m=q.m
    present,paid=sources(m)
    actions=Adjustments(m)
    keys=["climax_q","pool","mirror","climax"]
    cols=q.ids(keys)
    tables=[];rows=[];pairs=[]
    start=time.monotonic()
    for t in range(m.end-5):
        day=q.book.day(t)
        ids=day["stock"]
        focus,normal,top,shock_group=q.many(t,cols).T
        if not focus.any():continue
        found=matches(m.bar[t,ids],focus,normal,m.board[ids])
        if t%1200==0:print("matched",m.days[t],round(time.monotonic()-start,2),flush=True)
        if "lim" in found:
            u,w,*gaps=found["lim"]
            pairs.extend(zip([t]*len(u),ids[u],ids[w],*gaps))
        for k,h in enumerate(HORIZONS):
            if t+h>=(m.cut if t<m.cut else m.end):continue
            ratio=day["ratio"][:,k].copy()
            ratio*=actions.ratio(t,ids,h)
            pnl=net_short(ratio)
            for key,col in (("rest",shock_group&~focus),("normal",normal),("normal_same",top),("all",shock_group)):
                z=pnl[focus&np.isfinite(pnl)]
                b=pnl[col&np.isfinite(pnl)]
                if len(z) and len(b):
                    rows.append((key,t,h,len(z),z.mean(),b.mean(),(z>0).mean(),(b>0).mean()))
            for key,(i,j,d,move,v,l) in found.items():
                valid=np.isfinite(pnl[i])&np.isfinite(pnl[j])
                both=present[ids[i]]&present[ids[j]]
                for name,test in [(key,valid),(key+"_meta",valid&both)]:
                    if not test.any():continue
                    z=pnl[i[test]];b=pnl[j[test]]
                    rows.append((name,t,h,len(z),z.mean(),b.mean(),(z>0).mean(),(b>0).mean()))
    pairs=pd.DataFrame(pairs,columns="t s other premium move atr log_amount".split())
    pairs.to_parquet(OUT/"matched_stocks.parquet",index=False)
    frame=pd.DataFrame(rows,columns="method t h n net ref win ref_win".split())
    frame["date"]=m.days[frame.t]
    frame["delta"]=frame.net-frame.ref
    frame.to_parquet(OUT/"matched_days.parquet",index=False)
    stats=[]
    for p in SPANS:
        for h in HORIZONS:
            t=q.times(p,h)
            sub=frame[frame.t.isin(t)&frame.h.eq(h)]
            for key,g in sub.groupby("method"):
                method=key.replace("_meta","")
                lo=hi=np.nan
                if h==20 and len(g)>=8:
                    array=np.full((len(t),1),np.nan)
                    array[g.t-t[0],0]=g.delta
                    _,bounds,_=segments(array,120)
                    lo,hi=bounds[:,0]
                stats.append(dict(period=p,h=h,method=key,label=LABELS[method]+("，均有股本资料" if key.endswith("_meta") else ""),
                  n=g.n.sum(),dates=len(g),net=g.net.mean(),reference=g.ref.mean(),win=g.win.mean(),
                  ref_win=g.ref_win.mean(),delta=g.delta.mean(),lo=lo,hi=hi,
                  same_gain=(g.delta>0).mean(),years=g.date.str[:4].nunique(),
                  positive=(g.groupby(g.date.str[:4]).delta.mean()>0).sum()))
    a=pd.DataFrame(stats)
    save(a,"matched")
    print(a.query("period=='full' & h==20")[["method","n","dates","net","reference","delta","lo","hi"]].round(5).to_string(index=False))


if __name__=="__main__":compare()
