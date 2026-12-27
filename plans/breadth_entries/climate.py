"""Independent internal breadth/volume diagnostics using identical adjusted history.

Assemble daily outcomes *before* applying gates to keep blank dates and missed opportunities.
"""
from archive import Market,np,pd,OUT,HORIZONS
from market import market,signals,anchors
from engine import dates,screen,shock,tradable,bit
from dense import best
from risk import horizon,drawdown
from session_limits import guard
from resilience import spacing
import sys,time

LABELS={"all":"普通交易日","base":"双超跌","rsi":"RSI 广度","newlow":"净新高率 ≤−10%","newdeep":"净新高率 ≤−20%",
 "adl":"ADL 创 60 日低点","over20":"MA20 上方不足两成","over50":"MA50 上方不足两成","over200":"MA200 上方不足两成",
 "hl10":"高低指数低于 30","stress":"近似冰点","union":"双超跌或近似冰点","either":"双超跌或净新高率低于 −10%",
 "joint":"双超跌且近似冰点","with_newlow":"双超跌且净新高率 ≤−10%","with_deep":"双超跌且净新高率 ≤−20%",
 "triple":"双超跌、近似冰点及净新高率 ≤−10%","confirm":"双超跌且当日新低比例回落",
 "selloff":"双超跌且新低比例扩张","ma":"双超跌且 MA20 覆盖低","relative5":"联合广度极端 5%","relative10":"联合广度极端 10%",
 "repeat":"过去五日内至少两次双超跌","prior":"之前五日出现双超跌后宽度改善",
 "rate":"双超跌且实际下跌 5% 的股票至少两成","wash":"双超跌且 ADL 未创 60 日低点"}


def gates(f):
    dual=signals(f,"dual")
    valid=f.net.notna()
    net=f.net<=-10
    deep=f.net<=-20
    stress=f.stress.astype(bool)
    adl=f.adl<f.adl.shift().rolling(59).min()
    change=f.nl_fraction.diff()
    recent=pd.Series(dual,dtype=float).rolling(5).sum()
    q5=(f.b>=f.b.shift().rolling(750).quantile(.95))&(f.a>=f.a.shift().rolling(750).quantile(.95))
    q10=(f.b>=f.b.shift().rolling(750).quantile(.90))&(f.a>=f.a.shift().rolling(750).quantile(.90))
    rules=dict(all=valid,base=dual,rsi=f.r>=.2,newlow=net,newdeep=deep,adl=adl,
        over20=f.ma20<=20,over50=f.ma50<=20,over200=f.ma200<=20,hl10=f.hl10<30,
        stress=stress,union=dual|stress,either=dual|net,joint=dual&stress,
        with_newlow=dual&net,with_deep=dual&deep,triple=dual&net&stress,
        confirm=dual&(change<0),selloff=dual&(change>=0),ma=dual&(f.ma20<=20),
        relative5=q5,relative10=q10,repeat=recent>=2,
        prior=(recent.shift()>0)&(change<0)&(f.pct>50),rate=dual&(f.decline5>=20),wash=dual&~adl)
    assert set(rules)==set(LABELS)
    return {k:np.asarray(v,bool) for k,v in rules.items()}


def daily(m):
    # Daily panel for conditional calendars, including quiet dates and empty lists.
    out=OUT/"climate"
    out.mkdir(exist_ok=True)
    guard()
    table=[]
    for yr in range(1998,2027):
        file=out/f"{yr}.parquet"
        if file.exists() and "--resume" in sys.argv:
            table.append(pd.read_parquet(file));continue
        start=time.monotonic()
        lo=m.index(str(yr));hi=m.index(str(yr+1))
        last=m.cut if yr<2011 else m.end
        rows=[]
        for t in range(lo,hi):
            guard()
            if t+5>=last:continue
            a=m.bar[t]
            eligible=a["valid"]>0
            pool=screen(a,"ordinary")
            subset=best(-a["d"],pool,(pool.sum()+4)//5)
            size=int(subset.sum())
            length=min(60,last-t-1)
            payoff,active,_=horizon(m,t,length)
            eq=payoff[:,eligible].mean(axis=1)
            stock=payoff[:,subset]
            curve=stock.mean(1) if size else np.zeros(length)
            for h in HORIZONS:
                if h>length:continue
                end=m.bar[t+h]
                ok=active&eligible&(end["c"]>0)&(m.bar[t+1:t+h+1]["blocked"]==0).all(0)
                chosen=subset&ok
                r=payoff[h-1]
                adjmean=r[chosen].mean() if chosen.any() else np.nan
                wins=(r[chosen]>0).mean() if chosen.any() else np.nan
                mark=curve[h-1]
                rows.append(dict(date=m.days[t],t=t,h=h,n=size,covered=int(chosen.sum()),
                  ret=adjmean,wins=wins,carry=mark,mkt=eq[h-1],edge=mark-eq[h-1] if size else np.nan,
                  even=(r[eligible]>0).mean(),hit=int(mark>0),traded=int(size>0),
                  dd=drawdown(1+curve[:h]),mdd=drawdown(1+eq[:h]),min_path=min(0,curve[:h].min())))
        z=pd.DataFrame(rows);z.to_parquet(file,index=False)
        table.append(z)
        print(yr,len(rows),round(time.monotonic()-start,1),flush=True)
    return pd.concat(table,ignore_index=True)


def summarize(m,f,ledger):
    rows=[]
    g=gates(f)
    for era in ("old","full","recent","early","middle","late"):
        a,b=dates(m,era)
        a=max(a,m.index("1998"))
        for h in HORIZONS:
            s=ledger[ledger.h==h].set_index("t")
            for k,mask in g.items():
                start=max(a,m.index("2001")) if k.startswith("relative") else a
                ii=np.flatnonzero(mask)
                for cadence in ("first","daily"):
                    t=spacing(ii,start,b,h) if cadence=="first" else ii[(ii>=start)&(ii+h<b)]
                    if not len(t):continue
                    x=s.loc[t]
                    active=x.loc[x.n>0]
                    rows.append(dict(period=era,h=h,cadence=cadence,condition=k,
                        events=len(x),trades=len(active),stocks=x.n.mean(),win=x.wins.mean(),ret=x.ret.mean(),
                        market=x.mkt.mean(),mkt_hit=(x.mkt>0).mean(),market_dd=x.mdd.mean(),
                        cash=x.carry.mean(),mean=active.carry.mean(),alpha=x.edge.mean(),
                        average_full_difference=(x.carry-x.mkt).mean(),
                        trade_hit=active.hit.mean(),dd=active.dd.mean(),worst=x.carry.min(),
                        max_dd=x.dd.max(),mean_without_best=(x.carry.sum()-x.carry.max())/(len(x)-1) if len(x)>1 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"climate.csv",index=False,encoding="utf-8-sig")


def main():
    m=Market()
    f=pd.read_csv(OUT/"internals.csv",float_precision="round_trip")
    assert np.array_equal(m.days,f.date)
    panel=daily(m)
    panel.to_parquet(OUT/"climate_daily.parquet",index=False)
    summarize(m,f,panel)
    print("complete",len(panel),flush=True)


if __name__=="__main__":main()
