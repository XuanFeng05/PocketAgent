"""Build complete local signal rosters and point-in-time, log-reflected chart strips."""
import base64,json,gzip,time
from checks import Samples
from core import OUT,HERE,np,pd,HORIZONS,inverse_cache,save,bit,net_short,summary
from study import windows
from quality import Adjustments,sources
from bear_lookup import point
from focal import FOCUS

BEFORE=44
AFTER=20
CHUNK=64


def lists(q,inv):
    m=q.m
    meta,_=sources(m)
    ctx,asof=point(m,inv,m.end-1)
    save(asof,"snapshot")
    save(asof[asof.alert20].sort_values("rank"),"latest")
    summary("snapshot",ctx)
    data=pd.read_parquet(OUT/"focal.parquet")
    f=data[["t","s","index","rank"]].copy()
    f["method"]="volume"
    more=[]
    for key,gate in [("mirror","dual"),("inverse","inverse")]:
        for era in ("old","full"):
            for t in windows(q,era,20,gate):
                obs=q.book.day(t)
                use=np.flatnonzero(q.pick(t,key))
                sid=obs["stock"][use]
                score=inv[t,sid]["d"] if key=="inverse" else -m.bar[t,sid]["d"]
                rank=np.argsort(np.argsort(score,kind="stable"),kind="stable")+1
                more.append(pd.DataFrame(dict(t=t,s=sid.astype(int),index=use+q.book.edges[t],
                              rank=rank,method=key)))
    x=pd.concat([f,*more],ignore_index=True)
    x=x.sort_values(["t","method","rank"],kind="stable").reset_index(drop=True)
    t=x.t.to_numpy();s=x.s.to_numpy()
    obs=q.book.obs[x["index"]]
    a=m.bar[t,s]
    y=inv[t,s]
    x["symbol"]=m.names[s]
    x["name"]=asof.name.to_numpy()[s]
    x["metadata"]=meta[s]
    x["date"]=m.days[t]
    x["premium"]=a["d"]
    x["atr"]=a["z"]
    x["inv_d"]=y["d"]
    x["inv_atr"]=y["z"]
    x["vol"]=a["vol"]
    x["record"]=bit(a,86)
    x["amount"]=a["amt"]
    x["price"]=a["px"]
    x["hot"]=q.gates["dual"][t]
    x["entry"]=np.where(t+1<m.end,m.days[np.minimum(t+1,m.end-1)],"")
    x["opening"]=np.where(t+1<m.end,m.bar["op"][np.minimum(t+1,m.end-1),s],np.nan)
    x.loc[x.opening<=0,"opening"]=np.nan
    review=Adjustments(m)
    limit=np.where(t>=m.cut,m.end,m.cut)
    correction=np.zeros(len(x),bool)
    for j,h in enumerate(HORIZONS):
        valid=t+h<limit
        mul=np.ones(len(x))
        mul[valid]=review.ratio(t[valid],s[valid],h)
        adjust=valid&(mul!=1.)
        ratio=np.where(valid,obs["ratio"][:,j]*mul,np.nan)
        x["net"+str(h)]=net_short(ratio)
        x["gross"+str(h)]=1.-ratio
        correction|=adjust
    x["corrected"]=correction
    x["mature"]=t+20<limit
    x["status20"]=obs["status"][:,2]
    x["terminal"]=np.where(x.mature,m.days[np.minimum(t+20,m.end-1)],"")
    x["end_price"]=np.where(x.mature,m.bar["px"][np.minimum(t+20,m.end-1),s],np.nan)
    u=x[(x.method=="volume")&x.mature].t.max()
    x["last_mature"]=x.t==u
    assert np.array_equal(np.sort(x[(x.t==m.end-1)&(x.method=="volume")].s),
                          np.flatnonzero(asof.alert20))
    return x,asof,int(u)


def export(x,asof):
    names=dict(volume="异常量超涨",mirror="原规则方向镜像",inverse="倒数图镜像")
    tab=x.assign(method=x.method.map(names))
    cols=dict(method="条件",date="信号日",symbol="代码",name="名称",rank="当日排名",price="原收盘价",
      premium="比EMA26高",atr="超出ATR数",inv_d="倒数图对EMA26偏离",inv_atr="倒数图ATR偏离",
      vol="前20日均量倍数",record="量创60日新高",amount="20日成交额代理元",hot="市场双门槛",
      entry="次一交易日",opening="次开原价",terminal="第20日",end_price="第20日原价",
      net5="5日模拟净收益",net10="10日模拟净收益",net20="20日模拟净收益",net60="60日模拟净收益",
      metadata="股本资料有档",corrected="有窗口涉及已核对的送转",mature="20日历已到期")
    save(tab[list(cols)].rename(columns=cols),"独立看空信号明细")
    z=tab[(tab.method==names["volume"])&(tab.last_mature|(tab.t==tab.t.max()))]
    save(z[list(cols)].rename(columns=cols),"最近两批")
    final=asof.rename(columns=dict(symbol="代码",name="名称",date="日期",price="原价",premium="比EMA26高",
       active="状态有效",atr_units="超出ATR数",vol="前20日均量倍数",record="量创60日新高",amount="成交额代理",
       rank="异常量组排名",pool="异常量组总数",cutoff="提示数量",alert20="20日提示",alert5="5日提示",
       mirror="方向镜像",inverse="倒数图镜像",reason="20日提示说明"))
    save(final,"截至档案末日逐股状态")


def strips(q,x,inv):
    # Contiguous records across dates compress well. Store independent local chunks
    # so a single stock lookup never has to decode the whole archive.
    m=q.m
    review=Adjustments(m)
    jumps=np.load(OUT/"jumps.npy",mmap_mode="r")
    raw=[]
    ages=np.arange(-BEFORE,AFTER+1)
    start=time.monotonic()
    for head in range(0,len(x),CHUNK*16):
        part=x.iloc[head:head+CHUNK*16]
        t=part.t.to_numpy()[:,None];s=part.s.to_numpy()[:,None]
        days=t+ages[None,:]
        past=days<0
        limit=np.where(t<m.cut,m.cut,m.end)
        outside=past|(days>=limit)
        days=np.clip(days,0,m.end-1)
        r=m.bar[days,s];v=inv[days,s]
        adj=review(days,s)
        scale=100.*adj/(r["c"][:,BEFORE]*adj[:,BEFORE])[:,None]
        valid=(r["op"]>0)&~outside
        with np.errstate(divide="ignore",invalid="ignore"):
            px=r["c"]*scale
            # EMA of the reciprocal is not the reciprocal of the price EMA.
            arr=np.stack([r["o"]*scale,r["h"]*scale,r["l"]*scale,px,
                px/(1.+r["d"]),10000./px/(1.+v["d"]),r["vol"],r["px"],jumps[days,s]],axis=-1)
        arr[~valid]=0
        arr[~np.isfinite(arr)]=0
        # Do not show the unpatched EMA as a verified line through the missing action.
        arr[review.disputed[days,review.slots[s]],4:6]=0
        arr=arr.round(4).astype("<f4")
        assert np.allclose(arr[:,BEFORE,3],100.,atol=.0002)
        for pos in range(0,len(part),CHUNK):
            payload=gzip.compress(arr[pos:pos+CHUNK].tobytes(),compresslevel=4,mtime=0)
            raw.append(base64.b64encode(payload).decode("ascii"))
        if head%(CHUNK*160)==0:print("chart",head,len(x),round(time.monotonic()-start,1),flush=True)
    (OUT/"strips.json").write_text(json.dumps(raw,separators=(",",":")),encoding="ascii")
    return len(raw)


def main():
    q=Samples()
    inv=inverse_cache(q.m)
    x,snapshot,last=lists(q,inv)
    x.to_parquet(OUT/"cases.parquet",index=False)
    export(x,snapshot)
    print("records",x.groupby("method").size().to_dict(),q.m.days[last],flush=True)
    blocks=strips(q,x,inv)
    summary("strip_config",dict(before=BEFORE,after=AFTER,chunk=CHUNK,fields=9,latest=last,
              blocks=blocks,n=len(x),asof=q.m.days[-1]))
    print("strips",blocks,flush=True)


if __name__=="__main__":main()
