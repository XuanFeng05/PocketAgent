"""Write an offline investigation. Only the source template belongs in version control."""
from force_bench import *


def slim(frame):
    return json.loads(frame.to_json(orient="records",force_ascii=False,double_precision=10))


def cases(q):
    probes=pd.read_parquet(OUT/"probes.parquet",filters=[("window","==",20),("side","==",1),
           ("reclaim","==",True),("ef13","==",1)])
    waiting=pd.read_parquet(OUT/"sell_wait_ledger.parquet",filters=[("days","==",20),("valid","==",True),("gate","==",1)])
    files=raw_map();cal=Calendar(q.days)
    groups={}
    for index,code in enumerate(["002290.SZ","002230.SZ","300549.SZ","300766.SZ"]):
        s=int(q.stocks.s[q.stocks.symbol==code].iat[0])
        t,c,h,l,v,ok=prices(q,s,files,cal)
        pool=probes if index<2 else waiting
        examples=pool[(pool.s==s)&(pool.t>=q.span("test")[0])&(pool.t+20<q.T)].sort_values("t").tail(2)
        rows=[]
        for ob in examples.itertuples():
            g=next(a for a in chunks(q,s,t,ok) if ob.t in t[a])
            ts=t[g]
            u=np.flatnonzero(ts==ob.t)[0]
            if index<2:
                prev=np.flatnonzero(ts==ob.p)[0]
                begin=prev-7
                a=prev;b=u
            else:
                a=u+1;b=np.flatnonzero(ts==ob.exit)[0]
                begin=u-13
            end=min(u+26 if index<2 else u+30,len(ts))
            assert begin>=0 and end>b and ts[u+1]==ob.t+1
            dc,_,_=smoothed(c[g],v[g])
            e=avg(dc*v[g],13)/1.e4
            vol=v[g]/rolling(v[g])
            series=[]
            for k in range(begin,end):
                z=g[k]
                series.append([q.days[t[z]],q.bars["op"][s,t[z]],float(h[z]),float(l[z]),
                               float(c[z]),float(vol[k]),float(e[k])])
            info=dict(code=code,name=q.stocks.name[s],rows=series,signal=int(u-begin),
                      a=int(a-begin),b=int(b-begin),date=q.days[ob.t],mode="div" if index<2 else "wait")
            if index<2:
                i=a-2+np.argmin(e[a-2:a+1]);j=b-2+np.argmin(e[b-2:b+1])
                assert e[i]<e[j]<0 and l[g[b]]<l[g[a]]<c[g[b]]
                assert ts[u+20]==ob.t+20
                info.update(i=int(i-begin),j=int(j-begin),change=float(c[g[u+20]]/q.bars["op"][s,ob.t+1]-1))
            else:
                info.update(why=ob.why,lag=ob.elapsed,change=ob.change)
                np.testing.assert_allclose(ob.change,series[b-begin][1]/series[a-begin][1]-1)
            rows.append(info)
        assert len(rows)==2
        groups[code]=rows
    return groups


def publish():
    bundle=dict(cases=cases(Study()))
    tables=dict(baseline=pd.read_csv(EFI/"family64.csv"),bench=read("benchmarks"),pressure=read("main20"),
          levels=read("volume12"),wait=read("wait_sells"),grade=read("grades"),probes=read("probe24"),
          screen=read("grade_contrasts"),stage=read("stages"),simulation=read("trade_filter"))
    for key,d in tables.items():
        if key=="bench":d=d[(d.scope=="all")&(d.period=="test")&d.ref.isin(["market_common","nondiv_common","no_div"])]
        if key=="grade":d=d[(d.scope=="all")&(d.period=="test")]
        if key=="wait":d=d[(d.gate==1)&(d.period=="test")]
        if key=="screen":d=d[(d.scope=="all")&(d.period=="test")&(d.key.isin(["volume","timing","repeat"]))&(d.method=="day")]
        if key=="stage":d=d[(d.period=="test")&d.method.isin(["day","atr","price","volume"])]
        if key=="simulation":d=d[(d.scope=="priced")&(d.method=="limits")&(d.side==-1)]
        bundle[key]=slim(d)
    html=(HERE/"investigation.html").read_text(encoding="utf8")
    js="\n".join((HERE/name).read_text(encoding="utf8") for name in ("investigation.js","force_chart.js"))
    html=html.replace("/*JS*/",js).replace("/*DATA*/null",json.dumps(bundle,ensure_ascii=False,
              allow_nan=False,separators=(",",":")).replace("<","\\u003c"))
    (OUT/"index.html").write_text(html,encoding="utf8")
    print("offline report",len(html),flush=True)


if __name__=="__main__":publish()
