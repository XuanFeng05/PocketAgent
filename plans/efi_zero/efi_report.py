"""Build a self-contained offline teaching report with verifiable daily examples."""
from efi_events import *
from efi_stats import safe
from efi_daily import PRIMARY


def example(q,s,t,locations,cal,title):
    ix,c,h,l,v,good=prices(q,s,locations,cal)
    g=next(g for g in chunks(q,s,ix,good) if t in ix[g])
    e=one(ix[g],c[g],h[g],l[g],v[g],cal)[1]
    focus=np.flatnonzero(ix[g]==t)[0]
    assert focus>=12 and focus+20<len(g)
    assert np.all(np.diff(ix[g[focus-2:focus+1]])==1)
    chosen=g[focus-12:focus+21]
    scan=ix[chosen]
    assert scan[-1]==t+20 and scan[13]==t+1
    o=q.bars["op"][s,scan]
    cf=c[chosen]
    rows=[[str(q.days[id_]),float(op),float(hi),float(lo),float(cl),float(f/1e4),
          float(vol/1e4)] for id_,op,hi,lo,cl,f,vol in zip(scan,o,h[chosen],l[chosen],cf,
          e[focus-12:focus+21],v[chosen])]
    flag=int(state()[s,t]["code"])
    assert abs(flag)==4
    assert (q.bars["flag"][s,t+1]&(BUY if flag>0 else SELL))!=0
    return dict(name=q.stocks.name.iat[s],symbol=q.stocks.symbol.iat[s],title=title,
            date=q.days[t],side=1 if flag>0 else -1,rows=rows,ratio=float(e[focus]/e[focus-1]),
            forward=[float(cf[12+n]/o[13]-1.) for n in H[:3]])


def cases(q):
    files=raw_map();cal=Calendar(q.days);a=events()
    lo,hi=q.span("test")
    available=(a["t"]>=lo)&clock(a,1,2,hi)&(a["code"]==4)
    flat=available&((a["flags"]&FLAT2)>0)
    idx=a[flat]
    # Latest full-window flat example, then first by the stable stock index.
    flat_example=idx[idx["t"]==idx["t"].max()][0]
    choices=[(flat_example["s"],flat_example["t"],"连续两天平收，仍然触发")]
    for symbol,side in [("002230.SZ",1),("002230.SZ",-1),("002290.SZ",1)]:
        s=int(q.stocks.s[q.stocks.symbol==symbol].iloc[0])
        x=a[a["s"]==s]
        t=int(x["t"][(x["code"]==4*side)&clock(x,side,2,hi)&(x["t"]>=lo)][-1])
        choices.append((s,t,"最近一个可观察满 20 日的"+("水下" if side>0 else "水上")+"样本"))
    return [example(q,int(s),int(t),files,cal,label) for s,t,label in choices]


def records(df):
    return json.loads(df.to_json(orient="records",force_ascii=False,double_precision=10))


def data():
    q=Study();examples=cases(q)
    d=dict(cases=examples,periods={k:[q.days[q.span(k)[0]],q.days[q.span(k)[1]-1]] for k in ERAS})
    tables=dict(main="family64",perf="performance_code",trend="contrasts_code",
                match="matching",pivots="turn_differences",years="yearly",ratios="ratios",
                crossing="crossing",paths="paths",check="checks",overlay="overlay",orCases="or_policy")
    for key,file in tables.items():
        f=read(file)
        if key=="perf":f=f[(f.period=="test")&(f.scene=="all")]
        if key=="trend":
            f=f[((f.period=="test")|(f.scene=="all"))&f.pair.isin(["full_vs_rest","half_vs_slow"])&(f.metric=="ret")]
        if key in ("pivots","paths","ratios","match","crossing","check","overlay","orCases","years"):
            f=f[f.period=="test"]
        if key=="paths":f=f[f.variant=="nonoverlap"]
        if key=="years":f=f[(f.metric=="ret")&(f.pair=="full_vs_rest")]
        if key=="ratios":f=f[f.condition.isin(["flat","flat_twice","adverse","favorable"])]
        if key=="overlay":f=f[f.version=="balanced"]
        if key=="check":f=f[(f.metric=="ret")&f.variant.isin(["no_actions","no_flat","clean"])]
        d[key]=records(f)
    return d


def build():
    d=data()
    template=(HERE/"efi_review.html").read_text(encoding="utf8")
    source="\n".join((HERE/name).read_text(encoding="utf8") for name in ("efi_review.js","efi_chart.js"))
    html=template.replace("/*CODE*/",source).replace("/*DATA*/null",
        json.dumps(d,allow_nan=False,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c"))
    (OUT/"index.html").write_text(html,encoding="utf8")
    print("report",len(html),[(r["symbol"],r["date"]) for r in d["cases"]])


if __name__=="__main__":build()
