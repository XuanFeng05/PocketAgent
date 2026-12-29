"""Small overlay on the unchanged previous candle packs; embed only the six guided examples."""
from guard_data import *
import base64,zlib

BOOK=OUT/"replay"
SHOW=["base","twin","close_vol","weak10","severe","triple","skip60"]
EXAMPLES=("000572.SZ","002290.SZ","603239.SH","002230.SZ","600570.SH","300466.SZ")
EVENT="2025-09-15"


def num(x,places=6):
    return round(float(x),places) if np.isfinite(x) else None


def encode(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')


def original(block):
    path=PRIOR/"ticker"/f"{block}.js"
    x=path.read_text(encoding="utf8")
    assert x.startswith("window.stockPiece(") and x.endswith(");")
    return json.loads(x[len("window.stockPiece("):-2])


def data(m):
    BOOK.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((PRIOR/"catalog.json").read_text(encoding="utf8"))
    width=cfg["width"];offset=m.n-len(cfg["dates"])
    assert np.array_equal(m.days[offset:],cfg["dates"]) and cfg["step"]==30
    d=pd.read_parquet(OUT/"full_base.parquet")
    f=pd.read_parquet(OUT/"full_features.parquet")
    y=pd.read_parquet(OUT/"full_outcomes.parquet")
    assert np.array_equal(d.signal,f.t)
    ledger=pd.read_parquet(OUT/"full/ledgers.parquet",filters=[("policy","in",SHOW)])
    cash=pd.read_parquet(OUT/"full/trades.parquet",filters=[("rule","in",SHOW)])
    old=pd.read_parquet(PRIOR/"reentry_long.parquet",filters=[("rule","=","hold")]).set_index("s")
    columns=["annual","dd","ret","invest","sells"]
    books={v:cash[cash.rule==v].set_index("s") for v in SHOW}
    log={k:ledger[ledger.policy==k].reset_index(drop=True) for k in SHOW}
    for k,x in log.items():
        assert np.array_equal(d.s,x.s) and np.array_equal(d.signal,x.t)
    # action = [execution session, clock, exit price, return session, return price, additional shares]
    # clock = 0 for open and 1 for close. No exit is encoded as a missing execution date.
    by_name={}
    for e in d.itertuples():
        i=e.Index;s=e.s
        u=f.iloc[i];z=y.iloc[i]
        actions={}
        for key,rows in log.items():
            if key!="base" and not rows.chosen.iat[i]:continue
            a=rows.out.iat[i];h=rows.back.iat[i]
            endprice=m.o[h,s] if h<m.n else m.c[-1,s]
            if a<h:
                late=bool(rows.close.iat[i])
                price=m.c[a,s] if late else m.o[a,s]
                action=[int(a-offset),int(late),num(price)]
            else:action=[None,0,None]
            actions[key]=action+[None if h==m.n else int(h-offset),num(endprice),
                num(math.expm1(rows.delta.iat[i]),7)]
        features=[num(w) for w in (u.r5,u.vol,u.clv,u.below,u.bias,u.top60,u.r1,u.r20,e.score)]
        events=dict(t=int(e.signal-offset),initial=bool(e.initial),feat=features,
                 breakout=bool(u.new60),top=bool(u.highday),lock=bool(u.lock),actions=actions,
                 future=[num(z[k]) for k in ("f5","f10","f20","f60","run60","fail60","mfe60","mae60")])
        by_name.setdefault(s,[]).append(events)
    chart={};source={};coverage=0
    for group in range(math.ceil(m.q.S/width)):
        code={}
        for s in range(group*width,min((group+1)*width,m.q.S)):
            if s not in books["base"].index:continue
            summary={}
            for label,r in books.items():
                summary[label]=[num(r.at[s,col]) for col in columns]
            summary["hold"]=[num(old.at[s,k]) for k in ("annual","dd","ret","exposure","sells")]
            vols=m.q.f["vol"][s,offset:]
            compressed=np.clip(np.rint(np.nan_to_num(vols,nan=0.)*20),0,255).astype("u1")
            volume=base64.b64encode(zlib.compress(compressed.tobytes())).decode()
            v=dict(start=int(books['base'].at[s,"first"]-offset),rows=by_name.get(s,[]),
                   summary=summary,volume=volume,quoted=bool(books['base'].at[s,'mark_ok']))
            code[s]=v
            if m.symbol[s] in EXAMPLES:
                chart[s]=v;source[s]=original(group)[str(s)]["candles"]
        coverage+=len(code)
        (BOOK/f"{group}.js").write_text("window.loadOverlay("+encode(code)+");",encoding="utf8")
    assert coverage==len(books["base"])==cfg["count"] and len(chart)==len(EXAMPLES)
    meta={k:cfg[k] for k in ("catalog","count","dates","width","step")}
    meta.update(demo=EXAMPLES,signal=EVENT)
    (OUT/"guard_catalog.json").write_text(encode(meta),encoding="utf8")
    (OUT/"guard_examples.json").write_text(encode(dict(trades=chart,prices=source)),encoding="utf8")
    print("packed",coverage,"accounts",len(d),"original windows",len(source),"embedded",flush=True)


if __name__=="__main__":
    with study_command(OUT):data(Market())
