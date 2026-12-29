"""No remote access. Verify raw source preservation, signal clocks and every packed stock series."""
from viewer_data import *
from preserve import digest,ARCHIVE,OLD
from build_features import characteristics
from standalone import marks
import zipfile


def old_snapshot():
    meta=json.loads((ARCHIVE/"archive.json").read_text(encoding="utf8"))
    with (ARCHIVE/meta["archive"]).open("rb") as f:assert digest(f)==meta["sha256"]
    hashes={row["path"]:row["sha256"] for row in meta["files"]}
    existing={"report/"+p.relative_to(OLD).as_posix():p for p in OLD.rglob("*") if p.is_file()}
    assert hashes.keys()<=existing.keys()
    for name,value in hashes.items():
        with existing[name].open("rb") as f:assert digest(f)==value,name
    with zipfile.ZipFile(ARCHIVE/meta["archive"]) as z:
        for name,value in hashes.items():
            with z.open(name) as f:assert digest(f)==value,name
        assert json.loads(z.read("files.json"))==meta["files"]
        assert z.read("README.md").decode()==(ARCHIVE/"结论.md").read_text(encoding="utf-8-sig")
    return dict(files=len(hashes),extra=len(existing)-len(hashes),sha256=meta["sha256"])


def check_features(q,p,h):
    first,offs,s,ready=bounds(q)
    raw=load("features");index=load("index")
    ranges=np.load(TURNS/"ranges.npy",mmap_mode="r")
    ix=np.unique(np.r_[np.arange(0,q.S,124),856,915,np.arange(q.S-96,q.S)])
    start=first-160;rows=0
    for a in range(0,len(ix),27):
        ids=ix[a:a+27];row=p[start:,ids].copy()
        quoted=(row["flag"]&VALID)>0;valid=row["valid"]>0
        band=ranges[ids,start:,:].transpose(1,0,2)
        yes,f=characteristics(row["open"],band[:,:,1],band[:,:,0],row["close"],quoted,valid,(row["flag"]&BLOCK)>0,
                        q.f[ids,start:].T,row["liq"],index[:,0:1])
        t,k=np.where(valid[160:])
        # Direct lookup checks both the date-major index and the resumed feature data.
        pos=lookup(q,t+first,ids[k]);rows+=len(pos)
        np.testing.assert_array_equal(yes[t+160,k],ready[pos])
        y=np.column_stack([f[name][t+160,k] for name in TAGS])
        np.testing.assert_allclose(raw[pos],y.astype("f4"),atol=3.e-7,rtol=2.e-6,equal_nan=True)
    X=load("quantiles");beta=load("coeff");pred=load("scores")
    lo,hi=q.span("test");n=0
    for t in np.unique(np.r_[lo,np.arange(lo,hi,43),np.flatnonzero(np.diff(q.years)!=0)+1,hi-1]):
        if t<lo:continue
        a,b=offs[t-first:t-first+2]
        block=np.flatnonzero(ready[a:b])+a
        v=raw[block]
        r=pd.DataFrame(v).rank(method="average",axis=0).to_numpy()
        size=np.isfinite(v).sum(0)
        z=np.rint(32767*np.nan_to_num((2*r-size-1)/np.maximum(size,1))).astype("i2")
        np.testing.assert_array_equal(z,X[block])
        tmp=centered(z)@beta[q.years[t]-2019]
        np.testing.assert_allclose(tmp,pred["value"][block],atol=1.e-7)
        rank=(pd.DataFrame(tmp).rank(method="average").to_numpy()-.5)/len(block)
        np.testing.assert_allclose(rank,h[t-lo,s[block],:4],atol=1.e-7)
        n+=1
    for name in ("windows","delta_windows","past_windows"):
        w=read(name);assert (w.last_label<w.first_test).all()
        assert (np.searchsorted(q.days,w.last_label)-np.searchsorted(q.days,w.last_signal)==20).all()
    for b in beta:np.testing.assert_array_equal(b[:,3],beta[0][:,2])
    return dict(checked_symbols=len(ix),checked_features=rows,ranking_days=n)


def check_signals(q,p,h):
    f=read("family24");assert len(f)==24
    np.testing.assert_allclose(holm(f.p),f.holm,atol=1.e-11)
    d=pd.read_parquet(OUT/"signals.parquet",filters=[("model","=",2)])
    lo,hi=q.span("test");counts={}
    for side in SIDES:
        a=d[d.side==side].sort_values(["s","t"])
        assert a.groupby("s").t.diff().dropna().min()>=20
        v=h[a.t.to_numpy()-lo,a.s.to_numpy(),2]
        np.testing.assert_array_equal(v,a["rank"])
        assert np.all(v>=.9 if side==1 else v<=.1)
        for k in HORIZONS:
            b=a[a.t<hi-k];s=b.s.to_numpy();t=b.t.to_numpy()
            ok=((p["flag"][t+1,s]&(BUY if side==1 else SELL))!=0)&(p["barrier"][t+k,s]==p["barrier"][t,s])
            np.testing.assert_array_equal(ok,b["r"+str(k)].notna())
            y=p["close"][t[ok]+k,s[ok]]/p["open"][t[ok]+1,s[ok]]-1
            np.testing.assert_allclose(y,b["r"+str(k)][ok],atol=1.e-12)
        data=a[a.r20.notna()].copy()
        for kind,ref in [("market","m20"),("peer","near")]:
            z=side*(data.r20-data[ref])
            y=z.groupby(data.t).mean().mean()
            v=f.query("item==@kind and side==@side and model=='C'").iloc[0]
            assert abs(y-v["diff"])<1.e-11
        counts[str(side)]=len(a)
    return counts


def packed(q,p,h):
    db=obj("catalog");pre=obj("inline");lo,hi=q.span("test")
    nav=load("risk_nav");names=load("risk_names")
    seen=set();events=0;quotes=0;size=0;begin=lo-db["start"]
    assert db["dates"]==q.days[begin:].tolist()
    book=pd.read_parquet(OUT/"reentry_long.parquet",filters=[("rule","=","middle")]).set_index("s")
    for path in sorted(PACK.glob("*.js"),key=lambda a:int(a.stem)):
        raw=path.read_text(encoding="utf8")
        assert raw.startswith("window.stockPiece(") and raw.endswith(");")
        shard=json.loads(raw[len("window.stockPiece("):-2])
        size+=1
        ids=np.asarray(list(map(int,shard)),int)
        if not len(ids):continue
        px=p[begin:,ids].T;col=np.searchsorted(names,ids)
        for j,(k,v) in enumerate(shard.items()):
            s=int(k)
            assert s not in seen and int(path.stem)==s//db["width"]
            seen.add(s)
            if k in pre:assert v==pre[k]
            b=np.frombuffer(zlib.decompress(base64.b64decode(v["candles"])),dtype=BAR)
            assert len(b)==len(db["dates"])
            assert np.array_equal(b["flags"],px["flag"][j])
            assert np.array_equal(b["score"][lo-begin:],h[:,s,2],equal_nan=True)
            a=v["start"]
            assert np.array_equal(b["nav"][a:],nav[a+begin-lo-1:,col[j]])
            assert abs(float(b["nav"][-1])-book.loc[s,"ret"]-1)<1.e-5
            valid=(b["flags"]&VALID)>0
            quotes+=int(valid.sum())
            assert np.array_equal(b["o"][valid],px["open"][j,valid].astype("f4"))
            assert np.array_equal(b["c"][valid],px["close"][j,valid].astype("f4"))
            assert np.all((b["h"]>=np.maximum(b["o"],b["c"]))[valid])
            assert np.all((b["l"]<=np.minimum(b["o"],b["c"]))[valid])
            ratio=1.;prev=-1
            for u in v["events"]:
                t=u["sig"];a=u["out"];y=u["back"];events+=1
                assert t>=prev and a>t and a<t+20
                assert b["score"][t]<=np.float32(.1)
                assert abs(u["score"]-float(b["score"][t]))<1.e-6
                assert abs(u["sale"]/b["o"][a]-1)<2.e-5
                assert u["initial"] or b["flags"][a]&SELL
                if y is not None:
                    assert y>a and b["flags"][y]&BUY and b["score"][y-1]>.5
                    assert abs(u["repurchase"]/b["o"][y]-1)<2.e-5
                    assert u["days"]==y-a
                for n,w in zip(HORIZONS,u["after"]):
                    if w is not None:assert abs(float(b["c"][a+n-1]/b["o"][a])-1-w)<2.e-5
                prev=len(b) if y is None else y
                ratio*=1+u["shares"]
            actual=(book.loc[s,"ret"]+1)/(book.loc[s,"base"]+1)
            assert abs(ratio/actual-1)<5.e-5,s
        if size%80==0:print("shards",size,len(seen),events,flush=True)
    assert set(names.tolist())==seen
    assert events==obj("reconcile")["events"]
    return dict(shards=size,stocks=len(seen),events=events,quotes=quotes)


def run():
    q=Study();p=panel();h=load("history")
    tasks={"base":old_snapshot,"features":lambda:check_features(q,p,h),
      "signals":lambda:check_signals(q,p,h),"ticker":lambda:packed(q,p,h)}
    result={}
    for key,action in tasks.items():
        if len(sys.argv)>1 and key not in sys.argv[1:]:continue
        result[key]=action()
        print(key,result[key],flush=True)
    if len(result)==len(tasks):dump("verified",result)


if __name__=="__main__":run()
