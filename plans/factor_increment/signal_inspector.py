"""Compact per-prompt audit trail for the local viewer, no network or broker access."""
from concentration import *
import zlib,base64

BATCH=24
SAMPLES=["300554.SZ","300707.SZ","300549.SZ","002290.SZ","002230.SZ","300766.SZ"]


def encode(raw):return base64.b64encode(zlib.compress(raw,3)).decode("ascii")


def stock_data():
    q,x=inputs();labels,v=features();rules=lock()
    legs,selected=causal_active(q,x,v,"test")
    lo,hi=q.span("test")
    cut=np.flatnonzero((x.t>=lo)&(x.t<hi))
    at=np.searchsorted(cut,legs.id.to_numpy())
    assert np.array_equal(cut[at],legs.id.to_numpy())
    width=(len(labels)+7)//8
    # The same catalogue id can have *opposite* orientations on the two sides.
    used=np.zeros((len(cut),len(labels)),dtype=bool)
    for j,r in enumerate(rules,1):
        ids=at[selected[j]&(legs.side.to_numpy()==r.side)]
        if r.keep>=0:used[ids,r.id]=True
    dtype=np.dtype([("t","<u2"),("side","i1"),("source","u1"),("number","u1"),("base","u1"),
                ("px","<f8"),("conditional","<f8"),("returns","<f8",(4,)),
                ("yes","u1",width),("missing","u1",width),("enter","u1",width)])
    out=np.zeros(len(cut),dtype)
    assert x.rank[cut].max()<256
    out["t"]=x.t[cut];out["side"]=x.d[cut];out["source"]=x.tier[cut];out["number"]=x.rank[cut]
    out["base"][at]=selected[0]
    out["conditional"]=np.nan
    out["conditional"][at]=legs.net.to_numpy()
    out["px"][at]=q.flat["op"][x.z[cut[at]]+1]
    info=pd.read_parquet(OUT/"alerts.parquet").iloc[cut]
    out["returns"]=info[["move"+str(k) for k in HORIZONS]].to_numpy()
    out["yes"]=np.packbits(v[:,cut].T==1,axis=1,bitorder="little")
    out["missing"]=np.packbits(v[:,cut].T<0,axis=1,bitorder="little")
    out["enter"]=np.packbits(used,axis=1,bitorder="little")
    assert dtype.itemsize==54+width*3
    boundaries=np.searchsorted(x.s[cut],np.arange(q.S+1))
    shelf=OUT/"signals";shelf.mkdir(parents=True,exist_ok=True)
    earlier=json.loads((TURNS/"builtins.json").read_text(encoding="utf8"))
    assert int(earlier["size"])==BATCH and int(earlier["row_size"])==52
    cached={};items=[]
    for begin in range(0,q.S,BATCH):
        members={}
        for s in range(begin,min(q.S,begin+BATCH)):
            symbol=q.stocks.symbol[s]
            rec=out[boundaries[s]:boundaries[s+1]]
            members[s]=encode(rec.tobytes())
            items.append([symbol,q.stocks.name[s] if pd.notna(q.stocks.name[s]) else "",int((rec["side"]==1).sum()),int((rec["side"]==-1).sum())])
            if symbol in SAMPLES:cached[s]=members[s]
        (shelf/f"{begin//BATCH}.js").write_text("window.readAlertBlock("+json.dumps(members,separators=(",",":"))+");",encoding="ascii")
    # Decode every exported row in a second pass and reconcile all admission counts and net sums.
    again=[]
    for batch in range(0,q.S,BATCH):
        data=(shelf/f"{batch//BATCH}.js").read_text(encoding="ascii")
        blob=json.loads(data[len("window.readAlertBlock("):-2])
        for s in range(batch,min(batch+BATCH,q.S)):
            again.append(np.frombuffer(zlib.decompress(base64.b64decode(blob[str(s)])),dtype))
    chk=np.concatenate(again);assert chk.tobytes()==out.tobytes()
    active=np.unpackbits(chk["enter"],axis=1,bitorder="little")[:,:len(labels)].view(bool)
    replay=read("replays").query("period=='test'").set_index(["key","side"])
    for a in rules:
        if a.keep<0:continue
        z=chk["conditional"][active[:,a.id]&(chk["side"]==a.side)]
        ref=replay.loc[a.key,a.side]
        assert np.isfinite(z).sum()==ref.n
        if ref.n:assert abs(np.nanmean(z)-ref.net)<1.e-12
    doc("inspection",dict(stocks=items,days=q.days.tolist(),width=width,batch=BATCH,
                  size=out.dtype.itemsize,alerts=cached,series=earlier["samples"]))
    print("recoded",len(chk),"triggers",width,"bytes per bitset",flush=True)


if __name__=="__main__":stock_data()
