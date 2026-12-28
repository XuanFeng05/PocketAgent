"""Offline daily OHLCV and signal history. Compressed by stock, no web server needed."""
from turns import *
from pairing import load_sets,combined,bounds
from landmarks import Frame
import base64,zlib
sys.path.insert(0,str(HERE.parent/"signal_followthrough"))
from after_exit import raw_map,rawread

SIZE=24
SAMPLE_CODES=["300554.SZ","300549.SZ","300707.SZ","300766.SZ","002290.SZ","002230.SZ"]
ROW=np.dtype([("t","<u2"),("flag","<u2"),("o","<f8"),("c","<f8"),("h","<f4"),
           ("l","<f4"),("v","<f8"),("ema","<f4"),("tier","i1"),("ref","i1"),
           ("single","i1"),("watch","i1"),("move","<f4"),("d","<f4")])
assert ROW.itemsize==52


def layers(q,sets):
    n=len(q.flat)
    tier=np.zeros(n,"i1")
    marks=np.zeros(n,"i1")
    once=np.zeros(n,"i1")
    watch=np.zeros(n,"i1")
    for side in [1,-1]:
        k=int(side<0)
        for j,key in enumerate(("original","extra","balanced_only")):
            xs=sets[key][k];assert not tier[xs].any()
            tier[xs]=side*(j+1)
        watch[sets["watch_only"][k]]=side
        assert np.array_equal(np.flatnonzero(tier*side>0),sets["balanced"][k])
        # Catalogue full 2011+ reference turns for replay, whether or not the stock is selected.
        f=Frame(q,"full",side)
        # A flat 41-session range cannot simultaneously meet the two 10% tests.
        assert not marks[f.piv].any()
        marks[f.piv]=side
        active=f.subset(sets["balanced"][k])
        hit=f.match(active)>=0
        once[active[hit]]=side
    return [a.reshape(q.S,q.T) for a in (tier,marks,once,watch)]


def pack(q,s,locations,dt,fields,ranges):
    lo,hi=q.span("full")
    raw=rawread(locations[q.stocks.symbol[s]])
    series=q.bars[s]
    feat=q.f[s]
    take=(series["flag"]&(VALID|BLOCK))!=0
    take[:lo]=False
    t=np.flatnonzero(take)
    rec=np.zeros(len(t),ROW)
    rec["t"]=t;rec["flag"]=series["flag"][t]
    live=(series["flag"][t]&VALID)>0
    if not len(t):
        assert not fields[0][s,lo:].any()
        return rec,0
    use=t[live]
    quotes=raw.reindex(dt[use])
    price=quotes[["open","high","low","close"]].to_numpy(float)
    volume=quotes.volume.to_numpy(float)
    aligned=price/price[:,3:]*series["cl"][use,None]
    truth=np.column_stack([series["op"][use],ranges[s,use,1],ranges[s,use,0],series["cl"][use]])
    same=np.isfinite(price).all(axis=1)&(price>0).all(axis=1)&np.isfinite(volume)&(volume>0)
    same&=np.isclose(aligned,truth,rtol=1.2e-4,atol=1.e-6).all(axis=1)
    # Keep OHLC from the research tape, show volume only for an unambiguous raw archive match.
    for k,a in zip("ohlc",truth.T):rec[k][live]=a
    rec["v"][live]=np.where(same,volume,np.nan)
    # Packed highs/lows use float32, while entry/exit prices retain double precision.
    aligned_precision=truth.astype("f4")
    assert (aligned_precision[:,1]>=aligned_precision[:,[0,3]].max(axis=1)).all()
    assert (aligned_precision[:,2]<=aligned_precision[:,[0,3]].min(axis=1)).all()
    d=feat["d"][use]
    rec["ema"][live]=np.divide(series["cl"][use],1.+d,out=np.zeros(len(use)),where=np.isfinite(d)&(d>-.999))
    rec["move"][live]=feat["move"][use]
    rec["d"][live]=d
    for k,v in zip(("tier","ref","single","watch"),fields):rec[k]=v[s,t]
    assert int((rec["tier"]!=0).sum())==int((fields[0][s,lo:]!=0).sum())
    return rec,int((~same).sum())


def encode(a):
    t=a.tobytes()
    return base64.b64encode(zlib.compress(t,level=2)).decode("ascii")


def main():
    q=Study();sets=load_sets(True,True,True)
    locations=raw_map();dt=pd.DatetimeIndex(q.days);fields=layers(q,sets)
    ranges=np.load(OUT/"ranges.npy",mmap_mode="r")
    (OUT/"book").mkdir(exist_ok=True)
    start=time.monotonic();rows=[];samples={}
    codes=q.stocks.symbol.tolist()
    assert len(codes)==len(set(codes))
    for g in range(0,q.S,SIZE):
        packed=[]
        for s in range(g,min(g+SIZE,q.S)):
            rec,bad=pack(q,s,locations,dt,fields,ranges)
            payload=encode(rec)
            packed.append(payload)
            a=rec["tier"]
            rows.append(dict(s=s,symbol=codes[s],name=q.stocks.name[s],days=int(((rec["flag"]&VALID)!=0).sum()),
                      alerts=int((a!=0).sum()),buys=int((a>0).sum()),sells=int((a<0).sum()),
                      missing_volume=bad,last=int(rec["t"][-1]) if len(rec) else -1,
                      size=len(payload)))
            if codes[s] in SAMPLE_CODES:samples[s]=payload
        with (OUT/"book"/f"{g//SIZE}.js").open("w",encoding="ascii") as dst:
            dst.write("window.receiveLocalBars("+str(g)+","+json.dumps(packed,separators=(",",":"))+");")
        if g%600==0:print("archive",g,round(time.monotonic()-start,1),flush=True)
    assert len(samples)==len(SAMPLE_CODES)
    r=pd.DataFrame(rows)
    save(r,"book")
    doc("builtins",dict(size=SIZE,row_size=ROW.itemsize,samples=samples))
    print(r[["days","alerts","buys","sells","missing_volume","size"]].sum().to_dict(),flush=True)


if __name__=="__main__":main()
