"""Offline construction from prices and close-time states. No prior trade ledger required."""
from pathlib import Path
import sys,json
from functools import lru_cache
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bearish_signals"))
from core import SOURCE, OUT as BEAR, np,pd,data,dates,bit,shock,tradable
from reviewed_actions import Adjustments
from archive import library
from dense import picks
from market import signals, anchors
from screens import take

OUT=SOURCE.parent/"signal_pairs_20261127"
DT=np.dtype([("op","<f8"),("cl","<f8"),("flag","<u2"),("signal","u1")])
BUY,SELL,BUY_C,SELL_C,VALID,BLOCK,JUMP,SHORT_OK,STRICT_BUY,STRICT_SELL,STRICT_BC,STRICT_SC=(
    1<<j for j in range(12))
LONG,SHORT,NORMAL,ANCHOR,HOT,GAP20=1,2,4,8,16,32
FEE=.001


def frame(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def dump(name,f):
    OUT.mkdir(parents=True,exist_ok=True)
    f.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def save_json(name,x):
    (OUT/(name+".json")).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


def clock_ranges(m):
    return {k:dates(m,k) for k in ("full","early","middle","late","old","recent")}


def screening(a,gate):
    active=a["valid"]>0
    liquid=active&tradable(a)
    abnormal=shock(a)
    premium=bit(a,21)&liquid
    dip=bit(a,22)&liquid&~abnormal
    up=take(-a["d"],dip) if gate else np.zeros_like(active)
    down=take(a["d"],premium&abnormal)
    caution=take(a["d"],premium&~abnormal)
    other=liquid&~abnormal&(a["d"]>=.20)
    assert not (up&(down|caution)).any() and not (down&caution).any()
    return up,down,caution,other


def quote_flags(op,cl,ref,band,valid,blocked,jump):
    def round_price(x):return np.floor(x*100+.5000001)/100
    def limits(width):
        upper=round_price(ref*(1+width));lower=round_price(ref*(1-width))
        return (op<upper-1.e-7,op>lower+1.e-7,cl<upper-1.e-7,cl>lower+1.e-7)
    y=np.zeros(len(op),dtype="u2")
    for tag,flag in zip([BUY,SELL,BUY_C,SELL_C,STRICT_BUY,STRICT_SELL,STRICT_BC,STRICT_SC],
                        [*limits(band),*limits(.05)]):
        y[valid&flag]|=tag
    y[valid]|=VALID
    y[blocked]|=BLOCK
    y[valid&jump]|=JUMP
    y[valid&(op>=round_price(ref)-1.e-7)]|=SHORT_OK
    return y


def build():
    import time
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    m=data()
    calendar=pd.read_csv(SOURCE/"calendar.csv",float_precision="round_trip")
    assert (calendar.date.to_numpy()==m.days).all()
    timing=signals(calendar,"dual")
    old_anchors=set()
    for region in ["full","old"]:
        old_anchors.update(anchors(calendar,*dates(m,region),20,0,"dual"))
    review=Adjustments(m)
    ids=np.arange(len(m.names))
    correction={r.ex:[] for r in review.table.itertuples()}
    for r in review.table.itertuples():correction[r.ex].append((r.code,r.factor))
    out=np.lib.format.open_memmap(OUT/"prices.npy",mode="w+",dtype=DT,shape=(len(m.names),m.end))
    rows=[]
    for start_day in range(0,m.end,192):
        # Avoid creating a second full-size temporary file.
        tile=np.empty((min(192,m.end-start_day),len(ids)),dtype=DT)
        for k in range(len(tile)):
            t=start_day+k
            a=m.bar[t];valid=a["valid"]>0
            b=bit(a,22).sum()/valid.sum();z=bit(a,30).sum()/valid.sum()
            hot=(bit(a,21).sum()/valid.sum()>=.20)&(bit(a,29).sum()/valid.sum()>=.10)
            gate=(b>=.20)&(z>=.10)
            assert gate==timing[t]
            up,down,caution,other=screening(a,gate)
            if gate:assert np.array_equal(up,picks(m,t)["discount_q"])
            sign=up.astype("u1")*LONG+down.astype("u1")*SHORT+caution.astype("u1")*NORMAL
            if t in old_anchors:sign[up]|=ANCHOR
            if hot:sign|=HOT
            sign[other]|=GAP20
            tile["signal"][k]=sign
            # The multiplier cancels in period returns unless a documented distribution
            # was crossed. Signal generation above never observes these future inputs.
            mul=review(t,ids)
            op=a["op"];cl=a["px"]
            tile["op"][k]=a["o"]*mul
            tile["cl"][k]=a["c"]*mul
            band=np.where(m.star|(m.gem&(m.days[t]>="2020-08-24")),.2,.1)
            ref=op/(1.+a["gap"])
            for j,mult in correction.get(t,[]):ref[j]*=mult
            quote=(op>0)&(cl>0)&(a["o"]>0)&(a["c"]>0)&(a["blocked"]==0)
            drift=np.maximum(np.abs(op-ref),np.abs(cl-ref))
            jump=drift>(band+.015)*ref
            tile["flag"][k]=quote_flags(op,cl,ref,band,quote,a["blocked"]>0,jump)
            rows.append(dict(t=t,date=m.days[t],valid=int(valid.sum()),b=b,a=z,hot=hot,gate=gate,
              long_n=int(up.sum()),short_n=int(down.sum()),normal_n=int(caution.sum()),
              anchor=t in old_anchors,open_quotes=int(quote.sum())))
        out[:,start_day:start_day+len(tile)]=tile.T
        if start_day%960==0:print(m.days[start_day],round(time.monotonic()-start,2),flush=True)
    out.flush()
    df=pd.DataFrame(rows)
    dump("calendar",df)
    metadata=np.load(BEAR/"meta.npy")
    names=library().names
    symbols=pd.DataFrame(dict(s=ids,symbol=m.names,name=[names.get(s,"") for s in m.names],
                            board=m.board,metadata=metadata))
    dump("stocks",symbols)
    # Check that the two reproduced short screens have identical membership
    # to the earlier full-market study. Reconstruct the sparse alert tape.
    keep=np.nonzero(out["signal"]&(LONG|SHORT|NORMAL|GAP20))
    s,t=keep
    packed=pd.DataFrame(dict(s=s,t=t,signal=out["signal"][s,t]))
    packed.to_parquet(OUT/"signals.parquet",index=False)
    old=pd.read_parquet(BEAR/"focal.parquet",columns=["s","t"])
    alert=packed.loc[(packed.signal&SHORT)!=0,["s","t"]]
    assert set(map(tuple,old.to_numpy()))==set(map(tuple,alert.to_numpy()))
    assert len(old)==len(alert) and len(old_anchors)==79
    periods=clock_ranges(m)
    save_json("dates",dict(periods=periods,dates=m.days.tolist(),quotes=m.bar.shape[1]))
    print("verified short",len(old),flush=True)
    for key,(lo,hi) in periods.items():
        x=df.iloc[lo:hi]
        print(key,len(x),x.gate.sum(),x.long_n.sum(),x.short_n.sum(),x.normal_n.sum(),flush=True)


class Tape:
    def __init__(self):
        cfg=json.loads((OUT/"dates.json").read_text(encoding="utf8"))
        self.periods=cfg["periods"]
        self.days=np.array(cfg["dates"])
        self.symbols=frame("stocks")
        self.cal=frame("calendar")
        self.bars=np.load(OUT/"prices.npy",mmap_mode="r")
        assert self.bars.shape==(cfg["quotes"],len(self.days)) and self.bars.dtype==DT


if __name__=="__main__":build()
