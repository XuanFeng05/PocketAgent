"""Common offline data contracts. No portfolio, buy ledger or order connection."""
from pathlib import Path
import sys, json
from functools import lru_cache
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "breadth_entries"))
from archive import Market, bit, np, pd, OUT as SOURCE, DT
from engine import dates, shock, tradable

OUT = SOURCE.parent/"bearish_signals_20261127"
HORIZONS = (5,10,20,60)
SPANS = ("early","middle","late","full","recent","old")
FEE = .001
INV = np.dtype([("d","<f4"), ("z","<f4"), ("flags","u1",13), ("valid","u1")])
LABELS = json.loads((SOURCE/"info.json").read_text(encoding="utf8"))["states"]


def data():
    m = Market()
    assert len(m.names)==5563 and m.days[-1]=="2026-11-27"
    assert (SOURCE/"quotes.bin").stat().st_size==DT.itemsize*m.bar.size
    assert len(LABELS)==100 and "10%" in LABELS[21][1] and "日新高" in LABELS[86][1]
    return m


def inverse_cache(m):
    inv = np.load(OUT/"inverse.npy",mmap_mode="r")
    assert inv.shape==m.bar.shape and inv.dtype==INV
    meta=json.loads((OUT/"inv_check.json").read_text(encoding="utf8"))
    assert meta["verified"] and meta["stocks"]==len(m.names) and meta["days"]==m.end
    return inv


def net_short(q, fee=FEE):
    """P&L per opening notional on the original scale. Pay on both traded notionals."""
    return (1.-fee)-(1.+fee)*q


def observed(x):
    return np.isfinite(x)&(x>0)


def csv(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig")


def save(frame, name):
    OUT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def summary(name, record):
    (OUT/(name+".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False),
                                   encoding="utf8")


def group_bins(m, a):
    # Identical cross-sectional thresholds across bearish and random groups.
    active = a["valid"] > 0
    def bins(col, count):
        ranks = pd.Series(np.where(active,a[col],np.nan)).rank(pct=True).fillna(1.).to_numpy()
        return np.clip(np.ceil(count*ranks).astype(int)-1, 0, count-1)
    return m.board*15 + bins("amt",5)*3 + bins("atr",3)


def spaced(ids, horizon, start=0, end=None):
    ready=start
    for t in ids:
        if t<ready:continue
        if end is not None and t+horizon>=end:break
        yield int(t)
        ready=t+horizon
