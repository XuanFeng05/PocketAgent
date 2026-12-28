"""Independent one-bar-at-a-time audit of new alerts, paired clocks and the local book."""
from turns import *
from pairing import load_sets,combined,bounds,PERIODS,chain
from landmarks import Frame
from pack_book import ROW,SIZE
import base64,zlib


def streaming(q,sets):
    """Use a single forward state per stock, not candidate tables, episodes or run ends."""
    original=np.zeros(q.bars.shape,"i1")
    expected=np.zeros(q.bars.shape,"i1")
    for idx,side in enumerate([1,-1]):
        original.ravel()[sets["original"][idx]]=side
        for level,name in enumerate(["original","extra","balanced_only"],1):
            expected.ravel()[sets[name][idx]]=level*side
    assert not ((expected!=0)&((q.f["mask"]&ELIG)==0)).any()
    market=q.tape.cal.gate.to_numpy()
    total=0
    for s in range(q.S):
        quote=q.bars[s]
        live=(quote["flag"]&VALID)!=0
        f=q.f[s]
        cl=quote["cl"]
        low=np.where(live,cl,np.inf)
        high=np.where(live,cl,-np.inf)
        permit=(f["mask"]&ELIG)>0
        dist=f["d"];move=f["move"]
        observed=np.zeros(q.T,"i1")
        for era in ("old","full"):
            left,right=q.span(era)
            direction=0
            for t in np.flatnonzero(permit[left:right]).tolist():
                t+=left
                k=int(original[s,t])
                if k:
                    if direction!=k or t>=window_end:
                        window_end=t+20;extra=0
                    if direction!=k:best=float(cl[t])
                    direction=k
                    stage=1
                else:
                    if not direction or direction*dist[t]>=0:continue
                    now=float(cl[t]);stage=0
                    if t<window_end and extra<2:
                        if direction>0:
                            trigger=(t-last_short>=2 and previous-now>1e-10
                                     and now<np.min(low[max(0,t-20):t],initial=np.inf))
                        else:trigger=now-previous>1e-10 and move[t]>=np.float32(.03)
                        if trigger:stage=2;extra+=1
                    if stage==0 and t-last>=2 and t>=60:
                        if direction>0:
                            price=market[t] and now<=best*.97 and now<low[t-60:t].min()
                        else:
                            price=dist[t]>=np.float32(.20) and now>=best*1.03 and now>high[t-60:t].max()
                        if price:stage=3
                    if not stage:continue
                if stage<=2:previous=float(cl[t]);last_short=t
                best=min(best,cl[t]) if direction>0 else max(best,cl[t])
                last=t;observed[t]=direction*stage
        idx=np.flatnonzero(observed!=expected[s])
        assert not len(idx),(s,q.stocks.symbol[s],q.days[idx[:3]],observed[idx[:3]],expected[s,idx[:3]])
        total+=int((observed!=0).sum())
        if (s+1)%800==0:print("one-pass",s+1,total,flush=True)
    return expected,total


def verify_ledger(q,sets):
    p=pd.read_parquet(OUT/"pairs.parquet",filters=[("rule","==","balanced"),("kind","==","last")])
    links=0
    for period in ["full","old","test"]:
        x=chain(q,*combined(*(q.restrict(a,period) for a in sets["balanced"])),period,"last","balanced")
        if period!="test":
            y=p[p.period==period].reset_index(drop=True)
            pd.testing.assert_frame_equal(y,x.reset_index(drop=True))
        assert (x.signal==x.a1).all() and (x.reverse==x.b1).all()
        assert (x.entry==x.a1+1).all() and (x.exit==x.b1+1).all()
        connected=np.flatnonzero(x.s.to_numpy()[:-1]==x.s.to_numpy()[1:])
        a=x.iloc[connected];b=x.iloc[connected+1]
        for left,right in (("exit","entry"),("exit_price","entry_price"),("group_b","group_a"),("exit_ok","entry_ok")):
            np.testing.assert_array_equal(a[left],b[right])
        np.testing.assert_array_equal(a.side,-b.side)
        assert ((x.ok==(x.entry_ok&x.exit_ok&~x.isolated))&(x.net.notna()==x.ok)).all()
        links+=len(connected) if period!="test" else 0
        for side in (1,-1):
            v=x[x.ok&(x.side==side)]
            np.testing.assert_allclose(v.net,profit(side,v.exit_price/v.entry_price),rtol=0,atol=1.e-13)
            table=read("pair_summary")
            match=table[(table.period==period)&(table.side==side)&(table.kind=="last")&
                     (table.rule=="balanced")&(table.scope=="all")].iloc[0]
            assert match.n==len(v) and abs(match.ret-v.net.mean())<1.e-10
    return links


def verify_book(q,expected):
    lo,hi=q.span("full")
    counts=0;messages=0
    meta=read("book")
    for i in range(0,q.S,SIZE):
        js=(OUT/"book"/f"{i//SIZE}.js").read_text(encoding="ascii")
        prefix="window.receiveLocalBars("+str(i)+","
        assert js.startswith(prefix) and js.endswith(");")
        packed=json.loads(js[len(prefix):-2])
        for j,blob in enumerate(packed):
            s=i+j
            v=np.frombuffer(zlib.decompress(base64.b64decode(blob)),ROW)
            assert (np.diff(v["t"].astype(int))>0).all()
            assert np.all((v["t"]>=lo)&(v["t"]<hi))
            ix=v["t"];src=q.bars[s,ix]
            np.testing.assert_array_equal(v["flag"],src["flag"])
            np.testing.assert_array_equal(v["tier"],expected[s,ix])
            live=(v["flag"]&VALID)>0
            assert ((v["v"][live]>0)&np.isfinite(v["v"][live])).all()
            np.testing.assert_array_equal(v["o"][live],src["op"][live])
            np.testing.assert_array_equal(v["c"][live],src["cl"][live])
            assert np.sum(live)==meta.days[s]==int(((q.bars["flag"][s,lo:]&VALID)!=0).sum())
            counts+=int(live.sum())
            messages+=int((v["tier"]!=0).sum())
    assert messages==int((expected[:,lo:]!=0).sum())==int(meta.alerts.sum())
    return counts,messages


def verify_tables(q):
    timing=read("timing")
    assert (timing.raw<=timing.random_same+1.e-12).all()
    assert (timing.raw<=timing.hit+1.e-12).all()
    assert (timing.placed<=timing.added).all()
    for key in ("coverage","sensitivity","collapsed"):
        a=read(key)
        assert ((a.hits<=a.targets)&(a.hits<=a.touches)&(a.touches<=a.n)&(a.hits<=a.reachable)).all()
    a=read("directions")
    assert (a.n+a.missed+a.censored+a.unknown_exit==a.attempts).all()
    b=read("online")
    assert ((b[b.scope=="priced"].n+b[b.scope=="priced"].isolated)==b[b.scope=="priced"].legs).all()
    r=read("episodes")
    assert (r.rate<=r.chance+1.e-12).all()
    assert (r[r.rule.isin(["plus","balanced","watch"])].lost==0).all()
    for side in (1,-1):
        old=pd.read_parquet(PAIR/"legs.parquet",filters=[("rule","==","reverse"),("period","==","full"),
             ("mode","==","switch"),("side","==",side)])
        new=pd.read_parquet(OUT/"live_full_original_live.parquet",filters=[("side","==",side)])
        for field in ("entry","signal","stop","mark","s","net","status"):
            np.testing.assert_array_equal(old[field].to_numpy(),new[field].to_numpy())
        # Verify that the historical scores behind the watch lock agree with re-evaluation.
        d=read(SIDES[side]+"_watch_extended")
        for key,lock in obj("watch_lock")[SIDES[side]].items():
            if not lock:continue
            pick=d[(d.kind==lock["kind"])&(d.step==lock["step"])&(d.large==lock["large"])].iloc[0]
            v=read("waves")
            wave=v[(v.period=="early")&(v.side==side)&(v.rule==key)&(v.scope=="all")].iloc[0]
            assert abs(pick.hit-wave.any_hit)<1.e-12
    return True


def main():
    q=Study();sets=load_sets(True,True,True)
    links=verify_ledger(q,sets)
    print("ledger",links,flush=True)
    verify_tables(q);print("tables and original ledger verified",flush=True)
    expected,total=streaming(q,sets)
    n,m=verify_book(q,expected)
    stats=dict(stocks=q.S,total_messages=total,linked_transitions=links,book_rows=n,book_messages=m,
                first=q.days[q.span("full")[0]],last=q.days[-1])
    doc("audit",stats)
    print("verified",stats,flush=True)


if __name__=="__main__":main()
