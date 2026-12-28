"""Measure failed breakdowns against the same definition without recovery, then decompose force."""
from probe_data import *
from force_clusters import daily
from force_match import grids,att

PRIMARY=["reclaim","ef2","dp2","ef13","dp13","disagree"]


def splits(df):
    back=df.reclaim.to_numpy()
    groups={"reclaim":(back,~back)}
    for name in FIELDS:
        a=df[name].to_numpy()
        groups[name]=(back&(a==1),back&(a==0))
    a=df.ef2.to_numpy();b=df.dp2.to_numpy()
    valid=back&(a>=0)&(b>=0)
    groups["disagree"]=(valid&(a>b),valid&(a<b))
    groups["agree_base"]=(valid&(a==1)&(b==1),valid&(a==0)&(b==0))
    groups["ef2_if_price"]=(valid&(b==1)&(a==1),valid&(b==1)&(a==0))
    groups["ef2_no_price"]=(valid&(b==0)&(a==1),valid&(b==0)&(a==0))
    groups["price_if_ef2"]=(valid&(a==1)&(b==1),valid&(a==1)&(b==0))
    groups["price_no_ef2"]=(valid&(a==0)&(b==1),valid&(a==0)&(b==0))
    return groups


def measure(q,ev,ft,bm,df):
    rows=[];annual=[];extra=[]
    for (w,side),g in df.groupby(["window","side"]):
        loc=g.index0.to_numpy()
        raw=ev[loc]
        assert np.array_equal(raw["t"],g.t.to_numpy()) and np.array_equal(raw["s"],g.s.to_numpy())
        block=splits(g)
        if w==20:
            x=ft[loc]
            marker=g.reclaim.to_numpy()&(g.ef2.to_numpy()>=0)
            field=x["reclaim_low" if side>0 else "reclaim_high"]
            np.testing.assert_array_equal(marker,field>0)
            np.testing.assert_array_equal(g.ef2.to_numpy()[marker],field[marker]-1)
        for period in ["test","early","late","middle","old"]:
            lo,hi=q.span(period)
            for h in [20,60]:
                j=H.index(h);n=hi-lo-h
                ok=(raw["t"]>=lo)&clock(raw,side,j,hi)
                t=raw["t"].astype("i4")-lo
                values=side*raw["ret"][:,j]
                for key,(left,right) in block.items():
                    ll=left&ok;rr=right&ok
                    if not ll.any() or not rr.any():continue
                    meta=dict(period=period,window=w,side=side,horizon=h,key=key)
                    a=daily(t[ll],values[ll],n);b=daily(t[rr],values[rr],n)
                    for metric,col in [("ret",1),("win",4)]:
                        e,spread=contrast(a,b,col,h,(period=="test" and w==20 and col==1 and key in PRIMARY))
                        rows.append(dict(**meta,metric=metric,**e))
                        if period=="test" and w==20 and metric=="ret" and key in PRIMARY:
                            yr=q.years[lo:hi-h]
                            for y in np.unique(yr):
                                keep=(yr==y)&np.isfinite(spread)
                                if keep.any():annual.append(dict(**meta,year=y,days=int(keep.sum()),diff=spread[keep].mean()))
                    if period=="test" and w==20 and key in PRIMARY:
                        live=ll|rr;id_=loc[live];v=raw[live];take=left[live]
                        grid=grids(q,v,ft[id_],bm[id_])
                        grid["motion"]=[(g.dp2.to_numpy()[live]+1,3)]
                        grid["efi"]=[(g.ef2.to_numpy()[live]+1,3)]
                        for method in ["move","move_vol","path"]+(["motion"] if key=="ef2" else ["efi"] if key=="dp2" else []):
                            u,l=att(t[live],values[live],n,take,grid[method])
                            e,_=contrast(u,l,1,h)
                            extra.append(dict(**meta,method=method,coverage=u[:,0].sum()/take.sum(),**e))
        print(w,side,len(rows),flush=True)
    d=pd.DataFrame(rows)
    sel=(d.period=="test")&(d.window==20)&(d.metric=="ret")&d.key.isin(PRIMARY)
    assert int(sel.sum())==24
    d.loc[sel,"holm"]=holm(d.loc[sel,"p"].fillna(1.))
    save(d,"probe_all");save(d[sel],"probe24")
    save(pd.DataFrame(extra),"probe_controls");save(pd.DataFrame(annual),"probe_years")
    # Exact agreement with the first run, including the right edge and the following open.
    prior=read("contrasts").query("period=='test' and key=='reclaim' and metric=='ret'")
    item=d[sel&(d.key=="ef2")]
    for r in item.itertuples():
        target=prior[(prior.side==r.side)&(prior.horizon==r.horizon)].iloc[0]
        np.testing.assert_allclose(target["diff"],r.diff,atol=1e-12)
    print(d[sel]["side key horizon days left_n right_n diff lo hi holm".split()].round(5).to_string(index=False))


if __name__=="__main__":measure(Study(),events(),lab(),bench(),pd.read_parquet(OUT/"probes.parquet"))
