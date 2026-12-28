"""Whole strings, same starts, and a stricter high/low between opposite runs."""
from turns import *
from pairing import load_sets,combined,bounds,PERIODS
from landmarks import Frame
from turn_coverage import no_hit


def synchronized(q,sets,period):
    """Keep direction strings with a known start; never start just because the period is cut."""
    frames={s:Frame(q,period,s) for s in (1,-1)}
    f=frames[1]
    x={}
    for rule in (r for r in ("original","plus","cap3","watch","balanced") if r in sets):
        # Preserve context before the left boundary and clip on the right without looking ahead.
        start=0 if period=="old" else q.span("full")[0]
        z,d=combined(*(a[(a%q.T>=start)&(a%q.T<f.right)] for a in sets[rule]))
        i,j=bounds(z,d,q.T)
        x[rule]=(z,d,i,j)
    z,d,i,j=x["plus"]
    for k,(r,m,u,v) in x.items():
        assert np.array_equal(z[i],r[u]) and np.array_equal(d[i],m[u])
    seen_before=np.r_[False,z[i[1:]]//q.T==z[i[:-1]]//q.T]
    seen_after=np.r_[z[i[1:]]//q.T==z[i[:-1]]//q.T,False]
    columns=dict(s=z[i]//q.T,start=z[i]%q.T,side=d[i],inner=seen_before&seen_after,
                 confirm=seen_after)
    for name,(r,m,u,v) in x.items():
        match=np.zeros(len(r),bool)
        for s,frame in frames.items():
            at=(m==s)&(r%q.T>=f.left)
            match[at]=frame.match(r[at])>=0
        columns.update({name+"_n":v-u+1,name+"_span":r[v]-r[u],
                   name+"_hit":np.logical_or.reduceat(match,u),name+"_first":match[u],
                   name+"_last":match[v],name+"_fill":(q.flat["flag"][r[v]+1]&np.where(m[v]==1,BUY,SELL))!=0,
                   name+"_lag":np.where(seen_after,np.roll(r[u],-1)-r[v],-1)})
    panel=pd.DataFrame(columns)
    panel=panel[(panel.start>=f.left)].copy()
    assert (panel.plus_n>=panel.original_n).all()
    assert (panel.plus_hit>=panel.original_hit).all()
    assert (panel.plus_first==panel.original_first).all()
    # Alternative evaluation: entire interval between neighboring opposite signals.
    # Hold both boundaries fixed at the last original of each neighboring group.
    data=[];orig,_,u,v=x["original"]
    for gi in panel.index[panel.inner]:
        a=orig[v[gi-1]]+1;b=orig[v[gi+1]]+1
        assert a//q.T==b//q.T
        if a%q.T<=f.left:continue
        side=d[i[gi]]
        flag=BUY if side==1 else SELL
        prices=q.flat["op"][a+1:b]
        flags=q.flat["flag"][a+1:b]
        if len(flags)==0 or ((flags&BLOCK)!=0).any():continue
        possible=(flags&flag)!=0
        if not possible.any():continue
        idx=np.argmin(np.where(possible,side*prices,np.inf))
        best=a+1+idx;ref=prices[idx]
        # Record closeness by price alone and with the same three-session tolerance.
        row=dict(gi=gi,s=int(a//q.T),start=int(z[i[gi]]%q.T),side=int(side),left=a%q.T,right=b%q.T,
                 best=best%q.T,best_px=ref,length=b-a-1)
        for key,(r,_,u0,v0) in x.items():
            moments=r[u0[gi]:v0[gi]+1]+1
            assert moments.min()>a and moments.max()<b
            gap=side*(q.flat["op"][moments]/ref-1.)
            ok=(q.flat["flag"][moments]&flag)!=0
            assert (gap[ok]>=-1.e-8).all()
            price=ok&(gap<=.03+1.e-9)
            close=price&(abs(moments-best)<=3)
            row.update({key+"_any":close.any(),key+"_last":close[-1],key+"_price":price.any(),
                         key+"_end_price":price[-1],key+"_n":len(moments),
                         key+"_gap":gap[ok].min() if ok.any() else np.nan,
                         key+"_last_gap":gap[-1] if ok[-1] else np.nan})
        data.append(row)
    return panel.reset_index(drop=True),pd.DataFrame(data)


def summarize(a,b,period):
    output=[];waves=[]
    methods=[k for k in ("original","plus","cap3","watch","balanced") if k+"_n" in a]
    for s in (1,-1):
        subset=a[a.side==s]
        m={"all":subset,"base_repeat":subset[subset.original_n>1],"repeat":subset[subset.plus_n>1],
             "repeat_short":subset[(subset.plus_n>1)&(subset.plus_span<=20)],
             "repeat_closed":subset[(subset.plus_n>1)&subset.confirm],
             "inner":subset[subset.inner],"confirmed":subset[subset.confirm],
             "exact_two":subset[subset.plus_n==2],"triple":subset[subset.plus_n==3],
             "four_plus":subset[subset.plus_n>=4]}
        if "balanced_n" in subset:
            m["enhanced_repeat"]=subset[subset.balanced_n>1]
            m["enhanced_confirmed"]=subset[(subset.balanced_n>1)&subset.confirm]
            m["enhanced_two"]=subset[subset.balanced_n==2]
            m["enhanced_short"]=subset[(subset.balanced_n>1)&(subset.balanced_span<=20)]
        for name,x in m.items():
            if x.empty:continue
            for k in methods:
                hits=x[k+"_hit"];last=x[k+"_last"];first=x[k+"_first"]
                old=x.original_hit
                common=(x.original_fill&x.plus_fill)
                output.append(dict(side=s,scope=name,period=period,rule=k,n=len(x),alerts=x[k+"_n"].sum(),
                   hits=hits.sum(),hit_rate=hits.mean(),last=last.mean(),first=first.mean(),
                   new=int((hits&~old).sum()),lost=int((old&~hits).sum()),
                   net_gain=hits.mean()-old.mean(),better=int((last&~x.original_last).sum()),
                   worse=int((~last&x.original_last).sum()),late=int((hits&~last).sum()),
                   lag=x.loc[x.confirm,k+"_lag"].median(),span=x[k+"_span"].median(),
                   fills=int(x[k+"_fill"].sum()),same=int(common.sum()),
                   median_count=x[k+"_n"].median(),max_count=x[k+"_n"].max()))
        subset=b[b.side==s]
        cases=[("all",subset),("repeat",subset[subset.plus_n>1]),
                       ("moderate",subset[(subset.plus_n>1)&(subset.length<=250)])]
        if "balanced_n" in subset:cases.append(("enhanced_repeat",subset[subset.balanced_n>1]))
        for name,x in cases:
            if x.empty:continue
            for k in methods:
                waves.append(dict(side=s,scope=name,rule=k,period=period,n=len(x),length=x.length.median(),
                     any_hit=x[k+"_any"].mean(),last=x[k+"_last"].mean(),
                     price_only=x[k+"_price"].mean(),last_price=x[k+"_end_price"].mean(),
                     best_gap=x[k+"_gap"].median(),last_gap=x[k+"_last_gap"].median()))
    return output,waves


def main():
    q=Study();sets=load_sets(True,longer="--seed" not in sys.argv)
    report=[];turns=[];raw=[];whole=[]
    for period in PERIODS:
        a,b=synchronized(q,sets,period)
        u,v=summarize(a,b,period)
        report.extend(u);turns.extend(v)
        raw.append(a.assign(period=period));whole.append(b.assign(period=period))
        print(period,len(a),len(b),flush=True)
    d=pd.DataFrame(report);g=pd.DataFrame(turns)
    save(d,"matched");save(g,"waves")
    pd.concat(raw,ignore_index=True).to_parquet(OUT/"same_runs.parquet",index=False)
    pd.concat(whole,ignore_index=True).to_parquet(OUT/"same_waves.parquet",index=False)
    print(d.query("period=='test' and scope=='repeat'").round(4).to_string(index=False))
    print(g.query("period=='test' and scope=='repeat'").round(4).to_string(index=False))


if __name__=="__main__":main()
