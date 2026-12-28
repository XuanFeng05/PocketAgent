"""Post-discovery controls for the failed-breakout comparison at the common 20-session scale."""
from volume_controls import wls,dummy
from force_bench import *
from force_clusters import daily
from probe_stats import splits


def bins(x,cuts):return dummy(np.searchsorted(cuts,x))


def panel(q,a,ft,b,frame,period,side,h):
    lo,hi=q.span(period);n=hi-lo-h
    loc=frame.index0.to_numpy()
    mask=(frame.side.to_numpy()==side)&(a["t"][loc]>=lo)&clock(a[loc],side,H.index(h),hi)
    z=frame[mask];k=loc[mask];x=a[k];u=b[k];f=ft[k]
    t=x["t"].astype(int)-lo;stock=q.stocks.board.to_numpy()[x["s"]]
    raw=x["ret"][:,H.index(h)]*side
    outcomes=[raw,(raw>1.e-12).astype(float),np.clip(raw,-.30,.30)]
    controls={
        "move":bins(x["move"]*side,[-.08,-.05,-.03,-.02,-.01,-.0025,.0025,.01,.02,.03,.05,.08]),
        "volume":bins(u["vol"],[.4,.6,.8,1.,1.25,1.5,2,3,5]),
        "path":dummy(stock)+bins(u["prev_atr"],[.015,.02,.025,.03,.04,.06,.08])+
               bins(u["mom"]*side,[-.15,-.1,-.05,-.02,0,.02,.05,.1,.15])+
               bins(u["prev_bias"]*side,[-.15,-.1,-.05,-.02,0,.02,.05,.1,.15]),
        "test":bins(z.breach,[.005,.01,.02,.03,.05,.1])+bins(z.distance,[.0025,.005,.01,.02,.03,.05,.1])+
               bins(z.rally,[.075,.10,.15,.25])+bins(z.t-z.p,[7,10,15])}
    rows=[];sub=[]
    for indicator,other in [("ef13","dp13"),("ef2","dp2"),("dp13","ef13"),("dp2","ef2")]:
        base=z.reclaim.to_numpy()&(z[indicator].to_numpy()>=0)
        d=(z[indicator].to_numpy()[base]>0)
        pre=controls["move"];full=pre+controls["volume"]+controls["path"]+controls["test"]
        mark=dummy(z[other].to_numpy())
        meta=dict(period=period,side=side,horizon=h,key=indicator)
        for name,design in [("day",[]),("close_change",pre),("prior",controls["path"]),
                   ("price_volume",pre+controls["volume"]+controls["path"]),
                   ("full",full),("full_twin",full+mark)]:
            estimates=wls(t[base],d,n,[np.asarray(v)[base] for v in design],[y[base] for y in outcomes],max(20,2*h))
            for col,e in zip(["ret","win","trim"],estimates):
                rows.append(dict(**meta,model=name,metric=col,**e))
        for title,sample in {"all":base,"common":base&(z[other].to_numpy()>=0),
                 "confirm":base&(z[other].to_numpy()==1),"not_confirm":base&(z[other].to_numpy()==0),
                 "no_flat":base&(abs(x["move"])>1e-7),
                 "clean":base&(np.abs(x["move"])<.095)&((x["entry"]&(BUY|SELL))==(BUY|SELL))&
                 ((x["marks"]&(1<<(H.index(h)+8)))==0),
                 "cool":base&(u["vol"]<2),"hot":base&(u["vol"]>=2)}.items():
            i=sample&(z[indicator].to_numpy()==1);j=sample&(z[indicator].to_numpy()==0)
            yes=daily(t[i],raw[i],n);no=daily(t[j],raw[j],n)
            if not i.any() or not j.any():continue
            for label,pos in [("ret",1),("win",4)]:
                e,_=contrast(yes,no,pos,h)
                sub.append(dict(**meta,sub=title,metric=label,**e))
    return rows,sub


def main():
    q=Study();a=events();ft=lab();b=bench()
    frame=pd.read_parquet(OUT/"probes.parquet",filters=[("window","==",20)])
    rows=[];results=[]
    for p in ["test","early","late","old"]:
        for side in SIDES:
            for h in [20,60]:
                r,d=panel(q,a,ft,b,frame,p,side,h)
                rows+=r;results+=d
        print(p,len(rows),flush=True)
    table=pd.DataFrame(rows)
    save(table,"probe_adjusted");save(pd.DataFrame(results),"probe_split")
    target=read("probe24")
    left=table.query("period=='test' and model=='day' and metric=='ret'")
    right=left.merge(target,on=["key","side","horizon"],suffixes=("_check","_base"))
    assert len(right)==16
    np.testing.assert_allclose(right.diff_check,right.diff_base,rtol=0,atol=1.e-11)
    print(table.query("side==1 and period=='test' and metric=='ret' and ((key=='ef13' and horizon==20) or (key=='ef2' and horizon==60))")[
        "key horizon model days diff lo hi".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
