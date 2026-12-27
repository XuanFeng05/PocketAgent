"""Measure observed close risk and timing effects after re-entries change."""
from frozen import np,pd,Tape,OUT,VALID,profit,save
from playthrough import CAT
from pair_study import measures


def drawdowns(tape,a):
    # Settlement at the open does not permit the later close or day's extreme to enter.
    m=a.copy()
    cols=[]
    for start in range(0,len(a),5000):
        d=a.iloc[start:start+5000]
        entry=d.entry.to_numpy(int)
        end=d.stop.to_numpy(int)-(d["style"]=="open").to_numpy(int)-(d["style"]=="mark").to_numpy(int)
        n=end-entry+1
        assert n.min()>=1
        age=np.arange(n.max())
        days=entry[:,None]+age
        active=age<n[:,None]
        s=d.s.to_numpy(int)
        b=tape.bars[s[:,None],days.clip(0,len(tape.days)-1)]
        rel=b["cl"]/tape.bars["op"][s,entry][:,None]
        cells=profit(d.side.iat[0],rel)
        cells[~active|((b["flag"]&VALID)==0)]=np.nan
        y=np.column_stack([np.zeros(len(d)),cells,d.net.to_numpy()])
        peak=np.maximum.accumulate(1.+np.nan_to_num(y,nan=0.),axis=1)
        dd=np.nanmax(1.-(1.+y)/peak,axis=1)
        cols.append(np.stack([dd,np.nanmin(y,axis=1),np.nanmax(y,axis=1)],axis=1))
    m[["dd","mae","mfe"]]=np.vstack(cols)
    return m


def measures2(g):
    v=g.net
    win=v>1e-12
    return dict(n=len(g),net=v.mean(),win=win.mean(),median=v.median(),mae20=(g.mae<=-.2).mean(),
        hard=int((g.mae<=-1).sum()),loss20=(v<=-.20).mean(),wiped=int((v<=-1).sum()),worst=v.min(),
        med_dd=g.dd.median(),mean_dd=g.dd.mean(),tail=v.nsmallest(int(np.ceil(.05*len(g)))).mean(),
        days=g.days.mean(),bp_day=v.sum()/g.days.sum()*1.e4,dates=g.signal.nunique(),stocks=g.s.nunique(),
        peak_to_loss=((g.mfe>=.10)&(g.net<0)).mean(),marked=g.status.isin(["marked","stale"]).sum())


def main():
    tape=Tape()
    df=pd.read_parquet(OUT/"replay.parquet")
    era=[];yr=[];timing=[];use=[]
    for (period,k),g in df[df.net.notna()].groupby(["period","key"]):
        x=drawdowns(tape,g)
        side=CAT[k].side
        x["year"]=tape.days[x.signal].astype("datetime64[Y]").astype(int)+1970
        x["clean"]=tape.symbols.metadata.to_numpy()[x.s]&(x.jump==0)&(x.status!="stale")
        for scope,v in [("marked",x),("closed",x[x.status=="closed"]),("clean",x[x.clean])]:
            era.append(dict(period=period,key=k,side=side,view=scope,**measures2(v)))
        if period!="full":continue
        for y,part in x.groupby("year"):
            yr.append(dict(year=y,key=k,side=side,**measures2(part)))
        for (ext,reason),trades in x.groupby(["extend","reason"]):
            timing.append(dict(key=k,extended=ext,reason=reason,**measures2(trades)))
        use.append(x)
    panel=pd.DataFrame(era)
    save(panel,"live_risk")
    save(pd.DataFrame(yr),"live_years")
    save(pd.DataFrame(timing),"live_reasons")
    detail=pd.concat(use,ignore_index=True)
    detail.to_parquet(OUT/"risk_details.parquet",index=False)
    print(panel.query("period=='full' and view=='marked' and key in ['L20','L30','r30_50','recover0_60','until_26','S60','sprofit20','net20_40','net15_60']")[
        "key n win net days loss20 mae20 hard wiped med_dd tail bp_day".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
