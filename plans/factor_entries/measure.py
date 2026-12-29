"""Exact matched random expectations. Each column is a single state."""
from factors import inputs, OUT, np, pd
from events import COST, HORIZONS, executable, window_counts

COLS="n wins ret day_wins day_ret sy_wins sy_ret peer_wins peer_ret gross_wins day_gross_wins grossloss tail winsor d_winsor peer_n missing clean_n clean_ret clean_base".split()
SPACED="sn sw sr sdw sdr".split()
ALL=COLS+SPACED
def div(x,n):
    return np.divide(x,n,out=np.zeros_like(x,dtype=float),where=n>0)


def peer_ids(names,raw):
    """Three boards and 5 x 3 ranked liquidity/ATR strata from signal day information."""
    boards=np.array([2 if s.startswith(("688","689")) else int(s.startswith("3")) for s in names])
    def rankbin(vals,k):
        v=vals.copy()
        v[raw[:,:,5]<=0]=np.nan
        ranks=pd.DataFrame(v).rank(axis=0,pct=True,method="average").fillna(1.).to_numpy()
        return np.maximum(np.ceil(ranks*k).astype(np.int16)-1,0)
    vol=div(raw[:,:,3],raw[:,:,1])
    return boards[:,None]*15+rankbin(raw[:,:,4],5)*3+rankbin(vol,3)


def year_inputs(names,dates,bars,left,right,cap,h):
    stop=min(right,cap-h)
    n=stop-left
    if n<=0:return None
    r=bars[:,left:stop+h]
    feasible=(r[:,:n,5]>0)&executable(r,dates[left:stop+h],names,n)
    valid=(r[:,h:,1]>0)&(window_counts(r[:,:,5]<0,h,n)==0)
    ok=feasible&valid
    with np.errstate(invalid="ignore",divide="ignore"):
        net=(r[:,h:,1]/r[:,h:,2])/(r[:,1:n+1,0]/r[:,1:n+1,2])*COST-1
    net[~ok]=0
    assert np.isfinite(net).all() and net.min()>-1
    clean=ok & (window_counts(r[:,:,1]<=0,h,n)==0)
    k=ok.sum(1)
    sy_w=div((net>0).sum(1),k)
    sy_r=div(net.sum(1),k)
    return feasible.T.copy(),ok.T.copy(),net.T.copy(),clean.T.copy(),sy_w,sy_r


def one_day(pre,ok,net,clean,sy_w,sy_r,peer):
    win=net>0
    k=max(1,ok.sum())
    day_r=net.sum()/k
    day_w=win.sum()/k
    bins=np.bincount(peer,weights=ok,minlength=45)
    def match(x):
        return div(np.bincount(peer,weights=x,minlength=45),bins)[peer]
    gross=(net>COST-1)&ok
    clipped=np.clip(net,-.20,.20)
    vals=np.stack([ok,win,net,ok*day_w,ok*day_r,sy_w*ok,sy_r*ok,match(win)*ok,
        match(net)*ok,gross,ok*(gross.sum()/k),net<-.05,net>.10,clipped,ok*(clipped.sum()/k),
        bins[peer]*ok,pre&~ok,clean,net*clean,clean*((net*clean).sum()/max(1,clean.sum()))],axis=1)
    return vals


def compute(period,first,cap,names,dates,bars,flags,nstates):
    totals=np.zeros((cap-first,len(HORIZONS),nstates,len(ALL)),dtype="f8")
    for hi,h in enumerate(HORIZONS):
        earliest=np.full((len(names),nstates),first,dtype="i2")
        for year in range(dates[first].year,dates[cap-1].year+1):
            left=max(first,dates.searchsorted(str(year)+"-01-01"))
            right=min(cap,dates.searchsorted(str(year+1)+"-01-01"))
            chunk=year_inputs(names,dates,bars,left,right,cap,h)
            if chunk is None:continue
            pre,ok,net,clean,sy_w,sy_r=chunk
            peers=peer_ids(names,bars[:,left:left+len(net)])
            packed=flags[:,left:left+len(net)].transpose(1,0,2).copy()
            for j in range(len(net)):
                t=left+j
                z=np.unpackbits(packed[j],axis=1,count=nstates,bitorder="little")
                eligible=(earliest<=t)&pre[j,:,None]&z.view(bool)
                np.copyto(earliest,np.int16(t+h),where=eligible)
                vals=one_day(pre[j],ok[j],net[j],clean[j],sy_w,sy_r,peers[:,j])
                row=totals[t-first,hi]
                row[:,:len(COLS)]=z.T.astype(float)@vals
                row[:,len(COLS):]=eligible.T.astype(float)@vals[:,:5]
            del chunk
        print(period,h,flush=True)
    np.save(OUT/(period+".npy"),totals)


def main():
    names,dates,bars=inputs()
    flags=np.load(OUT/"states.npy",mmap_mode="r")
    n=len(pd.read_csv(OUT/"labels.csv"))
    assert flags.shape[:2]==bars.shape[:2]
    compute("full",0,len(dates),names,dates,bars,flags,n)
    compute("recent",dates.searchsorted("2022-11-28"),len(dates),names,dates,bars,flags,n)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
