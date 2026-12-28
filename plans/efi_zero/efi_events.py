"""Build compact event clock on the frozen signal universe. Horizon counts include entry day."""
from efi_data import *

REC=np.dtype(DT.descr+[("s","<i2"),("t","<i2"),("entry","<u2"),("marks","<u2"),
                      ("ret","<f8",(4,))])
def events():
    return np.load(OUT/"events.npy",mmap_mode="r")


def pack(q,st,sl):
    v=st[sl]
    status=q.bars["flag"][sl]
    row,t=np.where((v["flags"]&MASK)>0)
    sv=row+sl.start
    a=np.zeros(len(t),REC)
    a["s"]=sv;a["t"]=t
    for key in DT.names:a[key]=v[key][row,t]
    a["entry"]=np.where(t+1<q.T,status[row,np.minimum(t+1,q.T-1)],0)
    a["ret"][:]=np.nan
    barrier=np.cumsum((status&BLOCK)!=0,axis=1,dtype="i2")
    jump=np.cumsum((status&JUMP)!=0,axis=1,dtype="i2")
    for j,h in enumerate(H):
        end=t+h
        valid=end<q.T
        last=np.minimum(q.T-1,end)
        quotes=status[row,last]
        valid&=((a["entry"]&VALID)!=0)&((quotes&VALID)!=0)
        valid&=barrier[row,last]==barrier[row,t]
        ok=np.flatnonzero(valid)
        a["ret"][ok,j]=q.bars["cl"][sv[ok],end[ok]]/q.bars["op"][sv[ok],t[ok]+1]-1.
        a["marks"][(quotes&SELL_C)>0]|=1<<j
        a["marks"][(quotes&BUY_C)>0]|=1<<(j+4)
        a["marks"][jump[row,last]>jump[row,t]]|=1<<(j+8)
    return a


def build():
    q=Study();st=state()
    n=int(read("inputs").active.sum())
    output=np.lib.format.open_memmap(OUT/"events.npy",dtype=REC,mode="w+",shape=(n,))
    start=0
    for s in range(0,q.S,96):
        a=pack(q,st,slice(s,min(q.S,s+96)))
        output[start:start+len(a)]=a
        start+=len(a)
    assert n==start
    output.flush()
    print("stored",start,output.nbytes,flush=True)


def direction(y,side):
    # Price change first. A decline gives a positive directional result on the sell side.
    gross=y*side
    net=(1+y)*.999/1.001-1. if side==1 else .999-(1+y)*1.001
    return gross,net


def clock(a,side,j,end):
    return ((a["entry"]&(BUY if side==1 else SELL))!=0)&np.isfinite(a["ret"][:,j])&(a["t"]+H[j]<end)


def level(a,side):
    f=a["flags"]
    trend=(f&(UP if side==1 else DOWN))!=0
    band=(f&(BAND if side==1 else SELL_BAND))!=0
    extension=(f&(OUTSIDE if side==1 else SELL_EXT))!=0
    assert not (band&extension).any()
    return np.where(trend,np.where(band,2,np.where(extension,3,1)),0)


if __name__=="__main__":build()
