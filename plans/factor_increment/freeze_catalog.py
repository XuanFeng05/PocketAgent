"""Merge the menus and log identity/complement within each direction. No outcomes read."""
from library_states import *
from efi_stats import safe


def alias(flags):
    seen={};result=[]
    for i,row in enumerate(flags):
        key=row.tobytes()
        reverse=np.where(row<0,-1,1-row).astype("i1").tobytes()
        if key in seen:result.append((seen[key],1))
        elif reverse in seen:result.append((seen[reverse],-1))
        else:
            result.append((i,1));seen[key]=i
    return result


def build():
    q,x=inputs()
    lib=Library(x)
    historical(lib,q,x,OUT/"corrected.npz")
    for name in ["dashboard","slow_frames","context","extended"]:
        d=read(name);v=np.load(OUT/(name+".npy"),mmap_mode="r")
        for row,mask in zip(d.itertuples(),v):
            lib.add(row.key,row.family,row.label,mask==1,mask>=0,src=row.source,market=row.market)
    lib.export("catalog")
    m,v=features();details=[]
    for side in SIDES:
        use=(x.d==side)
        norm=alias(v[:,use])
        for j,(parent,sign) in enumerate(norm):
            y=v[j,use]
            details.append(dict(side=side,key=m.key.iat[j],id=j,canonical=parent,polarity=sign,
                usable=int((y>=0).sum()),present=int((y>0).sum()),absent=int((y==0).sum()),
                signature=hashlib.sha256(y.tobytes()).hexdigest()[:16]))
    table=pd.DataFrame(details);save(table,"identities")
    print(table.assign(variable=(table.present>0)&(table.absent>0),
               unique=table.id==table.canonical).groupby("side")[["variable","unique"]].sum())
    print(m.groupby("source").size())
    print("states",len(m),x.n)
    doc("input_hashes",dict(baseline=hashlib.sha256(x.z.tobytes()+x.d.tobytes()).hexdigest(),
           catalog=hashlib.sha256(v.tobytes()).hexdigest(),stocks=q.S,n=x.n,features=len(m)))


if __name__=="__main__":build()
