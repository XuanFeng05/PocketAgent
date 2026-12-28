"""Base clocks, input, output and factor contracts. Every indicator is available at close."""
from pathlib import Path
import os,sys,hashlib,time,json,math
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key]="1"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"efi_patterns"))
from force_lab import (np,pd,Study,events,lab,Calendar,prices,chunks,raw_map,avg,points,
      VALID,BLOCK,JUMP,BUY,SELL,BUY_C,SELL_C,ELIG)
from force_lab import OUT as EXT
from force_bench import bench
from efi_data import OUT as EFI,TURNS,UP,DOWN,BAND,OUTSIDE,SELL_BAND,SELL_EXT,FLAT
from efi_stats import hac,holm,blocks,safe
from pairing import load_sets,combined,bounds
from turns import SOURCE,BEAR,PAIR,data,profit
from landmarks import Frame
from prompts import throttle
from core import LABELS
from direction import forward,isolated
from reviewed_actions import EVENTS as ACTIONS
OUT=EXT.parent/"factor_increment_20261127"
SIDES=[1,-1];HORIZONS=[5,10,20,60]
SPANS=["early","test","middle","late","full","old"]
TITLES=dict(early="2011—2018",test="2019 年起",middle="2019—2021",late="2022 年起",full="2011 年起",old="1997—2010")
SOURCES={0:"原始信号",1:"短期补报",2:"有条件延长"}


def save(df,name):
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def read(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig",low_memory=False)


def doc(name,val):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(name+".json")).write_text(json.dumps(val,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


def obj(name):return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def era(x,q,period,h=0):
    lo,hi=q.span(period)
    return (x.t>=lo)&(x.t<hi-h)


class Alerts:
    def __init__(self,q,sets=None):
        self.q=q
        if sets is None:sets=load_sets(True,True,True)
        z,d=combined(*sets["balanced"])
        self.z=z;self.d=d;self.s=z//q.T;self.t=z%q.T;self.n=len(z)
        self.names=q.stocks.symbol.to_numpy()[self.s]
        self.tier=np.full(len(z),-1,dtype="i1")
        for j,k in enumerate(["original","extra","balanced_only"]):
            loc=np.searchsorted(z,np.concatenate(sets[k]))
            assert (self.tier[loc]<0).all()
            self.tier[loc]=j
        assert (self.tier>=0).all()
        self.cuts=np.searchsorted(z,np.arange(q.S+1)*q.T)
        self.group=np.empty(len(z),dtype="i4")
        self.rank=np.empty(len(z),dtype="i4")
        self.gap=np.zeros(len(z),"i4")
        self.new=np.zeros(len(z),bool)
        self.step=np.zeros(len(z),"f8")
        offset=0
        for period in ("old","full"):
            inside=era(self,q,period)
            dates=z[inside];side=d[inside]
            i,j=bounds(dates,side,q.T)
            self.group[inside]=np.repeat(np.arange(len(i))+offset,j-i+1)
            rank=np.arange(len(dates))-np.repeat(i,j-i+1)+1
            self.rank[inside]=rank
            self.gap[inside]=np.where(rank==1,0,np.diff(dates,prepend=0))
            close=q.flat["cl"][dates]
            signed=side*close
            prior=pd.Series(signed).groupby(self.group[inside],sort=False).cummin().shift().to_numpy()
            self.new[inside]=(rank==1)|(signed<prior-1e-9)
            self.step[inside]=np.where(rank==1,0,-side*(close/np.roll(close,1)-1))
            offset+=len(i)
        assert len(np.unique(self.group))==offset
    def subset(self,side,period):
        return np.flatnonzero(era(self,self.q,period)&(self.d==side))
    def tab(self):
        return pd.DataFrame(dict(z=self.z,s=self.s,t=self.t,side=self.d,tier=self.tier,group=self.group,
                            rank=self.rank,gap=self.gap,record=self.new,step=self.step))


class Library:
    """One flag per condition. -1 missing, 0 not met, 1 met."""
    def __init__(self,alerts):
        self.x=alerts;self.records=[];self.codes=[]
    def add(self,key,family,name,flag,known=None,src="technical",market=False):
        flag=np.asarray(flag,dtype=bool)
        if flag.shape!=(self.x.n,):raise ValueError((key,flag.shape))
        code=flag.astype("i1")
        if known is not None:code[~np.asarray(known,dtype=bool)]=-1
        self.codes.append(code);self.records.append(dict(key=key,family=family,label=name,source=src,market=market))
    def export(self,stem):
        labels=pd.DataFrame(self.records)
        assert labels.key.is_unique
        ans=np.array(self.codes,dtype="i1")
        labels["known"]=(ans>=0).sum(axis=1);labels["yes"]=(ans>0).sum(axis=1)
        save(labels,stem);np.save(OUT/(stem+".npy"),ans)


def inputs():
    q=Study();x=Alerts(q)
    return q,x


def features():
    return read("catalog"),np.load(OUT/"catalog.npy",mmap_mode="r")


def validation_table(q,x):
    barriers=isolated(q)
    entries=np.minimum(x.z+1,len(q.flat)-1)
    a=x.tab()
    a["price_ok"]=(x.t<q.T-1)&((q.flat["flag"][entries]&np.where(x.d==1,BUY,SELL))!=0)
    for h in HORIZONS:
        raw=np.full(x.n,np.nan);net=raw.copy();locked=np.zeros(x.n,bool)
        for side in SIDES:
            z=x.z[x.d==side]
            d,_=forward(q,barriers,z,side,h)
            loc=np.searchsorted(x.z,d.z)
            raw[loc]=d.gross;net[loc]=d.net;locked[loc]=d.limit
        a["move"+str(h)]=raw;a["net"+str(h)]=net;a["locked"+str(h)]=locked
    return a


def base():
    q,x=inputs()
    d=validation_table(q,x);d.to_parquet(OUT/"alerts.parquet",index=False)
    recorded=pd.read_csv(TURNS/"directions.csv",encoding="utf-8-sig").query("rule=='balanced'")
    rows=[]
    for period in SPANS:
        lo,hi=q.span(period)
        for side in SIDES:
            mask=era(x,q,period)&(x.d==side)
            for h in HORIZONS:
                ripe=mask&(x.t<hi-h);hit=ripe&d.price_ok.to_numpy()
                r=d["net"+str(h)].to_numpy()
                valid=hit&np.isfinite(r);raw=d["move"+str(h)].to_numpy()
                original=recorded[(recorded.period==period)&(recorded.side==side)&(recorded.horizon==h)].iloc[0]
                assert int(valid.sum())==original.n
                assert abs(np.mean(r[valid])-original.net)<1.e-12
                rows.append(dict(period=period,side=side,horizon=h,attempts=int(mask.sum()),n=int(valid.sum()),
                     names=np.unique(x.s[valid]).size,dates=np.unique(x.t[valid]).size,net=r[valid].mean(),
                     price=raw[valid].mean(),win=(r[valid]>1e-12).mean(),blocked=(ripe&~hit).sum(),
                     censored=(mask&~ripe).sum(),unmarked=(hit&~valid).sum(),locked=d["locked"+str(h)][valid].sum()))
    save(pd.DataFrame(rows),"baseline")
    print(len(d),"alerts, aligned with all",len(rows),"reference comparisons",flush=True)


if __name__=="__main__":base()
