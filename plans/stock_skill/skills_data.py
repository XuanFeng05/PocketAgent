"""Read-only clock and market-neutral feature definitions. No labels in this module."""
import os,sys,json,time,math
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"market_attribution"))
from timing_data import (np,pd,Study,inputs,ELIG,VALID,BUY,SELL,BUY_C,SELL_C,SHORT_OK,
        BLOCK,JUMP,STRICT_BUY,STRICT_SELL,HORIZONS,SIDES,TURNS,INC,PAIR,OUT as OLD,
        safe,blocks,hac,holm,profit,panel,calendar,load_legs,unfiltered)
from rank_check import pool
from efi_stats import contrast
from market_gates import definitions
# Parent studies add compatibility paths of their own. Keep this study first.
sys.path.insert(0,str(HERE))
OUT=OLD.parent/"stock_skill_20261127"
MODELS={"A":"普通量价","B":"相对强弱","C":"联合逐年更新","D":"联合固定系数"}
PERIODS=["test","middle","late","recent"]
A=["r1","r5","r20","medium","momentum","ema","rsi","atr","vol","liquid",
   "gap","intraday","where","range","high60","low60","volatility5","vol_change"]
B=["beta","market_corr","noise","shock1","shock5","shock20","lead60","lead120",
   "downside","upside","bear_win","capture","bounce","auto","shock_corr","residual_max",
   "residual_min","sigma_ratio","overnight20","intraday20","dry_weak","positive_5","tail_reversal"]
TAGS=A+B
GLOSS=["收盘日涨跌","近 5 日涨跌","近 20 日涨跌","60 日剔除最近 5 日","120 日剔除最近 20 日","EMA26 乖离","RSI14","此前 ATR 比例",
       "当日量比","成交额代理","开盘缺口","日内涨跌","日内收盘位置","振幅","距 60 日高点","距 60 日低点","5 日波动","5 日量比均值",
       "市场敏感度","市场相关性","个股残差波动","1 日异常变化","5 日异常变化","20 日异常变化","此前中期相对强弱","此前长期相对强弱",
       "弱市相对表现","强市相对表现","弱市跑赢频率","弱市敏感度","历史反向跟随","短期延续性","5 日后反转习惯",
       "前 20 日最大相对涨幅","前 20 日最大相对跌幅","近期异常波动放大","此前隔夜相对强度","此前日内相对强度",
       "相对下跌时缩量","近 5 日跑赢次数","最近超跌后回升"]
assert len(TAGS)==len(GLOSS)
def save(x,name):
    OUT.mkdir(exist_ok=True,parents=True)
    x.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
def read(name):return pd.read_csv(OUT/(name+".csv"),encoding="utf-8-sig",low_memory=False)
def dump(name,x):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(name+".json")).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def obj(name):return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))
def load(name):return np.load(OUT/(name+".npy"),mmap_mode="r")
def mm(name,dtype,shape):return np.lib.format.open_memmap(OUT/(name+".npy"),mode="w+",dtype=dtype,shape=shape)
def shift(x,d=1):
    a=np.zeros_like(x);a[d:]=x[:-d]
    return a
def ratio(a,b):
    return np.divide(a,b,out=np.zeros(np.broadcast_shapes(a.shape,b.shape)),where=abs(b)>1.e-12)
def move(x,d):
    c=shift(x,d)
    return ratio(x-c,c)
def total(x,n):
    s=np.cumsum(x,axis=0,dtype="f8")
    return s-shift(s,n)
def rms(x,n):
    return np.sqrt(np.maximum(0.,total(x**2,n)/n-(total(x,n)/n)**2))
def tail(x,n,largest=True):
    d=pd.DataFrame(x).rolling(n,min_periods=1)
    return (d.max() if largest else d.min()).to_numpy()
def corr(y,z,v,n,lag):
    def s(x):return shift(total(x,n),lag)
    weight=s(v);x=y*v;m=z*v
    cov=s(x*m)-ratio(s(x)*s(m),weight)
    vx=np.maximum(0,s(x*x)-ratio(s(x)**2,weight))
    vm=np.maximum(0,s(m*m)-ratio(s(m)**2,weight))
    return ratio(cov,np.sqrt(vx*vm)),ratio(cov,vm),np.sqrt(np.maximum(0,ratio(vx-ratio(cov,vm)*cov,weight)))
