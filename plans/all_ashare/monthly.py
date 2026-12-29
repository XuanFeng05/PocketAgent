from prepare import *
import math
MODELS=['cash','buy_hold_start_equal','equal_dynamic','momentum10','buffer10','breadth10','vol12_10','defensive10','defensive5','anchor10','anchor5_matched','anchor5_own','broad_weak','recover','joint','symmetric_half','fast_reductions']
def loadpan(label):
 folder=J/label;ind=read(folder/'index.json')
 return np.array(ind['symbols']),pd.DatetimeIndex(ind['dates']),{k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('open','high','low','close','volume','flags')}
def run(label,start,end,costs=(0,10,20),stress=True):
 sy,ds,m=loadpan(label);n=len(sy);hi=np.searchsorted(ds,pd.Timestamp(end),'right');lo=np.searchsorted(ds,pd.Timestamp(start));close=m['close'];high=m['high']
 cases=[(mod,bps,mode) for mode in (['base','stress'] if stress else ['base']) for bps in (costs if mode=='base' else [10]) for mod in MODELS]
 units=np.zeros((len(cases),n));cash=np.ones(len(cases));rates=np.array([c[1]/10000 for c in cases]);st=np.array([c[2]=='stress' for c in cases])
 last=np.zeros(n);age=np.full(n,99999);prior={};oldbreadth=None;curves=[];logs=[];choice=[]
 # Seed valuation with historical marks; all accounts start in cash.
 for t in range(max(0,lo-260),lo):
  q=close[:,t];ok=np.isfinite(q);last[ok]=q[ok];age=np.where(ok,0,age+1)
 for i in range(lo,hi):
  d=ds[i];t=i-1;lastday=ds[t]
  op=m['open'][:,i];cl=close[:,i];vol=m['volume'][:,i]
  ok=np.isfinite(cl);tr=ok & (vol>0);age=np.where(ok,0,age+1)
  # Never sell on the last historical print; a locked holding remains until tradable.
  # Missing action semantics permanently invalidate the price series from that event.
  last[m['flags'][:,i]==2]=0
  mark=np.where(ok,op,last);clmark=np.where(ok,cl,last)
  buys=np.zeros(len(cases),int);sells=buys.copy();turn=np.zeros(len(cases));fees=turn.copy();blocked=buys.copy()
  if (d.month,d.year)!=(lastday.month,lastday.year):
   hist=close[:,t-126:t+1];valid=np.isfinite(hist).all(axis=1);gt=valid&(hist[:,-1]>hist[:,1:].mean(axis=1))
   bt=float(gt.sum()/valid.sum()) if valid.any() else 0.
   trad=np.isfinite(hist[:,-1])&(m['volume'][:,t]>0)
   elig=gt & trad & (hist[:,-1]>hist[:,0]) & (hist[:,-1]>hist[:,-64])
   er=np.flatnonzero(elig)
   with np.errstate(invalid='ignore',divide='ignore'):
    score=.5*(np.log(hist[er,-1]/hist[er,-64])+np.log(hist[er,-1]/hist[er,0]))
   rank=er[np.lexsort((sy[er],-score))].tolist()
   lower=lastday-pd.Timedelta(weeks=52);j=ds.searchsorted(lower,side='right')
   rr=er[np.isfinite(high[er,j:t+1]).all(axis=1)&np.isfinite(close[er,j-1])] if j>0 else np.array([],dtype=int)
   anch=(close[rr,t]/np.max(high[rr,j:t+1],axis=1)) if len(rr) else np.empty(0)
   arank=rr[np.lexsort((sy[rr],-anch))].tolist()
   def sel(key,r,k,retain=True):
    keep=[s for s in prior.get(key,[]) if s in r[:2*k]] if retain else []
    a=keep+[v for v in r if v not in keep][:k-len(keep)]
    prior[key]=a;return a
   def weight(a,k,risk=False,gate=False):
    a=np.array(a,dtype=int);w=np.zeros(n);scale=1.
    if risk and len(a):
     h=hist[a,-64:];rr=(h[:,1:]/h[:,:-1]-1).sum(axis=0)/k
     sd=rr.std(ddof=1)*np.sqrt(252)
     scale=min(1.,.12/sd) if sd>0 else 1.
    w[a]=(0 if gate and bt<.5 else scale)/k
    return w
   a10=sel('b10',rank,10);a5=sel('b5',rank,5);h5=sel('h5',arank,5)
   m5=weight(a5,5,True);off=bt<.5;recover=off and oldbreadth is not None and bt>oldbreadth
   broad=np.zeros(n);broad[trad]=(m5.sum()/trad.sum()) if trad.any() else 0.
   eq=np.zeros(n); denom=n if label=='frozen100' else np.isfinite(hist[:,-1]).sum()
   eq[trad]=1/max(1,denom)
   if len(h5) and len(a5):matched=weight(h5,5)*((m5.sum()/len(a5))*5)
   else:matched=np.zeros(n)
   values={'cash':np.zeros(n),'buy_hold_start_equal':eq,'equal_dynamic':eq,'momentum10':weight(rank[:10],10),'buffer10':weight(a10,10),'breadth10':weight(a10,10,False,True),'vol12_10':weight(a10,10,True),'defensive10':weight(a10,10,True,True),'defensive5':m5*(not off),'anchor10':weight(arank[:10],10),'anchor5_matched':matched*(not off),'anchor5_own':weight(h5,5,True,True),'broad_weak':broad if off else m5,'recover':broad if recover else m5*(not off),'joint':broad if recover else weight(h5,5,True,True)}
   values['symmetric_half']=values['fast_reductions']=values['broad_weak']
   choice.append(dict(signal=str(lastday.date()),execution=str(d.date()),breadth=bt,valid=int(valid.sum()),tradable=int(trad.sum()),eligible=len(rank),high_eligible=len(arank),defensive5=sy[a5].tolist(),high5=sy[h5].tolist(),weak_recover=bool(recover),
     selected_weights={k:{s:float(w0) for s,w0 in zip(sy[ww>0],ww[ww>0])} for k,ww in values.items() if k in ('defensive5','momentum10','anchor5_own')}))
   oldbreadth=bt
   targets=np.stack([values[mod] for mod,_,_ in cases])
   holdings=units*mark;nav=holdings.sum(axis=1)+cash
   stale=~ok & (age>=60); nav[st]-=holdings[st][:,stale].sum(axis=1)
   target=targets*(nav/(1+rates))[:,None];change=target-holdings
   for k,(mod,_,_) in enumerate(cases):
    if mod=='buy_hold_start_equal' and len(choice)>1:change[k]=0
    if mod=='symmetric_half':change[k]*=.5
    if mod=='fast_reductions':change[k]=np.where(change[k]<0,change[k],change[k]*.5)
   tol=1e-13*nav[:,None]
   canb=np.broadcast_to(tr,change.shape).copy();cans=canb.copy()
   flat=(np.abs(m['high'][:,i]-m['low'][:,i])<1e-9) & ok & (last>0)
   up=flat&(op>1.047*last);dn=flat&(op<.953*last)
   canb[st]&=~up;cans[st]&=~dn
   sale=np.where((change < -tol)&cans,-change,0.)
   buy=np.where((change > tol)&canb,change,0.)
   blocked=(((change< -tol)&~cans)|((change>tol)&~canb)).sum(axis=1)
   cash+=sale.sum(axis=1)*(1-rates)
   needs=buy.sum(axis=1)*(1+rates);scale=np.minimum(1.,cash/np.where(needs>0,needs,1.))
   buy*=scale[:,None];buy=np.where(buy>tol,buy,0.)
   cash-=buy.sum(axis=1)*(1+rates);cash=np.maximum(cash,0)
   delta=(buy-sale)/np.where(mark>0,mark,1.);units=np.maximum(units+delta,0)
   buys=(buy>0).sum(axis=1);sells=(sale>0).sum(axis=1);turn=(sale+buy).sum(axis=1)/nav;fees=(sale+buy).sum(axis=1)*rates
   post=(units*mark).sum(axis=1)+cash;post[st]-=(units[st]*mark)[:,stale].sum(axis=1)
   assert np.max(np.abs(post+fees-nav)/nav)<1e-9
  last[ok]=cl[ok];hld=units*clmark;invest=hld.sum(axis=1);staleval=hld[:,~ok & (age>=60)].sum(axis=1)
  invest[st]-=staleval[st];nav=cash+invest
  for k,(name,bps,mode) in enumerate(cases):
   curves.append((str(d.date()),name,bps,mode,nav[k],cash[k],invest[k]/nav[k],int(buys[k]+sells[k]),turn[k],fees[k],int(blocked[k]),staleval[k]/nav[k]))
 return pd.DataFrame(curves,columns=['date','strategy','bps','mode','nav','cash','exposure','fills','turnover','fees','blocked','stale60_gross_weight']),choice
def main():
 for label,window,start,end in [('frozen100','original','2022-01-01','2025-12-31'),('all','primary','2022-01-01','2026-11-27'),('all','historical','2014-01-01','2021-12-31')]:
  df,c=run(label,start,end,(10,) if label=='frozen100' else (0,10,20),label!='frozen100')
  df.to_parquet(J/(window+'_monthly.parquet'),index=False);write(J/(window+'_monthly_decisions.json'),c)
  if label=='frozen100':
   er={}
   for p,old in [('momentum10','momentum10'),('buffer10','buffer10'),('breadth10','breadth10'),('vol12_10','vol12_10'),('defensive10','defensive10'),('defensive5','defensive5'),('equal_dynamic','equal100'),('cash','cash')]:
    ref=pd.DataFrame(read(FREEZE/f'cases/{old}_10bps.json')['equity_curve']);cur=df[df.strategy==p]
    er[p]=float(np.abs(cur.nav.to_numpy()-ref.nav.to_numpy()).max())
   write(J/'baseline_monthly_reproduction.json',er);print('reproduce',er,flush=True)
  print(label,window,len(df),len(c),flush=True)
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(J):
        main()
