from monthly import *
def main():
 results=[]
 for label in ['paired100','all']:
  sy,dates,m=loadpan(label);dec=read(J/'primary_monthly_decisions.json')
  for d1,d2 in zip(dec, dec[1:]):
   if d1['execution']>'2025-12-31':break
   i=dates.get_loc(pd.Timestamp(d1['signal']));a=i+1;b=dates.get_loc(pd.Timestamp(d2['execution']))
   h=m['close'][:,i-126:i+1];el=np.isfinite(h).all(axis=1)&(h[:,-1]>h[:,0])&(h[:,-1]>h[:,-64])&(h[:,-1]>np.mean(h[:,1:],axis=1))&(m['volume'][:,i]>0)
   j=np.flatnonzero(el)
   if not len(j):continue
   scores=(np.log(h[j,-1]/h[j,-64])+np.log(h[j,-1]/h[j,0]))/2;sel=j[np.lexsort((sy[j],-scores))[:10]];tr=(m['volume'][:,a]>0)&(m['volume'][:,b]>0)
   with np.errstate(divide='ignore',invalid='ignore'):ret=m['open'][:,b]/m['open'][:,a]-1
   valid=j[tr[j]];top=sel[tr[sel]]
   if not len(top) or not len(valid):continue
   results.append(dict(source=label,month=d1['execution'],eligible=len(j),proposed=len(sel),endpoint_eligible=len(valid),endpoint_top=len(top),top_past_6m=float(np.median(h[sel,-1]/h[sel,0]-1)),next_top=float(ret[top].mean()),next_eligible=float(ret[valid].mean())))
 df=pd.DataFrame(results);df.to_csv(J/'rank_diagnostic.csv',index=False);print(df.groupby('source')[['eligible','top_past_6m','next_top','next_eligible']].mean().round(4));print(df.groupby('source').size())
if __name__=='__main__':main()
