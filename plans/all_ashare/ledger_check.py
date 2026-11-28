from monthly import loadpan, J, write
import pandas as pd,numpy as np
def audit():
 symbols,dates,pan=loadpan('all');lookup={s:i for i,s in enumerate(symbols)};checks=[]
 for tag in ['historical','primary','reverse']:
  curves=pd.read_csv(J/(tag+'_event_curves.csv'));curves=curves[(curves.bps==10)&(curves.account=='shared5')]
  fills=pd.read_csv(J/(tag+'_fills.csv'));groups=curves.groupby(['strategy','stress']);fg=fills.groupby(['strategy','stress'])
  for keys,curve in groups:
   logs={d:list(g.itertuples(index=False)) for d,g in fg.get_group(keys).groupby('date')}
   cash=1.;hold={};max_error=0.;last={};age={}
   for row,i in zip(curve.itertuples(),dates.get_indexer(pd.to_datetime(curve.date))):
    for f in logs.get(row.date,[]):
     j=lookup[f.symbol]
     if f.side=='B':
      assert j not in hold and f.units>0 and f.price>0,(tag,keys,row.date)
      hold[j]=(f.units,i);cash-=f.units*f.price/.999;assert len(hold)<=5
     else:
      units,entered=hold.pop(j);assert entered<i;cash+=units*f.price*.999
    nav=cash
    for j,(q,entered) in hold.items():
     price=pan['close'][j,i]
     if np.isfinite(price):last[j]=price;age[j]=0
     else:age[j]=age.get(j,0)+1;price=last[j] if not keys[1] or age[j]<60 else 0.
     nav+=q*price
    max_error=max(max_error,abs(cash-row.cash),abs(nav-row.nav))
   assert max_error<1e-8,(tag,keys,max_error)
   checks.append(dict(run=tag,strategy=keys[0],stress=int(keys[1]),days=len(curve),max_absolute_error=max_error))
 write(J/'ledger_check.json',checks);print('accounts',len(checks),'maximum NAV or cash difference',max(i['max_absolute_error'] for i in checks))
if __name__=='__main__':audit()
