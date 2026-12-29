from pathlib import Path
import sys,os,json,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import pandas as pd,numpy as np,duckdb
from study_paths import J,R
sys.path.insert(0,str(R))
from data_layer.tdx_inventory import ASHARE
DATA=R/'runtime_layer/tdx_data'
FREEZE=R/'runtime_layer/reports/target20/portfolio_20261126_111804_c73bfbd4'
def read(p):return json.loads(p.read_bytes())
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ordinary(s):
 return bool(ASHARE.fullmatch(s) and s.endswith(('.SH','.SZ')) and not(s.endswith('.SZ') and ('001001'<=s[:6]<='001199' or '309800'<=s[:6]<='309999')))
def init(where,syms,dates):
 where.mkdir(exist_ok=True);write(where/'index.json',dict(symbols=syms,dates=dates.strftime('%Y-%m-%d').tolist()))
 return {k:np.lib.format.open_memmap(where/(k+'.npy'),mode='w+',dtype='float64' if k!='flags' else 'uint8',shape=(len(syms),len(dates))) for k in ['open','high','low','close','volume','flags']}
def run():
 calfile=R/'runtime_layer/data/market_parts/_global/trade_calendar.parquet';cal=pd.read_parquet(calfile)
 dates=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day,'date'])).as_unit('ns');dates=dates[(dates>='2011-01-01')&(dates<='2026-11-27')]
 with duckdb.connect(str(DATA/'market_catalog.duckdb'),read_only=True) as c:
  cat=c.execute("select symbol,shard_path,data_hash from market_shards where freq='daily' and adjust='none' and status='completed' order by symbol").df()
 cat=cat[cat.symbol.map(ordinary)].reset_index(drop=True);syms=cat.symbol.tolist();assert len(syms)==5563
 mat=init(J/'all',syms,dates);manifest=[];aud=[];events=[];g=pd.read_parquet(J/'market_actions.parquet')
 actions={s:d.sort_values('date') for s,d in g[g.category.isin([1,11,12,13,14,15])].groupby('symbol')}
 archive=read(FREEZE/'freeze.json');cp=Path(archive['calendar']['path'])
 if not cp.is_file():
  cp=next(x for x in (R/'runtime_layer/reports/triple_dashboard').rglob('calendar.csv') if sha(x)==archive['calendar']['sha256'])
 calold=pd.read_csv(cp)
 od=pd.DatetimeIndex(pd.to_datetime(calold.loc[calold.is_trading_day,'date'])).as_unit('ns');od=od[od<='2025-12-31']
 osy=sorted(archive['inputs']);oldmat=init(J/'frozen100',osy,od)
 oldpaths={}
 for i,s in enumerate(osy):
  item=archive['inputs'][s];p=Path(item['path'])
  if p.is_file():
   assert sha(p)==item['sha256'];f=pd.read_csv(p)
  else:
   p=next((R/'runtime_layer/data/market_parts').glob('bucket=*/'+s.replace('.','_')+'/daily_pre.parquet'));f=pd.read_parquet(p)
  oldpaths[s]=str(p);ix=od.get_indexer(pd.to_datetime(f.datetime));keep=ix>=0
  for k in ['open','high','low','close','volume']:
   oldmat[k][i,:]=np.nan;oldmat[k][i,ix[keep]]=f.loc[keep,k]
  oldmat['flags'][i,ix[keep]]=1
  if 'is_tradeable' in f:oldmat['volume'][i,ix[keep&~f.is_tradeable.astype(bool).to_numpy()]]=0
 for mm in oldmat.values():mm.flush()
 del oldmat
 for i,r in enumerate(cat.itertuples()):
  s=r.symbol;p=DATA/r.shard_path
  f=pd.read_parquet(p,columns=['datetime','open','high','low','close','volume']);ixd=pd.DatetimeIndex(f.datetime).as_unit('ns')
  f=f.set_index(ixd);dtv=ixd.strftime('%Y%m%d').to_numpy(dtype='int32');cl=f.close.to_numpy();rat=np.ones(len(f))
  bad_date=None; nact=0
  for row in actions.get(s,g.iloc[:0]).itertuples():
   if row.date<20100101 or row.date>20261127:continue
   off=int(np.searchsorted(dtv,row.date))
   if off<=0 or off>=len(f):continue
   if row.category!=1:bad_date=row.date if bad_date is None else min(bad_date,row.date);continue
   prev=float(cl[off-1]);a=(prev-row.cash/10+row.rights*row.rights_price/10)/(1+(row.bonus+row.rights)/10)/prev
   if not np.isfinite(a) or a<=0 or min(row.cash,row.bonus,row.rights,row.rights_price)<0:
    bad_date=row.date if bad_date is None else min(bad_date,row.date);continue
   rat[off]*=a;nact+=1
   events.append([s,int(row.date),int(dtv[off]),prev,a])
  factor=np.r_[np.cumprod(rat[:0:-1])[::-1],[1.]]
  ix=dates.get_indexer(ixd);keep=(ix>=0)&((dtv<bad_date) if bad_date else True)
  # Only this local source's available price observations enter the market panel.
  for k in ['open','high','low','close','volume']:
   mat[k][i,:]=np.nan
   values=f[k].to_numpy(dtype=float)
   mat[k][i,ix[keep]]=values[keep] if k=='volume' else values[keep]*factor[keep]
  mat['flags'][i,ix[keep]]=1
  if bad_date:
   start=dates.searchsorted(pd.Timestamp(str(bad_date)));mat['flags'][i,start:]=2
  manifest.append([s,r.shard_path,r.data_hash,sha(p),str(ixd[0].date()),str(ixd[-1].date()),int(keep.sum()),nact,bad_date])
  # Compare scale-free daily returns and cumulative log price shapes to existing vendor-pre control.
  if s in osy:
   op=Path(oldpaths[s]);orig=pd.read_parquet(op) if op.suffix=='.parquet' else pd.read_csv(op);bs=orig.set_index(pd.to_datetime(orig.datetime)).close
   q=pd.concat([pd.Series(cl*factor,index=ixd,name='calc'),bs.rename('vendor')],axis=1,join='inner').dropna().loc['2020':'2025']
   if len(q)>2:
    e=q.pct_change().dropna();z=(e.calc-e.vendor).abs();ratio=q.calc/q.vendor;rr=ratio/ratio.iloc[-1]-1
    aud.append([s,len(z),float(z.median()),float(z.quantile(.99)),float(z.max()),int((z>.001).sum()),float(rr.abs().max())])
 for mm in mat.values():mm.flush()
 pd.DataFrame(manifest,columns=['symbol','source','catalog_hash','file_sha256','first','last','used_rows','applied_actions_since_2010','blocked_from']).to_csv(J/'universe.csv',index=False)
 pd.DataFrame(aud,columns=['symbol','matched_returns','median_abs_error','p99_error','max_error','days_over_10bp','max_relative_shape_error']).to_csv(J/'qfq_audit.csv',index=False)
 pd.DataFrame(events,columns=['symbol','ex_date','source_next_bar','previous_close','forward_factor_step']).to_parquet(J/'actions_applied.parquet',index=False)
 a=pd.read_csv(J/'qfq_audit.csv'); print('symbols',len(cat),'sessions',len(dates),'matched stocks',len(a),'returns',a.matched_returns.sum(),'days error >10bps',a.days_over_10bp.sum(),'p99 per-stock median',a.p99_error.median(),'worst',a.nlargest(3,'max_error').to_dict('records'))
if __name__ == "__main__":
    from app_layer.research_storage import study_command

    with study_command(J):
        run()
