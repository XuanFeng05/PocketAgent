from monthly import loadpan,read,write,sha,J,R,DATA
import pandas as pd,numpy as np
families={'cash':'现金','buy_hold_start_equal':'期初等权买入持有','equal_dynamic':'全市场每月等权','csi300_price':'沪深300价格指数'}
def family(s):
 if s in families:return '基准'
 if s.startswith('triple_'):return '三重滤网'
 if s.startswith('ema_'):return 'EMA/EFI/ATR'
 if s.startswith('ict_'):return 'ICT'
 return '月度'
def getcurves(prefix):
 ev=pd.read_csv(J/(prefix+'_event_curves.csv'));ev['mode']=np.where(ev.stress,'stress','base');ev=ev.drop(columns='stress');ev.loc[ev.account.eq('inception_equal'),['fills','wins','closed','turnover']]=np.nan
 if prefix=='reverse':return ev.loc[ev.account.eq('shared5')]
 mo=pd.read_parquet(J/(prefix+'_monthly.parquet'));mo['account']='monthly'
 s=pd.read_parquet(next((DATA/'market_parts').glob('bucket=*/000300_SH/daily_none.parquet'))).set_index('datetime').sort_index()
 ds=pd.to_datetime(mo.date.unique());s=s.reindex(ds);assert s.close.notna().all()
 bench=pd.DataFrame(dict(date=ds.strftime('%Y-%m-%d'),strategy='csi300_price',account='index',bps=0,mode='base',nav=(s.close/s.open.iloc[0]).to_numpy(),exposure=1.,cash=0.))
 return pd.concat([ev,mo,bench],ignore_index=True)
def metrics(g,base,years):
 q=g.nav.to_numpy()/base;r=q[-1]-1.;v=np.r_[1.,q];dd=1-v/np.maximum.accumulate(v);m=float(dd.max());ix=int(np.argmax(dd));ret=(1+r)**(1/years)-1
 def total(k):return g[k].sum(min_count=1) if k in g else np.nan
 n=total('closed');wins=total('wins')
 return dict(total_return=r,cagr=ret,mdd=m,end_nav_from_unit=q[-1],end_cash_from_unit=g.cash.iloc[-1]/base,avg_exposure=g.exposure.mean(),fills=total('fills'),closed=n,win_rate=wins/n if n>0 else np.nan,turnover=total('turnover'),drawdown_trough=g.date.iloc[max(ix-1,0)] if m else '',target=bool(ret>.2 and m<=.15))
def main():
 summary=[];annual=[]
 for prefix in ['primary','historical','reverse']:
  df=getcurves(prefix)
  groups=['strategy','account','mode','bps'];span='2014–2021' if prefix=='historical' else '2022–2025'
  for keys,g in df.groupby(groups,sort=False):
   assert (g.nav>0).all() and g.nav.notna().all() and g.date.is_monotonic_increasing and not g.date.duplicated().any()
   assert (g.exposure<=1+1e-10).all() and (g.exposure>=-1e-10).all()
   meta=dict(zip(groups,keys));meta.update(family=family(keys[0]),priority='reverse' if prefix=='reverse' else 'original')
   a=g[g.date.str[:4]<='2025'];summary.append({**meta,'period':span,**metrics(a,1.,8 if prefix=='historical' else 4)})
   if prefix!='historical':
    ext=g[g.date.str[:4]=='2026'];z=metrics(ext,a.nav.iloc[-1],(pd.Timestamp('2026-11-27')-pd.Timestamp('2025-12-31')).days/365.2425);z.update(cagr=np.nan,target=None)
    summary.append({**meta,'period':'2026YTD',**z})
    years=(pd.Timestamp('2026-11-27')-pd.Timestamp('2021-12-31')).days/365.2425
    summary.append({**meta,'period':'2022–2026YTD',**metrics(g,1.,years)})
   prev=1.
   for y,part in g.groupby(g.date.str[:4],sort=True):
    z=metrics(part,prev,1);z.update(cagr=np.nan,target=None);annual.append({**meta,'year':y,**z});prev=part.nav.iloc[-1]
 sums=pd.DataFrame(summary);sums.to_csv(J/'period_results.csv',encoding='utf-8-sig',index=False);pd.DataFrame(annual).to_csv(J/'annual_results.csv',encoding='utf-8-sig',index=False)
 sy,ds,m=loadpan('all');u=pd.read_csv(J/'universe.csv');cov={}
 for start,end in [('2014','2021-12-31'),('2022','2025-12-31'),('2026','2026-11-27')]:
  sel=(ds>=start)&(ds<=end);v=m['volume'][:,sel];cov[start]=dict(sessions=int(sel.sum()),tradeable_symbols=int((v>0).any(axis=1).sum()),observed_symbols=int(np.isfinite(v).any(axis=1).sum()),listed_start_tradeable=int((m['volume'][:,np.flatnonzero(sel)[0]-1]>0).sum()),last_session_tradeable=int((v[:,-1]>0).sum()))
 cov['all']=dict(source_n=len(u),flagged=int(u.blocked_from.notna().sum()),with_rows_since_2011=int((u.used_rows>0).sum()),pre_2022_end=int((u['last']<'2022').sum()),applied_factors=len(pd.read_parquet(J/'actions_applied.parquet')),data_latest=u['last'].max())
 write(J/'coverage.json',cov)
 for period in ['2014–2021','2022–2025','2026YTD']:
  selected=sums[(sums.period==period)&(sums.priority=='original')&(sums['mode']=='base')&((sums.bps==10)|(sums.account=='index'))&(sums.account!='inception_equal')]
  print(period,'hit',selected.loc[selected.target.eq(True),'strategy'].tolist())
  print(selected[selected.strategy.isin(['cash','buy_hold_start_equal','csi300_price','momentum10','defensive5','anchor5_own','recover','joint','triple_full','ict_2R','ema_OR_open_OHLC','ema_bandAND_open_OHLC','ema_wideAND_open_OHLC'])][['strategy','total_return','cagr','mdd','closed','fills']].round(4).to_string(index=False))
 print(cov)
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(J):
        main()
