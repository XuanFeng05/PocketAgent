from monthly import *
def main():
 sy,ds,pan=loadpan('all');old,_,_=loadpan('frozen100');where=J/'paired100';idx=np.flatnonzero(np.isin(sy,old));assert len(idx)==100
 m=init(where,sy[idx].tolist(),ds)
 for k in m:m[k][:]=pan[k][idx];m[k].flush()
 curves,_=run('paired100','2022-01-01','2025-12-31',(10,),False)
 measure=[]
 for source,df in [('original100',pd.read_parquet(J/'original_monthly.parquet')),('tdx100',curves),('tdx_all',pd.read_parquet(J/'primary_monthly.parquet'))]:
  for name,q in df[(df.bps==10)&(df['mode']=='base')&(df.date<='2025-12-31')].groupby('strategy'):
   v=np.r_[1,q.nav];measure.append(dict(source=source,strategy=name,cagr=v[-1]**.25-1,mdd=(1-v/np.maximum.accumulate(v)).max()))
 pd.DataFrame(measure).to_csv(J/'universe_comparison.csv',index=False)
 print(pd.DataFrame(measure).query('strategy in ["momentum10","joint","defensive5","anchor5_own"]').pivot(index='strategy',columns='source',values='cagr'))
 n=sy.tolist().index('000001.SZ');raw=pd.read_parquet(DATA/pd.read_csv(J/'universe.csv').query('symbol=="000001.SZ"').source.iloc[0]).set_index('datetime')
 for d in ('2025-10-14','2025-10-15'):print('example',d,raw.loc[d,'close'],pan['close'][n,ds.get_loc(d)])
if __name__=='__main__':main()
