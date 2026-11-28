from monthly import *
from research_layer.triple_screen import run_triple_screen
from research_layer.user_trend import run_user_trend
from research_layer.ict_daily import run_ict_daily
import shutil,subprocess
def main():
 src=J/'frozen100';names=(src/'names.txt').read_text().split();calendar=pd.DataFrame([x.split() for x in (src/'calendar.txt').read_text().splitlines()])
 dates=pd.to_datetime(calendar[0]);raw=np.memmap(src/'bars.bin',dtype='<f8',mode='r',shape=(len(dates),len(names),5))
 calfile=read(FREEZE/'freeze.json')['calendar'];p=Path(calfile['path'])
 if not p.is_file():p=next(x for x in (R/'runtime_layer/reports/triple_dashboard').rglob('calendar.csv') if sha(x)==calfile['sha256'])
 cal=pd.read_csv(p)
 refargs=dict(start='2022-01-01',end='2025-12-31');out=[]
 for symbol in ['000001.SZ','000333.SZ','600036.SH']:
  folder=J/('check_'+symbol[:6]);folder.mkdir(exist_ok=True);sl=np.array(raw[:,names.index(symbol),:]);sl.tofile(folder/'bars.bin');shutil.copyfile(src/'calendar.txt',folder/'calendar.txt');(folder/'names.txt').write_text(symbol+'\n')
  subprocess.run([str(J/'events.exe'),str(folder),*refargs.values(),str(folder/'check')],check=True)
  df=pd.DataFrame(sl,columns=['open','high','low','close','volume']);df['symbol']=symbol;df['adjust']='pre';df['datetime']=dates
  c=pd.read_csv(folder/'check_event_curves.csv').query('account=="inception_equal"').set_index(['strategy','date'])
  for name,fn,kwargs in [('triple_full',run_triple_screen,dict(settings=dict(cost_bps=10))),('ict_2R',run_ict_daily,{}),('ema_OR_open_OHLC',run_user_trend,{}),('ema_bandAND_close_OLHC',run_user_trend,dict(entry_mode='signal_close',intraday_path='olhc',entry_combination='AND_BAND'))]:
   ref=fn(df.dropna(),cal,**refargs,**kwargs);refc=pd.DataFrame(ref['equity_curve']).set_index('date').nav;other=c.loc[name];diff=(other.nav-refc).abs().dropna();nref=sum(t['status']=='closed' for t in ref['trades'])
   out.append(dict(symbol=symbol,strategy=name,original_trades=nref,engine_trades=int(other.closed.sum()),max_daily_nav_error=float(diff.max()),first_error=str(diff[diff>1e-9].index[0]) if (diff>1e-9).any() else None))
 write(J/'original_engine_checks.json',out);print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':main()
