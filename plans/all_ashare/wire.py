from monthly import *
def wire(label):
 sy,dates,m=loadpan(label);o=J/label
 # Omit leading calendar-only years in the archived control. Keep its genuine first input boundary.
 first=max(0,dates.searchsorted(pd.Timestamp('2020-01-01'))) if label=='frozen100' else 0
 ds=dates[first:];start=ds.to_period('W-SUN')
 with (o/'calendar.txt').open('w') as f:
  for i,date in enumerate(ds):
   group=np.flatnonzero(start==start[i])
   # first partial calendar week is excluded by the frozen engine when its Monday precedes first source date
   complete=(date.to_period('W-SUN').start_time>=ds[0]) and i==group[-1] and (i<len(ds)-1 or (date.dayofweek==4 and label=='all'))
   print(str(date.date()),int(group[0]),int(complete),file=f)
 (o/'names.txt').write_text('\n'.join(sy)+'\n')
 with (o/'bars.bin').open('wb') as f:
  for a in range(first,len(dates),24):
   b=min(a+24,len(dates));vs=np.array(m['volume'][:,a:b].T)
   vs[m['flags'][:,a:b].T==2]=-2.
   np.stack([m[k][:,a:b].T for k in ('open','high','low','close')]+[vs],axis=-1).astype('<f8',copy=False).tofile(f)
 print(label,len(ds),len(sy),flush=True)
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(J):
        wire('frozen100');wire('all')
