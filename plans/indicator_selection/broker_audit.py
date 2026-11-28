"""Test two additional stop interpretations using a distinctive visible flat segment, not just the endpoint."""
import sys
import numpy as np
import pandas as pd
from data import HERE,J,OUT
sys.path.insert(0,str(HERE.parent/"stock_indicator_replay"))
from ma60_audit import START,END,audit_case,prices,minute_groups


def simulate(frame,minutes,execution,stop,bps,path):
    cash=1.;units=0.;peak=0.;entry_day=None;force=False;logs=[]
    pending=int(frame.loc[START,"cross"]);fee=bps/1e4;curve=[]
    def enter(day,price):
        nonlocal cash,units,entry_day,peak
        units=cash/(price*(1+fee));cash=0.;peak=price;entry_day=day;logs.append((day,"B",price))
    def leave(day,price):
        nonlocal cash,units,force
        if day==entry_day:
            force=True;return
        cash=units*price*(1-fee);units=0.;force=False;logs.append((day,"S",price))
    if execution=="close" and pending>0:enter(pd.Timestamp(START),frame.loc[START,"close"])
    curve.append((pd.Timestamp(START),cash+units*frame.loc[START,"close"]))
    for day,row in frame.loc[START:END].iloc[1:].iterrows():
        exited=False
        if units and (force or (execution=="next" and pending<0)):
            leave(day,row.open);exited=True
        if not units and not exited and execution=="next" and pending>0:enter(day,row.open)
        if units and stop=="intraday_peak":
            for o,h,l,c in minutes[day]:
                if not units or force:break
                if o<=peak*.90:
                    leave(day,o);break
                peak=max(peak,o)
                for x in ([h,l,c] if path=="OHLC" else [l,h,c]):
                    if x<=peak*.90:
                        leave(day,peak*.90);break
                    peak=max(peak,x)
        danger=False
        if units and stop=="close_peak":
            peak=max(peak,row.close)
            danger=row.close<=peak*.90
        pending=-1 if danger else int(row.cross)
        if execution=="close":
            if units and pending<0:leave(day,row.close)
            elif not units and pending>0:enter(day,row.close)
        curve.append((day,cash+units*row.close))
    return np.array([v for _,v in curve]),logs


def main():
    frame=prices();mins=minute_groups(frame);dates=frame.loc[START:END].index
    pix=pd.read_csv(OUT/"screen_pixels.csv")
    assert len(dates)==len(pix)==242
    # Horizontal grid at 25.25% and -21.00%. Use the zero grid as a separate check.
    scale=(608-454.5)/(.2525+.2100);zero=454.5+.2525*scale
    red=(zero-pix.red_y.to_numpy())/scale
    blue=(zero-pix.blue_y.to_numpy())/scale
    stock=frame.loc[START:END,"close"].to_numpy()/frame.loc[START,"close"]-1
    central=(dates>="2026-02-06")&(dates<="2026-03-18")
    assert np.isfinite(red[central]).all() and np.ptp(red[central])<.005
    usable=np.isfinite(red)&(pix.red_y.to_numpy()>350)&(pix.x.to_numpy()>44)
    rows=[];all_logs=[];plotted={"date":dates.strftime("%Y-%m-%d"),"visible":np.where(usable,red,np.nan)}
    plotted["visible"][-1]=1.0522  # Read from the endpoint card.
    def add(method,stop,cost,path,nav,logs):
        if method=="next" and cost==10 and stop in ("entry_10","close_peak"):
            plotted[stop]=nav-1
        sub=nav[central]
        rows.append(dict(execution=method,stop=stop,bps=cost,path=path,total=nav[-1]-1,
           endpoint_gap_pp=(nav[-1]-1-1.0522)*100,visible_points=int(usable.sum()),
           visible_median_abs_error_pp=np.median(abs(nav[usable]-1-red[usable]))*100,
           plateau_mean=sub.mean()-1,plateau_range_pp=np.ptp(sub)*100,
           trades=len(logs),first_exit=str(next((a[0].date() for a in logs if a[1]=="S"),""))))
        all_logs.extend((method,stop,cost,path,*x[:3]) for x in logs)
    for bps in (0,10):
        for exec_name,base in [("next","next_open"),("close","signal_close")]:
            _,logs,c=audit_case(frame,base,bps)
            add(exec_name,"entry_10",bps,"daily",np.array([v for _,v in c]),logs)
            for stop,path in [("close_peak","daily"),("intraday_peak","OHLC"),("intraday_peak","OLHC")]:
                nav,logs=simulate(frame,mins,exec_name,stop,bps,path);add(exec_name,stop,bps,path,nav,logs)
    d=pd.DataFrame(rows);d.to_csv(HERE/"broker_paths.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(plotted).to_csv(OUT/"broker_chart_points.csv",index=False)
    pd.DataFrame(all_logs,columns=["execution","stop","bps","path","date","side","price"]).to_csv(OUT/"broker_stop_trades.csv",index=False)
    from data import dump
    dump(OUT/"broker_graph.json",dict(first=str(dates[central][0].date()),last=str(dates[central][-1].date()),points=int(central.sum()),
        red_plateau=float(np.median(red[central])),red_range_pp=float(np.ptp(red[central])*100),
        blue_visible=int(np.isfinite(blue).sum()),blue_median_error_pp=float(np.nanmedian(abs(blue-stock))*100),
        local_price_range_pp=float(np.ptp(stock[central])*100),zero_pixel=float(zero),pixels_per_unit=float(scale)))
    print(d[d.bps.eq(0)][["execution","stop","path","total","plateau_mean","plateau_range_pp","first_exit","visible_median_abs_error_pp"]].round(4).to_string(index=False))


if __name__=="__main__":main()
