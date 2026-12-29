"""Exploratory separation of widespread discounts into disjoint market windows."""
from measure import np,pd,OUT,inputs,HORIZONS

def main():
    names,dates,bars=inputs()
    flags=np.load(OUT/"states.npy",mmap_mode="r")
    z=np.load(OUT/"full.npy",mmap_mode="r")
    rows=[]
    # State 22 is close more than 10% below EMA26.
    frac=((flags[:,:,2]&64)!=0).sum(0)/(bars[:,:,5]>0).sum(0)
    for period,start in (("full",0),("recent",dates.searchsorted("2022-11-28"))):
        for k,h in enumerate(HORIZONS):
            first=start
            for t in np.flatnonzero(frac>=.2):
                if t<first or t+h>=len(dates):continue
                first=t+h
                n,w,r,bw,br=z[t,k,22,:5]
                assert n>0
                rows.append(dict(period=period,h=h,date=dates[t].date(),mark=dates[t+h].date(),
                         fraction=frac[t],samples=int(n),wins=w/n,ret=r/n,day_wins=bw/n,
                         day_ret=br/n,edge=(r-br)/n))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"episodes.csv",index=False)
    print(df.groupby(["period","h"]).agg(windows=("ret","size"),wins=("wins","mean"),ret=("ret","mean"),
        day_ret=("day_ret","mean"),edge=("edge","mean"),median=("edge","median"),
        positive=("edge",lambda x:(x>0).sum())).round(5).to_string())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
