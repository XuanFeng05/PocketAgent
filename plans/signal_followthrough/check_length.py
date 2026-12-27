"""Time-matched placebo and cross-era tests for exploratory time limits."""
from frozen import Tape,OUT,load_batch,np,pd,save
from catalogue import Plan
from fixed_comparison import periods
from follow import More
from simulate import summarize
from length_check import strategy
from evidence import compare,stress
from inference import rademacher


def main():
    b=load_batch(1);tape=Tape()
    e=More(b)
    controls={n:e.go(Plan(str(n),1,"control","",cap=n)) for n in [20,25,26,29,30,34,35,38]}
    checks=[];scenarios=[];events=[];sums=[];labels=[]
    pairs=[(20,40,24),(20,60,26),(25,45,29),(30,50,34),(30,60,35),(35,55,38)]
    for first,limit,match in pairs:
        name=f"r{first}_{limit}"
        out,eligible,extend=strategy(b,e,controls[first],first,limit)
        if match not in controls:controls[match]=e.go(Plan(str(match),1,"control","",cap=match))
        for period,mask in periods(b,tape).items():
            y=tape.days[b["t"][mask]].astype("datetime64[Y]").astype(int)+1970
            if period=="full":
                for year in np.unique(y):
                    take=mask.copy();take[mask]=y==year
                    events.append(dict(key=name,year=year,**summarize(b,out,controls[first],take)))
            if period not in ("full","late","old","test"): continue
            for n in sorted({first,20,match}):
                checks+=compare(1,tape,b,name,out,"D"+str(n),controls[n],period,mask)
                if period=="full":
                    diff=(out["net"]-controls[n]["net"])[mask]
                    annual=np.bincount(y-y.min(),weights=diff)
                    sums.append(annual)
                    labels.append(dict(key=name,ref="D"+str(n),positive_years=int((annual>1.e-10).sum()),delta=diff.mean()))
            scenarios+=stress(tape,b,out,controls[first],name,period,mask,1)
    exact,adj=rademacher(np.stack(sums,axis=1))
    save(pd.DataFrame(labels).assign(p=exact,adjusted=adj),"compare_lengths")
    save(pd.DataFrame(checks),"length_ci")
    save(pd.DataFrame(scenarios),"length_stress")
    save(pd.DataFrame(events),"length_by_year")
    print(pd.DataFrame(checks).query("period=='full' and k==120 and key in ['r30_50','r30_60','r20_60']")[
         ["key","refkey","delta","gain_lo","gain_hi","per_day","win","risk","loss20","omit_year"]].round(5).to_string(index=False))


if __name__=="__main__":main()
