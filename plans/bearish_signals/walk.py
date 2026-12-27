"""Historical walk-forward re-selection using only fully matured observation dates."""
from core import np,pd,OUT,HORIZONS,save
from study import locked,time_frame
from matrix import Matrix
from select_early import choose


def main():
    q=Matrix()
    post=Matrix(revised=True)
    files=[]
    choices=[]
    for h in HORIZONS:
        dates=q.times("full",h)
        for year in range(2019,2027):
            start=q.m.index(f"{year}-01-01")
            train=dates[dates+h<start]
            test=dates[q.years[dates]==year]
            if not len(test):continue
            result=q.calc(train,h).assign(weight="date",period="early",h=h)
            ranking=choose(result)
            winner=ranking.loc[ranking.admit].iloc[0]
            if year==2019:assert winner.key==locked()[h]
            assert q.m.days[train[-1]+h]<q.m.days[test[0]]
            part=time_frame(post,test,h,[winner.key])
            files.append(part.assign(year=year))
            choices.append(dict(h=h,year=year,key=winner.key,score=winner.score,last_seen=q.m.days[train[-1]+h],
                 first=q.m.days[test[0]],dates=part.net.count(),obs=part.n.sum(),
                 net=part.net.mean(),win=part.win.mean(),alpha=(part.net-part.random).mean(),
                 style=(part.net-part.peer).mean()))
    f=pd.concat(files,ignore_index=True)
    f["alpha"]=f.net-f.random
    f["style"]=f.net-f.peer
    save(pd.DataFrame(choices),"walk_choices")
    save(f,"walk_daily")
    g=f[f.n>0].groupby("h")
    x=g["net win down random random_win peer alpha style".split()].mean()
    x["n"]=g.n.sum()
    x["dates"]=g.size()
    x["num_rules"]=g.key.nunique()
    x["positive_years"]=pd.DataFrame(choices).assign(positive=lambda a:a.net>0).groupby("h").positive.sum()
    save(x.reset_index(),"walk")
    print(x.round(5).to_string())


if __name__=="__main__":main()
