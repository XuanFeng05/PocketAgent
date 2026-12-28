"""Do filters preserve local turns? Empty groups remain in the common denominator."""
from increment_data import *
from event_study import lock
from stress import selected_rules


def common(q,x,f):
    ids=np.flatnonzero((x.d==f.side)&(x.t>=f.left)&(x.t<f.right))
    g=x.group[ids]
    i=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    j=np.r_[i[1:]-1,len(ids)-1]
    tag=(x.rank[ids[i]]==1)&(j>i)
    return ids,i,j,tag


def hit_metrics(q,x,f,ids,i,j,tag,keep):
    labels=f.match(x.z[ids])
    success=(labels>=0)&keep
    got=np.logical_or.reduceat(success,i)
    reached=np.logical_or.reduceat(keep,i)
    last=np.maximum.reduceat(np.where(keep,np.arange(len(keep)),-1),i)
    first=np.minimum.reduceat(np.where(keep,np.arange(len(keep)),len(keep)),i)
    first_good=reached&success[np.minimum(first,len(keep)-1)]
    last_good=reached&success[np.maximum(last,0)]
    prior=np.logical_or.reduceat(labels>=0,i)
    old_last=labels[j]>=0
    return dict(groups=int(tag.sum()),survive=int((reached&tag).sum()),
          all_found=int((got&tag).sum()),rate=got[tag].mean(),first=first_good[tag].mean(),
          last=last_good[tag].mean(),rate_active=got[reached&tag].mean() if (reached&tag).any() else np.nan,
          lost=int(((prior&~got)&tag).sum()),gain_last=int((~old_last&last_good&tag).sum()),
          lose_last=int((old_last&~last_good&tag).sum()))


def run():
    q,x=inputs();labels,v=features()
    active=lock()
    watch=selected_rules()
    rows=[]
    for p in ["test","early","middle","late","full","old"]:
        for side in SIDES:
            f=Frame(q,p,side)
            ids,i,j,tag=common(q,x,f)
            options=[("baseline",np.ones(len(ids),bool))]
            for a in active if p=="test" else watch:
                if a.side==side and a.keep>=0:
                    options.append((a.key,v[a.id,ids]!=1-a.keep))
            for key,keep in options:
                found=hit_metrics(q,x,f,ids,i,j,tag,keep)
                score=f.score(x.z[ids[keep]])
                rows.append(dict(period=p,side=side,key=key,**found,**score))
            del f,options
        print(p,len(rows),flush=True)
    panel=pd.DataFrame(rows)
    save(panel,"turns")
    old=pd.read_csv(TURNS/"matched.csv").query("scope=='enhanced_repeat' and rule=='balanced'")
    new=panel.query("key=='baseline'")
    both=old.merge(new,on=["period","side"])
    assert len(both)==12
    assert (both.n_x==both.groups).all()
    np.testing.assert_allclose(both.hit_rate,both.rate,atol=1.e-12)
    print(panel.query("period=='test' and (key=='baseline' or (side==1 and key in ['menu_buy_broad','market_down']) or (side==-1 and key in ['jump1','prior_093','pulse_fast','menu_sell_latest_sideline','menu_sell_new_r']))")[
         "side key precision recall groups rate rate_active last lost".split()].round(4).to_string(index=False))


if __name__=="__main__":run()
