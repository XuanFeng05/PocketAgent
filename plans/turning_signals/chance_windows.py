"""Compare methods inside identical 20-session episodes, including episodes with no pivot."""
from repeat_windows import *
from turn_coverage import no_hit,Control,Frame
from pairing import PERIODS


def values(e,z):
    return np.isin(e.ids,z,assume_unique=False)&e.valid


def vector(q,f,e,mask,anchors):
    starts=e.start[mask]
    ids=e.ids[mask]
    use=anchors["original"]
    available=(e.eligible[mask]&q.traded(ids,f.side))
    good=(f.match(ids)>=0)&e.valid[mask]
    assert (good<=available).all()
    old=(good&use).any(1)
    possible=good.any(1)
    assert (old<=possible).all()
    rows=[];byanchor=[]
    groupid=np.arange(len(ids))
    for key,z in anchors.items():
        count=z.sum(1)
        first=z.argmax(1)
        last=z.shape[1]-1-z[:,::-1].argmax(1)
        touch=(good&z)
        hit=touch.any(axis=1)
        firsthit=touch[groupid,first]
        lasthit=touch[groupid,last]
        repeats=count>1
        attempted=(available&z).sum(1)
        random=1.-no_hit(available.sum(1),attempted,good.sum(1))
        free=available&~use
        addcount=(z&free).sum(1)
        randadd=1.-no_hit(free.sum(1),addcount,(good&~use).sum(1))
        proof=old+(~old)*randadd
        notes=dict(rule=key,period=f.period,side=f.side)
        byanchor.append(pd.DataFrame(dict(**notes,anchor=starts,s=starts//q.T,t=starts%q.T,
                opportunities=possible,raw=old,count=count,add_count=(z&~use).sum(1),
                hit=hit,first=firsthit,last=lasthit,random=random,random_add=proof)))
        rows.append(dict(**notes,windows=len(ids),alerts=count.sum(),opportunities=possible.sum(),
                chance=possible.mean(),busy=int((count>0).sum()),repeated=int(repeats.sum()),
                touches=touch.sum(),hits=int(hit.sum()),rate=hit.mean(),conditional=hit.sum()/max(1,possible.sum()),
                last=lasthit.mean(),first=firsthit.mean(),repeated_rate=hit[repeats].mean() if repeats.any() else np.nan,
                added=int((z&~use).sum()),saved=int((~z&use).sum()),more=int((hit&~old).sum()),
                lost=int((~hit&old).sum()),random=random.mean(),original_random_add=proof.mean(),
                delta=hit.mean()-old.mean(),incremental_random=int((~old*randadd).sum().round()),
                delta_random=hit.mean()-proof.mean()))
    return rows,pd.concat(byanchor,ignore_index=True)


def study():
    q=Study();sets=load_sets(True,longer=True)
    rows=[];details=[]
    for era,periods in [("full",[k for k in PERIODS if k!="old"]),("old",["old"])]:
        for s in (1,-1):
            e=Episodes(q,s,era)
            anchor={k:values(e,pair[int(s==-1)]) for k,pair in sets.items()}
            assert np.array_equal(e.legacy,anchor["original"])
            anchor["first"]=np.zeros_like(e.legacy);anchor["first"][:,0]=True
            for period in periods:
                f=Frame(q,period,s)
                take=(e.start%q.T>=f.left)&(e.start%q.T+LENGTH<=f.right)
                out,by=vector(q,f,e,take,{k:v[take] for k,v in anchor.items()})
                rows+=out
                details.append(by)
                del f
    d=pd.DataFrame(rows);save(d,"episodes")
    pd.concat(details,ignore_index=True).to_parquet(OUT/"episode_results.parquet",index=False)
    print(d.query("period=='test'")["side rule windows alerts hits rate first last chance random more lost original_random_add".split()].round(5).to_string(index=False))


if __name__=="__main__":study()
