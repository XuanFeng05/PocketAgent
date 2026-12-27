"""Selection uses the original entry clocks and early matured observations only."""
from frozen import np,pd,OUT,Tape,MODES,load_batch,save,doc
from catalogue import BASE,PLANS,PRIOR
from simulate import Engine,summarize


def rank(d):
    z=d.copy()
    z["score"]=np.minimum(z.delta,z.delta_day)
    z["risk_cut"]=1.-z.risk/z.ref_risk
    z["loss_change"]=z.loss20-z.ref_loss20
    z["dd_change"]=z.dd-z.ref_dd
    z["qualified"]=False
    z.loc[z.side==1,"qualified"]=(z.change.between(.05,.60)&(z.loss_change<=.02)&
                                  (z.dd_change<=.025)&(z["group"]=="long")&(z.score>0))
    z.loc[z.side==-1,"qualified"]=((z.retained>=.70)&(z.risk_cut>=.20)&(z.loss_change<=1.e-12)&
                                  (z.delta>=-.005)&(z["group"]!="control"))
    z=z.sort_values(["qualified","score","risk_cut","key"],ascending=[False,False,False,True])
    return z


def choose(d):
    z=rank(d)
    result={}
    for name,side,subset in [("long",1,"long"),("short",-1,None),
                 ("screen",-1,"screen"),("review",-1,"recheck"),("guard",-1,"protection")]:
        sample=z[(z.side==side)&(z.group!="control")]
        if subset:sample=sample[sample.group==subset]
        keep=sample[sample.qualified]
        passed=len(keep)>0
        if passed:row=keep.iloc[0]
        elif name in ("long","short"):row=z[z.key==BASE[side]].iloc[0]
        else:
            fallback=sample[(sample.retained>=.7)&(sample.delta>=-.005)]
            if fallback.empty:row=z[z.key==BASE[side]].iloc[0]
            else:row=fallback.sort_values(["risk_cut","score","key"],ascending=[False,False,True]).iloc[0]
        result[name]=dict(key=row.key,passed=passed,qualified=len(keep),tested=len(sample))
    return result


def main():
    tape=Tape()
    rows=[]
    for side in (1,-1):
        a=load_batch(side)
        b=a.subset(a.period(tape,"early"))
        assert b["t"].max()+60<tape.periods["early"][1]
        sim=Engine(b);base=sim.go(BASE[side])
        for p in PLANS:
            if p.side!=side:continue
            x=sim.go(p)
            rows.append(dict(**p.export(),**summarize(b,x,base)))
        print(MODES[side],b.n,flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==273
    selected=choose(d)
    save(rank(d),"discovery")
    doc("locked",selected)
    print(selected)
    print(d[d.key.isin([*PRIOR.values(),*BASE.values(),*(v["key"] for v in selected.values())])][
        ["key","ret","delta","delta_day","win","risk","loss20","dd","hard","change"]].round(5).to_string(index=False))


if __name__=="__main__":main()
