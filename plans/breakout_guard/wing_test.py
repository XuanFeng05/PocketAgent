"""Does the weak directional ranking actually help if we keep its highest-ranked breakouts?"""
from guard_accounts import *
from guard_features import get_features
from event_model import forecast,inputs_x,encode,TARGETS


def prep(m,name):
    b=reference(m,name)
    f=get_features(b)
    scores=forecast(m,b,f)
    y=pd.read_parquet(OUT/(name+"_outcomes.parquet"))
    return b,f,scores,y


def study(m,scale):
    dev,f,p,_=prep(m,"dev")
    if scale=="same_fit":
        # Score the calibration observations with the exact model that will
        # issue the later forecasts. Only history through 2023 enters here.
        with np.load(OUT/"fits/v2024.npz",allow_pickle=False) as params:
            p=pd.DataFrame(encode(inputs_x(m,dev,f),params["probes"])@params["beta"],columns=TARGETS)
    # The selection thresholds are historical forecast quantiles, not a ranking of tomorrow's fills.
    basis=(f.new60&~dev.tape.initial&p.up.notna())
    cutoffs={name:x[basis].quantile([.8,.9,.95]).to_dict() for name,x in
             [("pair",p.up-p.down),("up",p.up),("hold",p.hold60)]}
    b,f,p,y=prep(m,"late")
    base=make(m,b,"base")
    ref,_=replay(m,b,base)
    positions=defer(m,b,"fixed",5)
    rows=[]
    for name,x in [("pair",p.up-p.down),("up",p.up),("hold",p.hold60)]:
        for fraction,threshold in cutoffs[name].items():
            sel=f.new60&~b.tape.initial&(x>threshold)
            d=y[sel]
            for label,out in [("skip",b.tape.back.to_numpy()),("delay5",positions)]:
                plan=make(m,b,"alt",order=out,mask=sel,action=label)
                stats_=paired_stats(b.tape,base,plan)
                focus=paired_stats(b.tape,base,plan,mask=f.new60)
                alt,_=replay(m,b,plan)
                account=stats(ref[b.cohort],alt[b.cohort],"initial")
                rows.append(dict(target=name,threshold=threshold,quantile=fraction,rule=label,
                      alerts=int(sel.sum()),priced=d.run60.notna().sum(),first_up=d.run60.mean(),
                      first_down=d.fail60.mean(),future20=d.f20.mean(),future60=d.f60.mean(),
                      log_all=plan.delta[sel].mean() if sel.any() else np.nan,annual=account["annual"],annual_gap=account["annual_gap"],
                      dd=account["dd"],n=focus["n"],saved=focus["up20_before"]-focus["up20"],lost=focus["down10_lost"],
                      conditional_keep=focus["keep10"],keep10=stats_["keep10"],pain_reduction=stats_["pain_reduction"]))
    a=pd.DataFrame(rows)
    save(a,"high_scores" if scale=="same_fit" else "prior_rolling_threshold")
    print(a[['target','quantile','rule','alerts','first_up','first_down','log_all','annual_gap','saved','lost']].round(4).to_string(index=False))


if __name__=="__main__":
    with study_command(OUT):
        m=Market()
        for scale in ("rolling","same_fit"):study(m,scale)
