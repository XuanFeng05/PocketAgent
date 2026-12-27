"""Small ridge-logit diagnostics on technical inputs. Completely local NumPy fits.

Group boundaries are frozen at training percentiles and never set on the test sample.
A predicted danger is not an instruction to sell short.
"""
from frozen import np,pd,OUT,save,read,doc,Tape,load_batch
from fixed_comparison import periods
from simulate import Engine


FEATURE_NAMES={
 "atr":"ATR14 / 股价","prem":"均线溢价","speed":"最近 5 日涨跌","old_speed":"之前 55 日涨跌",
 "weekly":"周双均线上升","volume":"相对成交量对数","record":"成交量创新高","size":"成交额对数",
 "rsi":"RSI14","move":"当日涨跌","top":"收在日内顶部","streak":"连涨 3 日",
 "prior":"前 5 日提示次数","cap20":"适用 20% 常规价格幅度","heat":"全市场超涨占比",
 "breadth":"在均线上方的比例","panic20":"20 日内最大超跌占比",
 "market5":"市场近 5 日回报","market20":"市场近 20 日回报","sigma":"市场 20 日波动"}
SETS={"technical":list(FEATURE_NAMES),
      "stock":list(FEATURE_NAMES)[:14],
      "market":list(FEATURE_NAMES)[14:],
      "volatility":["atr"]}


def inputs(b):
    # Only public-at-signal columns, never an entry gap, later mark, price basis or ticker id.
    source=dict(atr=b["atr"][:,0],prem=b["d"][:,0],speed=b["r5"][:,0],
      old_speed=(1+b["r60"][:,0])/np.maximum(.01,1+b["r5"][:,0])-1,weekly=b.factor(0)[:,0],
      volume=np.log1p(np.maximum(0,b["vol"][:,0])),record=b.factor(86)[:,0],
      size=np.log(np.maximum(1.,b["amt"][:,0])),rsi=b["rsi"][:,0],move=b["move"][:,0],
      top=b.factor(93)[:,0],streak=b.factor(95)[:,0],prior=b["prior5"],
      cap20=(b.df.board.to_numpy()==2)|((b.df.board.to_numpy()==1)&(b.df.date.to_numpy()>="2020-08-24")),
      heat=b.env("hot",0),breadth=b.env("breadth",0),panic20=b.env("panic20",0),
      market5=b.env("m5",0),market20=b.env("m20",0),sigma=b.env("sigma",0))
    return np.column_stack([source[k] for k in FEATURE_NAMES]).astype(float)


def design(x,info):
    clean=np.where(np.isfinite(x),x,info["mean"])
    return np.column_stack([np.ones(len(x)),np.clip((clean-info["mean"])/info["scale"],-4.,4.)])


def sigmoid(z):return 1./(1.+np.exp(-np.clip(z,-30,30)))


def fit(x,y):
    raw=np.nanmean(x,axis=0)
    clean=np.where(np.isfinite(x),x,raw)
    scale=clean.std(axis=0)
    cfg=dict(mean=raw,scale=np.where(scale>1.e-8,scale,1.))
    a=design(x,cfg)
    rate=np.clip(y.mean(),1.e-5,1-1.e-5)
    coef=np.zeros(a.shape[1])
    coef[0]=np.log(rate/(1-rate))
    reg=np.eye(len(coef))*10.
    reg[0,0]=0
    def cost(beta):
        z=a@beta
        return float(np.sum(np.logaddexp(0,z)-y*z)+.5*beta@reg@beta)
    for _ in range(100):
        p=sigmoid(a@coef)
        grad=a.T@(p-y)+reg@coef
        hess=a.T@((p*(1.-p))[:,None]*a)+reg
        delta=np.linalg.solve(hess,grad)
        if np.max(np.abs(delta))<1.e-7:break
        step=1.
        initial=cost(coef)
        while step>1.e-9 and cost(coef-step*delta)>initial-.0001*step*(delta@grad)+1.e-10:
            step*=.5
        if step<=1.e-9:raise ArithmeticError("Logit descent failed")
        coef-=step*delta
    assert np.isfinite(coef).all() and np.max(np.abs(delta))<1.e-6
    cfg["coef"]=coef
    scores=sigmoid(a@coef)
    cfg["cuts"]=np.quantile(scores,[.2,.4,.6,.8])
    cfg["p0"]=float(rate)
    return cfg


def score(x,cfg):
    pred=sigmoid(design(x,cfg)@cfg["coef"])
    return pred,np.searchsorted(cfg["cuts"],pred,side="right")+1


def auc(y,p):
    n=int(y.sum());m=len(y)-n
    if n*m==0:return np.nan
    ranks=pd.Series(p).rank().to_numpy()
    return (ranks[y].sum()-n*(n+1)/2)/(n*m)


def eval_metrics(p,labels,y,base,sub,answer,threshold,company):
    pred=p[sub];truth=y[sub]
    r=base["net"][sub];risk=base["mae"][sub]
    return dict(n=len(pred),p_hat=pred.mean(),freq=truth.mean(),auc=auc(truth,pred),
        brier=np.mean((pred-truth)**2),naive=np.mean((threshold[sub]-truth)**2),
        ret=r.mean(),win=(r>0).mean(),risk=(risk<=-.2).mean(),loss20=(r<=-.2).mean(),
        break100=(risk<=-1).mean(),hard=int((risk<=-1).sum()),wiped=int((r<=-1).sum()),
        gain10=(r>=.10).mean(),profit20=(r>=.2).mean(),symbols=np.unique(company[sub]).size)


def main():
    tape=Tape();b=load_batch(-1)
    raw=inputs(b)
    base=Engine(b).go("S60")
    early=tape.periods["full"][0]
    groups={};details=[];folds=[];reports=[];models={}
    outcomes={"loss20":base["mae"]<=-.2,"loss100":base["mae"]<=-1.,
             "profit":base["net"]>1.e-12}
    for variant,fields in SETS.items():
        cols=[list(FEATURE_NAMES).index(k) for k in fields]
        x=raw[:,cols]
        for outcome,y in outcomes.items():
            pred=np.full(b.n,np.nan);bands=np.zeros(b.n,int);naive=np.full(b.n,np.nan)
            name=variant+"_"+outcome
            models[name]={}
            for year in range(2019,2027):
                start=tape.days.searchsorted(f"{year}-01-01")
                end=tape.days.searchsorted(f"{year+1}-01-01")
                train=(b["t"]>=early)&(b["t"]+60<start)
                test=(b["t"]>=start)&(b["t"]<end)
                if not test.any():continue
                assert b["t"][train].max()+60<b["t"][test].min()
                cfg=fit(x[train],y[train].astype(float))
                pred[test],bands[test]=score(x[test],cfg)
                naive[test]=cfg["p0"]
                models[name][year]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in cfg.items()}
                for k,c in zip(fields,cfg["coef"][1:]):
                    details.append(dict(variant=variant,outcome=outcome,year=year,feature=k,label=FEATURE_NAMES[k],coef=c))
                folds.append(dict(variant=variant,outcome=outcome,year=year,ns=int(train.sum()),
                        last=tape.days[b["t"][train].max()+60],first=tape.days[b["t"][test].min()],
                        **eval_metrics(pred,bands,y,base,test,outcome,naive,b["s"])))
            universe=bands>0
            for period,subset in [("test",universe),("late",b.period(tape,"late")),
                                  ("recent",b.period(tape,"recent")),("middle",b.period(tape,"middle"))]:
                for band in range(6):
                    here=subset if band==0 else subset&(bands==band)
                    if not here.any():continue
                    reports.append(dict(period=period,variant=variant,outcome=outcome,band=band,
                                  **eval_metrics(pred,bands,y,base,here,outcome,naive,b["s"])))
            groups[name]=bands
            groups[name+"_p"]=pred
    doc("logits",models)
    np.savez(OUT/"risk_scores.npz",**groups)
    save(pd.DataFrame(details),"coefficients")
    save(pd.DataFrame(folds),"risk_folds")
    r=pd.DataFrame(reports)
    save(r,"calibration")
    print(r.query("variant=='technical' & period=='test' & outcome!='profit'")[
        "outcome band n auc brier naive p_hat freq risk break100 ret win".split()].round(5).to_string(index=False))


if __name__=="__main__":main()
