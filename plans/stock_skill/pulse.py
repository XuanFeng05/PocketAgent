"""Do individual warnings add anything when entry opportunities come from the market?"""
from continuous import *
from old_window import Historical

PULSES=[Rule("hold","hold"),Rule("C_avoid","avoid")]
for g in ("b80","panic"):
    for k in ("all","known","exclude","best","exit","both"):
        PULSES.append(Rule(g+"_"+k,"early" if k in ("exit","both") else "buy",k,g))


class CommonPulse:
    """Issue at most one market offer every twenty trading days, including skipped offers."""
    def __init__(self):
        self.t=0;self.next={"b80":0,"panic":0}
    def __call__(self,rank,rules,below,gate):
        active={"b80":below>=.8,"panic":gate}
        for g in active:
            active[g]=active[g] and self.t>=self.next[g]
            if active[g]:self.next[g]=self.t+20
        self.t+=1
        c=rank["C"]
        b=np.zeros((len(rules),len(c)),bool);w=b.copy()
        for j,r in enumerate(rules):
            if r.action in ("early","avoid"):w[j]=c<=.1
            if r.action in ("hold","avoid") or not active[r.gate]:continue
            if r.forecast in ("all","exit"):b[j]=True
            elif r.forecast=="known":b[j]=np.isfinite(c)
            elif r.forecast in ("exclude","both"):b[j]=c>.1
            elif r.forecast=="best":b[j]=c>=.9
            else:raise ValueError(r.forecast)
        return b,w


def compare(name,ref):
    d=read(name+"_years");raw=read(ref+"_years")
    for g in ("b80","panic"):
        for key in ("mean","draw","invest","bought"):
            np.testing.assert_allclose(d[d.rule==g+"_all"][key],raw[raw.rule==g][key],atol=1.e-10)
    additions=[]
    for g in ("b80","panic"):
        for y,v in d.groupby("year"):
            v=v.set_index("rule")
            for left,right in [("exclude","known"),("best","known"),("exit","all"),("both","exclude"),("both","known")]:
                a=v.loc[g+"_"+left];b=v.loc[g+"_"+right]
                additions.append(dict(group=g,year=y,a=left,b=right,ret=a["mean"]-b["mean"],
                             exposure=a.invest-b.invest,draw=a.draw-b.draw,win=a.positive-b.positive))
    x=pd.DataFrame(additions)
    save(x,name+"_contrast")
    print(x.groupby(["group","a","b"])[["ret","draw","exposure"]].mean().round(4).to_string())


def study(q):
    run(q,PULSES,name="pulse",collect=False,signal_factory=CommonPulse)
    compare("pulse","accounts")
    old=Historical(q,2014,2019)
    run(old,PULSES,name="pulse_past",archive=(load("past_scores"),load("past_ema")),collect=False,
        signal_factory=CommonPulse)
    compare("pulse_past","past")
    continuous(q,PULSES,name="pulse_long",decision=CommonPulse())


if __name__=="__main__":study(Study())
