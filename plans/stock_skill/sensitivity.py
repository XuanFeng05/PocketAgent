"""Account comparison robustness, checked without selecting the best variant."""
from accounts import *

MAIN=[r for r in RULES if r.label in ["hold","C_avoid","C_protect","C_buy","C_early","C_b80",
                                "b80","panic","EMA_avoid","Self_avoid","Delta_avoid"]]


def stress(q):
    for tag,opts in [("extra_fee",dict(fee=.003)),("lag_one",dict(delay=1)),("strict",dict(strict=True))]:
        run(q,MAIN,name=tag,collect=False,**opts)
    alternates=[MAIN[0]]
    for m in ("A","B","C","D","EMA","Self","Delta"):
        alternates.extend([Rule(m+"_"+k,k,m) for k in ("buy","avoid")])
    for h in (5,10,40,60):
        alternates.extend([Rule("C_"+k+str(h),k,"C",cap=h) for k in ("buy","avoid")])
    run(q,alternates,name="other_caps",collect=False)
    a=[]
    for tag in ("accounts","extra_fee","lag_one","strict","other_caps"):
        d=read(tag+"_summary");a.append(d[d.scope=="all"].assign(case=tag))
    save(pd.concat(a,ignore_index=True),"stress")


if __name__=="__main__":stress(Study())
