"""Outcome distribution by the underlying stock's own return (ex post diagnosis only)."""
import pandas as pd
import numpy as np
from pairs import CASES
from market import HERE,OUT

def main():
    rows=[]
    for tag in [*CASES,"reserved"]:
        rules=pd.read_parquet(OUT/f"pair_{tag}.parquet")
        base=pd.read_parquet(OUT/f"{tag}.parquet")
        b=base[base.rule.eq("hold")&base["mode"].eq(0)].set_index("symbol").nav-1
        for key in ["pair_post10","post10","wash_target"]:
            g=rules[rules.rule.eq(key)&rules["mode"].eq(0)&rules.start_ready.eq(1)].set_index("symbol").copy()
            g["hold"]=b.reindex(g.index)
            cond={"all":g.hold.notna(),"underlying_loss":g.hold<0,"underlying_gain":g.hold>=0,
                   "underlying_lost_30pct":g.hold<=-.30,"underlying_gained_30pct":g.hold>=.30}
            for group,mask in cond.items():
                s=g[mask]
                if len(s):
                    rows.append(dict(period=tag,rule=key,condition=group,n=len(s),wins=s.nav.gt(1+1e-10).sum(),positive_rate=s.nav.gt(1+1e-10).mean(),
                        outperformed=(s.nav-1>s.hold+1e-10).mean(),median_stock=s.hold.median(),median_strategy=s.nav.median()-1,
                        q10=s.nav.quantile(.1)-1,median_mdd=s.mdd.median()))
    s=pd.DataFrame(rows);s.to_csv(HERE/"underlying_conditions.csv",index=False,encoding="utf-8-sig")
    print(s.query("period=='main' and rule=='pair_post10'").round(4).to_string(index=False))

if __name__=="__main__":main()
