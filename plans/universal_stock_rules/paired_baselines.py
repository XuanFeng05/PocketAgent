"""Same symbol, same inception, same fees: count return and drawdown improvements jointly."""
import pandas as pd
from market import HERE,OUT
from pairs import CASES

def main():
    rows=[]
    for stage in [*CASES,"reserved","lifetime"]:
        if stage=="lifetime":
            all_accounts=pd.read_parquet(OUT/"lifetime_stocks.parquet");c=all_accounts;baseline=all_accounts
        else:
            c=pd.read_parquet(OUT/f"pair_{stage}.parquet");baseline=pd.read_parquet(OUT/f"{stage}.parquet")
        for mode in [0,2]:
            g=c[c.rule.eq("pair_post10")&c["mode"].eq(mode)]
            for sample,z in [("observed",g[g.quoted>0]),("inception",g[g.start_ready==1])]:
                for other in ["hold","ma60","macd"]:
                    match=baseline[baseline.rule.eq(other)&baseline["mode"].eq(mode)]
                    d=z.merge(match[["symbol","nav","mdd"]],on="symbol",suffixes=("","_base"),validate="one_to_one")
                    more=d.nav>d.nav_base+1e-10;smaller=d.mdd<d.mdd_base-1e-10
                    rows.append(dict(period=stage,sample=sample,mode=mode,comparison=other,n=len(d),higher_return=int(more.sum()),
                             lower_dd=int(smaller.sum()),both=int((more&smaller).sum()),both_fraction=(more&smaller).mean(),
                             median_return_difference=(d.nav-d.nav_base).median(),median_dd_difference=(d.mdd-d.mdd_base).median()))
    df=pd.DataFrame(rows);df.to_csv(HERE/"paired_baselines.csv",index=False,encoding="utf-8-sig")
    print(df.query("period=='main' and mode==0 and sample=='inception'").round(3).to_string(index=False))

if __name__=="__main__":main()
