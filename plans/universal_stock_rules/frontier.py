"""All named rules, including alternatives, with explicit cross-period and strict universal criteria."""
import numpy as np
import pandas as pd
from market import HERE

def main():
    sources={"technical":["summary","older_summary","reserved_summary"],"calendar":["calendar_summary"],"two_clocks":["pair_summary","reserved_summary"],
             "wallet":["wallet_summary","reserved_summary"],"density":["frequency"],"exit":["profit_exits"]}
    rows=[]
    for family,files in sources.items():
        main=pd.read_csv(HERE/(files[0]+".csv"));allowed=set(main.rule)
        group=pd.concat([pd.read_csv(HERE/(f+".csv")) for f in files],ignore_index=True)
        group=group[group["mode"].eq(0)&group["sample"].eq("inception")&group.period.isin(["reserved","old","early","main","extension"])&group.rule.isin(allowed)]
        for name,z in group.groupby("rule"):
            z=z.drop_duplicates("period").set_index("period")
            if name.startswith("placebo"):continue
            # Calendar-only sensitivities were evaluated from 2004; do not silently compare them on fewer eras.
            trio=["old","early","main"]
            if not set(trio).issubset(z.index):continue
            sel=z.loc[trio];all_green=bool((sel.positive==sel.n).all())
            rows.append(dict(family=family,rule=name,each_positive_all_three=all_green,worst_breadth_2004_2025=sel.positive_rate.min(),
                min_typical_cagr=sel.median_cagr.min(),largest_median_dd=sel.median_mdd.max(),worst_single_return=sel.worst.min(),
                reserved_breadth=z.at["reserved","positive_rate"] if "reserved" in z.index else None,
                latest_breadth=z.at["extension","positive_rate"] if "extension" in z.index else None,
                latest_median=z.at["extension","median"] if "extension" in z.index else None))
    out=pd.DataFrame(rows);out.to_csv(HERE/"breadth_frontier.csv",index=False,encoding="utf-8-sig")
    print("strict all-stock successes",out.each_positive_all_three.sum(),"registered family rows",len(out))
if __name__=="__main__":main()
