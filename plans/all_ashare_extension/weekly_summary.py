"""Compare all cash/fill/return series of unchanged rules to the archived C++ run."""
import pandas as pd

from analyze import HERE
from summarize import metrics
from inputs import J, OUT, write_json


def main():
    periods, annual, comparisons = [], [], []
    for tag, old in [("early","historical"),("main","primary"),("early_reverse",None),("main_reverse","reverse")]:
        data = pd.read_csv(OUT / (tag + "_event_curves.csv"))
        if old:
            archive = pd.read_csv(J / (old + "_event_curves.csv"))
            old_rows = archive.loc[archive.strategy.isin(["triple_full","triple_exit_off"])]
            new_rows = data.loc[data.strategy.isin(["triple_full","triple_exit_off"])]
            pd.testing.assert_frame_equal(old_rows.reset_index(drop=True),new_rows.reset_index(drop=True),
                                          check_exact=True,check_dtype=False)
            comparisons.append({"tag":tag,"identical_control_rows":len(old_rows)})
        df = data[data.account=="shared5"]
        early = tag.startswith("early")
        spans = [("2014–2021","2014","2021-12-31",8)] if early else [
            ("2022–2025","2022","2025-12-31",4),("2023–2025","2023","2025-12-31",3),
            ("trailing3","2023-11-28","2026-11-27",3),("2026YTD","2026","2026-11-27",1),
            ("2022–2026YTD","2022","2026-11-27",(pd.Timestamp("2026-11-27")-pd.Timestamp("2021-12-31")).days/365.2425)]
        for keys, group in df.groupby(["strategy","bps","stress"]):
            attrs = dict(zip(["strategy","bps","stress"],keys))
            attrs["priority"] = "reverse" if tag.endswith("_reverse") else "original"
            years = sorted(group.date.str[:4].unique())
            for label, start, end, length in spans + [(y,y,y+"-12-31",1) for y in years]:
                g=group[group.date.between(start,end)]
                previous=group.loc[group.date<start,"nav"]
                base=previous.iloc[-1] if len(previous) else 1.
                m=metrics(g,base,length)
                if label in ("2026","2026YTD"):
                    m.update(cagr=None,target=None)
                row={**attrs,"period":label,**m,"trading_days":int((g.fills>0).sum())}
                (annual if label in years else periods).append(row)
    pd.DataFrame(periods).to_csv(HERE/"weekly_period_results.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(annual).to_csv(HERE/"weekly_annual_results.csv",index=False,encoding="utf-8-sig")
    write_json(OUT/"weekly_checks.json",comparisons)
    s=pd.DataFrame(periods)
    print(s[(s.bps==10)&~s.stress.astype(bool)&s.period.isin(["2014–2021","2022–2025","trailing3","2026YTD"])&s.strategy.eq("triple_two_weak")][["period","priority","total_return","cagr","mdd","closed","fills","trading_days"]].round(4).to_string(index=False))
    print("Targets met:",len(s[s.target.eq(True)]),"control rows:",comparisons)


if __name__=="__main__":
    main()
