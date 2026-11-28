"""Change only hard-price exits while preserving eligibility, technical signals and fixed costs."""
import subprocess
import pandas as pd

from data import HERE,J,OUT,R
from evaluate import subset


def main():
    rows=[]
    for label,a,b in [("early","2014-01-01","2021-12-31"),("main","2022-01-01","2026-11-27")]:
        dfs=[]
        for setting in ("control","check"):
            prefix=f"stops_{label}_{setting}"
            subprocess.run([str(R/"runtime_layer/tmp/selection_port.exe"),str(J),a,b,prefix,"--exit-"+setting],check=True)
            curve=pd.read_csv(OUT/f"{prefix}_curve.csv");logs=pd.read_csv(OUT/f"{prefix}_fills.csv");dfs.append(curve)
            if setting=="check":
                assert not logs.reason.isin(["intraday","gap","pending"]).any()
            for key,g in curve.groupby("policy"):
                spans=[("early",a,b,8)] if label=="early" else [("main",a,"2025-12-31",4),("extension","2026",b,None)]
                for period,start,end,years in spans:
                    rows.append(dict(period=period,policy=key,stops=("original" if setting=="control" else "removed"),
                                     **subset(g,start,end,years)))
        x,y=dfs
        pd.testing.assert_frame_equal(x[x.policy.str.startswith("dual_ma/")].reset_index(drop=True),
                                      y[y.policy.str.startswith("dual_ma/")].reset_index(drop=True),check_exact=True)
        base=pd.read_csv(OUT/f"{label}_curve.csv");keys=set(x.policy)&set(base.policy)
        keycols=["policy","date"]
        pd.testing.assert_frame_equal(x[x.policy.isin(keys)].sort_values(keycols).reset_index(drop=True),
                                      base[base.policy.isin(keys)].sort_values(keycols).reset_index(drop=True),check_exact=True)
    s=pd.DataFrame(rows);s.to_csv(HERE/"exit_ablation.csv",index=False,encoding="utf-8-sig")
    print(s[(s.period=="main") & s.policy.isin(["macd/low_vol/weekly/10","long_ma/low_vol/plain/10"])][["policy","stops","cagr","mdd","buys"]].round(4).to_string(index=False))


if __name__=="__main__":main()
