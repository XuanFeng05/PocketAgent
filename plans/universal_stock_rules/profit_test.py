from concurrent.futures import ThreadPoolExecutor
import subprocess
import pandas as pd
import numpy as np
from market import HERE,OUT,R,J
from old_data import HIST
from pairs import CASES
from run import tables


def main():
    def go(case):
        name,(a,b,y)=case;folder=HIST if name=="old" else OUT/"reserved" if name=="reserved" else J/"all";src=folder if name in ("old","reserved") else OUT
        dest=OUT/f"profit_{name}.csv"
        subprocess.run([str(R/"runtime_layer/tmp/universal_profit.exe"),str(folder),str(folder/"bars.bin"),str(src/"market.txt"),str(src/"pair_days.txt"),a,b,str(dest)],check=True)
        d=pd.read_csv(dest);d.to_parquet(OUT/f"profit_{name}.parquet",index=False)
        pair=pd.read_parquet(OUT/f"pair_{name}.parquet");wa=pd.read_parquet(OUT/f"wallet_{name}.parquet")
        for rule,ref,original in [("post10",pair,"post10"),("wash_target",pair,"wash_target"),("wallet",wa,"post10_wallet"),("pair_post10",pair,"pair_post10")]:
            z=d[d.rule==rule].reset_index(drop=True);v=ref[ref.rule==original].reset_index(drop=True)
            for key in ("buys","sells","nav","mdd","exposed"):
                np.testing.assert_allclose(z[key],v[key],atol=1e-10,err_msg=str((name,rule,key)))
        hold=pd.read_parquet(OUT/f"{name}.parquet").query("rule=='hold'")
        return tables(pd.concat([d,hold]),name,y)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for block in pool.map(go,{**CASES,"reserved":("1997","2003-12-31",7)}.items()) for r in block]
    s=pd.DataFrame(rows);s.to_csv(HERE/"profit_exits.csv",index=False,encoding="utf-8-sig")
    print(s[s.rule.isin(["pair_two_runners","wallet_two_runners","pair_post10"])&s["mode"].eq(0)&s["sample"].eq("inception")].pivot(index="rule",columns="period",values="positive_rate").round(3).to_string())


if __name__=="__main__":main()
