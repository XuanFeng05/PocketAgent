from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from market import OUT,J,R,HERE
from old_data import HIST
from pairs import CASES
from run import tables

def main():
    def run(item):
        name,(a,b,y)=item;folder=HIST if name=="old" else (OUT/"reserved" if name=="reserved" else J/"all")
        src=folder if name in ("old","reserved") else OUT
        f=OUT/f"density_{name}.csv"
        subprocess.run([str(R/"runtime_layer/tmp/universal_wallet.exe"),str(folder),str(folder/"bars.bin"),str(src/"market.txt"),
                        str(src/"pair_days.txt"),str(src/"entry_filter.bin"),a,b,str(f),"density"],check=True)
        d=pd.read_csv(f,low_memory=False);d.to_parquet(OUT/f"density_{name}.parquet",index=False)
        ref=pd.read_parquet(OUT/f"wallet_{name}.parquet");z=d[d.rule=="extreme_post10"].reset_index(drop=True)
        expected=ref[ref.rule=="post10_wallet"].reset_index(drop=True)
        for field in ("nav","mdd","buys","sells","exposed"):np.testing.assert_allclose(z[field],expected[field],atol=1e-12)
        hold=pd.read_parquet(OUT/f"{name}.parquet").query("rule=='hold'")
        return tables(pd.concat([d,hold]),name,y)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for group in pool.map(run,{**CASES,"reserved":("1997","2003-12-31",7)}.items()) for r in group]
    s=pd.DataFrame(rows);s.to_csv(HERE/"frequency.csv",index=False,encoding="utf-8-sig")
    print(s[s.rule.str.endswith("post10")&s["sample"].eq("inception")&s["mode"].eq(0)].pivot(index="rule",columns="period",values="positive_rate").round(3).to_string())

if __name__=="__main__":main()
