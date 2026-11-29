from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import subprocess
from run import tables
from pairs import CASES
from old_data import HIST,load
from market import OUT,J,R,HERE,loadpan
from data import DATA


def wire(archive=None):
    for old in ((True,) if archive is not None else (False,True)):
        destination=(archive or HIST) if old else OUT
        names,dates,p=load(destination) if old else loadpan("all")
        ok=p["volume"]>0
        allowed=np.zeros(ok.shape,dtype="u1")
        manifest=pd.read_csv(J/"universe.csv").set_index("symbol")
        if not old:raw=np.load(J/"indicator_selection/raw_open.npy",mmap_mode="r")
        for j,s in enumerate(names):
            if old:
                f=pd.read_parquet(DATA/manifest.at[s,"source"],columns=["datetime","close"]).set_index("datetime")
                last=f.close.reindex(dates).to_numpy()
            else:last=raw[j]*p["close"][j]/p["open"][j]
            cs=np.r_[0,ok[j].cumsum()]
            allowed[j,20:]=(last[19:-1]>=3)&((cs[20:-1]-cs[:-21])>=18)
        allowed.T.tofile(destination/"entry_filter.bin")


def go(name,a,b,tag=None):
    old=name=="old" or (tag and tag.startswith("historical"));folder=HIST if old else J/"all";d=HIST if old else OUT
    output=OUT/("wallet_"+(tag or name)+".csv")
    subprocess.run([str(R/"runtime_layer/tmp/universal_wallet.exe"),str(folder),str(folder/"bars.bin"),str(d/"market.txt"),
                   str(d/"pair_days.txt"),str(d/"entry_filter.bin"),a,b,str(output)],check=True)
    return pd.read_csv(output,dtype={"lockdate":"string"})


def main():
    wire()
    def run(case):
        name,(a,b,y)=case;s=go(name,a,b);s.to_parquet(OUT/f"wallet_{name}.parquet",index=False)
        hold=pd.read_parquet(OUT/f"{name}.parquet").query('rule=="hold"')
        return tables(pd.concat([s,hold]),name,y)
    with ThreadPoolExecutor(max_workers=2) as pool:data=[r for group in pool.map(run,CASES.items()) for r in group]
    d=pd.DataFrame(data);d.to_csv(HERE/"wallet_summary.csv",index=False,encoding="utf-8-sig")
    print(d[d.rule.str.endswith("wallet")&d["mode"].eq(0)&d["sample"].eq("inception")][["period","rule","positive_rate","median","median_cagr","median_mdd","worst"]].round(4).to_string(index=False))


if __name__=="__main__":main()
