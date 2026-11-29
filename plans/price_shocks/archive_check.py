"""Separate the vintage universe difference from the one close-to-close panic-date disagreement."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import pandas as pd
from shocks import HERE,OUT,R,J,BASE,STAGED,PREVIOUS,sources,load

def test(stage,donor,all_context):
    f,market,clock=sources(stage);_,other,dc=sources(donor)
    cal=pd.read_csv(OUT/f"sellcal_{clock}.txt",sep=" ").set_index("date")
    climate=pd.read_csv(market/"market.txt",sep=" ").set_index("date")
    c1=pd.read_csv(OUT/f"sellcal_{dc}.txt",sep=" ").set_index("date")
    m1=pd.read_csv(other/"market.txt",sep=" ").set_index("date")
    common=cal.index.intersection(c1.index)
    if all_context:
        # Keep the prefix but use the donor index normalized to the same level at the seam.
        value=cal.at[common[0],"index"]/c1.at[common[0],"index"]
        cal.loc[common]=c1.loc[common].to_numpy()
        cal.loc[common,"index"]*=value
        climate.loc[common]=m1.loc[common].to_numpy()
    else:
        start="2025-02-28";nextday=cal.index[cal.index.get_loc(start)+1]
        climate.at[start,"wash"]=m1.at[start,"wash"]
        cal.at[nextday,"l_panic"]=c1.at[nextday,"l_panic"]
    raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    with TemporaryDirectory(dir=OUT) as tmp:
        p=Path(tmp);climate.to_csv(p/"market",sep=" ");cal.to_csv(p/"calendar",sep=" ")
        subprocess.run([str(R/"runtime_layer/tmp/impulse_managed.exe"),str(f),str(p/"market"),str(p/"calendar"),str(raw),
           str(OUT/f"bits_{clock}.bin"),"2022","2025-12-31",str(p/"result"),"spring_gap_roll_quick","none",
           str(OUT/f"quantiles_{clock}.bin"),"100000"],check=True)
        return pd.read_csv(p/"result").query("rule=='volume_gap100' and ready==1").set_index("symbol")


def main():
    src={}
    for k,path in [("main",OUT/"spring_gap_main.parquet"),("lifetime",OUT/"spring_gap_roll_quick_window_2022.parquet")]:
        src[k]=pd.read_parquet(path,filters=[("rule","==","volume_gap100"),("mode","==",3),("ready","==",1)]).set_index("symbol")
    common=src["main"].index.intersection(src["lifetime"].index);missing=src["main"].index.difference(common)
    sy,ds,pan=load(BASE/"lifetime");indices=pd.Index(sy).get_indexer(missing)
    assert (pan["flags"][indices,ds.get_loc("2022-01-04")]==2).all()
    rows=[]
    for tag,donor in [("main","lifetime"),("lifetime","main")]:
        for label,z in [("native",src[tag]),("one_panic_swapped",test(tag,donor,False)),("shared_context",test(tag,donor,True))]:
            x=z.loc[common];other=src[donor].loc[common]
            err=(x.nav-other.nav).abs()
            rows.append(dict(panel=tag,context=label,all_ready=len(z),common=len(x),cagr=x.nav.median()**.25-1,mdd=x.mdd.median(),
                  joint=int(((x.nav>1.2**4)&(x.mdd<=.15)).sum()),different_nav=(err>1e-8).sum(),max_difference=err.max()))
    pd.DataFrame(rows).to_csv(HERE/"panel_check.csv",index=False,encoding="utf-8-sig")
    dates=["2025-02-28"]
    for k,climate in [("main",BASE),("lifetime",BASE/"lifetime")]:
        s=pd.read_csv(climate/"market.txt",sep=" ").set_index("date").loc[dates]
        print(k,s[["rising","ew_return","wash"]].to_string())
    print(pd.DataFrame(rows).round(6).to_string(index=False))

if __name__=="__main__":main()
