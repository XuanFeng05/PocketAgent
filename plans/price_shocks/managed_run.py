"""Allow the account to take the next available core entry after an actual sale."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from research_shocks import HERE,OUT,R,J,BASE,STAGED,PRIOR,PREVIOUS,PERIODS,sources,stats


def run(stage,a,b,label,model,omit="none",capital=100000):
    f,m,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    with TemporaryDirectory(dir=OUT) as tmp:
        file=Path(tmp)/"wallet.csv"
        subprocess.run([str(R/"runtime_layer/tmp/impulse_managed.exe"),str(f),str(m/"market.txt"),str(OUT/f"sellcal_{clock}.txt"),str(raw),
            str(OUT/f"bits_{clock}.bin"),a,b,str(file),model,omit,str(OUT/f"quantiles_{clock}.bin"),str(capital)],check=True)
        d=pd.read_csv(file,low_memory=False);d.to_parquet(OUT/f"{model}_{label}.parquet",index=False)
        if "trace" in model:pd.read_csv(str(file)+".events",low_memory=False).to_parquet(OUT/f"trace_{label}.parquet",index=False)
        return d


def regular(stage,model):
    a,b,y=PERIODS[stage];d=run(stage,a,b,stage,model)
    is_spring=model.startswith("spring")
    ref=pd.read_parquet(STAGED/f"{'spring' if is_spring else 'cls'}_{stage}.parquet",
        filters=[("rule","==","l_exit" if is_spring else "cluster126")]).set_index(["symbol","mode"]).sort_index()
    z=d[d.account=="base"].set_index(ref.index.names).sort_index()
    assert ref.index.equals(z.index)
    for c in ("nav","mdd","buys","sells","weight"):np.testing.assert_allclose(z[c],ref[c],rtol=1e-10,atol=1e-10)
    rows=stats(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=stats(d,stage,y,b,"inception")
    print(stage,model,flush=True);return rows


def annual(year,model):
    tag=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=year<=int(b[:4]))
    end=min(f"{year}-12-31",PERIODS[tag][1])
    d=run(tag,str(year),end,str(year),model+"_quick")
    return stats(d,str(year),1 if year<2026 else None,end,"inception")


def tests(model):
    a,b,y=PERIODS["main"];rows=[]
    for exc in ("2024","holidays"):
        d=run("main",a,b,"omit_"+exc,model+"_quick",exc)
        rows.extend([dict(omitted=exc,**r) for r in stats(d,"main",y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/f"{model}_omissions.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for C in (10000,30000,100000,500000):
        d=pd.read_parquet(OUT/f"{model}_main.parquet",filters=[("mode","==",3)]) if C==100000 else run("main",a,b,"capital"+str(C),model+"_quick",capital=C)
        rows.extend([dict(capital=C,**r) for r in stats(d,"main",y,b,"inception")])
    pd.DataFrame(rows).to_csv(HERE/f"{model}_capital.csv",index=False,encoding="utf-8-sig")


def main():
    model=sys.argv[1] if len(sys.argv)>1 else "regular"
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(lambda y:annual(y,model),range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/f"{model}_years.csv",index=False,encoding="utf-8-sig")
    elif "--tests" in sys.argv:tests(model)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(lambda tag:regular(tag,model),["main","early","old","reserved","extension","lifetime"]) for r in g]
        pd.DataFrame(rows).to_csv(HERE/f"{model}_results.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
