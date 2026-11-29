from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import pandas as pd
from research_shocks import HERE,OUT,R,J,STAGED,PRIOR,PREVIOUS,PERIODS,sources,stats,check_incumbent
import subprocess


def run(stage,start,end,label,omit="none"):
    f,m,clock=sources(stage);raw=J/"indicator_selection/raw_open.bin" if clock=="present" else PREVIOUS/f"raw_{clock}.bin"
    with TemporaryDirectory(dir=OUT) as folder:
        file=Path(folder)/"books.csv"
        subprocess.run([str(R/"runtime_layer/tmp/impulse_sell.exe"),str(f),str(m/"market.txt"),str(OUT/f"calendar_{clock}.txt"),
            str(raw),str(OUT/f"bits_{clock}.bin"),start,end,str(file),omit],check=True)
        d=pd.read_csv(file,low_memory=False);d.to_parquet(OUT/f"sell_{label}.parquet",index=False);return d


def regular(stage):
    a,b,y=PERIODS[stage];d=run(stage,a,b,stage)
    check_incumbent(d,stage)
    rows=stats(d,stage,y,b,"observed")
    if stage!="lifetime":rows+=stats(d,stage,y,b,"inception")
    print(stage,flush=True);return rows


def year(y):
    tag=next(k for k,(a,b,_) in PERIODS.items() if k!="lifetime" and int(a)<=y<=int(b[:4]))
    end=min(PERIODS[tag][1],f"{y}-12-31");d=run(tag,str(y),end,str(y))
    return stats(d[d["mode"]==3],str(y),None if y==2026 else 1,end,"inception")


def main():
    if "--annual" in sys.argv:
        with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(year,range(1997,2027)) for r in g]
        pd.DataFrame(rows).to_csv(HERE/"sell_years.csv",index=False,encoding="utf-8-sig");return
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(regular,["main","extension","early","old","reserved","lifetime"]) for r in g]
    pd.DataFrame(rows).to_csv(HERE/"sell_results.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for exc in ("2024","holidays"):
        d=run("main","2022","2025-12-31","omit"+exc,exc)
        rows.extend([dict(omitted=exc,**r) for r in stats(d[d["mode"]==3],"main",4,"2025-12-31","inception")])
    pd.DataFrame(rows).to_csv(HERE/"sell_omissions.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":main()
