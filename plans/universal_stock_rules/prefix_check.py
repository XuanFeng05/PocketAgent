"""Remove future quotes and reproduce the entire market signal prefix."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from market import HERE,OUT,loadpan,make,dump

def main():
    names,dates,p=loadpan("all");original=pd.read_csv(OUT/"market.txt",sep=" ");checks=[]
    for cutoff in ["2015-07-08","2020-02-03","2024-02-19","2026-11-23"]:
        t=dates.get_loc(cutoff)+1
        with tempfile.TemporaryDirectory(dir=OUT,prefix="cutoff_") as temp:
            f=Path(temp)/"market.txt";make(names,dates[:t],{k:v[:,:t] for k,v in p.items()},f)
            test=pd.read_csv(f,sep=" ");pd.testing.assert_frame_equal(original.iloc[:t],test,check_exact=True)
        checks.append(dict(through=cutoff,identical_days=t))
    dump(HERE/"prefix_checks.json",checks)
    print("Identical market signal prefixes",checks)

if __name__=="__main__":main()
