"""Rerun all 318 early-period books with post-cutoff price, signal and eligibility data removed."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from data import J,OUT,R,dump,loadpan,sha


def copy_bytes(source,dest,count):
    with source.open("rb") as fin,dest.open("wb") as fout:
        while count:
            b=fin.read(min(count,2**20))
            if not b:raise ValueError("Unexpected end of input")
            fout.write(b);count-=len(b)


def main():
    sy,dates,_=loadpan("all");cut=dates.get_loc("2021-12-31");n=len(sy);report={}
    with tempfile.TemporaryDirectory(prefix="bounded_input_",dir=OUT) as temp:
        base=Path(temp);wire=base/"all";analysis=base/"indicator_selection"
        wire.mkdir();analysis.mkdir()
        shutil.copyfile(J/"all/names.txt",wire/"names.txt")
        copy_bytes(J/"all/bars.bin",wire/"bars.bin",(cut+1)*n*5*8)
        copy_bytes(OUT/"raw_open.bin",analysis/"raw_open.bin",(cut+1)*n*8)
        shutil.copyfile(OUT/"prefix_signals.bin",analysis/"full_signals.bin")
        with (OUT/"sessions.txt").open() as a,(analysis/"sessions.txt").open("w") as b:
            for i,line in enumerate(a):
                if i>cut:break
                b.write(line)
        with (OUT/"lists.txt").open() as a,(analysis/"lists.txt").open("w") as b:
            for line in a:
                if int(line.split(" ",1)[0])<cut:b.write(line)
        subprocess.run([str(R/"runtime_layer/tmp/selection_port.exe"),str(base),"2014-01-01","2021-12-31","prefix"],check=True)
        for suffix in ("curve","fills"):
            old=OUT/f"early_{suffix}.csv";trimmed=analysis/f"prefix_{suffix}.csv"
            assert sha(old)==sha(trimmed),suffix
            report[suffix+"_identical_sha256"]=sha(old)
    dump(OUT/"portfolio_prefix.json",report);print(report)


if __name__=="__main__":main()
