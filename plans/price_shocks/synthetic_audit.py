from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd
from shocks import HERE,OUT,R,dump


def main():
    ds=pd.bdate_range("2022-01-03",periods=111)
    # Use an evaluation date outside the pre-registered holiday exclusion.
    a=100;n=3
    panel=np.tile(np.array([100.,101.,99.,100.,1000.]),(len(ds),n,1))
    panel[a+1,0]=[103,106,100,102,1000] # auction missed, patient order buys at 102
    panel[a+1,1]=[100,101,90,95,1000]   # entry-day stop: no same-day liquidation
    panel[a+2,1]=[85,85,85,85,1000]     # next open locked down
    panel[a+3,1]=[80,84,79,81,1000]     # first sellable opening
    panel[a+1,2]=[100,107,98,106,1000]  # strictly crosses conditional-limit band
    panel[a+2,2]=[110,112,108,111,1000]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        f=Path(tmp);(f/"names.txt").write_text("000001.SZ\n000002.SZ\n000003.SZ\n")
        np.ascontiguousarray(panel,dtype="<f8").tofile(f/"bars.bin")
        np.ascontiguousarray(panel[:,:,0],dtype="<f8").tofile(f/"raw")
        flags=np.zeros((len(ds),n),dtype="<u4");flags[a,:]=1;flags.tofile(f/"flags")
        intra=np.zeros_like(flags);intra[a+1,2]=2;intra.tofile(f/"intra")
        cl=pd.DataFrame(np.zeros((len(ds),12),int));cl.insert(0,"date",ds.strftime("%Y-%m-%d"));cl.to_csv(f/"m",sep=" ",index=False)
        pd.DataFrame(dict(date=ds.strftime("%Y-%m-%d"),action=0,signals=0,market=1,allocation=1)).to_csv(f/"c",sep=" ",index=False)
        def run(label,signal):
            output=f/(label+".csv")
            subprocess.run([str(R/"runtime_layer/tmp/impulse.exe"),str(f),str(f/"m"),str(f/"c"),str(f/"raw"),str(f/signal),
                str(ds[a].date()),str(ds[-1].date()),str(output),label,"none","100000"],check=True)
            return pd.read_csv(output).set_index(["symbol","rule","account","mode"])
        x=run("all","flags");z=run("intra","intra")
        assert x.loc[("000001.SZ","volume5","alone",3)].buys==0
        assert x.loc[("000001.SZ","day_limit","alone",3)].buys==1
        def end(cap,entry,exit):
            q=int(100000/(cap*1.001*100))*100
            return (100000-q*entry-max(5.,q*entry*.001)+q*exit-max(5.,q*exit*.001))/100000
        err1=abs(x.loc[("000002.SZ","risk20","alone",3)].nav-end(102.,100.,80.))
        err2=abs(z.loc[("000003.SZ","near5","alone",3)].nav-end(106.05,106.05,110.))
        assert max(err1,err2)<1e-12,(err1,err2)
    dump(HERE/"synthetic_checks.json",dict(funded_cases=4,max_error=max(err1,err2)))
    print("Four OHLC path and T+1 boundary cases passed.")


if __name__=="__main__":main()
