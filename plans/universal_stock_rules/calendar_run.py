from concurrent.futures import ThreadPoolExecutor
import subprocess
import pandas as pd
from market import HERE,J,R,OUT
from old_data import HIST
from run import WINDOWS,tables

def main():
    def run(job):
        name,(start,end,years)=job
        pre=OUT/f"cal_{name}";old=name=="old";folder=HIST if old else J/"all";cal=HIST if old else OUT
        subprocess.run([str(R/"runtime_layer/tmp/holiday_rules.exe"),str(folder),str(folder/"bars.bin"),str(cal/"holiday.txt"),start,end,str(pre)+".csv"],check=True)
        d=pd.read_csv(str(pre)+".csv");d.to_parquet(str(pre)+".parquet",index=False)
        base=pd.read_parquet(OUT/(name+".parquet"));d=pd.concat([d,base[base.rule=="hold"]],ignore_index=True)
        return tables(d,name,years)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for x in pool.map(run,{**WINDOWS,"old":("2004","2013-12-31",10)}.items()) for r in x]
    s=pd.DataFrame(rows);s.to_csv(HERE/"calendar_summary.csv",index=False,encoding="utf-8-sig")
    print(s[s.rule.isin(["spring","national","both","both_half","month_edge"])&s["mode"].eq(0)&s["sample"].eq("inception")].pivot(index="rule",columns="period",values="positive_rate").round(3).to_string())


if __name__=="__main__":main()
