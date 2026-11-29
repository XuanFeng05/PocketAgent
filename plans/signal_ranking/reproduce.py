"""Rebuild the offline test using the PocketAgent environment and MSVC x64 developer shell."""
import subprocess
import sys
from pathlib import Path
from events import HERE,OUT,PRIOR,J,R,dump,sha


def py(name):
    subprocess.run([sys.executable,"-u",str(HERE/(name+".py"))],cwd=R,check=True)


def main():
    tmp=R/"runtime_layer/tmp";tmp.mkdir(exist_ok=True)
    for name in ["events","models","followup"]:py(name)
    exe=tmp/"rank_ml.exe"
    subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(HERE/"replay.cpp"),
                    "/Fo"+str(tmp/"rank_ml.obj"),"/Fe"+str(exe)],cwd=R,check=True)
    for start,tag in [("2017-01-01","continuous"),("2022-01-01","main")]:
        subprocess.run([str(exe),str(J),start,"2026-11-27",tag,str(OUT/"all_orders.txt")],check=True)
    for name in ["assess","verify","diagnosis","blind","transfer","audit_learning"]:py(name)
    subprocess.run(["powershell.exe","-NoProfile","-File",str(HERE/"figure.ps1"),"-Curve",str(OUT/"main_curve.csv"),
                    "-OutputImage",str(HERE/"nav.png")],check=True)
    files=sorted(HERE.glob("*.csv"))
    dump(HERE/"result_hashes.json",{p.name:sha(p) for p in [*files,HERE/"checks.json",HERE/"transfer_checks.json",HERE/"forward_freeze.json"]})
    print("Reproduced",len(files),"tables and frozen paper configuration.")


if __name__=="__main__":main()
