"""Offline research entry point (Windows x64 Developer PowerShell and existing market archive)."""
import subprocess
import sys
from research import HERE,R


def main():
    tmp=R/"runtime_layer/tmp";tmp.mkdir(exist_ok=True)
    for src,exe in [("pullback","ordinary_pullbacks"),("auction","ordinary_auction"),("horizon","ordinary_horizon")]:
        subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(HERE/(src+".cpp")),
                        "/Fo"+str(tmp/(exe+".obj")),"/Fe"+str(tmp/(exe+".exe"))],cwd=R,check=True)
    for script,opts in [("research",[]),("research",["--annual"]),("auction",[]),("auction",["--annual"]),
                        ("audit",[]),("regimes",[]),("exits",[]),("horizons",[]),("audit_horizons",[]),("verify",[])]:
        subprocess.run([sys.executable,"-u",str(HERE/(script+".py")),*opts],cwd=R,check=True)


if __name__=="__main__":main()
