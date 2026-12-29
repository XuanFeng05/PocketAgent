"""Offline replay in the x64 Visual Studio developer shell after the earlier local studies."""
import subprocess
import sys
from peer_data import HERE,OUT,BASE,R,J


def command(args):
    subprocess.run(list(map(str,args)),cwd=R,check=True)


def _replay(storage):
    tmp=R/"runtime_layer/tmp";tmp.mkdir(exist_ok=True)
    for src,exe in [(HERE/"peer.cpp","peer_book"),(HERE/"size.cpp","peer_size"),(HERE/"price.cpp","peer_price"),
                    (HERE.parent/"ordinary_pullbacks/pullback.cpp","peer_legacy_check")]:
        command(["cl","/nologo","/O2","/EHsc","/std:c++17",src,"/Fo"+str(storage.compiler_object(tmp/(exe+".obj"))),"/Fe"+str(tmp/(exe+".exe"))])
    jobs=[("peer_data",[]),("run_peer",[]),("run_peer",["--annual"]),("matched",[]),
          ("run_peer",["--matched"]),("matched",["--sensitivity"]),("peer_audit",[]),
          ("selloff",["--prepare"]),("selloff",[]),("selloff",["--matched"]),("selloff",["--annual"]),
          ("sync_exits",[]),("dynamic",[]),("sale_audit",[]),("sizing",[]),("audit_size",[]),
          ("leg_checks",[]),("price_risk",[]),("audit_size",["--price"]),("lookup",[])]
    for job,args in jobs:
        print(job,*args,flush=True);command([sys.executable,"-B","-u",HERE/(job+".py"),*args])
    command([tmp/"peer_legacy_check.exe",J/"all",BASE/"market.txt",OUT/"days_present.txt","2022","2025-12-31",
             OUT/"legacy_main.csv",OUT/"legacy_events.csv","none","all"])
    command([sys.executable,"-B",HERE/"verify.py"])


def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
