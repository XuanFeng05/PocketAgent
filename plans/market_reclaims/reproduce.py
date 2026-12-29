"""Offline end-to-end replay. Use the project Python in an x64 Visual Studio developer shell."""
import subprocess
import sys
from market_recovery import HERE,R,OUT


def _replay(storage):
    tmp=R/"runtime_layer/tmp";tmp.mkdir(exist_ok=True)
    for source,exe in [("book","market_reclaim"),("bound","reclaim_bound")]:
        subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(HERE/(source+".cpp")),
                        "/Fo"+str(storage.compiler_object(tmp/(exe+".obj"))),"/Fe"+str(tmp/(exe+".exe"))],cwd=R,check=True)
    jobs=[("market_recovery",[]),("research_run",[]),("research_run",["--annual"]),("events",[]),("bounds",[]),
          ("range_study",[]),("range_study",["--annual"]),("range_study",["--omissions"]),
          ("depth",[]),("depth",["--annual"]),("depth",["--omissions"]),
          ("failure",[]),("failure",["--annual"]),("failure",["--omit"]),
          ("final_study",[]),("final_study",["--year"]),("final_study",["--omit"]),("final_study",["--capital"]),
          ("final_study",["--year","--lots"]),("final_study",["--omit","--lots"]),("final_study",["--friction"]),("audit",[]),
          ("past_only",[]),("past_only",["--matched"]),("report_data",[]),("verify",[])]
    for job,arguments in jobs:
        print(job,*arguments,flush=True)
        subprocess.run([sys.executable,"-B","-u",str(HERE/(job+".py")),*arguments],cwd=R,check=True)


def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
