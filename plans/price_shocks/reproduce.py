"""Offline replay on Windows using the existing PocketAgent archive and x64 MSVC."""
import subprocess
import sys
from shocks import HERE,R,OUT


def _replay(storage):
    tmp=R/"runtime_layer/tmp";tmp.mkdir(exist_ok=True)
    for file,exe in [("impulse","impulse"),("sell","impulse_sell"),("managed","impulse_managed")]:
        subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(HERE/(file+".cpp")),
                        "/Fo"+str(storage.compiler_object(tmp/(exe+".obj"))),"/Fe"+str(tmp/(exe+".exe"))],cwd=R,check=True)
    jobs=[("shocks",[]),("research_shocks",[]),("research_shocks",["--random"]),("research_shocks",["--annual"]),("research_shocks",["--omit"])]
    for build,option in [("intraday_signals","--intra"),("anchors","--anchor")]:
        jobs.append((build,[]))
        for extra in ([],["--annual"],["--omit"]):jobs.append(("research_shocks",[option,*extra]))
    jobs.extend([("event_path",[]),("minutes",[]),("feature_audit",[]),("levels",[]),
                 ("exit_study",[]),("exit_study",["--annual"])])
    for model in ["regular","regular_frozen","spring","regular_follow","spring_follow","regular_gap","spring_gap"]:
        jobs.append(("managed_run",[model]))
    for model in ["regular","spring","spring_gap"]:jobs.append(("managed_run",[model,"--annual"]))
    for model in ["regular","spring","spring_follow","spring_gap"]:jobs.append(("managed_run",[model,"--tests"]))
    jobs.extend((name,[]) for name in ("exit_attribution","rolling","execution_audit","synthetic_audit","robustness","synthesis","archive_check","verify"))
    for job,options in jobs:
        print(job,*options,flush=True);subprocess.run([sys.executable,"-B","-u",str(HERE/(job+".py")),*options],cwd=R,check=True)


def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
