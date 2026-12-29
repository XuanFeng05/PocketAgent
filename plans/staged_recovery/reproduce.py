"""Offline end-to-end study. Run in an x64 Visual Studio developer shell, using the existing PocketAgent archive."""
import subprocess
import sys
from study_stage import HERE,R,OUT


def _replay(storage):
    tmp=R/"runtime_layer/tmp";tmp.mkdir(exist_ok=True)
    subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(HERE/"staged.cpp"),
                    "/Fo"+str(storage.compiler_object(tmp/"stage_reclaim.obj")),"/Fe"+str(tmp/"stage_reclaim.exe")],cwd=R,check=True)
    jobs=[("study_stage",[]),("study_stage",["--year"]),("study_stage",["--tests"]),("landmark",[]),("past_event",[])]
    for gu in ([],["--guard"]):
        for op in ([],["--year"],["--tests"]):jobs.append(("history_run",gu+op))
    for op in (["--prepare"],[],["--year"],["--tests"]):jobs.append(("risk_frequency",op))
    for op in (["--prepare"],[],["--year"],["--tests"],["--placebo"]):jobs.append(("cluster_checks",op))
    for op in ([],["--year"],["--tests"]):jobs.append(("spring_review",op))
    jobs.extend((n,[]) for n in ("staged_audit","extra_audits","paper_audit","attribution","decision","verify_stage"))
    for name,opts in jobs:
        print(name,*opts,flush=True);subprocess.run([sys.executable,"-B","-u",str(HERE/(name+".py")),*opts],cwd=R,check=True)


def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
