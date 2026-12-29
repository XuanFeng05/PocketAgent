"""Offline reproduction driver. No downloader, credentials, or account integration."""
from pathlib import Path
import argparse
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"runtime_layer/reports/breadth_entries_20261127"
STAGES={
    "archive":["archive.py","market.py"],
    "current":["overview.py","cross.py","dense.py","panels.py"],
    "older":["overview.py --old","cross.py --old","dense.py --old","panels.py --old"],
    "economics":["risk.py","delay.py","style.py","ablation.py","horizon_curve.py","risk_filter.py","orders.py","minutes.py","excursions.py"],
    "uncertainty":["inference.py","resilience.py","persistence.py","bootstrap_clock.py"],
    "universe":["split_universe.py --build","definitions.py","same_stock.py","transfer.py"],
    "learning":["online.py --bootstrap","probability.py"],
    "path_sampling":["dispersion.py","dispersion.py --aux","watchlists.py","shortlists.py"],
    "ledger":["lookup.py","audit_raw.py","audit_raw.py --all"],
    "snapshots":["snapshot_audit.py","snapshot_audit.py --extended"],
    "breadth":["internals.py --wire","climate.py","internal_transfer.py"],
    "influence":["influence.py","when.py"],
    "uncertainty_joint":["joint.py","overlay_resample.py"],
    "report":["comparison.py","verify.py --final","report.py"],
}
RESUME={"dense.py","bootstrap_clock.py","online.py","snapshot_audit.py","split_universe.py","dispersion.py","transfer.py","shortlists.py"}
RESUME.update({"joint.py","overlay_resample.py","internal_transfer.py","climate.py"})


def execute(command,resume):
    script,*args=shlex.split(command)
    if resume and script in RESUME:args.append("--resume")
    print(script,*args,flush=True)
    subprocess.run([sys.executable,"-B","-X","utf8","-W","ignore::DeprecationWarning",
                    str(HERE/script),*args],cwd=ROOT,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,epilog="Use --resume only for an interrupted run on identical inputs. "
        "Stages replace their generated research outputs inside "+str(OUT))
    p.add_argument("stages",nargs="+",choices=["all",*STAGES])
    p.add_argument("--resume",action="store_true",help="skip already generated chunks for unchanged inputs")
    p.add_argument("--list",action="store_true",help="only print the requested execution order")
    args=p.parse_args()
    for k in (STAGES if "all" in args.stages else args.stages):
        for step in STAGES[k]:
            if args.list:print(k,step)
            else:execute(step,args.resume)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        main()
