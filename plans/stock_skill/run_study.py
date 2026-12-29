"""Local-only study runner. The default lists steps without modifying any outputs."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPORT=ROOT/"runtime_layer"/"reports"/"stock_skill_20261127"
STAGES={
    "archive":["preserve"],
    "model":["build_features","skill_model"],
    "alerts":["selection","standalone","alert_review","own_history","within_stock","delta"],
    "positions":["accounts","sensitivity","time_control","calendar_control","continuous"],
    "history":["old_window","pulse","reentry","recovery_audit","risk_check","recovery_control","price_guard"],
    "stocks":["viewer_data"],
    "checks":["test_stock_skill","verify_study"],
    "publish_local":["study_note","make_study"],
}


def run(names):
    sys.path.insert(0, str(ROOT))
    from app_layer.research_storage import study_command

    with study_command(REPORT):
        for phase in names:
            for step in STAGES[phase]:
                print(phase,step,flush=True)
                subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/(step+".py"))],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group()
    g.add_argument("--rebuild",action="store_true",help="Regenerate the study with existing on-disk inputs")
    g.add_argument("--only",choices=list(STAGES),help="Run just one stage, using earlier outputs")
    g.add_argument("--from-stage",choices=list(STAGES),help="Run a stage and all following stages")
    args=parser.parse_args()
    keys=list(STAGES)
    if args.rebuild:run(keys)
    elif args.only:run([args.only])
    elif args.from_stage:run(keys[keys.index(args.from_stage):])
    else:
        print("Destination",REPORT)
        for k,v in STAGES.items():print(k," ".join(v))


if __name__=="__main__":main()
