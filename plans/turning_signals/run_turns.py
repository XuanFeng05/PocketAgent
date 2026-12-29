"""Offline entrypoint. This folder contains no quote or dependency downloader."""
from pathlib import Path
import argparse
import subprocess
import sys
import time
import os

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PREP=["turns","landmarks","prompts","select_turns","tune_repeat","matched_runs --seed","long_watch"]
ANALYSIS=["pairing","turn_coverage","direction","chance_windows","matched_runs","run_controls",
          "realtime","ordinal","priority","reach_curve","dense_buys","actual_waves","pack_book"]
CHECKS=["audit_turns","build_review","verify_results"]
VIEW=["build_review"]
BROWSER=["snapshots.cjs","check_review.cjs"]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--list",action="store_true")
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument("--verify",action="store_true",help="Check completed output and rebuild its HTML and CSV files")
    modes.add_argument("--render",action="store_true",help="Only refresh the HTML and CSV files")
    ap.add_argument("--browser",action="store_true",help="Also run local Edge tests and export PNGs")
    args=ap.parse_args()
    if not __debug__:raise SystemExit("Assertions must remain enabled")
    tasks=CHECKS if args.verify else VIEW if args.render else PREP+ANALYSIS+CHECKS
    if args.browser:tasks=tasks+BROWSER
    if args.list:
        print("\n".join(tasks));return
    start=time.monotonic()
    for i,task in enumerate(tasks):
        name,*options=task.split()
        env=os.environ.copy()
        if name.endswith(".cjs"):
            module=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
            if module.is_dir():env.setdefault("NODE_PATH",str(module))
            cmd=["node",str(HERE/name)]
        else:
            cmd=[sys.executable,"-B","-X","utf8","-W","ignore::DeprecationWarning",
                 str(HERE/(name+".py")),*options]
        print(f"{i+1}/{len(tasks)}  {task}",flush=True)
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)
    print(f"Finished in {time.monotonic()-start:.1f} seconds",flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from app_layer.research_storage import study_command

    with study_command(ROOT / "runtime_layer/reports/turning_signals_20261127"):
        main()
