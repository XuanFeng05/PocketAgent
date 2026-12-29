"""End-to-end local reproduction. Each script has a separate interpreter and no downloader."""
from pathlib import Path
import argparse,os,subprocess,sys
HERE=Path(__file__).resolve().parent
STEPS=("test_increment","increment_data","snapshot_states","slow_frames","context_states","library_states",
       "freeze_catalog","effects","event_study","trade_clock","factor_replay","sell_exit","stress",
       "rank_check","turn_check","increment_checks","mechanism","last_pair","concentration","split_lift",
       "verify_increment","signal_inspector","catalog_report")


def run_all():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true")
    group.add_argument("--render",action="store_true")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--browser",action="store_true")
    args=parser.parse_args()
    jobs=(STEPS[0],*STEPS[-3:]) if args.verify else STEPS[-1:] if args.render else STEPS
    if args.list:print("\n".join(jobs));return
    if not __debug__:raise SystemExit("Assertions must be enabled")
    for i,entry in enumerate(jobs,1):
        print(f"{i} / {len(jobs)} {entry}",flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/(entry+".py"))],cwd=HERE.parents[1],check=True)
    if args.browser:
        env=os.environ.copy()
        cache=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        if cache.is_dir():env.setdefault("NODE_PATH",str(cache))
        subprocess.run(["node",str(HERE/"check_catalog.cjs")],env=env,cwd=HERE.parents[1],check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/factor_increment_20261127"):
        run_all()
