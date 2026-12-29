"""Offline market attribution workflow. No fetch, installation or execution on an account."""
from pathlib import Path
import sys,os,subprocess,argparse
HERE=Path(__file__).resolve().parent
STEPS=("test_market_attribution","timing_data","benchmarks","match_universe","attribution",
       "market_gates","gate_replay","cash_clock","capital_split","capacity","sample_five","wait_entry",
       "robustness","pacing","index_checks","replications","placebo","session_risk","verify_time","make_report")


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--render",action="store_true")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--browser",action="store_true")
    args=parser.parse_args()
    steps=(STEPS[0],*STEPS[-2:]) if args.verify else STEPS[-1:] if args.render else STEPS
    if args.list:print("\n".join(steps));return
    if not __debug__:raise SystemExit("Assertions must be enabled")
    for j,name in enumerate(steps,1):
        print(j,len(steps),name,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/(name+".py"))],cwd=HERE.parents[1],check=True)
    if args.browser:
        env=os.environ.copy()
        lib=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        if lib.is_dir():env.setdefault("NODE_PATH",str(lib))
        subprocess.run(["node",str(HERE/"check_timing.cjs")],cwd=HERE.parents[1],env=env,check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/market_attribution_20261127"):
        main()
