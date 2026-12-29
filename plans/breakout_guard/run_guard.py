"""Offline turnover and breakout study. Stages use a shared lifecycle scope."""
from pathlib import Path
import sys,os,argparse,subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from app_layer.research_storage import MODE_ENV,study_command

OUT=ROOT/"runtime_layer"/"reports"/"breakout_guard_20261127"
STAGES={
    "develop":[
        "guard_features.py dev","discovery.py","auction.py","policies.py","event_model.py","confirmation.py"
    ],
    "review":[
        "guard_features.py late early full","event_model.py --early",
        "evaluate_guard.py late","evaluate_guard.py early","evaluate_guard.py full",
        "evaluate_guard.py dev","evaluate_guard.py annual"
    ],
    "branches":[
        "structure_study.py --stage develop","structure_study.py --stage check",
        "volume_study.py train","volume_study.py review","reentry_study.py --stage early","reentry_study.py --stage review",
        "peer_study.py","all_breaks.py",
        *["personal_return.py --period "+x for x in ("dev","early","late","full","summary")]
    ],
    "stress":["stress_guard.py --tail","stress_guard.py","matched.py","audit_live.py"],
    "extension":["execution_fit.py","stale.py","breakout_only.py","separation.py","wing_test.py","walk.py","discount.py"],
    "minutes":["minute_prices.py"],
    "viewer":["pack_guard.py","note_guard.py","publish_guard.py"],
    "verify":["verify_guard.py"],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--rebuild",action="store_true")
    mode.add_argument("--only",choices=list(STAGES))
    mode.add_argument("--from-stage",choices=list(STAGES))
    p.add_argument("--browser",action="store_true",help="Check local page with an installed Edge and Playwright")
    p.add_argument("--minutes",action="store_true",help="Also check available local five-minute prices")
    args=p.parse_args()
    keys=list(STAGES)
    if args.only:keys=[args.only]
    elif args.from_stage:keys=keys[keys.index(args.from_stage):]
    elif not args.rebuild:
        for stage,commands in STAGES.items():print(stage,*commands,sep="\n   ")
        return
    if not __debug__:raise RuntimeError("Enable assertions before reproducing backtests")
    env={**os.environ,MODE_ENV:"managed_by_parent","PYTHONDONTWRITEBYTECODE":"1"}
    def run(script,*values):
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/script),*values],check=True,cwd=ROOT,env=env)
    with study_command(OUT):
        for k in keys:
            if k=="minutes" and not (args.minutes or args.only=="minutes" or args.from_stage=="minutes"):
                continue
            for c in STAGES[k]:
                print(k,c,flush=True)
                run(*c.split())
        if args.browser:
            lib=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
            if lib.is_dir():env.setdefault("NODE_PATH",str(lib))
            subprocess.run(["node",str(HERE/"check_guard.cjs")],cwd=ROOT,env=env,check=True)
            run("note_guard.py");run("verify_guard.py")


if __name__=="__main__":main()
