"""Offline rebuild. No data download, model calls, accounts or position simulation."""
import os,subprocess,time,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
STEPS=("mirror","outcomes","matrix","select_early","quality","repricing","study","checks",
       "confirm","uncertainty","walk","focal","matched","timing","close_check","alternatives",
       "cases","pack_bear","verify_bear","test_bearish")


def main():
    if not __debug__:raise SystemExit("Use normal Python with assertions enabled")
    if "--list" in sys.argv:
        print("\n".join(STEPS))
        return
    env=os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):env[key]="1"
    for i,name in enumerate(STEPS,1):
        now=time.monotonic()
        print(f"[{i}/{len(STEPS)}] {name}",flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8","-W","ignore::DeprecationWarning",
                        str(HERE/(name+".py"))],cwd=HERE.parents[1],check=True,env=env)
        print("seconds",round(time.monotonic()-now,2),flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/bearish_signals_20261127"):
        main()
