"""Offline entry-point. Reproduce the locked selection before alternatives."""
import time,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
STEPS=("frozen","discovery","fixed_comparison","follow","counterfactual","risk_score","conditional",
       "playthrough","evidence","decompose","length_check","check_length","neighborhood","live_risk",
       "test_extension","after_exit","candle_archive","bundle_data","verify")


def main():
    if not __debug__:raise SystemExit("Please enable Python assertions")
    if "--list" in sys.argv:
        print("\n".join(STEPS));return
    t=time.monotonic()
    for i,name in enumerate(STEPS,1):
        print(f"{i}/{len(STEPS)} {name}",flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8","-W","ignore::DeprecationWarning",
            str(HERE/(name+".py"))],cwd=HERE.parents[1],check=True)
    print(f"Complete in {time.monotonic()-t:.2f}s")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/signal_followthrough_20261127"):
        main()
