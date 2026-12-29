"""Rebuild the combined-signal experiment in the existing offline research environment."""
from pathlib import Path
import sys,subprocess,time

HERE=Path(__file__).resolve().parent
STAGES=("pair_data","pair_study","endpoints","paired_marks","supplement","alignment","risk_pairs",
        "test_pair_engine","verify_pairs","pack_pairs","delivery_check")


def main():
    if not __debug__:raise SystemExit("Run with assertions enabled")
    if "--list" in sys.argv:
        print("\n".join(STAGES));return
    begin=time.monotonic()
    for i,k in enumerate(STAGES,1):
        print(f"{i} / {len(STAGES)}  {k}",flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8","-W","ignore::DeprecationWarning",
                        str(HERE/(k+".py"))],cwd=HERE.parents[1],check=True)
    print(f"Verified after {time.monotonic()-begin:.1f} seconds",flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    from app_layer.research_storage import study_command

    with study_command(HERE.parents[1] / "runtime_layer/reports/signal_pairs_20261127"):
        main()
