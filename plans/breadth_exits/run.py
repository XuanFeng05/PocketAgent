"""Rebuild the complete experiment offline, writing derived files only under runtime_layer/reports."""
from pathlib import Path
import subprocess
import sys
import time
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = (
    "tape", "evaluate", "extra", "symmetry", "stress", "extend", "caps", "cap_stress",
    "attribution", "bar_audit", "minute_check", "statistics_panel", "linked", "resample",
    "sequential", "duration", "report", "verify", "test_exits",
)


def main():
    if not __debug__:
        raise SystemExit("Rebuild requires Python assertions. Do not use -O.")
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "1"
    start = time.monotonic()
    for i, step in enumerate(STEPS, 1):
        before = time.monotonic()
        print(f"[{i}/{len(STEPS)}] {step}", flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-W", "ignore::DeprecationWarning",
                        str(HERE/(step + ".py"))], cwd=ROOT, env=env, check=True)
        print(f"Finished {step} in {time.monotonic()-before:.2f}s", flush=True)
    print(f"Offline rebuild verified in {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from app_layer.research_storage import study_command

    with study_command(ROOT / "runtime_layer/reports/breadth_exits_20261127"):
        main()
