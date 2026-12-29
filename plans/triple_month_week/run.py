"""Launch the preregistered orderings. Replays share immutable inputs and write separate files."""
from concurrent.futures import ThreadPoolExecutor
import subprocess

from inputs import J, OUT


def run(trial):
    period, order = trial
    start, end = ("2014-01-01","2021-12-31") if period=="early" else ("2022-01-01","2026-11-27")
    subprocess.run([str(OUT/"replay.exe"),str(J/"all"),str(OUT),start,end,order,
                    str(OUT/f"{period}_{order}")],check=True)
    print(f"{period} {order} complete",flush=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        trials = [(p,o) for p in ["early","main"] for o in ["original","reverse"]]
        trials += [("main",str(i)) for i in range(1,11)]
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(run,trials))
