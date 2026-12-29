"""Replay each period in a fresh independent stock account. No data requests."""
import concurrent.futures
import subprocess

from ma60_audit import J,OUT

PERIODS={
    "screen_year":("2025-11-28","2026-11-27"),
    "four_years":("2022-01-04","2025-12-31"),
    "early":("2014-01-02","2021-12-31"),
    "extension":("2025-12-31","2026-11-27"),
    "three_years":("2023-11-27","2026-11-27"),
}


def run(item):
    key,(start,end)=item
    subprocess.run([str(OUT/"replay.exe"),str(J/"all"),start,end,str(OUT/key),"002290.SZ"],check=True)
    print(key,flush=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app_layer.research_storage import study_command

    with study_command(OUT):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run,PERIODS.items()))
