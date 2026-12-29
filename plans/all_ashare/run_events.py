"""Compile and replay an existing local panel in an MSVC x64 developer shell."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from app_layer.research_storage import MODE_ENV, study_command


def build(storage, source, executable):
    obj = storage.compiler_object(executable.with_suffix(".obj"))
    subprocess.run(["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", str(source),
                    "/Fo" + str(obj), "/Fe" + str(executable)], cwd=ROOT, check=True)


def events(storage, panel, output, weekly):
    program = output / "events.exe"
    build(storage, HERE / "events.cpp", program)
    if weekly:
        check = output / "weekly_check.exe"
        build(storage, HERE.parent / "all_ashare_extension/weekly_check.cpp", check)
        subprocess.run([str(check)], cwd=ROOT, check=True)
        jobs = [
            ("all", "2014-01-01", "2021-12-31", "early", "weekly-comparison"),
            ("all", "2014-01-01", "2021-12-31", "early_reverse", "weekly-comparison", "reverse"),
            ("all", "2022-01-01", "2026-11-27", "main", "weekly-comparison"),
            ("all", "2022-01-01", "2026-11-27", "main_reverse", "weekly-comparison", "reverse"),
        ]
    else:
        jobs = [
            ("frozen100", "2022-01-01", "2025-12-31", "control"),
            ("all", "2014-01-01", "2021-12-31", "historical"),
            ("all", "2022-01-01", "2026-11-27", "primary"),
            ("all", "2022-01-01", "2026-11-27", "reverse", "reverse"),
        ]
    for folder, start, end, prefix, *options in jobs:
        subprocess.run([str(program), str(panel / folder), start, end, str(output / prefix),
                        *options], cwd=ROOT, check=True)


def replay(storage, panel, output, study):
    code = HERE.parent / study
    # Keep one owner for the entire replay, including the existing run.py worker.
    env = {**os.environ, "POCKETAGENT_STUDY_OUTPUT": str(panel), MODE_ENV: "managed_by_parent"}
    prepare = "ma60_audit.py" if study == "stock_indicator_replay" else "inputs.py"
    subprocess.run([sys.executable, "-B", str(code / prepare)], cwd=ROOT, env=env, check=True)
    build(storage, code / "replay.cpp", output / "replay.exe")
    subprocess.run([sys.executable, "-B", str(code / "run.py")], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", default="all_ashare",
                        choices=("all_ashare", "weekly", "stock_indicator_replay", "triple_month_week"))
    args = parser.parse_args()
    from plans.all_ashare.study_paths import J

    panel = J.absolute()
    directory = {"all_ashare": "", "weekly": "low_frequency_extension"}.get(args.study, args.study)
    output = panel / directory
    output.mkdir(exist_ok=True)
    with study_command(output) as storage:
        if args.study in {"all_ashare", "weekly"}:
            events(storage, panel, output, args.study == "weekly")
        else:
            replay(storage, panel, output, args.study)


if __name__ == "__main__":
    main()
