"""Managed research CLI. Pass the original engine arguments unchanged after the command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from app_layer.research_storage import completed_experiment, offline_complete, print_summary, study_command

ROOT = Path(__file__).resolve().parents[2]
# Existing research and backtest sources participate in persisted implementation
# fingerprints. Invoke them unchanged, rather than changing resume identities.
COMMANDS = {
    "run": ("research_layer.cli.run", "research"),
    "backtest": ("backtest_layer.cli.run", "research"),
    "technical": ("research_layer.cli.technical", "technical"),
    "triple": ("research_layer.cli.triple_screen", "triple_screen"),
    "annual": ("research_layer.triple_validation", "triple_validation"),
    "study": ("research_layer.triple_study", "triple_study"),
    "shards": ("research_layer.triple_shards", "triple_shards"),
    "resume": ("research_layer.cli.resume", None),
    "offline": ("research_layer.cli.offline", None),
    "ict": ("plans/ict_daily/run_study.py", "ict_daily"),
    "trend": ("plans/user_trend/run_study.py", "user_trend"),
    "target20": ("plans/target20/run_study.py", "target20"),
}


def _destination(command: str, args: list[str]) -> Path | None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("output", "run", "workspace", "collection"):
        parser.add_argument("--" + name, type=Path, default=None)
    options, _ = parser.parse_known_args(args)
    if command == "offline":
        if args[:1] == ["run"]:
            return options.workspace
        if args[:1] == ["aggregate"]:
            return options.collection
        return None  # ZIP exchange, import and inspection have their own transaction boundaries.
    if options.output:
        return options.output
    if command == "resume":
        return options.run.parent if options.run else None
    return ROOT / "runtime_layer" / "reports" / COMMANDS[command][1]


def _execute(invocation: list[str]) -> tuple[int, dict]:
    """Relay the original output as it arrives. Never infer success from exit code alone."""
    last = ""
    with subprocess.Popen(invocation, stdout=subprocess.PIPE, text=True, encoding="utf-8") as child:
        for line in child.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if line.strip():
                last = line
        code = child.wait()
    try:
        result = json.loads(last)
    except (ValueError, RecursionError):
        result = {}
    return code, result if isinstance(result, dict) else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    flags = parser.parse_args()
    target = COMMANDS[flags.command][0]
    program = [str(ROOT / target)] if target.endswith(".py") else ["-m", target]
    invocation = [sys.executable, "-B", "-X", "utf8", *program, *flags.args]
    output = _destination(flags.command, flags.args)
    if output is None or {"-h", "--help"}.intersection(flags.args):
        return subprocess.call(invocation)
    if flags.command == "offline":
        with study_command(output) as storage:
            code, result = _execute(invocation)
            if code != 0 or not offline_complete(flags.args[0], result):
                storage.incomplete()
    else:
        code, result = _execute(invocation)
        if not code and result.get("path"):
            if flags.command in {"ict", "trend", "target20"}:
                if result.get("event") not in {"finished", "completed"} or result.get("failed") != 0:
                    return code
                result.update(status="completed", run_id=Path(result["path"]).name)
            # Use only the newly created run, never scan the parent of a resumed run.
            print_summary(completed_experiment(result, output))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
