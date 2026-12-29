"""Check the published tables offline, or rerun from the existing local panels."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def verify():
    def table(name):
        return pd.read_csv(HERE / (name + ".csv"))

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    events = table("events")
    sources = set(table("sources").key)
    check(len(events) == 26 and events.announcement.is_unique, "calendar")
    check(all(set(v.split()) <= sources for v in events.sources), "unmapped source")
    check(len(table("confirmed_dates")) == 21, "confirmation count")
    paired = table("same_stock")
    check((paired.main_pass == 1483 + paired.gained_return + paired.gained_drawdown
           + paired.gained_both - paired.lost).all(), "unbalanced transitions")
    check((paired.both <= paired[["main_common", "middle_common"]].min(axis=1)).all(), "overlap")
    tables = {"actual": "results", "reaction": "reaction_results",
              "funding": "funding_results", "extended": "extension_results"}
    for model, name in tables.items():
        full = table(name)
        rows = full[(full["mode"] == 3) & (full["sample"] == "inception")]
        sel = paired[paired.model == model]
        for period in ("main", "middle"):
            merge = sel.merge(rows[rows.period == period], on=["rule", "account"],
                              how="left", validate="1:1")
            check((merge[period + "_pass"] == merge.joint).all(), f"{name} {period} joint")
            check((merge.n == merge[period + "_n"]).all(), "universe")
            diff = merge.joint - merge[period + "_common"]
            check((diff.ge(0) & diff.le(merge.n - merge.common)).all(), "common sample")
    check(paired.common.eq(2233).all() and paired.main_n.eq(4344).all(), "sample changed")
    check(paired.both.max() == 29, "overlap changed")
    keep = table("confirmation_omissions")
    keep = keep[keep.omission == "keep"]
    ref = table("reaction_results")
    keys = ["period", "account", "mode", "sample"]
    merged = keep.merge(ref[ref.rule == "persist10"], on=keys, suffixes=("_a", "_b"), validate="1:1")
    check(len(merged) == 4, "confirmation controls missing")
    for key in ("cagr", "mdd", "joint"):
        check((merged[key + "_a"] - merged[key + "_b"]).abs().lt(1e-9).all(), key)
    for name, count in (("ledger", 360), ("variant", 272)):
        audit = json.loads((HERE / f"{name}_checks.json").read_text())
        check(audit["independent_accounts"] == count and audit["max_error"] < 1e-9, name)
    check(json.loads((HERE / "bound_checks.json").read_text())["real_stock_event_exhaustions"] == 260,
          "bound checks")
    print(f"Verified {len(paired)} rows, 26 announcements, 21 confirmations and audit summaries.")


def _replay(storage):
    from study_policy import PANEL, BASE, PRIOR, PREVIOUS, STAGED
    required = [PANEL / name for name in ("bars.bin", "market.txt", "names.txt", "calendar.txt")]
    required += [BASE / "price_shocks/sellcal_lifetime.txt", PRIOR / "failure_lifetime.txt",
                 PREVIOUS / "raw_lifetime.bin", STAGED / "history_lifetime.txt",
                 STAGED / "cls_lifetime.bin", STAGED / "cls_names.txt"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    tmp = ROOT / "runtime_layer/tmp"
    tmp.mkdir(exist_ok=True, parents=True)
    for target, source in (("stage_reclaim", HERE.parent / "staged_recovery/staged.cpp"),
                           ("reserve_policy", HERE / "policy.cpp")):
        subprocess.run(["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/utf-8",
                        "/Fo" + str(storage.compiler_object(tmp / f"{target}.obj")), f"/Fe{tmp / target}.exe", str(source)],
                       cwd=tmp, check=True)
    for task in ("study_policy", "study_policy --match", "reaction", "funding", "funding --null",
                 "timing", "robustness", "extensions", "extensions --rolling", "extensions --null",
                 "bounds", "audit", "audit_variants", "finish"):
        script, *args = task.split()
        subprocess.run([sys.executable, "-B", str(HERE / f"{script}.py"), *args], cwd=ROOT, check=True)


def rerun(*, verify_after=False):
    from study_policy import OUT
    sys.path.insert(0, str(ROOT))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)
        if verify_after:
            verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="rebuild executables and regenerate tables")
    if parser.parse_args().rerun:
        rerun(verify_after=True)
    else:
        verify()
