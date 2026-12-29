"""Offline replay using the local previous study's archived inputs."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from study import BASE, HERE, J, OUT, R, dump, sha


def verify():
    def table(name):
        return pd.read_csv(HERE/(name+".csv"))
    stats=table("before_results")
    primary=stats.query("period=='main' and sample=='inception' and rule=='nat_pre_both' and style==1 and mode==0").iloc[0]
    assert (primary.n,primary.positive,primary.negative,primary.annual20_dd15)==(4375,4228,147,261)
    all_accounts=stats.query("period=='lifetime' and sample=='all' and rule=='nat_pre_both' and style==1 and mode==0").iloc[0]
    assert (all_accounts.n,all_accounts.positive,all_accounts.negative,all_accounts.zero)==(5563,5381,150,32)
    annual=table("annual_fresh")
    assert len(annual)==60 and set(annual.year)==set(range(1997,2027))
    stress=table("candidate_stress")
    main=stress.query("period=='main' and policy=='advance' and mode==0").iloc[0]
    assert main.positive==primary.positive
    np.testing.assert_allclose([main["median"],main.median_mdd],[primary["median"],primary.mdd],atol=1e-6)
    capital=table("capital_stress")
    for row in capital.query("capital==100000 and policy=='advance'").itertuples():
        ref=stress[(stress.period==row.period)&(stress.policy=="advance")&(stress["mode"]==3)].iloc[0]
        assert row.positive==ref.positive
        np.testing.assert_allclose(row.median,ref["median"],rtol=0,atol=1e-7)
    omissions=table("candidate_exclusions")
    assert len(omissions)==90 and len(table("candidate_common"))==3
    assert len(table("matched_events"))==60 and len(table("matched_summary"))==10
    checks={name:json.loads((HERE/(name+".json")).read_text(encoding="utf-8")) for name in
            ["candidate_validation","grid_checks","gap_checks","budget_checks"]}
    assert checks["budget_checks"]["accounts"]==1280 and checks["candidate_validation"]["independent_terminal_comparisons"]==32
    assert (OUT/"stock_comparison.html").stat().st_size>1000000
    def signatures(files):return {f.name:sha(f) for f in files}
    prev=HERE.parent/"universal_stock_rules"
    live={}
    for label,slot in [("present",J/"all"),("historical",BASE/"historical"),("reserved",BASE/"reserved"),("lifetime",BASE/"lifetime")]:
        wire=sha(slot/"bars.bin")
        if label=="present":
            expected=json.loads((prev/"verification.json").read_text(encoding="utf-8"))["hash_source"]["bars.bin"]
        else:expected=json.loads((slot/"inputs.json").read_text(encoding="utf-8"))["wire_sha256"]
        assert wire==expected,(label,wire,expected)
        live[label]=dict(price_wire=wire,calendar=sha(slot/"calendar.txt"),symbols=sha(slot/"names.txt"),
                         climate=sha((BASE if label=="present" else slot)/"market.txt"))
    dump(HERE/"verification.json",dict(universe=sha(J/"universe.csv"),input_panels=live,
         reference_engine=sha(prev/"replay.cpp"),independent_checks=checks,tables=signatures(sorted(HERE.glob("*.csv")))))
    print("Verified summaries, 30 fresh annual starts, capital tests, full stock coverage, all four input hashes and local lookup.")


def _replay(storage):
    if "--verify" in sys.argv:
        verify()
        return
    tmp=R/"runtime_layer/tmp"
    tmp.mkdir(parents=True,exist_ok=True)
    for source,exe in [("engine","idle_rule"),("limits","inventory_rule"),("reopen","reopen_rule"),
                       ("stagger","stagger"),("budget","event_budget")]:
        subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(HERE/(source+".cpp")),
                        "/Fo"+str(storage.compiler_object(tmp/(exe+".obj"))),"/Fe"+str(tmp/(exe+".exe"))],cwd=R,check=True)
    for name,args in [
        ("study",[]),("dividends",[]),("study",["--div"]),("inventory",[]),("check_inventory",[]),
        ("reopen",[]),("stagger",[]),("recurring",[]),("gap",[]),("gap_stress",[]),("before_close",[]),
        ("budget",[]),("audit_budget",[]),("combined",[]),("event_evidence",[]),("annual_starts",[]),
        ("capital_stress",[]),("final_checks",[]),("stock_review",[])]:
        print(name,*args,flush=True)
        subprocess.run([sys.executable,"-B","-u",str(HERE/(name+".py")),*args],cwd=R,check=True)
    verify()


def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
