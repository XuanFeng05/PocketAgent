"""Full offline study. Run in an MSVC x64 Developer PowerShell using the project Python."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from market import HERE,OUT,J,R,dump,sha

TMP=R/"runtime_layer/tmp"

def cmd(args):
    subprocess.run(list(map(str,args)),cwd=R,check=True)

def py(file):
    print("Running",file,flush=True);cmd([sys.executable,"-B","-u",HERE/(file+".py")])

def packet():
    summary=pd.read_csv(HERE/"primary_coverage.csv");q=summary[(summary.period=="main")&(summary["sample"]=="inception")].iloc[0]
    assert int(q.n)==4375 and (q.positive,q.negative,q.zero_trades)==(3977,398,0) and q.annual20_dd15==32
    assert len(pd.read_csv(HERE/"primary_years.csv"))==30
    checks=json.loads((HERE/"validation.json").read_text(encoding="utf-8"))
    assert max(x["max_error"] for x in checks)<1e-9
    stress=pd.read_csv(HERE/"risk_budget.csv");assert set(stress.multiple)=={0,1,2,4}
    assert not pd.read_csv(HERE/"breadth_frontier.csv").each_positive_all_three.any()
    assert len(pd.read_csv(HERE/"primary_omission.csv"))==18
    obs=summary[(summary.period=="main")&(summary["sample"]=="observed")].iloc[0]
    assert obs.n==5312 and obs.positive+obs.negative+obs.zero_trades+obs.flat_active==obs.n
    assert (OUT/"stock_lookup.html").stat().st_size>1000000
    life=pd.read_csv(HERE/"lifetime_summary.csv").query("rule=='pair_post10' and mode==0 and sample=='all_codes'").iloc[0]
    assert (life.n,life.positive,life.negative,life.never)==(5563,5222,309,32)
    assert pd.read_csv(HERE/"paired_baselines.csv").query("period=='main' and sample=='inception' and mode==0 and comparison=='hold'").lower_dd.iloc[0]==4375
    dump(HERE/"verification.json",dict(validation=checks,additional_four_ledger_checks=pd.read_csv(HERE/"independent_checks.csv").to_dict("records"),
        hash_source={k:sha(J/"all"/k) for k in ["bars.bin","calendar.txt","names.txt"]},
        historical=json.loads((OUT/"historical/inputs.json").read_text()),reserved=json.loads((OUT/"reserved/inputs.json").read_text()),
        lifetime_inputs=json.loads((OUT/"lifetime/inputs.json").read_text()),lifetime_checks=json.loads((HERE/"lifetime_checks.json").read_text()),
        prefix_checks=json.loads((HERE/"prefix_checks.json").read_text()),local_source_files=int(len(pd.read_csv(J/"universe.csv"))),
        table_hashes={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}))
    print("All headline evidence, individual results and independent ledger checks verified.",flush=True)

def _replay(storage):
    if "--packet" in sys.argv:packet();return
    TMP.mkdir(exist_ok=True)
    for file,exe in [("replay","universal_rules"),("calendar","holiday_rules"),("dual","universal_dual"),("wallet","universal_wallet"),("profits","universal_profit")]:
        cmd(["cl","/nologo","/O2","/EHsc","/std:c++17",HERE/(file+".cpp"),"/Fo"+str(storage.compiler_object(TMP/(exe+".obj"))),"/Fe"+str(TMP/(exe+".exe"))])
    for job in ["market","old_data","days","run","older_test","calendar_run","pairs","wallet","reserved","frequency","profit_test",
                "independent","distribution","season_test","focal","audit","lot_test","downside","conditions","frontier",
                "lifetime","audit_lifetime","self_history","paired_baselines","prefix_check","lookup"]:py(job)
    cmd(["powershell.exe","-NoProfile","-File",HERE/"chart.ps1","-Annual",HERE/"primary_years.csv","-Image",HERE/"annual_coverage.png"])
    packet()

def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
