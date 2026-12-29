"""Full offline replay. Run with the project Python in an MSVC x64 developer shell."""
import argparse
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data import HERE,J,OUT,R,RULES,dump,loadpan,sha

TMP=R/"runtime_layer/tmp"


def py(script):
    subprocess.run([sys.executable,"-B",str(script)],cwd=R,check=True)


def compile_program(source, name, storage=None):
    if not shutil.which("cl"):
        raise RuntimeError("MSVC x64 developer shell required for compilation.")
    TMP.mkdir(exist_ok=True)
    obj = TMP / f"{name}.obj"
    if storage is not None:
        obj = storage.compiler_object(obj)
    subprocess.run(["cl","/nologo","/O2","/EHsc","/std:c++17",str(source),
                    "/Fo"+str(obj),"/Fe"+str(TMP/f"{name}.exe")],cwd=R,check=True)


def chart():
    main=pd.read_csv(OUT/"main_curve.csv")
    keys=["macd/low_vol/weekly/10","long_ma/low_vol/plain/10"]
    pts=main[main.policy.isin(keys)].pivot(index="date",columns="policy",values="nav").rename(columns=dict(zip(keys,["weekly","ma60"])))/1e5-1
    passive=pd.read_parquet(OUT/"passive_curves.parquet").query("selector=='low_vol' and slots==5 and run=='main'").set_index("date")
    pts["passive"]=passive.nav/1e5-1
    idx=pd.read_parquet(OUT/"index.parquet").loc[pd.to_datetime(pts.index)]
    pts["index"]=idx.close.to_numpy()/idx.open.iloc[0]-1
    assert pts.notna().all().all()
    pts.to_csv(OUT/"chart_points.csv")
    subprocess.run(["powershell.exe","-NoProfile","-File",str(HERE/"chart.ps1"),"-Points",str(OUT/"chart_points.csv"),
                    "-OutputImage",str(HERE/"nav.png")],check=True)
    subprocess.run(["powershell.exe","-NoProfile","-File",str(HERE/"chart.ps1"),"-Points",str(OUT/"broker_chart_points.csv"),
                    "-OutputImage",str(OUT/"broker_curve.png"),"-Broker"],check=True)


def packet():
    read=lambda file:json.loads((OUT/file).read_text(encoding="utf-8"))
    ledger=read("ledger_audit.json");orders=read("order_audit.json");signal=read("signal_audit.json")
    manifest=read("manifest.json")
    accounts=pd.read_csv(HERE/"account_results.csv")
    tests=pd.read_csv(HERE/"factor_tests.csv")
    choices=pd.read_csv(HERE/"annual_choices.csv")
    annual=pd.read_csv(HERE/"annual_hit_rates.csv")
    assert manifest["protocol_sha256"]==sha(HERE/"PROTOCOL.md")
    assert len(tests)==4*6*3 and len(choices)==20 and manifest["stock_files"]==5563
    assert len(annual)==14*6*14
    for run in ("early","main","continuous"):
        q=next(entry for entry in ledger if entry["run"]==run)
        assert q["policies"]==318 and q["max_absolute_rmb_error"]<1e-5
    assert len(orders)==14 and max(r["max_error"] for r in orders)<1e-5
    assert len(signal["quarter_checks"])==4
    def result(name):
        return pd.read_csv(HERE/(name+".csv"))
    for stage,span in [("early","2014–2021"),("main","2022–2025")]:
        primary=accounts[(accounts.run==stage)&(accounts.period==span)]
        assert len(primary)==320 and (primary.passed.eq(True)==((primary.cagr>.2)&(primary.mdd<=.15))).all()
    assert len(result("quarter_diagnostics"))==52*6*3
    assert set(result("priority_stress").seed)==set(range(11))
    assert set(result("exit_ablation").stops)=={"original","removed"}
    assert set(result("passive_stress")["mode"])=={"base","free","double","locked","lots"}
    assert len(result("peak_accounts"))==318*3 and len(result("peak_stock_summary"))==5*6*4
    assert len(result("peak_reranked"))==72*3 and set(result("annual_results").year)==set(range(2014,2027))
    assert len(read("peak_order_audit.json"))==14 and len(read("peak_ledger_audit.json"))==4
    assert read("peak_checks.json")["example_daily_nav"]==242
    for doc in ["RESULTS.md","REPLAY.md"]:
        links=re.findall(r"\]\(([^)]+)\)",(HERE/doc).read_text(encoding="utf-8"))
        for link in links:
            if not link.startswith("https:") and link!="verification.json":assert (HERE/link).is_file(),link
    stamp={f.name:sha(f) for f in sorted(HERE.glob("*.csv"))}
    evidence=dict(stock_files=manifest["stock_files"],input_hashes=manifest["hashes"],
       official_index_input_sha256=manifest["index_sha256"],protocol_sha256=manifest["protocol_sha256"],
       original_case=json.loads((J/"stock_indicator_replay/validation.json").read_text()),
       signals_and_quarters=signal,ledger=ledger,independent_orders=orders,
       prefix=read("portfolio_prefix.json"),broker_graph=read("broker_graph.json"),
       alternative_stop_checks=read("peak_checks.json"),alternative_ledger=read("peak_ledger_audit.json"),
       alternative_order_replay=read("peak_order_audit.json"),period_rows=len(accounts),result_hashes=stamp,
       source_hashes={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".cpp",".py",".ps1")})
    dump(HERE/"verification.json",evidence)
    print("Verified evidence bundle",len(stamp),"aggregate CSV files",flush=True)


def _replay(storage):
    ap=argparse.ArgumentParser();ap.add_argument("--packet-only",action="store_true")
    ap.add_argument("--screenshot",help="Original 1212x2616 broker image for the optional local path extraction")
    args=ap.parse_args()
    if args.packet_only:
        chart();packet();return
    if args.screenshot:
        subprocess.run(["py","-3.12",str(HERE/"image_pixels.py"),args.screenshot,str(OUT/"screen_pixels.csv")],check=True)
    if not (OUT/"screen_pixels.csv").is_file():
        raise FileNotFoundError("Supply --screenshot to create the local visible-curve coordinates.")
    prior=HERE.parent/"stock_indicator_replay"
    py(prior/"ma60_audit.py");py(prior/"validate.py");py(HERE/"data.py")
    compile_program(prior/"replay.cpp", "selection_stock", storage)
    compile_program(HERE/"signals.cpp", "selection_signals", storage)
    compile_program(HERE/"portfolio.cpp", "selection_port", storage)
    names,dates,_=loadpan("all")
    for name,until in [("full","2026-11-27"),("prefix","2021-12-31")]:
        subprocess.run([str(TMP/"selection_signals.exe"),str(J/"all"),str(OUT/name),until,str(len(names)),str(OUT/"calendar.txt")],check=True)
    py(HERE/"formation.py");py(HERE/"wire.py")
    def accounts(trial):
        name,start,end=trial
        subprocess.run([str(TMP/"selection_port.exe"),str(J),start,end,name],check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(accounts,[("early","2014-01-01","2021-12-31"),("main","2022-01-01","2026-11-27"),("continuous","2014-01-01","2026-11-27")]))
    for script in ["cross_section","evaluate","rare_events","passive","passive_stress","robustness",
                   "exit_check","audit_inputs","audit_orders","ledger","prefix_test","broker_audit","peak_market","peak_rank"]:
        py(HERE/(script+".py"))
    for script in ("ledger","audit_orders"):
        subprocess.run([sys.executable,"-B",str(HERE/(script+".py")),"--peak"],cwd=R,check=True)
    chart();packet()


def main():
    sys.path.insert(0, str(R))
    from app_layer.research_storage import study_command

    with study_command(OUT) as storage:
        _replay(storage)


if __name__ == "__main__":
    main()
