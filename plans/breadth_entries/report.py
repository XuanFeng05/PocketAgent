"""Build the offline research report. No server, external fonts, quotes or script imports."""
from pathlib import Path
import json
import pandas as pd
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"runtime_layer/reports/breadth_entries_20261127"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def paired(key):
    return pd.concat([read(key),read("past_"+key)],ignore_index=True)


def encode(frame,fields=None):
    if fields is not None:frame=frame[fields.split()]
    return json.loads(frame.to_json(orient="records",double_precision=9))


def main():
    payload={}
    b=paired("baskets").query("period in ['full','old','recent']")
    payload["main"]=encode(b.query("group=='discount_q' and gate=='dual'"))
    payload["gates"]=encode(b.query("group=='discount_q' and h==20"),
                            "period gate events valid ret wins market edge carry worst")
    payload["risk"]=encode(read("risk").query("gate=='dual' and group=='discount_q'"))
    payload["ci"]=encode(read("intervals").query("metric in ['ret','edge','wins','peeredge']"))
    payload["dispersion"]=encode(read("dispersion").query("group=='discount_q'"))
    payload["delay"]=encode(read("delay").query("h==20 & delay==5 & ((rule=='frozen' & mode in ['immediate','lag1','lag3','lag5','recover','turn2','narrow','up60']) | (rule=='local' & mode in ['efi','rsi','boll','atr','newhigh','advance']))"),
                            "period rule mode events trades wins ret quota extra edge common dd max_dd")
    payload["scope"]=encode(read("ablation").query("h==20 and rule in ['locked','q10','q30','q50','pre_rank','no_filters','no_vol_filter','no_price_amount','first1','first5','first10','first20','first50','rsi30','atr3']"),
                              "period rule events n wins carry edge dd max_dd worst")
    payload["cal"]=encode(read("calendar"),"date n b a")
    payload["extreme"]=encode(read("streak").query("h==20 & k<=7"))
    payload["online"]=encode(read("online").query("period=='full' & gate=='dual' & h==20 & size=='quintile' & history=='expanding'"),
                              "model wins cash delta dd events")
    payload["method"]=encode(read("family_check").query("gate=='dual' & h==20 & group=='discount_q' & reference=='market'"))
    payload["split"]=encode(read("exchange").query("gate=='dual' & h==20 & ref in ['SH_to_SZ','SZ_to_SH','all_to_main','all_to_chinext','all_to_star']"),
                            "period ref events filled ret wins edge market")
    ev=read("risk_events")
    bench=ev.query("gate=='dual' and h==20 and period=='recent' and group=='market'").set_index("date").ret
    chart=ev.query("gate=='dual' and h==20 and period=='recent' and group=='discount_q'").copy()
    chart["benchmark"]=chart.date.map(bench)
    payload["recentEvents"]=encode(chart,"date ret benchmark dd")
    payload["cases"]=json.loads((OUT/"lookup.json").read_text(encoding="utf8"))
    payload["verify"]=json.loads((OUT/"snapshot_checks.json").read_text(encoding="utf8")) if (OUT/"snapshot_checks.json").is_file() else None
    script=(HERE/"template.html").read_text(encoding="utf8")
    pack=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (OUT/"index.html").write_text(script.replace("/*DATA*/null",pack),encoding="utf8")
    print("embedded",len(pack),len(payload["cases"]["events"]))


if __name__=="__main__":main()
