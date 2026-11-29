"""Generate past-only anonymized cases and score separately exported human decisions."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from events import HERE,OUT,loadpan,dump

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def make():
    names,dates,p=loadpan("all")
    a=pd.read_parquet(OUT/"availability.parquet")
    a=a[(a.model=="baseline") & a.conflict & (a.date<"2026") &
        (((a.run=="continuous")&(a.date<"2022"))|((a.run=="main")&(a.date>="2022")))].copy()
    a["key"]=a.date.map(lambda d:digest("blind-v1|"+d));a=a.sort_values("key")
    sample=a.groupby(a.date.str[:4]).head(3);others=a[~a.date.isin(sample.date)].head(30-len(sample))
    sample=pd.concat([sample,others]).sort_values("key")
    assert len(sample)==30 and sample.date.nunique()==30
    all_events=pd.read_parquet(OUT/"scored.parquet").set_index(["date","symbol"])
    deck=[];answers={}
    for r in sample.itertuples():
        day=r.date;case_id=r.key[:12];symbols=r.candidates.split("|")
        choices=[];answer={}
        for k,symbol in enumerate(sorted(symbols,key=lambda s:digest(case_id+s))):
            event=all_events.loc[(day,symbol)];j=int(event.j);t=int(event.signal)
            ix=np.flatnonzero(p["volume"][j,:t+1]>0)[-80:]
            assert len(ix)==80 and ix[-1]==t
            scale=100/p["close"][j,ix[0]]
            bars=np.stack([p[key][j,ix]*scale for key in ("open","high","low","close")],axis=1)
            shown=chr(65+k)
            choices.append(dict(id=shown,bars=bars.round(2).tolist(),
                      vol=round(float(event.volatility)*100,2),distance=round(float(event.ema26_distance),2),
                      slope=round(float(event.weekly_ema13_slope)*100,2),efi=round(float(event.efi2_change),2)))
            answer[shown]={"symbol":symbol,"return":float(event.net) if np.isfinite(event.net) else None,
                           "rank":int(event["rank"]),"ridge":float(event.ridge20)}
        deck.append(dict(id=case_id,choices=choices))
        answers[case_id]=dict(day=day,options=answer)
    version=digest(json.dumps(deck,sort_keys=True))[:16]
    page=(HERE/"blind_template.html").read_text(encoding="utf-8").replace("__DECK__",json.dumps(deck,separators=(",",":"))).replace("__VERSION__",version)
    assert "__DECK__" not in page
    (OUT/"blind_cases.html").write_text(page,encoding="utf-8")
    dump(OUT/"blind_key.json",dict(version=version,cases=answers))
    return version


def grade(data,key):
    if data.get("version")!=key["version"]:raise ValueError("练习版本不一致")
    result=[];raw=data.get("answers")
    if not isinstance(raw,dict):raise ValueError("答案格式无效")
    for case_id,row in raw.items():
        ref=key["cases"][case_id];opts=ref["options"];pick=row["pick"]
        if pick not in {*opts,"cash","unsure"}:raise ValueError("无效选项")
        base=min(opts,key=lambda s:opts[s]["rank"]);model=max(opts,key=lambda s:(opts[s]["ridge"],-opts[s]["rank"]))
        realized=0. if pick=="cash" else None if pick=="unsure" else opts[pick]["return"]
        result.append(dict(case=case_id,date=ref["day"],choice=pick,symbol=opts.get(pick,{}).get("symbol"),
                           human=realized,baseline=opts[base]["return"],ridge=opts[model]["return"],reason=row.get("reason","")))
    return pd.DataFrame(result,columns=["case","date","choice","symbol","human","baseline","ridge","reason"])


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--grade");parser.add_argument("--output");args=parser.parse_args()
    if not args.grade:print("blind deck",make())
    else:
        from pathlib import Path
        frame=grade(json.loads(Path(args.grade).read_text(encoding="utf-8-sig")),json.loads((OUT/"blind_key.json").read_text(encoding="utf-8")))
        frame.to_csv(args.output or OUT/"human_scored.csv",index=False,encoding="utf-8-sig")
        paired=frame.dropna(subset=["human","baseline","ridge"])
        print("已完成",len(frame),"可比较",len(paired),"单笔等权平均",paired[["human","baseline","ridge"]].mean().to_dict())
