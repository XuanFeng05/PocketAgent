"""Standalone report, with no external dependencies or remote assets."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"runtime_layer/reports/factor_entries_20261127"


def main():
    payload={}
    for f in ("screen","metrics","yearly","context","episodes"):
        df=pd.read_csv(OUT/(f+".csv"))
        if f=="yearly":
            df=df[["period","h","id","day_edge","peer_edge","sy_edge"]]
        payload[f]=json.loads(df.to_json(orient="records",double_precision=11))
    template=(HERE/"template.html").read_text(encoding="utf8")
    data=json.dumps(payload,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"index.html").write_text(template.replace("/*DATA*/null",data),encoding="utf8")


if __name__=="__main__":
    main()
