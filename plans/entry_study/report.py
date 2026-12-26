"""Generate a self-contained, local Chinese event study with CSV links."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"runtime_layer/reports/entry_study_20261127"


def main():
    payload={}
    for f in ("summary","yearly","subgroups","intervals","types_by_year"):
        df=pd.read_csv(OUT/(f+".csv"))
        payload[f]=json.loads(df.to_json(orient="records",double_precision=12))
    template=(HERE/"template.html").read_text(encoding="utf8")
    data=json.dumps(payload,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"index.html").write_text(template.replace("/*DATA*/null",data),encoding="utf8")


if __name__=="__main__":
    main()
