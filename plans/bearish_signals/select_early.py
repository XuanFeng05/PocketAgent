"""Select exploratory screen keys without examining validation-era returns."""
from core import OUT, HORIZONS, csv, save, summary, np
from screens import MIN_ROWS, MIN_DAYS
from matrix import Matrix
import hashlib


def choose(frame):
    a=frame[(frame.weight=="date")&(frame.period=="early")&(frame.key!="valid")].copy()
    a["admit"]=(a.obs>=MIN_ROWS)&(a.dates>=MIN_DAYS)&(a.years>=7)
    a["score"]=a[["net","alpha","style"]].min(axis=1)
    return a.sort_values(["h","admit","score","net_years","key"],ascending=[True,False,False,False,True])


def main():
    data=Matrix()
    discovery=data.all_rules(["early"])
    ordered=choose(discovery)
    body=ordered[ordered.admit]
    winners=body.drop_duplicates("h")
    assert set(winners.h)==set(HORIZONS)
    save(discovery,"discovery")
    save(ordered,"early_rank")
    save(body.drop_duplicates(["h","family"]),"early_family")
    save(winners,"early_choices")
    f=OUT/"early_choices.csv"
    record={str(row.h):row.key for row in winners.itertuples()}
    record["digest"]=hashlib.sha256(f.read_bytes()).hexdigest()
    summary("choices",record)
    print(winners[["h","key","dates","obs","net","alpha","style","win","score","label"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":main()
