"""Additional checks on extended price targets, on the same mature entry dates."""
from caps import Long, np, pd, OUT, drawdown
from stress import TESTS


def main():
    book = Long()
    s = book.s
    records = []
    for test in ("primary","extra20","extra50","fee30","close_only","strict5","fractional_tick"):
        params = TESTS[test]
        ref = book.get("hold20", 20, **params)
        for k in ("hold20","tp10","tp12","tp15","tp18","tp20"):
            c = book.get(k, 40, **params)
            for p in ["full","recent","old","early","late"]:
                for spaced in (True,False):
                    idx = book.subset(p,40,spaced)
                    trial, base = c.iloc[idx], ref.iloc[idx]
                    gap = trial.ret-base.ret
                    risk = trial.dd-base.dd
                    records.append(dict(period=p, rule=k, cap=40, test=test, sample="spaced" if spaced else "matched",
                        n=len(idx), base=base.ret.mean(), ret=trial.ret.mean(), delta=gap.mean(),
                        dd=trial.dd.mean(), base_dd=base.dd.mean(), maxdd=trial.dd.max(),
                        reference_maxdd=base.dd.max(), better=(gap>1e-8).sum(),
                        both=((gap>1e-8)&(risk< -1e-8)).sum(), days=trial.days.mean(),
                        omitbest=(gap.sum()-gap.max())/(len(idx)-1), residual=trial.left.sum()))
    f = pd.DataFrame(records)
    parent = pd.read_csv(OUT/"cap_metrics.csv").query("cap==40 & order=='low_first'")
    cols = ["period","rule","sample"]
    primaries = f.query("test=='primary'").set_index(cols)
    confirmed = parent.set_index(cols).loc[primaries.index]
    for name in ["ret","base","dd","maxdd","delta","residual","days"]:
        np.testing.assert_allclose(primaries[name],confirmed[name],rtol=0,atol=1.e-9)
    f.to_csv(OUT/"cap_stress.csv",index=False)
    print(f.query("rule=='tp15' and period=='full' and sample=='matched'")[
        ["test","base","ret","delta","dd","maxdd","better","both","days","omitbest"]].round(5).to_string(index=False))


if __name__=="__main__":main()
