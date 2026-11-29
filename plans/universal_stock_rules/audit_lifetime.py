import numpy as np
import pandas as pd
from independent import inputs,simulate
from market import HERE,OUT,dump


def main():
    src=inputs(True,"ten",OUT/"lifetime")
    native=pd.read_parquet(OUT/"lifetime_stocks.parquet")
    result=[]
    for mode,fee,stress in [(0,.001,False),(1,.002,False),(2,.001,True)]:
        d=simulate(src,"1997","2026-11-27",fee,stress,rich=False)
        ref=native[native["mode"].eq(mode)&native.rule.isin(["post10","pair_post10","wash_target","post10_wallet"])].copy()
        ref.rule=ref.rule.map(dict(post10="spring",pair_post10="pair",wash_target="panic",post10_wallet="wallet"))
        g=d.merge(ref,on=["symbol","rule"],validate="one_to_one",suffixes=("","_ref"))
        assert len(g)==4*len(src[0])
        err=max((g.nav-g.nav_ref).abs().max(),(g.mdd-g.mdd_ref).abs().max())
        assert err<1e-9 and (g.buys==g.buys_ref).all() and (g.exposed==g.exposed_ref).all()
        result.append(dict(mode=mode,accounts=len(g),max_error=err))
    dump(HERE/"lifetime_checks.json",result);print(result)


if __name__=="__main__":main()
