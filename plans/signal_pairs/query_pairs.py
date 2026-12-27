"""Offline replay of one symbol as of a market close. No future trade or next open is read."""
import argparse,json
from pair_data import Tape,OUT,np,pd,SHORT,LONG,NORMAL,ANCHOR,HOT
from pair_engine import Path,CAT,MODES,run,frame_legs
from supplement import EXTRA_BY_NAME

POLICIES={**CAT,**EXTRA_BY_NAME}


def query(tape,code,mode="long",rule="reverse",day=None):
    symbols=tape.symbols
    candidates=symbols[symbols.symbol.str[:6].eq(code.upper().split(".")[0])]
    if len(candidates)!=1:raise ValueError("请输入在档的六位股票代码。")
    record=candidates.iloc[0];s=int(record.s)
    hi=len(tape.days) if day is None else int(tape.days.searchsorted(day))+1
    if hi<1 or hi>len(tape.days) or (day is not None and tape.days[hi-1]!=day):
        raise ValueError("请输入本地档案的交易日。")
    start=tape.periods["full"][0] if hi>tape.periods["full"][0] else 0
    stock=Path(tape.bars[s,:hi])
    policy=POLICIES[rule]
    if policy.local_cover:
        stock.raw["local"]=np.flatnonzero(np.load(OUT/"local.npy",mmap_mode="r")[s,:hi])
    legs,missing=run(stock,s,start,hi,policy,mode,include_misses=True)
    df=frame_legs(legs)
    result=[]
    state="空仓"
    for row in df.itertuples():
        result.append(dict(direction="多单" if row.side==1 else "空单",entry_signal=tape.days[row.signal],
            entry=tape.days[row.entry],opposite=tape.days[row.opposite] if row.opposite>=0 else None,
            date=tape.days[row.mark],status=row.status,reason=row.reason,days=row.days,
            ignored=row.repeat,blocked=row.wait,net=None if pd.isna(row.net) else float(row.net)))
        if row.status in ("marked","stale"):state="持多" if row.side==1 else "持空"
        elif row.status=="isolated":state="隔离"
        else:state="空仓"
    today=int(stock.sign[-1])
    pending_open=any(z[-1]=="not_yet" for z in missing)
    pending_exit=bool(len(df) and df.status.iat[-1] in ("stale","marked") and
                      df.reason.iat[-1] in ("opposite","time","quiet"))
    buy,sell,_,_=stock.clocks(policy)
    reverse=bool(pending_exit and mode=="switch" and
            ((state=="持多" and hi-1 in sell) or (state=="持空" and hi-1 in buy)))
    return dict(symbol=record.symbol,as_of=tape.days[hi-1],start=tape.days[start],mode=mode,rule=policy.label,
        close_signal="看多" if today&LONG else "看空" if today&SHORT else "普通量超涨" if today&NORMAL else "无强信号",
        active=state,awaiting_entry=pending_open,awaiting_exit=pending_exit,
        conditional_reversal=reverse,legs=result)


def main():
    ap=argparse.ArgumentParser(description="复盘单一股号截至当日收盘的模拟交易")
    ap.add_argument("symbol")
    ap.add_argument("--mode",choices=MODES,default="long")
    ap.add_argument("--rule",choices=POLICIES,default="reverse")
    ap.add_argument("--as-of")
    config=ap.parse_args()
    try:out=query(Tape(),config.symbol,config.mode,config.rule,config.as_of)
    except ValueError as ex:ap.error(str(ex))
    print(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=="__main__":main()
