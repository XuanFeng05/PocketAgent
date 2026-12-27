"""Read-only contrarian research check. Does not load any return labels."""
from archive import np,pd,Market,HORIZONS,OUT,bit
from engine import screen,shock
from market import signals,market
from app_layer.backend.signal_controller import normalize
import argparse,json


def occasion(m,b,t,h):
    """Apply the same market clock through t only, without requiring a future mark."""
    first=m.cut if t>=m.cut else 0
    last=None
    for j in np.flatnonzero(signals(b.iloc[:t+1],"dual")[first:])+first:
        if last is None or j>=last+h:last=int(j)
    if last==t:state="触发"
    elif last is not None and last+h>t:state="上个窗口未走完"
    else:state="等待市场条件"
    return state,last


def check(m,b,sym,day,h):
    sym=normalize(sym)
    if sym not in m.names:raise ValueError("未收录该沪深代码。")
    key=pd.Timestamp(day)
    if key<m.dates[0] or key>m.dates[-1]:
        raise ValueError("完整研究面板为 "+m.days[0]+" 至 "+m.days[-1]+"，范围外不产生信号。")
    t=m.dates.searchsorted(key)
    if m.dates[t]!=key:raise ValueError("请选择市场实际交易日。")
    i=int(np.flatnonzero(m.names==sym)[0])
    row=m.bar[t];a=row[i]
    state,last=occasion(m,b,t,h)
    valid=a["valid"]>0
    qualified=screen(row,"ordinary")
    rank=np.flatnonzero(qualified)
    rank=rank[np.argsort(row["d"][rank],kind="stable")]
    count=(len(rank)+4)//5
    place=int(np.flatnonzero(rank==i)[0]+1) if qualified[i] else None
    selected=place is not None and place<=count
    if not valid:reason="当日无有效观察，可能停牌、历史不足、复权隔离或一字线。"
    elif not bit(a,22):reason="距离 EMA26 尚未向下超过 10%。"
    elif a["px"]<2:reason="信号日收盘价低于 2 元。"
    elif a["amt"]<3e7:reason="20 日成交额代理均值不足 3,000 万元。"
    elif shock(a):reason="触发成交量异常过滤。"
    elif not selected:reason="初选合格，未排入深度前五分之一。"
    elif state!="触发":reason="个股达到折价与排序条件，但市场未给出新的观察窗口。"
    else:reason="列为次日开盘观察候选，未验证实际成交。"
    return dict(symbol=sym,date=m.days[t],h=h,market_state=state,last_trigger=m.days[last] if last is not None else None,
          condition_count=int(b.n.iat[t]),b=float(b.b.iat[t]),a=float(b.a.iat[t]),eligible=bool(valid),
          price=float(a["px"]) if valid else None,ema26=float(a["px"]/(1.+float(a["d"]))) if valid else None,
          distance=float(a["d"]) if valid else None,atr_distance=float(a["z"]) if valid else None,
          avg_amount=float(a["amt"]) if valid else None,volume_ratio=float(a["vol"]) if valid else None,
          initial=len(rank),cut=count,rank=place,selected=bool(selected and state=="触发"),reason=reason)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("symbol")
    p.add_argument("--date",help="Archive date YYYY-MM-DD")
    p.add_argument("--horizon",choices=HORIZONS,type=int,default=20)
    p.add_argument("--json",action="store_true")
    opt=p.parse_args()
    m=Market()
    try:result=check(m,market(m),opt.symbol,opt.date or m.days[-1].item(),opt.horizon)
    except ValueError as exc:p.error(str(exc))
    if opt.json:
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        return
    print(f"{result['symbol']}  |  {result['date']} 收盘  |  {result['h']} 日时钟")
    print(f"市场 {result['market_state']}，折价超 10% 占比 {result['b']:.2%}，低于 3 ATR 占比 {result['a']:.2%}。")
    if result["eligible"]:
        print(f"收盘 {result['price']:.2f}  EMA26 {result['ema26']:.2f}  乖离率 {result['distance']:.2%}")
    if result["rank"] is not None:
        print(f"按折价第 {result['rank']} 名，初选 {result['initial']} 只，阈值前 {result['cut']} 名。")
    print(result["reason"])


if __name__=="__main__":main()
