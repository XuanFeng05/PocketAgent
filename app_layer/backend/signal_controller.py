"""Read-only A-share technical snapshots. Does not access model providers or downloaders."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from feature_layer.technical_snapshot import NAMES, WINDOWS, frame_snapshot
from strategy_layer.technical_signal import describe, daily_signals, outcomes, MIN_CASES, FEE

PROJECT=Path(__file__).resolve().parents[2]
OHLC=["open","high","low","close"]
FIELDS=OHLC+["volume"]
PERIODS={"5m":"5分钟","15m":"15分钟","30m":"30分钟","60m":"1小时","5h":"5小时","day":"日线","week":"周线","month":"月线"}
AGG={"open":"first","high":"max","low":"min","close":"last","volume":"sum"}


def normalize(code):
    text=str(code or "").strip().upper()
    match=re.fullmatch(r"(?:(SH|SZ)[.]?)?(\d{6})(?:[.]?(SH|SZ))?",text,re.ASCII)
    if not match or (match[1] and match[3]):
        raise ValueError("请输入六位沪深 A 股代码，例如 002230。")
    market=match[1] or match[3] or ("SH" if match[2][0]=="6" else "SZ")
    return match[2]+"."+market


def validate_prices(frame):
    if frame.empty:return
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("时间戳乱序或重复，已暂停生成信号。")
    if (not np.isfinite(frame[FIELDS].to_numpy(dtype=float)).all() or
        (frame[OHLC]<=0).any().any() or (frame.volume<0).any() or
        (frame.high+1e-8<frame[["open","low","close"]].max(axis=1)).any() or
        (frame.low-1e-8>frame[["open","high","close"]].min(axis=1)).any()):
        raise ValueError("本地价格或成交量存在异常，已暂停生成信号。")


def _parquet(path):
    df=pq.ParquetFile(path).read(columns=["datetime",*FIELDS]).to_pandas().set_index("datetime")
    df.index=pd.DatetimeIndex(pd.to_datetime(df.index)).as_unit("ns")
    return df.sort_index()


def closed_periods(daily, calendar, freq):
    """Aggregate only complete tradable weeks or months, excluding partial periods and gaps."""
    key=daily.index.to_period(freq)
    data=daily.assign(end=daily.index).groupby(key).agg({**AGG,"end":"last"})
    expected=pd.Series(calendar,index=calendar).groupby(calendar.to_period(freq)).agg(["first","last","count"])
    expected=expected.reindex(data.index)
    exact=daily.groupby(key).size().eq(expected["count"])
    complete=expected["last"].eq(data.end.dt.normalize()) & exact
    # At the calendar boundary, never assume a truncated week or month is finished.
    complete &= (data.index.end_time.normalize()<=calendar.max()) | (
        (data.index.end_time.normalize()-data.end.dt.normalize()).dt.days.eq(0))
    return data.loc[complete].set_index("end")[FIELDS]


def intraday(q,daily,adjustment):
    if q.empty:return {},["没有对应的 5 分钟数据。"]
    minutes=q.index.hour*60+q.index.minute
    possible=minutes.isin([*range(575,691,5),*range(785,901,5)])
    ok=(possible & ~q.index.duplicated(keep=False) & (q.index==q.index.floor("min")) &
        q[OHLC].gt(0).all(axis=1) & (q.volume>=0) & np.isfinite(q[FIELDS]).all(axis=1) &
        (q.high>=q[["open","low","close"]].max(axis=1)) & (q.low<=q[["open","high","close"]].min(axis=1)))
    labels=q.index.normalize()
    stats=ok.groupby(labels).agg(["sum","count"])
    good=stats.index[(stats["sum"]==48)&(stats["count"]==48)]
    good=good.intersection(daily.index.normalize()).intersection(adjustment.dropna().index)
    q=q.loc[labels.isin(good)].copy()
    notes=[]
    if len(stats)>len(good):notes.append(f"已排除 {len(stats)-len(good)} 个缺失、异常或无法复权的分钟交易日。")
    if q.empty:return {},notes+["没有完整的分钟交易日。"]
    q[OHLC]=q[OHLC].mul(adjustment.loc[q.index.normalize()].values,axis=0)
    validate_prices(q)
    if q.index[-1]<daily.index[-1]:notes.append("分钟行情早于日线，请核对各周期日期。")
    check=q.groupby(q.index.normalize()).agg(AGG).tail(20)
    sub=daily.copy()
    sub.index=sub.index.normalize()
    dif=(check[OHLC]/sub.loc[check.index,OHLC]-1).abs()
    gaps=(dif.max(axis=1)>1e-4).sum()
    if gaps:notes.append(f"最近 {len(check)} 个可比日有 {gaps} 天分钟汇总与日线高低开收差异超过 0.01%，日线以日线源为准。")
    if dif.iloc[-1][["open","close"]].max()>.005:
        return {},notes+["末日开收盘偏差超过 0.5%，停用分钟摘要。"]
    result={"5m":q}
    for name,step in (("15m",3),("30m",6),("60m",12),("5h",60)):
        bars=q.iloc[len(q)%step:]
        if len(bars)<step*2:continue
        result[name]=bars.assign(end=bars.index).groupby(np.arange(len(bars))//step).agg({**AGG,"end":"last"}).set_index("end")
    return result,notes


class Panel:
    def __init__(self,path):
        self.dates=pd.DatetimeIndex(pd.to_datetime([x.split()[0] for x in (path/"calendar.txt").read_text().splitlines()])).as_unit("ns")
        self.ids={k:i for i,k in enumerate((path/"names.txt").read_text().split())}
        self.arr={k:np.load(path/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in FIELDS+["flags"]}
        if any(z.shape!=(len(self.ids),len(self.dates)) for z in self.arr.values()):
            raise ValueError("前复权数据与股票或日期索引不一致。")

    def day(self,symbol,until):
        if symbol not in self.ids:return None
        j=self.ids[symbol]
        n=self.dates.searchsorted(until,side="right")
        if not n or self.arr["flags"][j,n-1]==2:return None
        valid=self.arr["volume"][j,:n]>0
        if not valid.any():return None
        return pd.DataFrame({k:self.arr[k][j,:n][valid] for k in FIELDS},index=self.dates[:n][valid])


class Library:
    def __init__(self,root):
        self.root=Path(root)
        self.panels=[]
        self.files={}
        self.fallback={}
        rt=self.root/"runtime_layer"
        self.tdx=rt/"tdx_data"
        self.names={}
        reports=sorted((rt/"reports").glob("all_ashare_*/universe.csv"),reverse=True)
        for report in reports:
            folder=report.parent
            for path in (folder/"universal_stock_rules/lifetime",folder/"all"):
                if (path/"names.txt").is_file() and (path/"close.npy").is_file():
                    self.panels.append(Panel(path))
            if self.panels:
                for item in pd.read_csv(report,encoding="utf-8-sig").itertuples():
                    rel=Path(item.source)
                    if not rel.drive and not rel.root and ".." not in rel.parts and rel.name=="daily_none.parquet":
                        self.files[item.symbol]=self.tdx/rel
                break
        for f in (rt/"data/market_parts").glob("bucket=*/*/daily_pre.parquet"):
            symbol=f.parent.name.replace("_",".")
            if re.fullmatch(r"(?:6\d{5}\.SH|[03]\d{5}\.SZ)",symbol):
                self.fallback[symbol]=f
        self.codes=sorted(set(self.files)|set(self.fallback))
        if not self.codes:
            raise ValueError("未发现沪深前复权行情，请先在数据工作台准备本地前复权日线。")
        for path in sorted((self.tdx/"source_snapshots").glob("*/T0002/hq_cache"),reverse=True):
            for suffix in ("sh","sz"):
                f=path/(suffix+"s.tnf")
                if not f.is_file():continue
                raw=f.read_bytes()
                if (len(raw)-50)%360:continue
                for i in range(50,len(raw),360):
                    code=raw[i:i+6].decode("ascii","ignore")+"."+suffix.upper()
                    self.names.setdefault(code,raw[i+31:i+62].split(b"\0",1)[0].decode("gbk",errors="replace").strip())
            if self.names:break
        self.calendar=self.panels[0].dates if self.panels else pd.DatetimeIndex([])
        cal=rt/"data/market_parts/_global/trade_calendar.parquet"
        if cal.is_file():
            schedule=pd.read_parquet(cal,columns=["date","is_trading_day"])
            extra=pd.DatetimeIndex(pd.to_datetime(schedule.loc[schedule.is_trading_day,"date"])).as_unit("ns")
            if len(self.calendar):
                extra=extra[extra>self.calendar[-1]]
            self.calendar=self.calendar.union(extra).sort_values()
        if not len(self.calendar):
            raise ValueError("没有可用的本地交易日历。")
        self.end=self.panels[0].dates[-1] if self.panels else max(_parquet(p).index.max() for p in self.fallback.values())
        self.end=min(self.end,pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize())

    def catalog(self):
        return {"stocks":[[k,self.names.get(k,"")] for k in self.codes],
                "last":self.end.date().isoformat(),"first":self.calendar[0].date().isoformat()}

    def load(self,code,asof=None):
        sym=normalize(code)
        if sym not in self.codes:raise ValueError("没有找到该沪深 A 股，请核对代码或选择本地列表中的股票。")
        if asof:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}",asof):
                raise ValueError("请使用有效的复盘日期。")
            until=pd.Timestamp(asof)
            if until>self.end:raise ValueError("超过本地数据截止日，请选择更早的日期。")
        else:until=self.end
        return self.snapshot(sym,until)

    @lru_cache(maxsize=14)
    def snapshot(self,sym,until):
        notes=[]
        source=""
        d=None
        for idx,panel in enumerate(self.panels):
            d=panel.day(sym,until)
            if d is not None:
                source="沪深历史前复权" if idx==0 else "沪深前复权（2011 年起）"
                break
        raw_path=self.files.get(sym)
        fallback=False
        if d is None:
            if sym not in self.fallback:
                raise ValueError("该日之前无可核验的前复权行情，可能尚未上市或存在复权事件缺口。")
            fallback=True
            file=self.fallback[sym]
            d=_parquet(file).loc[:until]
            d=d[d.volume>0]
            raw_path=file.with_name("daily_none.parquet")
            source="原研究池前复权"
        if len(d)<2:raise ValueError("该日期可用日线不足两根，请改选股票或日期。")
        validate_prices(d)
        last=d.index[-1]
        end=self.calendar.searchsorted(until,side="right")
        if not end:raise ValueError("所选日期早于本地交易日历。")
        target=self.calendar[end-1]
        lag=int(end-self.calendar.searchsorted(last,side="right"))
        if lag:notes.append(f"相对所选日期缺少最近 {lag} 个交易日，可能停牌、已退市或行情不完整。停用仓位计算。")
        if (not raw_path or not raw_path.is_file()
                or not raw_path.resolve().is_relative_to((self.root/"runtime_layer").resolve())):
            raise ValueError("缺少用于核对当前价格的未复权日线，暂停仓位测算。")
        raw=_parquet(raw_path).loc[:last]
        if last not in raw.index or raw.index.has_duplicates:
            raise ValueError("原始日线与前复权面板的末日未匹配。")
        # Re-anchor to the market price at the selected close, never a later corporate action.
        anchor=raw.at[last,"close"]/d.at[last,"close"]
        if not np.isfinite(anchor) or anchor<=0:raise ValueError("无法核对复权锚点。")
        d=d.copy()
        d[OHLC]*=anchor
        raw_end=raw.loc[last,OHLC].values.astype(float)
        if not np.allclose(raw_end,d.loc[last,OHLC].values.astype(float),rtol=1e-4,atol=1e-6):
            raise ValueError("末日开高低收与原始行情不一致，暂停信号。")
        ratio=(d.close/raw.close.reindex(d.index)).replace([np.inf,-np.inf],np.nan)
        d.index=d.index+pd.Timedelta(hours=15)
        frames={"day":d,"week":closed_periods(d,self.calendar,"W-FRI"),
                "month":closed_periods(d,self.calendar,"M")}
        minute=raw_path.with_name("5min_pre.parquet" if fallback else "5min_none.parquet")
        if minute.is_file():
            intr=_parquet(minute).loc[:last+pd.Timedelta(hours=15)]
            if not intr.empty:
                minute_adjust=pd.Series(anchor,index=ratio.index) if fallback else ratio
                parts,warnings=intraday(intr,d,minute_adjust)
                frames.update(parts);notes+=warnings
            else:notes.append("所选日期没有已下载的分钟行情。")
        else:notes.append("未收录该股 5 分钟行情。")
        sig=daily_signals(d,frames["week"])
        plan=describe(d,sig)
        states=sig.signal.where(sig.state_change,"").tolist()
        packed={}
        for k,name in PERIODS.items():
            if k in frames and len(frames[k])>=2:
                packed[k]=frame_snapshot(frames[k],name,states if k=="day" else None)
        risk_ok=not lag and plan["signal"]!="none"
        return dict(symbol=sym,name=self.names.get(sym,""),source=source,session=target.date().isoformat(),
                    last=self.end.date().isoformat(),lag=lag,notes=notes,frames=packed,plan=plan,
                    enabled=risk_ok,probability=outcomes(d,sig,self.calendar),min_cases=MIN_CASES,
                    fee=FEE,labels=list(NAMES),lengths=list(WINDOWS),periods=PERIODS,
                    lot=200 if sym.startswith(("688","689")) else 100)


@lru_cache(maxsize=1)
def library():
    return Library(PROJECT)
