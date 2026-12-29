"""Unconditional breakouts before ranking. Pure local event study, no signal retraining."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "ARROW_NUM_THREADS"):
    os.environ[k] = "1"
from guard_data import (np, pd, Market, OUT as PARENT, PRIOR, FLOOR, RESET, BUY, SELL,
                        VALID, BLOCK, JUMP, BUY_C, SELL_C, FEE, study_command, hac)
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
OUT = PARENT / "all_breaks"
EPS = 1.e-6
STEP = 64
BANDS = ("low", "middle", "above")
BOARDS = ("main", "gem", "star")
STYLES = ("fast", "at_high", "sprint_high", "light", "light_clear")
PERIODS = {"dev": (2019, 2023), "late": (2024, 2026)}


def check_dates(m):
    for name in ("past_windows", "windows"):
        f = pd.read_csv(PRIOR / (name + ".csv"))
        assert (f.last_label < f.first_test).all()
        assert (f.last_signal < f.last_label).all()
        assert (f.first_test == m.days[m.years.searchsorted(f.year)]).all()
    assert m.days[-1] == "2026-11-27"


def first_hit(up, down, gap_up, gap_down):
    """1 upper first, -1 lower first, 2 unresolved intraday order, 0 no touch."""
    a = np.where(up.any(1), up.argmax(1), up.shape[1])
    b = np.where(down.any(1), down.argmax(1), down.shape[1])
    code = np.sign(b-a).astype("i1")
    j = np.flatnonzero((a == b) & (a < up.shape[1]))
    code[j] = np.select([gap_up[j, a[j]], gap_down[j, a[j]]], [1, -1], 2)
    return code


def opportunities(out, bar, hl, r, t, last):
    """Each event ends at its own phase boundary. No future-filled decision data."""
    flags = bar["flag"]
    next_day = t+1 < last
    f = flags[r, np.minimum(t+1, last-1)]
    quoted = next_day & ((f & VALID) > 0)
    buy, sell = quoted & ((f & BUY) > 0), quoted & ((f & SELL) > 0)
    out.update(next_day=next_day, quoted=quoted, buy=buy, sell=sell)
    op = bar["op"][r, np.minimum(t+1, last-1)]
    close = bar["cl"][r,t]
    out["gap"] = np.where(quoted, op / close - 1., np.nan)
    for h in (20, 60):
        ready = t+h < last
        i = np.flatnonzero(ready)
        rows = r[i,None]
        dates = t[i,None] + np.arange(1,h+1)
        window = bar[rows, dates]
        available = (window["flag"] & VALID) != 0
        ok = ~np.any(window["flag"] & BLOCK, axis=1)
        clean = np.zeros(len(r), bool)
        clean[i] = ok
        out[f"ready{h}"] = ready
        out[f"clean{h}"] = clean
        out[f"end_free{h}"] = ready & ((flags[r, np.minimum(t+h, last-1)] & SELL_C) > 0)
        out[f"end_live{h}"] = ready & ((flags[r, np.minimum(t+h, last-1)] & VALID) > 0)
        # With no valid prints after t, an old position retains the previous mark.
        loc = np.maximum.accumulate(np.where(available, dates, t[i,None]), axis=1)[:, -1]
        mark = bar["cl"][r[i],loc]
        since = np.full(len(r), np.nan)
        since[i[ok]] = mark[ok]/close[i[ok]]-1
        out[f"since{h}"] = since
        value = np.full(len(r), np.nan)
        usable = ok & quoted[i]
        value[i[usable]] = mark[usable]/op[i[usable]]-1.
        out[f"r{h}"] = value
        if h == 60:
            count = np.zeros(len(r), "i1")
            count[i] = available.sum(1)
            out["live60"] = count
            use = usable & (count[i] >= 48)
            prices = hl[rows, dates]
            high = np.maximum(prices[:,:,1], np.maximum(window["op"], window["cl"]))
            low = np.minimum(prices[:,:,0], np.minimum(window["op"], window["cl"]))
            top, bottom = op[i,None]*1.2, op[i,None]*.90
            gu = available & (window["op"] >= top*(1.-1.e-10))
            gd = available & (window["op"] <= bottom*(1.+1.e-10))
            hit = first_hit(available & (high >= top*(1.-EPS)), available & (low <= bottom*(1.+EPS)), gu, gd)
            cl = first_hit(available & (window["cl"] >= top*(1.-1.e-10)),
                           available & (window["cl"] <= bottom*(1.+1.e-10)), gu, gd)
            for name, code in (("first", hit), ("first_close", cl)):
                dest = np.full(len(r), -9, "i1")
                dest[i[use]] = code[use]
                out[name] = dest


def batch(m, start):
    """Remap by stock slice. Even the largest inputs need no full-panel copy."""
    sl = slice(start, min(start+STEP, m.q.S))
    origin = m.e0 - 60
    def mm(a):
        return np.load(a.filename, mmap_mode="r")
    bar = mm(m.q.bars)[sl,origin:].copy()
    hl = mm(m.range)[sl,origin:].copy()
    past = mm(m.past)[:,:,2][:,sl].T.copy()
    live = mm(m.new)[:,:,2][:,sl].T.copy()
    rank = np.concatenate((past,live),axis=1)
    valid = (bar["flag"] & (VALID | BLOCK)) == VALID
    high = np.maximum(hl[:,:,1],np.maximum(bar["op"],bar["cl"]))
    base = pd.DataFrame(np.where(valid,high,np.nan).T).rolling(60,min_periods=60).max().to_numpy().T
    before = base[:,59:-1]
    eligible = np.isfinite(rank)
    complete = eligible & np.isfinite(before) & valid[:,60:]
    raw = complete & (bar["cl"][:,60:] > before*(1.+EPS))
    # Use only hit dates for this loop, and consume the interval regardless of score or fill.
    kept = np.zeros_like(raw)
    for k, mask in enumerate(raw):
        again = 0
        for j in np.flatnonzero(mask):
            if j >= again:
                kept[k,j] = True
                again = j+20
    counts = []
    for label,(y0,y1) in PERIODS.items():
        section = slice(m.jan(y0)-m.e0,m.jan(y1+1)-m.e0)
        counts.append(dict(phase=label,eligible=eligible[:,section].sum(),
                           complete=complete[:,section].sum(),raw=raw[:,section].sum(),
                           kept=kept[:,section].sum()))
    kept[:,:m.c0-m.e0] = False
    r,j = np.nonzero(kept)
    if not len(r):
        return counts,None
    t = j+60
    date = t+origin
    s = start+r
    score = rank[r,j]
    np.testing.assert_array_equal(score,m.rank(date,s))
    close = bar["cl"][r,t]
    r5 = close/bar["cl"][r,t-5]-1.
    fast = r5 > .10+1.e-10
    at_high = high[r,t] <= close*(1.+EPS)
    vol = mm(m.q.f)["vol"][s,date]
    is_light = (vol > 0.) & (vol < 1.)
    recent = bar["flag"][r[:,None],t[:,None]-np.arange(6)]
    limit = ((recent & (VALID | BUY_C | JUMP)) == VALID).any(1)
    years = m.years[date]
    q = (m.days[date].astype("datetime64[M]").astype(int) % 12)//3+1
    data = dict(s=s.astype("i2"),signal=date.astype("i2"),year=years.astype("i2"),
                quarter=q.astype("i1"),board=m.board[s].astype("i1"),rank=score,
                band=np.where(score<=FLOOR,0,np.where(score<=RESET,1,2)).astype("i1"),
                vol=vol,r5=r5,fast=fast,at_high=at_high,sprint_high=fast & at_high,
                light=is_light,light_clear=is_light & ~limit)
    last = np.where(years<2024,m.jan(2024),m.n)-origin
    opportunities(data,bar,hl,r,t,last)
    return counts,pd.DataFrame(data)


def held_at_close(m, events):
    """Reconstruct actual historical middle-rule inventory at the signal close.

    Every sale (including a first deferred purchase) starts a cash interval.
    Compare only the position of each date relative to already-started intervals.
    """
    accounts = pd.read_parquet(PRIOR/"reentry_long.parquet",filters=[("rule","=","middle")],
                               columns=["s","first","held"],use_threads=False)
    intervals = pd.read_parquet(PRIOR/"recovery_intervals.parquet",
                                columns=["s","sold","back"],use_threads=False)
    start = np.full(m.q.S,m.n+1,int)
    start[accounts.s] = accounts["first"]
    key = intervals.s.to_numpy()*(m.n+1)+intervals.sold.to_numpy()
    order = np.argsort(key)
    dates = key[order]
    end = (intervals.s.to_numpy()*(m.n+1)+intervals.back.to_numpy())[order]
    assert np.all(end[:-1]<=dates[1:])
    def inventory(s,t):
        position = s*(m.n+1)+t
        j = np.searchsorted(dates,position,side="right")-1
        cash = (j>=0) & (position<end[j])
        return (t>=start[s]) & ~cash
    np.testing.assert_array_equal(inventory(accounts.s.to_numpy(),m.n-1),accounts.held)
    s,t = events.s.to_numpy(int),events.signal.to_numpy(int)
    events["covered"] = start[s]<m.n
    events["started"] = t>=start[s]
    events["held"] = inventory(s,t)
    assert events.held[events.sold.notna()].all()


def build(m):
    check_dates(m)
    counts, parts = [], []
    for start in range(0,m.q.S,STEP):
        rows, part = batch(m,start)
        counts.extend(rows)
        if part is not None:
            parts.append(part)
    events = pd.concat(parts,ignore_index=True)
    totals = pd.DataFrame(counts).groupby("phase").sum().reset_index()
    assert totals.kept.sum() == len(events)
    assert (events.groupby("s").signal.diff().dropna()>=20).all()
    # This link is descriptive. It never enters breakout eligibility or deduplication.
    old = pd.read_parquet(PRIOR/"recovery_intervals.parquet",columns=["s","signal","sold"],
                          filters=[("initial","=",False)],use_threads=False)
    cut = m.jan(2024)
    old = old[(old.signal>=cut)|(old.sold<cut)]
    events = events.merge(old,on=["s","signal"],how="left",validate="1:1")
    held_at_close(m,events)
    sold = events.sold.notna()
    assert (events.band[sold] == 0).all()
    assert (events.sell[sold] == (events.sold[sold] == events.signal[sold]+1)).all()
    assert np.all((events["first"] != -9) == (events.r60.notna() & (events.live60>=48)))
    assert np.all(events.loc[events.buy, "quoted"])
    for h in (20,60):
        assert events[f"r{h}"].notna().equals(events.quoted & events[f"clean{h}"])
    events.to_parquet(OUT/"events.parquet",index=False)
    totals.to_csv(OUT/"population.csv",index=False,encoding="utf-8-sig")
    print(totals.to_string(index=False),flush=True)
    return events


def subsets(x):
    yield "all", np.ones(len(x),bool)
    for y in np.unique(x.year):
        yield str(y), x.year.to_numpy()==y
    for q in range(1,5):
        yield "Q"+str(q), x.quarter.to_numpy()==q
    for j,board in enumerate(BOARDS):
        yield board, x.board.to_numpy()==j
    for col in STYLES:
        yield col, x[col].to_numpy()


def outcomes(x,h):
    """Common conditioning sets, all prices measured from the next opening."""
    ready = x[f"ready{h}"].to_numpy()
    clean = x[f"clean{h}"].to_numpy()
    raw = x[f"r{h}"].to_numpy()
    held = np.isfinite(raw)
    buy = x.buy.to_numpy()
    sell = x.sell.to_numpy()
    # A skipped new purchase never carries a later corporate-action exposure.
    plan = ready & (~buy | clean)
    net = (1.+raw)*(1.-FEE)/(1.+FEE)-1.
    # Return, net-if-purchased, win and left tail, plus an origin at the prior close.
    metrics = {"ret":raw, "gain":raw>0, "up20":raw>=.2-1.e-10,
               "down10":raw<=-.1+1.e-10, "gap":x.gap.to_numpy(),
               "from_close":x[f"since{h}"].to_numpy()}
    yield "opportunity", held, metrics
    yield "held", held & x.held.to_numpy(), metrics
    yield "sellable", held & sell, metrics
    yield "old_sale", held & sell & x.sold.notna().to_numpy(), metrics
    yield "buyable", held & buy, {**metrics,"net":net}
    yield "planned", plan, {"ret":np.where(buy,raw,0.),"net":np.where(buy,net,0.),
                            "gain":buy & (net>0.), "fill":buy}
    if h==60:
        code = x["first"].to_numpy()
        valid = code!=-9
        touch = dict(upper=code==1, lower=code==-1, tie=code==2, neither=code==0,
                     upper_close=x.first_close.to_numpy()==1, lower_close=x.first_close.to_numpy()==-1)
        for label,mask in [("touch",valid),("touch_buy",valid & buy),
                           ("touch_held",valid & x.held.to_numpy()),
                           ("touch_sell",valid & sell),("touch_old",valid & sell & x.sold.notna().to_numpy())]:
            yield label, mask, touch


def aggregate(day, band, board, values, by_board):
    """Per-date x exchange board x band cell means without simulated draws."""
    nb = 3 if by_board else 1
    cells = 3*(nb*day + (board if by_board else 0)) + band
    shape = (int(day.max())+1,nb,3)
    def counts(weight=None):
        return np.bincount(cells,weights=weight,minlength=int(np.prod(shape))).reshape(shape)
    size = counts()
    means = {name:counts(val)/np.maximum(size,1) for name,val in values.items()}
    return size, means


def summarize(x, phase):
    levels, pairs, coverage = [], [], []
    for selection, which in subsets(x):
        d = x[which]
        if not len(d):
            continue
        base = dict(phase=phase,segment=selection)
        band = d.band.to_numpy(int)
        s = d.s.to_numpy()
        t = d.signal.to_numpy(int)
        date = t-t.min()
        board = d.board.to_numpy(int)
        for j, label in enumerate(BANDS):
            u = d[band==j]
            nxt = u.next_day
            old = u.sold.notna()
            rec = dict(**base,band=label,n=len(u),days=u.signal.nunique(),stocks=u.s.nunique(),
                       unknown=(~nxt).sum(),observed=nxt.sum(),no_quote=(nxt & ~u.quoted).sum(),
                       cannot_buy=(u.quoted & ~u.buy).sum(),can_buy=u.buy.sum(),can_sell=u.sell.sum(),
                       cannot_sell=(u.quoted & ~u.sell).sum(),old_sales=old.sum(),
                       covered=u.covered.sum(),started=u.started.sum(),held=u.held.sum(),
                       held_sellable=(u.held & u.sell).sum(),held_not_buyable=(u.held & nxt & ~u.buy).sum(),
                       immediate=(old & u.sell).sum(),delayed=(old & ~u.sell).sum())
            for h in (20,60):
                ready = u[f"ready{h}"]
                clean = u[f"clean{h}"]
                rec[f"pending{h}"] = (~ready).sum()
                rec[f"barrier{h}"] = (ready & ~clean).sum()
                rec[f"stale{h}"] = (clean & u.quoted & ~u[f"end_live{h}"]).sum()
                rec[f"locked_or_stale{h}"] = (clean & u.quoted & ~u[f"end_free{h}"]).sum()
            rec["short_coverage"] = (u.r60.notna() & (u.live60<48)).sum()
            coverage.append(rec)
        for h in (20,60):
            for mode, keep, metrics in outcomes(d,h):
                if not keep.any():
                    continue
                meta = dict(**base,horizon=h,route=mode)
                vals = {k:v[keep] for k,v in metrics.items()}
                assert all(np.isfinite(v).all() for v in vals.values())
                for by_board in (False,True):
                    if by_board and selection in BOARDS:
                        continue
                    size, means = aggregate(date[keep],band[keep],board[keep],vals,by_board)
                    if not by_board:
                        for j,label in enumerate(BANDS):
                            inside = band[keep]==j
                            active = size[:,0,j]>0
                            if not inside.any():
                                continue
                            row = dict(**meta,band=label,n=inside.sum(),days=active.sum(),
                                       stocks=len(np.unique(s[keep][inside])))
                            for k,v in vals.items():
                                row[k] = means[k][active,0,j].mean()
                                row[k+"_events"] = v[inside].mean()
                            if "ret" in vals:
                                row["median_events"] = np.median(vals["ret"][inside])
                            levels.append(row)
                    if mode in ("old_sale","touch_old"):
                        continue
                    for comparison, group in (("three",[0,1,2]),("vs_middle",[0,1]),("vs_above",[0,2])):
                        n = size[:,:,group].min(2)
                        units = n.sum(1)
                        days = units>0
                        if not days.any():
                            continue
                        # Equal numbers within each date-board cell. Aggregate within each
                        # date by paired sample counts, then weight trading dates equally.
                        for target in group[1:]:
                            row = dict(**meta, match="date_board" if by_board else "date",
                                       comparison=comparison,vs=BANDS[target],days=days.sum(),
                                       matched_per_band=units.sum(),cells=(n>0).sum())
                            for k,v in means.items():
                                left = (v[:,:,0]*n).sum(1)/np.maximum(units,1)
                                right = (v[:,:,target]*n).sum(1)/np.maximum(units,1)
                                diff = left-right
                                row["low_"+k] = left[days].mean()
                                row["other_"+k] = right[days].mean()
                                row["gap_"+k] = diff[days].mean()
                                row["weighted_gap_"+k] = np.average(diff,weights=units)
                                if k in ("ret","upper","lower","net"):
                                    ci = hac(np.where(days,diff,np.nan),2*h)
                                    row["lo_"+k] = ci["lo"]
                                    row["hi_"+k] = ci["hi"]
                            pairs.append(row)
    return pd.DataFrame(coverage), pd.DataFrame(levels), pd.DataFrame(pairs)


def low_structure(x,phase):
    """Additional diagnostic. Compare each predefined style with other low breakouts."""
    d = x[x.band==0]
    rows = []
    for h in (20,60):
        for mode,keep,metrics in outcomes(d,h):
            if not keep.any():
                continue
            t = d.signal.to_numpy(int)[keep]
            t = t-t.min()
            board = d.board.to_numpy(int)[keep]
            values = {k:v[keep] for k,v in metrics.items()}
            for style in STYLES:
                tag = (~d[style].to_numpy()[keep]).astype(int)
                for by_board in (False,True):
                    size, means = aggregate(t,tag,board,values,by_board)
                    n = size[:,:,:2].min(2)
                    units = n.sum(1)
                    days = units>0
                    if not days.any():
                        continue
                    row = dict(phase=phase,style=style,horizon=h,route=mode,
                               match="date_board" if by_board else "date",
                               days=days.sum(),matched_per_side=units.sum())
                    for k,v in means.items():
                        left = (v[:,:,0]*n).sum(1)/np.maximum(units,1)
                        right = (v[:,:,1]*n).sum(1)/np.maximum(units,1)
                        row["style_"+k] = left[days].mean()
                        row["rest_"+k] = right[days].mean()
                        row["diff_"+k] = (left-right)[days].mean()
                    rows.append(row)
    return pd.DataFrame(rows)


def report(ledger, levels, pairs):
    lines = ["# 全部合格股日的 60 日突破", "",
             "同股 20 日只取第一个突破，随后按当日 C 分位分组。低档为后 10%，中档高于 10% 至 50%，上档高于 50%。"
             "开发期为 2019—2023，后段为 2024—2026-11-27，各期末分别截断。", "",
             "## 次开是否可成交", "",
             "|阶段|档|突破|次开未到|次开无报价|次开有报价但不可买|次开可买|原账户持有|旧记录实卖|其中次开卖|",
             "|--|--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in ledger[ledger.segment=="all"].itertuples():
        lines.append(f"|{r.phase}|{r.band}|{r.n}|{r.unknown}|{r.no_quote}|{r.cannot_buy}|"
                     f"{r.can_buy}|{r.held}|{r.old_sales}|{r.immediate}|")
    lines += ["", "## 各档独立按日期等权", "",
              "机会指次开有报价，已有持仓者可观察不卖的价格变化。可买要求次开允许新买。"
              "计划指次开不可买时留现金，净收益各边收 0.1%，固定终点为估值。原卖出仅限旧记录在次开真的卖出，未计推迟。"
              "下表除计划外均列价格变化。原持仓为旧账户信号收盘实际持有且次开有报价的子集。", "",
              "|阶段|档|条件|20 日样本|20 日|60 日样本|60 日|先涨 20%|先跌 10%|顺序不明|均未触及|路径样本|",
              "|--|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for (phase,band),u in levels[levels.segment=="all"].groupby(["phase","band"],sort=False):
        for route,touch,name in [("opportunity","touch","机会"),("sellable","touch_sell","可卖"),
                                  ("held","touch_held","原持仓"),
                                  ("buyable","touch_buy","可买"),("planned",None,"计划净值"),
                                  ("old_sale","touch_old","原卖出")]:
            v = u[u.route==route].set_index("horizon")
            if len(v)!=2:
                continue
            z = "net" if route=="planned" else "ret"
            desc = (f"|{phase}|{band}|{name}|{v.loc[20,'n']}|{v.loc[20,z]:.2%}|"
                    f"{v.loc[60,'n']}|{v.loc[60,z]:.2%}|")
            if touch:
                w = u[u.route==touch].iloc[0]
                desc += f"{w.upper:.2%}|{w.lower:.2%}|{w.tie:.2%}|{w.neither:.2%}|{w.n}|"
            else:
                desc += "—|—|—|—|—|"
            lines.append(desc)
    lines += ["", "## 低分突破的价格和成交量", "",
              "下表按各组自身的信号日等权。缩量指当日成交量小于此前 20 日平均。"
              "再排除近六日有收盘涨停代理的记录后，旧账户实际卖出的数量可能很少。", "",
              "|阶段|条件|突破|原持仓|次开实卖|次开可买|次开缺口¹|20 日|60 日|",
              "|--|--|--:|--:|--:|--:|--:|--:|--:|"]
    for r in ledger[(ledger.band=="low") & ledger.segment.isin(STYLES)].itertuples():
        q = levels[(levels.band=="low") & (levels.route=="opportunity") &
                   (levels.phase==r.phase) & (levels.segment==r.segment)].set_index("horizon")
        lines.append(f"|{r.phase}|{r.segment}|{r.n}|{r.held}|{r.immediate}|{r.can_buy}|"
                     f"{q.loc[20,'gap']:.2%}|{q.loc[20,'ret']:.2%}|{q.loc[60,'ret']:.2%}|")
    lines += ["", "¹ 缺口使用与 20 日相同的已成熟记录。收益按次开有报价的机会计算。"
              "同日低档内条件组与其余突破的补充对照见 low_structure.csv。",
              "", "## 同日三档等量配对", "",
              "同日同板块时只保留该板块三档齐全的单元格。每个单元格按最少一档的数量配对，"
              "逐日等权。差值均为低档减对照档。括号为考虑日期重叠的探索性 95% 区间，未做多重检验校正。", "",
              "|阶段|条件|配对|对照档|天数|每档匹配数|低档|对照|低档减对照|按匹配数加权差|",
              "|--|--|--|--|--:|--:|--:|--:|--|--:|"]
    p = pairs[(pairs.segment=="all") & (pairs.comparison=="three")]
    for r in p.itertuples():
        if r.route not in ("opportunity","buyable","planned","touch","touch_buy"):
            continue
        for k in (["upper","lower"] if r.route.startswith("touch") else
                  ["net" if r.route=="planned" else "ret"]):
            rec = r._asdict()
            lines.append(f"|{r.phase}|{r.route} {r.horizon} {k}|{r.match}|{r.vs}|{r.days}|"
                         f"{r.matched_per_band}|{rec['low_'+k]:.2%}|{rec['other_'+k]:.2%}|"
                         f"{rec['gap_'+k]:+.2%} ({rec['lo_'+k]:+.2%}, {rec['hi_'+k]:+.2%})|"
                         f"{rec['weighted_gap_'+k]:+.2%}|")
    lines += ["", "板块、季度、年份及价格成交量状态单列在 levels.csv 和 pairs.csv 中。"
              "先触及的分母要求 60 日内至少 48 日有报价。原始涨跌按次开起算，信号收盘至次开差在 gap 列。"
              "仅为局部事件结果，不能推算连续账户收益。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    m=Market()
    events=build(m)
    parts=[summarize(events[events.year.between(*years)],name) for name,years in PERIODS.items()]
    data=[pd.concat(items,ignore_index=True) for items in zip(*parts)]
    for name,df in zip(("coverage","levels","pairs"),data):
        df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
    structure = pd.concat([low_structure(events[events.year.between(*years)],name)
                           for name,years in PERIODS.items()],ignore_index=True)
    structure.to_csv(OUT/"low_structure.csv",index=False,encoding="utf-8-sig")
    report(*data)
    print(OUT/"summary.md")


if __name__=="__main__":
    with study_command(OUT):
        run()
