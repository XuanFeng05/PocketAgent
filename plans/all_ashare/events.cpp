#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
bool reversePriority = false;
struct Bar {
  double o, h, l, c, v;
};
struct Point {
  double o = 0, h = 0, l = 0, c = 0, tr = 0, v = 0;
};
struct Feature {
  bool twoWeakWeeks = false;
  bool present = false, trad = false, ready = false, eup = false, A = false,
       B = false, gapSetup = false;
  int weeks = 0;
  bool wk[5] = {};
  double c = 0, h = 0, l = 0, priorLow = 0, fi[3] = {}, atr = 0, ema = 0,
         ictstop = 0, limit = 0;
};
struct State {
  bool twoWeakWeeks = false;
  int count = 0, weeks = 0, sweep = -1;
  double sl = 0, line = 0, atr = 0, efi[3] = {}, lastfi = 0, e13 = 0, e26 = 0,
         w13 = 0, w26 = 0, fast[5] = {}, slow[5] = {}, dea[5] = {},
         hist[5] = {};
  bool up[5] = {}, eup = false;
  Point ring[22];
  Feature update(const Bar &b, int day, int weekStart, bool weekEnd,
                 int start) {
    if (!isfinite(b.c)) {
      if (count)
        *this = State();
      return Feature();
    }
    Feature y;
    y.present = true;
    y.trad = b.v > 0;
    y.c = b.c;
    y.h = b.h;
    y.l = b.l;
    auto back = [&](int n) -> Point & { return ring[(count - n + 22) % 22]; };
    double prev = count ? back(1).c : b.c;
    double tr = max({b.h - b.l, abs(b.h - prev), abs(b.l - prev)});
    double force = (b.c - prev) * b.v, oldfi = efi[1], oldoldfi = lastfi;
    for (int k = 0; k < 3; k++) {
      double a = 2. / (k + 2);
      efi[k] = a * force + (1 - a) * efi[k];
      y.fi[k] = efi[k];
    }
    lastfi = oldfi;
    y.priorLow = count ? back(1).l : b.l;
    if (count < 14)
      atr += tr / 14.;
    else
      atr = atr * (13. / 14) + tr / 14.;
    if (count == 0) {
      e13 = e26 = b.c;
    } else {
      e13 = 2. / 14 * b.c + 12. / 14 * e13;
      e26 = 2. / 27 * b.c + 25. / 27 * e26;
    }
    y.ema = e26;
    y.atr = atr;
    if (weekEnd && count >= day - weekStart) {
      weeks++;
      double p13 = w13, p26 = w26;
      w13 = weeks == 1 ? b.c : 2. / 14 * b.c + 12. / 14 * p13;
      w26 = weeks == 1 ? b.c : 2. / 27 * b.c + 25. / 27 * p26;
      eup = weeks > 1 && w13 > p13 && w26 > p26;
      int ff[] = {12, 10, 14, 12, 12}, ss[] = {26, 26, 26, 24, 28};
      for (int k = 0; k < 5; k++) {
        double af = 2. / (ff[k] + 1), as = 2. / (ss[k] + 1);
        fast[k] = weeks == 1 ? b.c : af * b.c + (1 - af) * fast[k];
        slow[k] = weeks == 1 ? b.c : as * b.c + (1 - as) * slow[k];
        double dif = fast[k] - slow[k];
        dea[k] = weeks == 1 ? dif : .2 * dif + .8 * dea[k];
        double x = dif - dea[k];
        if (k == 0)
          twoWeakWeeks = weeks >= 3 && !up[k] && x <= hist[k];
        up[k] = weeks > 1 && x > hist[k];
        hist[k] = x;
      }
    }
    y.weeks = weeks;
    copy(up, up + 5, y.wk);
    y.twoWeakWeeks = twoWeakWeeks;
    y.eup = eup;
    y.ready = weeks >= 27 && count >= 13 && atr > 0 && eup && y.trad;
    double lower = min(e13, e26), upper = max(e13, e26);
    y.A = (b.l >= lower && b.l <= upper);
    y.B = (b.l >= lower - atr && b.l <= upper && efi[1] < 0 && efi[1] > oldfi &&
           oldfi > oldoldfi && oldfi != 0 && abs(efi[1] / oldfi) < .5);
    if (day >= start && sweep >= 0) {
      if (b.l <= sl || day > sweep + 6) {
        sweep = -1;
      } else if (day >= sweep + 2 && count >= 15) {
        auto a = back(2), mid = back(1);
        double sum = 0;
        for (int d = 2; d <= 15; d++)
          sum += back(d).tr;
        if (mid.c > mid.o && mid.c - mid.o >= sum / 14. && mid.c > line &&
            b.l > a.h && mid.l <= a.h && mid.h >= b.l && a.v > 0 && mid.v > 0 &&
            y.trad) {
          y.gapSetup = true;
          y.ictstop = sl;
          y.limit = (b.l + a.h) / 2;
          sweep = -1;
        }
      }
    }
    if (day >= start && sweep < 0 && count >= 20 && y.trad) {
      double low = back(1).l;
      for (int d = 2; d <= 20; d++)
        low = min(low, back(d).l);
      if (b.l < low && b.c > low) {
        sweep = day;
        sl = b.l;
        line = back(1).h;
        for (int d = 2; d <= 5; d++)
          line = max(line, back(d).h);
      }
    }
    ring[count % 22] = {b.o, b.h, b.l, b.c, tr, b.v};
    count++;
    return y;
  }
};
struct Cfg {
  bool requireTwoWeakWeeks = false;
  string name;
  int family = 0;
  bool wEntry = true, wExit = true, pull = true, trigger = true,
       lossExit = false;
  int macd = 0, force = 1, R = 2, comb = 0;
  bool close = false, lowfirst = false, priorExit = false;
};
vector<Cfg> configs(bool weeklyComparison) {
  if (weeklyComparison) {
    Cfg full, confirmed, noExit;
    full.name = "triple_full";
    confirmed.name = "triple_two_weak";
    confirmed.requireTwoWeakWeeks = true;
    noExit.name = "triple_exit_off";
    noExit.wExit = false;
    return {full, confirmed, noExit};
  }
  vector<Cfg> v;
  for (string n : {"full", "entry_off", "exit_off", "both_off", "loss_exit",
                   "no_pullback", "no_trigger", "fast10", "fast14", "slow24",
                   "slow28", "force1", "force3"}) {
    Cfg c;
    c.name = "triple_" + n;
    c.wEntry = n != "entry_off" && n != "both_off";
    c.wExit = n != "exit_off" && n != "both_off";
    c.lossExit = n == "loss_exit";
    c.pull = n != "no_pullback";
    c.trigger = n != "no_trigger";
    if (n == "fast10")
      c.macd = 1;
    if (n == "fast14")
      c.macd = 2;
    if (n == "slow24")
      c.macd = 3;
    if (n == "slow28")
      c.macd = 4;
    if (n == "force1")
      c.force = 0;
    if (n == "force3")
      c.force = 2;
    v.push_back(c);
  }
  for (int r : {1, 2}) {
    Cfg c;
    c.family = 1;
    c.R = r;
    c.name = "ict_" + to_string(r) + "R";
    v.push_back(c);
  }
  for (int k = 0; k < 3; k++)
    for (bool cls : {false, true})
      for (bool lp : {false, true}) {
        Cfg c;
        c.family = 2;
        c.comb = k;
        c.close = cls;
        c.lowfirst = lp;
        c.name = string("ema_") +
                 (k == 0   ? "OR"
                  : k == 1 ? "wideAND"
                           : "bandAND") +
                 (cls ? "_close" : "_open") + (lp ? "_OLHC" : "_OHLC");
        v.push_back(c);
      }
  for (bool lp : {false, true}) {
    Cfg c;
    c.family = 2;
    c.comb = 2;
    c.lowfirst = lp;
    c.priorExit = true;
    c.name = string("ema_bandAND_priorLow_") + (lp ? "OLHC" : "OHLC");
    v.push_back(c);
  }
  return v;
}
struct Pos {
  int entry = -1, exit = -999, expire = -1, below = 0;
  bool pending = false, activated = false;
  double ep = 0, stop = 0, tgt = 0, atr = 0, peak = 0, limit = 0, os = 0;
  array<double, 3> units{}, wallet{1, 1, 1};
};
struct Signal {
  bool ok = false;
  double stop = 0, trigger = 0, atr = 0;
};
bool emaSig(Feature const &f, Cfg const &c) {
  return f.ready && (c.comb == 0   ? (f.A || f.B)
                     : c.comb == 1 ? f.B
                                   : (f.A && f.B));
}
Signal setup(const Feature &p, const Feature &f, const Cfg &c, Pos &q,
             const Bar &b, int i, int start) {
  Signal s;
  if (q.entry >= 0 || q.exit == i || !f.trad)
    return s;
  if (c.family == 0) {
    s.trigger = p.h;
    s.stop = min(p.l, p.priorLow);
    s.ok = p.trad && p.weeks >= 100 && (!c.wEntry || p.wk[c.macd]) &&
           (!c.pull || p.fi[c.force] < 0) &&
           s.stop < (c.trigger ? s.trigger : b.o);
  } else if (c.family == 1) {
    if (q.expire < i || b.o <= q.os) {
      q.expire = -1;
      return s;
    }
    s.ok = true;
    s.stop = q.os;
    s.trigger = q.limit;
  } else {
    const Feature &x = c.close ? f : p;
    s.ok = emaSig(x, c) && (c.close || (i > start && q.exit != i - 1));
    s.atr = x.atr;
  }
  return s;
}
void advancePeak(Pos &q, double x, const Cfg &c) {
  q.peak = max(q.peak, x);
  if (q.peak > q.ep + q.atr)
    q.activated = true;
  if (q.activated && !c.priorExit)
    q.stop = max(q.stop, q.peak - .25 * q.atr);
}
double walk(Pos &q, const Bar &b, const Cfg &c, bool sellable) {
  double pts[] = {b.o, c.lowfirst ? b.l : b.h, c.lowfirst ? b.h : b.l, b.c};
  for (int k = 0; k < 4; k++) {
    if (!q.pending && (k == 0 || pts[k] < pts[k - 1]) && pts[k] <= q.stop) {
      if (sellable)
        return k == 0 ? pts[k] : q.stop;
      q.pending = true;
    }
    advancePeak(q, pts[k], c);
  }
  return 0;
}
struct Book {
  Cfg c;
  bool shared, stress;
  vector<Pos> a;
  vector<int> held, justOpen;
  array<double, 3> cash{}, nav{}, initial{}, feeSum{}, turn{};
  int todayFills = 0, todayWins = 0, todayCloses = 0, poolN = 0;
  double sumTrade = 0;
  long long nt = 0, nw = 0;
  ofstream *fills;
  const vector<string> *names;
  Book(Cfg cfg, bool sh, bool st, int n, ofstream *f, const vector<string> *nm)
      : c(cfg), shared(sh), stress(st), a(n), fills(f), names(nm) {
    cash.fill(1.);
    nav.fill(1.);
  }
  static double fee(int k) { return k * .001; }
  void enter(int j, int i, const string &day, double price, const Signal &s,
             const Bar &b, const Feature &f) {
    auto &q = a[j];
    q.entry = i;
    q.ep = q.peak = price;
    q.pending = false;
    q.below = 0;
    q.activated = false;
    q.atr = s.atr;
    q.stop = c.family == 2 ? price - .5 * q.atr : s.stop;
    q.tgt = price + c.R * (price - q.stop);
    if (c.family == 1)
      q.expire = -1;
    for (int k = 0; k < 3; k++) {
      double budget = shared ? min(initial[k] / 5., cash[k]) : q.wallet[k];
      q.units[k] = budget * (1 - fee(k)) / price;
      if (shared) {
        cash[k] -= budget;
        feeSum[k] += budget * fee(k);
        turn[k] += budget;
      }
    }
    if (shared) {
      held.push_back(j);
      *fills << day << ',' << c.name << ',' << stress << ',' << (*names)[j]
             << ",B," << setprecision(13) << price << ',' << q.units[1]
             << ",0\n";
    }
    if (c.family == 2 && !c.close)
      walk(q, b, c, false);
    if (c.family != 2 && b.l <= q.stop)
      q.pending = true;
    todayFills++;
  }
  void sell(int j, int i, const string &day, double px) {
    auto &q = a[j];
    double rtn = px / q.ep * .999 * .999 - 1;
    for (int k = 0; k < 3; k++) {
      double val = q.units[k] * px;
      if (shared) {
        cash[k] += val * (1 - fee(k));
        feeSum[k] += val * fee(k);
        turn[k] += val;
      } else
        q.wallet[k] = val * (1 - fee(k));
      q.units[k] = 0;
    }
    if (shared) {
      *fills << day << ',' << c.name << ',' << stress << ',' << (*names)[j]
             << ",S," << setprecision(13) << px << ",0," << rtn << "\n";
    }
    q.entry = -1;
    q.exit = i;
    q.pending = false;
    todayFills++;
    todayCloses++;
    todayWins += (rtn > 1e-12);
    nt++;
    nw += (rtn > 1e-12);
    sumTrade += rtn;
  }
  void closeCheck(Pos &q, const Feature &f, double priorL, int i) {
    if (c.family == 2 && (!c.close || q.entry < i)) {
      q.below = f.c < f.ema ? q.below + 1 : 0;
      if (q.below >= 3 || (c.priorExit && q.activated && f.c < priorL))
        q.pending = true;
    }
    if (c.family == 1 && i - q.entry + 1 >= 20)
      q.pending = true;
  }
  void run(int i, int start, const string &day, const vector<Bar> &bars,
           const vector<Feature> &prev, const vector<Feature> &now,
           const vector<double> &prevmark, const vector<int> &ages,
           const vector<char> &inception, ofstream &out) {
    int n = a.size();
    todayFills = todayWins = todayCloses = 0;
    feeSum.fill(0);
    turn.fill(0);
    auto openmark = [&](int j) {
      return now[j].present ? bars[j].o
                            : ((bars[j].v == -2 || (stress && ages[j] >= 60))
                                   ? 0.
                                   : prevmark[j]);
    };
    auto closemark = [&](int j) {
      return now[j].present ? bars[j].c : openmark(j);
    };
    if (shared) {
      initial = cash;
      for (int j : held)
        for (int k = 0; k < 3; k++)
          initial[k] += a[j].units[k] * openmark(j);
    }
    int oldCount = 0;
    vector<pair<int, double>> late;
    auto risk = [&](int j) {
      auto &q = a[j];
      if (q.entry < 0)
        return;
      const auto &b = bars[j];
      const auto &f = now[j];
      const auto &p = prev[j];
      oldCount++;
      if (!f.present) {
        if (b.v == -2) {
          sell(j, i, day, 0);
          oldCount--;
          return;
        }
        q.pending = true;
        return;
      }
      bool blocked =
          stress && f.trad && abs(b.h - b.l) < 1e-9 && b.o < prevmark[j] * .953;
      if (c.family == 0 && c.wExit && !p.wk[c.macd] &&
          (!c.requireTwoWeakWeeks || p.twoWeakWeeks) &&
          (!c.lossExit || p.c <= q.ep))
        q.pending = true;
      bool switchOpen =
          q.pending || b.o <= q.stop || (c.family == 1 && b.o >= q.tgt);
      if (f.trad && !blocked && switchOpen) {
        sell(j, i, day, b.o);
        oldCount--;
        return;
      }
      double px = 0;
      if (c.family == 2)
        px = walk(q, b, c, f.trad && !blocked);
      else if (b.l <= q.stop) {
        if (f.trad && !blocked)
          px = q.stop;
        else
          q.pending = true;
      } else if (c.family == 1 && f.trad && !blocked && b.h >= q.tgt)
        px = q.tgt;
      if (blocked && switchOpen)
        q.pending = true;
      if (px)
        late.push_back({j, px});
    };
    if (shared) {
      for (int j : held)
        risk(j);
    } else {
      for (int j = 0; j < n; j++)
        risk(j);
    }
    auto clean = [&]() {
      if (shared)
        held.erase(remove_if(held.begin(), held.end(),
                             [&](int j) { return a[j].entry < 0; }),
                   held.end());
    };
    clean();
    int reserved = oldCount;
    // Signal-close controls can redeploy proceeds at close, after all intraday
    // exits.
    if (c.close) {
      for (auto [j, px] : late)
        sell(j, i, day, px);
      late.clear();
      clean();
      reserved = shared ? held.size() : 0;
      if (shared) {
        initial = cash;
        for (int j : held)
          for (int k = 0; k < 3; k++)
            initial[k] += a[j].units[k] * closemark(j);
      }
    }
    for (int order = 0; order < n; order++) {
      int j = shared && reversePriority ? n - 1 - order : order;
      auto &q = a[j];
      const auto &b = bars[j];
      const auto &f = now[j];
      const auto &p = prev[j];
      if (!f.present) {
        q.expire = -1;
        continue;
      }
      if (c.family == 1 && q.expire >= 0 &&
          ((!f.trad && b.l <= q.os) || (f.trad && b.o <= q.os)))
        q.expire = -1;
      if (shared && reserved >= 5)
        continue;
      auto s = setup(p, f, c, q, b, i, start);
      if (!s.ok)
        continue;
      if (shared && cash[1] <= 1e-13 * initial[1])
        continue;
      if (stress && abs(b.h - b.l) < 1e-9 && b.o > prevmark[j] * 1.047 &&
          prevmark[j] > 0)
        continue;
      // A standing limit/breakout order uses a slot even if it never fills that
      // day.
      reserved++;
      double px = 0;
      if (c.family == 0) {
        if (!c.trigger || b.o > s.trigger)
          px = b.o;
        else if (b.h > s.trigger)
          px = s.trigger;
      }
      if (c.family == 1) {
        if (b.o <= s.trigger)
          px = b.o;
        else if (b.l <= s.trigger)
          px = s.trigger;
      }
      if (c.family == 2)
        px = c.close ? b.c : b.o;
      if (px > 0)
        enter(j, i, day, px, s, b, f);
    }
    for (auto [j, px] : late)
      sell(j, i, day, px);
    clean();
    if (c.family == 1) {
      for (int j = 0; j < n; j++) {
        auto &q = a[j];
        if (q.expire <= i)
          q.expire = -1;
        if (q.entry < 0 && q.expire < 0 && now[j].gapSetup) {
          q.limit = now[j].limit;
          q.os = now[j].ictstop;
          q.expire = i + 5;
        }
      }
    }
    if (shared) {
      array<double, 3> invested{};
      double stale = 0;
      for (int j : held) {
        auto &q = a[j];
        if (now[j].present)
          closeCheck(q, now[j], now[j].priorLow, i);
        for (int k = 0; k < 3; k++)
          invested[k] += q.units[k] * closemark(j);
        if (ages[j] >= 60)
          stale += q.units[1] * prevmark[j];
      }
      for (int k = 0; k < 3; k++) {
        nav[k] = cash[k] + invested[k];
        if (cash[k] < -1e-9 || nav[k] <= 0 || held.size() > 5)
          throw runtime_error("Invalid shared account");
        out << day << ',' << c.name << ",shared5," << stress << ',' << k * 10
            << ',' << nav[k] << ',' << cash[k] << ',' << invested[k] / nav[k]
            << ',' << todayFills << ',' << todayCloses << ',' << todayWins
            << ',' << turn[k] / initial[k] << ',' << stale / nav[k] << "\n";
      }
    } else {
      double total = 0, invested = 0;
      int m = 0;
      for (int j = 0; j < n; j++) {
        auto &q = a[j];
        if (q.entry >= 0 && now[j].present)
          closeCheck(q, now[j], now[j].priorLow, i);
        if (!inception[j])
          continue;
        m++;
        if (q.entry >= 0) {
          double v = q.units[1] * closemark(j);
          total += v;
          invested += v;
        } else
          total += q.wallet[1];
      }
      out << day << ',' << c.name << ",inception_equal,0,10,"
          << total / max(m, 1) << ',' << (total - invested) / max(m, 1) << ','
          << (total ? invested / total : 0) << ',' << todayFills << ','
          << todayCloses << ',' << todayWins << ",0,0\n";
    }
  }
};
#ifndef POCKETAGENT_REUSE_EVENT_BOOK
int main(int argc, char **argv) {
  if (argc < 5 || argc > 7)
    return 1;
  bool weeklyComparison = false;
  for (int arg = 5; arg < argc; ++arg) {
    const string option = argv[arg];
    if (option == "reverse")
      reversePriority = true;
    else if (option == "weekly-comparison")
      weeklyComparison = true;
    else
      return 1;
  }
  string folder = argv[1], startDate = argv[2], endDate = argv[3],
         outp = argv[4];
  ifstream ni(folder + "/names.txt"), di(folder + "/calendar.txt");
  vector<string> sy, ds;
  vector<int> ws, we;
  string s;
  int a, b;
  while (ni >> s)
    sy.push_back(s);
  while (di >> s >> a >> b) {
    ds.push_back(s);
    ws.push_back(a);
    we.push_back(b);
  }
  int n = sy.size(),
      beg = lower_bound(ds.begin(), ds.end(), startDate) - ds.begin();
  if (!n || beg >= int(ds.size()))
    return 2;
  FILE *f = fopen((folder + "/bars.bin").c_str(), "rb");
  if (!f)
    return 3;
  ofstream out(outp + "_event_curves.csv"), fills(outp + "_fills.csv"),
      single(outp + "_single_summary.csv");
  out << setprecision(14);
  single << setprecision(14);
  out << "date,strategy,account,stress,bps,nav,cash,exposure,fills,closed,wins,"
         "turnover,stale60_weight\n";
  fills << "date,strategy,stress,symbol,side,price,units,net_return\n";
  single << "strategy,trades,wins,mean_net_trade\n";
  auto cfg = configs(weeklyComparison);
  vector<Book> books;
  for (auto c : cfg) {
    books.emplace_back(c, false, false, n, &fills, &sy);
    books.emplace_back(c, true, false, n, &fills, &sy);
    books.emplace_back(c, true, true, n, &fills, &sy);
  }
  vector<Bar> bars(n);
  vector<State> state(n);
  vector<Feature> prev(n), current(n);
  vector<double> last(n, 0);
  vector<int> age(n, 99999);
  vector<char> inception(n, false);
  for (int i = 0; i < int(ds.size()) && ds[i] <= endDate; i++) {
    if (fread(bars.data(), sizeof(Bar), n, f) != size_t(n))
      return 4;
    if (i == beg)
      for (int j = 0; j < n; j++)
        inception[j] = prev[j].trad;
    for (int j = 0; j < n; j++) {
      current[j] = state[j].update(bars[j], i, ws[i], we[i], beg);
      age[j] = current[j].present ? 0 : age[j] + 1;
    }
    if (i >= beg)
      for (auto &book : books)
        book.run(i, beg, ds[i], bars, prev, current, last, age, inception, out);
    for (int j = 0; j < n; j++) {
      if (current[j].present)
        last[j] = bars[j].c;
      else if (bars[j].v == -2)
        last[j] = 0;
    }
    swap(prev, current);
  }
  for (auto &book : books)
    if (!book.shared)
      single << book.c.name << ',' << book.nt << ',' << book.nw << ','
             << (book.nt ? book.sumTrade / book.nt : 0) << "\n";
  fclose(f);
  return 0;
}
#endif
