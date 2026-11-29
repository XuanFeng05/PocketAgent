#define POCKETAGENT_EVENT_WALLET_LIBRARY
#include "../single_stock_overlay/budget.cpp"
#include <cstdint>
enum Trigger {
  Never,
  Both,
  StockOnly,
  MarketOnly,
  Timed,
  BothAfter3,
  Falling,
  Ladder
};
enum class Spring { Original, Third, Market, Stock, Both, Partial };
struct Plan {
  string name;
  double pilot;
  Trigger trigger;
  double level = .03;
  bool ratchet = false;
  double budget = 0.;
  bool limit = false;
  Spring spring = Spring::Original;
  bool springStop = false;
};
const std::vector<Plan> plans = {{"base", 0, Never},
                                 {"full", 1, Never},
                                 {"quarter", .25, Never},
                                 {"half", .5, Never},
                                 {"fixed75", .75, Never},
                                 {"quarter_both", .25, Both},
                                 {"half_both", .5, Both},
                                 {"quarter_six", .25, Both, .06},
                                 {"stock_only", .25, StockOnly},
                                 {"market_only", .25, MarketOnly},
                                 {"timed3", .25, Timed},
                                 {"both_after3", .25, BothAfter3},
                                 {"falling", .25, Falling},
                                 {"ladder", .25, Ladder},
                                 {"breakeven", .25, Both, .03, true},
                                 {"cap_only", .25, Both, .03, true, 0, true},
                                 {"risk2", .25, Both, .03, true, .02, true},
                                 {"risk4", .25, Both, .03, true, .04, true}};
struct Day {
  const Bar &b;
  double previous, mark, raw, market, signalMarket, floorMarket, ma;
  int t, mode, lot, action;
  bool ready, panic, event, cheap, recent;
  double originalWeight = -1., extraWeight = -1.;
};
struct Campaign {
  Wallet w;
  bool live = false, pending = false;
  double seed = 0, stop = 0, marketFloor = 0, marketEntry = 0, startingCash = 0;
  int stage = 0, entries = 0, adds = 0, liquidations = 0, locked = 0,
      entryDay = -1, closedDay = -1;
  double closedPrice = 0;
  bool openExit = false;
  bool postSpring = false;
  int reduce = 0;
  double springMarket = 0.;
  void springDay(const Day &d, const Plan &p, int action, double fee, bool lots,
                 bool down) {
    const auto &b = d.b;
    bool ok = b.volume > 0 && std::isfinite(b.close);
    const double floor = p.springStop ? .92 * w.cost : 0.;
    if (action == -1 || reduce == 2)
      w.forced = true;
    if (b.volume == -2)
      w.sell(0., fee, lots);
    else if (ok) {
      if (w.forced || b.open <= floor) {
        if (down)
          w.forced = true;
        else
          w.sell(b.open, fee, lots);
      } else {
        if (reduce == 1 && !down) {
          double sold = w.units * .5;
          if (lots) {
            const double rawShares = w.units * b.open / d.raw;
            int lotsToSell = int(std::floor(rawShares / 200. + 1e-10));
            sold = (lotsToSell < d.lot ||
                    rawShares - 100. * lotsToSell < 100. * d.lot - 1e-6)
                       ? w.units
                       : lotsToSell * 100. * d.raw / b.open;
          }
          sell(sold, b.open, fee, lots);
          reduce = 0;
        }
        if (w.units && b.low <= floor) {
          if (down)
            w.forced = true;
          else
            w.sell(floor, fee, lots);
        }
      }
    }
    if (w.units && action == -2) {
      if (ok && !down)
        w.sell(b.close, fee, lots);
      else
        w.forced = true;
    }
    if (w.units && ok) {
      ++w.held;
      if (w.held == 3) {
        bool market = d.market > springMarket, stock = b.close > w.cost;
        if (p.spring == Spring::Third ||
            (p.spring == Spring::Market && !market) ||
            (p.spring == Spring::Stock && !stock) ||
            (p.spring == Spring::Both && !(market && stock)))
          reduce = 2;
        if (p.spring == Spring::Partial && !(market && stock))
          reduce = 1;
      }
    }
    if (!w.units) {
      postSpring = false;
      reduce = 0;
      w.forced = false;
    }
    valuation(d.mark);
  }
  void valuation(double mark) {
    w.nav = w.cash + w.units * mark;
    w.peak = std::max(w.peak, w.nav);
    w.dd = std::max(w.dd, 1 - w.nav / w.peak);
    w.exposed += w.units > 0;
    w.weightDays += w.nav > 0 ? w.units * mark / w.nav : 0;
  }
  void sell(double qty, double px, double fee, bool lots) {
    if (qty <= 0)
      return;
    double v = qty * px,
           charge = std::min(v, std::max(lots ? 5. : 0., fee * v));
    w.cash += v - charge;
    w.totalFees += charge;
    ++w.sells;
    w.units = qty >= w.units ? 0. : w.units - qty;
  }
  bool add(const Day &d, const Plan &p, double fee, bool lots) {
    double upLimit =
        p.limit ? d.previous * 1.02 : std::numeric_limits<double>::infinity();
    if (d.b.open > upLimit * (1 + 1e-12))
      return false;
    double cashLimit = p.trigger == Ladder && stage == 1
                           ? std::min(w.cash, startingCash * .25)
                           : w.cash;
    if (p.budget > 0) {
      // Compute the maximum quantity at yesterday's limit; a lower auction fill
      // cannot increase the quantity past this number.
      const double stopAfter = std::max(stop, seed);
      double room = w.cash + w.units * stopAfter * (1 - fee) -
                    startingCash * (1 - p.budget) - (lots ? 10. : 0.);
      double lossPerShare = upLimit * (1 + fee) - stopAfter * (1 - fee);
      if (room <= 0 || lossPerShare <= 0)
        return false;
      cashLimit =
          std::min(cashLimit, room / lossPerShare * d.b.open * (1 + fee));
    }
    if (cashLimit < 1e-8 || w.cash <= 0)
      return false;
    Wallet order;
    order.cash = w.cash;
    order.buy(d.b.open, 3, std::min(1., cashLimit / w.cash), fee, lots, d.raw,
              d.lot, d.t);
    if (!order.units) {
      w.blocked += order.blocked;
      return false;
    }
    w.cash = order.cash;
    w.units += order.units;
    w.totalFees += order.totalFees;
    ++w.buys;
    ++stage;
    ++adds;
    if (p.ratchet)
      stop = std::max(stop, seed);
    return true;
  }
  bool confirms(const Day &d, const Plan &p) const {
    if (w.held > 10 || w.cash <= 1e-8 || stage >= (p.trigger == Ladder ? 3 : 2))
      return false;
    double gain = d.b.close / seed - 1.;
    bool market = d.market > marketEntry;
    switch (p.trigger) {
    case Both:
      return gain >= p.level && market;
    case StockOnly:
      return gain >= p.level;
    case MarketOnly:
      return market;
    case Timed:
      return w.held >= 3;
    case BothAfter3:
      return w.held >= 3 && gain >= p.level && market;
    case Falling:
      return gain <= -.03;
    case Ladder:
      return gain >= (stage == 1 ? .03 : .06) && market;
    default:
      return false;
    }
  }
  void step(const Day &d, const Plan &p) {
    const Bar &b = d.b;
    bool ok = b.volume > 0 && std::isfinite(b.close), was = w.units > 0;
    bool lots = d.mode >= 3;
    double fee = d.mode == 1 || d.mode == 4 ? .002 : .001;
    bool flat =
        d.mode >= 2 && ok && d.previous > 0 && std::abs(b.high - b.low) < 1e-9;
    bool down = flat && b.open < .953 * d.previous,
         up = flat && b.open > 1.047 * d.previous;
    int action = (d.recent && d.action > 0) ? 0 : d.action;
    bool original = !d.recent && d.panic;
    if (d.cheap && was)
      w.forced = true;
    closedDay = -1;
    if (!live) {
      if (postSpring && was && (p.spring != Spring::Original || p.springStop)) {
        springDay(d, p, action, fee, lots, down);
        return;
      }
      if (was || action > 0 || original || !d.event || d.recent || !p.pilot) {
        int buysBefore = w.buys;
        w.step(d.t, d.ready, action, original, b, d.previous, d.mark,
               d.originalWeight >= 0 ? d.originalWeight
                                     : (action > 0 ? 1. : .5),
               d.mode == 4 ? 3 : d.mode, d.raw, d.lot, d.mode == 4 ? .001 : 0.);
        if (!w.units)
          postSpring = false;
        if (w.buys > buysBefore) {
          postSpring = action == 1;
          springMarket = d.signalMarket;
          reduce = 0;
          if (postSpring && p.springStop && b.low <= .92 * w.cost)
            w.forced = true;
        }
        return;
      }
      if (d.ready && ok && w.cash > 0) {
        if (up)
          ++w.blocked;
        else {
          startingCash = w.cash;
          w.buy(b.open, 3, d.extraWeight >= 0 ? d.extraWeight : p.pilot, fee,
                lots, d.raw, d.lot, d.t);
          if (w.units) {
            live = true;
            ++entries;
            stage = 1;
            entryDay = d.t;
            seed = b.open;
            stop = seed * .92;
            marketEntry = d.signalMarket;
            marketFloor = d.floorMarket;
            pending = false;
            if (b.low <= stop)
              w.forced = true;
          }
        }
      }
    } else {
      double unlocked = w.units;
      bool newFill = false;
      double px = 0.;
      bool atOpen = false;
      if (b.volume == -2) {
        sell(unlocked, 0., fee, lots);
        atOpen = true;
      } else if (ok) {
        if (w.forced || b.open <= stop) {
          if (down) {
            w.forced = true;
            ++w.blocked;
          } else {
            px = b.open;
            sell(unlocked, px, fee, lots);
            atOpen = true;
          }
        } else {
          if (pending && !d.recent) {
            if (up)
              ++w.blocked;
            else
              newFill = add(d, p, fee, lots);
          }
          if (b.low <= stop) {
            if (down) {
              w.forced = true;
              ++w.blocked;
            } else {
              px = std::min(b.open, stop);
              atOpen = b.open <= stop;
              sell(unlocked, px, fee, lots);
              if (newFill) {
                w.forced = true;
                ++locked;
              }
            }
          }
        }
      }
      pending = false;
      if (w.units == 0) {
        live = false;
        w.forced = false;
        closedDay = d.t;
        closedPrice = px;
        openExit = atOpen;
        ++liquidations;
      }
    }
    if (live && ok) {
      ++w.held;
      if (w.held >= 40 ||
          (w.held == 20 && !(b.close > seed && d.market > d.ma)))
        w.forced = true;
    }
    if (live && d.market < marketFloor)
      w.forced = true;
    if (live && ok && !w.forced)
      pending = confirms(d, p);
    valuation(d.mark);
  }
};
#include "guards.hpp"
struct StageStock {
  double last = 0;
  int age = 99999, count = 0, first = -1, quoted = 0, cents = 0, low = 0;
  bool priorValid = false, panic = false;
  array<int, 20> recent{};
};
struct Attribution {
  array<double, 5> accumulation{}, worstParts{};
  double peak = 0., largest = 0.;
  int source = -1, peakDay = -1, hi = -1, lo = -1;
  void mark(int t, double before, double after, int leg, bool entered) {
    if (peak == 0)
      peak = before;
    if (entered)
      source = leg;
    if (peakDay < 0)
      peakDay = t;
    if (after >= peak) {
      peak = after;
      peakDay = t;
      accumulation.fill(0.);
      return;
    }
    if (source >= 0)
      accumulation[source] += after - before;
    double loss = 1 - after / peak;
    if (loss > largest) {
      largest = loss;
      hi = peakDay;
      lo = t;
      for (int i = 0; i < 5; i++)
        worstParts[i] = -accumulation[i] / peak;
    }
  }
};
#ifndef POCKETAGENT_STAGED_LIBRARY
int main(int argc, char **argv) {
  if (argc != 11 && argc != 14 && argc != 15)
    return 1;
  string folder = argv[1], label = argv[9], omit = argv[10], d, word, other;
  bool quick = label == "quick";
  bool historic = argc >= 14;
  bool shared = argc == 15 && string(argv[14]) == "shared";
  const bool seasonal = argc == 15 && string(argv[14]) == "spring";
  shared = shared || seasonal;
  bool guarded = argc == 15 && string(argv[14]) == "guard";
  bool frequency = argc == 15 && string(argv[14]) == "freq";
  std::ifstream groups, tape;
  std::vector<Plan> rules = plans;
  if (historic) {
    groups.open(argv[11]);
    tape.open(argv[12], std::ios::binary);
    std::ifstream policies(argv[13]);
    rules.clear();
    while (policies >> word)
      rules.push_back({word, 1., Never});
    if (!groups || !tape || rules.empty())
      return 6;
    std::getline(groups, word);
  }
  if (seasonal)
    for (auto &rule : rules) {
      const string &n = rule.name;
      rule.springStop = n.find("_stop") != string::npos;
      if (n.find("_partial") != string::npos)
        rule.spring = Spring::Partial;
      else if (n.find("_exit") != string::npos)
        rule.spring = Spring::Both;
      else if (n.find("_third") != string::npos)
        rule.spring = Spring::Third;
      else if (n.find("_market") != string::npos)
        rule.spring = Spring::Market;
      else if (n.find("_stock") != string::npos)
        rule.spring = Spring::Stock;
    }
  double capital = quick ? 100000. : std::stod(label);
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      raws(argv[4], std::ios::binary);
  std::ofstream out(argv[7]), log(argv[8]);
  if (!nf || !bars || !cl || !cal || !raws || !out || !log)
    return 2;
  std::vector<string> names, dates;
  while (nf >> word)
    names.push_back(word);
  std::getline(cl, word);
  std::getline(cal, word);
  int n = int(names.size()), L = int(rules.size()),
      K = guarded ? int(guards.size()) : L - int(frequency), M = quick ? 1 : 5,
      riskIndex = -1;
  struct Allowance {
    double target = 0;
    int horizon = 126;
    bool includeHoliday = false;
  };
  std::vector<Allowance> allowances(K);
  if (frequency) {
    if (rules.back().name != "estimate")
      return 11;
    for (int k = 0; k < K; k++) {
      const auto &name = rules[k].name;
      if (name == "quota6")
        allowances[k].target = .06;
      if (name == "quota10" || name == "annual10" || name == "allquota10")
        allowances[k].target = .10;
      if (name == "quota15" || name == "allquota15")
        allowances[k].target = .15;
      if (name == "annual10")
        allowances[k].horizon = 252;
      allowances[k].includeHoliday = name.rfind("allquota", 0) == 0;
    }
  }
  std::vector<std::vector<std::pair<int, double>>> charges(
      frequency ? size_t(n) * K * M : 0);
  for (int k = 0; k < L; k++)
    if (rules[k].name == "new_risk")
      riskIndex = k;
  if (guarded && riskIndex < 0)
    return 10;
  array<std::vector<uint16_t>, 5> weights;
  if (historic)
    for (auto &v : weights)
      v.resize(size_t(shared ? 1 : n) * L);
  std::vector<int> traceSlot(K, -1);
  int traces = 0;
  if (shared)
    for (int k = 0; k < K; k++)
      if (rules[k].name == "full" || rules[k].name == "cluster126" ||
          rules[k].name == "separate" || rules[k].name == "loss_condition" ||
          rules[k].name == "l_exit")
        traceSlot[k] = traces++;
  std::vector<Attribution> attribution(size_t(n) * traces);
  std::vector<Campaign> books(guarded ? 0 : size_t(n) * K * M);
  std::vector<Guarded> protection(guarded ? size_t(n) * K * M : 0);
  std::vector<PaperState> paper(guarded ? n * M : 0);
  for (auto &g : protection)
    g.book.w.cash = g.book.w.nav = g.book.w.peak = g.segment = capital;
  for (auto &s : paper)
    s.book.w.cash = s.book.w.nav = s.book.w.peak = capital;
  for (auto &a : books)
    a.w.cash = a.w.nav = a.w.peak = capital;
  std::vector<StageStock> stock(n);
  std::vector<Bar> b(n);
  std::vector<double> raw(n);
  array<double, 20> levels{};
  double idx = 1, previous = 1, twoBack = 1, sum = 0;
  Climate m;
  uint64_t signal = 0, lastSignal = 0;
  int t = 0, start = -1, act;
  log << std::setprecision(15);
  if (shared)
    log << "symbol,rule,peak,trough,draw,spring_pre,spring_post,national,panic,"
           "recovery\n";
  else
    log << "symbol,entry,exit,exit_price_relative,closed,open_exit\n";
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[6]) {
    if (!(cal >> other >> act >> signal >> idx) || d != other)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)))
      return 4;
    dates.push_back(d);
    if (start < 0 && d >= argv[5])
      start = t;
    sum += idx - levels[t % 20];
    levels[t % 20] = idx;
    if (omit == "holidays" && d.substr(0, 4) == "2024" && act > 0)
      act = 0;
    bool added = (lastSignal & 1) && omit != d;
    int mask = 0;
    if (historic) {
      if (!(groups >> other >> mask) || other != d)
        return 7;
      for (int kind = 0; kind < 5; kind++)
        if (mask & (1 << kind))
          if (!tape.read(reinterpret_cast<char *>(weights[kind].data()),
                         weights[kind].size() * sizeof(uint16_t)))
            return 8;
    }
    for (int j = 0; j < n; j++) {
      auto &st = stock[j];
      double prior = st.last;
      bool ok = b[j].volume > 0 && std::isfinite(b[j].close),
           ready = st.first >= 0;
      st.age = ok ? 0 : st.age + 1;
      if (ok) {
        st.last = b[j].close;
        ++st.count;
      } else if (b[j].volume == -2)
        st.last = 0;
      if (start >= 0) {
        st.quoted += ok;
        if (!ready && ok && st.count >= 100)
          st.first = t;
      }
      if (st.first >= 0)
        for (int mNo = 0; mNo < M; mNo++) {
          int mode = quick ? 3 : mNo;
          Day day{b[j],
                  prior,
                  mode >= 2 && st.age >= 60 ? 0. : st.last,
                  raw[j],
                  idx,
                  previous,
                  std::min(previous, twoBack),
                  sum / std::min(t + 1, 20),
                  t,
                  mode,
                  names[j].rfind("688", 0) == 0 ? 2 : 1,
                  act,
                  ready,
                  st.panic,
                  ready && added && st.priorValid,
                  st.cents > 0 && st.cents <= 100,
                  st.low > 0};
          if (guarded)
            paper[j * M + mNo].observe(day);
          for (int k = 0; k < K; k++) {
            if (guarded) {
              double h = (mask & 16)
                             ? weights[4][size_t(j) * L + riskIndex] / 10000.
                             : 0.;
              protection[(size_t(j) * K + k) * M + mNo].step(
                  day, guards[k], paper[j * M + mNo], h);
              continue;
            }
            auto bid = (size_t(j) * K + k) * M + mNo;
            auto &a = books[bid];
            int entryKind = -1;
            double riskCharge = 0., cashBefore = a.w.cash, navBefore = a.w.nav;
            size_t wi = size_t(shared ? 0 : j) * L + k;
            int bought = a.w.buys;
            if (historic) {
              int leg = act == 1   ? 1
                        : act == 2 ? (d.substr(5, 2) < "04" ? 0 : 2)
                        : st.panic ? 3
                                   : -1;
              if ((leg >= 0 && ready && !(mask & (1 << leg))) ||
                  (day.event && !(mask & (1 << 4))))
                return 9;
              day.originalWeight = (leg >= 0 && (mask & (1 << leg)))
                                       ? weights[leg][wi] / 10000.
                                       : 0.;
              day.extraWeight =
                  (mask & (1 << 4)) ? weights[4][wi] / 10000. : 0.;
              entryKind = leg >= 0 ? leg : (day.event ? 4 : -1);
              if (frequency && allowances[k].target > 0 && entryKind >= 0 &&
                  ready && !a.w.units && ok && !day.recent &&
                  (entryKind >= 3 || allowances[k].includeHoliday)) {
                const auto &spec = allowances[k];
                auto &used = charges[bid];
                auto first =
                    std::lower_bound(used.begin(), used.end(),
                                     std::make_pair(t - spec.horizon, 0.));
                used.erase(used.begin(), first);
                double spent = 0.;
                for (auto item : used)
                  spent += item.second;
                riskCharge = weights[entryKind][size_t(j) * L + L - 1] / 10000.;
                double limit =
                    riskCharge > 0
                        ? std::max(0., spec.target - spent) / riskCharge
                        : 1.;
                double &orderWeight =
                    entryKind == 4 ? day.extraWeight : day.originalWeight;
                orderWeight = std::min(orderWeight, limit);
              }
            }
            a.step(day, rules[k]);
            if (shared && mode == 3 && traceSlot[k] >= 0)
              attribution[size_t(j) * traces + traceSlot[k]].mark(
                  t, navBefore, a.w.nav, entryKind, a.w.buys > bought);
            if (riskCharge > 0 && a.w.buys > bought && cashBefore > 0)
              charges[bid].push_back(
                  {t, riskCharge * (cashBefore - a.w.cash) / cashBefore});
            if (!historic && k == 1 && mode == 3 && a.closedDay == t)
              log << names[j] << ',' << dates[a.entryDay] << ',' << d << ','
                  << a.closedPrice / a.seed << ",1," << a.openExit << '\n';
          }
        }
      if (ok) {
        if (!(raw[j] > 0))
          return 5;
        st.cents = int(std::lround(100 * raw[j] * b[j].close / b[j].open));
        int slot = (st.count - 1) % 20, cheap = st.cents <= 100;
        st.low += cheap - st.recent[slot];
        st.recent[slot] = cheap;
      }
      st.priorValid = ok;
      st.panic = st.first >= 0 && ok && m.wash;
    }
    lastSignal = signal;
    twoBack = previous;
    previous = idx;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,mode,ready,quoted,anchor,nav,mdd,buys,sells,entries,adds,"
         "locked,weight,fees";
  if (guarded)
    out << ",pauses,off,skipped,price_stops,still_off";
  out << '\n';
  for (int j = 0; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int mNo = 0; mNo < M; mNo++) {
        auto &st = stock[j];
        auto id = (size_t(j) * K + k) * M + mNo;
        auto &a = guarded ? protection[id].book : books[id];
        auto &w = a.w;
        int mode = quick ? 3 : mNo;
        out << names[j] << ',' << (guarded ? guards[k].name : rules[k].name)
            << ',' << mode << ',' << (st.first == start) << ',' << st.quoted
            << ',' << (st.first < 0 ? "" : dates[st.first]) << ','
            << std::max(0., w.nav / capital) << ',' << w.dd << ',' << w.buys
            << ',' << w.sells << ',' << a.entries << ',' << a.adds << ','
            << a.locked << ',' << w.weightDays / std::max(1, t - start) << ','
            << w.totalFees;
        if (guarded) {
          auto &g = protection[id];
          out << ',' << g.pauses << ',' << g.off << ',' << g.skipped << ','
              << g.stops << ',' << g.paused;
        }
        out << '\n';
        if (shared && mode == 3 && traceSlot[k] >= 0) {
          const auto &tr = attribution[size_t(j) * traces + traceSlot[k]];
          log << names[j] << ',' << rules[k].name << ','
              << (tr.hi < 0 ? "" : dates[tr.hi]) << ','
              << (tr.lo < 0 ? "" : dates[tr.lo]) << ',' << tr.largest;
          for (double v : tr.worstParts)
            log << ',' << v;
          log << '\n';
        }
        if (!historic && k == 1 && mode == 3 && a.live)
          log << names[j] << ',' << dates[a.entryDay] << ',' << dates.back()
              << ',' << (w.nav - w.cash) / w.units / a.seed << ",0,0\n";
      }
  return out && log ? 0 : 6;
}
#endif
