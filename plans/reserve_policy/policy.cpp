#define POCKETAGENT_STAGED_LIBRARY
#include "../staged_recovery/staged.cpp"
#include <cstdint>

struct RuleSpec {
  string name;
  int bit, hold;
  bool stop = false;
  int protect = 0;
  bool reserve = false, cashLock = false;
  bool capped = false;
  bool marketExit = false, renew = false;
};
struct AccountSpec {
  RuleSpec rule;
  string account;
  double weight;
  bool incumbent;
  int split = 0;
};
const std::vector<RuleSpec> policyRules = {
    {"announce10", 0, 10}, {"announce1", 0, 1},     {"announce5", 0, 5},
    {"announce20", 0, 20}, {"stop20", 0, 20, true}, {"effective10", 1, 10},
    {"delay5", 2, 10},     {"positive", 3, 10},     {"nonpositive", 4, 10},
    {"broad10", 5, 10},    {"no_sep24", 6, 10},     {"no_2024", 7, 10}};

struct EventBook {
  Campaign core;
  bool policy = false, mustSell = false;
  double lockValue = 0.;
  double policyFloor = 0.;
  int held = 0, bought = 0, missed = 0, ownBlocked = 0;
  void step(Day day, const AccountSpec &spec, bool signal,
            bool preHoliday = false, int lastCents = 0, double reference = 0.) {
    auto &w = core.w;
    if (spec.rule.protect && signal) {
      if (day.action > 0)
        day.action = 0;
      day.panic = day.event = false;
      if (spec.rule.protect == 2 && w.units)
        w.forced = true;
      signal = false;
    }
    if (!spec.incumbent) {
      day.action = 0;
      day.event = day.panic = false;
    }
    const bool wantsCore = day.action > 0 || day.panic || day.event;
    if (!policy &&
        (w.units > 0 || wantsCore || !signal || !day.ready || day.recent)) {
      if (!w.units && !wantsCore && day.action == 0)
        return;
      core.step(day, referencePlan);
      return;
    }
    const Bar &b = day.b;
    bool valid = b.volume > 0 && std::isfinite(b.close), lots = day.mode >= 3;
    double fee = day.mode == 1 || day.mode == 4 ? .002 : .001;
    bool flat = day.mode >= 2 && valid && day.previous > 0 &&
                std::abs(b.high - b.low) < 1e-9;
    bool up = flat && b.open > day.previous * 1.047,
         down = flat && b.open < day.previous * .953;
    if (policy) {
      missed += wantsCore;
      if (day.cheap)
        mustSell = true;
      if (b.volume == -2) {
        w.sell(0., fee, lots);
        policy = false;
      } else if (valid) {
        double stop = w.cost * .92;
        if (mustSell || (spec.rule.stop && b.open <= stop)) {
          if (down) {
            ++ownBlocked;
            mustSell = true;
          } else {
            w.sell(b.open, fee, lots);
            policy = false;
          }
        } else if (spec.rule.stop && b.low <= stop) {
          if (down) {
            ++ownBlocked;
            mustSell = true;
          } else {
            w.sell(stop, fee, lots);
            policy = false;
          }
        }
      }
      if (policy && spec.rule.reserve && preHoliday) {
        if (valid && !down) {
          w.sell(b.close, fee, lots);
          policy = false;
        } else
          mustSell = true;
      }
      if (!policy && spec.rule.cashLock)
        w.cash = lockValue;
    } else if (signal && valid && w.cash > 0 && !day.recent) {
      if (up)
        ++ownBlocked;
      else {
        lockValue = w.cash;
        if (spec.rule.capped) {
          const int limitCents = lastCents * 102 / 100;
          if (lastCents > 0 && std::lround(day.raw * 100) <= limitCents) {
            double cap = limitCents / 100., budget = w.cash * spec.weight;
            double units = budget / (cap * (1 + fee));
            if (lots) {
              int batches = int(units / 100);
              double cost = batches * 100 * cap;
              if (batches > 0 &&
                  cost + std::max(5., cost * fee) > budget + 1e-7)
                --batches;
              units = batches >= day.lot ? 100. * batches : 0.;
            }
            if (units > 0) {
              double amount = units * day.raw,
                     charge = std::max(lots ? 5. : 0., fee * amount);
              w.units = amount / b.open;
              w.cash -= amount + charge;
              w.totalFees += charge;
              ++w.buys;
              w.cost = b.open;
              w.entry = day.t;
              w.held = 0;
              w.kind = 4;
              w.forced = false;
            }
          }
        } else
          w.buy(b.open, 4, spec.weight, fee, lots, day.raw, day.lot, day.t);
        if (w.units > 0) {
          policy = true;
          policyFloor = reference;
          ++bought;
          held = 0;
          mustSell = spec.rule.stop && b.low <= w.cost * .92;
        }
      }
    }
    if (policy && valid && ++held >= spec.rule.hold)
      mustSell = true;
    if (policy && spec.rule.marketExit && day.market < policyFloor)
      mustSell = true;
    if (policy && spec.rule.renew && valid && held == 10 &&
        !(b.close > w.cost && day.market > day.ma))
      mustSell = true;
    if (policy && spec.rule.cashLock) {
      w.nav = lockValue;
      return;
    }
    core.valuation(day.mark);
  }
};

#ifndef RESERVE_POLICY_LIBRARY
int main(int argc, char **argv) {
  if (argc != 10)
    return 1;
  string folder = argv[1], option = argv[7], d, line, other;
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(folder + "/market.txt"),
      cal(argv[2]), rawFile(argv[3], std::ios::binary);
  std::ofstream out(argv[6]);
  if (!nf || !bars || !cl || !cal || !rawFile || !out)
    return 2;
  double capital = std::stod(argv[8]);
  int panelCount = std::stoi(argv[9]);
  if (capital <= 0 || panelCount > 62)
    return 3;
  std::vector<AccountSpec> specs = {{{"base", -1, 0}, "base", 0, true}};
  bool batch = option.rfind("batch", 0) == 0;
  bool funding = option == "funding" || option == "fund_quick";
  std::vector<RuleSpec> rules = policyRules;
  if (option == "reaction") {
    rules = {{"thrust10", 0, 10},
             {"thrust20", 0, 20},
             {"persist10", 1, 10},
             {"persist20", 1, 20},
             {"pause_weak", 2, 0, false, 1},
             {"exit_weak", 2, 0, false, 2},
             {"pause_all", 3, 0, false, 1},
             {"exit_all", 3, 0, false, 2}};
  }
  if (batch) {
    rules.clear();
    for (int i = 0; i < panelCount; i++)
      rules.push_back({"s" + std::to_string(i), i,
                       option == "batch_extended" ? 40 : 10,
                       option == "batch_extended", 0, false, false, false,
                       option == "batch_extended", option == "batch_extended"});
  }
  if (option == "extended" || option == "ex_quick") {
    rules = {{"persist10", 0, 10},
             {"persist5", 0, 5},
             {"persist20", 0, 20},
             {"market_floor", 0, 20, false, 0, false, false, false, true},
             {"market_stop", 0, 20, true, 0, false, false, false, true},
             {"renew40", 0, 40, true, 0, false, false, false, true, true},
             {"drawdown10", 1, 10},
             {"normal10", 2, 10},
             {"fresh10", 3, 10},
             {"repeat10", 4, 10},
             {"no_sep24", 5, 10},
             {"no_2024", 6, 10},
             {"renew_no_sep", 5, 40, true, 0, false, false, false, true, true}};
  }
  if (option == "auction" || option == "auction_quick")
    rules = {{"next", 0, 10},
             {"preopen", 1, 10},
             {"sep24_only", 2, 10},
             {"may25_only", 3, 10},
             {"next_cap", 0, 10, false, 0, false, false, true},
             {"preopen_cap", 1, 10, false, 0, false, false, true},
             {"persist10", 4, 10}};
  for (const auto &r : rules) {
    if (r.protect) {
      specs.push_back({r, "defend", 0., true});
      continue;
    }
    specs.push_back({r, "alone", 1., false});
    specs.push_back({r, "plus50", .5, true});
    if (!batch)
      specs.push_back({r, "plus100", 1., true});
  }
  if (funding) {
    specs.resize(1);
    for (auto [name, bit] : std::vector<std::pair<string, int>>{
             {"announce", 0}, {"persistent", 1}}) {
      RuleSpec r{name, bit, 10};
      for (double size : {.5, 1.}) {
        string suffix = size == 1. ? "100" : "50";
        specs.push_back({r, "shared" + suffix, size, true});
        auto lock = r;
        lock.cashLock = true;
        specs.push_back({lock, "cash_lock" + suffix, size, true});
        auto reserved = r;
        reserved.reserve = true;
        specs.push_back({reserved, "pre_exit" + suffix, size, true});
        auto avoid = r;
        avoid.bit += 2;
        specs.push_back({avoid, "no_conflict" + suffix, size, true});
        auto civil = r;
        civil.bit += 4;
        specs.push_back({civil, "civil" + suffix, size, true});
      }
      for (int s : {1, 2}) {
        specs.push_back({r, s == 1 ? "split25" : "split50", 1., false, s});
        auto cash = r;
        cash.bit = -1;
        specs.push_back({cash, s == 1 ? "cash25" : "cash50", 0., false, s});
      }
    }
    for (auto [name, bit] :
         std::vector<std::pair<string, int>>{{"break20_", 6},
                                             {"break60_", 7},
                                             {"weak_break20_", 8},
                                             {"outside_", 9},
                                             {"all_break20_", 10}}) {
      for (int horizon : {10, 20}) {
        RuleSpec r{name + std::to_string(horizon), bit, horizon};
        specs.push_back({r, "alone", 1., false});
        specs.push_back({r, "plus50", .5, true});
      }
    }
  }
  std::vector<string> names, dates;
  while (nf >> line)
    names.push_back(line);
  std::getline(cl, line);
  std::getline(cal, line);
  int n = int(names.size()), K = int(specs.size()),
      M = batch || option == "quick" || option == "ex_quick" ||
                  option == "fund_quick" || option == "auction_quick"
              ? 1
              : 5,
      t = 0, start = -1, act;
  std::vector<EventBook> books(size_t(n) * K * M);
  struct Combined {
    double peak, dd = 0, nav, exposure = 0;
  };
  std::vector<Combined> combined(funding ? books.size() : 0,
                                 Combined{capital, 0, capital});
  std::vector<Campaign> original(funding ? n * 2 * M : 0);
  for (int j = 0; j < n; j++) {
    for (int mn = 0; mn < M; mn++) {
      if (funding)
        for (int s = 0; s < 2; s++) {
          auto &w = original[(j * 2 + s) * M + mn].w;
          w.nav = w.cash = w.peak = capital * (s == 0 ? .75 : .5);
        }
      for (int k = 0; k < K; k++) {
        auto &w = books[(size_t(j) * K + k) * M + mn].core.w;
        w.nav = w.cash = w.peak = capital * (specs[k].split == 1   ? .25
                                             : specs[k].split == 2 ? .5
                                                                   : 1.);
      }
    }
  }
  std::vector<StageStock> states(n);
  std::vector<double> raw(n);
  std::vector<Bar> b(n);
  double idx = 1, prev = 1, two = 1, sum = 0, recoverySize = 1;
  array<double, 20> levels{};
  Climate m;
  uint64_t recovery = 0, previousRecovery = 0, flags = 0;
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[5]) {
    if (!(cal >> other >> act >> recovery >> idx >> recoverySize >> flags) ||
        d != other)
      return 4;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !rawFile.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)))
      return 5;
    dates.push_back(d);
    if (start < 0 && d >= argv[4])
      start = t;
    sum += idx - levels[t % 20];
    levels[t % 20] = idx;
    for (int j = 0; j < n; j++) {
      auto &st = states[j];
      auto &bar = b[j];
      double old = st.last;
      bool ok = bar.volume > 0 && std::isfinite(bar.close),
           ready = st.first >= 0;
      st.age = ok ? 0 : st.age + 1;
      if (ok) {
        st.last = bar.close;
        ++st.count;
      } else if (bar.volume == -2)
        st.last = 0;
      if (start >= 0) {
        st.quoted += ok;
        if (!ready && ok && st.count >= 100)
          st.first = t;
      }
      if (st.first >= 0)
        for (int mn = 0; mn < M; mn++) {
          int mode = M == 1 ? 3 : mn;
          Day today{bar,
                    old,
                    mode >= 2 && st.age >= 60 ? 0. : st.last,
                    raw[j],
                    idx,
                    prev,
                    std::min(two, prev),
                    sum / std::min(20, t + 1),
                    t,
                    mode,
                    names[j].rfind("688", 0) == 0 ? 2 : 1,
                    act,
                    ready,
                    st.panic,
                    ready && st.priorValid && bool(previousRecovery & 1),
                    st.cents > 0 && st.cents <= 100,
                    st.low > 0};
          today.extraWeight = recoverySize;
          if (funding)
            for (int s = 0; s < 2; s++)
              original[(j * 2 + s) * M + mn].step(today, referencePlan);
          for (int k = 0; k < K; k++) {
            const auto &spec = specs[k];
            bool buy = (spec.rule.protect || (ready && st.priorValid)) &&
                       spec.rule.bit >= 0 &&
                       (flags & (uint64_t(1) << spec.rule.bit));
            auto id = (size_t(j) * K + k) * M + mn;
            auto &book = books[id];
            book.step(today, spec, buy, (flags >> 63) != 0, st.cents,
                      t >= 5 ? levels[(t - 5) % 20] : idx);
            if (spec.split) {
              auto &z = combined[id];
              auto &w = original[(j * 2 + spec.split - 1) * M + mn].w;
              z.nav = w.nav + book.core.w.nav;
              z.peak = std::max(z.peak, z.nav);
              z.dd = std::max(z.dd, 1 - z.nav / z.peak);
              if (z.nav > 0)
                z.exposure +=
                    (w.units + book.core.w.units) * today.mark / z.nav;
            }
          }
        }
      if (ok) {
        if (!(raw[j] > 0))
          return 6;
        st.cents = int(std::lround(100 * raw[j] * bar.close / bar.open));
        int slot = (st.count - 1) % 20, low = st.cents <= 100;
        st.low += low - st.recent[slot];
        st.recent[slot] = low;
      }
      st.priorValid = ok;
      st.panic = st.first >= 0 && ok && m.wash;
    }
    two = prev;
    prev = idx;
    previousRecovery = recovery;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,sells,new_"
         "buys,old_blocked,mean_weight\n";
  for (int j = 0; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int mn = 0; mn < M; mn++) {
        const auto &a = books[(size_t(j) * K + k) * M + mn];
        const auto &w = a.core.w;
        const auto &s = states[j];
        double nav = w.nav, dd = w.dd, exposure = w.weightDays;
        int buys = w.buys, sells = w.sells;
        if (specs[k].split) {
          const auto &z = combined[(size_t(j) * K + k) * M + mn];
          const auto &base = original[(j * 2 + specs[k].split - 1) * M + mn].w;
          nav = z.nav;
          dd = z.dd;
          exposure = z.exposure;
          buys += base.buys;
          sells += base.sells;
        }
        out << names[j] << ',' << specs[k].rule.name << ',' << specs[k].account
            << ',' << (M == 1 ? 3 : mn) << ',' << (s.first == start) << ','
            << s.quoted << ',' << (s.first < 0 ? "" : dates[s.first]) << ','
            << std::max(0., nav / capital) << ',' << dd << ',' << buys << ','
            << sells << ',' << a.bought << ',' << a.missed << ','
            << exposure / std::max(1, t - start) << '\n';
      }
  return out ? 0 : 7;
}
#endif
