#define POCKETAGENT_STAGED_LIBRARY
#include "../staged_recovery/staged.cpp"

bool ordinary(const string &day) {
  string md = day.substr(5);
  return !(md >= "01-15" && md <= "03-15") && !(md >= "09-20" && md <= "10-20");
}
struct ImpulseRule {
  string name;
  int bit, horizon;
  double cap;
  bool dayLimit = false, closeExit = false, bracket = false;
  int triggerPct = 0;
  bool worstHigh = false;
};
const std::vector<ImpulseRule> candidates = {
    {"volume5", 0, 5, 1.02},
    {"volume1", 0, 1, 1.02},
    {"volume20", 0, 20, 1.02},
    {"fifth_close", 0, 5, 1.02, false, true},
    {"risk20", 0, 20, 1.02, false, false, true},
    {"at_close", 0, 5, 1.0},
    {"cap5", 0, 5, 1.05},
    {"open_control", 0, 5, 0.},
    {"day_limit", 0, 5, 1.02, true},
    {"any_close", 1, 5, 1.02},
    {"quiet", 2, 5, 1.02},
    {"failed", 3, 5, 1.02},
    {"breakout", 4, 5, 1.02},
    {"relative", 5, 5, 1.02},
    {"limit_proxy", 6, 5, 1.02},
    {"one_price", 7, 5, 1.02}};
struct Method {
  ImpulseRule rule;
  string account;
  double size;
  bool baseline;
};
struct ShockBook {
  Campaign campaign;
  bool owns = false, forced = false;
  int height = 0, trades = 0, orders = 0, marketable = 0, missed = 0, sig = -1;
  double tradeCost = 0, seed = 0, peakPrice = 0, entryUnits = 0;
  double exitNet(double price) const {
    const double gross = price * entryUnits;
    return (gross - std::min(gross, std::max(5., gross * .001))) / tradeCost -
           1;
  }
  void close(double px, double fee, bool lots) {
    campaign.w.sell(px, fee, lots);
    owns = false;
    forced = false;
  }
  void step(Day d, const Method &m, bool signal, int rawPrevCents, int approxUp,
            int index, bool logTrades, const string &name,
            const std::vector<string> &dates, std::ofstream &logs) {
    auto &w = campaign.w;
    const auto &h = m.rule;
    bool ok = d.b.volume > 0 && std::isfinite(d.b.close);
    double fee = d.mode == 1 || d.mode == 4 ? .002 : .001;
    bool lots = d.mode >= 3;
    bool one = ok && d.previous > 0 && std::abs(d.b.high - d.b.low) < 1e-9;
    bool down = d.mode >= 2 && one && d.b.open < .953 * d.previous,
         up = d.mode >= 2 && one && d.b.open > 1.047 * d.previous;
    bool was = owns;
    double sale = -1.;
    if (!m.baseline) {
      d.action = 0;
      d.event = d.panic = false;
    }
    bool old = !d.recent && (d.action > 0 || d.panic || d.event);
    if (!owns && (!signal || w.units || old || d.recent || !d.ready)) {
      campaign.step(d, referencePlan);
      return;
    }
    if (owns) {
      if (old)
        ++missed;
      if (d.cheap)
        forced = true;
      double stop = seed * .92, target = seed * 1.12;
      if (d.b.volume == -2) {
        sale = 0.;
        close(0, fee, lots);
      } else if (ok) {
        bool gap =
            forced || (h.bracket && (d.b.open <= stop || d.b.open >= target));
        if (gap) {
          if (!down) {
            sale = d.b.open;
            close(sale, fee, lots);
          } else if (forced || (h.bracket && d.b.open <= stop))
            forced = true;
          peakPrice = std::max(peakPrice, d.b.open);
        } else {
          peakPrice = std::max(peakPrice, d.b.high);
          if (h.bracket && d.b.low <= stop) {
            if (down)
              forced = true;
            else {
              sale = stop;
              close(sale, fee, lots);
            }
          } else if (h.bracket && d.b.high >= target && !down) {
            sale = target;
            close(sale, fee, lots);
          }
          if (owns && h.closeExit && height + 1 >= h.horizon) {
            if (down)
              forced = true;
            else {
              sale = d.b.close;
              close(sale, fee, lots);
            }
          }
        }
      }
    } else if (signal && w.cash > 1e-8) {
      ++orders;
      if (ok && d.raw > 0 && rawPrevCents > 0 && !up) {
        const int openCents = int(std::lround(d.raw * 100));
        int capCents = h.cap > 0 ? int(std::floor(rawPrevCents * h.cap + 1e-8))
                                 : approxUp - 1;
        bool openFill = openCents <= capCents && openCents < approxUp;
        const double rawLow = d.raw * d.b.low / d.b.open;
        bool penetrate = h.dayLimit && rawLow < (capCents - .01) / 100. && !one;
        const double rawHigh = d.raw * d.b.high / d.b.open;
        if (h.triggerPct) {
          int trigger = (rawPrevCents * h.triggerPct + 99) / 100;
          capCents = int(std::floor(trigger * h.cap + 1e-8));
          openFill = false;
          penetrate = openCents < trigger &&
                      std::lround(rawHigh * 100) > capCents && !one;
        }
        if (openFill || penetrate) {
          ++marketable;
          double rawPrice = openFill ? d.raw : capCents / 100.;
          if (h.worstHigh)
            rawPrice = rawHigh;
          double px = rawPrice * d.b.open / d.raw;
          // Quantity is fixed before the auction at the submitted raw-price
          // cap.
          double cashBudget = w.cash * m.size, capPrice = capCents / 100.;
          if (h.worstHigh)
            capPrice = std::max(rawPrice, approxUp / 100.);
          double units = cashBudget / (capPrice * (1 + fee));
          if (lots) {
            int batches = int(std::floor(units / 100));
            double v = batches * 100 * capPrice;
            if (batches > 0 && v + std::max(5., v * fee) > cashBudget + 1e-7)
              --batches;
            units = batches >= d.lot ? 100. * batches : 0.;
          }
          if (units > 0) {
            double value = units * rawPrice,
                   charge = std::max(lots ? 5. : 0., value * fee);
            if (value + charge > cashBudget + 1e-6)
              throw std::runtime_error("unfunded auction order");
            w.cash -= value + charge;
            w.units = value / px;
            entryUnits = w.units;
            w.cost = seed = px;
            w.kind = 4;
            w.entry = index;
            w.forced = false;
            w.totalFees += charge;
            ++w.buys;
            ++trades;
            tradeCost = value + charge;
            height = 0;
            owns = true;
            forced = h.bracket && d.b.low <= seed * .92;
            sig = h.triggerPct ? index : index - 1;
            peakPrice = 0;
          }
        }
      }
    }
    if (owns && ok) {
      ++height;
      if (!h.closeExit && height >= h.horizon)
        forced = true;
    }
    if (was && !owns && logTrades) {
      double net = exitNet(sale);
      logs << name << ',' << h.name << ',' << dates[sig] << ','
           << dates[w.entry] << ',' << dates[index] << ',' << net << ','
           << std::max(net, exitNet(peakPrice)) << ",1\n";
    }
    campaign.valuation(d.mark);
  }
};
int main(int argc, char **argv) {
  if (argc != 12)
    return 1;
  string dir = argv[1], kind = argv[9], skip = argv[10], d, z, other;
  int capital = std::stoi(argv[11]);
  std::ifstream nf(dir + "/names.txt"),
      bars(dir + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      raws(argv[4], std::ios::binary), bits(argv[5], std::ios::binary);
  std::ofstream out(argv[8]), log(string(argv[8]) + ".trades");
  if (!nf || !bars || !cl || !cal || !raws || !bits || !out || !log)
    return 2;
  std::vector<string> names, dates;
  while (nf >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(cal, z);
  bool random = kind == "random", fast = kind == "quick";
  std::vector<Method> methods = {{{"base", -1, 0, 0.}, "base", 0, true}};
  auto specs = candidates;
  const bool intraday = kind == "intra" || kind == "intra_quick";
  fast = fast || kind == "intra_quick";
  bool anchor = kind == "anchor" || kind == "anchor_quick";
  fast = fast || kind == "anchor_quick";
  if (anchor) {
    specs = {{"fixed", 0, 5, 1.02},
             {"anchored", 1, 5, 1.02},
             {"thin", 2, 5, 1.02},
             {"relative_retest", 3, 5, 1.02},
             {"recross", 4, 5, 1.02},
             {"failed_retest", 5, 5, 1.02},
             {"timed", 6, 5, 1.02},
             {"fixed_thin", 7, 5, 1.02},
             {"anchor20", 1, 20, 1.02},
             {"retest_risk", 1, 20, 1.02, false, false, true},
             {"thin20", 2, 20, 1.02},
             {"recross20", 4, 20, 1.02},
             {"recross_risk", 4, 20, 1.02, false, false, true}};
  }
  if (intraday) {
    specs = {{"any5", 0, 1, 1.01, false, false, false, 105},
             {"near5", 1, 1, 1.01, false, false, false, 105},
             {"tight5", 2, 1, 1.01, false, false, false, 105},
             {"far5", 3, 1, 1.01, false, false, false, 105},
             {"near3", 4, 1, 1.01, false, false, false, 103},
             {"near7", 5, 1, 1.01, false, false, false, 107},
             {"near_close", 1, 2, 1.01, false, true, false, 105},
             {"near_hold5", 1, 5, 1.01, false, false, false, 105},
             {"near_risk", 1, 20, 1.01, false, false, true, 105},
             {"wide_cap", 1, 1, 1.02, false, false, false, 105},
             {"high_mark", 1, 1, 1.01, false, false, false, 105, true}};
  }
  if (random) {
    specs.clear();
    for (int i = 0; i < 8; i++)
      specs.push_back({"seed" + std::to_string(i), 8 + i, 5, 1.02});
  }
  for (auto rule : specs) {
    if (fast && !intraday && !anchor && rule.name != "volume5" &&
        rule.name != "breakout" && rule.name != "failed" &&
        rule.name != "limit_proxy")
      continue;
    methods.push_back({rule, "alone", 1., false});
    methods.push_back({rule, "plus50", .5, true});
    if (!fast && !random &&
        (rule.name == "volume5" || rule.name == "near5" ||
         rule.name == "anchored"))
      for (double weight : {.25, 1.})
        methods.push_back(
            {rule, weight == 1 ? "plus100" : "plus25", weight, true});
  }
  struct S {
    StageStock base;
    array<int, 16> last;
    uint32_t pending = 0;
    S() { last.fill(-1000); }
  };
  int n = int(names.size()), K = int(methods.size()),
      M = fast || random ? 1 : 5;
  std::vector<S> stocks(n);
  std::vector<ShockBook> books(size_t(n) * K * M);
  for (auto &b : books)
    b.campaign.w.nav = b.campaign.w.peak = b.campaign.w.cash = capital;
  std::vector<Bar> b(n);
  std::vector<double> raw(n);
  std::vector<uint32_t> s(n);
  array<double, 20> levels{};
  double market = 1., prev = 1., two = 1., sum = 0., size = 0.;
  int t = 0, start = -1, act;
  uint64_t beat = 0, priorBeat = 0;
  Climate m;
  log << std::setprecision(15)
      << "symbol,rule,signal,entry,exit,net,best,closed\n";
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[7]) {
    if (!(cal >> other >> act >> beat >> market >> size) || other != d)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)) ||
        !bits.read(reinterpret_cast<char *>(s.data()), n * sizeof(uint32_t)))
      return 4;
    dates.push_back(d);
    if (start < 0 && d >= argv[6])
      start = t;
    sum += market - levels[t % 20];
    levels[t % 20] = market;
    bool allowed = ordinary(d) && d.substr(0, 4) != skip;
    if (skip == "holidays" && d.substr(0, 4) == "2024" && act > 0)
      act = 0;
    for (int j = 0; j < n; j++) {
      auto &st = stocks[j].base;
      double old = st.last;
      bool ok = b[j].volume > 0 && std::isfinite(b[j].close),
           ready = st.first >= 0;
      st.age = ok ? 0 : st.age + 1;
      if (ok) {
        st.last = b[j].close;
        ++st.count;
      } else if (b[j].volume == -2)
        st.last = 0.;
      if (start >= 0) {
        st.quoted += ok;
        if (!ready && ok && st.count >= 100)
          st.first = t;
      }
      bool highBoard = names[j].rfind("688", 0) == 0 ||
                       (names[j].rfind("30", 0) == 0 && d >= "2020-08-24");
      int approxUp = (st.cents * (highBoard ? 120 : 110) + 50) / 100;
      uint32_t firedToday = 0;
      if (intraday && ready && ok)
        for (int bit = 0; bit < 6; bit++)
          if ((s[j] & (1u << bit)) && t - stocks[j].last[bit] > 10) {
            firedToday |= 1u << bit;
            stocks[j].last[bit] = t;
          }
      if (st.first >= 0)
        for (int mNo = 0; mNo < M; mNo++) {
          int mode = M == 1 ? 3 : mNo;
          Day day{b[j],
                  old,
                  mode >= 2 && st.age >= 60 ? 0. : st.last,
                  raw[j],
                  market,
                  prev,
                  std::min(prev, two),
                  sum / std::min(t + 1, 20),
                  t,
                  mode,
                  names[j].rfind("688", 0) == 0 ? 2 : 1,
                  act,
                  ready,
                  st.panic,
                  ready && st.priorValid && bool(priorBeat & 1),
                  st.cents > 0 && st.cents <= 100,
                  st.low > 0};
          day.extraWeight = size;
          for (int k = 0; k < K; k++) {
            auto &h = methods[k];
            bool fired = ready && allowed && h.rule.bit >= 0 &&
                         ((intraday ? firedToday : stocks[j].pending) &
                          (1u << h.rule.bit));
            books[(size_t(j) * K + k) * M + mNo].step(
                day, h, fired, st.cents, approxUp, t,
                h.account == "alone" && mode == 3 && !random, names[j], dates,
                log);
          }
        }
      stocks[j].pending = 0;
      if (!intraday && st.first >= 0 && ok)
        for (int bit = 0; bit < 16; bit++)
          if ((s[j] & (1u << bit)) && t - stocks[j].last[bit] > 10) {
            stocks[j].pending |= 1u << bit;
            stocks[j].last[bit] = t;
          }
      if (ok) {
        st.cents = int(std::lround(100 * raw[j] * b[j].close / b[j].open));
        int slot = (st.count - 1) % 20, low = st.cents <= 100;
        st.low += low - st.recent[slot];
        st.recent[slot] = low;
      }
      st.priorValid = ok;
      st.panic = st.first >= 0 && ok && m.wash;
    }
    two = prev;
    prev = market;
    priorBeat = beat;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,sells,"
         "orders,marketable,added,missed,weight\n";
  for (int j = 0; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int mNo = 0; mNo < M; mNo++) {
        const auto &st = stocks[j].base;
        const auto &a = books[(size_t(j) * K + k) * M + mNo];
        const auto &w = a.campaign.w;
        out << names[j] << ',' << methods[k].rule.name << ','
            << methods[k].account << ',' << (M == 1 ? 3 : mNo) << ','
            << (st.first == start) << ',' << st.quoted << ','
            << (st.first < 0 ? "" : dates[st.first]) << ','
            << std::max(0., w.nav / capital) << ',' << w.dd << ',' << w.buys
            << ',' << w.sells << ',' << a.orders << ',' << a.marketable << ','
            << a.trades << ',' << a.missed << ','
            << w.weightDays / std::max(1, t - start) << '\n';
        if (a.owns && methods[k].account == "alone" &&
            (M == 1 ? 3 : mNo) == 3 && !random)
          log << names[j] << ',' << methods[k].rule.name << ',' << dates[a.sig]
              << ',' << dates[w.entry] << ',' << dates.back() << ','
              << (w.nav - w.cash) / a.tradeCost - 1 << ','
              << std::max((w.nav - w.cash) / a.tradeCost - 1,
                          a.exitNet(a.peakPrice))
              << ",0\n";
      }
  return out && log ? 0 : 5;
}
