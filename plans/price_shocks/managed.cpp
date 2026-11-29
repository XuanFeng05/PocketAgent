#define POCKETAGENT_STAGED_LIBRARY
#include "../staged_recovery/staged.cpp"
#include <cstdint>

struct ExitSpec {
  string name;
  int bp;
  double fraction;
  int bit = -1, condition = 0;
  bool touch = false;
  int protection = 0, days = 0;
  bool closeConfirm = false;
  int premium = -1, marketGate = 0;
  bool leaveOrder = false, dayFailure = false;
};
const std::vector<ExitSpec> fixedSpecs = {
    {"base", 0, 0},
    {"close_volume", 0, 1, 0},
    {"close_half", 0, .5, 0},
    {"close_breakout", 0, 1, 4},
    {"sell8", 800, 1},
    {"sell9", 900, 1},
    {"sell95", 950, 1},
    {"sell10", 1000, 1},
    {"sell8half", 800, .5},
    {"sell9half", 900, .5},
    {"sell95half", 950, .5},
    {"sell10half", 1000, .5},
    {"one_tick", -1, 1},
    {"inside_band", -2, 1},
    {"p95", -3, 1},
    {"p99", -4, 1},
    {"p99half", -4, .5},
    {"sell10_touch", 1000, 1, -1, 0, true},
    {"sell9_loss", 900, 1, -1, -1},
    {"sell9_winner", 900, 1, -1, 1},
    {"sell9_gain6", 900, 1, -1, 2},
    {"break_even_rebound", 900, .5, -1, -1}};
struct ManagedSale {
  Campaign campaign;
  bool used = false, waiting = false;
  int through = -1;
  double line = 0., highest = 0.;
  double overlayPrice = 0., overlayQty = 0., entryPrice = 0.;
  int entryDate = -1, overlayDate = -1, signalDate = -1;
  double reviewClose = 0.;
  int exits = 0, offers = 0, touches = 0, atOpen = 0;
  void step(Day d, const Plan &plan, const ExitSpec &r, uint32_t lastBits,
            uint32_t quantiles, int prevCents, int board, bool normal,
            bool freeze, bool permitted, double previousHigh,
            double previousLow, double lastRising) {
    auto &a = campaign;
    auto &w = a.w;
    if (freeze && !w.units && !permitted) {
      if (d.action > 0)
        d.action = 0;
      d.panic = d.event = false;
    }
    bool had = w.units > 0;
    int buys = w.buys;
    if (!had || used || !r.fraction) {
      a.step(d, plan);
      if (w.buys > buys) {
        used = false;
        waiting = false;
        through = -1;
        reviewClose = 0.;
        highest = 0.;
        line = 0.;
      }
      return;
    }
    bool ok = d.b.volume > 0 && std::isfinite(d.b.close), lots = d.mode >= 3;
    bool down = d.mode >= 2 && d.previous > 0 && ok &&
                abs(d.b.high - d.b.low) < 1e-9 && d.b.open < .953 * d.previous;
    double rate = d.mode == 1 || d.mode == 4 ? .002 : .001;
    bool panic = !a.live && w.kind == 2;
    double stop = a.live ? a.stop : panic ? .92 * w.cost : 0.;
    bool dueOpen =
        w.forced || d.cheap ||
        (!a.live && w.kind == 1 && (d.action == -1 || a.reduce == 2)) ||
        d.b.open <= stop || (panic && d.b.open >= w.cost * 1.06);
    bool armed =
        normal && (r.bit == -2 || (r.bit >= 0 && (lastBits & (1u << r.bit))));
    if (r.marketGate)
      armed = armed && ((lastRising >= 2. / 3) == (r.marketGate > 0));
    if (r.dayFailure && armed)
      reviewClose = d.previous;
    if (r.protection && armed) {
      if (d.t > through)
        highest = 0.;
      through = d.t + r.days - 1;
      highest = std::max(highest, d.previous);
      line = r.protection == 1   ? d.previous * .98
             : r.protection == 2 ? d.previous * .96
             : r.protection == 3 ? (previousHigh + previousLow) * .5
                                 : highest * .96;
    }
    if (r.protection == 4 && d.t <= through) {
      highest = std::max(highest, d.previous);
      line = highest * .96;
    }
    bool active = r.protection && d.t <= through && line > 0;
    if (!r.protection && r.premium < 0 && !r.dayFailure && armed && !waiting) {
      waiting = true;
      signalDate = d.t - 1;
    }
    double price = -1.;
    bool at_open = false;
    if (ok && !down && !dueOpen && (normal || waiting || active)) {
      if (waiting) {
        price = d.b.open;
        at_open = true;
      } else if (armed && r.premium >= 0) {
        signalDate = d.t - 1;
        ++offers;
        int limit = (prevCents * (10000LL + r.premium) + 9999) / 10000;
        double target = limit / 100. * d.b.open / d.raw;
        if (std::lround(d.raw * 100) >= limit) {
          price = d.b.open;
          at_open = true;
        } else if (r.leaveOrder && d.b.high > target * (1 + 1e-10) &&
                   d.b.low > stop &&
                   !(panic && d.b.high >= 1.06 * w.cost &&
                     1.06 * w.cost < target * (1 - 1e-12)))
          price = target;
      } else if (active && !r.closeConfirm) {
        ++offers;
        if (d.b.open <= line) {
          price = d.b.open;
          at_open = true;
        } else if (d.b.low < line * (1. - 1e-10) && line >= stop)
          price = std::max(d.b.low, line * .997);
      } else if (r.bp != 0 && prevCents > 0) {
        int lim = (prevCents * board + 50) / 100;
        int bp = r.bp == -3   ? int(quantiles & 65535)
                 : r.bp == -4 ? int(quantiles >> 16)
                              : r.bp;
        int level = r.bp == -1   ? lim - 1
                    : r.bp == -2 ? lim - int(std::ceil(prevCents * .005))
                    : bp > 0     ? (prevCents * (10000LL + bp) + 9999) / 10000
                                 : 0;
        if (level > 0) {
          double target = level / 100. * d.b.open / d.raw;
          bool candidate = r.condition == 0 ||
                           (r.condition == -1 && d.previous < w.cost) ||
                           (r.condition == 1 && d.previous > w.cost) ||
                           (r.condition == 2 && target >= w.cost * 1.06);
          if (candidate) {
            ++offers;
            if (std::lround(d.raw * 100) >= level) {
              price = d.b.open;
              at_open = true;
            } else {
              long high = std::lround(d.raw * d.b.high / d.b.open * 100);
              if (high == level)
                ++touches;
              if ((high > level || (r.touch && high == level)) &&
                  d.b.low > stop &&
                  !(panic && d.b.high >= 1.06 * w.cost &&
                    1.06 * w.cost < target * (1 - 1e-12)))
                price = target;
            }
          }
        }
      }
    }
    if (price >= 0) {
      double units = w.units * r.fraction;
      if (lots && r.fraction < 1) {
        double held = w.units * d.b.open / d.raw;
        int count = int(std::floor(held * r.fraction / 100. + 1e-10));
        units = count < d.lot || held - count * 100 < 100 * d.lot - 1e-6
                    ? w.units
                    : count * 100 * d.raw / d.b.open;
      }
      entryPrice = w.cost;
      entryDate = w.entry;
      overlayDate = d.t;
      overlayPrice = price;
      overlayQty = units;
      if (r.bit < 0)
        signalDate = d.t;
      a.sell(units, price, rate, lots);
      used = true;
      waiting = false;
      ++exits;
      atOpen += at_open;
      if (w.units == 0) {
        a.live = false;
        a.pending = false;
        a.postSpring = false;
        a.reduce = 0;
        w.forced = false;
        a.valuation(d.mark);
        return;
      }
    }
    if (active && !used && ok &&
        ((r.closeConfirm && d.b.close < line) ||
         (!r.closeConfirm && down && d.b.low < line)))
      waiting = true;
    if (!used && r.dayFailure && ok && reviewClose > 0) {
      waiting = d.b.close < reviewClose;
      reviewClose = 0.;
    }
    a.step(d, plan);
    if (w.buys > buys) {
      used = false;
      waiting = false;
      through = -1;
      highest = 0.;
      line = 0.;
    }
  }
};
int main(int argc, char **argv) {
  if (argc != 13)
    return 1;
  string folder = argv[1], modeArg = argv[9], omit = argv[10], d, z, other;
  double cash = std::stod(argv[12]);
  bool follow = modeArg.find("follow") != string::npos;
  std::vector<ExitSpec> specs = fixedSpecs;
  if (modeArg.find("gap") != string::npos) {
    specs = {
        {"base", 0, 0}, {"close_volume", 0, 1, 0}, {"close_breakout", 0, 1, 4}};
    for (auto [bit, prefix] :
         std::vector<std::pair<int, string>>{{0, "volume"}, {4, "breakout"}}) {
      for (int bp : {0, 100, 200}) {
        ExitSpec sell{prefix + "_gap" + std::to_string(bp), 0, 1., bit};
        sell.premium = bp;
        specs.push_back(sell);
        sell.name += "_half";
        sell.fraction = .5;
        specs.push_back(sell);
        sell.name = prefix + "_day" + std::to_string(bp);
        sell.fraction = 1.;
        sell.leaveOrder = true;
        specs.push_back(sell);
      }
      ExitSpec sell{prefix + "_failed", 0, 1., bit};
      sell.dayFailure = true;
      specs.push_back(sell);
      for (int gate : {-1, 1}) {
        ExitSpec s{prefix + (gate > 0 ? "_broad" : "_narrow"), 0, 1., bit};
        s.marketGate = gate;
        specs.push_back(s);
      }
    }
  }
  if (follow)
    specs = {{"base", 0, 0},
             {"close_volume", 0, 1, 0},
             {"sell10", 1000, 1},
             {"fixed2_5", 0, 1, 0, 0, false, 1, 5},
             {"fixed4_5", 0, 1, 0, 0, false, 2, 5},
             {"mid5", 0, 1, 0, 0, false, 3, 5},
             {"fixed4_20", 0, 1, 0, 0, false, 2, 20},
             {"mid20", 0, 1, 0, 0, false, 3, 20},
             {"trail20", 0, 1, 0, 0, false, 4, 20},
             {"trail_half", 0, .5, 0, 0, false, 4, 20},
             {"close_mid", 0, 1, 0, 0, false, 3, 20, true},
             {"close_trail", 0, 1, 0, 0, false, 4, 20, true},
             {"limit_trail", 0, 1, 6, 0, false, 4, 20},
             {"limit_fixed", 0, 1, 6, 0, false, 2, 5},
             {"always_trail", 0, 1, -2, 0, false, 4, 20}};
  bool seasonal = modeArg.rfind("spring", 0) == 0,
       quick = modeArg.find("quick") != string::npos,
       frozen = modeArg.find("frozen") != string::npos;
  bool trace = modeArg.find("trace") != string::npos;
  if (modeArg.find("roll") != string::npos) {
    specs = {
        {"base", 0, 0}, {"close_volume", 0, 1, 0}, {"close_breakout", 0, 1, 4}};
    for (int bp : {100, 200}) {
      ExitSpec r{"volume_gap" + std::to_string(bp), 0, 1, 0};
      r.premium = bp;
      specs.push_back(r);
    }
  }
  if (trace)
    specs = {{"base", 0, 0},
             {"close_volume", 0, 1, 0},
             {"close_breakout", 0, 1, 4},
             {"sell10", 1000, 1},
             {"sell95half", 950, .5}};
  if (trace) {
    ExitSpec gap{"volume_gap100", 0, 1., 0};
    gap.premium = 100;
    specs.push_back(gap);
    gap.name = "volume_gap200";
    gap.premium = 200;
    specs.push_back(gap);
  }
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      raws(argv[4], std::ios::binary), bits(argv[5], std::ios::binary),
      qt(argv[11], std::ios::binary);
  std::ofstream out(argv[8]);
  std::ofstream log;
  if (trace) {
    if (!frozen || !quick)
      return 6;
    log.open(string(argv[8]) + ".events");
    if (!log)
      return 7;
    log << std::setprecision(15)
        << "symbol,rule,entry,signal,early_exit,original_exit,early_gross,"
           "original_gross,advantage_in_initial_capital,closed\n";
  }
  if (!nf || !bars || !cl || !cal || !raws || !bits || !qt || !out)
    return 2;
  Plan plan = referencePlan;
  if (seasonal)
    plan.spring = Spring::Both;
  std::vector<string> names, dates;
  while (nf >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(cal, z);
  int n = int(names.size()), K = int(specs.size()), M = quick ? 1 : 5, t = 0,
      start = -1, action;
  std::vector<ManagedSale> books(size_t(n) * K * M);
  for (auto &x : books)
    x.campaign.w.cash = x.campaign.w.nav = x.campaign.w.peak = cash;
  std::vector<Campaign> shadows(frozen ? n * M : 0);
  std::vector<double> prevHigh(n), prevLow(n);
  for (auto &x : shadows)
    x.w.cash = x.w.nav = x.w.peak = cash;
  std::vector<StageStock> stocks(n);
  std::vector<Bar> b(n);
  std::vector<double> raw(n);
  std::vector<uint32_t> s(n), prior(n), q(n);
  Climate m;
  double lastRising = 0.;
  array<double, 20> levels{};
  double index = 1, prev = 1, two = 1, sum = 0, weight, seasonalW, panicW;
  uint64_t beat = 0, priorBeat = 0;
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[7]) {
    if (!(cal >> other >> action >> beat >> index >> weight >> seasonalW >>
          panicW) ||
        d != other)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)) ||
        !bits.read(reinterpret_cast<char *>(s.data()), n * sizeof(uint32_t)) ||
        !qt.read(reinterpret_cast<char *>(q.data()), n * sizeof(uint32_t)))
      return 4;
    dates.push_back(d);
    if (start < 0 && d >= argv[6])
      start = t;
    sum += index - levels[t % 20];
    levels[t % 20] = index;
    string md = d.substr(5);
    bool normal = !(md >= "01-15" && md <= "03-15") &&
                  !(md >= "09-20" && md <= "10-20") && d.substr(0, 4) != omit;
    if (omit == "holidays" && d.substr(0, 4) == "2024" && action > 0)
      action = 0;
    for (int j = 0; j < n; j++) {
      auto &st = stocks[j];
      auto &bar = b[j];
      double old = st.last;
      bool ok = bar.volume > 0, ready = st.first >= 0;
      st.age = ok ? 0 : st.age + 1;
      if (ok) {
        st.last = bar.close;
        ++st.count;
      } else if (bar.volume == -2)
        st.last = 0.;
      if (start >= 0) {
        st.quoted += ok;
        if (!ready && ok && st.count >= 100)
          st.first = t;
      }
      if (st.first >= 0)
        for (int mn = 0; mn < M; mn++) {
          int mode = quick ? 3 : mn;
          Day day{bar,
                  old,
                  mode >= 2 && st.age >= 60 ? 0. : st.last,
                  raw[j],
                  index,
                  prev,
                  std::min(two, prev),
                  sum / std::min(t + 1, 20),
                  t,
                  mode,
                  names[j].rfind("688", 0) == 0 ? 2 : 1,
                  action,
                  ready,
                  st.panic,
                  ready && st.priorValid && bool(priorBeat & 1) &&
                      omit != "skip_buy_" + d,
                  st.cents > 0 && st.cents <= 100,
                  st.low > 0};
          day.extraWeight = seasonal ? seasonalW : weight;
          day.originalWeight = action > 0 ? 1. : seasonal ? panicW : .5;
          bool permitted = true;
          double oldPrice = -1.;
          if (frozen) {
            auto &x = shadows[j * M + mn];
            int buys = x.w.buys, sells = x.w.sells;
            double qty = x.w.units, priorCash = x.w.cash;
            x.step(day, plan);
            permitted = x.w.buys > buys;
            if (x.w.sells > sells) {
              double v = x.w.cash - priorCash;
              oldPrice = v < 1e-9 ? 0. : std::max(v / (1 - .001), v + 5.) / qty;
            }
          }
          int board =
              names[j].rfind("688", 0) == 0 ||
                      (names[j].rfind("30", 0) == 0 && d >= "2020-08-24")
                  ? 120
                  : 110;
          bool omitSignal = t > 0 && omit == dates[t - 1];
          for (int k = 0; k < K; k++) {
            auto &pos = books[(size_t(j) * K + k) * M + mn];
            pos.step(day, plan, specs[k], omitSignal ? 0 : prior[j], q[j],
                     st.cents, board,
                     normal && st.priorValid && !(specs[k].bp && omit == d),
                     frozen, permitted, prevHigh[j], prevLow[j], lastRising);
            if (trace && oldPrice >= 0 && pos.overlayDate >= 0) {
              double x = pos.overlayPrice * pos.overlayQty,
                     y = oldPrice * pos.overlayQty;
              auto net = [](double v) {
                return v - std::min(v, std::max(5., v * .001));
              };
              log << names[j] << ',' << specs[k].name << ','
                  << dates[pos.entryDate] << ',' << dates[pos.signalDate] << ','
                  << dates[pos.overlayDate] << ',' << d << ','
                  << pos.overlayPrice / pos.entryPrice - 1 << ','
                  << oldPrice / pos.entryPrice - 1 << ','
                  << (net(x) - net(y)) / cash << ",1\n";
              pos.overlayDate = -1;
            }
          }
        }
      if (ok) {
        st.cents = int(std::lround(100 * raw[j] * bar.close / bar.open));
        int slot = (st.count - 1) % 20, low = st.cents <= 100;
        st.low += low - st.recent[slot];
        st.recent[slot] = low;
      }
      st.priorValid = ok;
      st.panic = st.first >= 0 && ok && m.wash;
      prior[j] = s[j];
      if (ok) {
        prevHigh[j] = bar.high;
        prevLow[j] = bar.low;
      }
    }
    two = prev;
    prev = index;
    priorBeat = beat;
    lastRising = m.rising;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,sells,"
         "orders,marketable,added,missed,weight,touches,at_open\n";
  for (int j = 0; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int mn = 0; mn < M; mn++) {
        auto &st = stocks[j];
        auto &a = books[(size_t(j) * K + k) * M + mn];
        auto &w = a.campaign.w;
        if (trace && a.overlayDate >= 0) {
          const auto &original = shadows[j * M + mn].w;
          double price = original.units > 0
                             ? (original.nav - original.cash) / original.units
                             : 0.;
          double v = a.overlayQty * a.overlayPrice,
                 earned = v - std::min(v, std::max(5., v * .001));
          log << names[j] << ',' << specs[k].name << ',' << dates[a.entryDate]
              << ',' << dates[a.signalDate] << ',' << dates[a.overlayDate]
              << ',' << dates.back() << ',' << a.overlayPrice / a.entryPrice - 1
              << ',' << price / a.entryPrice - 1 << ','
              << (earned - price * a.overlayQty) / cash << ",0\n";
        }
        out << names[j] << ',' << specs[k].name << ',' << (k ? "exit" : "base")
            << ',' << (quick ? 3 : mn) << ',' << (st.first == start) << ','
            << st.quoted << ',' << (st.first < 0 ? "" : dates[st.first]) << ','
            << std::max(0., w.nav / cash) << ',' << w.dd << ',' << w.buys << ','
            << w.sells << ',' << a.offers << ',' << a.exits << ',' << a.exits
            << ",0," << w.weightDays / std::max(1, t - start) << ','
            << a.touches << ',' << a.atOpen << '\n';
      }
  return out ? 0 : 5;
}
