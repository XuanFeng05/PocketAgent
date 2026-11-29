#define POCKETAGENT_EVENT_WALLET_LIBRARY
#include "../single_stock_overlay/budget.cpp"
#include <cstdint>

struct Variant {
  string name;
  int bit, days;
  double target, stop;
  bool reserve = false;
  int marketExit = 0, cashGuard = 0;
  bool confirm20 = false, priceFilter = false;
};
const std::vector<Variant> clocks = {
    {"reclaim", 0, 10, .06, .08},     {"confirm", 3, 10, .06, .08},
    {"damage", 1, 10, .06, .08},      {"divergence", 6, 10, .06, .08},
    {"flush", 2, 10, .06, .08},       {"intraday", 4, 10, .06, .08},
    {"deep", 5, 10, .06, .08},        {"reclaim5", 0, 5, 0, 0},
    {"confirm5", 3, 5, 0, 0},         {"reclaim20", 0, 20, 0, 0},
    {"confirm20", 3, 20, 0, 0},       {"reclaim12", 0, 20, .12, .08},
    {"confirm12", 3, 20, .12, .08},   {"reclaim_year", 7, 10, .06, .08},
    {"confirm_year", 8, 10, .06, .08}};
struct Method {
  Variant v;
  string account;
  double weight;
  bool baseline;
  int alternateBit = -1;
  int vary = 0;
};
struct RecoveryBook {
  Wallet w;
  bool extra = false;
  int duration = 0;
  double loss = 0., gain = 0.;
  double signalFloor = 0., marketPeak = 0.;
  int newBuys = 0, missedOriginal = 0;
  void step(int t, bool ready, int action, bool original, bool signal,
            const Bar &b, double prev, double mark, int mode, double raw,
            int lot, const Method &rule, bool beforeHoliday, bool alternate,
            bool dip, double level, double initialFloor, double indexAverage,
            bool lowNow, bool lowRecent) {
    if (rule.v.priceFilter) {
      if (lowRecent) {
        if (action > 0)
          action = 0;
        original = false;
        signal = false;
      }
      if (lowNow && w.units)
        w.forced = true;
    }
    if (!rule.baseline) {
      action = 0;
      original = false;
    }
    bool holiday = action == 1 || action == 2, old = holiday || original;
    double sizingCap = 1.;
    if (rule.v.cashGuard && !w.units && w.peak > 0) {
      double draw = 1 - w.cash / w.peak;
      sizingCap = draw >= .10 ? .25 : draw >= .05 ? .5 : 1.;
    }
    if (extra && w.units && old)
      ++missedOriginal;
    bool valid = b.volume > 0 && std::isfinite(b.close);
    if (!extra && (w.units || old || !signal)) {
      w.step(
          t, ready, action, original, b, prev, mark,
          std::min(holiday ? 1. : .5, rule.v.cashGuard == 2 ? sizingCap : 1.),
          mode == 4 ? 3 : mode, raw, lot, mode == 4 ? .001 : 0.);
      return;
    }
    bool was = w.units > 0, lots = mode >= 3;
    double rate = (mode == 1 || mode == 4) ? .002 : .001;
    bool flat =
        valid && mode >= 2 && prev > 0 && std::abs(b.high - b.low) < 1e-9;
    bool up = flat && b.open > prev * 1.047,
         down = flat && b.open < prev * .953;
    if (was) {
      double floor = w.cost * (1 - loss), ceiling = w.cost * (1 + gain);
      bool stop = loss > 0, target = gain > 0;
      if (b.volume == -2)
        w.sell(0., rate, lots);
      else if (valid) {
        if (w.forced || (stop && b.open <= floor) ||
            (target && b.open >= ceiling)) {
          if (!down)
            w.sell(b.open, rate, lots);
          else {
            ++w.blocked;
            if (stop && b.open <= floor)
              w.forced = true;
          }
        } else if (stop && b.low <= floor) {
          if (down) {
            w.forced = true;
            ++w.blocked;
          } else
            w.sell(floor, rate, lots);
        } else if (target && b.high >= ceiling && !down)
          w.sell(ceiling, rate, lots);
      }
    } else if (ready && signal && valid && w.cash > 0.) {
      if (up)
        ++w.blocked;
      else {
        double weight = alternate   ? .25
                        : rule.vary ? ((rule.vary > 0) == dip ? 1. : .25)
                                    : rule.weight;
        w.buy(b.open, 3, std::min(weight, sizingCap), rate, lots, raw, lot, t);
        if (w.units > 0) {
          ++newBuys;
          signalFloor = initialFloor;
          marketPeak = level;
          duration = alternate ? 10 : rule.v.days;
          loss = alternate ? .08 : rule.v.stop;
          gain = alternate ? .06 : rule.v.target;
          if (loss > 0 && b.low <= w.cost * (1 - loss))
            w.forced = true;
        }
      }
    }
    if (was && w.units && rule.baseline && rule.v.reserve && beforeHoliday) {
      if (valid && !down)
        w.sell(b.close, rate, lots);
      else
        w.forced = true;
    }
    extra = w.units > 0;
    if (extra && valid && ++w.held >= duration)
      w.forced = true;
    if (extra && valid && rule.v.confirm20 && w.held == 20 &&
        !(b.close > w.cost && level > indexAverage))
      w.forced = true;
    if (extra && rule.v.marketExit) {
      marketPeak = std::max(marketPeak, level);
      if ((rule.v.marketExit == 1 && level < signalFloor) ||
          (rule.v.marketExit == 2 && level <= marketPeak * .95))
        w.forced = true;
    }
    w.nav = w.cash + w.units * mark;
    w.peak = std::max(w.peak, w.nav);
    w.dd = std::max(w.dd, 1. - w.nav / w.peak);
    w.exposed += extra;
    w.weightDays += w.nav > 0 ? w.units * mark / w.nav : 0;
  }
};
struct StockProgress {
  double mark = 0;
  array<int, 20> cheap{};
  int cheapCount = 0, rawCents = 0;
  int count = 0, anchor = -1, age = 99999, quoted = 0;
  bool priorValid = false, panic = false;
};
int main(int argc, char **argv) {
  if (argc != 10 && argc != 11)
    return 1;
  const double capital = argc == 11 ? std::stod(argv[10]) : 100000.;
  if (!(capital > 0))
    return 7;
  const string folder = argv[1], option = argv[8], omit = argv[9];
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      raws(argv[4], std::ios::binary);
  std::ofstream out(argv[7]);
  if (!nf || !bars || !cl || !cal || !raws || !out)
    return 2;
  std::vector<Method> methods = {{{"base", -1, 0, 0, 0}, "base", 0., true}};
  bool range = option.rfind("range", 0) == 0,
       batch = option.rfind("batch", 0) == 0;
  bool quick = option == "quick" || option == "range_quick" || batch;
  std::vector<Variant> specs = clocks;
  const bool depth = option == "depth" || option == "depth_quick";
  const bool failure = option == "failure" || option == "failure_quick";
  const bool final = option == "final" || option == "final_quick" ||
                     option == "final_lot" || option == "final_friction";
  const bool gated = option == "gate" || option == "gate_quick";
  const bool lotmatch = option.rfind("lotmatch", 0) == 0;
  const bool heavy = option == "final_friction";
  const bool onlyLots = lotmatch || option == "final_lot" || heavy;
  quick = quick || option == "gate_quick" || lotmatch;
  quick = quick || option == "final_quick" || onlyLots;
  quick = quick || option == "failure_quick";
  quick = quick || option == "depth_quick";
  if (failure)
    specs = {{"twenty", 0, 20, 0, 0},
             {"stop8", 0, 20, 0, .08},
             {"floor", 0, 20, 0, 0, false, 1},
             {"floor_stop8", 0, 20, 0, .08, false, 1},
             {"stop5", 0, 20, 0, .05},
             {"stop12", 0, 20, 0, .12},
             {"stop8_short", 0, 10, 0, .08},
             {"stop8_long", 0, 40, 0, .08},
             {"market_trail", 0, 20, 0, 0, false, 2},
             {"cash_brake", 0, 20, 0, 0, false, 0, 1},
             {"all_brake", 0, 20, 0, 0, false, 0, 2},
             {"wide_brake", 0, 20, .12, .08, false, 0, 1}};
  if (depth)
    specs = {
        {"intraday", 0, 10, .06, .08},     {"twenty", 0, 20, 0, 0},
        {"wide", 0, 20, .12, .08},         {"dip10", 1, 10, .06, .08},
        {"shallow", 2, 10, .06, .08},      {"fast", 3, 10, .06, .08},
        {"above120", 4, 10, .06, .08},     {"below120", 5, 10, .06, .08},
        {"wide_breadth", 6, 10, .06, .08}, {"narrow_breadth", 7, 10, .06, .08},
        {"reclaim_dip", 8, 10, .06, .08}};
  if (final)
    specs = {{"longstop", 0, 40, 0, .08},
             {"longfloor", 0, 40, 0, .08, false, 1},
             {"confirm20", 0, 40, 0, .08, false, 0, 0, true},
             {"confirm20_floor", 0, 40, 0, .08, false, 1, 0, true},
             {"longstop_filtered", 0, 40, 0, .08, false, 0, 0, false, true},
             {"longfloor_filtered", 0, 40, 0, .08, false, 1, 0, false, true},
             {"confirm_filtered", 0, 40, 0, .08, false, 1, 0, true, true},
             {"base_filtered", -1, 1, 0, 0, false, 0, 0, false, true}};
  if (range)
    specs = {{"intraday", 0, 10, .06, .08},
             {"atr", 1, 10, .06, .08},
             {"union", 5, 10, .06, .08},
             {"union_deep", 7, 10, .06, .08},
             {"large_atr", 2, 10, .06, .08},
             {"strong_close", 3, 10, .06, .08},
             {"weak_close", 4, 10, .06, .08},
             {"both", 6, 10, .06, .08},
             {"no_recovery", 8, 10, .06, .08},
             {"intraday20", 0, 20, 0, 0},
             {"atr20", 1, 20, 0, 0},
             {"intraday12", 0, 20, .12, .08},
             {"atr12", 1, 20, .12, .08},
             {"intraday_reserve", 0, 10, .06, .08, true},
             {"atr_reserve", 1, 10, .06, .08, true},
             {"union_reserve", 5, 10, .06, .08, true}};
  if (gated)
    specs = {{"always", 0, 40, 0, .08, false, 1, 0, true, true},
             {"four", 1, 40, 0, .08, false, 1, 0, true, true},
             {"eight", 2, 40, 0, .08, false, 1, 0, true, true}};
  if (batch || lotmatch) {
    int count = std::stoi(option.substr(lotmatch ? 8 : 5));
    if (count <= 0 || count > 63)
      return 6;
    specs.clear();
    for (int j = 0; j < count; j++)
      if (lotmatch)
        specs.push_back({"variant" + std::to_string(j), j, 40, 0, .08, false, 1,
                         0, true, true});
      else
        specs.push_back({"variant" + std::to_string(j), j, 10, .06, .08});
  }
  for (int k = 0; k < int(specs.size()); k++) {
    if (lotmatch || gated) {
      methods.push_back({specs[k], "plus100", 1., true});
      continue;
    }
    if (quick && !batch && !failure && !final && k >= 4)
      continue;
    if (!batch)
      methods.push_back({specs[k], "alone", 1., false});
    methods.push_back({specs[k], "plus50", .5, true});
    if (failure || final) {
      methods.push_back({specs[k], "plus100", 1., true});
    } else if (k < 4 && (!quick || depth)) {
      methods.push_back({specs[k], "plus25", .25, true});
      if (range || depth)
        methods.push_back({specs[k], "plus75", .75, true});
      methods.push_back({specs[k], "plus100", 1., true});
    }
  }
  if (gated)
    methods.push_back({{"partial", 0, 40, 0, .08, false, 1, 0, true, true},
                       "adaptive",
                       1.,
                       true,
                       -1,
                       1});
  if (depth) {
    methods.push_back({{"mixed20", 9, 20, 0, 0}, "dual", 1., true, 10});
    methods.push_back({{"mixed12", 9, 20, .12, .08}, "dual", 1., true, 10});
    methods.push_back(
        {{"dip_sizing", 0, 20, .12, .08}, "adaptive", 1., true, -1, 1});
    methods.push_back(
        {{"shallow_sizing", 0, 20, .12, .08}, "adaptive", 1., true, -1, -1});
  }
  string word, d, other;
  std::vector<string> names, dates;
  while (nf >> word)
    names.push_back(word);
  std::getline(cl, word);
  std::getline(cal, word);
  int n = int(names.size()), K = int(methods.size()), M = quick ? 1 : 4;
  std::vector<RecoveryBook> books(size_t(n) * K * M);
  for (auto &a : books)
    a.w.cash = a.w.peak = a.w.nav = capital;
  std::vector<StockProgress> st(n);
  std::vector<double> raw(n);
  std::vector<Bar> b(n);
  Climate market;
  uint64_t pending = 0, bits = 0;
  double index = 1., yesterday = 1., twoBack = 1.;
  array<double, 20> recentIndex{};
  double indexSum = 0.;
  int t = 0, start = -1, action;
  while (cl >> d >> market.breadth >> market.rising >> market.average >>
             market.repair >> market.attack >> market.last >> market.thrust >>
             market.wash >> market.doubleWash >> market.snap >> market.rare >>
             market.longRepair &&
         d <= argv[6]) {
    if (!(cal >> other >> action >> bits) || other != d)
      return 3;
    if ((failure || final || gated || lotmatch) && !(cal >> index))
      return 3;
    indexSum += index - recentIndex[t % 20];
    recentIndex[t % 20] = index;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)))
      return 4;
    dates.push_back(d);
    if (start < 0 && d >= argv[5])
      start = t;
    bool in2024 = d.substr(0, 4) == "2024";
    bool omitHoliday = in2024 && (omit == "holidays" || omit == "whole_year");
    bool omitNew = in2024 && (omit == "new" || omit == "whole_year");
    bool skipAll = in2024 && omit == "whole_year";
    if (omitHoliday && action > 0)
      action = 0;
    for (int j = 0; j < n; j++) {
      auto &s = st[j];
      auto &bar = b[j];
      double prev = s.mark;
      bool ok = bar.volume > 0 && std::isfinite(bar.close);
      if (ok) {
        s.mark = bar.close;
        s.age = 0;
        ++s.count;
      } else {
        ++s.age;
        if (bar.volume == -2)
          s.mark = 0;
      }
      bool ready = s.anchor >= 0;
      if (start >= 0) {
        s.quoted += ok;
        if (!ready && ok && s.count >= 100)
          s.anchor = t;
      }
      if (s.anchor >= 0)
        for (int k = 0; k < K; k++) {
          auto &m = methods[k];
          bool secondary = m.alternateBit >= 0 &&
                           (pending & (uint64_t(1) << m.alternateBit)) &&
                           !(pending & (uint64_t(1) << m.v.bit));
          bool extra = !omitNew && ready && s.priorValid && m.v.bit >= 0 &&
                       (secondary || (pending & (uint64_t(1) << m.v.bit)));
          for (int mode = 0; mode < M; mode++)
            books[(size_t(j) * K + k) * M + mode].step(
                t, ready, action, s.panic && !skipAll, extra, bar, prev,
                (mode >= 2 || onlyLots) && s.age >= 60 ? 0. : s.mark,
                heavy      ? 4
                : onlyLots ? 3
                           : mode,
                raw[j], names[j].rfind("688", 0) == 0 ? 2 : 1, m,
                (bits >> 63) != 0, secondary,
                (pending & (uint64_t(1) << 11)) != 0, index,
                std::min(yesterday, twoBack), indexSum / std::min(t + 1, 20),
                s.rawCents > 0 && s.rawCents <= 100, s.cheapCount > 0);
        }
      if ((final || gated || lotmatch) && ok) {
        if (!(raw[j] > 0))
          return 8;
        s.rawCents = int(std::lround(100 * raw[j] * bar.close / bar.open));
        const int slot = (s.count - 1) % 20, cheap = s.rawCents <= 100;
        s.cheapCount += cheap - s.cheap[slot];
        s.cheap[slot] = cheap;
      }
      s.priorValid = ok;
      s.panic = s.anchor >= 0 && ok && market.wash;
    }
    pending = bits;
    twoBack = yesterday;
    yesterday = index;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,sells,new_"
         "buys,old_blocked,weight\n";
  for (int j = 0; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int mode = 0; mode < M; mode++) {
        const auto &s = st[j];
        const auto &a = books[(size_t(j) * K + k) * M + mode];
        const auto &w = a.w;
        out << names[j] << ',' << methods[k].v.name << ',' << methods[k].account
            << ','
            << (heavy      ? 4
                : onlyLots ? 3
                           : mode)
            << ',' << (s.anchor == start) << ',' << s.quoted << ','
            << (s.anchor < 0 ? "" : dates[s.anchor]) << ','
            << std::max(0., w.nav / capital) << ',' << w.dd << ',' << w.buys
            << ',' << w.sells << ',' << a.newBuys << ',' << a.missedOriginal
            << ',' << w.weightDays / std::max(1, t - start) << '\n';
      }
  return out ? 0 : 5;
}
