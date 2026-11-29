#define POCKETAGENT_REUSE_STOCK_INDICATORS
#include "../stock_indicator_replay/replay.cpp"
#include <limits>
#include <sstream>

enum Entry {
  Hold,
  MA,
  Mac,
  Repair,
  RepairUp,
  RepairDeep,
  RepairBreak,
  Attack,
  AttackDeep,
  Rsi,
  RsiRecover,
  RsiMarket,
  Breakout,
  BreakoutBroad,
  Thrust,
  Wash,
  DoubleWash,
  Snap,
  SnapUp,
  Rare,
  LongRepair
};
struct Config {
  string name;
  Entry entry;
  int timeout;
  double stop;
  double target = 0, weight = 1;
};
const std::vector<Config> rules = {
    {"hold", Hold, 0, 0},
    {"ma60", MA, 0, .10},
    {"macd", Mac, 0, .05},
    {"repair", Repair, 20, .08},
    {"repair_up", RepairUp, 20, .08},
    {"repair_deep", RepairDeep, 20, .08},
    {"repair_break", RepairBreak, 20, .08},
    {"repair_10", Repair, 10, .08},
    {"repair_40", Repair, 40, .08},
    {"repair_stop5", Repair, 20, .05},
    {"attack", Attack, 20, .08},
    {"attack_deep", AttackDeep, 20, .08},
    {"rsi", Rsi, 10, .05},
    {"rsi_recover", RsiRecover, 10, .05},
    {"rsi_market", RsiMarket, 10, .05},
    {"contraction", Breakout, 0, .08},
    {"contraction_broad", BreakoutBroad, 0, .08},
    {"thrust20", Thrust, 20, .08},
    {"thrust60", Thrust, 60, .08},
    {"wash5", Wash, 5, .08},
    {"wash10", Wash, 10, .08},
    {"double_wash5", DoubleWash, 5, .08},
    {"double_wash10", DoubleWash, 10, .08},
    {"snap5", Snap, 5, .08},
    {"snap10", Snap, 10, .08},
    {"snap_up", SnapUp, 10, .08},
    {"rare_snap", Rare, 10, .08},
    {"wash_target", Wash, 10, .08, .06},
    {"attack_target", Attack, 10, .08, .06},
    {"attack3", Attack, 3, .08},
    {"attack5", Attack, 5, .08},
    {"attack10", Attack, 10, .08},
    {"attack5_half", Attack, 5, .08, 0, .5},
    {"double_wash_half", DoubleWash, 5, .08, 0, .5},
    {"long_repair", LongRepair, 40, .08}};
struct Climate {
  double breadth, rising, average;
  int repair, attack, last, thrust, wash, doubleWash, snap, rare, longRepair;
};
struct Features {
  Indicators base;
  array<double, 200> price{}, high{}, low{}, volume{};
  int count = 0, last_oversold = -100, used_repair = -9999;
  double sum200 = 0, gain = 0, loss = 0, rsi = 50.;
  bool above5 = false, above200 = false, deep = false, break5 = false,
       break20 = false, exit10 = false, over = false, recovered = false,
       contraction = false;
  double max_high(int n) const {
    double x = 0;
    for (int k = 1; k <= n; ++k)
      x = std::max(x, high[(count - k + 200) % 200]);
    return x;
  }
  double min_low(int n) const {
    double x = std::numeric_limits<double>::infinity();
    for (int k = 1; k <= n; ++k)
      x = std::min(x, low[(count - k + 200) % 200]);
    return x;
  }
  void update(const Bar &b) {
    base.update(b);
    int slot = count % 200;
    double prev = count ? price[(count - 1) % 200] : b.close;
    sum200 += b.close - price[slot];
    above200 = count >= 199 && b.close > sum200 / 200;
    if (count >= 60) {
      break5 = b.close > max_high(5);
      break20 = b.close > max_high(20);
      exit10 = b.close < min_low(10);
      deep = b.close <= .85 * std::max(b.high, max_high(59));
      double v = 0;
      for (int k = 1; k <= 20; ++k)
        v += volume[(count - k + 200) % 200];
      contraction =
          (max_high(10) - min_low(10)) <= .5 * (max_high(40) - min_low(40)) &&
          b.volume > v / 20;
      double s = b.close;
      for (int k = 1; k <= 4; ++k)
        s += price[(count - k + 200) % 200];
      above5 = b.close > s / 5;
    }
    const double diff = b.close - prev, old = rsi;
    gain = (gain + std::max(0., diff)) * .5;
    loss = (loss + std::max(0., -diff)) * .5;
    rsi = (gain + loss) > 0 ? 100 * gain / (gain + loss) : 50;
    over = rsi < 5 && old >= 5 && above200;
    if (over)
      last_oversold = count;
    recovered = above200 && count - last_oversold <= 5 && old <= 20 && rsi > 20;
    price[slot] = b.close;
    high[slot] = b.high;
    low[slot] = b.low;
    volume[slot] = b.volume;
    ++count;
  }
  int action(Entry e, const Climate &m, bool repair_break) const {
    switch (e) {
    case Hold:
      return 0;
    case MA:
      return base.signals[LongMA];
    case Mac:
      return base.signals[MACD];
    case Repair:
      return m.repair;
    case RepairUp:
      return m.repair && above5;
    case RepairDeep:
      return m.repair && above5 && deep;
    case RepairBreak:
      return repair_break;
    case Attack:
      return m.attack;
    case AttackDeep:
      return m.attack && deep;
    case Thrust:
      return m.thrust;
    case Wash:
      return m.wash;
    case DoubleWash:
      return m.doubleWash;
    case Snap:
      return m.snap;
    case SnapUp:
      return m.snap && above5;
    case Rare:
      return m.rare;
    case LongRepair:
      return m.longRepair;
    case Rsi:
      return over ? 1 : above5 ? -1 : 0;
    case RsiRecover:
      return recovered ? 1 : above5 ? -1 : 0;
    case RsiMarket:
      return over && m.breadth >= .5 ? 1 : above5 ? -1 : 0;
    case Breakout:
    case BreakoutBroad:
      return break20 && above200 && contraction &&
                     (e == Breakout || m.breadth >= .5)
                 ? 1
             : exit10 ? -1
                      : 0;
    }
    return 0;
  }
};
constexpr int Modes = 3;
constexpr double fees[Modes] = {.001, .002, .001};
struct CashBook {
  double cash = 1, units = 0, entry = 0, peak = 1, dd = 0, nav = 1, neg = 0;
  int buys = 0, sells = 0, wins = 0, pending = 0, holding = 0, exposed = 0,
      blocked = 0;
  bool forced = false;
  void buy(double px, double f, double weight = 1.) {
    double budget = cash * weight;
    units = budget / (px * (1 + f));
    cash -= budget;
    entry = px;
    holding = 0;
    pending = 0;
    ++buys;
  }
  void sell(double px, double f) {
    cash += units * px * (1 - f);
    wins += px * (1 - f) > entry * (1 + f) * (1 + 1e-12);
    units = 0;
    ++sells;
    pending = 0;
    forced = false;
  }
  void step(const Bar &b, double last, double mark, int signal,
            const Config &rule, int mode, bool anchor) {
    bool valid = b.volume > 0 && std::isfinite(b.close);
    bool flat = mode == 2 && last > 0 && std::abs(b.high - b.low) < 1e-9;
    bool up = flat && b.open > 1.047 * last,
         down = flat && b.open < .953 * last;
    double fee = fees[mode];
    if (b.volume == -2 && units > 0)
      sell(0, fee);
    if (anchor && rule.entry == Hold)
      buy(b.close, fee);
    if (!anchor && valid) {
      if (units > 0) {
        double stop = entry * (1 - rule.stop);
        if (forced || pending < 0 || (rule.stop && b.open <= stop) ||
            (rule.target && b.open >= entry * (1 + rule.target))) {
          if (down) {
            ++blocked;
            if (rule.stop && b.open <= stop)
              forced = true;
          } else
            sell(b.open, fee);
        } else if (rule.stop && b.low <= stop) {
          if (down) {
            forced = true;
            ++blocked;
          } else
            sell(stop, fee);
        } else if (rule.target && b.high >= entry * (1 + rule.target) && !down)
          sell(entry * (1 + rule.target), fee);
      } else if (pending > 0 && cash > 0) {
        if (up)
          ++blocked;
        else {
          buy(b.open, fee, rule.weight);
          if (rule.stop && b.low <= b.open * (1 - rule.stop))
            forced = true;
        }
      }
    }
    if (rule.entry != MA && rule.entry != Mac && pending > 0)
      pending = 0;
    if (valid && signal)
      pending = signal;
    if (units > 0 && valid) {
      ++holding;
      if (rule.timeout > 0 && holding >= rule.timeout)
        forced = true;
    }
    nav = cash + units * mark;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    exposed += units > 0;
  }
};
struct State {
  Features features;
  int first = -1, anchor = -1, quoted = 0, age = 0;
  double mark = 0;
  std::vector<array<CashBook, Modes>> books;
  State() : books(rules.size()) {}
};
int main(int argc, char **argv) {
  if (argc != 7)
    return 1;
  std::ifstream names_in(string(argv[1]) + "/names.txt"),
      wire(argv[2], std::ios::binary), climate(argv[3]);
  std::ofstream out(argv[6]);
  if (!names_in || !wire || !climate || !out)
    return 2;
  std::vector<string> names, dates;
  string s;
  while (names_in >> s)
    names.push_back(s);
  std::vector<State> market(names.size());
  std::vector<Bar> bars(names.size());
  std::getline(climate, s);
  int t = 0, begin = -1;
  Climate m;
  while (climate >> s >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         s <= argv[5]) {
    dates.push_back(s);
    if (!wire.read(reinterpret_cast<char *>(bars.data()),
                   sizeof(Bar) * bars.size()))
      return 3;
    if (s >= argv[4] && begin < 0)
      begin = t;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &x = market[j];
      const auto &b = bars[j];
      double last = x.mark;
      bool valid = b.volume > 0 && std::isfinite(b.close);
      if (valid) {
        x.features.update(b);
        x.mark = b.close;
        x.age = 0;
      } else {
        ++x.age;
        if (b.volume == -2)
          x.mark = 0;
      }
      if (begin < 0)
        continue;
      if (valid) {
        ++x.quoted;
        if (x.first < 0)
          x.first = t;
      }
      if (x.anchor < 0) {
        if (!valid || x.features.count < 100)
          continue;
        x.anchor = t;
      }
      bool repair_break = valid && m.last >= 0 && t - m.last < 7 &&
                          x.features.used_repair != m.last && x.features.break5;
      if (repair_break)
        x.features.used_repair = m.last;
      for (size_t r = 0; r < rules.size(); ++r) {
        int act =
            valid ? x.features.action(rules[r].entry, m, repair_break) : 0;
        for (int mode = 0; mode < Modes; ++mode)
          x.books[r][mode].step(b, last, mode == 2 && x.age >= 60 ? 0. : x.mark,
                                act, rules[r], mode, x.anchor == t);
      }
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,mode,quoted,start_ready,anchor,nav,mdd,buys,sells,wins,"
         "exposed,blocked\n";
  for (size_t j = 0; j < names.size(); ++j) {
    auto &x = market[j];
    for (size_t r = 0; r < rules.size(); ++r)
      for (int mode = 0; mode < Modes; ++mode) {
        auto &a = x.books[r][mode];
        out << names[j] << ',' << rules[r].name << ',' << mode << ','
            << x.quoted << ',' << (x.anchor == begin) << ','
            << (x.anchor < 0 ? "" : dates[x.anchor]) << ',' << a.nav << ','
            << a.dd << ',' << a.buys << ',' << a.sells << ',' << a.wins << ','
            << a.exposed << ',' << a.blocked << '\n';
      }
  }
  return out ? 0 : 4;
}
