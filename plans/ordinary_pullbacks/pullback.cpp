#define main universal_study_main
#include "../universal_stock_rules/replay.cpp"
#undef main

enum Signal {
  Shock,
  Turn,
  HighVolume,
  LowVolume,
  Overnight,
  Intraday,
  WeakMarket,
  Momentum,
  SignalCount
};

struct Setup {
  string name;
  Signal signal;
  int days;
  bool limit = false, bracket = false;
  double targetFraction = .06, stopFraction = .08;
  bool strictTake = false;
};
const std::vector<Setup> setups = {
    {"turn5", Turn, 5},           {"shock5", Shock, 5},
    {"bid5", Turn, 5, true},      {"high_volume", HighVolume, 5},
    {"low_volume", LowVolume, 5}, {"overnight", Overnight, 5},
    {"intraday", Intraday, 5},    {"weak_market", WeakMarket, 5},
    {"momentum", Momentum, 5},    {"turn2", Turn, 2},
    {"turn10", Turn, 10},         {"turn_bracket", Turn, 10, false, true}};

bool ordinary(const string &date) {
  const string md = date.substr(5);
  return !(md >= "01-15" && md <= "03-15") && !(md >= "09-20" && md <= "10-20");
}

struct Feature {
  array<double, 60> price{}, vol{};
  array<bool, 4> above{};
  array<double, 3> nights{}, days{};
  array<int, SignalCount> emitted;
  array<bool, SignalCount> tomorrow{};
  int count = 0, consecutive = 0, shock = -1000, weak = -1000;
  bool high = false, low = false, overnight = false;
  double rolling = 0.;
  Feature() { emitted.fill(-1000); }
  void reset_events() {
    shock = weak = -1000;
    emitted.fill(-1000);
    tomorrow.fill(false);
  }
  void observe(const Bar &b, const Climate &m, double market3, int t,
               bool window, bool live) {
    tomorrow.fill(false);
    if (!(b.volume > 0 && std::isfinite(b.close))) {
      consecutive = 0;
      shock = weak = -1000;
      return;
    }
    double prev = count ? price[(count - 1) % 60] : b.open;
    nights[count % 3] = std::log(b.open / prev);
    days[count % 3] = std::log(b.close / b.open);
    ++consecutive;
    array<bool, SignalCount> hit{};
    if (live && window && count >= 62 && consecutive >= 4) {
      double relative = b.close / price[(count - 3) % 60] / market3;
      bool trend = above[(count - 3) % 4];
      bool firm = b.close > prev && b.close / prev > 1 + m.average;
      bool broad = m.breadth >= .5;
      if (firm && broad && t - shock <= 3) {
        hit[Turn] = true;
        hit[HighVolume] = high;
        hit[LowVolume] = low;
        hit[Overnight] = overnight;
        hit[Intraday] = !overnight;
        shock = -1000;
      }
      if (firm && !broad && t - weak <= 3) {
        hit[WeakMarket] = true;
        weak = -1000;
      }
      if (trend && relative <= .94) {
        if (broad) {
          hit[Shock] = true;
          shock = t;
          double earlier = 0;
          for (int k = 3; k <= 22; k++)
            earlier += vol[(count - k) % 60];
          double recent =
              (b.volume + vol[(count - 1) % 60] + vol[(count - 2) % 60]) / 3.;
          high = recent >= 1.5 * earlier / 20.;
          low = recent <= earlier / 20.;
          overnight =
              nights[0] + nights[1] + nights[2] < days[0] + days[1] + days[2];
        } else
          weak = t;
      }
      hit[Momentum] = broad && trend && relative >= 1.06;
    } else if (!window) {
      shock = weak = -1000;
    }
    for (int k = 0; k < SignalCount; k++)
      if (hit[k] && t - emitted[k] > 10) {
        tomorrow[k] = true;
        emitted[k] = t;
      }
    rolling += b.close - price[count % 60];
    price[count % 60] = b.close;
    vol[count % 60] = b.volume;
    above[count % 4] = count >= 59 && b.close > rolling / 60.;
    ++count;
  }
};

struct Book {
  double cash = 1., units = 0., entry = 0., nav = 1., peak = 1., dd = 0.,
         entryCash = 0.;
  int held = 0, buys = 0, sells = 0, exposed = 0, kind = 0, duration = 0,
      ordinaryBuys = 0;
  bool force = false, bracket = false;
  void buy(double px, double fee, int reason, int timeout, bool bounds) {
    entryCash = cash;
    units = cash / (px * (1 + fee));
    cash = 0;
    entry = px;
    kind = reason;
    held = 0;
    duration = timeout;
    force = false;
    bracket = bounds;
    ++buys;
    ordinaryBuys += reason == 3;
  }
  void sell(double px, double fee) {
    cash += units * px * (1 - fee);
    units = 0.;
    force = false;
    ++sells;
  }
  void mark(double v) {
    nav = cash + units * v;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    exposed += units > 0;
  }
};

struct Session {
  const Bar &b;
  double previous, mark, fee;
  bool valid, up, down, anchor;
  Session(const Bar &bar, double prev, double value, int age, int mode,
          bool first)
      : b(bar), previous(prev), mark(mode == 2 && age >= 60 ? 0. : value),
        fee(mode == 3 ? 0. : fees[mode]),
        valid(bar.volume > 0 && std::isfinite(bar.close)), up(false),
        down(false), anchor(first) {
    bool flat =
        mode == 2 && valid && prev > 0 && std::abs(bar.high - bar.low) < 1e-9;
    up = flat && bar.open > prev * 1.047;
    down = flat && bar.open < prev * .953;
  }
};
void calendar(Book &a, const Session &s, int order) {
  const bool was = a.units > 0;
  if (was && s.b.volume == -2)
    a.sell(0., s.fee);
  if (a.units && order == -1)
    a.force = true;
  if (a.units && s.valid && !s.down && a.force)
    a.sell(s.b.open, s.fee);
  if (a.units && order == -2) {
    if (s.valid && !s.down)
      a.sell(s.b.close, s.fee);
    else
      a.force = true;
  }
  if (!was && !s.anchor && s.valid && !s.up && a.cash > 0 && order > 0)
    a.buy(order == 1 ? s.b.open : s.b.close, s.fee, 1, 0, false);
  a.mark(s.mark);
}
void trade(Book &a, const Session &s, bool panic, bool signal,
           const Setup &rule) {
  const bool was = a.units > 0;
  if (was && s.b.volume == -2)
    a.sell(0., s.fee);
  if (a.units && s.valid) {
    const double stop =
        a.entry * (1. - (a.kind == 2 ? .08 : rule.stopFraction));
    const bool protectedEntry = a.kind == 2 || rule.stopFraction > 0;
    const double target =
        a.entry * (1. + (a.kind == 2 ? .06 : rule.targetFraction));
    const bool hitTarget = rule.strictTake && a.kind != 2
                               ? s.b.high > target * (1. + 1e-10)
                               : s.b.high >= target;
    if (a.force || (a.bracket && ((protectedEntry && s.b.open <= stop) ||
                                  s.b.open >= target))) {
      if (!s.down)
        a.sell(s.b.open, s.fee);
      else if (a.bracket && protectedEntry && s.b.open <= stop)
        a.force = true;
    } else if (a.bracket && protectedEntry && s.b.low <= stop) {
      if (s.down)
        a.force = true;
      else
        a.sell(stop, s.fee);
    } else if (a.bracket && hitTarget && !s.down)
      a.sell(target, s.fee);
  }
  if (!was && !s.anchor && s.valid && !s.up && a.cash > 0 &&
      (panic || signal)) {
    double px = s.b.open;
    bool fill = true;
    if (!panic && rule.limit) {
      double bid = .985 * s.previous;
      fill = s.b.open <= bid || s.b.low < bid * (1. - 1e-10);
      px = std::min(bid, s.b.open);
    }
    if (fill) {
      a.buy(px, s.fee, panic ? 2 : 3, panic ? 10 : rule.days,
            panic || rule.bracket);
      const double initialStop = panic ? .08 : rule.stopFraction;
      if (a.bracket && initialStop > 0 && s.b.low <= px * (1. - initialStop))
        a.force = true;
    }
  }
  if (a.units && s.valid && ++a.held >= a.duration)
    a.force = true;
  a.mark(s.mark);
}
struct Performance {
  double nav = 1, peak = 1, dd = 0;
  void mark(double n) {
    nav = n;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
  }
};
struct Variant {
  Book alone, rotated;
  Performance quarter, rotation;
};
struct PullbackAccount {
  Book cal, panic;
  Performance reference, cash75;
  std::vector<Variant> v;
};
struct PullbackStock {
  Feature f;
  double mark = 0;
  int age = 99999, anchor = -1, quoted = 0;
  bool panic = false;
  array<PullbackAccount, 3> modes;
  int enter = -1;
  double prior = 0, firstClose = 0, firstNext = 0;
};

#ifndef ORDINARY_PULLBACK_LIBRARY
int main(int argc, char **argv) {
  if (argc != 10)
    return 1;
  const string dir = argv[1], exclude = argv[8];
  bool primary = string(argv[9]) == "primary";
  bool gated = string(argv[9]) == "gated";
  std::ifstream namesFile(dir + "/names.txt"),
      bars(dir + "/bars.bin", std::ios::binary), climate(argv[2]),
      schedule(argv[3]);
  std::ofstream out(argv[6]), events(argv[7]);
  if (!namesFile || !bars || !climate || !schedule || !out || !events)
    return 2;
  std::vector<string> names, dates;
  string word, date, other;
  while (namesFile >> word)
    names.push_back(word);
  std::getline(climate, word);
  std::getline(schedule, word);
  const int n = int(names.size()),
            kmax = (primary || gated) ? 1 : int(setups.size()),
            modes = primary ? 1 : 3;
  std::vector<PullbackStock> states(n);
  std::vector<Bar> bar(n);
  for (auto &st : states)
    for (auto &a : st.modes)
      a.v.resize(kmax);
  events << std::setprecision(15)
         << "symbol,signal,entry,exit,preopen,first_day,next_gap,net,closed\n";
  array<double, 3> market{1, 1, 1};
  Climate m;
  int t = 0, first = -1, order;
  while (climate >> date >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         date <= argv[5]) {
    if (!(schedule >> other >> order) || other != date)
      return 3;
    int allowNew = 1;
    if (gated && !(schedule >> allowNew))
      return 3;
    if (!bars.read(reinterpret_cast<char *>(bar.data()), sizeof(Bar) * n))
      return 4;
    dates.push_back(date);
    market[t % 3] = 1. + m.average;
    bool normal = ordinary(date),
         allowEntry = normal && allowNew && date.substr(0, 4) != exclude;
    if (first < 0 && date >= argv[4])
      first = t;
    for (int j = 0; j < n; j++) {
      auto &st = states[j];
      const auto &b = bar[j];
      bool valid = b.volume > 0 && std::isfinite(b.close);
      double prev = st.mark;
      if (valid) {
        st.mark = b.close;
        st.age = 0;
      } else {
        ++st.age;
        if (b.volume == -2)
          st.mark = 0.;
      }
      if (first >= 0) {
        st.quoted += valid;
        if (st.anchor < 0 && valid && st.f.count >= 99) {
          st.anchor = t;
          st.f.reset_events();
        }
      }
      if (st.anchor >= 0) {
        for (int mode = 0; mode < modes; mode++) {
          auto &a = st.modes[mode];
          Session s(b, prev, st.mark, st.age, mode, st.anchor == t);
          calendar(a.cal, s, order);
          trade(a.panic, s, st.panic, false, setups[0]);
          double ref = .5 * (a.cal.nav + a.panic.nav);
          a.reference.mark(ref);
          a.cash75.mark(.75 * ref + .25);
          for (int k = 0; k < kmax; k++) {
            auto &v = a.v[k];
            const auto &rule = setups[k];
            bool signal = allowEntry && st.f.tomorrow[rule.signal];
            int bought = v.alone.buys, sold = v.alone.sells;
            trade(v.alone, s, false, signal, rule);
            trade(v.rotated, s, st.panic, signal, rule);
            v.quarter.mark(.75 * ref + .25 * v.alone.nav);
            v.rotation.mark(.5 * (a.cal.nav + v.rotated.nav));
            if (mode == 0 && k == 0) {
              if (t > st.enter && st.enter >= 0 && !st.firstNext && valid)
                st.firstNext = b.open;
              if (v.alone.sells > sold) {
                events << names[j] << ',' << dates[st.enter - 1] << ','
                       << dates[st.enter] << ',' << date << ','
                       << v.alone.entry / st.prior - 1 << ','
                       << st.firstClose / v.alone.entry - 1 << ',';
                if (st.firstNext)
                  events << st.firstNext / st.firstClose - 1;
                events << ',' << v.alone.cash / v.alone.entryCash - 1 << ",1\n";
                st.enter = -1;
              }
              if (v.alone.buys > bought) {
                st.enter = t;
                st.prior = prev;
                st.firstClose = b.close;
                st.firstNext = 0.;
              }
            }
          }
        }
      }
      st.f.observe(b, m, market[0] * market[1] * market[2], t, normal,
                   st.anchor >= 0);
      st.panic = st.anchor >= 0 && valid && m.wash;
    }
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,extra_"
         "buys\n";
  for (int j = 0; j < n; j++) {
    auto &st = states[j];
    for (int mode = 0; mode < modes; mode++) {
      auto &a = st.modes[mode];
      auto emit = [&](const string &key, const string &account, double nav,
                      double dd, int buys, int extra) {
        out << names[j] << ',' << key << ',' << account << ',' << mode << ','
            << (st.anchor == first) << ',' << st.quoted << ','
            << (st.anchor < 0 ? "" : dates[st.anchor]) << ',' << nav << ','
            << dd << ',' << buys << ',' << extra << '\n';
      };
      emit("base", "base", a.reference.nav, a.reference.dd,
           a.cal.buys + a.panic.buys, 0);
      emit("cash75", "cash75", a.cash75.nav, a.cash75.dd,
           a.cal.buys + a.panic.buys, 0);
      for (int k = 0; k < kmax; k++) {
        auto &v = a.v[k];
        const auto &name = setups[k].name;
        emit(name, "alone", v.alone.nav, v.alone.dd, v.alone.buys,
             v.alone.buys);
        emit(name, "quarter", v.quarter.nav, v.quarter.dd,
             a.cal.buys + a.panic.buys + v.alone.buys, v.alone.buys);
        emit(name, "rotated", v.rotation.nav, v.rotation.dd,
             a.cal.buys + v.rotated.buys, v.rotated.ordinaryBuys);
      }
    }
    if (st.enter >= 0) {
      auto &a = st.modes[0].v[0].alone;
      events << names[j] << ',' << dates[st.enter - 1] << ',' << dates[st.enter]
             << ',' << dates.back() << ',' << a.entry / st.prior - 1 << ','
             << st.firstClose / a.entry - 1 << ',';
      if (st.firstNext)
        events << st.firstNext / st.firstClose - 1;
      events << ',' << a.nav / a.entryCash - 1 << ",0\n";
    }
  }
  return out && events ? 0 : 5;
}
#endif
