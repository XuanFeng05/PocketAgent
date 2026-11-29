#define ORDINARY_PULLBACK_LIBRARY
#include "../ordinary_pullbacks/pullback.cpp"
#include <cstdint>

struct Candidate {
  string name;
  int bit, days;
  bool fade = false;
  double target = 0.;
  double stop = .08;
  bool bid = false;
};
const std::vector<Candidate> upRules = {{"lag", 0, 10},
                                        {"sync", 1, 20},
                                        {"medium_lag", 5, 40},
                                        {"medium_sync", 6, 40},
                                        {"lag_turn", 2, 10},
                                        {"lag_strong", 3, 10},
                                        {"lag20", 0, 20},
                                        {"sync_high", 4, 20},
                                        {"medium60", 6, 60},
                                        {"medium_fade", 6, 60, true},
                                        {"random_lag", 7, 10},
                                        {"random_sync", 8, 20},
                                        {"random_medium_lag", 9, 40},
                                        {"random_medium_sync", 10, 40}};
const std::vector<Candidate> downRules = {{"shock", 0, 10, false, .06},
                                          {"drop", 1, 10, false, .06},
                                          {"resilient", 2, 10, false, .06},
                                          {"recover", 3, 10, false, .06},
                                          {"severe", 4, 10, false, .06},
                                          {"absolute", 5, 10, false, .06},
                                          {"slow_drop", 6, 10, false, .06},
                                          {"slow_recover", 7, 10, false, .06},
                                          {"random_shock", 8, 10, false, .06},
                                          {"random_recover", 9, 10, false, .06},
                                          {"random_slow", 10, 10, false, .06},
                                          {"shock5", 0, 5},
                                          {"shock10", 0, 10},
                                          {"shock_wide", 0, 20, false, .10},
                                          {"drop_wide", 1, 20, false, .10},
                                          {"recover_wide", 3, 20, false, .10}};
struct Traced {
  int entered = -1;
  double best = 0.;
};
const std::vector<Candidate> exitRules = {
    {"sync_original", 1, 20},
    {"sync_take3", 1, 20, false, .03, 0.},
    {"sync_take6", 1, 20, false, .06, 0.},
    {"sync_take10", 1, 20, false, .10, 0.},
    {"sync_take3_bid", 1, 20, false, .03, 0., true},
    {"sync_take6_bid", 1, 20, false, .06, 0., true},
    {"sync_target_stop", 1, 20, false, .06, .05},
    {"sync_extended_stop", 1, 20, false, .10, .08}};
struct PeerAccount {
  Book holiday, panic;
  Performance original, cash75;
  std::vector<Variant> v;
};
struct PeerStock {
  int first = -1, age = 99999, count = 0, quoted = 0;
  double mark = 0;
  bool panic = false;
  uint16_t pending = 0;
  array<int, 11> last;
  array<Traced, 4> trace;
  array<PeerAccount, 3> books;
  PeerStock() { last.fill(-1000); }
};
int main(int argc, char **argv) {
  if (argc != 11)
    return 1;
  const string dir = argv[1], exclude = argv[9];
  const string method = argv[10];
  const bool exits = method.rfind("exits", 0) == 0;
  const auto &choices = exits                          ? exitRules
                        : method.rfind("sale", 0) == 0 ? downRules
                                                       : upRules;
  bool quick = method == "primary" || method == "sale_primary" ||
               method == "exits_primary";
  std::ifstream nf(dir + "/names.txt"),
      bars(dir + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      signals(argv[4], std::ios::binary);
  std::ofstream out(argv[7]), events(argv[8]);
  if (!nf || !bars || !cl || !cal || !signals || !out || !events)
    return 2;
  std::vector<string> names, dates;
  string line, d, other;
  while (nf >> line)
    names.push_back(line);
  std::getline(cl, line);
  std::getline(cal, line);
  int n = int(names.size()), K = quick ? 4 : int(choices.size()),
      M = quick ? 1 : 3;
  std::vector<Setup> holding;
  for (const auto &c : choices)
    holding.push_back(
        {c.name, Turn, c.days, c.bid, c.target > 0, c.target, c.stop, exits});
  std::vector<PeerStock> states(n);
  for (auto &st : states)
    for (int m = 0; m < M; m++)
      st.books[m].v.resize(K);
  std::vector<Bar> b(n);
  std::vector<uint16_t> signal(n);
  events << std::setprecision(15)
         << "symbol,rule,signal,entry,exit,net,best,closed\n";
  Climate climate;
  int t = 0, start = -1, action;
  while (cl >> d >> climate.breadth >> climate.rising >> climate.average >>
             climate.repair >> climate.attack >> climate.last >>
             climate.thrust >> climate.wash >> climate.doubleWash >>
             climate.snap >> climate.rare >> climate.longRepair &&
         d <= argv[6]) {
    if (!(cal >> other >> action) || d != other)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), sizeof(Bar) * n) ||
        !signals.read(reinterpret_cast<char *>(signal.data()),
                      sizeof(uint16_t) * n))
      return 4;
    dates.push_back(d);
    bool normal = ordinary(d),
         entryAllowed = normal && d.substr(0, 4) != exclude;
    if (start < 0 && d >= argv[5])
      start = t;
    for (int j = 0; j < n; j++) {
      auto &st = states[j];
      const auto &bar = b[j];
      double prev = st.mark;
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      if (valid) {
        st.mark = bar.close;
        st.age = 0;
        ++st.count;
      } else {
        ++st.age;
        if (bar.volume == -2)
          st.mark = 0.;
      }
      if (start >= 0) {
        st.quoted += valid;
        if (st.first < 0 && valid && st.count >= 100)
          st.first = t;
      }
      if (st.first < 0)
        continue;
      for (int mode = 0; mode < M; mode++) {
        auto &a = st.books[mode];
        Session today(bar, prev, st.mark, st.age, mode, t == st.first);
        calendar(a.holiday, today, action);
        trade(a.panic, today, st.panic, false, holding[0]);
        double base = .5 * (a.holiday.nav + a.panic.nav);
        a.original.mark(base);
        a.cash75.mark(.75 * base + .25);
        for (int k = 0; k < K; k++) {
          const auto &c = choices[k];
          auto &v = a.v[k];
          bool enter = entryAllowed && (st.pending & (1 << c.bit));
          bool was = v.alone.units > 0;
          int bought = v.alone.buys, sold = v.alone.sells;
          const bool openExit =
              v.alone.force ||
              (v.alone.bracket &&
               ((c.stop > 0 && bar.open <= v.alone.entry * (1. - c.stop)) ||
                bar.open >= v.alone.entry * (1. + c.target)));
          trade(v.alone, today, false, enter, holding[k]);
          trade(v.rotated, today, st.panic, enter, holding[k]);
          if (c.fade && valid && (signal[j] & (1 << 11))) {
            if (v.alone.units)
              v.alone.force = true;
            if (v.rotated.units && v.rotated.kind == 3)
              v.rotated.force = true;
          }
          v.rotation.mark(.5 * (a.holiday.nav + v.rotated.nav));
          v.quarter.mark(.75 * base + .25 * v.alone.nav);
          if (mode == 0 && k < 4) {
            auto &tr = st.trace[k];
            if (was && valid)
              tr.best = std::max(tr.best, v.alone.sells > sold && openExit
                                              ? bar.open
                                              : bar.high);
            if (v.alone.sells > sold) {
              double actual = v.alone.cash / v.alone.entryCash - 1;
              double upper =
                  std::max(actual, tr.best * (1 - today.fee) /
                                           (v.alone.entry * (1 + today.fee)) -
                                       1);
              events << names[j] << ',' << c.name << ','
                     << dates[tr.entered - 1] << ',' << dates[tr.entered] << ','
                     << d << ',' << actual << ',' << upper << ",1\n";
              tr.entered = -1;
            }
            if (v.alone.buys > bought) {
              tr.entered = t;
              tr.best = 0;
            }
          }
        }
      }
      st.pending = 0;
      if (valid && normal)
        for (int bit = 0; bit < 11; bit++)
          if ((signal[j] & (1 << bit)) && t - st.last[bit] > 10) {
            st.pending |= (1 << bit);
            st.last[bit] = t;
          }
      st.panic = valid && climate.wash;
    }
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,extra_"
         "buys\n";
  for (int j = 0; j < n; j++) {
    auto &st = states[j];
    for (int mode = 0; mode < M; mode++) {
      auto &a = st.books[mode];
      auto write = [&](const string &rule, const string &acct, double nav,
                       double dd, int buys, int extra) {
        out << names[j] << ',' << rule << ',' << acct << ',' << mode << ','
            << (st.first == start) << ',' << st.quoted << ','
            << (st.first < 0 ? "" : dates[st.first]) << ',' << nav << ',' << dd
            << ',' << buys << ',' << extra << '\n';
      };
      int old = a.holiday.buys + a.panic.buys;
      write("base", "base", a.original.nav, a.original.dd, old, 0);
      write("cash75", "cash75", a.cash75.nav, a.cash75.dd, old, 0);
      for (int k = 0; k < K; k++) {
        auto &v = a.v[k];
        const auto &key = choices[k].name;
        write(key, "alone", v.alone.nav, v.alone.dd, v.alone.buys,
              v.alone.buys);
        write(key, "rotated", v.rotation.nav, v.rotation.dd,
              a.holiday.buys + v.rotated.buys, v.rotated.ordinaryBuys);
        write(key, "quarter", v.quarter.nav, v.quarter.dd, old + v.alone.buys,
              v.alone.buys);
        if (mode == 0 && k < 4 && st.trace[k].entered >= 0) {
          const auto &tr = st.trace[k];
          double actual = v.alone.nav / v.alone.entryCash - 1;
          double upper = std::max(
              actual,
              tr.best * (1 - fees[0]) / (v.alone.entry * (1 + fees[0])) - 1);
          events << names[j] << ',' << key << ',' << dates[tr.entered - 1]
                 << ',' << dates[tr.entered] << ',' << dates.back() << ','
                 << actual << ',' << upper << ",0\n";
        }
      }
    }
  }
  return out && events ? 0 : 5;
}
