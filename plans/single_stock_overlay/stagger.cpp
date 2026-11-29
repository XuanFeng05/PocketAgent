#define main universal_base_main
#include "../universal_stock_rules/replay.cpp"
#undef main
using Weights = std::vector<std::pair<int, double>>;
struct Choice {
  string name;
  Weights legs;
};
Weights combine(Weights a, Weights b) {
  for (auto &item : a)
    item.second *= .5;
  for (auto item : b)
    a.push_back({item.first, item.second * .5});
  return a;
}
int main(int argc, char **argv) {
  const bool holidayMode = argc == 10 && string(argv[9]) == "--holiday";
  if (argc != 9 && !holidayMode)
    return 1;
  std::ifstream nf(string(argv[1]) + "/names.txt"),
      bars(argv[2], std::ios::binary), cl(argv[3]), hd(argv[4]);
  string skip = argv[8];
  std::ofstream out(string(argv[7]) + ".csv"),
      trades(string(argv[7]) + "_events.csv");
  if (!nf || !bars || !cl || !hd || !out || !trades)
    return 2;
  std::vector<string> names, dates;
  string d, s;
  while (nf >> s)
    names.push_back(s);
  std::getline(cl, s);
  std::getline(hd, s);
  // 0..3 are dated spring windows. The rest are staggered panic orders.
  constexpr int N = 12;
  const array<int, 8> offset{1, 2, 3, 5, 3, 5, 3, 5};
  Weights original{{4, 1}}, near{{4, 1. / 3}, {5, 1. / 3}, {6, 1. / 3}},
      wide{{4, 1. / 3}, {6, 1. / 3}, {7, 1. / 3}},
      confirm{{4, 1. / 3}, {8, 1. / 3}, {9, 1. / 3}},
      fall{{4, 1. / 3}, {10, 1. / 3}, {11, 1. / 3}};
  std::vector<Choice> combinations;
  std::vector<std::pair<string, Weights>> holidaySets = {
      {"fixed", {{0, 1}}},
      {"exit_spread", {{1, .5}, {2, .5}}},
      {"entry_spread", {{0, .5}, {3, .5}}}};
  if (holidayMode)
    holidaySets = {{"base", {{0, 1}}},
                   {"nat", {{1, 1}}},
                   {"advance", {{2, 1}}},
                   {"prelast", {{3, 1}}}};
  for (auto [hs, h] : holidaySets)
    for (auto [ps, p] :
         std::vector<std::pair<string, Weights>>{{"one", original},
                                                 {"near", near},
                                                 {"wide", wide},
                                                 {"confirm", confirm},
                                                 {"dip", fall}})
      combinations.push_back({hs + "_" + ps, combine(h, p)});
  struct StockState {
    int count = 0, anchor = -1, quoted = 0, age = 99999, wash = -100000;
    double last = 0, atWash = 0;
    bool prevTraded = false;
  };
  struct Tracker {
    double peak = 1, dd = 0, nav = 1;
    int exposed = 0;
  };
  std::vector<StockState> stocks(names.size());
  std::vector<Bar> b(names.size());
  std::vector<array<CashBook, Modes>> books(names.size() * N);
  std::vector<array<Tracker, Modes>> trackers(names.size() *
                                              combinations.size());
  std::vector<int> entered(names.size() * N, -1);
  std::vector<double> funding(names.size() * N);
  Climate m;
  int t = 0, beg = -1;
  array<int, 4> ho{};
  Config cal{"", Repair, 0, 0.}, panic{"", Repair, 10, .08, .06};
  out << std::setprecision(15)
      << "symbol,rule,mode,ready,quoted,anchor,nav,mdd,exposed,orders\n";
  trades << std::setprecision(15)
         << "symbol,leg,signal,entry,exit,factor,over\n";
  std::vector<int> trigger(names.size() * N, -1);
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[6]) {
    if (!(hd >> s) || s != d)
      return 3;
    for (auto &v : ho)
      if (!(hd >> v))
        return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), sizeof(Bar) * b.size()))
      return 4;
    dates.push_back(d);
    if (d >= argv[5] && beg < 0)
      beg = t;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &st = stocks[j];
      const auto &bar = b[j];
      bool good = bar.volume > 0 && std::isfinite(bar.close);
      double prev = st.last;
      if (good) {
        ++st.count;
        st.age = 0;
        st.last = bar.close;
      } else {
        ++st.age;
        if (bar.volume == -2)
          st.last = 0.;
      }
      if (beg < 0)
        continue;
      st.quoted += good;
      if (st.anchor < 0) {
        if (!good || st.count < 100)
          continue;
        st.anchor = t;
      }
      for (int k = 0; k < N; ++k) {
        int event = k < 4 ? t : st.wash;
        bool buy = k < 4 ? ho[k] > 0 : t - st.wash == offset[k - 4];
        // All spring variants of a given episode share its date of reopening.
        if (!holidayMode && k == 3 && buy)
          event = t - 2;
        if (k >= 8 && k <= 9)
          buy = buy && st.prevTraded && prev > st.atWash;
        if (k >= 10)
          buy = buy && st.prevTraded && prev < st.atWash;
        if (buy && skip != "none" && event >= 0 &&
            dates[event].compare(0, skip.size(), skip) == 0)
          buy = false;
        for (int mode = 0; mode < Modes; mode++) {
          size_t id = j * N + k;
          auto &a = books[id][mode];
          int buys = a.buys, sells = a.sells;
          double cash = a.cash;
          if (buy && !a.units && (k >= 4 || ho[k] == 1))
            a.pending = 1;
          if (k < 4 && ho[k] == -1 && a.units)
            a.pending = -1;
          double oldPeak = a.peak, oldDD = a.dd;
          bool heldAtOpen = a.units > 0;
          a.step(bar, prev, mode == 2 && st.age >= 60 ? 0. : st.last, 0,
                 k < 4 ? cal : panic, mode, t == st.anchor);
          if (k < 4 && ho[k] == -2 && a.units) {
            bool locked = mode == 2 && prev > 0 &&
                          std::abs(bar.high - bar.low) < 1e-9 &&
                          bar.open < .953 * prev;
            if (!good || locked)
              a.pending = -1;
            else {
              a.sell(bar.close, fees[mode]);
              --a.exposed;
              a.nav = a.cash;
              a.peak = std::max(oldPeak, a.nav);
              a.dd = std::max(oldDD, 1 - a.nav / a.peak);
            }
          }
          if (buy && k < 4 && ho[k] == 2 && !heldAtOpen && !a.units && good &&
              t > st.anchor && a.cash > 0) {
            bool locked = mode == 2 && prev > 0 &&
                          std::abs(bar.high - bar.low) < 1e-9 &&
                          bar.open > 1.047 * prev;
            if (!locked) {
              a.buy(bar.close, fees[mode]);
              a.holding = 1;
              ++a.exposed;
              a.nav = a.cash + a.units * bar.close;
              a.peak = std::max(oldPeak, a.nav);
              a.dd = std::max(oldDD, 1 - a.nav / a.peak);
            }
          }
          if (mode == 0 && skip == "none") {
            if (a.buys > buys) {
              entered[id] = t;
              trigger[id] = event;
              funding[id] = cash;
            }
            if (a.sells > sells) {
              trades << names[j] << ',' << k << ',' << dates[trigger[id]] << ','
                     << dates[entered[id]] << ',' << d << ','
                     << a.cash / funding[id] << ",1\n";
              entered[id] = -1;
            }
          }
        }
      }
      if (m.wash && good) {
        st.wash = t;
        st.atWash = bar.close;
      }
      st.prevTraded = good;
      for (size_t k = 0; k < combinations.size(); k++)
        for (int mode = 0; mode < Modes; mode++) {
          auto &tr = trackers[j * combinations.size() + k][mode];
          tr.nav = 0.;
          bool exposed = false;
          for (auto [leg, w] : combinations[k].legs) {
            auto &a = books[j * N + leg][mode];
            tr.nav += w * a.nav;
            exposed |= a.units > 0;
          }
          tr.peak = std::max(tr.peak, tr.nav);
          tr.dd = std::max(tr.dd, 1 - tr.nav / tr.peak);
          tr.exposed += exposed;
        }
    }
    ++t;
  }
  for (size_t j = 0; j < names.size(); j++) {
    auto &s = stocks[j];
    for (int i = 0; i < N; i++) {
      size_t id = j * N + i;
      if (entered[id] >= 0)
        trades << names[j] << ',' << i << ',' << dates[trigger[id]] << ','
               << dates[entered[id]] << ',' << dates.back() << ','
               << books[id][0].nav / funding[id] << ",0\n";
    }
    for (size_t k = 0; k < combinations.size(); ++k)
      for (int mode = 0; mode < Modes; mode++) {
        auto &v = trackers[j * combinations.size() + k][mode];
        int fills = 0;
        for (auto [leg, w] : combinations[k].legs) {
          auto &g = books[j * N + leg][mode];
          fills += g.buys + g.sells;
        }
        out << names[j] << ',' << combinations[k].name << ',' << mode << ','
            << (s.anchor == beg) << ',' << s.quoted << ','
            << (s.anchor < 0 ? "" : dates[s.anchor]) << ',' << v.nav << ','
            << v.dd << ',' << v.exposed << ',' << fills << '\n';
      }
  }
  return out && trades ? 0 : 5;
}
