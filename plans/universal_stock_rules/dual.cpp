#define main universal_technical_main
#include "replay.cpp"
#undef main

struct Mix {
  string name;
  int holiday, panic;
  double wh, wp;
};
struct PairState {
  int count = 0, anchor = -1, quoted = 0, age = 0;
  double last = 0, trsum = 0;
  array<double, 14> tr{};
  std::vector<array<CashBook, Modes>> legs;
  std::vector<array<double, Modes>> peak, dd;
  std::vector<array<int, Modes>> exposed;
  std::vector<double> entry_cash;
  std::vector<int> entered;
  PairState(int nl, int nm)
      : legs(nl), peak(nm), dd(nm), exposed(nm), entry_cash(nl),
        entered(nl, -1) {
    for (auto &x : peak)
      x.fill(1.);
  }
};
int main(int argc, char **argv) {
  if (argc != 9)
    return 1;
  std::ifstream ns(string(argv[1]) + "/names.txt"),
      bs(argv[2], std::ios::binary), cl(argv[3]), hol(argv[4]);
  std::ofstream metrics(string(argv[7]) + "_stocks.csv"),
      trades(string(argv[7]) + "_trades.csv");
  if (!ns || !bs || !cl || !hol || !metrics || !trades)
    return 2;
  std::vector<string> names, ds;
  string day, line, other;
  while (ns >> day)
    names.push_back(day);
  std::getline(cl, line);
  std::getline(hol, line);
  const int NL = 8;
  const array<string, NL> label = {"spring_post", "post3",      "post5",
                                   "post10",      "post_delay", "wash_target",
                                   "wash_small",  "wash_atr"};
  std::vector<Mix> mixes;
  for (int k = 0; k < NL; ++k)
    mixes.push_back({label[k], k, k, 1, 0});
  for (int k = 0; k < 5; ++k)
    mixes.push_back({"pair_" + label[k], k, 5, .5, .5});
  mixes.push_back({"pair_half", 0, 5, .25, .25});
  mixes.push_back({"pair_quarter", 0, 5, .125, .125});
  mixes.push_back({"holiday_heavy", 0, 5, .75, .25});
  mixes.push_back({"panic_heavy", 0, 5, .25, .75});
  mixes.push_back({"pair_small_target", 0, 6, .5, .5});
  mixes.push_back({"pair_atr", 0, 7, .5, .5});
  const int NM = int(mixes.size());
  std::vector<PairState> stock;
  stock.reserve(names.size());
  for (size_t j = 0; j < names.size(); ++j)
    stock.emplace_back(NL, NM);
  std::vector<Bar> bars(names.size());
  std::vector<array<double, Modes>> absATR(names.size());
  Climate m;
  int t = 0, beg = -1;
  array<int, 5> ho{};
  const string skip = argv[8];
  trades << std::setprecision(14)
         << "symbol,leg,buy,exit,gross_factor,status\n";
  while (cl >> day >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         day <= argv[6]) {
    if (!(hol >> other) || other != day)
      return 3;
    for (int &v : ho)
      if (!(hol >> v))
        return 3;
    if (!bs.read(reinterpret_cast<char *>(bars.data()),
                 sizeof(Bar) * bars.size()))
      return 4;
    ds.push_back(day);
    if (day >= argv[5] && beg < 0)
      beg = t;
    bool omit = skip != "none" && day.compare(0, skip.size(), skip) == 0;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &s = stock[j];
      const auto &b = bars[j];
      bool good = b.volume > 0 && std::isfinite(b.close);
      const double prior = s.last, atr = s.count >= 14 ? s.trsum / 14. : 0.;
      if (good) {
        int ix = s.count % 14;
        double tr = s.count
                        ? std::max({b.high - b.low, std::abs(b.high - prior),
                                    std::abs(b.low - prior)})
                        : b.high - b.low;
        s.trsum += tr - s.tr[ix];
        s.tr[ix] = tr;
        ++s.count;
        s.age = 0;
        s.last = b.close;
      } else {
        ++s.age;
        if (b.volume == -2)
          s.last = 0;
      }
      if (beg < 0)
        continue;
      if (good)
        ++s.quoted;
      if (s.anchor < 0) {
        if (!good || s.count < 100)
          continue;
        s.anchor = t;
      }
      for (int k = 0; k < NL; ++k)
        for (int z = 0; z < Modes; ++z) {
          auto &a = s.legs[k][z];
          int buys = a.buys, sells = a.sells;
          double cash = a.cash;
          if (k < 5) {
            if (ho[k] == 1 && !a.units)
              a.pending = 1;
            if (ho[k] == -1 && a.units)
              a.pending = -1;
          }
          if (omit && a.pending > 0)
            a.pending = 0;
          Config cfg{label[k], Repair, k >= 5 ? 10 : 0,
                     k == 5   ? .08
                     : k == 6 ? .06
                              : 0.,
                     k == 5   ? .06
                     : k == 6 ? .03
                              : 0.};
          if (k == 7) {
            if (!a.units && a.pending > 0 && good)
              absATR[j][z] = atr / b.open;
            cfg.stop = 1.5 * absATR[j][z];
            cfg.target = .75 * absATR[j][z];
          }
          a.step(b, prior, z == 2 && s.age >= 60 ? 0 : s.last,
                 good && k >= 5 ? m.wash : 0, cfg, z, t == s.anchor);
          if (z == 0 && (k == 0 || k == 3 || k == 5)) {
            if (a.buys > buys) {
              s.entry_cash[k] = cash;
              s.entered[k] = t;
            }
            if (a.sells > sells) {
              trades << names[j] << ',' << label[k] << ',' << ds[s.entered[k]]
                     << ',' << day << ',' << a.cash / s.entry_cash[k]
                     << ",closed\n";
              s.entered[k] = -1;
            }
          }
        }
      for (int k = 0; k < NM; ++k)
        for (int z = 0; z < Modes; ++z) {
          auto &x = mixes[k];
          auto &a = s.legs[x.holiday][z];
          auto &b2 = s.legs[x.panic][z];
          double nav = 1 - x.wh - x.wp + x.wh * a.nav + x.wp * b2.nav;
          s.peak[k][z] = std::max(s.peak[k][z], nav);
          s.dd[k][z] = std::max(s.dd[k][z], 1 - nav / s.peak[k][z]);
          s.exposed[k][z] +=
              (x.wh > 0 && a.units > 0) || (x.wp > 0 && b2.units > 0);
        }
    }
    ++t;
  }
  metrics << std::setprecision(14)
          << "symbol,rule,mode,quoted,start_ready,anchor,nav,mdd,buys,sells,"
             "wins,exposed,blocked\n";
  for (size_t j = 0; j < names.size(); ++j) {
    auto &s = stock[j];
    for (int k : {0, 3, 5})
      if (s.entered[k] >= 0)
        trades << names[j] << ',' << label[k] << ',' << ds[s.entered[k]] << ','
               << ds.back() << ',' << s.legs[k][0].nav / s.entry_cash[k]
               << ",open\n";
    for (int k = 0; k < NM; ++k)
      for (int z = 0; z < Modes; ++z) {
        auto &x = mixes[k];
        auto &a = s.legs[x.holiday][z];
        auto &b = s.legs[x.panic][z];
        bool second = x.wp > 0;
        metrics << names[j] << ',' << x.name << ',' << z << ',' << s.quoted
                << ',' << (s.anchor == beg) << ','
                << (s.anchor < 0 ? "" : ds[s.anchor]) << ','
                << 1 - x.wh - x.wp + x.wh * a.nav + x.wp * b.nav << ','
                << s.dd[k][z] << ',' << a.buys + second * b.buys << ','
                << a.sells + second * b.sells << ',' << a.wins + second * b.wins
                << ',' << s.exposed[k][z] << ','
                << a.blocked + second * b.blocked << '\n';
      }
  }
  return metrics && trades ? 0 : 5;
}
