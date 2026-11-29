#define main universal_technical_main
#include "replay.cpp"
#undef main

struct Wallet {
  CashBook a;
  int leg = 0;
  bool queued = false, locked = false;
  int firstLock = -1;
};
int main(int argc, char **argv) {
  bool density = argc == 10 && string(argv[9]) == "density";
  if (argc != 9 && !density)
    return 1;
  std::ifstream nf(string(argv[1]) + "/names.txt"),
      bars(argv[2], std::ios::binary), cl(argv[3]), hd(argv[4]),
      flt(argv[5], std::ios::binary);
  std::ofstream out(argv[8]);
  if (!nf || !bars || !cl || !hd || !flt || !out)
    return 2;
  string name, day, extra, line;
  std::vector<string> names, ds;
  while (nf >> name)
    names.push_back(name);
  std::getline(cl, line);
  std::getline(hd, line);
  struct Param {
    string name;
    int holiday;
    double weight;
    bool protect, filter;
    int type = 0;
  };
  std::vector<Param> ps;
  for (int n : {0, 3})
    for (int setting = 0; setting < 4; ++setting) {
      string k = (n ? "post10" : "spring") + string("_wallet") +
                 array<string, 4>{"", "_half", "_floor", "_filter"}[setting];
      ps.push_back({k, n, setting == 1 ? .5 : 1., setting == 2, setting == 3});
    }
  if (density) {
    ps.clear();
    for (int type : {0, 1, 2})
      for (int h : {-1, 3})
        for (double w : {1., .5})
          ps.push_back(
              {array<string, 3>{"extreme", "moderate", "local_atr"}[type] +
                   (h == -1 ? "_only" : "_post10") + (w == 1 ? "" : "_half"),
               h, w, false, false, type});
  }
  struct Stock {
    int count = 0, quoted = 0, anchor = -1, age = 0;
    double last = 0, sum = 0;
    array<double, 14> range{};
  };
  std::vector<Stock> state(names.size());
  std::vector<Bar> b(names.size());
  std::vector<char> filter(names.size());
  std::vector<array<Wallet, Modes>> books(names.size() * ps.size());
  int t = 0, beg = -1, lastMod = -1000, lastLocal = -1000;
  Climate m;
  array<int, 5> ho{};
  while (cl >> day >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         day <= argv[7]) {
    if (!(hd >> extra) || extra != day)
      return 3;
    for (int &v : ho)
      if (!(hd >> v))
        return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()),
                   b.size() * sizeof(Bar)) ||
        !flt.read(filter.data(), filter.size()))
      return 4;
    ds.push_back(day);
    if (day >= argv[6] && beg < 0)
      beg = t;
    bool moderate = t - lastMod > 5 && m.rising <= .2 && m.average <= -.02;
    bool ordinary =
        t - lastLocal > 5 && m.rising <= 1. / 3 && m.average <= -.015;
    if (moderate)
      lastMod = t;
    if (ordinary)
      lastLocal = t;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &st = state[j];
      const auto &bar = b[j];
      const double prior = st.last;
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      double atr = st.count >= 14 ? st.sum / 14. : 0.;
      if (valid) {
        int k = st.count % 14;
        double tr =
            st.count ? std::max({bar.high - bar.low, std::abs(bar.high - prior),
                                 std::abs(bar.low - prior)})
                     : bar.high - bar.low;
        st.sum += tr - st.range[k];
        st.range[k] = tr;
        ++st.count;
        st.last = bar.close;
        st.age = 0;
      } else {
        ++st.age;
        if (bar.volume == -2)
          st.last = 0;
      }
      if (beg < 0)
        continue;
      if (valid)
        ++st.quoted;
      if (st.anchor < 0) {
        if (!valid || st.count < 100)
          continue;
        st.anchor = t;
      }
      for (size_t k = 0; k < ps.size(); ++k)
        for (int z = 0; z < Modes; ++z) {
          const auto &par = ps[k];
          auto &w = books[j * ps.size() + k][z];
          auto &a = w.a;
          if (par.protect && !w.locked && !a.units && a.cash >= 1.10) {
            w.locked = true;
            w.firstLock = t;
          }
          if (!a.units) {
            w.leg = par.holiday >= 0 && ho[par.holiday] == 1 ? 1
                    : w.queued                               ? 2
                                                             : 0;
            a.pending = (w.leg && (!par.filter || filter[j])) ? 1 : 0;
          } else if (w.leg == 1 && par.holiday >= 0 && ho[par.holiday] == -1)
            a.pending = -1;
          const double weight = (w.locked && a.cash > 0)
                                    ? std::max(0., 1. - 1.02 / a.cash)
                                    : par.weight;
          Config cfg{"wallet",
                     Repair,
                     w.leg == 2 ? 10 : 0,
                     w.leg == 2 ? .08 : 0.,
                     w.leg == 2 ? .06 : 0.,
                     weight};
          a.step(bar, prior, z == 2 && st.age >= 60 ? 0 : st.last, 0, cfg, z,
                 st.anchor == t);
          w.queued =
              valid && (par.type == 0   ? m.wash
                        : par.type == 1 ? moderate
                                        : ordinary && atr > 0 &&
                                              bar.close <= prior - 1.5 * atr);
        }
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,mode,quoted,start_ready,anchor,nav,mdd,buys,sells,wins,"
         "exposed,blocked,lockdate\n";
  for (size_t j = 0; j < names.size(); ++j) {
    auto &st = state[j];
    for (size_t k = 0; k < ps.size(); ++k)
      for (int z = 0; z < Modes; ++z) {
        auto &w = books[j * ps.size() + k][z];
        auto &a = w.a;
        out << names[j] << ',' << ps[k].name << ',' << z << ',' << st.quoted
            << ',' << (st.anchor == beg) << ','
            << (st.anchor < 0 ? "" : ds[st.anchor]) << ',' << a.nav << ','
            << a.dd << ',' << a.buys << ',' << a.sells << ',' << a.wins << ','
            << a.exposed << ',' << a.blocked << ','
            << (w.firstLock < 0 ? "" : ds[w.firstLock]) << '\n';
      }
  }
  return out ? 0 : 5;
}
