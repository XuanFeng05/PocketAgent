#define main universal_technical_main
#include "replay.cpp"
#undef main

int main(int argc, char **argv) {
  if (argc != 7)
    return 1;
  std::ifstream ni(string(argv[1]) + "/names.txt"),
      bars(argv[2], std::ios::binary), orders(argv[3]);
  std::ofstream out(argv[6]);
  if (!ni || !bars || !orders || !out)
    return 2;
  std::vector<string> sy, dates, types;
  string name, line;
  while (ni >> name)
    sy.push_back(name);
  std::getline(orders, line);
  std::istringstream head(line);
  head >> name;
  while (head >> name)
    types.push_back(name);
  std::vector<Config> cfg;
  for (auto &k : types)
    cfg.push_back({k, Repair, 0, k == "both_stop" ? .08 : 0., 0,
                   k == "both_half" ? .5 : 1.});
  struct Symbol {
    array<double, 20> close{};
    int count = 0, first = -1, anchor = -1, quoted = 0, age = 0;
    double last = 0, sum = 0;
  };
  std::vector<Symbol> stocks(sy.size());
  std::vector<Bar> b(sy.size());
  std::vector<array<CashBook, Modes>> ac(sy.size() * types.size());
  std::vector<int> action(types.size());
  int t = 0, begin = -1;
  while (orders >> name && name <= argv[5]) {
    for (int &s : action)
      if (!(orders >> s))
        return 3;
    dates.push_back(name);
    if (!bars.read(reinterpret_cast<char *>(b.data()), b.size() * sizeof(Bar)))
      return 4;
    if (name >= argv[4] && begin < 0)
      begin = t;
    for (size_t j = 0; j < sy.size(); ++j) {
      auto &st = stocks[j];
      const Bar &bar = b[j];
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      const double prior = st.last;
      bool ma_ok = st.count >= 20 && prior > st.sum / 20;
      if (valid) {
        int slot = st.count % 20;
        st.sum += bar.close - st.close[slot];
        st.close[slot] = bar.close;
        st.count++;
        st.last = bar.close;
        st.age = 0;
      } else {
        ++st.age;
        if (bar.volume == -2)
          st.last = 0;
      }
      if (begin < 0)
        continue;
      if (valid) {
        ++st.quoted;
        if (st.first < 0)
          st.first = t;
      }
      if (st.anchor < 0) {
        if (!valid || st.count < 100)
          continue;
        st.anchor = t;
      }
      for (size_t k = 0; k < types.size(); ++k) {
        auto &accounts = ac[j * types.size() + k];
        for (int m = 0; m < Modes; ++m) {
          auto &a = accounts[m];
          if (action[k] > 0 && (types[k] != "both_ma20" || ma_ok) && !a.units)
            a.pending = 1;
          if (action[k] < 0 && a.units)
            a.pending = -1;
          a.step(bar, prior, (m == 2 && st.age >= 60) ? 0. : st.last, 0, cfg[k],
                 m, t == st.anchor);
        }
      }
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,mode,quoted,start_ready,anchor,nav,mdd,buys,sells,wins,"
         "exposed,blocked\n";
  for (size_t j = 0; j < sy.size(); ++j) {
    auto &st = stocks[j];
    for (size_t k = 0; k < types.size(); ++k)
      for (int m = 0; m < Modes; ++m) {
        auto &a = ac[j * types.size() + k][m];
        out << sy[j] << ',' << types[k] << ',' << m << ',' << st.quoted << ','
            << (st.anchor == begin) << ','
            << (st.anchor < 0 ? "" : dates[st.anchor]) << ',' << a.nav << ','
            << a.dd << ',' << a.buys << ',' << a.sells << ',' << a.wins << ','
            << a.exposed << ',' << a.blocked << '\n';
      }
  }
  return out ? 0 : 5;
}
