#define POCKETAGENT_EVENT_WALLET_LIBRARY
#include "../single_stock_overlay/budget.cpp"

const array<string, 7> filters = {"unchanged",   "last_one", "recent_one",
                                  "recent_exit", "last_two", "low_quarter",
                                  "liquid_exit"};
struct FilterStock {
  array<array<Wallet, 4>, 7> books;
  array<int, 20> low{}, trading{};
  double mark = 0;
  int rawCents = 0, count = 0, lowCount = 0, traded = 0, quoted = 0,
      anchor = -1, age = 99999;
  bool panic = false;
};
int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  string folder = argv[1], word, d, other;
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      raws(argv[4], std::ios::binary);
  std::ofstream out(argv[7]);
  if (!nf || !bars || !cl || !cal || !raws || !out)
    return 2;
  std::vector<string> names, dates;
  while (nf >> word)
    names.push_back(word);
  std::getline(cl, word);
  std::getline(cal, word);
  int n = int(names.size());
  std::vector<FilterStock> states(n);
  std::vector<Bar> b(n);
  std::vector<double> raw(n);
  Climate m;
  int t = 0, start = -1, action;
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[6]) {
    if (!(cal >> other >> action) || d != other)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)))
      return 4;
    dates.push_back(d);
    if (start < 0 && d >= argv[5])
      start = t;
    for (int j = 0; j < n; j++) {
      const auto &bar = b[j];
      auto &s = states[j];
      bool ok = bar.volume > 0 && std::isfinite(bar.close);
      bool ready = s.anchor >= 0;
      double prior = s.mark;
      s.age = ok ? 0 : s.age + 1;
      if (ok)
        s.mark = bar.close;
      else if (bar.volume == -2)
        s.mark = 0;
      if (start >= 0) {
        s.quoted += ok;
        if (!ready && ok && s.count >= 99)
          s.anchor = t;
      }
      if (s.anchor >= 0) {
        for (int k = 0; k < 7; k++) {
          double w = action > 0 ? 1. : .5;
          bool one = s.rawCents > 0 && s.rawCents <= 100;
          bool recent = s.lowCount > 0;
          if ((k == 1 && one) || ((k == 2 || k == 3 || k == 6) && recent) ||
              (k == 4 && s.rawCents > 0 && s.rawCents <= 200) ||
              (k == 6 && s.traded < 18))
            w = 0;
          if (k == 5 && recent)
            w = .25;
          for (int mode = 0; mode < 4; mode++) {
            auto &a = s.books[k][mode];
            if ((k == 3 || k == 6) && one && a.units)
              a.forced = true;
            a.step(t, ready, action, s.panic, bar, prior,
                   mode >= 2 && s.age >= 60 ? 0 : s.mark, w, mode, raw[j],
                   names[j].rfind("688", 0) == 0 ? 2 : 1);
          }
        }
      }
      s.panic = s.anchor >= 0 && ok && m.wash;
      int slot = t % 20;
      s.traded += int(ok) - s.trading[slot];
      s.trading[slot] = ok;
      if (ok) {
        if (!(std::isfinite(raw[j]) && raw[j] > 0))
          return 5;
        s.rawCents = int(std::lround(100 * raw[j] * bar.close / bar.open));
        int low = s.rawCents <= 100;
        slot = s.count % 20;
        s.lowCount += low - s.low[slot];
        s.low[slot] = low;
        ++s.count;
      }
    }
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,mode,ready,quoted,anchor,nav,mdd,buys,sells,weight\n";
  for (int j = 0; j < n; j++)
    for (int k = 0; k < 7; k++)
      for (int mode = 0; mode < 4; mode++) {
        const auto &s = states[j];
        const auto &a = s.books[k][mode];
        out << names[j] << ',' << filters[k] << ',' << mode << ','
            << (s.anchor == start) << ',' << s.quoted << ','
            << (s.anchor < 0 ? "" : dates[s.anchor]) << ','
            << std::max(0., a.nav / 100000) << ',' << a.dd << ',' << a.buys
            << ',' << a.sells << ',' << a.weightDays / std::max(1, t - start)
            << '\n';
      }
  return out ? 0 : 6;
}
