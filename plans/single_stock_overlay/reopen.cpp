#define main universal_base_main
#include "../universal_stock_rules/replay.cpp"
#undef main
struct ReopenState {
  int count = 0, quoted = 0, anchor = -1, age = 9999;
  double last = 0;
};
struct Acc {
  double nav = 1, peak = 1, dd = 0;
  int exposed = 0;
  void update(double value, bool holding) {
    nav = value;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    exposed += holding;
  }
};
int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  std::ifstream ns(string(argv[1]) + "/names.txt"),
      raw(argv[2], std::ios::binary), cl(argv[3]), hd(argv[4]);
  std::ofstream out(argv[7]);
  if (!ns || !raw || !cl || !hd || !out)
    return 2;
  std::vector<string> names, legs, dates;
  string d, z;
  while (ns >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(hd, z);
  std::istringstream header(z);
  header >> z;
  while (header >> z)
    legs.push_back(z);
  const int n = int(names.size()), k = int(legs.size()),
            wash = k; // first calendar column is original spring post10
  std::vector<Bar> bars(n);
  std::vector<ReopenState> stock(n);
  std::vector<array<CashBook, 3>> book(n * (k + 1));
  std::vector<array<Acc, 3>> summary(n * k * 2);
  std::vector<int> action(k);
  Config cal{"", Repair, 0, 0.}, panic{"", Repair, 10, .08, .06};
  int t = 0, beg = -1;
  Climate market;
  while (cl >> d >> market.breadth >> market.rising >> market.average >>
             market.repair >> market.attack >> market.last >> market.thrust >>
             market.wash >> market.doubleWash >> market.snap >> market.rare >>
             market.longRepair &&
         d <= argv[6]) {
    if (!(hd >> z) || z != d)
      return 3;
    for (int &v : action)
      if (!(hd >> v))
        return 3;
    if (!raw.read(reinterpret_cast<char *>(bars.data()), n * sizeof(Bar)))
      return 4;
    if (d >= argv[5] && beg < 0)
      beg = t;
    dates.push_back(d);
    for (int j = 0; j < n; j++) {
      auto &s = stock[j];
      auto &bar = bars[j];
      double prev = s.last;
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      if (valid) {
        ++s.count;
        s.age = 0;
        s.last = bar.close;
      } else {
        ++s.age;
        if (bar.volume == -2)
          s.last = 0;
      }
      if (beg < 0)
        continue;
      s.quoted += valid;
      if (s.anchor < 0) {
        if (!valid || s.count < 100)
          continue;
        s.anchor = t;
      }
      auto *a = &book[j * (k + 1)];
      auto *result = &summary[j * k * 2];
      for (int mode = 0; mode < 3; mode++) {
        const double mark = mode == 2 && s.age >= 60 ? 0. : s.last;
        a[wash][mode].step(bar, prev, mark, valid && market.wash ? 1 : 0, panic,
                           mode, s.anchor == t);
        for (int i = 0; i < k; i++) {
          auto &b = a[i][mode];
          if (action[i] == 1 && !b.units)
            b.pending = 1;
          if (action[i] == -1 && b.units)
            b.pending = -1;
          const double oldPeak = b.peak, oldDD = b.dd;
          const bool heldAtOpen = b.units > 0;
          b.step(bar, prev, mark, 0, cal, mode, s.anchor == t);
          if (action[i] == -2 && b.units) {
            bool blocked = mode == 2 && prev > 0 &&
                           std::abs(bar.high - bar.low) < 1e-9 &&
                           bar.open < prev * .953;
            if (!valid || blocked) {
              b.pending = -1;
              if (blocked)
                ++b.blocked;
            } else {
              b.sell(bar.close, fees[mode]);
              --b.exposed;
              b.nav = b.cash;
              b.peak = std::max(oldPeak, b.nav);
              b.dd = std::max(oldDD, 1 - b.nav / b.peak);
            }
          }
          if (action[i] == 2 && !heldAtOpen && !b.units && valid &&
              t > s.anchor && b.cash > 0) {
            const bool blocked = mode == 2 && prev > 0 &&
                                 std::abs(bar.high - bar.low) < 1e-9 &&
                                 bar.open > prev * 1.047;
            if (blocked)
              ++b.blocked;
            else {
              b.buy(bar.close, fees[mode]);
              b.holding = 1;
              ++b.exposed;
              b.nav = b.cash + b.units * mark;
              b.peak = std::max(b.peak, b.nav);
              b.dd = std::max(b.dd, 1 - b.nav / b.peak);
            }
          }
          result[2 * i][mode].update(.5 * (b.nav + a[wash][mode].nav),
                                     b.units || a[wash][mode].units);
          result[2 * i + 1][mode].update(
              .375 * (a[0][mode].nav + a[wash][mode].nav) + .25 * b.nav,
              b.units || a[0][mode].units || a[wash][mode].units);
        }
      }
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,style,mode,ready,quoted,anchor,nav,mdd,exposed,orders\n";
  for (int j = 0; j < n; j++) {
    auto &s = stock[j];
    auto *a = &book[j * (k + 1)];
    auto *result = &summary[j * k * 2];
    for (int i = 0; i < k; i++)
      for (int mode = 0; mode < 3; mode++) {
        auto &b = a[i][mode];
        auto &c = a[wash][mode];
        for (int style = 0; style < 3; style++) {
          auto &combo = result[2 * i + (style == 2)][mode];
          out << names[j] << ',' << legs[i] << ',' << style << ',' << mode
              << ',' << (s.anchor == beg) << ',' << s.quoted << ','
              << (s.anchor < 0 ? "" : dates[s.anchor]) << ','
              << (style ? combo.nav : b.nav) << ',' << (style ? combo.dd : b.dd)
              << ',' << (style ? combo.exposed : b.exposed) << ','
              << b.buys + b.sells + (style ? c.buys + c.sells : 0) +
                     (style == 2 ? a[0][mode].buys + a[0][mode].sells : 0)
              << '\n';
        }
      }
  }
  return out ? 0 : 5;
}
