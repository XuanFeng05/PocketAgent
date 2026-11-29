#define main universal_base_main
#include "../universal_stock_rules/replay.cpp"
#undef main
struct GridRule {
  string name;
  double band, initial;
  bool ema, range;
};
struct Input {
  array<double, 62> closes{};
  array<double, 14> ranges{};
  int count = 0;
  double ema = 0, atrSum = 0, last = 0, variation = 0;
  double efficiency() const {
    if (count < 61 || variation <= 0)
      return 1;
    return std::abs(last - closes[(count - 61) % 62]) / variation;
  }
  void update(const Bar &b) {
    if (!(b.volume > 0 && std::isfinite(b.close)))
      return;
    double tr = count ? std::max({b.high - b.low, std::abs(b.high - last),
                                  std::abs(b.low - last)})
                      : b.high - b.low;
    if (count >= 61)
      variation -=
          std::abs(closes[(count - 60) % 62] - closes[(count - 61) % 62]);
    if (count)
      variation += std::abs(b.close - last);
    atrSum += tr - ranges[count % 14];
    ranges[count % 14] = tr;
    ema = count ? ema + (2. / 21) * (b.close - ema) : b.close;
    closes[count % 62] = b.close;
    last = b.close;
    ++count;
  }
};
constexpr int Gmodes = 5;
constexpr double grFees[Gmodes] = {.001, .002, .001, .001, .001};
struct GridBook {
  double cash = 1, q = 0, nav = 1, peak = 1, dd = 0, combinedPeak = 1,
         combinedDD = 0, turn = 0;
  int buys = 0, sells = 0, both = 0, rounds = 0;
  bool started = false;
  void step(int t, int anchor, const Bar &b, const Input &f, double prev,
            double mark, const GridRule &r, int mode, double base) {
    if (b.volume == -2)
      q = 0.;
    const bool ok = b.volume > 0 && std::isfinite(b.close);
    const bool flat = mode == 2 && prev > 0 && std::abs(b.high - b.low) < 1e-9;
    const bool lockBuy = flat && b.open > prev * 1.047,
               lockSell = flat && b.open < prev * .953;
    double rate = grFees[mode], oldnav = nav;
    if (ok && t > anchor && !started) {
      if (!lockBuy || r.initial == 0) {
        double spend = cash * r.initial;
        q = spend / (b.open * (1 + rate));
        cash -= spend;
        if (spend > 0) {
          ++buys;
          turn += spend;
        }
        started = true;
      }
    } else if (ok && started && prev > 0) {
      double atr = f.atrSum / 14, center = r.ema ? f.ema : prev,
             bid = center - r.band * atr, ask = center + r.band * atr;
      double reserve = std::min({.10 * oldnav, cash / (1 + rate),
                                 std::max(0., .50 * oldnav - q * prev)});
      double buyQty = bid > 0 ? reserve / bid : 0,
             sellQty = std::min(q, .10 * oldnav / ask);
      double through = mode == 3 ? .25 * atr : 0.;
      const double tol = 1e-10 * std::max(1., prev);
      bool buy = buyQty > 1e-12 && bid < prev - tol &&
                 (!r.range || f.efficiency() <= .25 + 1e-12) && !lockBuy &&
                 b.low < bid - through - tol;
      bool sell = sellQty > 1e-12 && ask > prev + tol && !lockSell &&
                  b.high > ask + through + tol;
      double bp = std::min(b.open, bid), sp = std::max(b.open, ask);
      if (buy && sell) {
        ++both;
        if (mode == 4) {
          double benefitBuy = buyQty * (b.close - bp * (1 + rate)),
                 benefitSell = sellQty * (sp * (1 - rate) - b.close);
          if (benefitBuy <= benefitSell)
            sell = false;
          else
            buy = false;
        }
      }
      if (sell) {
        q -= sellQty;
        cash += sellQty * sp * (1 - rate);
        ++sells;
        turn += sellQty * sp / std::max(oldnav, 1e-25);
      }
      if (buy) {
        q += buyQty;
        cash -= buyQty * bp * (1 + rate);
        ++buys;
        turn += buyQty * bp / std::max(oldnav, 1e-25);
      }
      if (cash < -1e-8 || q < -1e-12)
        throw std::runtime_error("Unfunded day order");
      if (buy || sell)
        ++rounds;
    }
    nav = cash + q * mark;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    double cn = .75 * base + .25 * nav;
    combinedPeak = std::max(combinedPeak, cn);
    combinedDD = std::max(combinedDD, 1 - cn / combinedPeak);
  }
};
struct InventoryStock {
  Input input;
  CashBook h[3], p[3];
  int anchor = -1, quoted = 0, age = 9999;
  double mark = 0;
};
int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  std::ifstream namesfile(string(argv[1]) + "/names.txt"),
      bars(argv[2], std::ios::binary), cl(argv[3]), hd(argv[4]);
  std::ofstream out(argv[7]);
  if (!namesfile || !bars || !cl || !hd || !out)
    return 2;
  std::vector<string> names;
  string d, s;
  while (namesfile >> s)
    names.push_back(s);
  std::getline(cl, s);
  std::getline(hd, s);
  std::vector<GridRule> rules = {{"atr1", 1, .25, false, false},
                                 {"atr_half", .5, .25, false, false},
                                 {"start_cash", 1, 0, false, false},
                                 {"ema_center", 1, .25, true, false},
                                 {"range_only", 1, .25, false, true}};
  std::vector<InventoryStock> st(names.size());
  std::vector<Bar> b(names.size());
  std::vector<array<GridBook, Gmodes>> books(names.size() * rules.size());
  Climate m;
  array<int, 5> ho{};
  int t = 0, beg = -1;
  Config holiday{"", Repair, 0, 0.}, panic{"", Repair, 10, .08, .06};
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[6]) {
    if (!(hd >> s) || s != d)
      return 3;
    for (int &v : ho)
      if (!(hd >> v))
        return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), b.size() * sizeof(Bar)))
      return 4;
    if (d >= argv[5] && beg < 0)
      beg = t;
    for (size_t j = 0; j < st.size(); ++j) {
      auto &x = st[j];
      auto &bar = b[j];
      bool ok = bar.volume > 0 && std::isfinite(bar.close);
      double prev = x.mark;
      if (ok) {
        x.mark = bar.close;
        x.age = 0;
      } else {
        ++x.age;
        if (bar.volume == -2)
          x.mark = 0;
      }
      if (beg >= 0) {
        x.quoted += ok;
        if (x.anchor < 0 && ok && x.input.count + 1 >= 100)
          x.anchor = t;
      }
      if (x.anchor >= 0) {
        for (int v = 0; v < 3; v++) {
          auto &h = x.h[v], &p = x.p[v];
          if (ho[3] == 1 && !h.units)
            h.pending = 1;
          if (ho[3] == -1 && h.units)
            h.pending = -1;
          double mark = v == 2 && x.age >= 60 ? 0. : x.mark;
          h.step(bar, prev, mark, 0, holiday, v, t == x.anchor);
          p.step(bar, prev, mark, ok ? m.wash : 0, panic, v, t == x.anchor);
        }
        for (size_t k = 0; k < rules.size(); k++)
          for (int v = 0; v < Gmodes; v++) {
            int z = v < 3 ? v : 0;
            books[j * rules.size() + k][v].step(
                t, x.anchor, bar, x.input, prev,
                z == 2 && x.age >= 60 ? 0. : x.mark, rules[k], v,
                (x.h[z].nav + x.p[z].nav) / 2);
          }
      }
      x.input.update(bar);
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,mode,ready,quoted,base,nav,mdd,mix,mix_dd,buys,sells,"
         "both,days,turn\n";
  for (size_t j = 0; j < names.size(); j++)
    for (size_t k = 0; k < rules.size(); k++)
      for (int v = 0; v < Gmodes; v++) {
        auto &x = st[j];
        auto &a = books[j * rules.size() + k][v];
        int z = v < 3 ? v : 0;
        double base = (x.h[z].nav + x.p[z].nav) / 2;
        out << names[j] << ',' << rules[k].name << ',' << v << ','
            << (x.anchor == beg) << ',' << x.quoted << ',' << base << ','
            << a.nav << ',' << a.dd << ',' << .75 * base + .25 * a.nav << ','
            << a.combinedDD << ',' << a.buys << ',' << a.sells << ',' << a.both
            << ',' << a.rounds << ',' << a.turn << '\n';
      }
  return out ? 0 : 5;
}
