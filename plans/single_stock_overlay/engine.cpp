#define main previous_stock_rule_main
#include "../universal_stock_rules/replay.cpp"
#undef main
#include <numeric>
enum Extra { None, Constant, Trend, TrendBroad, Range };
enum Filter { All, Resilient, Weak, Upper, Absorption };
struct Spec {
  string name;
  Extra extra = None;
  Filter filter = All;
  double missed = 0, cap = 0;
  bool standalone = false, split = false;
};
std::vector<Spec> specs() {
  std::vector<Spec> out{{"baseline"}};
  for (auto [name, filter] :
       std::vector<std::pair<string, Filter>>{{"resilient", Resilient},
                                              {"weak", Weak},
                                              {"upper", Upper},
                                              {"absorption", Absorption}}) {
    out.push_back({name, None, filter});
    out.push_back({name + "_half", None, filter, .5});
  }
  for (auto [name, e] :
       std::vector<std::pair<string, Extra>>{{"mix", Constant},
                                             {"break", Trend},
                                             {"broad_break", TrendBroad},
                                             {"range", Range}}) {
    out.push_back({name + "_alone", e, All, 0, 1, true});
    out.push_back({name + "_split", e, All, 0, 1, false, true});
    for (double cap : {.25, .5})
      out.push_back(
          {name + (cap == .25 ? "_idle25" : "_idle50"), e, All, 0, cap});
  }
  out.push_back({"cash_split", None, All, 0, 0, false, true});
  return out;
}
struct Signal {
  array<double, 64> c{}, h{}, l{}, v{}, change{}, tr{};
  int count = 0;
  double last = 0;
  bool trend = false, broad = false, resilient = true, upper = true,
       absorb = true;
  double zone = 0;
  int ix(int back) const { return (count - back + 64) % 64; }
  void observe(const Bar &b, const Climate &m) {
    if (!(b.volume > 0 && std::isfinite(b.close)))
      return;
    double r = count ? b.close / last - 1 : 0.,
           width = count ? std::max({b.high - b.low, std::abs(b.high - last),
                                     std::abs(b.low - last)})
                         : b.high - b.low;
    if (count >= 61) {
      double hi55 = 0., lo20 = INFINITY, hi60 = 0., lo60 = INFINITY, path = 0.,
             atr = 0., sum = 0., squares = 0.;
      array<double, 20> vols{};
      for (int z = 1; z <= 60; z++) {
        int k = ix(z);
        hi60 = std::max(hi60, h[k]);
        lo60 = std::min(lo60, l[k]);
        if (z <= 55)
          hi55 = std::max(hi55, h[k]);
        path += std::abs(c[k] - c[ix(z + 1)]);
        if (z <= 20) {
          lo20 = std::min(lo20, l[k]);
          atr += tr[k];
          sum += change[k];
          squares += change[k] * change[k];
          vols[z - 1] = v[k];
        }
      }
      if (b.close < lo20) {
        trend = false;
        broad = false;
      }
      if (b.close > hi55) {
        trend = true;
        if (m.breadth >= .5)
          broad = true;
      }
      double efficiency = path > 0 ? std::abs(last - c[ix(61)]) / path : 1.;
      zone = 0.;
      if (efficiency <= .25 && atr / (20 * last) >= .02 && hi60 > lo60 &&
          b.close >= lo60) {
        double loc = (b.close - lo60) / (hi60 - lo60);
        zone = loc < .25 ? .75 : loc < .5 ? .50 : loc < .75 ? .25 : 0.;
      }
      double sd = std::sqrt(std::max(0., (squares - sum * sum / 20) / 19));
      resilient = r - m.average >= -sd;
      upper = b.high > b.low && b.close >= (b.high + b.low) / 2;
      if (m.wash) {
        std::sort(vols.begin(), vols.end());
        absorb = upper && b.volume > (vols[9] + vols[10]) / 2;
      }
    }
    int k = count % 64;
    c[k] = b.close;
    h[k] = b.high;
    l[k] = b.low;
    v[k] = b.volume;
    change[k] = r;
    tr[k] = width;
    last = b.close;
    ++count;
  }
  double weight(Extra e) const {
    return e == Constant     ? .5
           : e == Trend      ? trend
           : e == TrendBroad ? broad
           : e == Range      ? zone
                             : 0.;
  }
  bool accept(Filter f) const {
    return f == All || (f == Resilient && resilient) ||
           (f == Weak && !resilient) || (f == Upper && upper) ||
           (f == Absorption && absorb);
  }
};
struct Overlay {
  double q = 0, last = -1;
  int trades = 0;
  void adjust(double &cash, double weight, bool refresh, const Bar &b,
              double prev, int mode) {
    if (b.volume == -2) {
      q = 0;
      last = -1;
      return;
    }
    if (!(b.volume > 0) || (!refresh && weight == last))
      return;
    double v = q * b.open, nav = cash + v,
           want = nav * weight / (1 + fees[mode]), delta = want - v;
    bool flat = mode == 2 && prev > 0 && std::abs(b.high - b.low) < 1e-9;
    if (flat && ((delta > 0 && b.open > prev * 1.047) ||
                 (delta < 0 && b.open < prev * .953)))
      return;
    last = weight;
    if (std::abs(delta) < 1e-12)
      return;
    if (delta > 0)
      delta = std::min(delta, cash / (1 + fees[mode]));
    q += delta / b.open;
    cash -= delta + std::abs(delta) * fees[mode];
    ++trades;
    if (q < 1e-14)
      q = 0.;
    if (cash < -1e-8 || q < 0)
      throw std::runtime_error("negative balance");
  }
};
struct Account2 {
  CashBook legs[2];
  Overlay overlays[2], solo;
  double soloCash = 1., nextWeight = 1, peak = 1, dd = 0, nav = 1,
         exposureSum = 0;
  int exposed = 0;
  void step(const Spec &sp, int t, int anchor, const Bar &b, double prev,
            double marked, int ho, bool wash, double signalWeight, double size,
            bool month, int mode) {
    bool good = b.volume > 0 && std::isfinite(b.close);
    bool priority = (legs[0].units > 0 || legs[1].units > 0 || ho == 1 ||
                     legs[1].pending > 0);
    if (sp.split || sp.standalone) {
      if (t > anchor)
        solo.adjust(soloCash, size, month, b, prev, mode);
    }
    if (!sp.standalone) {
      if (ho == 1 && !legs[0].units)
        legs[0].pending = 1;
      if (ho == -1 && legs[0].units)
        legs[0].pending = -1;
      for (int k = 0; k < 2; k++) {
        if (sp.extra != None && !sp.split && t > anchor)
          overlays[k].adjust(legs[k].cash, priority ? 0. : sp.cap * size, month,
                             b, prev, mode);
        Config cfg{"",           Repair,       k ? 10 : 0,
                   k ? .08 : 0., k ? .06 : 0., k ? nextWeight : 1.};
        legs[k].step(b, prev, marked,
                     k && good && wash && signalWeight > 0 ? 1 : 0, cfg, mode,
                     t == anchor);
      }
      nextWeight = signalWeight;
    }
    double principal = .5 * (legs[0].nav + legs[1].nav +
                             (overlays[0].q + overlays[1].q) * marked);
    double invested =
        .5 * (legs[0].units + legs[1].units + overlays[0].q + overlays[1].q) *
        marked;
    double soloNav = soloCash + solo.q * marked;
    nav = sp.standalone ? soloNav
          : sp.split    ? .75 * principal + .25 * soloNav
                        : principal;
    double stock = sp.standalone ? solo.q * marked
                   : sp.split    ? .75 * invested + .25 * solo.q * marked
                                 : invested;
    if (nav < -1e-7 || stock > nav + 1e-7)
      throw std::runtime_error("invalid equity");
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    exposed += stock > 0;
    exposureSum += nav > 0 ? stock / nav : 0.;
  }
};
int main(int argc, char **argv) {
  const bool div = argc == 9;
  if (argc != 8 && !div)
    return 1;
  std::ifstream nf(string(argv[1]) + "/names.txt"),
      raw(argv[2], std::ios::binary), cl(argv[3]), hd(argv[4]);
  std::ofstream out(argv[7]);
  if (!nf || !raw || !cl || !hd || !out)
    return 2;
  std::vector<string> names, dates;
  string d, z;
  while (nf >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(hd, z);
  auto policies = specs();
  if (div) {
    policies = {Spec{"baseline"}};
    for (string group : {"pre", "month", "post", "placebo", "shift"}) {
      policies.push_back({group + "_alone", Constant, All, 0, 1, true});
      policies.push_back({group + "_split", Constant, All, 0, 1, false, true});
      policies.push_back({group + "_idle25", Constant, All, 0, .25});
      policies.push_back({group + "_idle50", Constant, All, 0, .50});
    }
  }
  const auto P = policies.size();
  std::ifstream df;
  if (div) {
    df.open(argv[8], std::ios::binary);
    if (!df)
      return 6;
  }
  std::vector<unsigned char> windows(names.size()), lastWindows(names.size()),
      admitted(names.size());
  struct State {
    Signal signal;
    int quoted = 0, anchor = -1, age = 9999;
    double mark = 0;
  };
  std::vector<State> state(names.size());
  std::vector<Bar> bars(names.size());
  std::vector<array<Account2, Modes>> books(names.size() * P);
  Climate m;
  array<int, 5> hol{};
  int begin = -1, t = 0;
  string previous;
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[6]) {
    if (!(hd >> z) || z != d)
      return 3;
    for (int &v : hol)
      if (!(hd >> v))
        return 3;
    if (!raw.read(reinterpret_cast<char *>(bars.data()),
                  sizeof(Bar) * names.size()))
      return 4;
    if (div && !df.read(reinterpret_cast<char *>(windows.data()), names.size()))
      return 6;
    dates.push_back(d);
    bool month = previous.substr(0, 7) != d.substr(0, 7);
    previous = d;
    if (d >= argv[5] && begin < 0)
      begin = t;
    for (size_t j = 0; j < names.size(); j++) {
      auto &s = state[j];
      const auto &b = bars[j];
      double prev = s.mark;
      const bool good = b.volume > 0 && std::isfinite(b.close);
      array<double, 5> before{};
      if (div) {
        admitted[j] &= windows[j];
        if (good && begin >= 0 && s.anchor >= 0)
          admitted[j] |= windows[j] & ~lastWindows[j];
        lastWindows[j] = windows[j];
      }
      for (int k = 0; k < 5; k++)
        before[k] = s.signal.weight(Extra(k));
      s.signal.observe(b, m);
      if (good) {
        s.mark = b.close;
        s.age = 0;
      } else {
        ++s.age;
        if (b.volume == -2)
          s.mark = 0;
      }
      if (begin < 0)
        continue;
      s.quoted += good;
      if (s.anchor < 0) {
        if (!good || s.signal.count < 100)
          continue;
        s.anchor = t;
      }
      for (size_t k = 0; k < P; k++) {
        const auto &p = policies[k];
        double next = s.signal.accept(p.filter) ? 1. : p.missed;
        const double desired =
            div ? (k ? double((admitted[j] >> ((k - 1) / 4)) & 1) : 0.)
                : before[p.extra];
        for (int mode = 0; mode < Modes; mode++)
          books[j * P + k][mode].step(
              p, t, s.anchor, b, prev, mode == 2 && s.age >= 60 ? 0. : s.mark,
              hol[3], m.wash, next, desired, div ? false : month, mode);
      }
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,mode,anchor,quoted,ready,nav,mdd,exposed,avg_weight,"
         "orders\n";
  for (size_t j = 0; j < names.size(); j++) {
    auto &s = state[j];
    for (size_t k = 0; k < P; k++)
      for (int m = 0; m < Modes; m++) {
        auto &a = books[j * P + k][m];
        out << names[j] << ',' << policies[k].name << ',' << m << ','
            << (s.anchor < 0 ? "" : dates[s.anchor]) << ',' << s.quoted << ','
            << (s.anchor == begin) << ',' << a.nav << ',' << a.dd << ','
            << a.exposed << ',' << a.exposureSum / std::max(t - begin, 1) << ','
            << a.solo.trades + a.overlays[0].trades + a.overlays[1].trades +
                   a.legs[0].buys + a.legs[1].buys + a.legs[0].sells +
                   a.legs[1].sells
            << '\n';
      }
  }
  return out ? 0 : 5;
}
