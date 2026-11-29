#define main universal_study_main
#include "../universal_stock_rules/replay.cpp"
#undef main

struct Volatility {
  array<double, 60> returns{};
  int count = 0;
  double prior = 0., mark = 0., shortSum = 0., shortSq = 0., longSum = 0.,
         longSq = 0.;
  void observe(const Bar &b) {
    if (!(b.volume > 0 && std::isfinite(b.close))) {
      if (b.volume == -2)
        mark = 0;
      return;
    }
    if (prior > 0) {
      double r = b.close / prior - 1;
      if (count >= 20) {
        double old = returns[(count - 20) % 60];
        shortSum -= old;
        shortSq -= old * old;
      }
      if (count >= 60) {
        double old = returns[count % 60];
        longSum -= old;
        longSq -= old * old;
      }
      returns[count % 60] = r;
      ++count;
      shortSum += r;
      shortSq += r * r;
      longSum += r;
      longSq += r * r;
    }
    mark = prior = b.close;
  }
  double size(int days, double budget) const {
    if (count < days)
      return 0;
    double sum = days == 20 ? shortSum : longSum,
           sq = days == 20 ? shortSq : longSq;
    double risk =
        std::sqrt(10 * std::max(0., sq - sum * sum / days) / (days - 1));
    return risk > 1e-10 ? std::min(1., budget / risk) : 1.;
  }
};
enum Sizing { Full, Half, ThreeQuarters, Vol6, Vol4, Slow, Draw, Cushion };
const array<string, 8> sizing = {"full", "half", "three_quarters", "vol6",
                                 "vol4", "slow", "draw",           "cushion"};
struct Wallet {
  double cash = 100000, units = 0, cost = 0, peak = 100000, nav = 100000,
         dd = 0, totalFees = 0, weightDays = 0;
  int entry = -1, held = 0, buys = 0, sells = 0, blocked = 0, exposed = 0,
      kind = 0;
  bool forced = false;
  double allocation(Sizing s, const Volatility &v) const {
    if (s == Full)
      return 1;
    if (s == Half)
      return .5;
    if (s == ThreeQuarters)
      return .75;
    double w = v.size(s == Slow ? 60 : 20, s == Vol4 ? .04 : .06);
    if (s == Draw)
      w *= std::max(0., 1. - (1. - cash / peak) / .15);
    if (s == Cushion)
      w = std::min(w,
                   std::max(0., 8 * (1 - .85 * peak / std::max(cash, 1e-15))));
    return std::clamp(w, 0., 1.);
  }
  void sell(double px, double rate, bool lots) {
    double proceeds = px * units,
           fee = std::min(proceeds, std::max(lots ? 5. : 0., proceeds * rate));
    cash += proceeds - fee;
    totalFees += fee;
    units = 0;
    forced = false;
    ++sells;
  }
  void buy(double px, int leg, double w, double rate, bool lots, double raw,
           int minlot, int t) {
    double budget = cash * w;
    if (budget < 1e-8)
      return;
    double value = budget / (1 + rate);
    if (lots) {
      if (!(raw > 0))
        throw std::runtime_error("missing raw execution quote");
      double lot = raw * 100;
      int n = int(value / lot);
      if (n > 0 && n * lot + std::max(5., n * lot * rate) > budget + 1e-7)
        --n;
      if (n < minlot) {
        ++blocked;
        return;
      }
      value = n * lot;
    }
    double fee = std::max(lots ? 5. : 0., value * rate);
    cash -= value + fee;
    units = value / px;
    cost = px;
    kind = leg;
    entry = t;
    held = 0;
    forced = false;
    ++buys;
    totalFees += fee;
    if (cash < -1e-6)
      throw std::runtime_error("overdrawn");
  }
  void step(int t, bool ready, int action, bool panic, const Bar &b,
            double prev, double mark, double w, int mode, double raw, int lot,
            double extraFeeRate = 0.) {
    double rate = (mode == 1 ? .002 : .001) + extraFeeRate;
    bool lots = mode == 3;
    bool valid = b.volume > 0 && std::isfinite(b.close), was = units > 0;
    bool flat =
             mode >= 2 && valid && prev > 0 && std::abs(b.high - b.low) < 1e-9,
         up = flat && b.open > 1.047 * prev,
         down = flat && b.open < .953 * prev;
    if (was && b.volume == -2)
      sell(0., rate, lots);
    if (units && kind == 1 && action == -1)
      forced = true;
    if (units && valid) {
      bool isPanic = kind == 2;
      double limit = 1.06 * cost, stop = .92 * cost;
      if (forced || (isPanic && (b.open <= stop || b.open >= limit))) {
        if (down) {
          ++blocked;
          if (isPanic && b.open <= stop)
            forced = true;
        } else
          sell(b.open, rate, lots);
      } else if (isPanic && b.low <= stop) {
        if (down) {
          forced = true;
          ++blocked;
        } else
          sell(stop, rate, lots);
      } else if (isPanic && b.high >= limit && !down)
        sell(limit, rate, lots);
    }
    if (units && kind == 1 && action == -2) {
      if (valid && !down)
        sell(b.close, rate, lots);
      else {
        forced = true;
        if (down)
          ++blocked;
      }
    }
    if (!was && ready && valid && cash > 0) {
      // Reserve the account for a scheduled holiday, even when it enters at the
      // close.
      if (action == 1 || action == 2 || panic) {
        if (up)
          ++blocked;
        else {
          bool close = action == 2;
          double px = close ? b.close : b.open;
          buy(px, (action == 1 || close) ? 1 : 2, w, rate, lots,
              close ? raw * b.close / b.open : raw, lot, t);
          if (units && kind == 2 && b.low <= .92 * cost)
            forced = true;
        }
      }
    }
    if (units && valid) {
      ++held;
      if (kind == 2 && held >= 10)
        forced = true;
    }
    nav = cash + units * mark;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    exposed += units > 0;
    weightDays += nav > 0 ? units * mark / nav : 0;
  }
};
#ifndef POCKETAGENT_EVENT_WALLET_LIBRARY
int main(int argc, char **argv) {
  if (argc != 9)
    return 1;
  std::ifstream nf(string(argv[1]) + "/names.txt"),
      bars(argv[2], std::ios::binary), cl(argv[3]), hd(argv[4]),
      raw(argv[5], std::ios::binary);
  std::ofstream out(argv[8]);
  if (!nf || !bars || !cl || !hd || !raw || !out)
    return 2;
  std::vector<string> names, dates, strategies;
  string d, z;
  while (nf >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(hd, z);
  std::istringstream header(z);
  header >> z;
  while (header >> z)
    strategies.push_back(z);
  struct S {
    Volatility vol;
    int count = 0, age = 99999, anchor = -1, quoted = 0;
    bool panic = false;
  };
  int n = int(names.size()), K = int(strategies.size());
  std::vector<S> stock(n);
  std::vector<Bar> b(n);
  std::vector<double> ro(n);
  std::vector<int> actions(K);
  std::vector<Wallet> book(size_t(n) * K * 8 * 4);
  auto get = [&](int j, int k, int s, int m) -> Wallet & {
    return book[((size_t(j) * K + k) * 8 + s) * 4 + m];
  };
  int t = 0, begin = -1;
  Climate climate;
  while (cl >> d >> climate.breadth >> climate.rising >> climate.average >>
             climate.repair >> climate.attack >> climate.last >>
             climate.thrust >> climate.wash >> climate.doubleWash >>
             climate.snap >> climate.rare >> climate.longRepair &&
         d <= argv[7]) {
    if (!(hd >> z) || z != d)
      return 3;
    for (auto &a : actions)
      if (!(hd >> a))
        return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raw.read(reinterpret_cast<char *>(ro.data()), n * sizeof(double)))
      return 4;
    dates.push_back(d);
    if (d >= argv[6] && begin < 0)
      begin = t;
    for (int j = 0; j < n; ++j) {
      auto &st = stock[j];
      const auto &bar = b[j];
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      double prev = st.vol.mark, mark = valid              ? bar.close
                                        : bar.volume == -2 ? 0.
                                                           : prev;
      bool ready = st.anchor >= 0;
      st.count += valid;
      st.age = valid ? 0 : st.age + 1;
      if (begin >= 0) {
        st.quoted += valid;
        if (!ready && st.count >= 100 && valid)
          st.anchor = t;
      }
      if (st.anchor >= 0) {
        for (int k = 0; k < K; ++k)
          for (int s = 0; s < 8; ++s)
            for (int m = 0; m < 4; ++m) {
              auto &a = get(j, k, s, m);
              double w = ready && (actions[k] > 0 || st.panic) && !a.units
                             ? a.allocation(Sizing(s), st.vol)
                             : 0.;
              a.step(t, ready, actions[k], st.panic, bar, prev,
                     m >= 2 && st.age >= 60 ? 0. : mark, w, m, ro[j],
                     names[j].rfind("688", 0) == 0 ? 2 : 1);
            }
      }
      st.panic = st.anchor >= 0 && valid && climate.wash;
      st.vol.observe(bar);
    }
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,sizing,mode,ready,quoted,anchor,nav,mdd,buys,sells,"
         "blocked,weight,fees\n";
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < K; ++k)
      for (int s = 0; s < 8; ++s)
        for (int m = 0; m < 4; ++m) {
          auto &a = get(j, k, s, m);
          auto &st = stock[j];
          out << names[j] << ',' << strategies[k] << ',' << sizing[s] << ','
              << m << ',' << (st.anchor == begin) << ',' << st.quoted << ','
              << (st.anchor < 0 ? "" : dates[st.anchor]) << ','
              << a.nav / 100000 << ',' << a.dd << ',' << a.buys << ','
              << a.sells << ',' << a.blocked << ','
              << a.weightDays / std::max(1, t - begin) << ',' << a.totalFees
              << '\n';
        }
  return out ? 0 : 5;
}
#endif
