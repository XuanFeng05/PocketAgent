#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::array;
using std::string;
struct Bar {
  double open, high, low, close, volume;
};
static_assert(sizeof(Bar) == 5 * sizeof(double));
enum Rule {
  LongMA,
  DualMA,
  MACD,
  ShortMA,
  BollFade,
  KDJ,
  BollTrend,
  MACDNoStop,
  BollNoStop,
  RuleCount
};
constexpr const char *labels[]{"long_ma",    "dual_ma",      "macd",
                               "short_ma",   "boll",         "kdj",
                               "boll_trend", "macd_no_stop", "boll_no_stop"};
constexpr double stops[]{.10, 0, .05, .05, .10, .05, .10, 0, 0};
constexpr double costs[]{0, .001, .002, .001};
constexpr int scenarios = 4;
using Signals = array<int, RuleCount>;

struct Indicators {
  array<double, 60> closes{};
  array<double, 9> highs{}, lows{};
  int count = 0;
  double fast = 0, slow = 0, dea = 0, k = 50, d = 50;
  array<int, 7> prior{};
  Signals signals{};
  static int sign(double x, double scale) {
    const double tol = 1e-12 * std::max(1., scale);
    return (x > tol) - (x < -tol);
  }
  static int cross(int now, int before) {
    if (now > 0 && before <= 0)
      return 1;
    if (now < 0 && before >= 0)
      return -1;
    return 0;
  }
  void update(const Bar &b) {
    const int slot = count % 60, small = count % 9;
    closes[slot] = b.close;
    highs[small] = b.high;
    lows[small] = b.low;
    ++count;
    if (count == 1) {
      fast = slow = b.close;
    } else {
      fast += (2. / 13) * (b.close - fast);
      slow += (2. / 27) * (b.close - slow);
    }
    const double dif = fast - slow;
    dea += (2. / 10) * (dif - dea);
    const double lo =
        *std::min_element(lows.begin(), lows.begin() + std::min(count, 9));
    const double hi =
        *std::max_element(highs.begin(), highs.begin() + std::min(count, 9));
    const double rsv = hi > lo ? 100 * (b.close - lo) / (hi - lo) : 50.;
    k = (2 * k + rsv) / 3;
    d = (2 * d + k) / 3;
    if (count < 60)
      return;
    double sum = 0, ma5 = 0, ma10 = 0, ma20 = 0;
    for (int offset = 0; offset < 60; ++offset) {
      sum += closes[(slot + 60 - offset) % 60];
      if (offset == 4)
        ma5 = sum / 5;
      else if (offset == 9)
        ma10 = sum / 10;
      else if (offset == 19)
        ma20 = sum / 20;
    }
    double squares = 0;
    for (int offset = 0; offset < 20; ++offset) {
      const double delta = closes[(slot + 60 - offset) % 60] - ma20;
      squares += delta * delta;
    }
    const double width = 2 * std::sqrt(squares / 20);
    array<int, 7> now{sign(b.close - sum / 60, b.close),
                      sign(ma5 - ma20, b.close),
                      sign(dif - dea, b.close),
                      sign(b.close - ma10, b.close),
                      sign(b.close - (ma20 - width), b.close),
                      sign(b.close - (ma20 + width), b.close),
                      sign(k - d, 100.)};
    const int middle = sign(b.close - ma20, b.close);
    if (count > 60) {
      for (int z = 0; z < 4; ++z)
        signals[z] = cross(now[z], prior[z]);
      const int lower = cross(now[4], prior[4]),
                upper = cross(now[5], prior[5]);
      signals[BollFade] = upper > 0 ? -1 : (lower < 0 ? 1 : 0);
      signals[KDJ] = cross(now[6], prior[6]);
      signals[BollTrend] =
          cross(middle, prior_middle) < 0 ? -1 : (upper > 0 ? 1 : 0);
      signals[MACDNoStop] = signals[MACD];
      signals[BollNoStop] = signals[BollFade];
    }
    prior = now;
    prior_middle = middle;
  }
  int prior_middle = 0;
};

struct Account {
  double cash = 1, units = 0, entry = 0, peak = 1, mdd = 0, last_nav = 1,
         exposure_sum = 0;
  int buys = 0, sells = 0, wins = 0, blocked = 0, pending = 0;
  bool forced = false;
  double highest_close = 0.;
  void close(double px, double fee) {
    cash = units * px * (1 - fee);
    units = 0;
    forced = false;
    pending = 0;
    ++sells;
    if (px * (1 - fee) > entry * (1 + fee) * (1 + 1e-12))
      ++wins;
  }
  void execute(const Bar &b, double prior_mark, int rule, int scenario,
               bool quarantine, bool close_peak_stop = false) {
    const double fee = costs[scenario];
    if (quarantine) {
      if (units > 0)
        close(0., fee);
      pending = 0;
      return;
    }
    if (!(b.volume > 0 && std::isfinite(b.close)))
      return;
    const bool flat =
        scenario == 3 && prior_mark > 0 && std::abs(b.high - b.low) < 1e-9;
    const bool down = flat && b.open < prior_mark * .953,
               up = flat && b.open > prior_mark * 1.047;
    const bool protect = !close_peak_stop && stops[rule] > 0;
    if (units > 0) {
      const double stop = entry * (1 - stops[rule]);
      if (forced || pending < 0 || (protect && b.open <= stop)) {
        if (down) {
          ++blocked;
          if (forced || (protect && b.open <= stop))
            forced = true;
        } else
          close(b.open, fee);
      } else if (protect && b.low <= stop) {
        if (down) {
          forced = true;
          ++blocked;
        } else
          close(stop, fee);
      }
    } else if (pending > 0 && cash > 0) {
      if (up) {
        ++blocked;
        return;
      }
      units = cash / (b.open * (1 + fee));
      cash = 0;
      entry = b.open;
      highest_close = entry;
      ++buys;
      forced = protect && b.low <= entry * (1 - stops[rule]);
      pending = 0;
    }
  }
  void mark(double price) {
    last_nav = cash + units * price;
    peak = std::max(peak, last_nav);
    mdd = std::max(mdd, 1 - last_nav / peak);
    if (units > 0)
      exposure_sum += 1;
  }
  void observe_trailing_close(double close, int rule) {
    if (units > 0 && stops[rule] > 0) {
      highest_close = std::max(highest_close, close);
      if (close <= highest_close * (1 - stops[rule]))
        forced = true;
    }
  }
};
struct Stock {
  Indicators ind;
  array<array<Account, scenarios>, RuleCount> accounts{};
  int anchor = -1, age = 0;
  double anchor_price = 0, mark = 0;
  array<double, scenarios> hold_peak{1, 1, 1, 1}, hold_mdd{};
};

#ifndef POCKETAGENT_REUSE_STOCK_INDICATORS
int main(int argc, char **argv) {
  const bool close_peak_stop = argc == 7 && string(argv[6]) == "close-peak";
  if (argc != 6 && !close_peak_stop)
    return 1;
  const string folder = argv[1], start = argv[2], end = argv[3], path = argv[4],
               example = argv[5];
  std::ifstream names_in(folder + "/names.txt"),
      dates_in(folder + "/calendar.txt"),
      bars(folder + "/bars.bin", std::ios::binary);
  std::ofstream out(path + "_stocks.csv"), trace(path + "_example.csv");
  if (!names_in || !dates_in || !bars || !out || !trace)
    throw std::runtime_error("Cannot open research files");
  std::vector<string> names, dates;
  string name;
  int w, e;
  while (names_in >> name)
    names.push_back(name);
  while (dates_in >> name >> w >> e)
    dates.push_back(name);
  int begin =
          std::lower_bound(dates.begin(), dates.end(), start) - dates.begin(),
      last = -1;
  std::vector<Stock> stocks(names.size());
  std::vector<Bar> row(names.size());
  trace << std::setprecision(15)
        << "date,rule,nav,buys,sells,position,entry_price\n";
  for (int t = 0; t < int(dates.size()) && dates[t] <= end; ++t) {
    if (!bars.read(reinterpret_cast<char *>(row.data()),
                   sizeof(Bar) * row.size()))
      throw std::runtime_error("Short daily input");
    last = t;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &s = stocks[j];
      const auto &b = row[j];
      const bool trad = b.volume > 0 && std::isfinite(b.close);
      const bool invalid = b.volume == -2.;
      const double prior = s.mark;
      if (trad) {
        s.ind.update(b);
        s.mark = b.close;
        s.age = 0;
      } else {
        ++s.age;
        if (invalid)
          s.mark = 0;
      }
      if (t < begin)
        continue;
      if (s.anchor < 0) {
        if (!trad || s.ind.count < 100)
          continue;
        s.anchor = t;
        s.anchor_price = b.close;
      }
      for (int mode = 0; mode < scenarios; ++mode) {
        const double held_price = mode == 3 && s.age >= 60 ? 0. : s.mark;
        const double hold_nav =
            held_price / (s.anchor_price * (1 + costs[mode]));
        s.hold_peak[mode] = std::max(s.hold_peak[mode], hold_nav);
        s.hold_mdd[mode] =
            std::max(s.hold_mdd[mode], 1 - hold_nav / s.hold_peak[mode]);
      }
      for (int r = 0; r < RuleCount; ++r)
        for (int mode = 0; mode < scenarios; ++mode) {
          auto &a = s.accounts[r][mode];
          if (t > s.anchor)
            a.execute(b, prior, r, mode, invalid, close_peak_stop);
          if (close_peak_stop && trad)
            a.observe_trailing_close(b.close, r);
          a.mark(mode == 3 && s.age >= 60 ? 0. : s.mark);
          if (trad && s.ind.signals[r] != 0)
            a.pending = s.ind.signals[r];
          if (mode == 1 && names[j] == example)
            trace << dates[t] << ',' << labels[r] << ',' << a.last_nav << ','
                  << a.buys << ',' << a.sells << ',' << (a.units > 0) << ','
                  << a.entry << '\n';
        }
    }
  }
  out << std::setprecision(15)
      << "symbol,anchor,at_start,days,rule,mode,nav,mdd,buys,sells,wins,"
         "exposure,blocked,price_return,hold_nav,hold_mdd,end_shares,cash\n";
  for (size_t j = 0; j < names.size(); ++j) {
    const auto &s = stocks[j];
    if (s.anchor < 0)
      continue;
    const int days = last - s.anchor + 1;
    for (int r = 0; r < RuleCount; ++r)
      for (int mode = 0; mode < scenarios; ++mode) {
        const auto &a = s.accounts[r][mode];
        const double h =
            (mode == 3 && s.age >= 60 ? 0. : s.mark) / s.anchor_price;
        out << names[j] << ',' << dates[s.anchor] << ',' << (s.anchor == begin)
            << ',' << days << ',' << labels[r] << ',' << mode << ','
            << a.last_nav << ',' << a.mdd << ',' << a.buys << ',' << a.sells
            << ',' << a.wins << ',' << a.exposure_sum / days << ',' << a.blocked
            << ',' << s.mark / s.anchor_price - 1 << ','
            << h / (1 + costs[mode]) << ',' << s.hold_mdd[mode] << ','
            << a.units << ',' << a.cash << '\n';
      }
  }
  return 0;
}
#endif
