#define POCKETAGENT_REUSE_STOCK_INDICATORS
#include "../stock_indicator_replay/replay.cpp"
#include <cstdint>
#include <map>
#include <sstream>

constexpr int Rules = 6, Selectors = 14;
using DaySignals = array<int8_t, Rules>;
using Lists = array<array<std::vector<int>, Selectors>, Rules>;
const array<string, Selectors> selectorNames = {
    "pool",     "efficiency", "low_vol",  "past_rule", "random_1",
    "random_2", "random_3",   "random_4", "random_5",  "random_6",
    "random_7", "random_8",   "random_9", "random_10"};

enum class Overlay { Plain, Risk, Gate, Weekly, Combined };
const array<string, 5> overlayNames = {"plain", "risk", "gate", "weekly",
                                       "combined"};
struct Policy {
  int rule, selector;
  Overlay overlay;
  int bps;
  bool restricted, lots;
  string key() const {
    return string(labels[rule]) + "/" + selectorNames[selector] + "/" +
           overlayNames[int(overlay)] + "/" + std::to_string(bps) +
           (lots         ? "_lots"
            : restricted ? "_stress"
                         : "");
  }
};
std::vector<Policy> policies() {
  std::vector<Policy> all;
  for (int r = 0; r < Rules; ++r)
    for (int s = 0; s < Selectors; ++s) {
      all.push_back({r, s, Overlay::Plain, 10, false, false});
      if (s <= 4)
        for (int cost : {0, 20, 10})
          all.push_back({r, s, Overlay::Plain, cost, cost == 10, false});
      if (s >= 1 && s <= 3) {
        for (auto o :
             {Overlay::Risk, Overlay::Gate, Overlay::Weekly, Overlay::Combined})
          all.push_back({r, s, o, 10, false, false});
        for (auto o : {Overlay::Plain, Overlay::Combined})
          all.push_back({r, s, o, 10, true, true});
        all.push_back({r, s, Overlay::Combined, 10, true, false});
        all.push_back({r, s, Overlay::Combined, 20, false, false});
      }
    }
  return all;
}
struct Atr {
  array<double, 14> range{};
  int count = 0;
  double sum = 0, last = 0;
  void update(const Bar &b) {
    const double tr = count ? std::max({b.high - b.low, std::abs(b.high - last),
                                        std::abs(b.low - last)})
                            : b.high - b.low;
    int k = count % 14;
    sum += tr - range[k];
    range[k] = tr;
    ++count;
    last = b.close;
  }
  double risk() const {
    return count >= 14 && last > 0 ? 2 * sum / (14 * last) : 1.;
  }
};
struct Holding {
  int j, rule, day;
  double units, entry, budget, highestClose;
  bool forced = false, signal_exit = false;
};
struct Market {
  std::vector<Bar> bars;
  std::vector<double> raw, last;
  std::vector<int> age;
  std::vector<Atr> atr;
  std::vector<DaySignals> signals, prev;
  std::vector<string> names;
  Market(const std::vector<string> &n)
      : bars(n.size()), raw(n.size()), last(n.size()), age(n.size(), 9999),
        atr(n.size()), signals(n.size()), prev(n.size()), names(n) {}
  double value(int j, bool opening, bool restricted) const {
    const auto &b = bars[j];
    if (b.volume == -2 || (restricted && b.volume <= 0 && age[j] >= 59) ||
        (restricted && !std::isfinite(b.close) && age[j] >= 59))
      return 0.;
    if (b.volume > 0 && std::isfinite(b.close))
      return opening ? b.open : b.close;
    return last[j];
  }
  bool locked(int j, bool buy) const {
    const auto &b = bars[j];
    return last[j] > 0 && std::abs(b.high - b.low) < 1e-9 &&
           (buy ? b.open > 1.047 * last[j] : b.open < .953 * last[j]);
  }
};
struct Book {
  Policy p;
  string name, selected;
  std::vector<Holding> held;
  double cash = 100000.;
  int lastWeek = -9999, year = 0;
  bool enabled = true;
  bool disableStop = false, closePeak = false;
  double fees = 0, turn = 0, openingNav = 0;
  int buys = 0, sells = 0, blocked = 0;
  explicit Book(Policy config) : p(config), name(config.key()) {}
  double fee(double notional) const {
    if (notional == 0)
      return 0;
    return std::max(p.lots ? 5. : 0., notional * p.bps / 10000.);
  }
  double equity(const Market &m, bool atOpen) const {
    double total = cash;
    for (const auto &h : held)
      total += h.units * m.value(h.j, atOpen, p.restricted);
    return total;
  }
  void sell(int k, int t, const string &date, const Market &m, double px,
            const string &reason, std::ostream &log) {
    const auto h = held[k];
    if (t <= h.day)
      throw std::runtime_error("T+1 violation");
    const double value = h.units * px, charge = std::min(value, fee(value));
    cash += value - charge;
    fees += charge;
    turn += value;
    ++sells;
    log << date << ',' << name << ',' << m.names[h.j] << ",S," << px << ','
        << h.units << ',' << charge << ',' << reason << ','
        << (value - charge - h.budget) << '\n';
    held.erase(held.begin() + k);
  }
  void run(int t, const string &date, int week, bool marketOn,
           const Lists &candidates, const Market &m, std::ostream &curve,
           std::ostream &log) {
    buys = sells = blocked = 0;
    fees = turn = 0.;
    openingNav = equity(m, true);
    array<int, 5> soldAtOpen{};
    int openSales = 0;
    // Only opening exits release cash for orders at today's opening auction.
    for (int k = int(held.size()) - 1; k >= 0; --k) {
      auto &h = held[k];
      const auto &b = m.bars[h.j];
      if (b.volume == -2) {
        soldAtOpen[openSales++] = h.j;
        sell(k, t, date, m, 0., "writeoff", log);
        continue;
      }
      if (!(b.volume > 0))
        continue;
      bool gap = !disableStop && !closePeak && stops[h.rule] > 0 &&
                 b.open <= h.entry * (1 - stops[h.rule]);
      if (h.forced || h.signal_exit || gap) {
        if (p.restricted && m.locked(h.j, false)) {
          h.forced |= gap;
          ++blocked;
          continue;
        }
        soldAtOpen[openSales++] = h.j;
        sell(k, t, date, m, b.open,
             h.forced ? "pending"
             : gap    ? "gap"
                      : "signal",
             log);
      }
    }
    const bool weekly =
        p.overlay == Overlay::Weekly || p.overlay == Overlay::Combined;
    const bool gate =
        p.overlay == Overlay::Gate || p.overlay == Overlay::Combined;
    const bool risk =
        p.overlay == Overlay::Risk || p.overlay == Overlay::Combined;
    int slots = 5 - int(held.size());
    if (weekly)
      slots = std::min(slots, week == lastWeek ? 0 : 1);
    if (enabled && (!gate || marketOn) && slots > 0) {
      for (int j : candidates[p.rule][p.selector]) {
        if (std::find(soldAtOpen.begin(), soldAtOpen.begin() + openSales, j) !=
            soldAtOpen.begin() + openSales)
          continue;
        if (std::any_of(held.begin(), held.end(),
                        [&](const auto &h) { return h.j == j; }))
          continue;
        // Attempt only the first candidates known before the session; no
        // substitution after a block.
        if (slots-- <= 0)
          break;
        const auto &b = m.bars[j];
        if (!(b.volume > 0) || (p.restricted && m.locked(j, true))) {
          ++blocked;
          continue;
        }
        double weight = .20;
        if (risk) {
          double dist = stops[p.rule] > 0 ? stops[p.rule] : m.atr[j].risk();
          if (dist > 0)
            weight = std::min(weight, .005 / dist);
        }
        const double budget = std::min(cash, openingNav * weight);
        double notional = budget / (1 + p.bps / 10000.);
        if (p.lots) {
          const double raw = m.raw[j];
          if (!(raw > 0))
            throw std::runtime_error("Missing raw price at order");
          int lots = int(std::floor(notional / (100 * raw)));
          if (lots > 0 &&
              lots * 100 * raw + fee(lots * 100 * raw) > budget + 1e-8)
            --lots;
          if (lots < (m.names[j].substr(0, 3) == "688" ? 2 : 1)) {
            ++blocked;
            continue;
          }
          notional = lots * 100 * raw;
        }
        if (notional < 1e-8)
          continue;
        const double charge = fee(notional), units = notional / b.open;
        cash -= notional + charge;
        if (cash < -1e-6)
          throw std::runtime_error("Overdrawn account");
        fees += charge;
        turn += notional;
        ++buys;
        lastWeek = week;
        held.push_back(
            {j, p.rule, t, units, b.open, notional + charge, b.open});
        log << date << ',' << name << ',' << m.names[j] << ",B," << b.open
            << ',' << units << ',' << charge << ",signal,0\n";
      }
    }
    for (int k = int(held.size()) - 1; k >= 0; --k) {
      auto &h = held[k];
      const auto &b = m.bars[h.j];
      if (!(b.volume > 0))
        continue;
      const double stop = h.entry * (1 - stops[h.rule]);
      if (closePeak && stops[h.rule] > 0) {
        h.highestClose = std::max(h.highestClose, b.close);
        if (b.close <= h.highestClose * (1 - stops[h.rule]))
          h.forced = true;
      }
      if (!disableStop && !closePeak && stops[h.rule] > 0 && b.low <= stop) {
        if (h.day == t || (p.restricted && m.locked(h.j, false)))
          h.forced = true;
        else {
          sell(k, t, date, m, stop, "intraday", log);
          continue;
        }
      }
      if (m.signals[h.j][h.rule] < 0)
        h.signal_exit = true;
    }
    if (held.size() > 5)
      throw std::runtime_error("Position limit");
    const double nav = equity(m, false);
    curve << date << ',' << name << ',' << nav << ',' << cash << ','
          << held.size() << ',' << buys << ',' << sells << ','
          << turn / openingNav << ',' << fees << ',' << blocked << '\n';
  }
};

int main(int argc, char **argv) {
  const bool robustness = argc == 7 && string(argv[5]) == "--priority";
  const bool exitCheck = argc == 6 && string(argv[5]) == "--exit-check";
  const bool exitControl = argc == 6 && string(argv[5]) == "--exit-control";
  const bool closePeak =
      (argc == 6 || argc == 7) && string(argv[5]) == "--close-peak";
  const bool metaRun = argc == 6 && !exitCheck && !exitControl && !closePeak;
  if (argc != 5 && argc != 6 && !robustness && !closePeak)
    return 1;
  const string source = argv[1], out = source + "/indicator_selection",
               start = argv[2], end = argv[3], prefix = out + "/" + argv[4];
  std::ifstream ns(source + "/all/names.txt"), days(out + "/sessions.txt"),
      lists(argc == 7 ? argv[6] : out + "/lists.txt");
  std::ifstream raw(out + "/raw_open.bin", std::ios::binary),
      bars(source + "/all/bars.bin", std::ios::binary),
      signals(out + "/full_signals.bin", std::ios::binary);
  std::ofstream curve(prefix + "_curve.csv"), log(prefix + "_fills.csv");
  if (!ns || !days || !lists || !raw || !bars || !signals || !curve || !log)
    return 2;
  curve << std::setprecision(15)
        << "date,policy,nav,cash,positions,buys,sells,turnover,fees,blocked\n";
  log << std::setprecision(15)
      << "date,policy,symbol,side,price,units,fee,reason,pnl\n";
  std::vector<string> names;
  string s;
  while (ns >> s)
    names.push_back(s);
  const int n = int(names.size());
  std::map<int, Lists> grades;
  int t, r, k, count;
  while (lists >> t >> r >> k >> count) {
    auto &order = grades[t][r][k];
    order.resize(count);
    for (int &j : order) {
      if (!(lists >> j) || j < 0 || j >= n)
        return 3;
    }
  }
  auto configs = policies();
  std::map<string, Policy> lookup;
  if (robustness) {
    configs.clear();
    for (int rule : {int(LongMA), int(DualMA), int(MACD)})
      for (auto o : {Overlay::Plain, Overlay::Weekly}) {
        for (int c : {0, 10, 20})
          configs.push_back({rule, 2, o, c, false, false});
        configs.push_back({rule, 2, o, 10, true, false});
        configs.push_back({rule, 2, o, 10, true, true});
      }
  }
  if (exitCheck || exitControl) {
    configs.clear();
    for (int rule = 0; rule < Rules; ++rule)
      for (int selector : {2, 4})
        for (auto o : {Overlay::Plain, Overlay::Weekly})
          configs.push_back({rule, selector, o, 10, false, false});
  }
  std::vector<Book> books;
  std::map<std::pair<string, int>, string> decisions;
  for (auto p : configs) {
    lookup.emplace(p.key(), p);
    if (!metaRun) {
      books.emplace_back(p);
      books.back().disableStop = exitCheck;
      books.back().closePeak = closePeak;
    }
  }
  if (metaRun) {
    std::ifstream meta(argv[5]);
    string kind, key;
    int yr;
    while (meta >> kind >> yr >> key)
      decisions[{kind, yr}] = key;
    for (string kind : {"strict", "highest"}) {
      books.emplace_back(configs.front());
      books.back().name = kind;
    }
  }
  int q, gate, week;
  string date;
  Market market(names);
  for (t = 0; days >> date >> q >> gate >> week && date <= end; ++t) {
    if (!bars.read(reinterpret_cast<char *>(market.bars.data()),
                   n * sizeof(Bar)) ||
        !raw.read(reinterpret_cast<char *>(market.raw.data()),
                  n * sizeof(double)) ||
        !signals.read(reinterpret_cast<char *>(market.signals.data()),
                      n * sizeof(DaySignals)))
      return 4;
    if (date >= start) {
      if (!grades.count(q))
        throw std::runtime_error("No formation at study start");
      Lists active;
      const auto &order = grades.at(q);
      for (int rule = 0; rule < Rules; ++rule)
        for (int i = 0; i < Selectors; ++i)
          for (int j : order[rule][i])
            if (market.prev[j][rule] > 0)
              active[rule][i].push_back(j);
      for (auto &book : books) {
        int year = std::stoi(date.substr(0, 4));
        if (metaRun && book.year != year) {
          string choice = decisions.at({book.name, year});
          if (choice != book.selected) {
            for (auto &h : book.held)
              h.forced = true;
            book.enabled = choice != "cash";
            if (book.enabled)
              book.p = lookup.at(choice);
          }
          book.selected = choice;
          book.year = year;
        }
        book.run(t, date, week, gate != 0, active, market, curve, log);
      }
    }
    for (int j = 0; j < n; ++j) {
      const Bar &b = market.bars[j];
      if (b.volume > 0) {
        market.last[j] = b.close;
        market.age[j] = 0;
        market.atr[j].update(b);
      } else {
        ++market.age[j];
        if (b.volume == -2)
          market.last[j] = 0;
      }
    }
    market.prev.swap(market.signals);
  }
  return curve && log ? 0 : 5;
}
