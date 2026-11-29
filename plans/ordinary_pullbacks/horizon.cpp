#define ORDINARY_PULLBACK_LIBRARY
#include "pullback.cpp"

struct LongBook : Book {
  double highest = 0;
};
struct LongVariant {
  LongBook own, shared;
  Performance quarter, combined;
};
struct Ledger {
  Book calendarLeg, panicLeg;
  Performance base;
  array<LongVariant, 12> styles;
};
struct TapeStock {
  array<Ledger, 3> modes;
  array<double, 20> lows{};
  double mark = 0;
  int age = 99999, count = 0, first = -1, quoted = 0;
  bool panic = false;
};
const array<string, 6> saleNames = {"short",   "days20",  "days60",
                                    "days120", "channel", "trailing"};
void runTrade(LongBook &a, const Session &s, bool event, bool panic, int source,
              int exit, double channel) {
  // The opening-auction control sells at the second tradable close.
  if (source == 1 && exit == 0 && a.units && a.kind == 3) {
    if (s.b.volume == -2)
      a.sell(0, s.fee);
    else if (s.valid && !s.down)
      a.sell(s.b.close, s.fee);
    a.mark(s.mark);
    return;
  }
  static const array<Setup, 6> holds = {
      Setup{"short", Turn, 5},     Setup{"20", Turn, 20},
      Setup{"60", Turn, 60},       Setup{"120", Turn, 120},
      Setup{"channel", Turn, 120}, Setup{"trail", Turn, 120}};
  int priorBuys = a.buys;
  trade(a, s, panic, event, holds[exit]);
  if (!a.units || a.kind != 3 || !s.valid)
    return;
  if (a.buys > priorBuys)
    a.highest = a.entry;
  a.highest = std::max(a.highest, s.b.close);
  if (exit == 4 && s.b.close < channel)
    a.force = true;
  if (exit == 5 &&
      (s.b.close <= .92 * a.entry ||
       (a.highest >= 1.10 * a.entry && s.b.close <= .90 * a.highest)))
    a.force = true;
}
int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  const string f = argv[1];
  std::ifstream namesFile(f + "/names.txt"),
      bars(f + "/bars.bin", std::ios::binary), mkt(argv[2]), cal(argv[3]),
      tape(argv[4], std::ios::binary);
  std::ofstream out(argv[7]);
  if (!namesFile || !bars || !mkt || !cal || !tape || !out)
    return 2;
  string s, d, h;
  std::vector<string> names, dates;
  while (namesFile >> s)
    names.push_back(s);
  std::getline(mkt, s);
  std::getline(cal, s);
  int n = int(names.size()), t = 0, begin = -1, action;
  Climate market;
  std::vector<TapeStock> stocks(n);
  std::vector<Bar> b(n);
  std::vector<unsigned char> events(n);
  while (mkt >> d >> market.breadth >> market.rising >> market.average >>
             market.repair >> market.attack >> market.last >> market.thrust >>
             market.wash >> market.doubleWash >> market.snap >> market.rare >>
             market.longRepair &&
         d <= argv[6]) {
    if (!(cal >> h >> action) || h != d)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !tape.read(reinterpret_cast<char *>(events.data()), n))
      return 4;
    dates.push_back(d);
    if (begin < 0 && d >= argv[5])
      begin = t;
    for (int j = 0; j < n; j++) {
      auto &st = stocks[j];
      const auto &bar = b[j];
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      double prev = st.mark, low = 0.;
      if (valid) {
        if (st.count >= 20)
          low = *std::min_element(st.lows.begin(), st.lows.end());
        st.lows[st.count % 20] = bar.low;
        ++st.count;
        st.mark = bar.close;
        st.age = 0;
      } else {
        ++st.age;
        if (bar.volume == -2)
          st.mark = 0;
      }
      if (begin >= 0) {
        st.quoted += valid;
        if (st.first < 0 && valid && st.count >= 100)
          st.first = t;
      }
      if (st.first >= 0) {
        for (int mode = 0; mode < 3; mode++) {
          auto &a = st.modes[mode];
          Session today(bar, prev, st.mark, st.age, mode, t == st.first);
          calendar(a.calendarLeg, today, action);
          trade(a.panicLeg, today, st.panic, false, setups[0]);
          const double baseline = .5 * (a.calendarLeg.nav + a.panicLeg.nav);
          a.base.mark(baseline);
          for (int k = 0; k < 12; k++) {
            int source = k / 6, exit = k % 6;
            bool buy = (events[j] & (1 << source)) != 0;
            auto &v = a.styles[k];
            runTrade(v.own, today, buy, false, source, exit, low);
            runTrade(v.shared, today, buy, st.panic, source, exit, low);
            v.quarter.mark(.75 * baseline + .25 * v.own.nav);
            v.combined.mark(.5 * (a.calendarLeg.nav + v.shared.nav));
          }
        }
      }
      st.panic = st.first >= 0 && valid && market.wash;
    }
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,extra_"
         "buys\n";
  for (int j = 0; j < n; j++)
    for (int mode = 0; mode < 3; mode++) {
      auto &st = stocks[j];
      auto &a = st.modes[mode];
      auto emit = [&](const string &rule, const string &account, double nav,
                      double dd, int buys, int extra) {
        out << names[j] << ',' << rule << ',' << account << ',' << mode << ','
            << (st.first == begin) << ',' << st.quoted << ','
            << (st.first < 0 ? "" : dates[st.first]) << ',' << nav << ',' << dd
            << ',' << buys << ',' << extra << '\n';
      };
      emit("base", "base", a.base.nav, a.base.dd,
           a.calendarLeg.buys + a.panicLeg.buys, 0);
      for (int k = 0; k < 12; k++) {
        const auto &v = a.styles[k];
        string name = (k / 6 ? "auction_" : "pull_") + saleNames[k % 6];
        emit(name, "alone", v.own.nav, v.own.dd, v.own.buys,
             v.own.ordinaryBuys);
        emit(name, "quarter", v.quarter.nav, v.quarter.dd,
             a.calendarLeg.buys + a.panicLeg.buys + v.own.buys,
             v.own.ordinaryBuys);
        emit(name, "rotated", v.combined.nav, v.combined.dd,
             a.calendarLeg.buys + v.shared.buys, v.shared.ordinaryBuys);
      }
    }
  return out ? 0 : 5;
}
