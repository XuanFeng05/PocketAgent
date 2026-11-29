#define ORDINARY_PULLBACK_LIBRARY
#include "pullback.cpp"

enum Gate { StrongMarket, AnyMarket, AboveAverage, BroadDecline };
struct AuctionSetup {
  string name;
  double discount;
  bool dayOrder = false, closeExit = true;
  int sellSession = 2;
  Gate gate = StrongMarket;
  bool weekday = false, improved = false;
};
const std::vector<AuctionSetup> auctionRules = {
    {"auction2_close", .02},
    {"auction2_open", .02, false, false},
    {"day2_close", .02, true},
    {"day2_open", .02, true, false},
    {"unconditional_open", 0.},
    {"auction4_close", .04},
    {"auction_any", .02, false, true, 2, AnyMarket},
    {"auction_trend", .02, false, true, 2, AboveAverage},
    {"auction_improved", .02, false, true, 2, StrongMarket, false, true},
    {"mon_wed", 0., false, true, 2, AnyMarket, true},
    {"panic_auction", .02, false, true, 2, BroadDecline},
    {"auction_third", .02, false, true, 3}};
struct AuctionVariant {
  Book alone, rotated;
  Performance quarter, rotation;
  int eligible = 0;
};
struct AuctionMarketAccount {
  Book cal, panic;
  Performance reference;
  std::vector<AuctionVariant> variants;
};
struct AuctionStock {
  array<AuctionMarketAccount, 4> modes;
  array<double, 60> history{};
  double mark = 0, sum = 0;
  int count = 0, age = 99999, anchor = -1, quoted = 0;
  bool wasValid = false, previousTrend = false, panic = false;
};
bool eligible(const AuctionSetup &rule, const Climate &previous, bool trend,
              int weekday) {
  if (rule.weekday && weekday != 0 && weekday != 2)
    return false;
  switch (rule.gate) {
  case AnyMarket:
    return true;
  case StrongMarket:
    return previous.breadth >= .5;
  case AboveAverage:
    return previous.breadth >= .5 && trend;
  case BroadDecline:
    return previous.rising <= .2 && previous.breadth < .5;
  }
  return false;
}
void auctionTrade(Book &a, const Session &s, const AuctionSetup &rule,
                  bool qualifies, bool panic) {
  if ((a.units && a.kind == 2) || (!a.units && panic)) {
    trade(a, s, panic, false, setups[0]);
    return;
  }
  bool was = a.units > 0;
  if (was && s.b.volume == -2)
    a.sell(0, s.fee);
  if (a.units && s.valid) {
    ++a.held;
    if (a.held >= rule.sellSession && !s.down)
      a.sell(rule.closeExit ? s.b.close : s.b.open, s.fee);
  }
  if (!was && !s.anchor && qualifies && s.valid && !s.up && a.cash > 0) {
    double limit = s.previous * (1 - rule.discount);
    bool marketOrder = rule.discount == 0;
    bool openFill =
        s.b.open <= limit * (rule.improved ? .995 : 1.) * (1. + 1e-12);
    bool intraday = rule.dayOrder && s.b.low < limit * (1. - 1e-10);
    if (marketOrder || openFill || intraday) {
      double px = marketOrder ? s.b.open : std::min(s.b.open, limit);
      a.buy(px, s.fee, 3, rule.sellSession, false);
      a.held = 1;
    }
  }
  a.mark(s.mark);
}
int main(int argc, char **argv) {
  if (argc != 10)
    return 1;
  const string folder = argv[1], skip = argv[8];
  bool quick = string(argv[9]) == "primary";
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(argv[2]), day(argv[3]);
  std::ofstream out(argv[6]), log(argv[7]);
  if (!nf || !bars || !cl || !day || !out || !log)
    return 2;
  std::vector<string> names, dates;
  string z, d, hd;
  while (nf >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(day, z);
  bool gated = string(argv[9]) == "gated";
  int n = int(names.size()), K = gated   ? 1
                                 : quick ? 2
                                         : int(auctionRules.size());
  std::vector<AuctionStock> states(n);
  std::vector<Bar> b(n);
  for (auto &st : states)
    for (auto &mode : st.modes)
      mode.variants.resize(K);
  struct Trace {
    int entry = -1;
    double prev = 0, day = 0;
  };
  std::vector<Trace> trace(n);
  Climate climate{}, prior{};
  int t = 0, start = -1, action, dow;
  bool priorNormal = false;
  log << std::setprecision(15)
      << "symbol,entry,exit,entry_gap,first_day,next_gap,next_day,net,closed\n";
  while (cl >> d >> climate.breadth >> climate.rising >> climate.average >>
             climate.repair >> climate.attack >> climate.last >>
             climate.thrust >> climate.wash >> climate.doubleWash >>
             climate.snap >> climate.rare >> climate.longRepair &&
         d <= argv[5]) {
    if (!(day >> hd >> action >> dow) || hd != d)
      return 3;
    int allowNew = 1;
    if (gated && !(day >> allowNew))
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), sizeof(Bar) * n))
      return 4;
    dates.push_back(d);
    bool normal = ordinary(d),
         allow = normal && priorNormal && allowNew && d.substr(0, 4) != skip;
    if (start < 0 && d >= argv[4])
      start = t;
    for (int j = 0; j < n; j++) {
      auto &st = states[j];
      const auto &bar = b[j];
      bool valid = bar.volume > 0 && std::isfinite(bar.close);
      double prev = st.mark;
      if (valid) {
        st.mark = bar.close;
        st.age = 0;
      } else {
        ++st.age;
        if (bar.volume == -2)
          st.mark = 0;
      }
      if (start >= 0) {
        st.quoted += valid;
        if (st.anchor < 0 && valid && st.count >= 99)
          st.anchor = t;
      }
      if (st.anchor >= 0) {
        for (int mode = 0; mode < 4; mode++) {
          auto &a = st.modes[mode];
          Session s(bar, prev, st.mark, st.age, mode, t == st.anchor);
          calendar(a.cal, s, action);
          trade(a.panic, s, st.panic, false, setups[0]);
          double ref = .5 * (a.cal.nav + a.panic.nav);
          a.reference.mark(ref);
          for (int k = 0; k < K; k++) {
            auto &v = a.variants[k];
            const auto &rule = auctionRules[k];
            bool q = allow && st.wasValid &&
                     eligible(rule, prior, st.previousTrend, dow);
            if (q && !s.anchor && !v.alone.units && v.alone.cash > 0)
              ++v.eligible;
            int buys = v.alone.buys, sells = v.alone.sells;
            auctionTrade(v.alone, s, rule, q, false);
            auctionTrade(v.rotated, s, rule, q, st.panic);
            v.quarter.mark(.75 * ref + .25 * v.alone.nav);
            v.rotation.mark(.5 * (a.cal.nav + v.rotated.nav));
            if (mode == 0 && k == 0) {
              auto &tr = trace[j];
              if (v.alone.buys > buys)
                tr = {t, prev, bar.close};
              if (v.alone.sells > sells) {
                log << names[j] << ',' << dates[tr.entry] << ',' << d << ','
                    << v.alone.entry / tr.prev - 1 << ','
                    << tr.day / v.alone.entry - 1 << ',';
                if (valid)
                  log << bar.open / tr.day - 1 << ','
                      << bar.close / bar.open - 1 << ',';
                else
                  log << ",,";
                log << v.alone.cash / v.alone.entryCash - 1 << ",1\n";
                tr.entry = -1;
              }
            }
          }
        }
      }
      if (valid) {
        int slot = st.count % 60;
        st.sum += bar.close - st.history[slot];
        st.history[slot] = bar.close;
        ++st.count;
        st.previousTrend = st.count >= 60 && bar.close > st.sum / 60;
      }
      st.wasValid = valid;
      st.panic = st.anchor >= 0 && valid && climate.wash;
    }
    prior = climate;
    priorNormal = normal;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,extra_buys,"
         "eligible\n";
  for (int j = 0; j < n; j++) {
    auto &st = states[j];
    for (int m = 0; m < 4; m++) {
      auto &a = st.modes[m];
      auto line = [&](const string &r, const string &account, double nav,
                      double dd, int buys, int extra, int elig) {
        out << names[j] << ',' << r << ',' << account << ',' << m << ','
            << (st.anchor == start) << ',' << st.quoted << ','
            << (st.anchor < 0 ? "" : dates[st.anchor]) << ',' << nav << ','
            << dd << ',' << buys << ',' << extra << ',' << elig << '\n';
      };
      line("base", "base", a.reference.nav, a.reference.dd,
           a.cal.buys + a.panic.buys, 0, 0);
      for (int k = 0; k < K; k++) {
        auto &v = a.variants[k];
        const auto &r = auctionRules[k].name;
        line(r, "alone", v.alone.nav, v.alone.dd, v.alone.buys, v.alone.buys,
             v.eligible);
        line(r, "quarter", v.quarter.nav, v.quarter.dd,
             a.cal.buys + a.panic.buys + v.alone.buys, v.alone.buys,
             v.eligible);
        line(r, "rotated", v.rotation.nav, v.rotation.dd,
             a.cal.buys + v.rotated.buys, v.rotated.ordinaryBuys, 0);
      }
    }
    auto &tr = trace[j];
    if (tr.entry >= 0) {
      auto &a = st.modes[0].variants[0].alone;
      log << names[j] << ',' << dates[tr.entry] << ',' << dates.back() << ','
          << a.entry / tr.prev - 1 << ',' << tr.day / a.entry - 1 << ",,,"
          << a.nav / a.entryCash - 1 << ",0\n";
    }
  }
  return out && log ? 0 : 5;
}
