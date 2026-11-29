#define main universal_technical_main
#include "replay.cpp"
#undef main

struct Policy {
  string name;
  bool holiday, panic;
  double keepHoliday, keepPanic;
};
struct Runner {
  double cash = 1., qty = 0., entry = 0., highClose = 0., nav = 1., peak = 1.,
         dd = 0.;
  bool part = false, queued = false, priorWash = false, festival = false;
  int nBuy = 0, nSell = 0, age = 0, exposed = 0, blocked = 0, wins = 0;
  double initialCost = 0;
  void sell(double px, double fraction, double fee) {
    double shares = qty * fraction;
    cash += shares * px * (1 - fee);
    if (fraction == 1) {
      qty = 0;
      wins += cash > initialCost * (1 + 1e-12);
      part = false;
      queued = false;
    } else {
      qty -= shares;
      part = true;
    }
    ++nSell;
  }
  void day(const Bar &b, double prev, double marked, bool valid, bool ready,
           int ho, bool wash, const Policy &p, int mode) {
    bool had = qty > 0;
    double fee = fees[mode];
    bool flat = mode == 2 && prev > 0 && std::abs(b.high - b.low) < 1e-9;
    bool down = flat && b.open < prev * .953,
         up = flat && b.open > prev * 1.047;
    if (had && b.volume == -2)
      sell(0., 1., fee);
    if (qty > 0 && festival && !part && ho == -1 && !valid)
      queued = true;
    if (qty > 0 && valid) {
      double stop = part ? entry : festival ? 0 : entry * .92;
      bool time = festival && !part && ho == -1;
      bool due = queued || b.open <= stop;
      if (due || time) {
        if (down) {
          queued = true;
          ++blocked;
        } else if (!due && p.keepHoliday > 0 && prev * .999 > entry * 1.001 &&
                   b.open > entry)
          sell(b.open, 1 - p.keepHoliday, fee);
        else
          sell(b.open, 1, fee);
      } else if (!festival && !part && b.open >= entry * 1.06) {
        if (!down)
          sell(b.open, 1 - p.keepPanic, fee);
      } else if (stop > 0 && b.low <= stop) {
        if (down) {
          queued = true;
          ++blocked;
        } else
          sell(stop, 1, fee);
      } else if (!festival && !part && b.high >= entry * 1.06) {
        if (!down)
          sell(entry * 1.06, 1 - p.keepPanic, fee);
      }
    } else if (!had && ready && valid && cash > 0 &&
               ((p.holiday && ho == 1) || (p.panic && priorWash))) {
      if (up)
        ++blocked;
      else {
        entry = highClose = b.open;
        initialCost = cash;
        qty = cash / (entry * (1 + fee));
        cash = 0.;
        festival = p.holiday && ho == 1;
        age = 0;
        part = false;
        queued = !festival && b.low <= entry * .92;
        ++nBuy;
      }
    }
    if (valid && qty > 0) {
      ++age;
      highClose = std::max(highClose, b.close);
      if ((part && (age >= 40 || b.close <= highClose * .92)) ||
          (!part && !festival && age >= 10))
        queued = true;
    }
    priorWash = valid && wash;
    nav = cash + qty * marked;
    peak = std::max(peak, nav);
    dd = std::max(dd, 1 - nav / peak);
    exposed += qty > 0;
  }
};
int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  std::ifstream nf(string(argv[1]) + "/names.txt"),
      wire(argv[2], std::ios::binary), market(argv[3]), holiday(argv[4]);
  std::ofstream out(argv[7]);
  if (!nf || !wire || !market || !holiday || !out)
    return 2;
  std::vector<string> names, ds;
  string d, s, line;
  while (nf >> s)
    names.push_back(s);
  std::getline(market, line);
  std::getline(holiday, line);
  std::vector<Policy> ps = {{"post10", true, false, 0, 0},
                            {"post_runner", true, false, .5, 0},
                            {"wash_target", false, true, 0, 0},
                            {"wash_runner", false, true, 0, .5},
                            {"wash_runner_third", false, true, 0, 1. / 3},
                            {"wallet", true, true, 0, 0},
                            {"wallet_post_runner", true, true, .5, 0},
                            {"wallet_wash_runner", true, true, 0, .5},
                            {"wallet_two_runners", true, true, .5, .5}};
  const array<std::pair<int, int>, 5> mixes = {
      {{0, 2}, {1, 2}, {0, 3}, {1, 3}, {1, 4}}};
  const array<string, 5> labels = {"pair_post10", "pair_post_runner",
                                   "pair_wash_runner", "pair_two_runners",
                                   "pair_third_runner"};
  struct Stat {
    int count = 0, anchor = -1, quoted = 0, age = 0;
    double mark = 0;
    array<array<double, Modes>, 5> peak{}, dd{};
    array<array<int, Modes>, 5> exposed{};
    Stat() {
      for (auto &x : peak)
        x.fill(1.);
    }
  };
  std::vector<Stat> states(names.size());
  std::vector<array<Runner, Modes>> books(names.size() * ps.size());
  std::vector<Bar> bars(names.size());
  int t = 0, begin = -1;
  Climate m;
  array<int, 5> ho{};
  while (market >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[6]) {
    if (!(holiday >> s) || s != d)
      return 3;
    for (int &v : ho)
      if (!(holiday >> v))
        return 3;
    if (!wire.read(reinterpret_cast<char *>(bars.data()),
                   bars.size() * sizeof(Bar)))
      return 4;
    ds.push_back(d);
    if (d >= argv[5] && begin < 0)
      begin = t;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &st = states[j];
      const auto &b = bars[j];
      double prev = st.mark;
      bool valid = b.volume > 0 && std::isfinite(b.close);
      if (valid) {
        ++st.count;
        st.mark = b.close;
        st.age = 0;
      } else {
        ++st.age;
        if (b.volume == -2)
          st.mark = 0;
      }
      if (begin < 0)
        continue;
      if (valid)
        ++st.quoted;
      if (st.anchor < 0) {
        if (!valid || st.count < 100)
          continue;
        st.anchor = t;
      }
      auto *bk = &books[j * ps.size()];
      for (size_t k = 0; k < ps.size(); ++k)
        for (int mode = 0; mode < Modes; ++mode)
          bk[k][mode].day(b, prev, mode == 2 && st.age >= 60 ? 0. : st.mark,
                          valid, t > st.anchor, ho[3], m.wash, ps[k], mode);
      for (int k = 0; k < 5; ++k) {
        auto [a, b2] = mixes[k];
        for (int z = 0; z < Modes; ++z) {
          auto &l = bk[a][z];
          auto &r = bk[b2][z];
          double nav = (l.nav + r.nav) / 2;
          st.peak[k][z] = std::max(st.peak[k][z], nav);
          st.dd[k][z] = std::max(st.dd[k][z], 1 - nav / st.peak[k][z]);
          st.exposed[k][z] += (l.qty > 0 || r.qty > 0);
        }
      }
    }
    ++t;
  }
  out << std::setprecision(14)
      << "symbol,rule,mode,quoted,start_ready,anchor,nav,mdd,buys,sells,wins,"
         "exposed,blocked\n";
  for (size_t j = 0; j < names.size(); ++j) {
    auto &st = states[j];
    auto *bk = &books[j * ps.size()];
    for (size_t k = 0; k < ps.size() + 5; ++k)
      for (int z = 0; z < Modes; ++z) {
        bool combo = k >= ps.size();
        int id = combo ? int(k - ps.size()) : 0;
        auto [a, b] = combo ? mixes[id] : std::pair<int, int>{int(k), int(k)};
        auto &l = bk[a][z];
        auto &r = bk[b][z];
        out << names[j] << ',' << (combo ? labels[id] : ps[k].name) << ',' << z
            << ',' << st.quoted << ',' << (st.anchor == begin) << ','
            << (st.anchor < 0 ? "" : ds[st.anchor]) << ','
            << (l.nav + r.nav) / 2 << ',' << (combo ? st.dd[id][z] : l.dd)
            << ',' << l.nBuy + combo * r.nBuy << ','
            << l.nSell + combo * r.nSell << ',' << l.wins + combo * r.wins
            << ',' << (combo ? st.exposed[id][z] : l.exposed) << ','
            << l.blocked + combo * r.blocked << '\n';
      }
  }
  return out ? 0 : 5;
}
