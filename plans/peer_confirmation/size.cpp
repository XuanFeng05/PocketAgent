#define POCKETAGENT_EVENT_WALLET_LIBRARY
#include "../single_stock_overlay/budget.cpp"
#include <cstdint>

const std::vector<string> sizingLabels = {
    "half",          "three_quarters", "full",          "slow",
    "trend",         "contrary",       "holiday_trend", "holiday_contra",
    "no_peer_trend", "no_peer_contra", "random_trend",  "random_contra",
    "guard_trend",   "guard_contra",   "peer_only",     "peer_opposite",
    "sixty",         "sixty_five",     "seventy",       "random_peer_only",
    "event_mean",    "holiday_full",   "panic_full"};
double peerWeight(uint8_t vote) {
  return (vote & 64) && (vote & 8) ? ((vote & 4) ? 1. : .5) : .75;
}
double fraction(int k, uint8_t vote, bool holiday, const Volatility &vol,
                double sum, int count) {
  if (k == 0)
    return .5;
  if (k == 1)
    return .75;
  if (k == 2)
    return 1.;
  if (k == 3)
    return vol.size(60, .06);
  bool own = vote & 1, market = vote & 2, peer = vote & 4, valid = vote & 8,
       rand = vote & 16, validRand = vote & 32, validOwn = vote & 64;
  if (k >= 16 && k <= 18)
    return .60 + (k - 16) * .05;
  if (k == 19)
    return validOwn && validRand ? (rand ? 1. : .5) : .75;
  if (k == 20) {
    int others = count - static_cast<int>(validOwn);
    return others > 0 ? (sum - (validOwn ? peerWeight(vote) : 0.)) / others
                      : .75;
  }
  if (k == 21 || k == 22)
    return holiday == (k == 21) ? 1. : .5;
  int h = int(own) + int(market);
  bool reverse = k == 5 ||
                 ((k == 6 || k == 8 || k == 10 || k == 12) && !holiday) ||
                 ((k == 7 || k == 9 || k == 11 || k == 13) && holiday);
  double w = .75;
  if (k == 8 || k == 9) {
    if (validOwn)
      w = .25 + .375 * (reverse ? 2 - h : h);
  } else if (k >= 14) {
    if (valid && validOwn)
      w = (peer != (k == 15)) ? 1. : .5;
  } else {
    bool useRandom = k == 10 || k == 11;
    if (validOwn && (useRandom ? validRand : valid)) {
      int score = h + (useRandom ? rand : peer);
      w = .25 * (1 + (reverse ? 3 - score : score));
    }
  }
  if (k == 12 || k == 13)
    w = std::min(w, vol.size(60, .06));
  return w;
}
int main(int argc, char **argv) {
  if (argc != 10 && argc != 11)
    return 1;
  const bool quick = argc == 11 && string(argv[10]) == "primary";
  std::vector<int> selected;
  for (int k = 0; k < int(sizingLabels.size()); k++)
    if (!quick || k == 1 || k == 17 || k == 21 || k == 22)
      selected.push_back(k);
  const int modes = quick ? 1 : 4;
  const string folder = argv[1], neutralYear = argv[9];
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), cl(argv[2]), cal(argv[3]),
      raws(argv[4], std::ios::binary), votes(argv[5], std::ios::binary);
  std::ofstream out(argv[8]);
  if (!nf || !bars || !cl || !cal || !raws || !votes || !out)
    return 2;
  string word, date, other;
  std::vector<string> names, dates;
  while (nf >> word)
    names.push_back(word);
  std::getline(cl, word);
  std::getline(cal, word);
  int n = int(names.size()), K = int(sizingLabels.size());
  struct StockSize {
    Volatility vol;
    int anchor = -1, age = 99999, quoted = 0, count = 0;
    bool panic = false;
  };
  std::vector<StockSize> st(n);
  std::vector<Bar> b(n);
  std::vector<double> raw(n);
  std::vector<uint8_t> v(n);
  std::vector<array<Wallet, 4>> books(size_t(n) * K);
  Climate m;
  int t = 0, start = -1, action;
  while (cl >> date >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         date <= argv[7]) {
    if (!(cal >> other >> action) || other != date)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), sizeof(Bar) * n) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), sizeof(double) * n) ||
        !votes.read(reinterpret_cast<char *>(v.data()), n))
      return 4;
    dates.push_back(date);
    if (start < 0 && date >= argv[6])
      start = t;
    bool neutral = date.substr(0, 4) == neutralYear;
    bool y2024 = date.substr(0, 4) == "2024";
    bool spring = date.substr(5, 2) <= "03";
    bool national = date.substr(5, 2) >= "09" && date.substr(5, 2) <= "10";
    bool noNew = y2024 && neutralYear == "omit_entries";
    if (action > 0 &&
        (noNew || (y2024 && ((spring && (neutralYear == "omit_cny" ||
                                         neutralYear == "omit_both")) ||
                             (national && (neutralYear == "omit_nat" ||
                                           neutralYear == "omit_both"))))))
      action = 0;
    double weightSum = 0;
    int weightCount = 0;
    for (auto vote : v)
      if (vote & 64) {
        weightSum += peerWeight(vote);
        ++weightCount;
      }
    for (int j = 0; j < n; j++) {
      auto &s = st[j];
      auto &bar = b[j];
      bool ok = bar.volume > 0 && std::isfinite(bar.close);
      double prev = s.vol.mark;
      double mark = ok ? bar.close : bar.volume == -2 ? 0. : prev;
      bool ready = s.anchor >= 0;
      s.count += ok;
      s.age = ok ? 0 : s.age + 1;
      if (start >= 0) {
        s.quoted += ok;
        if (!ready && s.count >= 100 && ok)
          s.anchor = t;
      }
      if (s.anchor >= 0) {
        bool panic = s.panic && !noNew;
        for (int k : selected) {
          double w = 0;
          if (ready && (action > 0 || panic))
            w = neutral && k >= 4 && !(k >= 16 && k <= 18)
                    ? .75
                    : fraction(k, v[j], action > 0, s.vol, weightSum,
                               weightCount);
          for (int mode = 0; mode < modes; mode++) {
            auto &a = books[size_t(j) * K + k][mode];
            a.step(t, ready, action, panic, bar, prev,
                   mode >= 2 && s.age >= 60 ? 0 : mark, w, mode, raw[j],
                   names[j].rfind("688", 0) == 0 ? 2 : 1);
          }
        }
      }
      s.panic = s.anchor >= 0 && ok && m.wash;
      s.vol.observe(bar);
    }
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,mode,ready,quoted,anchor,nav,mdd,buys,sells,weight,"
         "fees\n";
  for (int j = 0; j < n; j++)
    for (int k : selected)
      for (int mode = 0; mode < modes; mode++) {
        auto &s = st[j];
        auto &a = books[size_t(j) * K + k][mode];
        out << names[j] << ',' << sizingLabels[k] << ',' << mode << ','
            << (s.anchor == start) << ',' << s.quoted << ','
            << (s.anchor < 0 ? "" : dates[s.anchor]) << ',' << a.nav / 100000
            << ',' << a.dd << ',' << a.buys << ',' << a.sells << ','
            << a.weightDays / std::max(1, t - start) << ',' << a.totalFees
            << '\n';
      }
  return out ? 0 : 5;
}
