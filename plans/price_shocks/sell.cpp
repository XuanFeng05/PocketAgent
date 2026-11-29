#define POCKETAGENT_STAGED_LIBRARY
#include "../staged_recovery/staged.cpp"
#include <cstdint>

struct ExitChoice {
  string name;
  int bit;
  int pct;
  double share;
};
const std::vector<ExitChoice> choices = {
    {"base", -1, 0, 0},           {"volume_full", 0, 0, 1},
    {"volume_half", 0, 0, .5},    {"failed_full", 3, 0, 1},
    {"failed_half", 3, 0, .5},    {"breakout_full", 4, 0, 1},
    {"breakout_half", 4, 0, .5},  {"limit7_full", -1, 107, 1},
    {"limit7_half", -1, 107, .5}, {"limit10_full", -1, 110, 1},
    {"limit10_half", -1, 110, .5}};
struct SellBook {
  Wallet w;
  bool used = false, waiting = false;
  int exits = 0;
  void sell(double amount, double px, double fee, bool lots) {
    if (amount <= 0)
      return;
    double gross = amount * px,
           charge = std::min(gross, std::max(lots ? 5. : 0., fee * gross));
    w.cash += gross - charge;
    w.totalFees += charge;
    ++w.sells;
    w.units = amount >= w.units ? 0. : w.units - amount;
  }
  void step(const Day &d, const ExitChoice &r, uint32_t signals, bool normal,
            int prevCents, bool bought, bool sold, double original,
            double planned, bool openExit, bool adverse, bool quarantine) {
    bool lots = d.mode >= 3, ok = d.b.volume > 0;
    double fee = d.mode == 1 || d.mode == 4 ? .002 : .001;
    bool down = d.mode >= 2 && ok && d.previous > 0 &&
                std::abs(d.b.high - d.b.low) < 1e-9 &&
                d.b.open < .953 * d.previous;
    if (w.units && sold && (quarantine || openExit))
      sell(w.units, original, fee, lots);
    if (w.units && !used && normal && r.bit >= 0 && (signals & (1u << r.bit)))
      waiting = true;
    if (w.units && !used && ok && (normal || waiting) && !down) {
      double alternative = -1.;
      if (waiting)
        alternative = d.b.open;
      if (r.pct) {
        int level = (prevCents * r.pct + 99) / 100;
        double limit = level / 100. * d.b.open / d.raw;
        if (std::lround(d.raw * 100) >= level)
          alternative = d.b.open;
        else if (d.b.high > limit * (1 + 1e-10) &&
                 !(sold && (adverse || (!openExit && original >= w.cost &&
                                        original < limit && d.action != -2))))
          alternative = limit;
      }
      if (alternative >= 0 && r.share > 0) {
        double amount = w.units * r.share;
        if (lots && r.share < 1) {
          double held = w.units * d.b.open / d.raw;
          int count = int(std::floor(held * r.share / 100. + 1e-10));
          amount = count < d.lot || held - count * 100 < 100 * d.lot - 1e-6
                       ? w.units
                       : count * 100 * d.raw / d.b.open;
        }
        sell(amount, alternative, fee, lots);
        used = true;
        waiting = false;
        ++exits;
      }
    }
    if (w.units && sold)
      sell(w.units, original, fee, lots);
    if (bought) {
      if (w.units)
        throw std::runtime_error("overlapping baseline entry");
      w.buy(original, 1, planned, fee, lots, d.raw * original / d.b.open, d.lot,
            d.t);
      used = false;
      waiting = false;
    }
    w.nav = w.cash + w.units * d.mark;
    w.peak = std::max(w.peak, w.nav);
    w.dd = std::max(w.dd, 1 - w.nav / w.peak);
    w.weightDays += w.nav > 0 ? w.units * d.mark / w.nav : 0.;
  }
};
int main(int argc, char **argv) {
  if (argc != 10)
    return 1;
  string f = argv[1], d, z, other, omit = argv[9];
  std::ifstream nf(f + "/names.txt"), bars(f + "/bars.bin", std::ios::binary),
      cl(argv[2]), cal(argv[3]), raws(argv[4], std::ios::binary),
      bits(argv[5], std::ios::binary);
  std::ofstream out(argv[8]);
  if (!nf || !bars || !cl || !cal || !raws || !bits || !out)
    return 2;
  std::vector<string> names, dates;
  while (nf >> z)
    names.push_back(z);
  std::getline(cl, z);
  std::getline(cal, z);
  int n = int(names.size()), K = int(choices.size()), start = -1, t = 0, action;
  std::vector<StageStock> states(n);
  std::vector<Campaign> shadow(n * 5);
  std::vector<SellBook> books(size_t(n) * K * 5);
  std::vector<Bar> b(n);
  std::vector<double> raw(n);
  std::vector<uint32_t> signals(n), pending(n);
  array<double, 20> levels{};
  double index = 1, prev = 1, two = 1, sum = 0, recoveryWeight = 1;
  Climate m;
  uint64_t beat = 0, priorBeat = 0;
  while (cl >> d >> m.breadth >> m.rising >> m.average >> m.repair >>
             m.attack >> m.last >> m.thrust >> m.wash >> m.doubleWash >>
             m.snap >> m.rare >> m.longRepair &&
         d <= argv[7]) {
    if (!(cal >> other >> action >> beat >> index >> recoveryWeight) ||
        other != d)
      return 3;
    if (!bars.read(reinterpret_cast<char *>(b.data()), n * sizeof(Bar)) ||
        !raws.read(reinterpret_cast<char *>(raw.data()), n * sizeof(double)) ||
        !bits.read(reinterpret_cast<char *>(signals.data()),
                   n * sizeof(uint32_t)))
      return 4;
    dates.push_back(d);
    if (start < 0 && d >= argv[6])
      start = t;
    sum += index - levels[t % 20];
    levels[t % 20] = index;
    string md = d.substr(5);
    bool normal = !(md >= "01-15" && md <= "03-15") &&
                  !(md >= "09-20" && md <= "10-20") && d.substr(0, 4) != omit;
    if (omit == "holidays" && d.substr(0, 4) == "2024" && action > 0)
      action = 0;
    for (int j = 0; j < n; j++) {
      auto &st = states[j];
      auto &bar = b[j];
      bool ok = bar.volume > 0, ready = st.first >= 0;
      double prior = st.last;
      st.age = ok ? 0 : st.age + 1;
      if (ok) {
        st.last = bar.close;
        ++st.count;
      } else if (bar.volume == -2)
        st.last = 0.;
      if (start >= 0) {
        st.quoted += ok;
        if (!ready && ok && st.count >= 100)
          st.first = t;
      }
      if (st.first >= 0)
        for (int mode = 0; mode < 5; mode++) {
          Day day{bar,
                  prior,
                  mode >= 2 && st.age >= 60 ? 0. : st.last,
                  raw[j],
                  index,
                  prev,
                  std::min(two, prev),
                  sum / std::min(t + 1, 20),
                  t,
                  mode,
                  names[j].rfind("688", 0) == 0 ? 2 : 1,
                  action,
                  ready,
                  st.panic,
                  ready && st.priorValid && bool(priorBeat & 1),
                  st.cents > 0 && st.cents <= 100,
                  st.low > 0};
          day.extraWeight = recoveryWeight;
          auto &a = shadow[j * 5 + mode];
          auto &w = a.w;
          int buys = w.buys, sells = w.sells;
          double held = w.units, oldCash = w.cash,
                 fee = mode == 1 || mode == 4 ? .002 : .001;
          bool stop = a.live || w.kind == 2;
          double floor = a.live ? a.stop : .92 * w.cost;
          bool openExit = w.forced || day.cheap ||
                          (!a.live && w.kind == 1 && action == -1) ||
                          (stop && bar.open <= floor) ||
                          (!a.live && w.kind == 2 && bar.open >= 1.06 * w.cost);
          bool adverse = stop && bar.low <= floor;
          a.step(day, referencePlan);
          bool bought = w.buys > buys, sold = w.sells > sells;
          double px = 0., planned = 0.;
          if (bought) {
            px = w.cost;
            planned = a.live ? recoveryWeight : w.kind == 2 ? .5 : 1.;
          }
          if (sold) {
            double proceeds = w.cash - oldCash;
            px = proceeds <= 1e-9 ? 0.
                                  : std::max(proceeds / (1 - fee),
                                             proceeds + (mode >= 3 ? 5. : 0.)) /
                                        held;
          }
          for (int k = 0; k < K; k++)
            books[(size_t(j) * K + k) * 5 + mode].step(
                day, choices[k], pending[j], normal && st.priorValid, st.cents,
                bought, sold, px, planned, openExit, adverse, bar.volume == -2);
        }
      if (ok) {
        st.cents = int(std::lround(100 * raw[j] * bar.close / bar.open));
        int slot = (st.count - 1) % 20, low = st.cents <= 100;
        st.low += low - st.recent[slot];
        st.recent[slot] = low;
      }
      st.priorValid = ok;
      st.panic = st.first >= 0 && ok && m.wash;
      pending[j] = signals[j];
    }
    two = prev;
    prev = index;
    priorBeat = beat;
    ++t;
  }
  out << std::setprecision(15)
      << "symbol,rule,account,mode,ready,quoted,anchor,nav,mdd,buys,sells,"
         "orders,marketable,added,missed,weight\n";
  for (int j = 0; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int mode = 0; mode < 5; mode++) {
        auto &st = states[j];
        auto &a = books[(size_t(j) * K + k) * 5 + mode];
        auto &w = a.w;
        out << names[j] << ',' << choices[k].name << ','
            << (k ? "exit" : "base") << ',' << mode << ','
            << (st.first == start) << ',' << st.quoted << ','
            << (st.first < 0 ? "" : dates[st.first]) << ','
            << std::max(0., w.nav / 1e5) << ',' << w.dd << ',' << w.buys << ','
            << w.sells << ",0,0," << a.exits << ",0,"
            << w.weightDays / std::max(1, t - start) << '\n';
      }
  return out ? 0 : 5;
}
