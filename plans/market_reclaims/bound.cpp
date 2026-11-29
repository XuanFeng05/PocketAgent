#define POCKETAGENT_EVENT_WALLET_LIBRARY
#include "../single_stock_overlay/budget.cpp"
#include <limits>
struct Frontier {
  array<double, 33> cash{}, stock{};
  double freeCash = 0, freeStock = -std::numeric_limits<double>::infinity(),
         mark = -std::numeric_limits<double>::infinity();
  int seen = 0, start = -1, quoted = 0;
  Frontier() { stock.fill(-std::numeric_limits<double>::infinity()); }
  void observe(const Bar &b) {
    if (b.volume == -2) {
      stock.fill(-std::numeric_limits<double>::infinity());
      freeStock = mark = -std::numeric_limits<double>::infinity();
      return;
    }
    if (!(b.volume > 0))
      return;
    const double sell = std::log(b.high * .999), buy = std::log(b.low * 1.001);
    mark = std::log(b.close);
    // Today's liquidation may use only holdings carried into this session.
    for (size_t k = 1; k < cash.size(); k++)
      cash[k] = std::max(cash[k], stock[k] + sell);
    freeCash = std::max(freeCash, freeStock + sell);
    // Grant even a high-then-low sequence on a day with two orders.
    for (size_t k = 1; k < stock.size(); k++)
      stock[k] = std::max(stock[k], cash[k - 1] - buy);
    freeStock = std::max(freeStock, freeCash - buy);
  }
};
int main(int argc, char **argv) {
  if (argc != 6)
    return 1;
  string folder = argv[1], line, d;
  std::ifstream nf(folder + "/names.txt"),
      bars(folder + "/bars.bin", std::ios::binary), days(argv[2]);
  std::ofstream out(argv[5]);
  if (!nf || !bars || !days || !out)
    return 2;
  std::vector<string> names, dates;
  while (nf >> line)
    names.push_back(line);
  std::getline(days, line);
  std::vector<Frontier> states(names.size());
  std::vector<Bar> b(names.size());
  int t = 0, start = -1;
  while (std::getline(days, line)) {
    std::istringstream header(line);
    header >> d;
    if (d > argv[4])
      break;
    if (!bars.read(reinterpret_cast<char *>(b.data()), sizeof(Bar) * b.size()))
      return 3;
    dates.push_back(d);
    if (start < 0 && d >= argv[3])
      start = t;
    for (size_t j = 0; j < names.size(); j++) {
      auto &s = states[j];
      bool valid = b[j].volume > 0;
      s.seen += valid;
      if (start >= 0) {
        s.quoted += valid;
        if (s.start < 0 && valid && s.seen >= 100)
          s.start = t;
      }
      if (s.start >= 0)
        s.observe(b[j]);
    }
    ++t;
  }
  out << std::setprecision(16) << "symbol,ready,quoted,anchor,sessions";
  for (int k = 1; k <= 32; k++)
    out << ",cap" << k;
  out << ",unlimited\n";
  for (size_t j = 0; j < names.size(); j++) {
    auto &s = states[j];
    out << names[j] << ',' << (s.start == start) << ',' << s.quoted << ','
        << (s.start >= 0 ? dates[s.start] : "") << ',' << t - start;
    for (int k = 1; k <= 32; k++)
      out << ',' << std::max(s.cash[k], s.stock[k] + s.mark);
    out << ',' << std::max(s.freeCash, s.freeStock + s.mark) << '\n';
  }
  return out ? 0 : 4;
}
