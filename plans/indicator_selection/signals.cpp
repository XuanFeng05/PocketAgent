#define POCKETAGENT_REUSE_STOCK_INDICATORS
#include "../stock_indicator_replay/replay.cpp"
#include <cstdint>

constexpr int Rules = 6;
using Six = std::array<Account, Rules>;

int main(int argc, char **argv) {
  const bool closePeak = argc == 7 && string(argv[6]) == "close-peak";
  if (argc != 6 && !closePeak)
    return 1;
  const string folder = argv[1], prefix = argv[2], last = argv[3];
  const int n = std::stoi(argv[4]);
  std::ifstream control(argv[5]);
  std::ifstream bars(folder + "/bars.bin", std::ios::binary);
  std::ofstream signals(prefix + "_signals.bin", std::ios::binary),
      cumulative(prefix + "_cum.bin", std::ios::binary),
      period(prefix + "_quarter.bin", std::ios::binary);
  if (!bars || !control || !signals || !cumulative || !period)
    return 2;
  std::vector<Bar> row(n);
  std::vector<Indicators> indicators(n);
  std::vector<Six> history(n), quarter(n);
  std::vector<double> mark(n), gross(n * Rules), net(n * Rules);
  std::vector<std::int8_t> event(n * Rules);
  string date;
  int naturalEnd;
  while (control >> date >> naturalEnd && date <= last) {
    if (!bars.read(reinterpret_cast<char *>(row.data()), n * sizeof(Bar)))
      return 3;
    const bool snapshot = naturalEnd || date == last;
    for (int j = 0; j < n; j++) {
      const auto &b = row[j];
      auto &ind = indicators[j];
      const bool valid = b.volume > 0 && std::isfinite(b.close),
                 quarantine = b.volume == -2.;
      const double prev = mark[j];
      if (valid) {
        ind.update(b);
        mark[j] = b.close;
      } else if (quarantine)
        mark[j] = 0;
      for (int r = 0; r < Rules; r++) {
        const std::int8_t sig = valid && ind.count >= 100
                                    ? static_cast<std::int8_t>(ind.signals[r])
                                    : 0;
        event[j * Rules + r] = sig;
        auto &h = history[j][r], &q = quarter[j][r];
        if (ind.count >= 100) {
          h.execute(b, prev, r, 1, quarantine, closePeak);
          q.execute(b, prev, r, 1, quarantine, closePeak);
          if (closePeak && valid) {
            h.observe_trailing_close(b.close, r);
            q.observe_trailing_close(b.close, r);
          }
          h.mark(mark[j]);
          q.mark(mark[j]);
        }
        if (snapshot) {
          gross[j * Rules + r] = h.last_nav;
          net[j * Rules + r] = q.last_nav;
          q = Account{};
        }
        if (sig) {
          h.pending = sig;
          q.pending = sig;
        }
      }
    }
    signals.write(reinterpret_cast<const char *>(event.data()), event.size());
    if (snapshot) {
      cumulative.write(reinterpret_cast<const char *>(gross.data()),
                       gross.size() * sizeof(double));
      period.write(reinterpret_cast<const char *>(net.data()),
                   net.size() * sizeof(double));
    }
  }
  return signals && cumulative && period ? 0 : 4;
}
