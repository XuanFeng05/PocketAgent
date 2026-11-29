#define main selection_study_main
#include "../indicator_selection/portfolio.cpp"
#undef main

int main(int argc, char **argv) {
  if (argc != 6 && argc != 7)
    return 1;
  const int rule = argc == 7 ? std::stoi(argv[6]) : int(MACD);
  if (rule < 0 || rule >= Rules)
    return 1;
  const string source = argv[1], parent = source + "/indicator_selection",
               out = source + "/signal_ranking", start = argv[2], end = argv[3],
               prefix = out + "/" + argv[4], filename = argv[5];
  std::ifstream ns(source + "/all/names.txt"), days(parent + "/sessions.txt"),
      orders(filename);
  std::ifstream raw(parent + "/raw_open.bin", std::ios::binary),
      bars(source + "/all/bars.bin", std::ios::binary),
      signals(parent + "/full_signals.bin", std::ios::binary);
  std::ofstream curve(prefix + "_curve.csv"), log(prefix + "_fills.csv");
  if (!ns || !days || !orders || !raw || !bars || !signals || !curve || !log)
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
  std::map<string, std::map<int, std::vector<int>>> schedule;
  int t, count;
  while (orders >> t >> s >> count) {
    auto &line = schedule[s][t];
    if (!line.empty())
      return 3;
    for (int i = 0; i < count; ++i) {
      int j;
      if (!(orders >> j) || j < 0 || j >= n)
        return 3;
      line.push_back(j);
    }
  }
  Market market(names);
  std::map<string, std::vector<Book>> groups;
  for (const auto &it : schedule) {
    const string &model = it.first;
    auto add = [&](int bps, bool restricted, bool lots, bool peak,
                   Overlay overlay) {
      Policy p{rule, 2, overlay, bps, restricted, lots};
      groups[model].emplace_back(p);
      auto &b = groups[model].back();
      b.name = model + "/" + (overlay == Overlay::Weekly ? "weekly" : "plain") +
               "/" + std::to_string(bps) +
               (lots         ? "_lots"
                : restricted ? "_stress"
                             : "") +
               (peak ? "_peak" : "");
      b.closePeak = peak;
    };
    add(10, false, false, false, Overlay::Weekly);
    if (model == "baseline" || model == "ridge20" || model == "ridge100" ||
        model == "pooled20" || model == "tree" || model == "gate_ridge") {
      add(0, false, false, false, Overlay::Weekly);
      add(20, false, false, false, Overlay::Weekly);
      add(10, true, false, false, Overlay::Weekly);
      add(10, true, true, false, Overlay::Weekly);
      add(10, false, false, true, Overlay::Weekly);
      add(10, false, false, false, Overlay::Plain);
    }
  }
  int quarter, gate, week;
  string day;
  Lists candidates;
  for (t = 0; days >> day >> quarter >> gate >> week && day <= end; ++t) {
    if (!raw.read(reinterpret_cast<char *>(market.raw.data()),
                  n * sizeof(double)) ||
        !bars.read(reinterpret_cast<char *>(market.bars.data()),
                   n * sizeof(Bar)) ||
        !signals.read(reinterpret_cast<char *>(market.signals.data()),
                      n * sizeof(DaySignals)))
      return 4;
    if (day >= start) {
      for (auto &it : groups) {
        const auto &daymap = schedule.at(it.first);
        auto pos = daymap.find(t);
        auto &ids = candidates[rule][2];
        ids.clear();
        if (pos != daymap.end())
          ids = pos->second;
        for (int j : ids)
          if (market.prev[j][rule] != 1)
            return 5;
        for (auto &b : it.second)
          b.run(t, day, week, gate != 0, candidates, market, curve, log);
      }
    }
    for (int j = 0; j < n; ++j) {
      auto &b = market.bars[j];
      if (b.volume > 0) {
        market.last[j] = b.close;
        market.age[j] = 0;
        market.atr[j].update(b);
      } else {
        ++market.age[j];
        if (b.volume == -2)
          market.last[j] = 0.;
      }
    }
    market.prev.swap(market.signals);
  }
  return (curve && log) ? 0 : 6;
}
