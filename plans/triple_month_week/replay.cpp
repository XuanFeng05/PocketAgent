#define POCKETAGENT_REUSE_EVENT_BOOK
#include "../all_ashare/events.cpp"
#include "month_week.hpp"
#include <numeric>

enum class Period { Daily, DailyAgeMatched, Monthly };
struct Experiment {
  Period period;
  Book book;
};

int main(int argc, char **argv) {
  if (argc != 7) return 1;
  const string input = argv[1], context = argv[2], startDate = argv[3], endDate = argv[4],
               order = argv[5], output = argv[6];
  ifstream symbols(input + "/names.txt"), dates(input + "/calendar.txt"),
           months(context + "/month_end.txt"), seed(context + "/seed.bin", ios::binary),
           raw(input + "/bars.bin", ios::binary);
  if (!symbols || !dates || !months || !seed || !raw) return 2;
  vector<string> original, days;
  vector<int> weekStart, weekEnd, monthEnd;
  string text;
  int ws, we, me;
  while (symbols >> text) original.push_back(text);
  while (dates >> text >> ws >> we) {
    if (!(months >> me)) return 3;
    days.push_back(text); weekStart.push_back(ws); weekEnd.push_back(we); monthEnd.push_back(me);
  }
  const int n = static_cast<int>(original.size());
  if (!n || days.empty()) return 4;
  vector<int> rank(n);
  iota(rank.begin(), rank.end(), 0);
  if (order == "reverse") reverse(rank.begin(), rank.end());
  else if (order != "original") {
    ifstream sequence(context + "/order_" + order + ".txt");
    vector<bool> taken(n);
    for (int &j : rank) {
      if (!(sequence >> j) || j < 0 || j >= n || taken[j]) return 5;
      taken[j] = true;
    }
  }
  vector<string> names;
  for (int j : rank) names.push_back(original[j]);
  vector<MonthWeek> monthly(n);
  vector<double> closes(n);
  for (int m = 0; m < 132; ++m) {
    if (!seed.read(reinterpret_cast<char*>(closes.data()), n*sizeof(double))) return 6;
    for (int j = 0; j < n; ++j) monthly[j].month.publish(closes[rank[j]]);
  }
  if (seed.peek() != EOF) return 7;
  ofstream curves(output+"_curves.csv"), fills(output+"_fills.csv"), coverage(output+"_coverage.csv");
  if (!curves || !fills || !coverage) return 8;
  curves << setprecision(14) << "date,strategy,account,stress,bps,nav,cash,exposure,fills,closed,wins,turnover,stale60_weight\n";
  fills << "date,strategy,stress,symbol,side,price,units,net_return\n";
  coverage << "date,ready_months,armed_at_prior_close,first_breaks,unique_candidates_to_date,unique_breaks_to_date\n";
  vector<Experiment> experiments;
  for (auto mode : {Period::Daily, Period::DailyAgeMatched, Period::Monthly}) {
    for (auto cfg : configs(true)) {
      const string prefix = mode == Period::Daily ? "daily_" : mode == Period::Monthly ? "month_" : "aged_";
      cfg.name = prefix + cfg.name.substr(7);
      for (bool stress : {false,true})
        experiments.push_back({mode,Book(cfg,true,stress,n,&fills,&names)});
    }
  }
  const int begin = int(lower_bound(days.begin(),days.end(),startDate)-days.begin());
  if (begin == int(days.size())) return 9;
  vector<State> daily(n);
  vector<Feature> dprev(n), dnow(n), aprev(n), mprev(n), mnow(n);
  vector<Bar> incoming(n), bars(n);
  vector<double> last(n,0.);
  vector<int> ages(n,99999);
  vector<char> inception(n,false), eligibleEver(n,false), breakEver(n,false);
  int uniqueEligible=0, uniqueBreak=0;
  for (int i=0; i<int(days.size()) && days[i]<=endDate; ++i) {
    if (!raw.read(reinterpret_cast<char*>(incoming.data()),n*sizeof(Bar))) return 10;
    int ready=0, armed=0, crosses=0;
    for (int j=0; j<n; ++j) {
      auto &bar=bars[j];
      bar=incoming[rank[j]];
      ready += monthly[j].month.count>=100;
      if (i>=begin && mprev[j].weeks>=100) {
        ++armed;
        if (!eligibleEver[j]) {eligibleEver[j]=true; ++uniqueEligible;}
        if (bar.v>0 && bar.h>mprev[j].h) {
          ++crosses;
          if (!breakEver[j]) {breakEver[j]=true; ++uniqueBreak;}
        }
      }
      dnow[j]=daily[j].update(bar,i,weekStart[i],weekEnd[i],begin);
      mnow[j]=monthly[j].update(bar,i==weekStart[i],weekEnd[i],monthEnd[i]);
      ages[j]=dnow[j].present ? 0 : ages[j]+1;
    }
    if (i>=begin) {
      coverage<<days[i]<<','<<ready<<','<<armed<<','<<crosses<<','<<uniqueEligible<<','<<uniqueBreak<<'\n';
      for (auto &trial:experiments) {
        const auto &prior = trial.period==Period::Monthly ? mprev : trial.period==Period::Daily ? dprev : aprev;
        const auto &current = trial.period==Period::Monthly ? mnow : dnow;
        trial.book.run(i,begin,days[i],bars,prior,current,last,ages,inception,curves);
      }
    }
    for (int j=0;j<n;++j) {
      if (dnow[j].present) last[j]=bars[j].c;
      else if (bars[j].v==-2.) last[j]=0.;
      aprev[j]=dnow[j];
      if (monthly[j].month.count<100) aprev[j].weeks=0;
    }
    swap(dprev,dnow); swap(mprev,mnow);
  }
  return 0;
}
