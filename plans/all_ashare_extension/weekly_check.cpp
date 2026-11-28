#define main original_simulation_main
#include "../all_ashare/events.cpp"
#undef main

int main() {
  State state;
  // Two down weeks must be two completed weekly observations, even if several
  // trading days have passed since the first down week.
  double fast = 0., slow = 0., signal = 0., previous = 0.;
  int consecutive = 0, activeDays = 0, changes = 0;
  for (int week = 0; week < 40; ++week) {
    const double close = 100. + 10. * std::sin(week * .45);
    const bool priorState = consecutive >= 2;
    for (int weekday = 0; weekday < 5; ++weekday) {
      const int day = 5 * week + weekday;
      // A midweek reversal alone cannot alter the completed-week result.
      const double mark = weekday == 4 ? close : close + (weekday % 2 ? 7. : -7.);
      const Bar bar{mark, mark+1., mark-1., mark, 1000.};
      const auto published = state.update(bar, day, 5 * week, weekday == 4, 0);
      if (weekday == 4) {
        fast = week ? fast + 2./13 * (close-fast) : close;
        slow = week ? slow + 2./27 * (close-slow) : close;
        const double difference = fast - slow;
        signal += .2 * (difference - signal);
        const double histogram = difference - signal;
        consecutive = week && histogram <= previous ? consecutive + 1 : 0;
        previous = histogram;
      }
      if (published.twoWeakWeeks != (consecutive >= 2))
        return 1;
      activeDays += published.twoWeakWeeks;
    }
    changes += priorState != (consecutive >= 2);
  }
  return activeDays > 0 && changes >= 4 ? 0 : 2;
}
