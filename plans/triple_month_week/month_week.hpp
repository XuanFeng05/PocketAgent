#pragma once
// Included after the common event engine's Bar and Feature declarations.
struct MonthTrend {
  int count = 0;
  double fast = 0., slow = 0., signal = 0., hist = 0.;
  bool valid = false, up = false, twoWeak = false;
  void publish(double close) {
    const bool precedingMonthValid = valid;
    valid = std::isfinite(close);
    if (!valid) {
      twoWeak = false;
      return;
    }
    const bool previousUp = up;
    ++count;
    fast = count == 1 ? close : fast + (2. / 13) * (close - fast);
    slow = count == 1 ? close : slow + (2. / 27) * (close - slow);
    const double difference = fast - slow;
    signal += .2 * (difference - signal);
    const double newHist = difference - signal;
    up = count > 1 && newHist > hist;
    twoWeak = count >= 3 && precedingMonthValid && !previousUp && !up;
    hist = newHist;
  }
};

struct MonthWeek {
  MonthTrend month;
  double monthClose = NAN, high = 0., low = 0., volume = 0., close = NAN;
  double lastWeekClose = NAN, lastWeekLow = NAN, force = 0.;
  double line = 0., stop = 0.;
  bool armed = false;

  Feature update(const Bar &b, bool weekStart, bool weekEnd, bool monthEnd) {
    Feature f;
    f.present = std::isfinite(b.c);
    f.trad = f.present && b.v > 0.;
    f.c = b.c;
    if (weekStart) {
      high = low = volume = 0.;
      close = NAN;
    }
    if (f.trad) {
      if (armed && b.h > line)
        armed = false; // A missed first break cannot be chased on a later day.
      high = volume ? std::max(high, b.h) : b.h;
      low = volume ? std::min(low, b.l) : b.l;
      volume += b.v;
      close = monthClose = b.c;
    } else {
      armed = false;
    }
    if (monthEnd) {
      month.publish(monthClose);
      monthClose = NAN;
      if (!month.valid || !month.up)
        armed = false;
    }
    if (weekEnd) {
      const bool consecutive = volume > 0 && std::isfinite(lastWeekClose);
      force = consecutive ? (force / 3. + 2. / 3. * (close - lastWeekClose) * volume) : 0.;
      armed = consecutive && f.trad && month.valid && month.count >= 100 && month.up && force < 0;
      line = high;
      stop = consecutive ? std::min(low, lastWeekLow) : 0.;
      lastWeekClose = close;
      lastWeekLow = volume ? low : NAN;
    }
    // The matcher consumes the PREVIOUS close's Feature. The ordinary weekly
    // MACD slots now carry the published monthly direction and its confirmation.
    f.wk[0] = month.valid && month.up;
    f.twoWeakWeeks = month.twoWeak;
    f.weeks = armed ? month.count : 0;
    f.h = line;
    f.l = f.priorLow = stop;
    f.fi[1] = force;
    return f;
  }
};
