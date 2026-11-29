// Account protection policies. The reference campaign is advanced even while a
// real book holds cash.
enum class Brake {
  None,
  PaperCash,
  PaperSmall,
  PaperExit,
  PaperAverage,
  PaperInverse,
  RealReset,
  RealSmall,
  PriceReset,
  PriceSmall
};
struct GuardRule {
  string name;
  Brake type = Brake::None;
  bool risk = false;
  double fixed = 1.;
};
const std::vector<GuardRule> guards = {{"full"},
                                       {"half_all", Brake::None, false, .5},
                                       {"new_risk", Brake::None, true},
                                       {"paper_cash", Brake::PaperCash},
                                       {"paper_quarter", Brake::PaperSmall},
                                       {"paper_exit", Brake::PaperExit},
                                       {"paper_ma", Brake::PaperAverage},
                                       {"paper_inverse", Brake::PaperInverse},
                                       {"real_reset", Brake::RealReset},
                                       {"real_timid", Brake::RealSmall},
                                       {"floor_reset", Brake::PriceReset},
                                       {"floor_timid", Brake::PriceSmall},
                                       {"risk_paper", Brake::PaperCash, true},
                                       {"risk_real", Brake::RealReset, true},
                                       {"risk_floor", Brake::PriceReset, true},
                                       {"risk_timid", Brake::PriceSmall, true}};
const Plan referencePlan{"full", 1., Never};
struct PaperState {
  Campaign book;
  array<double, 60> ring{};
  double sum = 0, draw = 0, priorDraw = 0;
  int count = 0;
  bool trend = false;
  void observe(const Day &d) {
    book.step(d, referencePlan);
    auto &w = book.w;
    double value = w.nav;
    double before20 = count >= 20 ? ring[(count - 20) % 60] : value;
    sum += value - ring[count % 60];
    ring[count % 60] = value;
    ++count;
    trend = count >= 60 && value > sum / 60 && value > before20;
    priorDraw = draw;
    draw = 1 - value / w.peak;
  }
};
struct Guarded {
  Campaign book;
  bool paused = false, small = false;
  double segment = 100000, trough = 0;
  int since = -1, pauses = 0, off = 0, skipped = 0, stops = 0;
  void pause(int t, double paper) {
    if (!paused) {
      paused = true;
      since = t;
      trough = paper;
      ++pauses;
    }
  }
  void step(Day d, const GuardRule &policy, const PaperState &shadow,
            double historical) {
    using B = Brake;
    B mode = policy.type;
    const bool isPaper = mode == B::PaperCash || mode == B::PaperSmall ||
                         mode == B::PaperExit || mode == B::PaperAverage ||
                         mode == B::PaperInverse;
    const bool barrier = mode == B::PriceReset || mode == B::PriceSmall;
    const bool global = mode == B::PriceSmall || mode == B::RealSmall;
    double mult = policy.fixed;
    if (paused) {
      ++off;
      mult = mode == B::PaperSmall ? .25 : 0.;
    }
    if (mode == B::PaperInverse)
      mult = paused ? 1. : 0.;
    if (small)
      mult = std::min(.25, mult);
    d.originalWeight = (d.action > 0 ? 1. : .5) * mult;
    d.extraWeight = (policy.risk ? historical : 1.) * mult;
    auto &w = book.w;
    bool had = w.units > 0;
    if (!had && mult == 0 && (d.action > 0 || d.panic || d.event))
      ++skipped;
    if (had && paused &&
        (!isPaper || mode == B::PaperExit || mode == B::PaperAverage))
      w.forced = true;
    const double seenPeak = global ? w.peak : segment;
    double fee = d.mode == 1 || d.mode == 4 ? .002 : .001;
    bool lots = d.mode >= 3;
    auto price = [&]() {
      double required = .88 * seenPeak - w.cash;
      if (required <= 0 || !w.units)
        return 0.;
      return std::max(required / (1 - fee), required + (lots ? 5. : 0.)) /
             w.units;
    };
    bool valid = d.b.volume > 0 && std::isfinite(d.b.close), hit = false,
         sold = false;
    if (had && valid && barrier && !paused && !small) {
      double line = price(), other = book.live     ? book.stop
                                     : w.kind == 2 ? w.cost * .92
                                                   : 0.;
      bool due = w.forced || d.cheap ||
                 (!book.live && w.kind == 1 && d.action == -1) ||
                 d.b.open <= other ||
                 (!book.live && w.kind == 2 && d.b.open >= 1.06 * w.cost);
      bool down = d.mode >= 2 && d.previous > 0 &&
                  std::abs(d.b.high - d.b.low) < 1e-9 &&
                  d.b.open < .953 * d.previous;
      hit = line > 0 &&
            (d.b.open <= line || (!due && line >= other && d.b.low <= line));
      if (hit && !due) {
        if (down)
          w.forced = true;
        else {
          w.sell(std::min(line, d.b.open), fee, lots);
          book.live = false;
          book.pending = false;
          sold = true;
          book.valuation(d.mark);
        }
      }
    }
    if (!sold)
      book.step(d, referencePlan);
    if (!had && valid && w.units && barrier && !paused && !small) {
      double low =
          !book.live && w.kind == 1 && d.action == 2 ? d.b.close : d.b.low;
      double line = price();
      if (line > 0 && low <= line) {
        hit = true;
        w.forced = true;
      }
    }
    segment = std::max(segment, w.nav);
    if (mode == B::None)
      return;
    if (isPaper) {
      if (paused) {
        if (mode == B::PaperAverage ? shadow.trend : shadow.draw <= .05)
          paused = false;
      } else if (shadow.draw >= .10 &&
                 (mode != B::PaperAverage || shadow.priorDraw < .10))
        pause(d.t, shadow.book.w.nav);
    } else if (paused) {
      trough = std::min(trough, shadow.book.w.nav);
      if (!w.units && d.t - since >= 10 && trough > 0 &&
          shadow.book.w.nav >= trough * 1.05) {
        paused = false;
        segment = w.nav;
        small = global && w.nav < .95 * w.peak;
      }
    } else if (small) {
      if (w.nav >= .95 * w.peak) {
        small = false;
        segment = w.peak;
      }
    } else {
      stops += hit;
      if (hit ||
          1 - w.nav / (global ? w.peak : segment) >= (barrier ? .12 : .10))
        pause(d.t, shadow.book.w.nav);
    }
  }
};
