// Host test for the output speed follower (rex/audio/output_speed.h): the production-rate estimator,
// the speed follower, the 2 ms gap fade, the stats bins, and the test-only simulator
// (output_speed_sim.h). Built and run by run_output_speed_test.bat.
//
// CHECK counts toward the summary line. CHECK_PIN is a CHECK for the simulator pins that also prints the
// pin's values: "PIN <name>: <values>" when it holds, "FAIL <file>:<line>: <name>: <values>" when not.
// (Task 1 wrapped these pins in an uncounted CHECK_TUNED; Task 3 Step 5 set kSpeedFollowDefaults from the
// full-speed measurement and a simulator sweep, ledger A24, and made them count.)

#include <rex/audio/output_speed.h>

#include "output_speed_sim.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;
#define CHECK(cond)                                               \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::fflush(stdout);                                        \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define CHECK_PIN(cond, name, ...)                                              \
  do {                                                                          \
    ++g_checks;                                                                 \
    char values_[512];                                                          \
    std::snprintf(values_, sizeof(values_), __VA_ARGS__);                       \
    if (cond) {                                                                 \
      std::printf("PIN %s: %s\n", name, values_);                               \
    } else {                                                                    \
      std::printf("FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, name, values_);  \
      ++g_failures;                                                             \
    }                                                                           \
    std::fflush(stdout);                                                        \
  } while (0)

using namespace rex::audio;

static bool Near(double a, double b, double tol) {
  return std::fabs(a - b) <= tol;
}

// The audio lockstep's grant for game frame u: 800 samples a frame in 256-sample chunks, as
// 3,3,3,3,3,3,3,4 over 8 frames (np_det_middleware.cpp:143-147).
static uint32_t Grant(uint64_t u) {
  return uint32_t((u + 1) * 800 / 256 - u * 800 / 256);
}

// ---------------------------------------------------------------------------------------------------
// ProductionRate

// Rate rule (R-I, Amendment 2): over the last `window` intervals (a multiple of 8), every grant's chunks
// over the intervals' sum with the single longest interval replaced by the median of the window's
// intervals (window even: the mean of the two middle values), over 187.5. Expected values below are
// hand-derived and were re-computed by ou_runs/asf/t1/r1_values.py.

static void TestGrantPattern() {
  const uint32_t want[8] = {3, 3, 3, 3, 3, 3, 3, 4};
  bool ok = true;
  for (uint64_t u = 0; u < 16; ++u) ok = ok && Grant(u) == want[u % 8];
  CHECK(ok);
}

// Fewer than window + 1 grants: 1.0. The grants run at 50 fps so a computed rate could not be 1.0.
static void TestRateWarmup() {
  ProductionRate r(8);
  CHECK(r.Rate() == 1.0f);
  bool all_one = true;
  for (uint64_t u = 0; u < 8; ++u) {
    r.OnGrant(Grant(u), double(u) / 50.0);
    all_one = all_one && r.Rate() == 1.0f;
  }
  CHECK(all_one);  // 8 grants = 7 intervals: still 1.0
  r.OnGrant(Grant(8), 8.0 / 50.0);
  CHECK(r.Rate() < 0.9f);  // the 9th grant fills the window: about 0.8, not 1.0
}

// Steady 60 and 50 fps from every start phase: any 8 consecutive grants sum to 25 chunks, and the
// longest of equal intervals is replaced by an equal median, so the rate is exactly 1.0 and 5/6.
static void TestRateSteady() {
  for (int fps : {60, 50}) {
    const double want = fps == 60 ? 1.0 : 50.0 / 60.0;
    bool all = true;
    double worst = -1.0;  // the largest |Rate - want| over the 8 phases
    for (uint64_t u0 = 0; u0 < 8; ++u0) {
      ProductionRate r(8);
      for (uint64_t u = u0; u < u0 + 24; ++u) r.OnGrant(Grant(u), double(u) / double(fps));
      all = all && Near(r.Rate(), want, 1e-6);
      worst = std::max(worst, std::fabs(double(r.Rate()) - want));
    }
    CHECK(all);  // NOT 0.96 / 1.0057 (one grant's chunks left out: the Amendment 1 rule)
    std::printf("INFO rate %d fps window 8, largest |rate - %.6f| over 8 phases: %.2e\n", fps, want, worst);
  }
  // The product window (32) reads the same.
  ProductionRate r32(32);
  for (uint64_t u = 3; u < 3 + 40; ++u) r32.OnGrant(Grant(u), double(u) / 60.0);
  CHECK(Near(r32.Rate(), 1.0, 1e-6));
}

// Hand-derived cases where the replacement shows.
static void TestRateHandDerived() {
  {
    // 9 grants at u/60, grant 7 is 4 ms late: interval 7 = 1/60 + 0.004 (the longest), interval 8 =
    // 1/60 - 0.004. The median is 1/60, so the time is 8/60 - 0.004 and all 25 chunks count: 1.0309.
    // NOT 1.0 (longest kept), NOT 21/(7/60-0.004)/187.5 = 0.994 (Amendment 1: left out with its grant).
    ProductionRate r(8);
    for (uint64_t u = 0; u < 9; ++u) r.OnGrant(Grant(u), double(u) / 60.0 + (u == 7 ? 0.004 : 0.0));
    CHECK(Near(r.Rate(), 25.0 / (8.0 / 60.0 - 0.004) / 187.5, 1e-5));
  }
  {
    // Distinct intervals 10, 11, 15, 16, 18, 21, 22 and 100 ms (chunks 25): the 100 ms one is replaced by
    // the median (16 + 18) / 2 = 17 ms: 25 / 0.130 / 187.5 = 1.02564. NOT 1.03359 (lower median 16 ms,
    // = the median of the other seven), NOT 1.01781 (upper median 18 ms), NOT 0.62598 (longest kept).
    const double d[8] = {0.010, 0.011, 0.015, 0.016, 0.018, 0.021, 0.022, 0.100};
    ProductionRate r(8);
    double t = 0.0;
    r.OnGrant(Grant(0), t);
    for (uint64_t u = 1; u <= 8; ++u) {
      t += d[u - 1];
      r.OnGrant(Grant(u), t);
    }
    CHECK(Near(r.Rate(), 25.0 / 0.130 / 187.5, 1e-5));
  }
  {
    // The chunks counted are those of the grants that END the window's intervals (Task 1 review M4). 9
    // grants at u/60, the last one irregular (10 chunks): the window is intervals 1..8, ended by grants
    // 1..8 = 3,3,3,3,3,3,4,10 = 32 chunks, over 8/60 s (all intervals equal, so the replaced longest is
    // the median): 32 / (8/60) / 187.5 = 1.28. NOT 1.0 (grants 0..7, which START the intervals: 25
    // chunks), NOT 1.4 (all nine grants: 35 chunks).
    ProductionRate r(8);
    for (uint64_t u = 0; u < 9; ++u) r.OnGrant(u == 8 ? 10 : Grant(u), double(u) / 60.0);
    CHECK(Near(r.Rate(), 32.0 / (8.0 / 60.0) / 187.5, 1e-5));
  }
}

// One 1.0 s interval inside a 60 fps run is replaced; two are not both replaced.
static void TestRateGap() {
  // 17 grants; from grant 13 on, everything is 1 s later. The window is intervals 9..16 (25 chunks); the
  // gap interval is replaced by the median 1/60: exactly 1.0.
  ProductionRate gap(8);
  for (uint64_t u = 0; u < 17; ++u) gap.OnGrant(Grant(u), double(u) / 60.0 + (u >= 13 ? 1.0 : 0.0));
  CHECK(Near(gap.Rate(), 1.0, 1e-6));  // NOT about 0.11: the gap does not register

  // Two 1 s intervals (ending at grants 11 and 13): one replaced, the other counts:
  // 25 / (8/60 + 1) / 187.5 = 0.1176.
  ProductionRate two(8);
  for (uint64_t u = 0; u < 17; ++u) {
    two.OnGrant(Grant(u), double(u) / 60.0 + (u >= 11 ? 1.0 : 0.0) + (u >= 13 ? 1.0 : 0.0));
  }
  CHECK(two.Rate() < 0.2f);  // NOT 1.0 (both replaced)
  CHECK(Near(two.Rate(), 25.0 / (8.0 / 60.0 + 1.0) / 187.5, 1e-5));
}

static void TestRateReset() {
  ProductionRate r(8);
  for (uint64_t u = 0; u < 24; ++u) r.OnGrant(Grant(u), double(u) / 50.0);
  CHECK(r.Rate() < 0.9f);  // precondition: the stale window is far from 1.0
  r.Reset();
  CHECK(r.Rate() == 1.0f);
  bool all_one = true;
  for (uint64_t u = 0; u < 8; ++u) {
    r.OnGrant(Grant(u), 10.0 + double(u) / 50.0);
    all_one = all_one && r.Rate() == 1.0f;
  }
  CHECK(all_one);
  r.OnGrant(Grant(8), 10.0 + 8.0 / 50.0);
  CHECK(r.Rate() < 0.9f);  // and it measures again after the 9th
}

// A clock that steps backwards gives no negative interval and no negative rate.
static void TestRateNeverNegative() {
  ProductionRate r(8);
  for (uint64_t u = 0; u < 10; ++u) r.OnGrant(Grant(u), 1.0 - double(u) * 0.01);
  CHECK(r.Rate() >= 0.0f);
  CHECK(std::isfinite(r.Rate()));  // no time measured: 1.0, NOT 0/0
  CHECK(r.Rate() == 1.0f);
  // One step back counts as a zero interval. 10 grants of 3 chunks at 0, .02, .04, .06, .08, .07, .09,
  // .11, .13, .15; the window is intervals 2..9 = .02 x 3, 0 (the step back), .02 x 4; the longest .02
  // is replaced by the median .02: 24 chunks over 0.14 s = 0.9143. NOT 24 / 0.13 / 187.5 = 0.9846 (the
  // step back taken as -0.01).
  ProductionRate b(8);
  const double ts[10] = {0.0, 0.02, 0.04, 0.06, 0.08, 0.07, 0.09, 0.11, 0.13, 0.15};
  for (int i = 0; i < 10; ++i) b.OnGrant(3, ts[i]);
  CHECK(Near(b.Rate(), 24.0 / 0.14 / 187.5, 1e-5));
}

// A grant of 0 chunks (a wait, rex_audio_advance(0, ...)) is ignored: it moves neither the window nor the
// clock. 50 fps grants fill the window (rate 5/6); a zero grant half-way to the next one leaves Rate()
// exactly as it was (NOT a 10 ms interval with 0 chunks in the window), and the next real grant reads the
// same as in a run without the zero grant (NOT a 10 ms interval measured from the zero grant).
static void TestRateZeroGrant() {
  ProductionRate r(8), ref(8);
  for (uint64_t u = 0; u < 24; ++u) {
    r.OnGrant(Grant(u), double(u) / 50.0);
    ref.OnGrant(Grant(u), double(u) / 50.0);
  }
  const float before = r.Rate();
  CHECK(before < 0.9f);  // precondition: a measured rate (5/6), not the warm-up 1.0
  r.OnGrant(0, 23.5 / 50.0);
  CHECK(r.Rate() == before);
  r.OnGrant(Grant(24), 24.0 / 50.0);
  ref.OnGrant(Grant(24), 24.0 / 50.0);
  CHECK(r.Rate() == ref.Rate());
  // during the warm-up too: 8 real grants and zero grants between them stay 1.0 (7 intervals), NOT a full window
  ProductionRate w(8);
  bool all_one = true;
  for (uint64_t u = 0; u < 8; ++u) {
    w.OnGrant(Grant(u), double(u) / 50.0);
    w.OnGrant(0, (double(u) + 0.5) / 50.0);
    all_one = all_one && w.Rate() == 1.0f;
  }
  CHECK(all_one);
}

// ---------------------------------------------------------------------------------------------------
// SpeedFollower

static constexpr SpeedFollowParams kP = {0.5f, 0.1f, 1.0f, 0.25f, 0.25f, 0.5f, 8};

static void TestFollowRate() {
  SpeedFollower f(kP, 8);
  bool all = true;
  for (int i = 0; i < 10; ++i) all = all && Near(f.OnPop(4, 0.9f), 0.9, 1e-6);
  CHECK(all);  // depth 4 = target: the depth term is 0; NOT 1.0 (rate ignored)
  CHECK(Near(f.ratio(), 0.9, 1e-6));
}

static void TestFollowDepthTerm() {
  {
    // Above target pulls up (signed term): 0.7 + 0.1 * (6 - 4) = 0.9. NOT 0.7 (the Amendment 1
    // shortfall-only term).
    SpeedFollower f(kP, 8);
    CHECK(Near(f.OnPop(6, 0.7f), 0.9, 1e-6));
  }
  {
    SpeedFollower f(kP, 8);
    CHECK(Near(f.OnPop(2, 0.95f), 0.75, 1e-6));  // 0.95 - 0.1 * (4 - 2)
    CHECK(Near(f.OnPop(0, 0.95f), 0.55, 1e-6));  // 0.95 - 0.1 * 4
  }
  // The target scales with the queue: queue 16, target 8, depth 6 -> 0.95 - 0.1 * 2.
  SpeedFollower g(kP, 16);
  CHECK(Near(g.OnPop(6, 0.95f), 0.75, 1e-6));  // NOT 0.95 (target taken as 4: term +0.2, clamped)
}

// The queue was full before this pop (depth_after_pop + 1 >= queue_frames): wanted = 1.
static void TestFollowFullQueue() {
  {
    SpeedFollower f(kP, 8);
    f.OnPop(2, 0.95f);
    CHECK(Near(f.OnPop(0, 0.95f), 0.55, 1e-6));        // precondition: at 0.55
    CHECK(Near(f.OnPop(7, 0.6f), 0.80, 1e-6));         // wanted 1, up by slew_up 0.25
    CHECK(f.OnPop(7, 0.6f) == 1.0f);                   // NOT 0.9 (0.6 + 0.1 * (7 - 4))
  }
  {
    // Control: depth 6 is not full: wanted 0.6 + 0.1 * 2 = 0.8. The first pop equals the full-queue
    // case's (0.80 both ways: the slew decides it); the second separates them.
    SpeedFollower f(kP, 8);
    f.OnPop(2, 0.95f);
    f.OnPop(0, 0.95f);
    CHECK(Near(f.OnPop(6, 0.6f), 0.8, 1e-6));
    CHECK(Near(f.OnPop(6, 0.6f), 0.8, 1e-6));  // NOT 1.0
  }
  {
    // Queue 16: depth 15 is full, depth 14 is not (kp 0.01 so the term cannot reach 1 by itself).
    SpeedFollowParams p = kP;
    p.kp = 0.01f;
    SpeedFollower full(p, 16);
    CHECK(full.OnPop(15, 0.6f) == 1.0f);
    SpeedFollower not_full(p, 16);
    CHECK(Near(not_full.OnPop(14, 0.6f), 0.75, 1e-6));  // wanted 0.66, down by 0.25; NOT 1.0
  }
}

static void TestFollowSlew() {
  SpeedFollowParams p = kP;
  p.slew_down = 0.05f;
  SpeedFollower f(p, 8);
  CHECK(Near(f.OnPop(4, 0.6f), 0.95, 1e-6));
  CHECK(Near(f.OnPop(4, 0.6f), 0.90, 1e-6));
  CHECK(Near(f.OnPop(4, 0.6f), 0.85, 1e-6));
  // Rising uses slew_up, not slew_down.
  SpeedFollowParams q = kP;
  q.slew_up = 0.05f;
  SpeedFollower g(q, 8);
  CHECK(Near(g.OnPop(4, 0.7f), 0.75, 1e-6));  // down by 0.25 (slew_down)
  CHECK(Near(g.OnPop(4, 1.0f), 0.80, 1e-6));  // up by 0.05; NOT 1.0 (slew_down 0.25 would reach it)
  CHECK(Near(g.OnPop(4, 1.0f), 0.85, 1e-6));
}

static void TestFollowFloor() {
  SpeedFollower f(kP, 8);
  CHECK(Near(f.OnPop(4, 0.2f), 0.75, 1e-6));
  CHECK(f.OnPop(4, 0.2f) == 0.5f);
  CHECK(f.OnPop(4, 0.2f) == 0.5f);  // NOT 0.25 or 0.2: the floor
}

static void TestFollowCeiling() {
  SpeedFollower f(kP, 8);
  bool all = true;
  for (int i = 0; i < 5; ++i) all = all && f.OnPop(4, 1.3f) == 1.0f;
  CHECK(all);  // never above 1
  // A rate that is not a number counts as full speed; it must not poison the ratio.
  SpeedFollower g(kP, 8);
  CHECK(g.OnPop(4, std::nanf("")) == 1.0f);
  CHECK(Near(g.OnPop(4, 0.9f), 0.9, 1e-6));
}

static void TestFollowSmoothing() {
  SpeedFollowParams p = kP;
  p.smoothing = 0.25f;
  SpeedFollower f(p, 8);
  CHECK(f.smoothed_depth() == 8.0f);
  const float r1 = f.OnPop(0, 0.9f);
  CHECK(Near(f.smoothed_depth(), 6.0, 1e-6));
  // The term reads the average: 0.9 + 0.1 * (6 - 4) = 1.1 -> 1.0. NOT the raw 0: 0.9 - 0.4 = 0.5,
  // slewed to 0.75.
  CHECK(r1 == 1.0f);
  const float r2 = f.OnPop(0, 0.9f);
  CHECK(Near(f.smoothed_depth(), 4.5, 1e-6));
  CHECK(Near(r2, 0.95, 1e-6));  // 0.9 + 0.1 * 0.5
  // Third pop: smoothed 3.375 -> 0.9 - 0.0625 = 0.8375.
  CHECK(Near(f.OnPop(0, 0.9f), 0.8375, 1e-6));
}

static void TestFollowReset() {
  SpeedFollower f(kP, 8);
  f.OnPop(0, 0.7f);
  CHECK(f.ratio() < 1.0f && f.smoothed_depth() == 0.0f);  // precondition: moved off the start
  f.Reset();
  CHECK(f.ratio() == 1.0f);
  CHECK(f.smoothed_depth() == 8.0f);
}

// ---------------------------------------------------------------------------------------------------
// GapFade

static constexpr uint32_t kChunk = 256;

static std::vector<float> SoundChunk2() {
  std::vector<float> v(kChunk * 2);
  for (uint32_t i = 0; i < kChunk; ++i) {
    v[i * 2] = 0.5f;
    v[i * 2 + 1] = -0.25f;
  }
  v[(kChunk - 1) * 2] = 0.75f;
  v[(kChunk - 1) * 2 + 1] = -0.6f;
  return v;
}

static std::vector<float> Flat2() {
  std::vector<float> v(kChunk * 2);
  for (uint32_t i = 0; i < kChunk; ++i) {
    v[i * 2] = 0.5f;
    v[i * 2 + 1] = -0.25f;
  }
  return v;
}

static bool AllZero(const std::vector<float>& v) {
  for (float s : v)
    if (s != 0.0f) return false;
  return true;
}

static void TestFadeOutIn() {
  GapFade fade;
  std::vector<float> sound = SoundChunk2();
  fade.OnSound(sound.data(), kChunk, 2);
  CHECK(sound == SoundChunk2());  // start-up: not faded in
  CHECK(fade.fades_out() == 0 && fade.fades_in() == 0);

  std::vector<float> s1(kChunk * 2, 9.0f);  // garbage: OnSilence writes every sample
  fade.OnSilence(s1.data(), kChunk, 2);
  CHECK(Near(s1[0], 0.75 * 95.0 / 96.0, 1e-6) && Near(s1[1], -0.6 * 95.0 / 96.0, 1e-6));
  CHECK(Near(s1[47 * 2], 0.75 * 48.0 / 96.0, 1e-6) && Near(s1[47 * 2 + 1], -0.6 * 48.0 / 96.0, 1e-6));
  CHECK(s1[95 * 2] == 0.0f && s1[95 * 2 + 1] == 0.0f);
  CHECK(s1[94 * 2] != 0.0f);  // the ramp reaches 0 at frame 95, not before
  bool tail_zero = true;
  for (uint32_t i = 96 * 2; i < kChunk * 2; ++i) tail_zero = tail_zero && s1[i] == 0.0f;
  CHECK(tail_zero);
  CHECK(fade.fades_out() == 1);

  std::vector<float> s2(kChunk * 2, 9.0f);
  fade.OnSilence(s2.data(), kChunk, 2);
  CHECK(AllZero(s2));
  CHECK(fade.fades_out() == 1);

  std::vector<float> in = Flat2();
  fade.OnSound(in.data(), kChunk, 2);
  CHECK(Near(in[0], 0.5 / 96.0, 1e-7) && Near(in[1], -0.25 / 96.0, 1e-7));  // NOT 0 (an i/96 ramp)
  CHECK(Near(in[94 * 2], 0.5 * 95.0 / 96.0, 1e-6) && Near(in[94 * 2 + 1], -0.25 * 95.0 / 96.0, 1e-6));
  CHECK(in[95 * 2] == 0.5f && in[95 * 2 + 1] == -0.25f);
  CHECK(in[96 * 2] == 0.5f && in[96 * 2 + 1] == -0.25f);
  CHECK(fade.fades_in() == 1);

  std::vector<float> again = Flat2();
  fade.OnSound(again.data(), kChunk, 2);
  CHECK(again == Flat2());
  CHECK(fade.fades_in() == 1);
}

// The ramp index is the frame, not the sample.
static void TestFadeSixChannels() {
  std::vector<float> sound(kChunk * 6);
  for (uint32_t i = 0; i < kChunk; ++i)
    for (uint32_t c = 0; c < 6; ++c) sound[i * 6 + c] = 0.1f * float(c + 1);
  GapFade fade;
  fade.OnSound(sound.data(), kChunk, 6);
  std::vector<float> sil(kChunk * 6, 9.0f);
  fade.OnSilence(sil.data(), kChunk, 6);
  CHECK(Near(sil[1 * 6 + 5], 0.6 * (1.0 - 2.0 / 96.0), 1e-6));  // NOT 1 - 12/96 (sample index)
  CHECK(Near(sil[0 * 6 + 0], 0.1 * (1.0 - 1.0 / 96.0), 1e-6));
  std::vector<float> in(kChunk * 6);
  for (uint32_t i = 0; i < kChunk; ++i)
    for (uint32_t c = 0; c < 6; ++c) in[i * 6 + c] = 0.1f * float(c + 1);
  fade.OnSound(in.data(), kChunk, 6);
  CHECK(Near(in[1 * 6 + 5], 0.6 * 2.0 / 96.0, 1e-7));  // NOT 0.6 * 12/96
  CHECK(Near(in[0 * 6 + 5], 0.6 * 1.0 / 96.0, 1e-7));
  CHECK(Near(in[95 * 6 + 5], 0.6, 1e-7));
}

static void TestFadeStartup() {
  GapFade fade;
  std::vector<float> sil(kChunk * 2, 9.0f);
  fade.OnSilence(sil.data(), kChunk, 2);
  CHECK(AllZero(sil));
  CHECK(fade.fades_out() == 0);
  std::vector<float> in = Flat2();
  fade.OnSound(in.data(), kChunk, 2);
  CHECK(in == Flat2());  // NOT faded in
  CHECK(fade.fades_in() == 0);
}

// The switch going off resets the fade. Flip in silence: no ramp from a stale last frame.
static void TestFadeFlipInSilence() {
  GapFade fade;
  std::vector<float> sound = SoundChunk2();
  fade.OnSound(sound.data(), kChunk, 2);
  fade.Reset();
  std::vector<float> sil(kChunk * 2, 9.0f);
  fade.OnSilence(sil.data(), kChunk, 2);
  CHECK(AllZero(sil));
  CHECK(fade.fades_out() == 0);
  std::vector<float> in = Flat2();
  fade.OnSound(in.data(), kChunk, 2);
  CHECK(in == Flat2());
  CHECK(fade.fades_in() == 0);
}

// Flip in sound: the first sound after Reset is not faded in; Reset keeps the counters.
static void TestFadeFlipInSound() {
  GapFade fade;
  std::vector<float> sound = SoundChunk2();
  fade.OnSound(sound.data(), kChunk, 2);
  std::vector<float> sil(kChunk * 2, 9.0f);
  fade.OnSilence(sil.data(), kChunk, 2);
  CHECK(fade.fades_out() == 1);  // precondition: a ramp ran
  fade.Reset();
  CHECK(fade.fades_out() == 1);  // counters kept
  std::vector<float> in = Flat2();
  fade.OnSound(in.data(), kChunk, 2);
  CHECK(in == Flat2());
  CHECK(fade.fades_in() == 0);
}

// An empty chunk changes nothing: it neither ends a silence run nor counts.
static void TestFadeEmptyChunk() {
  GapFade fade;
  std::vector<float> sound = SoundChunk2();
  fade.OnSound(sound.data(), kChunk, 2);
  std::vector<float> sil(kChunk * 2, 9.0f);
  fade.OnSilence(sil.data(), kChunk, 2);
  std::vector<float> none(4, 0.5f);
  fade.OnSound(none.data() + 2, 0, 2);  // a pointer with valid memory around it
  CHECK(fade.fades_in() == 0);
  std::vector<float> in = Flat2();
  fade.OnSound(in.data(), kChunk, 2);
  CHECK(Near(in[0], 0.5 / 96.0, 1e-7));  // still the first sound after the silence: faded in
  CHECK(fade.fades_in() == 1);
}

// ---------------------------------------------------------------------------------------------------
// AudioSpeedStats

static void TestStats() {
  static_assert(std::is_standard_layout_v<AudioSpeedStats>);
  static_assert(std::is_trivially_copyable_v<AudioSpeedStats>);
  static_assert(sizeof(AudioSpeedStats{}.depth_hist) / sizeof(uint64_t) == 65);
  static_assert(sizeof(AudioSpeedStats{}.ratio_hist) / sizeof(uint64_t) == 52);
  CHECK(RatioHistBin(0.5f) == 0);
  CHECK(RatioHistBin(0.755f) == 25);
  CHECK(RatioHistBin(0.995f) == 49);
  CHECK(RatioHistBin(0.9999f) == 49);  // NOT 51: only exactly 1 is bin 51
  CHECK(RatioHistBin(1.0f) == 51);
  CHECK(RatioHistBin(0.3f) == 0);  // below the floor: clamped, never a negative index
  CHECK(DepthHistBin(0) == 0 && DepthHistBin(7) == 7 && DepthHistBin(64) == 64);
  CHECK(DepthHistBin(65) == 64 && DepthHistBin(1000) == 64);
}

// ---------------------------------------------------------------------------------------------------
// Simulator: model checks (counted, hand-derived, independent of the follower's constants)

static bool Conserved(const SimResult& r, uint32_t queue_frames) {
  // Every real chunk played was in the queue at the start or pushed since.
  return r.pops - r.silence == r.pushed + queue_frames - r.depth_end;
}

static void TestSimModel() {
  {
    // Switch off, 60 fps: production equals consumption (187.5 chunks a second).
    SimSetup s;
    s.fps = 60;
    s.follow = false;
    const SimResult r = Simulate(kSpeedFollowDefaults, s);
    CHECK(r.ratio_min == 1.0f && r.ratio_max == 1.0f);
    CHECK(r.silence_after_warmup == 0);
    CHECK(Near(r.achieved_fps, 60.0, 0.05));
    // Structural (Task 1 review M3): the ratio never changes here, so the stream is never short by
    // construction. Its partner below is the one probe (j) aims at.
    CHECK(r.short_requests == 0);
    CHECK(r.pushed > 10000 && Conserved(r, s.queue_frames));
  }
  {
    // Switch off, 50 fps: from 5 s to 60 s the speaker plays 187.5 * 55 chunks and the game makes
    // 156.25 * 55; the difference, 1718.75, is silence.
    SimSetup s;
    s.fps = 50;
    s.follow = false;
    const SimResult r = Simulate(kSpeedFollowDefaults, s);
    CHECK(Near(double(r.silence_after_warmup), 1718.75, 8.0));
    CHECK(Near(r.achieved_fps, 50.0, 0.05));
    CHECK(Conserved(r, s.queue_frames));
  }
  {
    // Step 60 -> 50 at 30 s: 25 s at 60 and 30 s at 50 after the warm-up, 3000 frames in 55 s.
    SimSetup s;
    s.fps = 60;
    s.event = SimEvent::kStep;
    s.event_s = 30;
    s.fps_after = 50;
    s.follow = false;
    const SimResult r = Simulate(kSpeedFollowDefaults, s);
    CHECK(Near(r.achieved_fps, 3000.0 / 55.0, 0.1));
  }
  {
    // A 1 s gap at 30 s at 60 fps: 1500 + 1740 frames in 55 s; the gap is about 187.5 chunks of silence
    // less what the queue held.
    SimSetup s;
    s.fps = 60;
    s.event = SimEvent::kGap;
    s.event_s = 30;
    s.gap_s = 1;
    s.follow = false;
    const SimResult r = Simulate(kSpeedFollowDefaults, s);
    CHECK(Near(r.achieved_fps, 3240.0 / 55.0, 0.1));
    CHECK(r.silence_after_warmup >= 170 && r.silence_after_warmup <= 200);
  }
  {
    // Switch on, 50 fps: the ratio stays in [floor, 1], the stream is never short (the ratio changes
    // only at a push, R-A), and chunks are conserved.
    // short_requests == 0 is structural in this model (Task 1 review M3): the simulator applies the ratio
    // at a push, between callbacks, so a callback's request and its conversion always use one ratio. This
    // case does NOT see probe (j) (the ratio applied inside the pop): at device 480 and a steady 50 fps no
    // callback's pops raise the ratio past its leftover input, so it stays 0. The per-case pin in
    // Invariants is the one probe (j) turns red (S5 dev1024 S2; ou_runs/asf/t3/mut).
    SimSetup s;
    s.fps = 50;
    const SimResult r = Simulate(kSpeedFollowDefaults, s);
    CHECK(r.short_requests == 0);
    CHECK(r.ratio_max <= 1.0f && r.ratio_min >= kSpeedFollowDefaults.floor);
    CHECK(r.ratio_min < 1.0f);  // the follower is wired: it moved
    CHECK(Conserved(r, s.queue_frames));
  }
}

// ---------------------------------------------------------------------------------------------------
// Simulator pins (counted since Task 3 Step 5)
//
// Measured inputs (ledger A24, three full-speed online pairs, switch off): 187.5 chunks a second (1875 pops
// per 600 frames), so the base cases use a 256-frame device callback (one chunk per 5.333 ms; the pop
// count cannot tell the callback size, so S5 also runs 480 and 1024); queue 8; depth at full speed p5 0-6,
// p50 2-7 (the joiner 2-3); `rate now` per 600-frame window 1.000-1.012 over 66 readings (39 of them
// 1.000), and 0.989 / 1.019 in two of the four session-end lines.
// Noise model (calibrated by ou_runs/asf/tune/calib.cpp, window 32, readings every 600 frames, 6 sides x
// 11 windows, 400 sets): "pacer" jitter, each frame boundary at its nominal time plus a uniform draw in
// +-2 ms (no accumulation), gives a mean largest reading of 1.0131 and a mean smallest of 0.9989 per 66
// readings (measured: 1.012 and 1.000), so it stands for the full-speed windows; it is also the Task 1
// review's M8 jittered producer. A "walk" model (+-1.0 ms per interval, accumulating) reproduces the
// 0.989-1.019 spread including the session-end lines; it is printed as INFO, not pinned (no constant set
// of the sweep holds 0.995 under it beside S2 and S4; see the Task 3 Step 5 report).

struct Pair {
  SimResult on;
  SimResult off;
};

static void PrintSim(const char* name, const char* side, const SimResult& r) {
  std::printf(
      "SIM %s %s: pops=%llu silence=%llu sil_warm=%llu sil_ev2s=%llu short=%llu blocked_ms=%.2f "
      "fps=%.4f rmin=%.4f rmin_warm=%.4f rmax=%.4f rmean_last=%.4f rmin_ev=%.4f max_step=%.5f "
      "applied_step=%.5f s0995=%.3f s098=%.3f depth=%u..%u p5=%u p50=%u rate_warm=%.4f..%.4f\n",
      name, side, (unsigned long long)r.pops, (unsigned long long)r.silence,
      (unsigned long long)r.silence_after_warmup, (unsigned long long)r.silence_after_event_2s,
      (unsigned long long)r.short_requests, r.blocked_ms, r.achieved_fps, double(r.ratio_min),
      double(r.ratio_min_after_warmup), double(r.ratio_max), double(r.ratio_mean_last_s),
      double(r.ratio_min_after_event), double(r.max_step), double(r.max_applied_step),
      r.s_below_0995_after_event, r.s_to_098_after_event, r.depth_min, r.depth_max,
      SimDepthPercentile(r, 0.05), SimDepthPercentile(r, 0.5), double(r.rate_min_after_warmup),
      double(r.rate_max_after_warmup));
}

static void Invariants(const char* name, const SimResult& r) {
  const SpeedFollowParams& p = kSpeedFollowDefaults;
  const float slew = std::max(p.slew_down, p.slew_up);
  char n[96];
  std::snprintf(n, sizeof(n), "%s ratio_max<=1", name);
  CHECK_PIN(r.ratio_max <= 1.0f, n, "ratio_max=%.6f", double(r.ratio_max));
  std::snprintf(n, sizeof(n), "%s ratio>=floor", name);
  CHECK_PIN(r.ratio_min >= p.floor, n, "ratio_min=%.6f", double(r.ratio_min));
  // A float step can exceed the slew by the rounding of the subtraction: 1e-6 margin.
  std::snprintf(n, sizeof(n), "%s max_step<=slew", name);
  CHECK_PIN(r.max_step <= slew + 1e-6f, n, "max_step=%.7f slew=%.7f", double(r.max_step), double(slew));
  // The audible step (Task 1 review M2): the change of the applied ratio at one push, where several
  // follower steps can land at once. Bound: R-H's whole allowed dip after a stall, 0.02 (0.35 semitone);
  // a bound taken from the design's rule, not from a listening test.
  std::snprintf(n, sizeof(n), "%s applied_step<=0.02", name);
  CHECK_PIN(r.max_applied_step <= 0.02f, n, "applied_step=%.6f", double(r.max_applied_step));
  // R-A: the ratio changes only at a push, so a callback's request and its conversion use one ratio and
  // the stream is never short. Structural in this model; probe (j) (the ratio applied inside the pop)
  // turns it red in S5 dev1024 S2, where several pops land in one callback while the ratio rises.
  std::snprintf(n, sizeof(n), "%s short_requests==0", name);
  CHECK_PIN(r.short_requests == 0, n, "short_requests=%llu", (unsigned long long)r.short_requests);
}

static Pair RunPair(const char* name, SimSetup s) {
  Pair p;
  s.follow = true;
  p.on = Simulate(kSpeedFollowDefaults, s);
  s.follow = false;
  p.off = Simulate(kSpeedFollowDefaults, s);
  PrintSim(name, "on", p.on);
  PrintSim(name, "off", p.off);
  char n[96];
  std::snprintf(n, sizeof(n), "%s on", name);
  Invariants(n, p.on);
  std::snprintf(n, sizeof(n), "%s off", name);
  Invariants(n, p.off);
  return p;
}

static void PinS1(const char* name, SimSetup s, bool silence_pins) {
  s.seconds = 120;
  const Pair p = RunPair(name, s);
  char n[96];
  std::snprintf(n, sizeof(n), "%s ratio_min_after_warmup>=0.98", name);
  CHECK_PIN(p.on.ratio_min_after_warmup >= 0.98f, n, "on=%.4f", double(p.on.ratio_min_after_warmup));
  std::snprintf(n, sizeof(n), "%s blocked_on<=off+5.4", name);
  CHECK_PIN(p.on.blocked_ms <= p.off.blocked_ms + 5.4, n, "on=%.2f off=%.2f", p.on.blocked_ms,
            p.off.blocked_ms);
  if (silence_pins) {
    std::snprintf(n, sizeof(n), "%s silence_on==0", name);
    CHECK_PIN(p.on.silence_after_warmup == 0, n, "on=%llu", (unsigned long long)p.on.silence_after_warmup);
    std::snprintf(n, sizeof(n), "%s silence_off>0", name);
    CHECK_PIN(p.off.silence_after_warmup > 0, n, "off=%llu", (unsigned long long)p.off.silence_after_warmup);
  }
}

static void PinS2(const char* name, SimSetup s, bool relaxed) {
  s.fps = 50;
  const Pair p = RunPair(name, s);
  char n[96];
  if (!relaxed) {
    std::snprintf(n, sizeof(n), "%s silence_on==0", name);
    CHECK_PIN(p.on.silence_after_warmup == 0, n, "on=%llu", (unsigned long long)p.on.silence_after_warmup);
  } else {
    std::snprintf(n, sizeof(n), "%s silence_on<=0.1*off", name);
    CHECK_PIN(double(p.on.silence_after_warmup) <= 0.1 * double(p.off.silence_after_warmup), n,
              "on=%llu off=%llu", (unsigned long long)p.on.silence_after_warmup,
              (unsigned long long)p.off.silence_after_warmup);
    std::snprintf(n, sizeof(n), "%s blocked_on<=off+16.7", name);
    CHECK_PIN(p.on.blocked_ms <= p.off.blocked_ms + 16.7, n, "on=%.2f off=%.2f", p.on.blocked_ms,
              p.off.blocked_ms);
  }
  std::snprintf(n, sizeof(n), "%s |ratio_mean_last_s-50/60|<=0.01", name);
  CHECK_PIN(std::fabs(double(p.on.ratio_mean_last_s) - 50.0 / 60.0) <= 0.01, n, "on=%.5f",
            double(p.on.ratio_mean_last_s));
  std::snprintf(n, sizeof(n), "%s fps_on>=off-0.05", name);
  CHECK_PIN(p.on.achieved_fps >= p.off.achieved_fps - 0.05, n, "on=%.4f off=%.4f", p.on.achieved_fps,
            p.off.achieved_fps);
  std::snprintf(n, sizeof(n), "%s silence_off>1000", name);
  CHECK_PIN(p.off.silence > 1000, n, "off=%llu", (unsigned long long)p.off.silence);
}

// The measured device: one 256-frame chunk per callback (187.5 a second); queue 8; 60 s; warm-up 5 s.
static SimSetup MeasuredBase() {
  SimSetup s;
  s.device_frames = 256;
  return s;
}

static void TestSimPins() {
  const SimSetup base = MeasuredBase();

  // S1: full speed and just under it.
  SimSetup s1 = base;
  s1.fps = 60;
  PinS1("S1 60", s1, false);
  s1.fps = 59.9;
  PinS1("S1 59.9", s1, true);

  // S1 with a jittered producer (Task 1 review M8): frame times +-2 ms (the pacer model), four seeds.
  for (uint64_t seed = 1; seed <= 4; ++seed) {
    SimSetup s = base;
    s.jitter_ms = 2.0;
    s.seed = seed;
    char n[64];
    s.fps = 60;
    std::snprintf(n, sizeof(n), "S1 60 pacer2 seed%llu", (unsigned long long)seed);
    PinS1(n, s, false);
    s.fps = 59.9;
    std::snprintf(n, sizeof(n), "S1 59.9 pacer2 seed%llu", (unsigned long long)seed);
    PinS1(n, s, true);
  }

  // S2: a sustained 50 fps.
  PinS2("S2", base, false);

  // S3: 24 fps, below the floor's speed.
  {
    SimSetup s = base;
    s.fps = 24;
    const Pair p = RunPair("S3", s);
    CHECK_PIN(p.on.ratio_min_after_warmup == kSpeedFollowDefaults.floor, "S3 ratio_min==floor", "on=%.6f",
              double(p.on.ratio_min_after_warmup));
    CHECK_PIN(p.on.silence > 0 && p.on.silence < p.off.silence, "S3 0<silence_on<off", "on=%llu off=%llu",
              (unsigned long long)p.on.silence, (unsigned long long)p.off.silence);
  }

  // S4: 50 -> 60 at 30 s.
  {
    SimSetup s = base;
    s.fps = 50;
    s.event = SimEvent::kStep;
    s.event_s = 30;
    s.fps_after = 60;
    const Pair p = RunPair("S4", s);
    CHECK_PIN(p.on.blocked_ms <= p.off.blocked_ms + 16.7, "S4 blocked_on<=off+16.7", "on=%.2f off=%.2f",
              p.on.blocked_ms, p.off.blocked_ms);
    CHECK_PIN(p.on.s_to_098_after_event >= 0.0 && p.on.s_to_098_after_event <= 2.0, "S4 ratio>=0.98 within 2 s",
              "s_to_098=%.3f", p.on.s_to_098_after_event);
  }

  // S6: a 1 s stall at full speed.
  {
    SimSetup s = base;
    s.fps = 60;
    s.event = SimEvent::kGap;
    s.event_s = 30;
    s.gap_s = 1;
    const Pair p = RunPair("S6", s);
    CHECK_PIN(p.on.ratio_min_after_event >= 0.98f, "S6 ratio_min_after_event>=0.98", "on=%.4f",
              double(p.on.ratio_min_after_event));
    CHECK_PIN(p.on.s_below_0995_after_event >= 0.0 && p.on.s_below_0995_after_event <= 3.0, "S6 s_below_0995<=3",
              "on=%.3f", p.on.s_below_0995_after_event);
    CHECK_PIN(p.on.silence_after_event_2s <= p.off.silence_after_event_2s, "S6 silence_ev2s_on<=off",
              "on=%llu off=%llu", (unsigned long long)p.on.silence_after_event_2s,
              (unsigned long long)p.off.silence_after_event_2s);
  }

  // S7: 60 -> 50 at 30 s.
  {
    SimSetup s = base;
    s.fps = 60;
    s.event = SimEvent::kStep;
    s.event_s = 30;
    s.fps_after = 50;
    const Pair p = RunPair("S7", s);
    CHECK_PIN(double(p.on.silence_after_event_2s) <= 0.25 * double(p.off.silence_after_event_2s),
              "S7 silence_ev2s_on<=0.25*off", "on=%llu off=%llu", (unsigned long long)p.on.silence_after_event_2s,
              (unsigned long long)p.off.silence_after_event_2s);
  }

  // S5: other device periods and queue sizes.
  for (uint32_t dev : {480u, 1024u}) {
    SimSetup s = base;
    s.device_frames = dev;
    s.fps = 60;
    PinS1(dev == 480 ? "S5 dev480 S1 60" : "S5 dev1024 S1 60", s, false);
    PinS2(dev == 480 ? "S5 dev480 S2" : "S5 dev1024 S2", s, false);
  }
  {
    SimSetup s = base;
    s.queue_frames = 16;
    s.fps = 60;
    PinS1("S5 q16 S1 60", s, false);
    PinS2("S5 q16 S2", s, false);
  }
  {
    SimSetup s = base;
    s.queue_frames = 4;
    s.fps = 60;
    PinS1("S5 q4 S1 60", s, false);
    PinS2("S5 q4 S2", s, true);
  }
}

// The noise rule (Task 3 Step 5): with the switch on, rate noise of the measured size moves the ratio by
// at most 0.005 at full speed. 60 fps, the pacer jitter (+-2 ms), four seeds, each from a full queue and
// from the measured shallow full-speed depth (2 chunks, the joiner's p50); after the 5 s warm-up.
static void TestSimNoise() {
  for (uint64_t seed = 1; seed <= 4; ++seed) {
    for (int32_t start : {-1, 2}) {
      SimSetup s = MeasuredBase();
      s.fps = 60;
      s.seconds = 120;
      s.jitter_ms = 2.0;
      s.seed = seed;
      s.start_depth = start;
      char name[64];
      std::snprintf(name, sizeof(name), "N pacer2 %s seed%llu", start < 0 ? "full" : "d2",
                    (unsigned long long)seed);
      const Pair p = RunPair(name, s);
      char n[96];
      // Precondition: the follower saw noise of the measured size (the window's rate left 1.0 both ways).
      std::snprintf(n, sizeof(n), "%s rate noise present", name);
      CHECK_PIN(p.on.rate_min_after_warmup < 0.9995f && p.on.rate_max_after_warmup > 1.005f, n,
                "rate=%.5f..%.5f", double(p.on.rate_min_after_warmup), double(p.on.rate_max_after_warmup));
      std::snprintf(n, sizeof(n), "%s ratio_min_after_warmup>=0.995", name);
      CHECK_PIN(p.on.ratio_min_after_warmup >= 0.995f, n, "on=%.5f", double(p.on.ratio_min_after_warmup));
    }
  }
  // Not pinned: the walk model, which reproduces the 0.989-1.019 spread including the session-end lines.
  SimSetup w = MeasuredBase();
  w.fps = 60;
  w.seconds = 120;
  w.jitter_ms = 1.0;
  w.jitter_walk = true;
  w.start_depth = 2;
  const SimResult on = Simulate(kSpeedFollowDefaults, w);
  w.follow = false;
  const SimResult off = Simulate(kSpeedFollowDefaults, w);
  std::printf("INFO noise walk1.0 d2 seed1 (not counted): on ratio_min_after_warmup=%.5f rate=%.5f..%.5f "
              "blocked on=%.2f off=%.2f; off depth p5=%u p50=%u min=%u silence_warm=%llu\n",
              double(on.ratio_min_after_warmup), double(on.rate_min_after_warmup),
              double(on.rate_max_after_warmup), on.blocked_ms, off.blocked_ms, SimDepthPercentile(off, 0.05),
              SimDepthPercentile(off, 0.5), off.depth_min, (unsigned long long)off.silence_after_warmup);
}

int main() {
  TestGrantPattern();
  TestRateWarmup();
  TestRateSteady();
  TestRateHandDerived();
  TestRateGap();
  TestRateReset();
  TestRateNeverNegative();
  TestRateZeroGrant();
  TestFollowRate();
  TestFollowDepthTerm();
  TestFollowFullQueue();
  TestFollowSlew();
  TestFollowFloor();
  TestFollowCeiling();
  TestFollowSmoothing();
  TestFollowReset();
  TestFadeOutIn();
  TestFadeSixChannels();
  TestFadeStartup();
  TestFadeFlipInSilence();
  TestFadeFlipInSound();
  TestFadeEmptyChunk();
  TestStats();
  TestSimModel();
  TestSimPins();
  TestSimNoise();
  if (g_failures) {
    std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures);
    return 1;
  }
  std::printf("PASSED: %d checks, 0 failures\n", g_checks);
  return 0;
}
