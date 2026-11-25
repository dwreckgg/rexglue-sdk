// Host test for the output speed follower (rex/audio/output_speed.h): the production-rate estimator,
// the speed follower, the 2 ms gap fade, the stats bins, and the test-only simulator
// (output_speed_sim.h). Built and run by run_output_speed_test.bat.
//
// CHECK counts toward the summary line. CHECK_TUNED pins the simulator against the plan's targets with
// the placeholder constants (kSpeedFollowDefaults); it prints one line per pin and does not count until
// the tuning task turns it into CHECK.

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

static int g_tuned = 0;
static int g_tuned_pass = 0;
// Prints "TUNED PASS <name>" or "TUNED FAIL <name>: <values>"; never counted in the summary line.
#define CHECK_TUNED(cond, name, ...)                         \
  do {                                                       \
    ++g_tuned;                                               \
    if (cond) {                                              \
      ++g_tuned_pass;                                        \
      std::printf("TUNED PASS %s\n", name);                  \
    } else {                                                 \
      char values_[512];                                     \
      std::snprintf(values_, sizeof(values_), __VA_ARGS__);  \
      std::printf("TUNED FAIL %s: %s\n", name, values_);     \
    }                                                        \
    std::fflush(stdout);                                     \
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

// The rate rule written from the brief's text, independently of output_speed.h: over the last `window`
// intervals between grants, leave out the single longest one (the oldest of equal ones) and the grant
// that ends it; the rest's chunks over the rest's time, over 187.5 chunks a second. A CONSISTENCY pin:
// it shares the implementation's reading of the rule and its tie-break; the hand-derived cases below
// (TestRateHandDerived, TestRateGap) are the correctness pins.
static double RuleRate(const std::vector<double>& t, const std::vector<uint32_t>& c, uint32_t window) {
  const size_t n = t.size();
  if (n < size_t(window) + 1) return 1.0;
  const size_t first = n - window;  // the intervals end at grants first..n-1
  size_t longest = first;
  double longest_dt = -1.0;
  for (size_t i = first; i < n; ++i) {
    const double d = t[i] - t[i - 1];
    if (d > longest_dt) {
      longest_dt = d;
      longest = i;
    }
  }
  double sum_t = 0.0, sum_c = 0.0;
  for (size_t i = first; i < n; ++i) {
    if (i == longest) continue;
    sum_t += t[i] - t[i - 1];
    sum_c += c[i];
  }
  return sum_c / sum_t / 187.5;
}

static void Feed(ProductionRate& r, std::vector<double>& t, std::vector<uint32_t>& c, uint64_t u,
                 double ts) {
  const uint32_t n = Grant(u);
  r.OnGrant(n, ts);
  t.push_back(ts);
  c.push_back(n);
}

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

// The brief's 60 fps and 50 fps runs: 24 grants at t = u/60 (u/50), exact value from the rule.
// The window of 8 intervals holds one whole 3,3,3,3,3,3,3,4 cycle (25 chunks); leaving one grant out
// leaves 22 or 21 chunks over 7 intervals, so the value is 22/(7/60)/187.5 = 1.0057 or 21/(7/60)/187.5
// = 0.96 at 60 fps (0.8381 or 0.8 at 50 fps), depending on which of the equal intervals rounding makes
// longest. Neither lies within 1e-4 of 1.0 (or 1e-3 of 0.8333) as the brief's prose said; reported.
static void TestRateSteady() {
  {
    ProductionRate r(8);
    std::vector<double> t;
    std::vector<uint32_t> c;
    for (uint64_t u = 0; u < 24; ++u) Feed(r, t, c, u, double(u) / 60.0);
    const double want = RuleRate(t, c, 8);
    CHECK(Near(want, 22.0 / (7.0 / 60.0) / 187.5, 1e-9) || Near(want, 21.0 / (7.0 / 60.0) / 187.5, 1e-9));
    CHECK(Near(r.Rate(), want, 1e-5));
    std::printf("INFO rate 60 fps window 8: %.6f\n", double(r.Rate()));
  }
  {
    ProductionRate r(8);
    std::vector<double> t;
    std::vector<uint32_t> c;
    for (uint64_t u = 0; u < 24; ++u) Feed(r, t, c, u, double(u) / 50.0);
    const double want = RuleRate(t, c, 8);
    CHECK(Near(want, 22.0 / (7.0 / 50.0) / 187.5, 1e-9) || Near(want, 21.0 / (7.0 / 50.0) / 187.5, 1e-9));
    CHECK(Near(r.Rate(), want, 1e-5));
    std::printf("INFO rate 50 fps window 8: %.6f\n", double(r.Rate()));
  }
}

// Hand-derived, independent of tie-breaks: one interval made clearly longest by delaying one grant.
// 9 grants at u/60; grant k is 4 ms late, so interval k is 1/60 + 0.004 and interval k+1 is 1/60 - 0.004.
// The window is intervals 1..8 (chunks 3,3,3,3,3,3,4,3 = 25).
static void TestRateHandDerived() {
  {
    // k = 7, the 4-chunk grant: 21 chunks over 7/60 - 0.004 s.
    // NOT 25/(8/60)/187.5 = 1.0 (longest kept), NOT 25/(7/60-0.004)/187.5 = 1.183 (its grant kept),
    // NOT 22/(7/60-0.004)/187.5 = 1.041 (the grant that STARTS it left out instead).
    ProductionRate r(8);
    for (uint64_t u = 0; u < 9; ++u) r.OnGrant(Grant(u), double(u) / 60.0 + (u == 7 ? 0.004 : 0.0));
    CHECK(Near(r.Rate(), 21.0 / (7.0 / 60.0 - 0.004) / 187.5, 1e-5));
  }
  {
    // k = 3, a 3-chunk grant: 22 chunks over 7/60 - 0.004 s.
    ProductionRate r(8);
    for (uint64_t u = 0; u < 9; ++u) r.OnGrant(Grant(u), double(u) / 60.0 + (u == 3 ? 0.004 : 0.0));
    CHECK(Near(r.Rate(), 22.0 / (7.0 / 60.0 - 0.004) / 187.5, 1e-5));
  }
}

// One 1.0 s interval inside a 60 fps run is left out; two are not both left out.
static void TestRateGap() {
  // 17 grants; from grant 13 on, everything is 1 s later. The window is intervals 9..16, the gap ends at
  // grant 13 (3 chunks): 22 chunks over 7/60 s.
  ProductionRate gap(8);
  for (uint64_t u = 0; u < 17; ++u) gap.OnGrant(Grant(u), double(u) / 60.0 + (u >= 13 ? 1.0 : 0.0));
  // The run without the gap: the same grants, interval 13 only 1 ms long (still the longest, left out).
  ProductionRate plain(8);
  for (uint64_t u = 0; u < 17; ++u) plain.OnGrant(Grant(u), double(u) / 60.0 + (u >= 13 ? 0.001 : 0.0));
  CHECK(Near(gap.Rate(), plain.Rate(), 1e-5));
  CHECK(Near(gap.Rate(), 22.0 / (7.0 / 60.0) / 187.5, 1e-5));  // NOT about 0.11: the gap left out

  // Two 1 s intervals (ending at grants 11 and 13): one left out, the other drags the rate down.
  ProductionRate two(8);
  for (uint64_t u = 0; u < 17; ++u) {
    two.OnGrant(Grant(u), double(u) / 60.0 + (u >= 11 ? 1.0 : 0.0) + (u >= 13 ? 1.0 : 0.0));
  }
  CHECK(two.Rate() < 0.2f);  // about 0.1; NOT 1.0057 (both left out)
  CHECK(two.Rate() > 0.0f);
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
  ProductionRate r(4);
  for (uint64_t u = 0; u < 8; ++u) r.OnGrant(Grant(u), 1.0 - double(u) * 0.01);
  CHECK(r.Rate() >= 0.0f);
  CHECK(std::isfinite(r.Rate()));  // no time measured: 1.0, NOT 0/0
  CHECK(r.Rate() == 1.0f);
  // One step back counts as a zero interval. Grants 0..5 (3 chunks each) at 0, 0.02, 0.04, 0.03, 0.05,
  // 0.07; the window (4) is intervals 2..5 = 0.02, 0 (the step back), 0.02, 0.02; the oldest 0.02 is left
  // out: 9 chunks over 0.04 s = 1.2. NOT 9 / 0.03 / 187.5 = 1.6 (the step back taken as -0.01).
  ProductionRate b(4);
  const double ts[6] = {0.0, 0.02, 0.04, 0.03, 0.05, 0.07};
  for (int i = 0; i < 6; ++i) b.OnGrant(3, ts[i]);
  CHECK(Near(b.Rate(), 9.0 / 0.04 / 187.5, 1e-5));
}

// ---------------------------------------------------------------------------------------------------
// SpeedFollower

static constexpr SpeedFollowParams kP = {0.5f, 0.1f, 1.0f, 0.25f, 0.25f, 0.5f, 8};

static void TestFollowRate() {
  SpeedFollower f(kP, 8);
  bool all = true;
  for (int i = 0; i < 10; ++i) all = all && Near(f.OnPop(6, 0.9f), 0.9, 1e-6);
  CHECK(all);  // depth 6 >= target 4: the depth term is 0; NOT 1.0 (rate ignored)
  CHECK(Near(f.ratio(), 0.9, 1e-6));
}

static void TestFollowDepthTerm() {
  SpeedFollower f(kP, 8);
  CHECK(Near(f.OnPop(2, 0.95f), 0.75, 1e-6));  // 0.95 - 0.1 * (4 - 2)
  CHECK(Near(f.OnPop(0, 0.95f), 0.55, 1e-6));  // 0.95 - 0.1 * 4
  // The target scales with the queue: queue 16, target 8, depth 6 -> shortfall 2.
  SpeedFollower g(kP, 16);
  CHECK(Near(g.OnPop(6, 0.95f), 0.75, 1e-6));  // NOT 0.95 (target taken as 4)
}

static void TestFollowSlew() {
  SpeedFollowParams p = kP;
  p.slew_down = 0.05f;
  SpeedFollower f(p, 8);
  CHECK(Near(f.OnPop(6, 0.6f), 0.95, 1e-6));
  CHECK(Near(f.OnPop(6, 0.6f), 0.90, 1e-6));
  CHECK(Near(f.OnPop(6, 0.6f), 0.85, 1e-6));
  // Rising uses slew_up, not slew_down.
  SpeedFollowParams q = kP;
  q.slew_up = 0.05f;
  SpeedFollower g(q, 8);
  CHECK(Near(g.OnPop(6, 0.7f), 0.75, 1e-6));  // down by 0.25 (slew_down)
  CHECK(Near(g.OnPop(6, 1.0f), 0.80, 1e-6));  // up by 0.05; NOT 1.0 (slew_down 0.25 would reach it)
  CHECK(Near(g.OnPop(6, 1.0f), 0.85, 1e-6));
}

static void TestFollowFloor() {
  SpeedFollower f(kP, 8);
  CHECK(Near(f.OnPop(6, 0.2f), 0.75, 1e-6));
  CHECK(f.OnPop(6, 0.2f) == 0.5f);
  CHECK(f.OnPop(6, 0.2f) == 0.5f);  // NOT 0.25 or 0.2: the floor
}

static void TestFollowCeiling() {
  SpeedFollower f(kP, 8);
  bool all = true;
  for (int i = 0; i < 5; ++i) all = all && f.OnPop(6, 1.3f) == 1.0f;
  CHECK(all);  // never above 1
  // A rate that is not a number counts as full speed; it must not poison the ratio.
  SpeedFollower g(kP, 8);
  CHECK(g.OnPop(6, std::nanf("")) == 1.0f);
  CHECK(Near(g.OnPop(6, 0.9f), 0.9, 1e-6));
}

static void TestFollowSmoothing() {
  SpeedFollowParams p = kP;
  p.smoothing = 0.25f;
  SpeedFollower f(p, 8);
  CHECK(f.smoothed_depth() == 8.0f);
  const float r1 = f.OnPop(0, 0.9f);
  CHECK(Near(f.smoothed_depth(), 6.0, 1e-6));
  // The depth term reads the average (6 >= 4: no shortfall), NOT the raw 0 (0.9 - 0.4 -> 0.75 slewed).
  CHECK(Near(r1, 0.9, 1e-6));
  const float r2 = f.OnPop(0, 0.9f);
  CHECK(Near(f.smoothed_depth(), 4.5, 1e-6));
  CHECK(Near(r2, 0.9, 1e-6));
  // Third pop: smoothed 3.375, shortfall 0.625 -> 0.9 - 0.0625 = 0.8375.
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
// Simulator pins (CHECK_TUNED until the tuning task)

struct Pair {
  SimResult on;
  SimResult off;
};

static void PrintSim(const char* name, const char* side, const SimResult& r) {
  std::printf(
      "SIM %s %s: pops=%llu silence=%llu sil_warm=%llu sil_ev2s=%llu short=%llu blocked_ms=%.2f "
      "fps=%.4f rmin=%.4f rmin_warm=%.4f rmax=%.4f rmean_last=%.4f rmin_ev=%.4f max_step=%.5f "
      "s0995=%.3f s098=%.3f depth=%u..%u\n",
      name, side, (unsigned long long)r.pops, (unsigned long long)r.silence,
      (unsigned long long)r.silence_after_warmup, (unsigned long long)r.silence_after_event_2s,
      (unsigned long long)r.short_requests, r.blocked_ms, r.achieved_fps, double(r.ratio_min),
      double(r.ratio_min_after_warmup), double(r.ratio_max), double(r.ratio_mean_last_s),
      double(r.ratio_min_after_event), double(r.max_step), r.s_below_0995_after_event,
      r.s_to_098_after_event, r.depth_min, r.depth_max);
}

static void Invariants(const char* name, const SimResult& r) {
  const SpeedFollowParams& p = kSpeedFollowDefaults;
  const float slew = std::max(p.slew_down, p.slew_up);
  char n[96];
  std::snprintf(n, sizeof(n), "%s ratio_max<=1", name);
  CHECK_TUNED(r.ratio_max <= 1.0f, n, "ratio_max=%.6f", double(r.ratio_max));
  std::snprintf(n, sizeof(n), "%s ratio>=floor", name);
  CHECK_TUNED(r.ratio_min >= p.floor, n, "ratio_min=%.6f", double(r.ratio_min));
  // A float step can exceed the slew by the rounding of the subtraction: 1e-6 margin.
  std::snprintf(n, sizeof(n), "%s max_step<=slew", name);
  CHECK_TUNED(r.max_step <= slew + 1e-6f, n, "max_step=%.7f slew=%.7f", double(r.max_step), double(slew));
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
  CHECK_TUNED(p.on.ratio_min_after_warmup >= 0.98f, n, "on=%.4f", double(p.on.ratio_min_after_warmup));
  std::snprintf(n, sizeof(n), "%s blocked_on<=off+5.4", name);
  CHECK_TUNED(p.on.blocked_ms <= p.off.blocked_ms + 5.4, n, "on=%.2f off=%.2f", p.on.blocked_ms,
              p.off.blocked_ms);
  if (silence_pins) {
    std::snprintf(n, sizeof(n), "%s silence_on==0", name);
    CHECK_TUNED(p.on.silence_after_warmup == 0, n, "on=%llu",
                (unsigned long long)p.on.silence_after_warmup);
    std::snprintf(n, sizeof(n), "%s silence_off>0", name);
    CHECK_TUNED(p.off.silence_after_warmup > 0, n, "off=%llu",
                (unsigned long long)p.off.silence_after_warmup);
  }
}

static void PinS2(const char* name, SimSetup s, bool relaxed) {
  s.fps = 50;
  const Pair p = RunPair(name, s);
  char n[96];
  if (!relaxed) {
    std::snprintf(n, sizeof(n), "%s silence_on==0", name);
    CHECK_TUNED(p.on.silence_after_warmup == 0, n, "on=%llu",
                (unsigned long long)p.on.silence_after_warmup);
  } else {
    std::snprintf(n, sizeof(n), "%s silence_on<=0.1*off", name);
    CHECK_TUNED(double(p.on.silence_after_warmup) <= 0.1 * double(p.off.silence_after_warmup), n,
                "on=%llu off=%llu", (unsigned long long)p.on.silence_after_warmup,
                (unsigned long long)p.off.silence_after_warmup);
    std::snprintf(n, sizeof(n), "%s blocked_on<=off+16.7", name);
    CHECK_TUNED(p.on.blocked_ms <= p.off.blocked_ms + 16.7, n, "on=%.2f off=%.2f", p.on.blocked_ms,
                p.off.blocked_ms);
  }
  std::snprintf(n, sizeof(n), "%s |ratio_mean_last_s-50/60|<=0.01", name);
  CHECK_TUNED(std::fabs(double(p.on.ratio_mean_last_s) - 50.0 / 60.0) <= 0.01, n, "on=%.5f",
              double(p.on.ratio_mean_last_s));
  std::snprintf(n, sizeof(n), "%s fps_on>=off-0.05", name);
  CHECK_TUNED(p.on.achieved_fps >= p.off.achieved_fps - 0.05, n, "on=%.4f off=%.4f", p.on.achieved_fps,
              p.off.achieved_fps);
  std::snprintf(n, sizeof(n), "%s silence_off>1000", name);
  CHECK_TUNED(p.off.silence > 1000, n, "off=%llu", (unsigned long long)p.off.silence);
}

static void TestSimPins() {
  SimSetup base;  // queue 8, device 480, 60 s, warm-up 5 s

  // S1: full speed and just under it.
  SimSetup s1 = base;
  s1.fps = 60;
  PinS1("S1 60", s1, false);
  s1.fps = 59.9;
  PinS1("S1 59.9", s1, true);

  // S2: a sustained 50 fps.
  PinS2("S2", base, false);

  // S3: 24 fps, below the floor's speed.
  {
    SimSetup s = base;
    s.fps = 24;
    const Pair p = RunPair("S3", s);
    CHECK_TUNED(p.on.ratio_min_after_warmup == kSpeedFollowDefaults.floor, "S3 ratio_min==floor",
                "on=%.6f", double(p.on.ratio_min_after_warmup));
    CHECK_TUNED(p.on.silence > 0 && p.on.silence < p.off.silence, "S3 0<silence_on<off",
                "on=%llu off=%llu", (unsigned long long)p.on.silence, (unsigned long long)p.off.silence);
  }

  // S4: 50 -> 60 at 30 s.
  {
    SimSetup s = base;
    s.fps = 50;
    s.event = SimEvent::kStep;
    s.event_s = 30;
    s.fps_after = 60;
    const Pair p = RunPair("S4", s);
    CHECK_TUNED(p.on.blocked_ms <= p.off.blocked_ms + 16.7, "S4 blocked_on<=off+16.7", "on=%.2f off=%.2f",
                p.on.blocked_ms, p.off.blocked_ms);
    CHECK_TUNED(p.on.s_to_098_after_event >= 0.0 && p.on.s_to_098_after_event <= 2.0,
                "S4 ratio>=0.98 within 2 s", "s_to_098=%.3f", p.on.s_to_098_after_event);
  }

  // S6: a 1 s stall at full speed.
  {
    SimSetup s = base;
    s.fps = 60;
    s.event = SimEvent::kGap;
    s.event_s = 30;
    s.gap_s = 1;
    const Pair p = RunPair("S6", s);
    CHECK_TUNED(p.on.ratio_min_after_event >= 0.98f, "S6 ratio_min_after_event>=0.98", "on=%.4f",
                double(p.on.ratio_min_after_event));
    CHECK_TUNED(p.on.s_below_0995_after_event >= 0.0 && p.on.s_below_0995_after_event <= 3.0,
                "S6 s_below_0995<=3", "on=%.3f", p.on.s_below_0995_after_event);
    CHECK_TUNED(p.on.silence_after_event_2s <= p.off.silence_after_event_2s, "S6 silence_ev2s_on<=off",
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
    CHECK_TUNED(double(p.on.silence_after_event_2s) <= 0.25 * double(p.off.silence_after_event_2s),
                "S7 silence_ev2s_on<=0.25*off", "on=%llu off=%llu",
                (unsigned long long)p.on.silence_after_event_2s,
                (unsigned long long)p.off.silence_after_event_2s);
  }

  // S5: other device periods and queue sizes.
  {
    SimSetup s = base;
    s.device_frames = 1024;
    s.fps = 60;
    PinS1("S5 dev1024 S1 60", s, false);
    PinS2("S5 dev1024 S2", s, false);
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

int main() {
  TestGrantPattern();
  TestRateWarmup();
  TestRateSteady();
  TestRateHandDerived();
  TestRateGap();
  TestRateReset();
  TestRateNeverNegative();
  TestFollowRate();
  TestFollowDepthTerm();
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
  std::printf("TUNED: %d of %d pins pass (not counted)\n", g_tuned_pass, g_tuned);
  if (g_failures) {
    std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures);
    return 1;
  }
  std::printf("PASSED: %d checks, 0 failures\n", g_checks);
  return 0;
}
