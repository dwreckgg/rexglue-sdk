// Host test for the unlocked frame rate's pure units (rex/gpu/unlocked/): the rate choice and stand-down
// names (mode.h), draw pairing by constants (pairing.h), the prediction maths (predict_math.h) and pacing
// (pacing.h). Built and run by run_unlocked_test.bat. Made-up numbers only (no values from a run log).
//
// CASE prints "CASE <name>" and labels every later check; a failing CHECK prints
// "FAIL <file>:<line>: [<case>] <expr>". With UNLOCKED_TEST_PASS_LINES=1 a passing CHECK prints
// "PASS <file>:<line>: [<case>] <expr>" (used to list every check of a run). The summary line carries the check and failure
// counts; any failure exits 1. Each case names in a comment the wrong version it excludes (NOT ...).
// Float fixtures avoid identity operands (no 1.0 factor, no +-0.0 addend) except the labelled t == 0 cases;
// bit-pattern results are compared as uint32_t.

#define _CRT_SECURE_NO_WARNINGS  // std::getenv
#define REX_UNLOCKED_HOST_TEST 1

#include <rex/gpu/unlocked/budget_guard.h>
#include <rex/gpu/unlocked/const_copies.h>
#include <rex/gpu/unlocked/gpu_time.h>
#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/pacing.h>
#include <rex/gpu/unlocked/pairing.h>
#include <rex/gpu/unlocked/pass_rules.h>
#include <rex/gpu/unlocked/predict_math.h>
#include <rex/gpu/unlocked/reclaim.h>
#include <rex/gpu/unlocked/scene.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <limits>
#include <vector>

#ifdef _WIN32
// A crashing mutant must end the process, not wait on an error dialog.
extern "C" __declspec(dllimport) unsigned int __stdcall SetErrorMode(unsigned int mode);
#endif

static int g_failures = 0;
static int g_checks = 0;
static const char* g_case = "";
static bool g_pass_lines = false;

#define CASE(name)                      \
  do {                                  \
    g_case = name;                      \
    std::printf("CASE %s\n", g_case);   \
    std::fflush(stdout);                \
  } while (0)

#define CHECK(...)                                                                    \
  do {                                                                                \
    ++g_checks;                                                                       \
    if (!(__VA_ARGS__)) {                                                             \
      std::printf("FAIL %s:%d: [%s] %s\n", __FILE__, __LINE__, g_case, #__VA_ARGS__); \
      std::fflush(stdout);                                                            \
      ++g_failures;                                                                   \
    } else if (g_pass_lines) {                                                        \
      std::printf("PASS %s:%d: [%s] %s\n", __FILE__, __LINE__, g_case, #__VA_ARGS__); \
    }                                                                                 \
  } while (0)

using namespace rex::gpu::unlocked;

namespace {

uint32_t Bits(float f) { return std::bit_cast<uint32_t>(f); }
float FromBits(uint32_t b) { return std::bit_cast<float>(b); }
bool Eq(const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; }
const float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();
const uint32_t N = kNoPartner;

// ---------------------------------------------------------------------------------------------------------------
// mode.h

void RateOff(const char* name, int32_t v) {
  CASE(name);
  const RateChoice c = ChooseRate(v);
  CHECK(c.rate == Rate::k60);
  CHECK(!c.offered);
}

void TestChooseRate() {
  // Excludes "any value above 60 turns it on" (240, 119, 121, 61) and ">= 120" (240).
  CASE("rate.120");
  {
    const RateChoice c = ChooseRate(120);
    CHECK(c.rate == Rate::k120);
    CHECK(c.offered);
  }
  CASE("rate.60");
  {
    const RateChoice c = ChooseRate(60);
    CHECK(c.rate == Rate::k60);
    CHECK(c.offered);
  }
  CASE("rate.240");
  {
    const RateChoice c = ChooseRate(240);
    CHECK(c.rate == Rate::k240);
    CHECK(c.offered);
    CHECK(TargetExtraPasses(c.rate) == 3u);
  }
  CASE("rate.0");
  {
    const RateChoice c = ChooseRate(0);
    CHECK(c.rate == Rate::kUnlocked);
    CHECK(c.offered);
    CHECK(TargetExtraPasses(c.rate) == 3u);
  }
  CHECK(TargetExtraPasses(Rate::k60) == 0u);
  CHECK(TargetExtraPasses(Rate::k120) == 1u);
  RateOff("rate.-1", -1);
  RateOff("rate.119", 119);
  RateOff("rate.121", 121);
  RateOff("rate.61", 61);
}

void TestStandDownName() {
  CASE("standdown.count");
  // The count is pinned: a new enumerator moves kPassFailed's value or needs the count changed.
  CHECK(kStandDownCount == 14);
  CHECK(uint32_t(StandDown::kPassFailed) + 1 == kStandDownCount);

  CASE("standdown.names");  // the csv's action texts (brief R1), in enumerator order
  CHECK(Eq(StandDownName(StandDown::kNone), "none"));
  CHECK(Eq(StandDownName(StandDown::kOff), "off"));
  CHECK(Eq(StandDownName(StandDown::kScene), "scene"));
  CHECK(Eq(StandDownName(StandDown::kNoEarlyPresent), "noearly"));
  CHECK(Eq(StandDownName(StandDown::kCacheClear), "cacheclear"));
  CHECK(Eq(StandDownName(StandDown::kAsyncShaders), "async"));
  CHECK(Eq(StandDownName(StandDown::kPrefetch), "prefetch"));
  CHECK(Eq(StandDownName(StandDown::kPresentVsync), "vsync"));
  CHECK(Eq(StandDownName(StandDown::kNoHeadroom), "noheadroom"));
  CHECK(Eq(StandDownName(StandDown::kNoPrevTick), "noprev"));
  CHECK(Eq(StandDownName(StandDown::kNoCamera), "nocamera"));
  CHECK(Eq(StandDownName(StandDown::kCut), "cut"));
  CHECK(Eq(StandDownName(StandDown::kLate), "late"));
  CHECK(Eq(StandDownName(StandDown::kPassFailed), "passfailed"));

  CASE("standdown.unknown");  // an out-of-range value returns the fixed text "unknown"
  CHECK(Eq(kStandDownUnknown, "unknown"));
  CHECK(Eq(StandDownName(static_cast<StandDown>(kStandDownCount)), kStandDownUnknown));
  CHECK(Eq(StandDownName(static_cast<StandDown>(255)), kStandDownUnknown));

  CASE("standdown.distinct");
  {
    // Every one of the 14 is non-empty and differs from the out-of-range text (a new enumerator without a case
    // gets that text), and all 14 differ from each other.
    const char* unknown = StandDownName(static_cast<StandDown>(kStandDownCount));
    int nonempty = 0, differ_unknown = 0, distinct_pairs = 0;
    for (uint32_t i = 0; i < 14; ++i) {
      const char* a = StandDownName(static_cast<StandDown>(i));
      if (a != nullptr && a[0] != '\0') ++nonempty;
      if (!Eq(a, unknown)) ++differ_unknown;
      for (uint32_t j = i + 1; j < 14; ++j) {
        if (!Eq(a, StandDownName(static_cast<StandDown>(j)))) ++distinct_pairs;
      }
    }
    CHECK(nonempty == 14);
    CHECK(differ_unknown == 14);
    CHECK(distinct_pairs == 14 * 13 / 2);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Register storage for DrawConsts: 48 floats, c21-c24 then c50-c57, 4 components each. Unset components hold
// 0.75 on both sides, so they add nothing to a distance.

constexpr int C21 = 0;   // component 0 of c21
constexpr int C50 = 16;  // component 0 of c50 (register slot 4)
constexpr int C51 = 20;  // component 0 of c51 (slot 5)
constexpr int C57 = 44;  // component 0 of c57 (slot 11)
constexpr uint32_t kAll = 0x0FFFu;
constexpr uint32_t kAll28 = (1u << kPredRegCount) - 1u;
constexpr uint32_t kCamBits = 0x000Fu;
constexpr DrawKey kKeyA{0x1111222233334444ull, 0x5555666677778888ull, 4, 36};
constexpr DrawKey kKeyB{0x9999aaaabbbbccccull, 0xddddeeeeffff0000ull, 4, 48};

struct Regs {
  std::array<float, kPredFloatCount> v;
};

Regs Base() {
  Regs r;
  r.v.fill(0.75f);
  return r;
}

Regs At(int index, float x) {
  Regs r = Base();
  r.v[index] = x;
  return r;
}

Regs At2(int i0, float x0, int i1, float x1) {
  Regs r = Base();
  r.v[i0] = x0;
  r.v[i1] = x1;
  return r;
}

struct Tick {
  std::deque<Regs> store;  // deque: push_back keeps earlier records' pointers valid
  std::vector<DrawConsts> recs;
  void Add(const Regs& r, uint32_t used = kAll, const DrawKey& key = kKeyA) {
    store.push_back(r);
    recs.push_back(DrawConsts{key, store.back().v.data(), used});
  }
};

std::vector<uint32_t> Pair(const Tick& cur, const Tick& prev) {
  std::vector<uint32_t> out(7, 12345u);  // old contents and size must be ignored
  PairByConstants(cur.recs, prev.recs, out);
  return out;
}

std::vector<uint32_t> Identity(uint32_t n) {
  std::vector<uint32_t> v(n);
  for (uint32_t i = 0; i < n; ++i) v[i] = i;
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
// RegsDistance

void TestRegsDistance() {
  CASE("regs.sum");  // NOT 0.5 (a maximum)
  {
    Regs a = Base(), b = Base();
    a.v[C21 + 1] = 1.25f;
    b.v[C21 + 1] = 1.75f;
    a.v[C50 + 2] = 2.5f;
    b.v[C50 + 2] = 2.25f;
    const DrawConsts da{kKeyA, a.v.data(), kAll}, db{kKeyA, b.v.data(), kAll};
    CHECK(RegsDistance(da, db) == 0.75);
  }
  CASE("regs.one_side");  // c50 used on one side only -> 0.5, NOT 0.75 (an OR of the masks)
  {
    Regs a = Base(), b = Base();
    a.v[C21 + 1] = 1.25f;
    b.v[C21 + 1] = 1.75f;
    a.v[C50 + 2] = 2.5f;
    b.v[C50 + 2] = 2.25f;
    const DrawConsts da{kKeyA, a.v.data(), kAll}, db{kKeyA, b.v.data(), uint16_t(kAll & ~(1u << 4))};
    CHECK(RegsDistance(da, db) == 0.5);
  }
  CASE("regs.nan");  // NaN in c21 component 1 -> that component adds nothing: 0.75, NOT 0.25 (register dropped)
  {
    Regs a = Base(), b = Base();
    a.v[C21 + 0] = 1.25f;
    b.v[C21 + 0] = 1.75f;
    a.v[C21 + 1] = kNaN;
    b.v[C21 + 1] = 1.5f;
    a.v[C50 + 0] = 2.5f;
    b.v[C50 + 0] = 2.25f;
    const DrawConsts da{kKeyA, a.v.data(), kAll}, db{kKeyA, b.v.data(), kAll};
    CHECK(RegsDistance(da, db) == 0.75);
  }
  CASE("regs.inf");  // +infinity on one side adds nothing: 0.25, NOT infinity (isnan in place of !isfinite)
  {
    Regs a = Base(), b = Base();
    a.v[C50 + 1] = kInf;
    b.v[C50 + 1] = 1.5f;
    a.v[C50 + 0] = 2.5f;
    b.v[C50 + 0] = 2.25f;
    const DrawConsts da{kKeyA, a.v.data(), kAll}, db{kKeyA, b.v.data(), kAll};
    CHECK(RegsDistance(da, db) == 0.25);
  }
  CASE("regs.unused_slot");  // a register neither uses adds nothing: 0.25, NOT 2.25 (all 48 floats)
  {
    Regs a = Base(), b = Base();
    a.v[C57 + 0] = 0.5f;
    b.v[C57 + 0] = 2.5f;
    a.v[C50 + 0] = 2.5f;
    b.v[C50 + 0] = 2.25f;
    const uint16_t used = uint16_t(kAll & ~(1u << 11));
    const DrawConsts da{kKeyA, a.v.data(), used}, db{kKeyA, b.v.data(), used};
    CHECK(RegsDistance(da, db) == 0.25);
  }
  CASE("regs.last_reg");  // the last component of the last register (c57.w, float 47) counts: 0.25,
  {                       // NOT 0 (a loop that stops one register or one component short)
    Regs a = Base(), b = Base();
    a.v[47] = 2.5f;
    b.v[47] = 2.25f;
    const DrawConsts da{kKeyA, a.v.data(), kAll}, db{kKeyA, b.v.data(), kAll};
    CHECK(RegsDistance(da, db) == 0.25);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// PredictBits

void TestPredictBits() {
  CASE("predict.formula");  // 3 + 0.5 * (3 - 1) = 4, NOT p + t*(n-p) = 2, NOT n - t*(n-p) = 2
  CHECK(PredictBits(Bits(3.0f), Bits(1.0f), 0.5f) == Bits(4.0f));
  CASE("predict.formula2");  // 2.5 + 0.75 * (2.5 - 4.5) = 1, NOT 3 (p + t*(n-p)), NOT 4 (n - t*(n-p))
  CHECK(PredictBits(Bits(2.5f), Bits(4.5f), 0.75f) == Bits(1.0f));
  CASE("predict.t0_negzero");  // t == 0 branch case (labelled exception to the identity rule): the arithmetic
                               // gives +0.0; the branch keeps -0.0's bits. NOT "no t == 0 branch".
  CHECK(PredictBits(0x80000000u, Bits(-1.0f), 0.0f) == 0x80000000u);
  CASE("predict.t0_denormal");  // documents the branch under flush-to-zero; not a discriminator on this host
  CHECK(PredictBits(0x00000001u, Bits(1.5f), 0.0f) == 0x00000001u);
  CASE("predict.n_snan");  // signalling NaN n: the unguarded formula returns the quieted 0x7FC00001
  CHECK(PredictBits(0x7F800001u, Bits(1.5f), 0.5f) == 0x7F800001u);
  CASE("predict.p_nan");  // NaN p: the unguarded formula returns p's NaN
  CHECK(PredictBits(Bits(2.5f), 0x7FC12345u, 0.5f) == Bits(2.5f));
  CASE("predict.n_inf");  // n infinite: documents the rule (the unguarded formula gives the same infinity)
  CHECK(PredictBits(0x7F800000u, Bits(1.5f), 0.5f) == 0x7F800000u);
  CASE("predict.p_inf");  // p = -infinity: the unguarded formula gives +infinity
  CHECK(PredictBits(Bits(2.5f), 0xFF800000u, 0.5f) == Bits(2.5f));
  CASE("predict.overflow");  // 3e38 + 0.5 * 6e38 overflows: n's bits, NOT +infinity
  CHECK(PredictBits(Bits(3e38f), Bits(-3e38f), 0.5f) == Bits(3e38f));
}

// ---------------------------------------------------------------------------------------------------------------
// SelectCamera, CameraStep, IsCut

Regs Cam(float base) {
  Regs r = Base();
  for (int i = 0; i < 16; ++i) r.v[i] = base + 0.25f * float(i);
  return r;
}

bool SameBits(const float* a, const float* b) {
  for (int i = 0; i < 16; ++i) {
    if (Bits(a[i]) != Bits(b[i])) return false;
  }
  return true;
}

void TestSelectCamera() {
  const Regs A = Cam(1.5f), B = Cam(3.5f);
  CASE("camera.majority");  // B A A B A A B A: A on 5, B on 3 -> A, NOT B (record 0's value)
  {
    Tick t;
    for (const Regs* r : {&B, &A, &A, &B, &A, &A, &B, &A}) t.Add(*r);
    float out[16] = {};
    CHECK(SelectCamera(t.recs, out));
    CHECK(SameBits(out, A.v.data()));
  }
  CASE("camera.tie");  // A at 0, 5, 6, 7 and B at 1-4 -> A, NOT B (ties to the value whose last record is earlier)
  {
    Tick t;
    for (const Regs* r : {&A, &B, &B, &B, &B, &A, &A, &A}) t.Add(*r);
    float out[16] = {};
    CHECK(SelectCamera(t.recs, out));
    CHECK(SameBits(out, A.v.data()));
  }
  CASE("camera.partial_used");  // A x4; B x3 plus 2 B records using three of c21-c24 -> A, NOT B (5 if counted)
  {
    Tick t;
    for (int i = 0; i < 4; ++i) t.Add(A);
    for (int i = 0; i < 3; ++i) t.Add(B);
    for (int i = 0; i < 2; ++i) t.Add(B, uint16_t(kAll & ~0x8u));
    float out[16] = {};
    CHECK(SelectCamera(t.recs, out));
    CHECK(SameBits(out, A.v.data()));
  }
  CASE("camera.none");  // no record uses all four of c21-c24 -> false
  {
    Tick t;
    t.Add(A, 0x7);
    t.Add(A, 0xFF0);
    t.Add(B, 0);
    float out[16] = {};
    CHECK(!SelectCamera(t.recs, out));
  }
  CASE("camera.sign_of_zero");  // 3 x A(+0.0), 2 x A(-0.0), 4 x B -> B, NOT A (comparing as floats merges to 5)
  {
    Regs ap = A, an = A;
    ap.v[6] = 0.0f;
    an.v[6] = -0.0f;
    Tick t;
    for (int i = 0; i < 3; ++i) t.Add(ap);
    for (int i = 0; i < 2; ++i) t.Add(an);
    for (int i = 0; i < 4; ++i) t.Add(B);
    float out[16] = {};
    CHECK(SelectCamera(t.recs, out));
    CHECK(SameBits(out, B.v.data()));
  }
  CASE("camera.last_elem");  // 3 x A, 2 x A' (A with only element 15 changed), 4 x B -> B, NOT A (a compare that
  {                          // stops short of element 15 merges A and A' to 5)
    Regs a2 = A;
    a2.v[15] += 0.125f;
    Tick t;
    for (int i = 0; i < 3; ++i) t.Add(A);
    for (int i = 0; i < 2; ++i) t.Add(a2);
    for (int i = 0; i < 4; ++i) t.Add(B);
    float out[16] = {};
    CHECK(SelectCamera(t.recs, out));
    CHECK(SameBits(out, B.v.data()));
  }
  CASE("camera.owner_change");  // N-1: A on 0-4; N: C on 0-2, B (A moved 0.125) on 3-7 -> B, step 0.125
  {
    Regs b = A;
    b.v[5] += 0.125f;
    const Regs C = Cam(5.5f);
    Tick prev, cur;
    for (int i = 0; i < 5; ++i) prev.Add(A);
    for (int i = 0; i < 3; ++i) cur.Add(C);
    for (int i = 0; i < 5; ++i) cur.Add(b);
    float on[16] = {}, op[16] = {};
    CHECK(SelectCamera(cur.recs, on));
    CHECK(SelectCamera(prev.recs, op));
    CHECK(SameBits(on, b.v.data()));  // NOT C (record 0's value)
    CHECK(SameBits(op, A.v.data()));
    CHECK(CameraStep(on, op) == 0.125f);
  }
}

void TestCameraStep() {
  const Regs P = Cam(1.5f);
  CASE("camstep.max");  // changes of -0.25 and +0.125 -> 0.25, NOT 0.375 (sum), 0.2795 (root of squares),
                        // 0.125 (no absolute value)
  {
    Regs n = P;
    n.v[3] -= 0.25f;
    n.v[9] += 0.125f;
    CHECK(CameraStep(n.v.data(), P.v.data()) == 0.25f);
  }
  CASE("camstep.nan");  // a NaN element -> +infinity, and IsCut then true
  {
    Regs n = P;
    n.v[7] = kNaN;
    const float s = CameraStep(n.v.data(), P.v.data());
    CHECK(std::isinf(s) && s > 0.0f);
    CHECK(IsCut(s, 2.0f));
  }
  CASE("camstep.nan_p");  // the NaN on the other side
  {
    Regs p = P;
    p.v[12] = kNaN;
    const float s = CameraStep(P.v.data(), p.v.data());
    CHECK(std::isinf(s) && s > 0.0f);
  }
  CASE("camstep.last");  // only element 15 moved by 0.25 -> 0.25, NOT 0 (a loop that stops at element 14)
  {
    Regs n = P;
    n.v[15] += 0.25f;
    CHECK(CameraStep(n.v.data(), P.v.data()) == 0.25f);
  }
  CASE("camstep.same");  // equal values -> 0
  CHECK(CameraStep(P.v.data(), P.v.data()) == 0.0f);
}

void TestIsCut() {
  CASE("iscut.equal");  // NOT >=
  CHECK(!IsCut(2.0f, 2.0f));
  CASE("iscut.above");
  CHECK(IsCut(2.0001f, 2.0f));
  CASE("iscut.next");  // one float above: NOT "> nextafter(threshold)"
  CHECK(IsCut(std::nextafter(2.0f, kInf), 2.0f));
  CASE("iscut.below");
  CHECK(!IsCut(1.5f, 2.0f));
}

// ---------------------------------------------------------------------------------------------------------------
// DrawStep

float Step(const Regs& n, uint32_t nu, const Regs& p, uint32_t pu) {
  const DrawConsts dn{kKeyA, n.v.data(), nu}, dp{kKeyA, p.v.data(), pu};
  return DrawStep(dn, dp);
}

void TestDrawStep() {
  CASE("drawstep.ratio");  // |n| = 4, |n - p| = 2 -> 0.5
  CHECK(Step(At(C50, 4.0f), kAll, At(C50, 2.0f), kAll) == 0.5f);
  CASE("drawstep.floor");  // |n| = 0.5, |n - p| = 0.25 -> 0.25, NOT 0.5 (no max(1, .) floor)
  CHECK(Step(At(C50, 0.5f), kAll, At(C50, 0.25f), kAll) == 0.25f);
  CASE("drawstep.negative_n");  // n = -4, p = -2 -> 0.5, NOT 2 (|n| not taken)
  CHECK(Step(At(C50, -4.0f), kAll, At(C50, -2.0f), kAll) == 0.5f);
  CASE("drawstep.max_not_sum");  // comp 0: 2/4 = 0.5, comp 1: 0.25/1 = 0.25 -> 0.5, NOT 0.75 (sum)
  CHECK(Step(At2(C50, 4.0f, C50 + 1, 0.5f), kAll, At2(C50, 2.0f, C50 + 1, 0.25f), kAll) == 0.5f);
  CASE("drawstep.one_side");  // c51 used by n only is ignored: 0.5/4 = 0.125, NOT 4/6 (an OR of the masks)
  CHECK(Step(At2(C50, 4.0f, C51, 6.0f), uint16_t((1u << 4) | (1u << 5)), At2(C50, 3.5f, C51, 2.0f),
             uint16_t(1u << 4)) == 0.125f);
  CASE("drawstep.none_shared");  // no register both use -> 0
  CHECK(Step(At(C50, 4.0f), uint16_t(1u << 4), At(C50, 2.0f), uint16_t(1u << 5)) == 0.0f);
  CASE("drawstep.nonfinite_n");  // a NaN component of a register both use -> +infinity (brief R3)
  {
    const float s = Step(At2(C50, kNaN, C50 + 1, 2.5f), kAll, At2(C50, 1.5f, C50 + 1, 2.25f), kAll);
    CHECK(std::isinf(s) && s > 0.0f);
  }
  CASE("drawstep.nonfinite_p");  // an infinite component on the p side -> +infinity
  {
    const float s = Step(At2(C50, 1.5f, C50 + 1, 2.5f), kAll, At2(C50, 1.75f, C50 + 1, kInf), kAll);
    CHECK(std::isinf(s) && s > 0.0f);
  }
  CASE("drawstep.last_comp");  // only c50.w (n 4, p 2) -> 0.5, NOT 0 (a loop that stops one component short)
  CHECK(Step(At(C50 + 3, 4.0f), kAll, At(C50 + 3, 2.0f), kAll) == 0.5f);
  CASE("drawstep.last_reg");  // only c57.x (n 4, p 2) -> 0.5, NOT 0 (a loop that stops one register short)
  CHECK(Step(At(C57, 4.0f), kAll, At(C57, 2.0f), kAll) == 0.5f);
  CASE("drawstep.inf_n");  // +infinity on the n side -> +infinity, NOT a finite step (isnan in place of
  {                        // !isfinite: inf / max(1, inf) is NaN and would be skipped)
    const float s = Step(At2(C50, kInf, C50 + 1, 2.5f), kAll, At2(C50, 1.5f, C50 + 1, 2.25f), kAll);
    CHECK(std::isinf(s) && s > 0.0f);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// DampFor

void TestDampFor() {
  CASE("damp.reverse");  // pp 1.5, p 3.5, n 2.5: dot(-1, 2) < 0 -> damp
  {
    const float n[] = {2.5f}, p[] = {3.5f}, pp[] = {1.5f};
    CHECK(DampFor(n, p, pp, 1, 0.375) == 0.375);
  }
  CASE("damp.steady");  // pp 1.5, p 2.5, n 3.5 -> 1.0
  {
    const float n[] = {3.5f}, p[] = {2.5f}, pp[] = {1.5f};
    CHECK(DampFor(n, p, pp, 1, 0.375) == 1.0);
  }
  CASE("damp.shrink");  // pp 0.5, p 4.5, n 5.5: same direction, smaller step -> 1.0, NOT "damps when it shrinks"
  {
    const float n[] = {5.5f}, p[] = {4.5f}, pp[] = {0.5f};
    CHECK(DampFor(n, p, pp, 1, 0.375) == 1.0);
  }
  CASE("damp.zero_step");  // n == p: dot 0 -> 1.0, NOT damp (<= 0)
  {
    const float n[] = {2.5f}, p[] = {2.5f}, pp[] = {1.5f};
    CHECK(DampFor(n, p, pp, 1, 0.375) == 1.0);
  }
  CASE("damp.one");  // damp 1.0 on a reversing triple -> 1.0 (the spec's formula)
  {
    const float n[] = {2.5f}, p[] = {3.5f}, pp[] = {1.5f};
    CHECK(DampFor(n, p, pp, 1, 1.0) == 1.0);
  }
  CASE("damp.dot_neg");  // n-p (1, -3), p-pp (1, 1): dot -2 -> damp, NOT 1.0 (first component only)
  {
    const float n[] = {2.5f, -0.5f}, p[] = {1.5f, 2.5f}, pp[] = {0.5f, 1.5f};
    CHECK(DampFor(n, p, pp, 2, 0.375) == 0.375);
  }
  CASE("damp.dot_pos");  // n-p (3, -1), p-pp (1, 1): dot 2 -> 1.0, NOT damp (any component reversing)
  {
    const float n[] = {4.5f, 1.5f}, p[] = {1.5f, 2.5f}, pp[] = {0.5f, 1.5f};
    CHECK(DampFor(n, p, pp, 2, 0.375) == 1.0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// PairByConstants (values dyadic, so every distance sum is exact)

void TestPairing() {
  CASE("pair.constants");  // brief R5: the margin and the cap, pinned literally
  CHECK(kPairMargin == 0.5);
  CHECK(kPairGroupCap == 64);
  CHECK(kNoPartner == UINT32_MAX);

  CASE("pair.resize");  // partner_out is resized to cur.size(); old contents ignored
  {
    Tick cur, prev;
    for (int i = 0; i < 3; ++i) cur.Add(At(C50, 1.5f + float(i)), kAll, kKeyB);
    std::vector<uint32_t> out(7, 12345u);
    PairByConstants(cur.recs, prev.recs, out);
    CHECK(out.size() == 3);
  }
  CASE("pair.empty");
  {
    Tick cur, prev;
    prev.Add(At(C50, 1.5f));
    CHECK(Pair(cur, prev).empty());
  }
  CASE("pair.single");  // one record each side -> its occurrence partner
  {
    Tick cur, prev;
    cur.Add(At(C50, 1.5f));
    prev.Add(At(C50, 3.5f));
    CHECK(Pair(cur, prev) == std::vector<uint32_t>{0});
  }
  CASE("pair.absent_key");  // a cur key absent from prev -> kNoPartner
  {
    Tick cur, prev;
    cur.Add(At(C50, 1.5f), kAll, kKeyB);
    prev.Add(At(C50, 1.5f), kAll, kKeyA);
    CHECK(Pair(cur, prev) == std::vector<uint32_t>{N});
  }
  CASE("pair.1_cross");  // (1) two records whose constants cross -> {1, 0}, NOT occurrence {0, 1}
  {
    Tick cur, prev;
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, 3.5f));
    prev.Add(At(C50, 3.5f));
    prev.Add(At(C50, 1.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 0}));
  }
  CASE("pair.2_two_passes");  // (2) cur A B A B, prev B' A' B' A' -> {1, 0, 3, 2}; relies on the tie order's
                              // last key (lower prev index); NOT {3, 2, 1, 0}
  {
    Tick cur, prev;
    for (float x : {1.5f, 5.5f, 1.5f, 5.5f}) cur.Add(At(C50, x));
    for (float x : {5.75f, 1.75f, 5.75f, 1.75f}) prev.Add(At(C50, x));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 0, 3, 2}));
  }
  CASE("pair.3_camera_only");  // (3) c21-c24 equal on every record of a tick, moving between ticks -> occurrence
  {
    Tick cur, prev;
    cur.Add(At2(C21, 2.5f, C50, 1.5f));
    cur.Add(At2(C21, 2.5f, C50, 3.5f));
    prev.Add(At2(C21, 2.25f, C50, 1.5f));
    prev.Add(At2(C21, 2.25f, C50, 3.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1}));
  }
  CASE("pair.4_margin_reject");  // (4) (c50.x, c50.y): cur (1, 1), (2.5, 0.5); prev (5, 1), (1, 3):
  {                              // d00 4, d11 4, d01 2, d10 3 -> re-paired total 5 against 8 -> occurrence kept,
                                 // NOT {1, 0} (margin 0.625 or more)
    Tick cur, prev;
    cur.Add(At2(C50, 1.0f, C50 + 1, 1.0f));
    cur.Add(At2(C50, 2.5f, C50 + 1, 0.5f));
    prev.Add(At2(C50, 5.0f, C50 + 1, 1.0f));
    prev.Add(At2(C50, 1.0f, C50 + 1, 3.0f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1}));
  }
  CASE("pair.4_margin_accept");  // (4) cur (1.5, 1.5), (3.5, 0.5); prev (5.5, 1.5), (1.5, 2.5): d00 4, d11 4,
  {                              // d01 1, d10 3 -> 4 against 8 -> re-paired {1, 0}, NOT occurrence (margin <)
    Tick cur, prev;
    cur.Add(At2(C50, 1.5f, C50 + 1, 1.5f));
    cur.Add(At2(C50, 3.5f, C50 + 1, 0.5f));
    prev.Add(At2(C50, 5.5f, C50 + 1, 1.5f));
    prev.Add(At2(C50, 1.5f, C50 + 1, 2.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 0}));
  }
  CASE("pair.5_c21_only");  // (5) the records differ only in c21-c24 -> still re-paired {1, 0} (NOT from c50)
  {
    Tick cur, prev;
    cur.Add(At(C21, 1.5f));
    cur.Add(At(C21, 3.5f));
    prev.Add(At(C21, 3.5f));
    prev.Add(At(C21, 1.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 0}));
  }
  CASE("pair.6_unused_reg");  // (6) only c57 (used by neither) swaps -> occurrence, NOT {1, 0} (all 48 floats)
  {
    const uint16_t used = uint16_t(kAll & ~(1u << 11));
    Tick cur, prev;
    cur.Add(At(C57, 0.5f), used);
    cur.Add(At(C57, 2.5f), used);
    prev.Add(At(C57, 2.5f), used);
    prev.Add(At(C57, 0.5f), used);
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1}));
  }
  CASE("pair.7_unequal_counts");  // 3 against 2: surviving 2 match by nearest constants, new 3rd stays kNoPartner
  {
    Tick cur, prev;
    for (float x : {1.5f, 2.5f, 3.5f}) cur.Add(At(C50, x));
    for (float x : {1.5f, 2.5f}) prev.Add(At(C50, x));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1, N}));
  }
  CASE("pair.7b_other_key_kept");  // unequal group pairs surviving items while another key keeps its partner
  {
    Tick cur, prev;
    for (float x : {1.5f, 2.5f, 3.5f}) cur.Add(At(C50, x));
    cur.Add(At(C50, 4.5f), kAll, kKeyB);
    prev.Add(At(C50, 4.5f), kAll, kKeyB);
    for (float x : {1.5f, 2.5f}) prev.Add(At(C50, x));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 2, N, 0}));
  }
  CASE("pair.7c_unequal_frustum_drop");  // item 0 left frustum: cur {2.5, 3.5} vs prev {1.5, 2.5, 3.5} -> {1, 2}
  {
    Tick cur, prev;
    for (float x : {2.5f, 3.5f}) cur.Add(At(C50, x));
    for (float x : {1.5f, 2.5f, 3.5f}) prev.Add(At(C50, x));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 2}));
  }
  CASE("pair.7d_unequal_step_reject");  // unequal group rejects unrelated opposite-edge draws (step > kUnequalPairMaxStep)
  {
    Tick cur, prev;
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, 10.0f));
    cur.Add(At(C50, 100.0f));
    prev.Add(At(C50, 1.5f));
    prev.Add(At(C50, 500.0f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, N, N}));
  }
  CASE("pair.7e_unequal_nonfinite");  // non-finite component in unequal candidate is rejected
  {
    Tick cur, prev;
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, kNaN));
    cur.Add(At(C50, 2.5f));
    prev.Add(At(C50, 1.5f));
    prev.Add(At(C50, 2.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, N, 1}));
  }
  CASE("pair.7f_unequal_cap");  // unequal group within kUnequalPairGroupCap (e.g. 72 vs 71) pairs; >256 stays kNoPartner
  {
    Tick cur72, prev71;
    for (uint32_t i = 0; i < 72; ++i) cur72.Add(At(C50, 10.0f + float(i) * 5.0f));
    for (uint32_t i = 0; i < 71; ++i) prev71.Add(At(C50, 10.0f + float(i) * 5.0f));
    std::vector<uint32_t> want72(72, N);
    for (uint32_t i = 0; i < 71; ++i) want72[i] = i;
    CHECK(Pair(cur72, prev71) == want72);

    Tick cur, prev;
    for (uint32_t i = 0; i < kUnequalPairGroupCap + 1; ++i) cur.Add(At(C50, 1.5f + float(i)));
    for (uint32_t i = 0; i < kUnequalPairGroupCap; ++i) prev.Add(At(C50, 1.5f + float(i)));
    const std::vector<uint32_t> want(kUnequalPairGroupCap + 1, N);
    CHECK(Pair(cur, prev) == want);
  }
  CASE("pair.7i_equal_1in_1out_salvage");  // cn == pn: 1 exited on left + 1 entered on right -> surviving 4 keep true partners, new edge stays kNoPartner
  {
    Tick cur, prev;
    for (float x : {-20.0f, -10.0f, 0.0f, 10.0f, 20.0f}) prev.Add(At(C21, x));
    for (float x : {-9.9f, 0.1f, 10.1f, 20.1f, 30.1f}) cur.Add(At(C21, x));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{1, 2, 3, 4, N}));
  }
  CASE("pair.7g_unequal_used_mismatch");  // used == 0 or mismatched used mask is not paired in unequal group
  {
    const uint16_t other = uint16_t(kAll & ~(1u << 11));
    Tick cur, prev;
    cur.Add(At(C50, 1.5f), 0);
    cur.Add(At(C50, 2.5f), kAll);
    cur.Add(At(C50, 3.5f), other);
    prev.Add(At(C50, 1.5f), 0);
    prev.Add(At(C50, 2.5f), kAll);
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{N, 1, N}));
  }
  CASE("pair.7h_unequal_biolab_pan");  // 5 panning tubes + 1 newly entered tube + order swap -> surviving 5 pair cleanly
  {
    Tick cur, prev;
    // prev: 5 tubes at c21.x = 10, 20, 30, 40, 50
    for (float x : {10.0f, 20.0f, 30.0f, 40.0f, 50.0f}) prev.Add(At(C21, x));
    // cur: new tube at 0.0 enters, tubes pan by +0.25, and tubes 20 & 30 swap translucent sort order
    for (float x : {0.0f, 10.25f, 30.25f, 20.25f, 40.25f, 50.25f}) cur.Add(At(C21, x));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{N, 0, 2, 1, 3, 4}));
  }
  auto cap_case = [](uint32_t n, Tick& cur, Tick& prev) {
    // records 0 and 1 cross (c50.x 1.5 / 3.5); the other n - 2 hold one equal value in both ticks
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, 3.5f));
    prev.Add(At(C50, 3.5f));
    prev.Add(At(C50, 1.5f));
    for (uint32_t i = 2; i < n; ++i) {
      cur.Add(At(C50, 0.75f + 0.5f));
      prev.Add(At(C50, 0.75f + 0.5f));
    }
  };
  CASE("pair.8_cap_65");  // (8) 65 records -> occurrence, NOT the crossing re-paired (cap removed or > 65)
  {
    Tick cur, prev;
    cap_case(65, cur, prev);
    CHECK(cur.recs.size() == 65 && cur.recs.size() > kPairGroupCap);
    CHECK(Pair(cur, prev) == Identity(65));
  }
  CASE("pair.8b_cap_64");  // (8b) 64 records -> the crossing re-paired, NOT occurrence (cap >= 64)
  {
    Tick cur, prev;
    cap_case(64, cur, prev);
    CHECK(cur.recs.size() == kPairGroupCap);
    std::vector<uint32_t> want = Identity(64);
    want[0] = 1;
    want[1] = 0;
    CHECK(Pair(cur, prev) == want);
  }
  CASE("pair.9_masks_differ");  // (9) masks differ in c51, share c50, c50 crosses -> occurrence, NOT {1, 0}
  {
    const uint16_t mc = uint16_t((1u << 4) | (1u << 5)), mp = uint16_t(1u << 4);
    Tick cur, prev;
    cur.Add(At(C50, 1.5f), mc);
    cur.Add(At(C50, 3.5f), mc);
    prev.Add(At(C50, 3.5f), mp);
    prev.Add(At(C50, 1.5f), mp);
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1}));
  }
  CASE("pair.10_tie_own");  // (10) cur 3.5, 1.5; prev 0.5, 2.5 -> {0, 1}, NOT {1, 0} (tie without own preference)
  {
    Tick cur, prev;
    cur.Add(At(C50, 3.5f));
    cur.Add(At(C50, 1.5f));
    prev.Add(At(C50, 0.5f));
    prev.Add(At(C50, 2.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1}));
  }
  CASE("pair.r9_used0_keeps");  // R9: record 0 uses no predicted register; 1 and 2 cross -> {0, 2, 1}
  {
    Tick cur, prev;
    cur.Add(At(C50, 2.5f), 0);
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, 3.5f));
    prev.Add(At(C50, 2.5f), 0);
    prev.Add(At(C50, 3.5f));
    prev.Add(At(C50, 1.5f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 2, 1}));
  }
  CASE("pair.r9_slot_not_offered");  // R9: record 1's exact match is the used == 0 record's slot 0; that slot is
                                     // offered to no one -> {0, 2, 1}, NOT {0, 1, 1} (slot offered)
  {
    Tick cur, prev;
    cur.Add(At(C50, 2.5f), 0);
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, 3.5f));
    prev.Add(At(C50, 1.5f));
    prev.Add(At(C50, 3.5f));
    prev.Add(At(C50, 1.75f));
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 2, 1}));
  }
  CASE("pair.whole_rule");  // M2 item 5: three eligible, prev slot 2 has another mask; 0 and 1 cross ->
                            // occurrence (one eligible record gets no slot), NOT {1, 0, 2}
  {
    const uint16_t other = uint16_t(kAll & ~(1u << 11));
    Tick cur, prev;
    cur.Add(At(C50, 1.5f));
    cur.Add(At(C50, 3.5f));
    cur.Add(At(C50, 5.5f));
    prev.Add(At(C50, 3.5f));
    prev.Add(At(C50, 1.5f));
    prev.Add(At(C50, 5.5f), other);
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1, 2}));
  }
  CASE("pair.closure");  // M2 item 6: a 4-cycle 0->1->2->3->0 at distance 0 in which records 2 and 3's own
                         // partners have another mask (no own distance) -> occurrence, NOT {1, 2, 3, 0}
  {
    const uint16_t a = kAll, b = uint16_t(kAll & ~(1u << 11));
    Tick cur, prev;
    cur.Add(At(C50, 1.5f), a);
    cur.Add(At(C50, 3.5f), a);
    cur.Add(At(C50, 5.5f), b);
    cur.Add(At(C50, 7.5f), a);
    prev.Add(At(C50, 7.5f), a);
    prev.Add(At(C50, 1.5f), a);
    prev.Add(At(C50, 3.5f), a);
    prev.Add(At(C50, 5.5f), b);
    CHECK(Pair(cur, prev) == (std::vector<uint32_t>{0, 1, 2, 3}));
  }
  // The key is all four fields: two keys that differ in one field only are two groups. Each sub-case: cur
  // [K 1.5, K' 3.5], prev [K' 1.5, K 3.5] -> {1, 0}; NOT {0, 1} (the field left out of the key).
  auto key_case = [](const DrawKey& k2) {
    Tick cur, prev;
    cur.Add(At(C50, 1.5f), kAll, kKeyA);
    cur.Add(At(C50, 3.5f), kAll, k2);
    prev.Add(At(C50, 1.5f), kAll, k2);
    prev.Add(At(C50, 3.5f), kAll, kKeyA);
    return Pair(cur, prev);
  };
  CASE("pair.key_vs");
  CHECK(key_case(DrawKey{kKeyA.vs + 1, kKeyA.ps, kKeyA.primitive, kKeyA.index_count}) ==
        (std::vector<uint32_t>{1, 0}));
  CASE("pair.key_ps");
  CHECK(key_case(DrawKey{kKeyA.vs, kKeyA.ps + 1, kKeyA.primitive, kKeyA.index_count}) ==
        (std::vector<uint32_t>{1, 0}));
  CASE("pair.key_primitive");
  CHECK(key_case(DrawKey{kKeyA.vs, kKeyA.ps, kKeyA.primitive + 1, kKeyA.index_count}) ==
        (std::vector<uint32_t>{1, 0}));
  CASE("pair.key_index_count");
  CHECK(key_case(DrawKey{kKeyA.vs, kKeyA.ps, kKeyA.primitive, kKeyA.index_count + 1}) ==
        (std::vector<uint32_t>{1, 0}));
}

// ---------------------------------------------------------------------------------------------------------------
// pacing.h

void TestPacing() {
  const PaceLimits L{10'000'000};
  const int64_t R = 1'000'000;  // not 0, so "offset only" fails
  CASE("pace.halftick");
  CHECK(HalfTick(R, L) == R + 83'333);
  CASE("pace.latest");  // NOT qpc / 240 * 3 (124,998)
  CHECK(LatestShow(R, L) == R + 125'000);
  CASE("pace.before_half");  // one before HalfTick, pass complete -> kWait
  CHECK(AtCheck(R + 83'332, R, true, false, L) == PaceAction::kWait);
  CASE("pace.early_incomplete");
  CHECK(AtCheck(R + 10'000, R, false, false, L) == PaceAction::kWait);
  CASE("pace.at_half");  // HalfTick itself -> kPresent (NOT <=)
  CHECK(AtCheck(R + 83'333, R, true, false, L) == PaceAction::kPresent);
  CASE("pace.at_latest");  // LatestShow inclusive -> kPresent (NOT <)
  CHECK(AtCheck(R + 125'000, R, true, false, L) == PaceAction::kPresent);
  CASE("pace.window_incomplete");  // inside the window, pass not complete -> kWait
  CHECK(AtCheck(R + 100'000, R, false, false, L) == PaceAction::kWait);
  CASE("pace.after_latest");  // one after LatestShow -> kLate
  CHECK(AtCheck(R + 125'001, R, true, false, L) == PaceAction::kLate);
  CASE("pace.after_latest_incomplete");  // NOT kWait
  CHECK(AtCheck(R + 125'001, R, false, false, L) == PaceAction::kLate);
  CASE("pace.vblank");  // vblank_woke wins, over a complete pass too
  CHECK(AtCheck(R + 100'000, R, true, true, L) == PaceAction::kDrop);
  CHECK(AtCheck(R + 10'000, R, false, true, L) == PaceAction::kDrop);
  CHECK(AtCheck(R + 200'000, R, false, true, L) == PaceAction::kDrop);
}

void Feed(LateWindow& w, int count, bool made, bool late) {
  for (int i = 0; i < count; ++i) w.Note(made, late);
}

void TestLateWindow() {
  CASE("late.new");  // brief R4: a new window is allowed
  {
    LateWindow w(60, 6, 600);
    CHECK(w.Allowed());
  }
  CASE("late.5of60");  // 5 late of 60 -> allowed (NOT limit - 1)
  {
    LateWindow w(60, 6, 600);
    Feed(w, 5, true, true);
    Feed(w, 55, true, false);
    CHECK(w.Allowed());
  }
  CASE("late.6of60");  // allowed after the 59th, trips at the 6th late (the 60th call); NOT limit + 1
  {
    LateWindow w(60, 6, 600);
    Feed(w, 54, true, false);
    Feed(w, 5, true, true);
    CHECK(w.Allowed());
    w.Note(true, true);
    CHECK(!w.Allowed());
  }
  CASE("late.not_cumulative");  // 5 late, 60 clean, 1 late -> allowed (NOT a cumulative count)
  {
    LateWindow w(60, 6, 600);
    Feed(w, 5, true, true);
    Feed(w, 60, true, false);
    Feed(w, 1, true, true);
    CHECK(w.Allowed());
  }
  CASE("late.window_accept");  // C x4, L, C x55, L x5: the first L is the 61st-newest -> allowed (NOT window 61)
  {
    LateWindow w(60, 6, 600);
    Feed(w, 4, true, false);
    Feed(w, 1, true, true);
    Feed(w, 55, true, false);
    Feed(w, 5, true, true);
    CHECK(w.Allowed());
  }
  CASE("late.window_reject");  // C x5, L, C x54, L x5: the first L is the 60th-newest -> not allowed (NOT 59)
  {
    LateWindow w(60, 6, 600);
    Feed(w, 5, true, false);
    Feed(w, 1, true, true);
    Feed(w, 54, true, false);
    Feed(w, 5, true, true);
    CHECK(!w.Allowed());
  }
  CASE("late.unmade_ignored");  // brief R4: Note(false, x) ignores x -> 6 x Note(false, true) still allowed
  {
    LateWindow w(60, 6, 600);
    Feed(w, 6, false, true);
    CHECK(w.Allowed());
  }
  CASE("late.unmade_not_in_window");  // a tick with no pass does not enter the window (PLAN 645-646): 5 late made
  {                                   // ticks, 60 unmade, 1 late made -> the window (made ticks only) holds 6
                                      // late -> asserts NOT allowed. A window over all ticks would have pushed
                                      // the 5 early late ticks out and allowed it; w2 repeats with the unmade
                                      // ticks passing late = true (it must be ignored for them)
    LateWindow w(60, 6, 600);
    Feed(w, 5, true, true);
    Feed(w, 60, false, false);
    w.Note(true, true);
    CHECK(!w.Allowed());
    LateWindow w2(60, 6, 600);  // the same with the unmade ticks reporting late
    Feed(w2, 5, true, true);
    Feed(w2, 60, false, true);
    w2.Note(true, true);
    CHECK(!w2.Allowed());
  }
  CASE("late.hold_unmade");  // after the trip, 599 calls with no pass -> not allowed; the 600th -> allowed
  {                          // (NOT "only made ticks count the hold"; NOT hold 599 or 601)
    LateWindow w(60, 6, 600);
    Feed(w, 6, true, true);
    Feed(w, 599, false, false);
    CHECK(!w.Allowed());
    w.Note(false, false);
    CHECK(w.Allowed());
    w.Note(true, true);  // after the hold, 1 late -> allowed (the window was emptied)
    CHECK(w.Allowed());
  }
  CASE("late.hold_made_late");  // brief R4: made late calls during the hold neither enter the window nor
  {                             // restart the hold
    LateWindow w(60, 6, 600);
    Feed(w, 6, true, true);
    Feed(w, 599, true, true);
    CHECK(!w.Allowed());
    w.Note(true, true);
    CHECK(w.Allowed());
    Feed(w, 5, true, true);  // 5 more late: allowed only if the window is empty after the hold
    CHECK(w.Allowed());
  }
  CASE("late.reset_empties");  // brief R4: 5 late, Reset(), 1 late -> allowed (Reset empties the window)
  {
    LateWindow w(60, 6, 600);
    Feed(w, 5, true, true);
    w.Reset();
    w.Note(true, true);
    CHECK(w.Allowed());
  }
  CASE("late.reset_window_entries");  // Reset empties the window's entries too, not only its late count: 5 late,
  {                                   // Reset, 55 clean, 6 late -> trips at the 6th (NOT the old entries popped
                                      // later and taken off the new count)
    LateWindow w(60, 6, 600);
    Feed(w, 5, true, true);
    w.Reset();
    Feed(w, 55, true, false);
    Feed(w, 5, true, true);
    CHECK(w.Allowed());
    w.Note(true, true);
    CHECK(!w.Allowed());
  }
  CASE("late.hold_window_entries");  // the same after a hold: trip, 600 calls, 55 clean, 5 late -> allowed;
  {                                  // 1 more late -> not allowed
    LateWindow w(60, 6, 600);
    Feed(w, 6, true, true);
    Feed(w, 600, false, false);
    CHECK(w.Allowed());
    Feed(w, 55, true, false);
    Feed(w, 5, true, true);
    CHECK(w.Allowed());
    w.Note(true, true);
    CHECK(!w.Allowed());
  }
  CASE("late.reset_clears_trip");  // brief R4: a tripped (60, 6, 0) window, Reset() -> allowed
  {
    LateWindow w(60, 6, 0);
    Feed(w, 6, true, true);
    CHECK(!w.Allowed());
    w.Reset();
    CHECK(w.Allowed());
  }
  CASE("late.stage1_params");  // Stage 1's parameters, pinned literally and through LateWindow itself
  {
    CHECK(kStage1LateWindow == 60);
    CHECK(kStage1LateLimit == 6);
    CHECK(kStage1LateHold == 0);
    LateWindow a(kStage1LateWindow, kStage1LateLimit, kStage1LateHold);  // window accept edge (M5)
    Feed(a, 4, true, false);
    Feed(a, 1, true, true);
    Feed(a, 55, true, false);
    Feed(a, 5, true, true);
    CHECK(a.Allowed());
    LateWindow r(kStage1LateWindow, kStage1LateLimit, kStage1LateHold);  // window reject edge (M5)
    Feed(r, 5, true, false);
    Feed(r, 1, true, true);
    Feed(r, 54, true, false);
    Feed(r, 5, true, true);
    CHECK(!r.Allowed());
  }
  CASE("late.stage1");  // Stage 1's (60, 6, 0): stays not allowed until Reset(), whatever the calls
  {
    LateWindow w(kStage1LateWindow, kStage1LateLimit, kStage1LateHold);
    Feed(w, 6, true, true);
    CHECK(!w.Allowed());
    Feed(w, 1000, true, false);
    CHECK(!w.Allowed());
    Feed(w, 1000, false, false);
    CHECK(!w.Allowed());
    w.Reset();
    CHECK(w.Allowed());
    Feed(w, 5, true, true);  // the window starts empty after Reset
    CHECK(w.Allowed());
  }
}

// The scene gate (scene.h). Expected values from the rule (ledger V33 D-M8, plan Task 4 "Threads", design 4): a pass
// only when allows was read true at this swap and at the swap before; an equal frame stamp at the two reads is a
// stale word (false); the default is false. Never from running the code.
void TestSceneGate() {
  {
    CASE("scene.never_called");
    // "The default is false: a route that never calls it gets no pass": every swap reads the default word.
    // NOT: a default word with allows set and no stale test (mutant scene_never; either alone keeps this false).
    CHECK(!SceneGate(kSceneWordDefault, kSceneWordDefault));
  }
  {
    CASE("scene.stale_stamp");
    // "if the frame stamp read at this tick equals the one read at the tick before ... no pass": allows true at both
    // reads, stamp 5 both times. NOT: a gate on the two allows bits alone (mutant scene_stale).
    CHECK(!SceneGate(PackScene(true, 5), PackScene(true, 5)));
    // The same allows with stamps 5 then 6: true, so the false above is the stamp's doing.
    CHECK(SceneGate(PackScene(true, 6), PackScene(true, 5)));
  }
  {
    CASE("scene.two_ticks");
    // allows false at swap 1, true at 2 and 3: false at the first true read, true at the second.
    // NOT: a gate on this swap's allows only (mutant scene_prev).
    const uint64_t s1 = PackScene(false, 1);
    const uint64_t s2 = PackScene(true, 2);
    const uint64_t s3 = PackScene(true, 3);
    CHECK(!SceneGate(s2, s1));
    CHECK(SceneGate(s3, s2));
  }
  {
    CASE("scene.single_load");
    // The gate's inputs are whole packed words (allows and frame from one load). NOT: a word without allows in it
    // (mutant scene_pack: the first check goes false).
    CHECK(SceneGate(PackScene(true, 8), PackScene(true, 7)));
    CHECK(!SceneGate(PackScene(true, 8), PackScene(false, 8)));
    // Frames 0 and 0x80000000 differ only in the frame's top bit. NOT: a word packed in 32 bits, which loses that bit
    // and reads the two as one stale stamp (mutant scene_pack32).
    CHECK(SceneGate(PackScene(true, 0x80000000u), PackScene(true, 0)));
  }
  // Task 4 Step 10 fix round 1 (review A I1, ledger V70, s5check SDK-M1): the sticky kSceneFalseSeen. The word is
  // carried as the product carries it: Write = SetSceneAllows (SceneWrite on the current word), Read = ReadScene
  // (returns the word, leaves SceneReadClear(word)), the gate on (now, prev as read). Required: after a false is written
  // (seen or overtaken by a newer true before the read), the gate needs the next two reads true. Expected values from
  // that rule (the controller's model sdd/fr1_scene_model.py gives the same verdicts), never from running the code.
  uint64_t w = kSceneWordDefault, prev = kSceneWordDefault;
  auto write = [&w](bool allows, uint32_t frame) { w = SceneWrite(w, allows, frame); };
  auto read = [&w, &prev]() {
    const uint64_t now = w;
    w = SceneReadClear(w);
    const bool gate = SceneGate(now, prev);
    prev = now;
    return gate;
  };
  {
    CASE("fr1.scene_a");
    // read (true,1); write (false,2), write (true,3); read -> false. NOT: a newest-wins word (true: (true,3) after
    // (true,1)); a SceneWrite that drops old's bit; one that never sets it.
    write(true, 1);
    read();
    write(false, 2);
    write(true, 3);
    CHECK(!read());
  }
  {
    CASE("fr1.scene_b");
    // The next read after (a), a new (true,4): false (prev carried the bit: the first true read after the false).
    // NOT: a gate that tests only now's bit (SceneAllows on prev replaced by bit 0).
    write(true, 4);
    CHECK(!read());
  }
  {
    CASE("fr1.scene_c");
    // A further (true,5): true (the second true read after the false). NOT: a SceneReadClear that keeps the bit (the
    // gate stays false); a SceneWrite that ORs the new pack into the old word (its frame bits stay 7 = 3|4|5 at both
    // reads: a stale word).
    write(true, 5);
    CHECK(read());
  }
  {
    CASE("fr1.scene_d");
    // A fresh word: write (true,1), write (false,2) before any read. The read word is exactly PackScene(false,2) |
    // kSceneFalseSeen and the stored word after it exactly PackScene(false,2); gate false. Then (true,3) read false,
    // (true,4) read true. NOT: a SceneWrite that ORs into the old word (keeps allows and frame bits from (true,1)); one
    // that never sets the bit; a SceneReadClear that keeps it.
    w = kSceneWordDefault;
    prev = kSceneWordDefault;
    write(true, 1);
    write(false, 2);
    const uint64_t now = w;
    CHECK(now == (PackScene(false, 2) | kSceneFalseSeen));
    CHECK(!read());
    CHECK(w == PackScene(false, 2));
    write(true, 3);
    CHECK(!read());
    write(true, 4);
    CHECK(read());
  }
  {
    CASE("scene.mark_discontinuity");
    w = PackScene(true, 10);
    prev = w;  // swap 10 allowed
    w = SceneWrite(w, true, 11);
    w = SceneMarkDiscontinuity(w);  // mid-frame discontinuity on frame 11
    CHECK(!SceneAllows(w));
    CHECK((SceneReadClear(w) >> 1) == 11u);  // frame stamp preserved
    // Even if frame 12 writes allows=true before GPU reads, kSceneFalseSeen stays sticky:
    w = SceneWrite(w, true, 12);
    CHECK(!read());  // blocked on jump frame
    write(true, 13);
    CHECK(!read());  // prev carried kSceneFalseSeen
    write(true, 14);
    CHECK(read());   // resumes cleanly after two clean reads
  }
  {
    // pass_rules.h CarryAllowed (fix round 1, B3b m1, V70), kept beside the scene cases: carry only when the tick is not
    // malformed, not mixed and had no cache clear. Each input alone true gives false. NOT: a rule that ignores
    // malformed; one that ignores mixed; one that ignores cache_clear (the round-0 condition at UF 1404).
    CASE("fr1.carry_allowed");
    CHECK(CarryAllowed(false, false, false));
    CHECK(!CarryAllowed(true, false, false));
    CHECK(!CarryAllowed(false, true, false));
    CHECK(!CarryAllowed(false, false, true));
  }
  {
    // pass_rules.h PassBlockName (fix round 1, B-m1, s5check SDK-m6): every PassBlock besides kNone has a distinct
    // non-empty name. NOT: a table with an enumerator left to the default ("unknown"), or two blocks sharing a name.
    CASE("fr1.passblock_name");
    // Fix round 2 (S2): kPassBlockCount = kCount counts kNone plus the 16 real blocks; the sentinel kCount is not a
    // block and has no name. (Completeness of the names is also a static_assert in pass_rules.h.)
    CHECK(kPassBlockCount == 1 + 16);
    CHECK(Eq(PassBlockName(PassBlock::kCount), kPassBlockUnnamed));
    uint32_t named = 0, distinct = 0;
    for (uint32_t i = 1; i < kPassBlockCount; ++i) {
      const char* a = PassBlockName(PassBlock(i));
      if (a && a[0] && !Eq(a, "unknown") && !Eq(a, "none")) ++named;
      for (uint32_t j = i + 1; j < kPassBlockCount; ++j) {
        if (!Eq(a, PassBlockName(PassBlock(j)))) ++distinct;
      }
    }
    CHECK(named == 16);
    CHECK(distinct == 16 * 15 / 2);
    CHECK(Eq(PassBlockName(PassBlock::kNotKept), "not_kept"));
    CHECK(Eq(PassBlockName(PassBlock::kObjects), "objects"));
  }
}

// The capped frame-opening reclaims (reclaim.h). Expected values from the rule (ledger V36 M6, brief task-4b2 "Capped
// frame-opening reclaims"): each frame-indexed reclaim gets min(frame_completed, F_safe); F_safe is the last frame
// whose pass is complete or which had no pass; reclaim_deferred counts openings (once each) where the cap was below
// frame_completed; a reclaim with no frame value is skipped while F_safe < frame_completed. Never from running the code.
void TestReclaimCap() {
  {
    CASE("reclaim.cap_min");
    // min(frame_completed, F_safe). NOT: the reclaim handed frame_completed whatever the cap (mutant reclaim_nocap).
    CHECK(CappedReclaimFrame(10, 7) == 7);
    CHECK(CappedReclaimFrame(5, 7) == 5);
    CHECK(CappedReclaimFrame(10, kNoReclaimCap) == 10);
  }
  {
    CASE("reclaim.safe_frame");
    // A pass in flight whose first frame is 9: frames up to 8 had no pass or a complete one, so F_safe = 8.
    // NOT: F_safe = the pass's own first frame, which would release its pages (mutant reclaim_safe_off1).
    CHECK(SafeFrame(true, 9) == 8);
    // No pass in flight: no cap. NOT: a cap taken whether or not a pass is in flight (mutant reclaim_ignore_flight).
    CHECK(SafeFrame(false, 9) == kNoReclaimCap);
  }
  {
    CASE("reclaim.capped_test");
    // Skipped (and counted) only while F_safe < frame_completed. NOT: <= (mutant reclaim_capped_le), which would skip
    // the no-frame-value reclaim when the cap equals frame_completed and so holds nothing back.
    CHECK(ReclaimCapped(10, 7));
    CHECK(!ReclaimCapped(7, 7));
    CHECK(!ReclaimCapped(5, 7));
  }
  {
    CASE("reclaim.once_per_opening");
    // An opening asks four times (three frame-indexed reclaims and the skip test): counted once.
    // NOT: a count per reclaim call (mutant reclaim_count_each).
    OpeningCounter c;
    c.BeginOpening();
    for (int i = 0; i < 4; ++i) c.Note(true);
    CHECK(c.deferred == 1);
    c.BeginOpening();
    for (int i = 0; i < 4; ++i) c.Note(false);
    CHECK(c.deferred == 1);
    c.BeginOpening();
    c.Note(true);
    CHECK(c.deferred == 2);
  }
  {
    CASE("reclaim.no_pass_no_defer");
    // Stage (3) makes no pass: every reclaim gets frame_completed unchanged and nothing is deferred (brief:
    // "reclaim_deferred 0, and the base's reclaim timing unchanged"). NOT: mutant reclaim_ignore_flight.
    const uint64_t f = SafeFrame(false, 3);
    const uint64_t completed[3] = {0, 5, kNoReclaimCap - 1};
    for (uint64_t fc : completed) {
      CHECK(CappedReclaimFrame(fc, f) == fc);
      CHECK(!ReclaimCapped(fc, f));
    }
  }
}

// The base's release block as CheckSubmissionFence runs it at rate 120 (CP: return when the submission fence did not
// advance and no release is forced; return when HoldReclaim holds; else the reclaims run). True = the block ran.
bool ReleaseRuns(HoldMachine& m, bool advanced, bool tick_kept, uint32_t lists) {
  if (!advanced && !m.ForceRelease()) return false;
  if (m.HoldReclaim(tick_kept, lists)) return false;
  return true;
}

// The hold state machine (reclaim.h HoldMachine; Task 5 pre-flight A-M1, review A M1). Expected values from the rules
// as unlocked_frames.cpp ran them at 78abea71 (EndPassHold, HoldReclaim, ForceRelease, OnEndSubmission's clear,
// StartTick's hold part, PassInFlight), worked by hand. RED was taken against a stub whose every decision returns its
// type's default.
void TestHoldMachine() {
  {
    CASE("hold.mid_tick_no_release");
    // (a) The pass completes mid-tick while the kept tick has handed lists over: the hold ends with no release, and
    // the kept tick's own hold keeps the reclaims. NOT: HoldReclaim on pass_hold only (mutant H1), which releases the
    // kept tick's one-use descriptors; NOT: EndPassHold's condition inverted (mutant H3), which forces a release here.
    // A struct-level state: the unit does not reach it today (outside StartTick, pass_hold implies !tick_kept: CloseTick
    // starts the hold and unkeeps; a kept tick's StartTick ends the hold or unkeeps the tick). The reachable form (the
    // hold ends at StartTick with lists 0, then a list is handed over, then the fence advances) is pinned in
    // hold.release_once_consumed and hold.end_submission_clears.
    for (uint32_t lists : {1u, 2u}) {  // 1: the accept edge of lists > 0
      HoldMachine m;
      m.BeginHold();
      CHECK(m.pass_hold);
      CHECK(m.EndIfComplete([] { return true; }, true, lists));
      CHECK(!m.pass_hold);
      CHECK(!m.ForceRelease());
      CHECK(!ReleaseRuns(m, true, true, lists));
      CHECK(!ReleaseRuns(m, true, true, lists));
    }
  }
  {
    CASE("hold.unkept_one_release");
    // (b) The next tick is not kept: while the pass runs nothing is released (by force or by an advanced fence); once
    // it is seen complete, exactly one forced release runs. NOT: H3 (no release: 0); NOT: release_once never consumed
    // (mutant H4: 4 releases).
    HoldMachine m;
    m.BeginHold();
    CHECK(!m.EndIfComplete([] { return false; }, false, 0));
    CHECK(m.pass_hold);
    CHECK(!m.ForceRelease());
    CHECK(!ReleaseRuns(m, true, false, 0));
    CHECK(m.EndIfComplete([] { return true; }, false, 0));
    int released = 0;
    for (int i = 0; i < 4; ++i) released += ReleaseRuns(m, false, false, 0) ? 1 : 0;
    CHECK(released == 1);
  }
  {
    CASE("hold.release_once_consumed");
    // (c) A kept tick's StartTick ends the hold (pass already complete: no wait) before any list: one release. The
    // first HoldReclaim consumes it; the second holds (the kept tick). NOT: release_once never consumed (H4).
    HoldMachine m;
    m.BeginHold();
    int asked = 0;
    int waits = 0;
    const HoldStart r = m.StartKeptTick([&] { return ++asked > 0; }, [&] { return ++waits > 0; }, 0);
    CHECK(r == HoldStart::kEnded);
    CHECK(asked == 1 && waits == 0);
    CHECK(m.ForceRelease());
    CHECK(!m.HoldReclaim(true, 0));
    CHECK(!m.ForceRelease());
    CHECK(m.HoldReclaim(true, 0));
  }
  {
    CASE("hold.end_submission_clears");
    // (d) OnEndSubmission (a list of the recording tick goes to the GPU) clears the pending release: no forced block,
    // and an advanced fence is held by the kept tick. NOT: release_once not cleared there (mutant H2).
    HoldMachine m;
    m.BeginHold();
    CHECK(m.EndIfComplete([] { return true; }, true, 0));
    CHECK(m.ForceRelease());
    m.ListSubmitted();
    CHECK(!m.ForceRelease());
    CHECK(!ReleaseRuns(m, false, true, 1));
    CHECK(!ReleaseRuns(m, true, true, 1));
  }
  {
    CASE("hold.list_while_holding");
    // An unkept tick's list goes to the GPU while the earlier kept tick's pass is in flight: the hold stays and an
    // advanced fence is still held. NOT: ListSubmitted also ending the hold (mutant L1), which releases what the pass
    // reads.
    HoldMachine m;
    m.BeginHold();
    m.ListSubmitted();
    CHECK(m.pass_hold);
    CHECK(m.HoldReclaim(false, 0));
  }
  {
    CASE("hold.force_window");
    // (e) ForceRelease is true only between a hold's end (with no list of a kept tick handed over) and the release's
    // consumption; asking does not consume. NOT: ForceRelease true while holding, or after the consumption.
    HoldMachine m;
    CHECK(!m.ForceRelease());
    m.BeginHold();
    CHECK(!m.ForceRelease());
    m.EndHold(false, 0);
    CHECK(m.ForceRelease());
    CHECK(m.ForceRelease());
    CHECK(!m.HoldReclaim(false, 0));
    CHECK(!m.ForceRelease());
    m.BeginHold();
    m.EndHold(true, 3);
    CHECK(!m.ForceRelease());
  }
  {
    CASE("hold.wait_failed_keeps");
    // (f) Fix round 1 A-M5: a failed wait at a kept tick's StartTick keeps the hold, releases nothing and makes the
    // tick unkept (kWaitFailed: the unit counts wait_failed); the next kept tick waits again and a reached wait ends
    // it. NOT: the failed wait ends the hold (mutant H6).
    HoldMachine m;
    m.BeginHold();
    int asked = 0;
    int waits = 0;
    const HoldStart r = m.StartKeptTick([&] { return ++asked < 0; }, [&] { return ++waits < 0; }, 0);
    CHECK(r == HoldStart::kWaitFailed);
    CHECK(asked == 1 && waits == 1);
    CHECK(m.pass_hold);
    CHECK(!m.ForceRelease());
    CHECK(m.InFlight([] { return false; }));
    const HoldStart r2 = m.StartKeptTick([&] { return ++asked < 0; }, [&] { return ++waits > 0; }, 0);
    CHECK(r2 == HoldStart::kEnded);
    CHECK(asked == 2 && waits == 2);
    CHECK(!m.pass_hold);
    CHECK(m.ForceRelease());
  }
  {
    CASE("hold.start_no_hold");
    // StartTick with no hold: the fence is not asked, nothing waits, nothing is released. NOT: a release forced at
    // every kept tick's start.
    HoldMachine m;
    int asked = 0;
    int waits = 0;
    CHECK(m.StartKeptTick([&] { return ++asked > 0; }, [&] { return ++waits > 0; }, 0) == HoldStart::kNoHold);
    CHECK(asked == 0 && waits == 0);
    CHECK(!m.ForceRelease());
    CHECK(!m.pass_hold);
  }
  {
    CASE("hold.in_flight");
    // PassInFlight: a hold whose pass is not complete; with no hold the fence is not asked (the unit's test has side
    // effects). EndIfComplete likewise asks only while holding. NOT: in flight whatever the fence.
    HoldMachine m;
    int asked = 0;
    CHECK(!m.InFlight([&] { return ++asked < 0; }));
    CHECK(!m.EndIfComplete([&] { return ++asked > 0; }, false, 0));
    CHECK(asked == 0);
    CHECK(!m.ForceRelease());
    m.BeginHold();
    CHECK(m.InFlight([] { return false; }));
    CHECK(!m.InFlight([] { return true; }));
  }
  {
    CASE("hold.held_in_tick");
    // held_in_tick: release blocks HoldReclaim skips while the recording tick is kept and has handed a list over.
    // NOT: counted while kept with no list, or while only the pass holds (mutant H5 and its pass_hold form).
    HoldMachine m;
    CHECK(m.HoldReclaim(true, 0));
    CHECK(m.held_in_tick == 0);
    m.BeginHold();
    CHECK(m.HoldReclaim(false, 0));
    CHECK(m.HoldReclaim(false, 5));
    CHECK(m.held_in_tick == 0);
    CHECK(m.HoldReclaim(true, 1));
    CHECK(m.held_in_tick == 1);
    CHECK(m.HoldReclaim(true, 3));
    CHECK(m.held_in_tick == 2);
    HoldMachine n;  // the one forced release is not a skip, even met with a kept tick's list (struct rule; unreached)
    n.BeginHold();
    n.EndHold(false, 0);
    CHECK(!n.HoldReclaim(true, 2));
    CHECK(n.held_in_tick == 0);
  }
  {
    CASE("hold.abort_kept_tick");
    HoldMachine m;
    // Open kept tick aborted while its start-save fence is still in flight:
    m.release_once = true;  // e.g. StartKeptTick just ended an earlier hold
    m.AbortKeptTick();
    CHECK(m.pass_hold);
    CHECK(!m.release_once);
    CHECK(!m.ForceRelease());
    CHECK(m.HoldReclaim(false, 0));  // still held while fence incomplete
    CHECK(!m.EndIfComplete([] { return false; }, false, 0));
    CHECK(m.HoldReclaim(false, 0));
    // Fence finishes on a subsequent opening: releases exactly once.
    CHECK(m.EndIfComplete([] { return true; }, false, 0));
    CHECK(!m.pass_hold);
    CHECK(m.ForceRelease());
    CHECK(!m.HoldReclaim(false, 0));  // consumes the one forced release
    CHECK(!m.ForceRelease());
  }
}

// The predicted pass's pure decisions (pass_rules.h). Expected values from the rules (brief task-4b3b rev 2: m1's cap,
// M4's coverage, m3's order, the shot rule of real_<n>, the spike's replay-time union mx@9d961717:5724-5752), worked by
// hand from the fixtures; never from running the code.
void TestPassRules() {
  {
    CASE("pass.range_cap");
    // 256 MiB allowed, one byte past refused. NOT: a strict `<` (mutant cap_lt).
    CHECK(RangeBytesAllowed(kRangeCap));
    CHECK(!RangeBytesAllowed(kRangeCap + 1));
    CHECK(kRangeCap == 268435456ull);
  }
  {
    CASE("pass.merge");
    // Sorted: 0x1000+0x100, 0x1040+0x10 (inside), 0x1100+0x80 (touching: merged to 0x1000+0x180), 0x2000+0x100 (its
    // own, at offset 0x180), 0x3000+0 (empty, left out); 0x280 bytes. NOT: touching ranges kept apart (mutant
    // merge_no_touch: three ranges, the second at offset 0x100).
    std::vector<GuestRange> in = {{0x2000, 0x100}, {0x1000, 0x100}, {0x1100, 0x80}, {0x1040, 0x10}, {0x3000, 0}};
    std::vector<MergedRange> out;
    CHECK(MergeRanges(in, out) == 0x280);
    CHECK(out.size() == 2);
    CHECK(out.size() >= 1 && out[0].address == 0x1000 && out[0].length == 0x180);
    CHECK(out.size() >= 2 && out[1].offset == 0x180);
  }
  {
    CASE("pass.cover_ranges");
    // Start save 0x1000+0x180 (offset 0) and 0x2000+0x100 (offset 0x180). NOT: a range counted covered when only its
    // start lies inside (mutant cover_begin_only: 0x1170+0x20 ends at 0x1190, past 0x1180).
    const std::vector<MergedRange> start = {{0x1000, 0x180, 0}, {0x2000, 0x100, 0x180}};
    const std::vector<MergedRange> covered = {{0x1000, 0x80, 0}, {0x1100, 0x80, 0}, {0x2010, 0x10, 0}};
    const std::vector<MergedRange> one_out = {{0x1000, 0x80, 0}, {0x1170, 0x20, 0}};
    const std::vector<MergedRange> empty_start;
    const std::vector<MergedRange> need = {{0x1000, 0x10, 0}};
    CHECK(CountUncoveredRanges(start, covered) == 0);
    CHECK(CountUncoveredRanges(start, one_out) == 1);
    CHECK(CountUncoveredRanges(empty_start, need) == 1);  // the empty predecessor
    CHECK(StartOffsetFor(start, 0x2010, 0x10) == 0x190);
    CHECK(StartOffsetFor(start, 0x3000, 0x10) == kNotCovered);
  }
  {
    CASE("pass.cover_textures");
    // Start copies of (1,0), (1,1), (2,0). NOT: a match on the resource alone (mutant tex_resource_only: (2,1) found).
    const std::vector<TexKey> have = {{1, 0}, {1, 1}, {2, 0}};
    CHECK(CountMissingTextures(have, {{1, 1}, {2, 0}}) == 0);
    CHECK(CountMissingTextures(have, {{1, 1}, {3, 0}}) == 1);
    CHECK(CountMissingTextures(have, {{2, 1}}) == 1);
    CHECK(CountMissingTextures({}, {{1, 0}}) == 1);  // the empty predecessor
    // Fix round 1 (I2): the product's lookup. NOT: mutant tex_resource_only finds (2,1) at (2,0)'s index.
    CHECK(FindTexture(have, {2, 0}) == 2);
    CHECK(FindTexture(have, {2, 1}) == kNoTexture);
  }
  {
    CASE("pass.tex_union");
    // Fix round 1 (I1): N-1's (2,0), (3,0), then N-2's (1,0); N-2's (2,0) is already there. A destination of N-2 only
    // is covered. NOT: N-1 alone (mutant union_newer_only: two members, (1,0) missing).
    const std::vector<TexKey> newer = {{2, 0}, {3, 0}};
    const std::vector<TexKey> older = {{1, 0}, {2, 0}};
    std::vector<TexPick> out;
    UnionTextures(newer, older, out);
    CHECK(out.size() == 3);
    CHECK(out.size() >= 1 && out[0].newer && out[0].index == 0);
    CHECK(out.size() >= 3 && !out[2].newer && out[2].index == 0);
    std::vector<TexKey> keys;
    for (const TexPick& p : out) keys.push_back(p.newer ? newer[p.index] : older[p.index]);
    CHECK(CountMissingTextures(keys, {{1, 0}}) == 0);
  }
  {
    CASE("pass.fence_marks");
    // Fix round 1 (m2): a pass signals 1, its tick's successor's start save 2; with 1 complete the next pass may reuse
    // the pass's objects. NOT: the reuse test on the last signal (mutant reuse_last_signal).
    FenceMarks m;
    CHECK(m.Signal(true) == 1);
    CHECK(m.Signal(false) == 2);
    CHECK(m.last_pass == 1);
    CHECK(!PassReuseBlocked(m, 1));
    CHECK(PassReuseBlocked(m, 0));
  }
  {
    CASE("pass.block_order");
    // m3's order, the first true fact named. NOT: cache clear and malformed tested the other way (mutant order_swap).
    PassFacts none;
    CHECK(FirstBlock(none) == PassBlock::kNone);
    PassFacts scale;
    scale.scaled = true;
    CHECK(FirstBlock(scale) == PassBlock::kScale);
    PassFacts cc;
    cc.cache_clear = true;
    cc.malformed = true;
    CHECK(FirstBlock(cc) == PassBlock::kCacheClear);
    PassFacts stop;
    stop.not_kept = true;
    stop.stopped = true;
    CHECK(FirstBlock(stop) == PassBlock::kStopped);
    PassFacts cover;
    cover.range_cap = true;
    cover.start_save_missing = true;
    CHECK(FirstBlock(cover) == PassBlock::kStartSaveMissing);
    PassFacts rt;
    rt.no_start_save = true;
    rt.unmapped_rt = true;
    CHECK(FirstBlock(rt) == PassBlock::kUnmappedRt);
    CHECK(StandDownFor(PassBlock::kCacheClear) == StandDown::kCacheClear);
    CHECK(StandDownFor(PassBlock::kScale) == StandDown::kPassFailed);
    CHECK(StandDownFor(PassBlock::kNone) == StandDown::kNone);
  }
  {
    CASE("pass.shot_swap");
    // n listed, or n - 1 listed (real_<n>'s rule); swap 0 never matches UINT32_MAX. NOT: n - 1 ignored (mutant
    // shot_prev_off).
    const uint32_t shots[2] = {4075, 4190};
    const uint32_t wrap[1] = {UINT32_MAX};
    CHECK(ShotSwap(shots, 2, 4075));
    CHECK(ShotSwap(shots, 2, 4076));
    CHECK(!ShotSwap(shots, 2, 4077));
    CHECK(!ShotSwap(wrap, 1, 0));
  }
  {
    CASE("pass.replay_union");
    // Left out when the keep-time set holds it or the destination is a readback buffer now. NOT: the keep-time set
    // alone (mutant union_keep_only).
    CHECK(!DropAtReplay(false, false));
    CHECK(DropAtReplay(true, false));
    CHECK(DropAtReplay(false, true));
    CHECK(DropAtReplay(true, true));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// pass_rules.h, Task 5b: the `scaled` class (design sdd/task-5b-design.md 9(a) H1-H9). Expected values by hand.

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;

bool ScaledPiecesAre(const std::vector<ScaledPiece>& got, std::initializer_list<ScaledPiece> want) {
  if (got.size() != want.size()) return false;
  size_t i = 0;
  for (const ScaledPiece& w : want) {
    if (got[i].buffer != w.buffer || got[i].offset != w.offset || got[i].length != w.length) return false;
    ++i;
  }
  return true;
}

void TestScaledClass() {
  {
    CASE("scaled.span");
    // H1: 0x10000000 + 0x1000 at A 16 -> [0x100000000, 0x100010000). NOT: a 32-bit product (begin wraps to 0); Ensure's
    // end (s + L - 1) * A (0x10000FFF0, 16 bytes short). A 4 on a small range: the end alone separates.
    const ScaledBytes s = ScaledSpan(0x10000000u, 0x1000u, 16);
    CHECK(s.begin == 0x100000000ull);
    CHECK(s.end == 0x100010000ull);
    const ScaledBytes t = ScaledSpan(0x1000u, 0x10u, 4);
    CHECK(t.begin == 0x4000ull && t.end == 0x4040ull);
  }
  {
    CASE("scaled.buffer_count");
    // H2: (space - 1) >> 30. NOT: space >> 30 (2 at A 4, 8 at A 16; A 9 gives 4 either way, so A 4 and A 16 are the
    // separating values). A 1: no buffer.
    CHECK(ScaledBufferCount(4) == 1);
    CHECK(ScaledBufferCount(9) == 4);
    CHECK(ScaledBufferCount(16) == 7);
    CHECK(ScaledBufferCount(1) == 0);
    // Sizes min(2 GiB, space - b GiB); 0 for a buffer that does not exist.
    CHECK(ScaledBufferSize(3, 9) == kGiB + kGiB / 2);
    CHECK(ScaledBufferSize(0, 4) == 2 * kGiB);
    CHECK(ScaledBufferSize(1, 4) == 0);
    CHECK(ScaledBufferSize(6, 16) == 2 * kGiB);
    CHECK(ScaledBufferSize(7, 16) == 0);
  }
  {
    CASE("scaled.split");
    // H3: buffer min(S >> 30, count - 1) per piece. NOT: begin >> 30 without the min (buffer 1 at A 4, buffer 7 at
    // A 16: neither exists).
    std::vector<ScaledPiece> out;
    CHECK(SplitScaledSpan(0x50000000ull, 0x50010000ull, 4, out));
    CHECK(ScaledPiecesAre(out, {{0, 0x50000000ull, 0x10000ull}}));
    out.clear();
    // A 16, the last half gigabyte of the 8 GiB space: buffer 6 (6-8 GiB).
    CHECK(SplitScaledSpan(7 * kGiB + kGiB / 2, 8 * kGiB, 16, out));
    CHECK(ScaledPiecesAre(out, {{6, kGiB + kGiB / 2, kGiB / 2}}));
    out.clear();
    // A 9, [1.75 GiB, 3.25 GiB): buffer 1 to its end at 3 GiB, then buffer 3. NOT: one piece past buffer 1's end.
    CHECK(SplitScaledSpan(kGiB + 3 * kGiB / 4, 3 * kGiB + kGiB / 4, 9, out));
    CHECK(ScaledPiecesAre(out, {{1, 3 * kGiB / 4, kGiB + kGiB / 4}, {3, 0, kGiB / 4}}));
    out.clear();
    // A 9, [4.25 GiB, 4.5 GiB): buffer 3 (3-4.5 GiB), nothing past 4.5 GiB.
    CHECK(SplitScaledSpan(4 * kGiB + kGiB / 4, 4 * kGiB + kGiB / 2, 9, out));
    CHECK(ScaledPiecesAre(out, {{3, kGiB + kGiB / 4, kGiB / 4}}));
    out.clear();
    // A 16, the whole space: four pieces (0, 2, 4, 6), within the count + 1 bound.
    CHECK(SplitScaledSpan(0, 8 * kGiB, 16, out));
    CHECK(ScaledPiecesAre(out, {{0, 0, 2 * kGiB}, {2, 0, 2 * kGiB}, {4, 0, 2 * kGiB}, {6, 0, 2 * kGiB}}));
    out.clear();
    // Refusals: a span past the 4.5 GiB space (the structural bound), and A 1 (no buffer). An empty span is true.
    CHECK(!SplitScaledSpan(4 * kGiB + kGiB / 4, 4 * kGiB + 3 * kGiB / 4, 9, out));
    out.clear();
    CHECK(!SplitScaledSpan(0, 0x1000, 1, out));
    CHECK(SplitScaledSpan(0x1000, 0x1000, 4, out) && out.empty());
    // Mutant round survivor S1 (the empty-span return removed): an empty span is true at A 1 as well.
    CHECK(SplitScaledSpan(0x1000, 0x1000, 1, out) && out.empty());
    // A 2 (2x1): the cache's count is 0 ((1 GiB - 1) >> 30), yet it resolves through buffer 0 (its max index
    // count - 1 wraps, TCH 435-441, so every index is min(g, SIZE_MAX) = g = 0; Ensure makes it, TC 1143-1148), whose
    // size is the whole 1 GiB space. NOT: count 0 read as "no buffer" (a refusal at 2x1). A 3: count 1, buffer 0.
    CHECK(ScaledBufferCount(2) == 0 && ScaledBufferCount(3) == 1);
    CHECK(ScaledBufferSize(0, 2) == kGiB && ScaledBufferSize(0, 3) == kGiB + kGiB / 2 && ScaledBufferSize(1, 3) == 0);
    out.clear();
    CHECK(SplitScaledSpan(0x100, 0x200, 2, out));
    CHECK(ScaledPiecesAre(out, {{0, 0x100, 0x100}}));
    out.clear();
    CHECK(SplitScaledSpan(kGiB + kGiB / 4, kGiB + kGiB / 2, 3, out));
    CHECK(ScaledPiecesAre(out, {{0, kGiB + kGiB / 4, kGiB / 4}}));
    out.clear();
  }
  {
    CASE("scaled.start_offset");
    // H4: A x the unscaled packed offset. Start {0x1000, 0x2000} at 0, {0x8000, 0x1000} at 0x2000; need 0x8800 + 0x400
    // sits at unscaled 0x2800. NOT: the unscaled offset used in the scaled buffer. kNotCovered passes through.
    const std::vector<MergedRange> start = {{0x1000, 0x2000, 0}, {0x8000, 0x1000, 0x2000}};
    CHECK(ScaledStartOffsetFor(start, 0x8800, 0x400, 16) == 16ull * 0x2800);
    CHECK(ScaledStartOffsetFor(start, 0x9000, 0x10, 16) == kNotCovered);
    CHECK(ScaledStartOffsetFor(start, 0x1010, 0x10, 1) == 0x10);
  }
  {
    CASE("scaled.clip");
    // H5: the committed prefix. NOT: no clip.
    const std::vector<uint8_t> hole = {1, 0, 1};
    // 0x100 bytes of heap 0 and 0x10 into heap 1 (not committed): clipped at 16 MiB, 0x10 clipped.
    ClippedSpan c = ClipToCommitted(0xFFFF00ull, 0x1000010ull, hole);
    CHECK(c.begin == 0xFFFF00ull && c.end == 0x1000000ull && c.clipped == 0x10);
    // Fully committed: unchanged, 0 clipped.
    const std::vector<uint8_t> all = {1, 1, 1};
    c = ClipToCommitted(0x800000ull, 0x2800000ull, all);
    CHECK(c.begin == 0x800000ull && c.end == 0x2800000ull && c.clipped == 0);
    // The loop's last step: a span ending one byte into a committed heap keeps that byte.
    c = ClipToCommitted(0x0ull, 0x1000001ull, all);
    CHECK(c.end == 0x1000001ull && c.clipped == 0);
    // Past the table (fix round 1, review M4: no read past a vector's size()): a 3-entry array viewed with count 2.
    // Index 2 is in the array and committed, but excluded by the count. Clipped at 32 MiB. NOT: `>` for `>=` on the
    // heap index (K1: reads [2] and keeps the 0x10 bytes past 32 MiB).
    const uint8_t three[3] = {1, 1, 1};
    c = ClipToCommitted(0x1800000ull, 0x2000010ull, three, 2);
    CHECK(c.end == 0x2000000ull && c.clipped == 0x10);
    // A span starting in a heap that is not committed: nothing kept.
    const std::vector<uint8_t> first_out = {0, 1};
    c = ClipToCommitted(0x10ull, 0x1000010ull, first_out);
    CHECK(c.end == 0x10ull && c.clipped == 0x1000000ull);
    // An empty span.
    c = ClipToCommitted(0x40ull, 0x40ull, all);
    CHECK(c.begin == 0x40ull && c.end == 0x40ull && c.clipped == 0);
    // Mutant round survivor K3 (the empty-span return removed): a reversed span (domain-forbidden; UF never passes one)
    // clips nothing rather than wrapping `clipped`.
    c = ClipToCommitted(0x50ull, 0x40ull, all);
    CHECK(c.end == 0x50ull && c.clipped == 0);
  }
  {
    CASE("scaled.caps");
    // H6 (V97 O2): texture kRangeCap at A 1 (today's), 1 GiB at A > 1 (A 2 included); scaled 1 GiB. Each cap allowed,
    // one byte past refused. NOT: texture 1 GiB at A 1; scaled bytes against 256 MiB (refuses 300 MiB).
    CHECK(TextureBytesAllowed(kRangeCap, 1));
    CHECK(!TextureBytesAllowed(kRangeCap + 1, 1));
    CHECK(TextureBytesAllowed(kGiB, 16));
    CHECK(!TextureBytesAllowed(kGiB + 1, 16));
    CHECK(TextureBytesAllowed(kRangeCap + 1, 2));
    CHECK(ScaledBytesAllowed(kGiB));
    CHECK(!ScaledBytesAllowed(kGiB + 1));
    CHECK(ScaledBytesAllowed(300 * kMiB));
    CHECK(kTextureCapScaled == kGiB && kScaledCap == kGiB);
  }
  {
    CASE("scaled.scale_offered");
    // Batch 4+: all texture-cache scales 1..7 per axis offered (4x+ protected by BudgetGuard).
    CHECK(ScaleOffered(1, 1));
    CHECK(ScaleOffered(2, 2));
    CHECK(ScaleOffered(3, 3));
    CHECK(ScaleOffered(4, 4));
    CHECK(ScaleOffered(4, 1));
    CHECK(ScaleOffered(1, 4));
    CHECK(ScaleOffered(7, 7));
    CHECK(!ScaleOffered(8, 1));
    CHECK(!ScaleOffered(1, 8));
    CHECK(!ScaleOffered(0, 1));
    CHECK(!ScaleOffered(1, 0));
    PassFacts f;
    f.scaled = !ScaleOffered(4, 4);
    CHECK(FirstBlock(f) == PassBlock::kNone);
    f.scaled = !ScaleOffered(8, 8);
    CHECK(FirstBlock(f) == PassBlock::kScale);
  }
  {
    CASE("b4.depth_band_worthwhile");
    // AMD (use_stencil_ref=true): any partial band wins.
    CHECK(DepthBandWorthwhile(0, 1440, 4096, true));
    CHECK(DepthBandWorthwhile(0, 2880, 4096, true));
    CHECK(!DepthBandWorthwhile(0, 4096, 4096, true));
    // NVIDIA/Intel 9-pass fallback: bands <= 1/2 of full height win (e.g. DOA4's 1440/4096 = 35% at 2x, 2880/8192 at 4x).
    CHECK(DepthBandWorthwhile(1408, 1472, 4096, false));
    CHECK(DepthBandWorthwhile(0, 1440, 4096, false));
    CHECK(DepthBandWorthwhile(0, 2048, 4096, false));
    CHECK(!DepthBandWorthwhile(0, 2049, 4096, false));
    CHECK(!DepthBandWorthwhile(0, 2880, 4096, false));
  }
  {
    CASE("b4.range_inside_span");
    CHECK(RangeInsideSpan(0x10000000u, 0x100000u, 0x10000000u, 0x398000u));
    CHECK(RangeInsideSpan(0x10200000u, 0x198000u, 0x10000000u, 0x398000u));
    CHECK(!RangeInsideSpan(0x10200000u, 0x198001u, 0x10000000u, 0x398000u));
    CHECK(!RangeInsideSpan(0x0FFFF000u, 0x100000u, 0x10000000u, 0x398000u));
    CHECK(!RangeInsideSpan(0x10000000u, 0u, 0x10000000u, 0x398000u));
    CHECK(!RangeInsideSpan(0x10000000u, 0x1000u, 0x10000000u, 0u));
    // 32-bit overflow safety near UINT32_MAX.
    CHECK(!RangeInsideSpan(0xFFFF0000u, 0x20000u, 0xFFFF0000u, 0x10000u));
    CHECK(RangeInsideSpan(0xFFFF0000u, 0xFFFFu, 0xFFFF0000u, 0xFFFFu));
  }
  {
    CASE("scaled.copy_tally");
    // H8: the pass's copies in UF's order (saves: resolve, scaled, texture, edram, rt, downscale; rewinds: resolve,
    // scaled, texture; restores: resolve, scaled, texture, edram, rt, downscale). Um 1 MiB, Us 2 MiB at A 16 (32 MiB),
    // T 3 MiB, E1 10 MiB at A 16 (160 MiB), sum R 4 MiB at A 16 (64 MiB), D 1 MiB: 3 + 96 + 9 + 320 + 128 + 2 = 558 MiB.
    // NOT: save-only counting of the ranged classes (486 MiB).
    CopyTally t;
    t.Add(CopyClass::kShm, CopyStep::kSave, 1 * kMiB);
    t.Add(CopyClass::kScaled, CopyStep::kSave, 32 * kMiB);
    t.Add(CopyClass::kTexture, CopyStep::kSave, 3 * kMiB);
    t.Add(CopyClass::kEdram, CopyStep::kSave, 160 * kMiB);
    t.Add(CopyClass::kRt, CopyStep::kSave, 64 * kMiB);
    t.Add(CopyClass::kDownscale, CopyStep::kSave, 1 * kMiB);
    t.Add(CopyClass::kShm, CopyStep::kRewind, 1 * kMiB);
    t.Add(CopyClass::kScaled, CopyStep::kRewind, 32 * kMiB);
    t.Add(CopyClass::kTexture, CopyStep::kRewind, 3 * kMiB);
    t.Add(CopyClass::kShm, CopyStep::kRestore, 1 * kMiB);
    t.Add(CopyClass::kScaled, CopyStep::kRestore, 32 * kMiB);
    t.Add(CopyClass::kTexture, CopyStep::kRestore, 3 * kMiB);
    t.Add(CopyClass::kEdram, CopyStep::kRestore, 160 * kMiB);
    t.Add(CopyClass::kRt, CopyStep::kRestore, 64 * kMiB);
    t.Add(CopyClass::kDownscale, CopyStep::kRestore, 1 * kMiB);
    CHECK(t.Of(CopyClass::kShm) == 3 * kMiB);
    CHECK(t.Of(CopyClass::kScaled) == 96 * kMiB);
    CHECK(t.Of(CopyClass::kTexture) == 9 * kMiB);
    CHECK(t.Of(CopyClass::kEdram) == 320 * kMiB);
    CHECK(t.Of(CopyClass::kRt) == 128 * kMiB);
    CHECK(t.Of(CopyClass::kDownscale) == 2 * kMiB);
    CHECK(t.Total() == 558 * kMiB);
    char buf[32] = {};
    t.Mib3(buf, sizeof(buf));
    CHECK(Eq(buf, "558.000"));
    // The tick's start save (1.5 MiB) counts in Total and copy_mb; clipped bytes do not.
    t.Add(CopyClass::kScaled, CopyStep::kStart, kMiB + kMiB / 2);
    t.Clip(0x10);
    CHECK(t.start == kMiB + kMiB / 2 && t.clipped == 0x10);
    CHECK(t.Total() == 558 * kMiB + kMiB + kMiB / 2);
    t.Mib3(buf, sizeof(buf));
    CHECK(Eq(buf, "559.500"));
    t.Reset();
    CHECK(t.Total() == 0 && t.clipped == 0);
    t.Mib3(buf, sizeof(buf));
    CHECK(Eq(buf, "0.000"));
  }
  {
    CASE("scaled.copy_tally_const");
    // Fix round 1 (review M1, M2): the private constant copies are a class of their own (the last), counted in Total and
    // copy_mb; the unit's running totals add every class; the dev lines' fields in order with const. NOT: const not
    // added (AddTally's loop one class short, the last one; the text without const).
    CopyTally a;
    a.Add(CopyClass::kConst, CopyStep::kSave, 7);
    CHECK(a.Of(CopyClass::kConst) == 7 && a.Total() == 7);
    a.Add(CopyClass::kShm, CopyStep::kSave, 1);
    a.Add(CopyClass::kScaled, CopyStep::kRewind, 2);
    a.Add(CopyClass::kTexture, CopyStep::kRestore, 3);
    a.Add(CopyClass::kEdram, CopyStep::kSave, 4);
    a.Add(CopyClass::kRt, CopyStep::kSave, 5);
    a.Add(CopyClass::kDownscale, CopyStep::kRestore, 6);
    a.Add(CopyClass::kShm, CopyStep::kStart, 8);
    a.Clip(9);
    CHECK(a.Total() == 36);
    CopyTally b;
    for (uint32_t i = 0; i < uint32_t(CopyClass::kCount); ++i) b.Add(CopyClass(i), CopyStep::kSave, 10ull * (i + 1));
    b.Add(CopyClass::kShm, CopyStep::kStart, 80);
    b.Clip(90);
    CopyTally totals;
    totals.AddTally(a);
    totals.AddTally(b);
    CHECK(totals.Of(CopyClass::kShm) == 11 && totals.Of(CopyClass::kDownscale) == 66);
    CHECK(totals.Of(CopyClass::kConst) == 77);
    CHECK(totals.start == 88 && totals.clipped == 99);
    char text[256] = {};
    CopyTallyText(totals, text, sizeof(text));
    CHECK(Eq(text, "shm 11 scaled 22 texture 33 edram 44 rt 55 downscale 66 const 77 start 88 clipped 99"));
    char mib[32] = {};
    CopyTally::MibText(3 * kMiB + kMiB / 2, mib, sizeof(mib));
    CHECK(Eq(mib, "3.500"));
  }
  {
    CASE("scaled.place");
    // Fix round 1 (review M5): UF's placement through PlaceScaledRange. A 9 (count 4: buffers at 0, 1, 2, 3 GiB, the
    // last 1.5 GiB), every heap of the 4.5 GiB committed. X = 192 MiB at 192 MiB, at 0x1000 in the pass's unscaled
    // save: scaled [0x6C000000, 0xD8000000) is buffer 1 from 0x2C000000 to its end at 3 GiB (0x54000000 bytes), then
    // buffer 3 from 0 (0x18000000 bytes). packed = 9 x 0x1000 = 0x9000, then 0x9000 + 0x54000000. The start range
    // {176 MiB, 224 MiB} at 0x40 is wider than X: X sits at unscaled 0x40 + 16 MiB = 0x1000040 in it, so start_packed
    // = 9 x 0x1000040 = 0x9000240, then + 0x54000000 (start_packed != packed). NOT: start_packed = packed (the start
    // base ignored); an off-by-one on either offset; the second piece's distance without its buffer's base.
    const std::vector<uint8_t> heaps(288, 1);
    std::vector<ScaledPiece> pieces;
    std::vector<ScaledPlaced> placed;
    uint64_t clipped = 0;
    const MergedRange x{0x0C000000u, 0x0C000000u, 0x1000};
    const std::vector<MergedRange> start = {{0x0B000000u, 0x0E000000u, 0x40}};
    CHECK(PlaceScaledRange(x, &start, 9, heaps, pieces, placed, clipped) == PlaceFail::kNone);
    CHECK(placed.size() == 2 && clipped == 0);
    if (placed.size() == 2) {
      CHECK(placed[0].piece.buffer == 1 && placed[0].piece.offset == 0x2C000000ull &&
            placed[0].piece.length == 0x54000000ull);
      CHECK(placed[1].piece.buffer == 3 && placed[1].piece.offset == 0 && placed[1].piece.length == 0x18000000ull);
      CHECK(placed[0].packed == 0x9000ull);
      CHECK(placed[1].packed == 0x9000ull + 0x54000000ull);
      CHECK(placed[0].start_packed == 0x9000240ull);
      CHECK(placed[1].start_packed == 0x9000240ull + 0x54000000ull);
    }
    // No start (the start list's own placement): start_packed is the distance alone.
    CHECK(PlaceScaledRange(x, nullptr, 9, heaps, pieces, placed, clipped) == PlaceFail::kNone);
    CHECK(placed.size() == 2 && placed[1].start_packed == 0x54000000ull && placed[1].packed == 0x54009000ull);
    // Clipped at heap 0xD0 (0xD0000000): `clipped` adds the 0x8000000 bytes left out to what it held; buffer 3's piece
    // ends there. The outputs are refilled, not appended to.
    std::vector<uint8_t> part(288, 1);
    for (size_t i = 0xD0; i < part.size(); ++i) part[i] = 0;
    clipped = 5;
    CHECK(PlaceScaledRange(x, &start, 9, part, pieces, placed, clipped) == PlaceFail::kNone);
    CHECK(clipped == 5 + 0x8000000ull && pieces.size() == 2 && placed.size() == 2);
    CHECK(placed.size() == 2 && placed[1].piece.length == 0x10000000ull);
    // Refusals: a start that does not hold X whole; A 1 (no buffer: the span cannot be split). `placed` empty.
    const std::vector<MergedRange> narrow = {{0x0C000000u, 0x0BFFFFFFu, 0}};
    CHECK(PlaceScaledRange(x, &narrow, 9, heaps, pieces, placed, clipped) == PlaceFail::kStartOffset);
    CHECK(placed.empty());
    CHECK(PlaceScaledRange(x, &start, 1, heaps, pieces, placed, clipped) == PlaceFail::kSplit);
    CHECK(placed.empty());
  }
  {
    CASE("scaled.carried_union");
    // Fix round 1 (review M5): the start save's inputs at swap 10 are ticks 9 (slot 1) and 8 (slot 0). X (192 MiB at
    // 192 MiB) is in tick 8's extents only; tick 9 holds {176 MiB, 16 MiB}, touching X. NOT: N-1 only (X missing, and
    // the pass's X then has no start offset); a slot used without its swap number.
    const uint32_t swaps[2] = {8, 9};
    const std::vector<GuestRange> carry[2] = {{{0x0C000000u, 0x0C000000u}}, {{0x0B000000u, 0x01000000u}}};
    std::vector<GuestRange> in = {{0x100, 0x100}};  // stale content: cleared first
    GatherCarried(10, swaps, carry, in);
    CHECK(in.size() == 2);
    bool have_x = false, have_y = false;
    for (const GuestRange& r : in) {
      have_x = have_x || (r.address == 0x0C000000u && r.length == 0x0C000000u);
      have_y = have_y || (r.address == 0x0B000000u && r.length == 0x01000000u);
    }
    CHECK(have_x && have_y);
    // Through the merge and the placement: one start range {176 MiB, 208 MiB} at 0; X at unscaled 16 MiB in it.
    std::vector<MergedRange> start;
    CHECK(MergeRanges(in, start) == 0x0D000000ull);
    const std::vector<uint8_t> heaps(288, 1);
    std::vector<ScaledPiece> pieces;
    std::vector<ScaledPlaced> placed;
    uint64_t clipped = 0;
    const MergedRange x{0x0C000000u, 0x0C000000u, 0};
    CHECK(PlaceScaledRange(x, &start, 9, heaps, pieces, placed, clipped) == PlaceFail::kNone);
    CHECK(placed.size() == 2 && placed[0].start_packed == 9ull * 0x01000000u);
    // Tick 8's slot holding another swap's extents (stale): left out. Swap 1: tick 0 only (slot 0); slot 1 is not
    // read even with a swap number of UINT32_MAX (= 1 - 2 wrapped; domain-forbidden with data in it).
    const uint32_t stale[2] = {6, 9};
    GatherCarried(10, stale, carry, in);
    CHECK(in.size() == 1 && in[0].address == 0x0B000000u);
    // Tick 9 not carried, slot 1 still holding tick 7 (N-3): left out. NOT: the loop one tick too far (back <= 3).
    const uint32_t old[2] = {8, 7};
    GatherCarried(10, old, carry, in);
    CHECK(in.size() == 1 && in[0].address == 0x0C000000u);
    const uint32_t first[2] = {0, UINT32_MAX};
    GatherCarried(1, first, carry, in);
    CHECK(in.size() == 1 && in[0].address == 0x0C000000u);
    GatherCarried(0, first, carry, in);
    CHECK(in.empty());
  }
  {
    CASE("scaled.break_class");
    // H9: exact match only. NOT: a prefix match ("scale" and "" found).
    CHECK(Eq(BreakClassFor("scaled"), "scaled"));
    CHECK(BreakClassFor("scale") == nullptr);
    CHECK(BreakClassFor("scaledx") == nullptr);
    CHECK(BreakClassFor("") == nullptr);
    CHECK(BreakClassFor(nullptr) == nullptr);
    CHECK(Eq(BreakClassFor("resolve"), "resolve"));
    CHECK(Eq(BreakClassFor("texture"), "texture"));
    CHECK(Eq(BreakClassFor("edram"), "edram"));
    CHECK(Eq(BreakClassFor("rt"), "rt"));
    CHECK(BreakClassFor("r") == nullptr);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// const_copies.h (Task 4 B3c). Expected values by hand from the rules in the header's comments.

struct Regs48 {
  std::array<float, kPredFloatCount> v{};
};

bool SamePieces(const std::vector<CopyPiece>& got, std::initializer_list<CopyPiece> want) {
  if (got.size() != want.size()) return false;
  size_t i = 0;
  for (const CopyPiece& w : want) {
    if (got[i].ring != w.ring || got[i].first != w.first || got[i].count != w.count) return false;
    ++i;
  }
  return true;
}

void TestConstCopies() {
  {
    CASE("b3c.slot_valid");
    // m2: a fresh slot (UINT32_MAX) at swap 0 is no N - 1 (NOT: slot == swap - back alone, UINT32_MAX == 0 - 1).
    CHECK(!SlotValidFor(UINT32_MAX, 0, 1));
    CHECK(SlotValidFor(0, 1, 1));    // swap 1 with slot swap 0: valid
    CHECK(!SlotValidFor(3, 5, 1));   // a stale slot (tick 3) is not tick 4's
    CHECK(SlotValidFor(5, 5, 0));    // the N slot
    CHECK(SlotValidFor(3, 5, 2));    // the N - 2 slot
    CHECK(!SlotValidFor(UINT32_MAX, 1, 2));  // swap 1 has no N - 2 (NOT: 1 - 2 wraps to UINT32_MAX)
  }
  {
    CASE("b3c.split");
    // M5's five cases, size 64 (four float4s). NOT: one copy per row ({1,2} gives 4), a 0-byte span between
    // adjacent rows, a last span ending at size - 16.
    std::vector<CopyPiece> out;
    std::vector<uint32_t> rows;
    rows = {0};  // a row at offset 0: ring(0,1), then pool bytes 16..63
    CHECK(SplitBlock(64, rows, out));
    CHECK(SamePieces(out, {{true, 0, 1}, {false, 16, 48}}));
    rows = {3};  // a row at the block's last float4: pool 0..47, ring(3,1)
    CHECK(SplitBlock(64, rows, out));
    CHECK(SamePieces(out, {{false, 0, 48}, {true, 3, 1}}));
    rows = {1, 2};  // two adjacent rows: pool 0..15, one ring run of 2, pool 48..63
    CHECK(SplitBlock(64, rows, out));
    CHECK(SamePieces(out, {{false, 0, 16}, {true, 1, 2}, {false, 48, 16}}));
    rows = {};  // no rows: the whole block from the pool
    CHECK(SplitBlock(64, rows, out));
    CHECK(SamePieces(out, {{false, 0, 64}}));
    rows = {4};  // a packed index at the block's end: refused, nothing out
    CHECK(!SplitBlock(64, rows, out));
    CHECK(out.empty());
    rows = {0, 3};  // two rows apart: ring(0,1), pool 16..47, ring(3,1)
    CHECK(SplitBlock(64, rows, out));
    CHECK(SamePieces(out, {{true, 0, 1}, {false, 16, 32}, {true, 3, 1}}));
    rows = {2, 1};  // unsorted: refused
    CHECK(!SplitBlock(64, rows, out));
  }
  {
    CASE("b3c.plan_copies");
    // Draws by index: 0 C(200, paired, c21 = P), 1 A(100, paired, c21 = P), 2 I(400, paired, no rows),
    // 3 B(100, paired, c21 differs from A: conflict), 4 D(200, paired, c21 = P, c22 differs from C: both carry only
    // c21 -> no conflict), 5 E(200, unpaired: cbv_unpaired), 6 F(300, paired, no rows: no copy -> no_rows),
    // 7 G(300, unpaired, no copy: nothing), 8 H(no block, paired: no_block), 9 J(400, paired, c21: defines 400;
    // I neither defines nor is held). Defs sorted by address: (100, 1), (200, 0), (400, 9).
    // NOT: last-wins (100 -> 3), a comparison over the union of rows (C/D conflict: 2), the first draw defines
    // whatever its rows (400 -> 2), I counted no_rows (2).
    std::array<uint32_t, kPredFloatCount> p{}, q{}, r{};
    p[0] = 1, p[1] = 2, p[2] = 3, p[3] = 4;              // c21 of A, C
    q = p, q[3] = 5;                                      // B: c21 differs
    r = p, r[4] = 9, r[5] = 9, r[6] = 9, r[7] = 9;        // D: c21 equal, c22 differs from C's (0)
    const std::vector<CopyDraw> draws = {
        {200, true, true, 0x1, p.data()},   {100, true, true, 0x1, p.data()},  {400, true, true, 0, nullptr},
        {100, true, true, 0x1, q.data()},   {200, true, true, 0x3, r.data()},  {200, true, false, 0, nullptr},
        {300, true, true, 0, nullptr},      {300, true, false, 0, nullptr},    {50, false, true, 0x1, p.data()},
        {400, true, true, 0x1, p.data()}};
    std::vector<uint32_t> order;
    std::vector<CopyDef> defs;
    CopyCounts counts;
    PlanCopies(draws, order, defs, counts);
    CHECK(defs.size() == 3);
    CHECK(defs.size() == 3 && defs[0].address == 100 && defs[0].draw == 1);
    CHECK(defs.size() == 3 && defs[1].address == 200 && defs[1].draw == 0);
    CHECK(defs.size() == 3 && defs[2].address == 400 && defs[2].draw == 9);
    CHECK(counts.conflict == 1);
    CHECK(counts.unpaired == 1);
    CHECK(counts.no_block == 1);
    CHECK(counts.no_rows == 1);
    // Fix round 1 (V53): two paired draws of address 500 carrying only c57 (row bit 11), their predicted c57.w
    // (word 47) different: one copy (draw 0 defines), cbv_conflict 1. NOT: the compare loop stopping one register
    // early (`r + 1 < kPredRegCount`: 0).
    std::array<uint32_t, kPredFloatCount> u{}, w{};
    w[47] = 7;
    const std::vector<CopyDraw> last = {{500, true, true, 0x800, u.data()}, {500, true, true, 0x800, w.data()}};
    PlanCopies(last, order, defs, counts);
    CHECK(defs.size() == 1);
    CHECK(counts.conflict == 1);
  }
  {
    CASE("b3c.reversing");
    // M2: whole groups, 16 floats. Tick N draws: 0 reverses only in c24 (group 0's fourth register; count 4 misses
    // it): counted; 1 reverses in group 0 but N - 2's record uses c21-c23 only: not counted; 2 reverses in c22 and c51
    // (two groups): counted once; 3 moves forward (pp 0, p 1, n 2): not counted. Reversal = pp 0, p 1, n 0 in one
    // component (dot -1 < 0). Identity partners. Expected 2.
    std::vector<Regs48> rn(4), rp(4), rpp(4);
    auto rev = [&](size_t d, size_t f) { rpp[d].v[f] = 0, rp[d].v[f] = 1, rn[d].v[f] = 0; };
    rev(0, 3 * 4 + 0);  // c24.x
    rev(1, 0 * 4 + 0);  // c21.x
    rev(2, 1 * 4 + 1);  // c22.y
    rev(2, 5 * 4 + 2);  // c51.z
    rpp[3].v[0] = 0, rp[3].v[0] = 1, rn[3].v[0] = 2;  // forward
    const DrawKey k{1, 2, 3, 4};
    std::vector<DrawConsts> n, p2, pp;
    for (size_t d = 0; d < 4; ++d) {
      n.push_back(DrawConsts{k, rn[d].v.data(), 0xFFF});
      p2.push_back(DrawConsts{k, rp[d].v.data(), 0xFFF});
      pp.push_back(DrawConsts{k, rpp[d].v.data(), uint16_t(d == 1 ? 0x7 : 0xFFF)});
    }
    const std::vector<uint32_t> id = {0, 1, 2, 3};
    CHECK(CountReversing(n, p2, pp, id, id) == 2);
    CHECK(CountReversing(std::span(n).subspan(0, 1), p2, pp, id, id) == 1);  // NOT: count 4
    CHECK(CountReversing(std::span(n).subspan(1, 1), std::span(p2).subspan(1, 1), std::span(pp).subspan(1, 1), id, id) == 0);
    CHECK(CountReversing(std::span(n).subspan(2, 1), std::span(p2).subspan(2, 1), std::span(pp).subspan(2, 1), id, id) == 1);
    // The chain: draw 0 of N pairs with draw 1 of N - 1, whose partner is draw 0 of N - 2 (NOT: p_to_pp[i]).
    const std::vector<DrawConsts> cn = {n[1]}, cp = {p2[3], p2[1]};
    const std::vector<DrawConsts> cpp = {DrawConsts{k, rpp[1].v.data(), 0xFFF}};
    const std::vector<uint32_t> c_np = {1}, c_ppp = {N, 0};
    CHECK(CountReversing(cn, cp, cpp, c_np, c_ppp) == 1);
    const std::vector<uint32_t> c_ppp_none = {N, N};
    CHECK(CountReversing(cn, cp, cpp, c_np, c_ppp_none) == 0);  // j has no partner in N - 2
    // Fix round 1 (review I1): groups 1 and 2 decide alone. A draw reversing only at c51.z (float 5*4+2 = 22, group 1,
    // group 0 static) is counted; a draw reversing only at c57.w (float 11*4+3 = 47, the last float of group 2) is
    // counted. NOT: group 0 only (`g < 1`: both 0), groups read at 4*g floats (c57.w outside floats 0-23: 0).
    Regs48 g1n, g1p, g1pp, g2n, g2p, g2pp;
    g1pp.v[22] = 0, g1p.v[22] = 1, g1n.v[22] = 0;
    g2pp.v[47] = 0, g2p.v[47] = 1, g2n.v[47] = 0;
    const std::vector<DrawConsts> g1_n = {{k, g1n.v.data(), 0xFFF}}, g1_p = {{k, g1p.v.data(), 0xFFF}},
                                  g1_pp = {{k, g1pp.v.data(), 0xFFF}};
    const std::vector<DrawConsts> g2_n = {{k, g2n.v.data(), 0xFFF}}, g2_p = {{k, g2p.v.data(), 0xFFF}},
                                  g2_pp = {{k, g2pp.v.data(), 0xFFF}};
    CHECK(CountReversing(g1_n, g1_p, g1_pp, id, id) == 1);
    CHECK(CountReversing(g2_n, g2_p, g2_pp, id, id) == 1);
  }
  {
    CASE("b3c.top_steps");
    // Paired steps: d0 1, d1 5, d3 5, d4 0, d5 3, d6 7, d7 2, d8 6, d9 4, d10 0.5; d2 (100) is unpaired. Top 8,
    // largest first, ties to the lower index: 6, 8, 1, 3, 9, 5, 7, 0. NOT: ties to the higher index (3 before 1),
    // the unpaired draw included, smallest first.
    const std::vector<uint32_t> partner = {0, 1, N, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<float> step = {1, 5, 100, 5, 0, 3, 7, 2, 6, 4, 0.5f};
    uint32_t out[kPairLogTop] = {};
    CHECK(TopSteps(partner, step, out) == 8);
    const uint32_t want[kPairLogTop] = {6, 8, 1, 3, 9, 5, 7, 0};
    CHECK(std::memcmp(out, want, sizeof(want)) == 0);
    const std::vector<uint32_t> partner2 = {N, 0};
    const std::vector<float> step2 = {9, 1};
    uint32_t out2[kPairLogTop] = {};
    CHECK(TopSteps(partner2, step2, out2) == 1);
    CHECK(out2[0] == 1);
  }
  {
    CASE("b3c.occurrence");
    // Keys: 0 K, 1 K with index_count + 1 (another key), 2 K, 3 K, 4 L. NOT: a key of vs and ps only.
    const DrawKey kk{1, 2, 3, 4}, k2{1, 2, 3, 5}, kl{7, 8, 3, 4};
    Regs48 z;
    const std::vector<DrawConsts> t = {{kk, z.v.data(), 0}, {k2, z.v.data(), 0}, {kk, z.v.data(), 0},
                                       {kk, z.v.data(), 0}, {kl, z.v.data(), 0}};
    CHECK(Occurrence(t, 1) == 0);
    CHECK(Occurrence(t, 2) == 1);
    CHECK(Occurrence(t, 3) == 2);
    CHECK(Occurrence(t, 4) == 0);
  }
}

// ---- B3d (6a): the GPU-time columns' pure rules and ledger (gpu_time.h) ----

// ToStamp through volatile copies, so the product runs on the machine (a wrapped 64-bit product shows as a wrong
// value instead of being folded at compile time).
int64_t TimedStamp(uint64_t gpu, uint64_t gpu_cal, int64_t cpu_cal, uint64_t gpu_freq, int64_t qpc_freq) {
  volatile uint64_t g = gpu, gc = gpu_cal, gf = gpu_freq;
  volatile int64_t cc = cpu_cal, qf = qpc_freq;
  return ::rex::gpu::unlocked::gpu::ToStamp(g, gc, cc, gf, qf);
}

void TestGpuTime() {
  namespace g = ::rex::gpu::unlocked::gpu;
  using g::Calibration;
  using g::Cells;
  using g::Ledger;
  using g::UnitPart;
  {
    CASE("b3d.submission_tick");
    // Inside IssueSwap n the counter is n + 1: its swap submission is tick n, a non-swap one tick n + 1.
    // NOT: is_swap ignored (true, 5 -> 5).
    CHECK(g::SubmissionTick(true, 5) == 4);
    CHECK(g::SubmissionTick(false, 5) == 5);
  }
  {
    CASE("b3d.flush_bound");
    // kGpuHold = 3. NOT: no clamp (0 and 2 wrap to ~UINT32_MAX); swap - kGpuHold + 1 (3 -> 1, 4 -> 2); gpu_time
    // ignored (7, false -> 4).
    CHECK(g::FlushBound(0, true) == 0);
    CHECK(g::FlushBound(2, true) == 0);
    CHECK(g::FlushBound(3, true) == 0);
    CHECK(g::FlushBound(4, true) == 1);
    CHECK(g::FlushBound(7, false) == 7);
  }
  {
    CASE("b3d.to_stamp");
    const uint64_t G = uint64_t(1) << 60;
    // At the calibration: cpu_cal. NOT: the absolute gpu converted.
    CHECK(TimedStamp(1000, 1000, 5000, 1000000000, 10000000) == 5000);
    // One second later: + qpc_freq. NOT: the ratio inverted.
    CHECK(TimedStamp(1000 + 1000000000, 1000, 5000, 1000000000, 10000000) == 5000 + 10000000);
    // One second before: - qpc_freq. NOT: an unsigned subtraction (d = 2^64 - 1e9).
    CHECK(TimedStamp(10000000000ull - 1000000000ull, 10000000000ull, 5000, 1000000000, 10000000) == 5000 - 10000000);
    // gpu_cal = 2^60, one hour either side at 1e9 / 1e7: +- 3.6e10. NOT: the plain signed delta product
    // (3.6e12 * 1e7 = 3.6e19 > INT64_MAX).
    CHECK(TimedStamp(G + 3600000000000ull, G, 5000, 1000000000, 10000000) == 5000 + 36000000000ll);
    CHECK(TimedStamp(G - 3600000000000ull, G, 5000, 1000000000, 10000000) == 5000 - 36000000000ll);
    // gpu_cal = 2^60, one second later (M4's case). NOT: a product of the absolute values that loses the delta. The
    // wrapping absolute product passes here (its two wrapped terms still differ by exactly 1e16, a multiple of 1e9:
    // b3d_mutants.py model); the hour cases and the non-integer cases below catch it.
    CHECK(TimedStamp(G + 1000000000ull, G, 5000, 1000000000, 10000000) == 5000 + 10000000);
    // The range's edge: gpu_freq 1e10, qpc_freq 1e8, d = 3600 s + (1e10 - 1) ticks: q = 3600 -> 3.6e11, r =
    // 9,999,999,999 -> r * 1e8 = 999,999,999,900,000,000 (< 9.22e18) / 1e10 = 99,999,999.99 -> 99,999,999.
    // Expected 360,099,999,999. NOT: the plain product (3.6e13 * 1e8 overflows).
    CHECK(TimedStamp(G + 36000000000000ull + 9999999999ull, G, 0, 10000000000ull, 100000000) == 360099999999ll);
    // Non-integer ratio gpu_freq 24,000,000, qpc_freq 10,000,000 (5/12), gpu_cal 1e6, cpu_cal 0:
    // d = 132,000,000 (5.5 s): q = 5 -> 5e7, r = 12e6 -> 12e6 * 1e7 / 24e6 = 5e6 exactly -> 55,000,000.
    // d = 7: q = 0, r = 7 -> 7e7 / 24e6 = 2.917 -> 2 (truncated). d = -7: -2.917 -> -2 (toward zero).
    // d = 24e6 + 7: 1e7 + 2. NOT: the integer ratio qpc_freq / gpu_freq (= 0); rounding to nearest (3, -3); the
    // absolute product's per-term truncation (gives 3, -3 and 1e7 + 3 here).
    CHECK(TimedStamp(1000000 + 132000000, 1000000, 0, 24000000, 10000000) == 55000000);
    CHECK(TimedStamp(1000000 + 7, 1000000, 0, 24000000, 10000000) == 2);
    CHECK(TimedStamp(1000000 - 7, 1000000, 0, 24000000, 10000000) == -2);
    CHECK(TimedStamp(1000000 + 24000000 + 7, 1000000, 0, 24000000, 10000000) == 10000002);
  }
  {
    CASE("b3d.cell_rule");
    // NOT: filled with no item; untimed ignored; pending ignored.
    CHECK(!g::CellHave(0, 0, 0));
    CHECK(g::CellHave(2, 0, 0));
    CHECK(!g::CellHave(2, 1, 0));
    CHECK(!g::CellHave(2, 0, 1));
  }
  {
    CASE("b3d.pair_index");
    // Real pairs by submission % 256; unit pairs after them, (tick % 8) * 2 + part. NOT: unit pairs inside the real
    // ring; ticks not taken modulo 8.
    CHECK(g::RealPair(7) == 7);
    CHECK(g::RealPair(7 + g::kRealPairs) == 7);
    CHECK(g::UnitPair(9, UnitPart::kPass) == 259);
    CHECK(g::UnitPair(1, UnitPart::kStartSave) == 258);
  }
  // Readers for the ledger: pair i reads begin 1000 + 100 i, end begin + 7 (a span of 7 per pair).
  int reads = 0;
  auto rd = [&reads](uint32_t i, uint64_t& b, uint64_t& e) {
    ++reads;
    b = 1000 + 100 * uint64_t(i);
    e = b + 7;
  };
  const Calibration cal{1000, 50000, 1000, 1000};  // ToStamp(x) = 50000 + (x - 1000)
  {
    CASE("b3d.ledger_disarm");
    // (a) A stand-down after the begin stamp: the armed pair is never read, disarm frees it (counted), re-arm gets
    // the same pair; after the Signal it is read once its value is passed. NOT: disarm leaving the slot armed; a
    // harvest that reads armed pairs.
    reads = 0;
    Ledger L;
    const uint32_t p = L.ArmUnit(UnitPart::kPass, 5);
    CHECK(p == g::UnitPair(5, UnitPart::kPass));
    CHECK(L.PairState(p) == Ledger::kArmed);
    L.Harvest(100, 100, rd, cal);
    CHECK(reads == 0);
    L.DisarmUnit(UnitPart::kPass);
    CHECK(L.PairState(p) == Ledger::kFree);
    CHECK(L.totals().unit_unexecuted == 1);
    L.Harvest(100, 100, rd, cal);
    CHECK(reads == 0);
    CHECK(L.ArmUnit(UnitPart::kPass, 5) == p);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.Harvest(100, 2, rd, cal);
    CHECK(reads == 0);
    L.Harvest(100, 3, rd, cal);
    CHECK(reads == 1);
    const Cells c = L.Take(5);
    CHECK(c.have_pass && c.pass_ticks == 7);
    CHECK(!c.have_real);
    CHECK(L.totals().pass_ticks == 7 && L.totals().start_ticks == 0);
    L.DisarmUnit(UnitPart::kStartSave);  // nothing armed: no count
    CHECK(L.totals().unit_unexecuted == 1);
  }
  {
    CASE("b3d.ledger_late");
    // (b) Two submissions of tick 5 before row 5 is taken; tick 4's pair harvested after row 4 was taken: counted
    // late, no accumulator re-opened. NOT: Take keeping the accumulator; a pending pair ignored at Take.
    reads = 0;
    Ledger L;
    L.BeginReal(10, 4, true);  // fix round 2 (N1): tick 4 swap-seen, so c4 is empty only because 10 is pending
    L.BeginReal(11, 5, false);
    L.BeginReal(12, 5, true);  // fix round 1 (I1): tick 5's swap submission, so its cell can fill
    const Cells c4 = L.Take(4);
    CHECK(!c4.have_real);
    L.Harvest(12, 0, rd, cal);
    CHECK(L.totals().late == 1);
    CHECK(!L.Holds(4));
    const Cells c5 = L.Take(5);
    CHECK(c5.have_real && c5.real_ticks == 14);
    CHECK(L.totals().real_lists_max == 2);
    // A submission of a written tick (never expected): no pair, late, still no accumulator.
    CHECK(L.BeginReal(13, 4, false) == g::kNoPair);
    CHECK(L.totals().late == 2);
    CHECK(!L.Holds(4));
  }
  {
    CASE("b3d.ledger_busy");
    // (c) Submission 7 + 256 finds pair 7 busy: untimed (its tick's cell empty); submission 7 still harvested to
    // tick 2. NOT: a busy slot overwritten.
    reads = 0;
    Ledger L;
    CHECK(L.BeginReal(7, 2, true) == 7);  // fix round 1 (I1): a swap submission, so tick 2's cell can fill
    CHECK(L.BeginReal(7 + g::kRealPairs, 3, false) == g::kNoPair);
    CHECK(L.totals().real_untimed == 1);
    // Fix round 2 (N1): tick 3's swap submission, stamped, so Take(3) is empty only through its untimed count.
    // NOT (with ledger_late's c4): the busy path not counting the tick's untimed; Take ignoring real pending.
    L.BeginReal(8, 3, true);
    L.Harvest(8, 0, rd, cal);
    const Cells c2 = L.Take(2);
    CHECK(c2.have_real && c2.real_ticks == 7);
    CHECK(!L.Take(3).have_real);
    // A pair read with end < begin is untimed (the spike's rule, mx 3135-3139).
    Ledger L2;
    L2.BeginReal(1, 0, true);  // a swap submission: only the end < begin rule empties the cell
    L2.Harvest(1, 0, [](uint32_t, uint64_t& b, uint64_t& e) { b = 50; e = 40; }, cal);
    CHECK(!L2.Take(0).have_real);
    CHECK(L2.totals().real_untimed == 1);
  }
  {
    CASE("b3d.ledger_refresh");
    // (d) The refresh's submission is the last real one, a swap submission of tick n. NOT: a non-swap or other-tick
    // submission marked.
    reads = 0;
    Ledger L;
    L.ClearLast();
    L.BeginReal(20, 6, false);
    CHECK(!L.MarkRefresh(6));
    CHECK(L.totals().no_refresh_stamp == 1);
    L.BeginReal(21, g::SubmissionTick(true, 8), true);  // tick 7
    CHECK(!L.MarkRefresh(6));
    CHECK(L.totals().no_refresh_stamp == 2);
    L.BeginReal(22, 6, true);
    CHECK(L.MarkRefresh(6));
    L.SetVblank(6, 50000);
    L.Harvest(22, 0, rd, cal);
    const Cells c = L.Take(6);
    // Pair 22: begin 3200, end 3207; ToStamp(3207) = 50000 + 2207; minus V 50000 = 2207.
    CHECK(c.have_done && c.done_qpc == 2207);
    CHECK(c.have_real && c.real_ticks == 14);  // submissions 20 and 22
    // V = 0: empty.
    Ledger L2;
    L2.BeginReal(5, 1, true);
    CHECK(L2.MarkRefresh(1));
    L2.SetVblank(1, 0);
    L2.Harvest(5, 0, rd, cal);
    CHECK(!L2.Take(1).have_done);
    // ClearLast (OnSwapEntry) forgets the last submission.
    Ledger L3;
    L3.BeginReal(5, 1, true);
    L3.ClearLast();
    CHECK(!L3.MarkRefresh(1));
  }
  {
    CASE("b3d_f1.swap_seen");
    // Fix round 1 (I1): real_gpu_ms needs tick n's own swap submission stamped. Pairs 30, 31, 32 read 7 each.
    // NOT: the round-0 rule (non-swap submissions alone fill 14); the flag set by any submission; a swap submission
    // of another tick marking this one.
    reads = 0;
    Ledger L;
    L.BeginReal(30, 9, false);
    L.BeginReal(31, 9, false);
    L.Harvest(31, 0, rd, cal);
    CHECK(!L.Take(9).have_real);
    Ledger L2;
    L2.BeginReal(30, 9, false);
    L2.BeginReal(31, 9, false);
    L2.BeginReal(32, 9, true);
    L2.Harvest(32, 0, rd, cal);
    const Cells c = L2.Take(9);
    CHECK(c.have_real && c.real_ticks == 21);
    Ledger L3;
    L3.BeginReal(30, 9, false);
    L3.BeginReal(31, 10, true);
    L3.Harvest(31, 0, rd, cal);
    CHECK(!L3.Take(9).have_real);
    CHECK(L3.Take(10).have_real);
  }
  {
    CASE("b3d_f1.pending_at_finish");
    // Fix round 1 (M1): submitted pairs not yet harvested are counted; an armed pair is not. Real 40 and 41 (fence
    // at 40), the pass of tick 3 submitted with 5 (unit fence at 4), the start save of tick 4 armed only.
    // NOT: armed pairs counted (3, then 1).
    Ledger L;
    L.BeginReal(40, 3, true);
    L.BeginReal(41, 3, false);
    L.ArmUnit(UnitPart::kPass, 3);
    L.SubmitUnit(UnitPart::kPass, 5);
    L.ArmUnit(UnitPart::kStartSave, 4);
    L.Harvest(40, 4, rd, cal);
    CHECK(L.PendingCount() == 2);
    L.Harvest(41, 5, rd, cal);
    CHECK(L.PendingCount() == 0);
  }
  // Fix round 1 of Task 4 Step 10 (review B I1, ledger V70): pass_end_ms. Row n's cell = ToStamp(end stamp of swap n's
  // pass pair) minus the reference SetPassRef gave tick n (done_ref, the real refresh's StampNow); empty when the pass
  // pair is missing, untimed or pending at Take, or the reference is 0. The start save's pair never counts. Expected
  // values from that rule and the readers' stated stamps, never from running the code. With cal, ToStamp(x) = 50000 +
  // (x - 1000); the pass pair of tick 5 is 267 (rd: begin 27700, end 27707 -> 76707), its start save pair 266 (end
  // 27607 -> 76607); tick 6's pass pair is 269 (end 27907 -> 76907).
  {
    CASE("fr1.pass_end_present");
    // The pass's end, converted, minus the reference: 76707 - 51000 = 25707. NOT: no cell; the raw GPU end minus the
    // reference (27707 - 51000); the pass's span (7).
    Ledger L;
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 51000);
    L.Harvest(0, 3, rd, cal);
    const Cells c = L.Take(5);
    CHECK(c.have_pass_end && c.pass_end_qpc == 25707);
  }
  {
    CASE("fr1.pass_end_start_save_only");
    // The start save alone was submitted and harvested (pass_gpu_ms fills from it): no pass_end cell. NOT: any unit
    // part's end taken as the pass's.
    Ledger L;
    L.ArmUnit(UnitPart::kStartSave, 5);
    L.SubmitUnit(UnitPart::kStartSave, 3);
    L.SetPassRef(5, 51000);
    L.Harvest(0, 3, rd, cal);
    const Cells c = L.Take(5);
    CHECK(c.have_pass && c.pass_ticks == 7);  // precondition: the start save was harvested into tick 5
    CHECK(!c.have_pass_end);
  }
  {
    CASE("fr1.pass_end_untimed");
    // The pass pair read end < begin (untimed): no cell. NOT: the end stamp taken before the untimed test.
    Ledger L;
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 51000);
    L.Harvest(0, 3, [](uint32_t, uint64_t& b, uint64_t& e) { b = 5000; e = 4000; }, cal);
    CHECK(L.totals().unit_untimed == 1);  // precondition: the pair was read and found untimed
    CHECK(!L.Take(5).have_pass_end);
  }
  {
    CASE("fr1.pass_end_pending");
    // The pass pair is still pending at Take (its value 3 not reached): no cell. NOT: a cell from a stale field.
    Ledger L;
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 51000);
    L.Harvest(0, 2, rd, cal);
    CHECK(L.PendingCount() == 1);  // precondition: the pass pair is unread
    CHECK(!L.Take(5).have_pass_end);
  }
  {
    CASE("fr1.pass_end_ref0");
    // Reference 0 (swap n had no refresh stamp): no cell, though the end was harvested. NOT: a cell of end - 0.
    Ledger L;
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 0);
    L.Harvest(0, 3, rd, cal);
    const Cells c = L.Take(5);
    CHECK(c.have_pass && c.pass_ticks == 7);  // precondition: the pass was harvested
    CHECK(!c.have_pass_end);
  }
  {
    CASE("fr1.pass_end_negative");
    // A reference later than the converted end: the negative value as computed (76707 - 80000 = -3293). NOT: a
    // clamp to 0; an empty cell; an unsigned difference.
    Ledger L;
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 80000);
    L.Harvest(0, 3, rd, cal);
    const Cells c = L.Take(5);
    CHECK(c.have_pass_end && c.pass_end_qpc == -3293);
  }
  {
    CASE("fr1.pass_end_largest");
    // (i) Both parts of tick 5 harvested in one call, the start save's end (900 -> 49900) later than the pass's (500 ->
    // 49500); reference 40000: 9500. NOT: the largest unit end of the tick (9900).
    Ledger L;
    L.ArmUnit(UnitPart::kStartSave, 5);
    L.SubmitUnit(UnitPart::kStartSave, 3);
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 40000);
    const uint32_t ps = g::UnitPair(5, UnitPart::kStartSave);
    L.Harvest(0, 3, [ps](uint32_t i, uint64_t& b, uint64_t& e) { b = 100; e = i == ps ? 900 : 500; }, cal);
    const Cells c = L.Take(5);
    CHECK(c.have_pass_end && c.pass_end_qpc == 9500);
  }
  {
    CASE("fr1.pass_end_last_harvested");
    // (ii) The pass (value 3) is harvested in one call, the start save (value 4, still pending then) in a later one;
    // rd's stamps: pass 76707, start save 76607; reference 51000: 25707. NOT: the last harvested unit end (25607).
    Ledger L;
    L.ArmUnit(UnitPart::kStartSave, 5);
    L.SubmitUnit(UnitPart::kStartSave, 4);
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 51000);
    L.Harvest(0, 3, rd, cal);
    L.Harvest(0, 4, rd, cal);
    const Cells c = L.Take(5);
    CHECK(c.have_pass_end && c.pass_end_qpc == 25707);
  }
  {
    CASE("fr1.pass_end_per_tick_ref");
    // Ticks 5 and 6, each with a pass and its own reference (51000, 52000), both set before either row is taken:
    // 76707 - 51000 = 25707 and 76907 - 52000 = 24907. NOT: one ledger-wide reference (tick 5 would read 24707).
    Ledger L;
    L.ArmUnit(UnitPart::kPass, 5);
    L.SubmitUnit(UnitPart::kPass, 3);
    L.SetPassRef(5, 51000);
    L.ArmUnit(UnitPart::kPass, 6);
    L.SubmitUnit(UnitPart::kPass, 4);
    L.SetPassRef(6, 52000);
    L.Harvest(0, 4, rd, cal);
    const Cells c5 = L.Take(5);
    const Cells c6 = L.Take(6);
    CHECK(c5.have_pass_end && c5.pass_end_qpc == 25707);
    CHECK(c6.have_pass_end && c6.pass_end_qpc == 24907);
  }
}

void TestBatch4() {
  CASE("b4.scaled_aliasing");
  {
    CHECK(!ScaledNeedsAliasing(1));
    CHECK(!ScaledNeedsAliasing(2));
    CHECK(!ScaledNeedsAliasing(4));   // 2x2: 2 GiB space = 1 scaled buffer, zero aliasing!
    CHECK(ScaledNeedsAliasing(9));    // 3x3: >1 scaled buffer
    CHECK(ScaledNeedsAliasing(16));   // 4x4: >1 scaled buffer
  }
  CASE("b4.owned_rt_band");
  {
    // 1280px wide 32bpp 1x MSAA -> pitch_tiles = 16, tile_height = 16px, scale_y = 2 -> 32px per tile row.
    // Owning tiles [0, 720) = 45 tile rows = [0, 1440) px on a 4096px-tall host RT.
    bool have = false;
    uint32_t top = 0, bot = 0;
    AccumulateOwnedRtBand(0, 720, 0, 16, 16, 2, 4096, have, top, bot);
    CHECK(have && top == 0 && bot == 1440);

    // Partial tile row: tiles [17, 33) -> local [17, 33), rows_start = 1, rows_end = 3 -> [32, 96).
    have = false;
    AccumulateOwnedRtBand(17, 33, 0, 16, 16, 2, 4096, have, top, bot);
    CHECK(have && top == 32 && bot == 96);

    // EDRAM wrap-around: base_tiles = 1024, range [0, 16) wraps to local [1024, 1040) -> row 64..65 -> [1024, 1040) at 1x.
    have = false;
    AccumulateOwnedRtBand(0, 16, 1024, 16, 16, 1, 2048, have, top, bot);
    CHECK(have && top == 1024 && bot == 1040);

    // Straddling base_tiles = 1000: range [984, 1016) splits into [984, 1000) (wrapped tail) and [1000, 1016) (row 0).
    have = false;
    AccumulateOwnedRtBand(984, 1016, 1000, 16, 16, 1, 2048, have, top, bot);
    CHECK(have && top == 0 && bot == 2048);

    // Multi-range union + clamping to rt_height.
    have = false;
    AccumulateOwnedRtBand(32, 64, 0, 16, 16, 1, 500, have, top, bot);
    AccumulateOwnedRtBand(480, 512, 0, 16, 16, 1, 500, have, top, bot);
    CHECK(have && top == 32 && bot == 500);

    // ClearRectCoversBand: exact cover, wider cover, short bottom, nonzero left.
    CHECK(ClearRectCoversBand(0, 0, 2560, 1440, 2560, 0, 1440));
    CHECK(ClearRectCoversBand(0, 0, 2560, 2048, 2560, 256, 512));
    CHECK(!ClearRectCoversBand(0, 0, 2560, 1439, 2560, 0, 1440));
    CHECK(!ClearRectCoversBand(1, 0, 2560, 1440, 2560, 0, 1440));
    CHECK(!ClearRectCoversBand(0, 257, 2560, 512, 2560, 256, 512));
  }
  CASE("b4.budget_guard_fit_120_and_240");
  {
    BudgetGuard g;
    // Warm-up: allows 1 probe pass before observations.
    CHECK(g.AllowedExtraPasses(1) == 1u);
    CHECK(g.AllowedExtraPasses(3) == 1u);
    CHECK(g.WantStartSave(1));
    // 1x scale: real 2.2 ms, pass 2.6 ms, start 0.05 ms -> 120 fits and 240 fits (avail_multi = 11.62, 2.6 + 2*2.21 = 7.02).
    g.ObserveReal(2.2);
    g.ObservePass(2.6, 0.05, 1);
    CHECK(g.AllowedExtraPasses(1) == 1u);
    CHECK(g.AllowedExtraPasses(3) == 3u);
    // 2x scale: real 4.4 ms, pass 5.0 ms, start 0.05 ms -> 120 fits; multi-pass steps cleanly to 180 or 120.
    g.Reset();
    g.ObserveReal(4.4);
    g.ObservePass(5.0, 0.05, 1);
    CHECK(g.AllowedExtraPasses(1) == 1u);
    CHECK(g.AllowedExtraPasses(3) == 2u);  // avail_multi = 9.42, 5.0 + 4.25 = 9.25 <= 9.42
    // Multi-pass hold_waits step max_extra_cap down 2 -> 1 without dropping to 60 fps, once they add up to a third of
    // the last 16 ticks.
    g.NoteSubmittedExtra(2);
    for (int i = 0; i < 5; ++i) g.NoteHoldWait(2.5);
    CHECK(g.max_extra_cap() == 3u);
    g.NoteHoldWait(2.5);
    CHECK(g.cooldown() == 0u);
    CHECK(g.max_extra_cap() == 1u);
    CHECK(g.AllowedExtraPasses(3) == 1u);
    // Multi-pass hold_wait steps max_extra_cap down 3 -> 2 -> 1 and recovers all the way back 1 -> 2 -> 3!
    BudgetConfig bcfg;
    bcfg.multi_backoff_ticks = 4;
    bcfg.multi_backoff_max_ticks = 16;
    BudgetGuard g2(bcfg);
    g2.ObserveReal(2.0);
    g2.ObservePass(2.0, 0.05, 1);
    g2.NoteSubmittedExtra(3);
    for (int i = 0; i < 6; ++i) g2.NoteHoldWait(2.0);
    CHECK(g2.max_extra_cap() == 2u);
    g2.NoteSubmittedExtra(2);
    for (int i = 0; i < 5; ++i) g2.NoteHoldWait(2.0);
    CHECK(g2.max_extra_cap() == 2u);
    g2.NoteHoldWait(2.0);
    CHECK(g2.max_extra_cap() == 1u);
    // Backoff after 2nd overrun is 4 << 1 = 8 ticks -> recovers 1 -> 2 and re-arms 4 ticks -> recovers 2 -> 3.
    for (int i = 0; i < 7; ++i) g2.NoteSubmittedExtra(1);
    CHECK(g2.max_extra_cap() == 1u);
    g2.NoteSubmittedExtra(1);
    CHECK(g2.max_extra_cap() == 2u);
    for (int i = 0; i < 3; ++i) g2.NoteSubmittedExtra(2);
    CHECK(g2.max_extra_cap() == 2u);
    g2.NoteSubmittedExtra(2);
    CHECK(g2.max_extra_cap() == 3u);
    // Exponential backoff level is preserved if tier 3 stalls again immediately (4 << 2 = 16 ticks).
    g2.NoteSubmittedExtra(3);
    g2.NoteHoldWait(2.0);
    CHECK(g2.max_extra_cap() == 2u);
    for (int i = 0; i < 15; ++i) g2.NoteSubmittedExtra(2);
    CHECK(g2.max_extra_cap() == 2u);
    g2.NoteSubmittedExtra(2);
    CHECK(g2.max_extra_cap() == 3u);
  }
  CASE("b4.budget_guard_overrun_skip_and_probe");
  {
    BudgetConfig cfg;
    cfg.probe_interval = 10;
    BudgetGuard g(cfg);
    // 4x scale overrun: real 8.5 ms, pass 9.0 ms, start 0.5 ms -> avail = 16.667 - 1.5 - 9.0 = 6.167 < 9.0 -> skip!
    g.ObserveReal(8.5);
    g.ObservePass(9.0, 0.5, 1);
    CHECK(g.AllowedExtraPasses(1) == 0u);
    CHECK(!g.WantStartSave(1));
    for (int i = 0; i < 9; ++i) g.NoteSkipped();
    CHECK(g.AllowedExtraPasses(1) == 0u);
    g.NoteSkipped();  // 10th skipped tick -> probe allowed since avail_one (6.167) >= 1.5
    CHECK(g.AllowedExtraPasses(1) == 1u);
    CHECK(g.WantStartSave(1));
    CHECK(g.skips() == 10u);
  }
  CASE("b4.budget_guard_hold_wait_backpressure");
  {
    BudgetConfig cfg;
    cfg.wait_cooldown_ticks = 3;
    BudgetGuard g(cfg);
    g.ObserveReal(5.0);
    g.ObservePass(5.0, 0.1, 1);
    CHECK(g.AllowedExtraPasses(1) == 1u);
    // Sub-threshold StartTick overlap (< 2.0 ms) does not trip cooldown.
    g.NoteHoldWait(1.0);
    CHECK(g.hold_wait_bumps() == 0u);
    CHECK(g.cooldown() == 0u);
    // A real hold_wait stall (>= 2.0 ms) immediately puts the guard into cooldown for 3 ticks.
    g.NoteHoldWait(2.5);
    CHECK(g.hold_wait_bumps() == 1u);
    CHECK(g.cooldown() == 3u);
    CHECK(g.AllowedExtraPasses(1) == 0u);
    g.NoteSkipped();
    g.NoteSkipped();
    CHECK(g.AllowedExtraPasses(1) == 0u);
    g.NoteSkipped();
    CHECK(g.cooldown() == 0u);
    CHECK(g.AllowedExtraPasses(1) == 1u);  // 5.0 + 1.25 = 6.25 <= 16.667 - 1.5 - 5.1 = 10.067
  }
  CASE("b4.scratch_reuse_parity");
  {
    // Verify PairScratch and CameraScratch produce identical results across multiple reused calls.
    PairScratch ps;
    CameraScratch cs;
    std::array<float, kPredFloatCount> r0{}, r1{};
    r0[0] = 1.5f;
    r1[0] = 2.5f;
    DrawConsts a[2] = {{{1, 2, 3, 6}, r0.data(), 0xFu}, {{1, 2, 3, 6}, r1.data(), 0xFu}};
    DrawConsts b[2] = {{{1, 2, 3, 6}, r1.data(), 0xFu}, {{1, 2, 3, 6}, r0.data(), 0xFu}};
    std::vector<uint32_t> p1, p2;
    PairByConstants(a, b, p1, ps);
    PairByConstants(a, b, p2, ps);
    CHECK(p1.size() == 2 && p1 == p2 && p1[0] == 1 && p1[1] == 0);
    float cam1[16]{}, cam2[16]{};
    CHECK(SelectCamera(a, cam1, cs));
    CHECK(SelectCamera(b, cam2, cs));
    CHECK(cam1[0] == 1.5f && cam2[0] == 2.5f);
  }
  CASE("b4.multi_slot_pacing");
  {
    const PaceLimits L{10'000'000};
    const int64_t R = 1'000'000;
    // 1 extra pass (120 fps) matches HalfTick / LatestShow exactly.
    CHECK(SlotTarget(R, 0, 1, L) == HalfTick(R, L));
    CHECK(SlotLatest(R, 0, 1, L) == LatestShow(R, L));
    CHECK(AtCheckSlot(R + 83'332, R, 0, 1, true, false, L) == PaceAction::kWait);
    CHECK(AtCheckSlot(R + 83'333, R, 0, 1, true, false, L) == PaceAction::kPresent);
    CHECK(AtCheckSlot(R + 125'001, R, 0, 1, true, false, L) == PaceAction::kLate);
    CHECK(AtCheckSlot(R + 100'000, R, 0, 1, true, true, L) == PaceAction::kDrop);
    // 3 extra passes (240 fps): targets at 4.167 ms, 8.333 ms, 12.500 ms.
    CHECK(SlotTarget(R, 0, 3, L) == R + 41'666);
    CHECK(SlotTarget(R, 1, 3, L) == R + 83'333);
    CHECK(SlotTarget(R, 2, 3, L) == R + 125'000);
    CHECK(SlotLatest(R, 0, 3, L) == R + 62'500);
    CHECK(SlotLatest(R, 1, 3, L) == R + 104'166);
    CHECK(SlotLatest(R, 2, 3, L) == R + 145'833);
    CHECK(AtCheckSlot(R + 41'666, R, 0, 3, true, false, L) == PaceAction::kPresent);
    CHECK(AtCheckSlot(R + 41'666, R, 0, 3, false, false, L) == PaceAction::kWait);
    CHECK(AtCheckSlot(R + 62'501, R, 0, 3, true, false, L) == PaceAction::kLate);
  }
  CASE("b4.skinned_4bone_and_vp_regs");
  {
    // Verify bone 2/3 (slots 12..19 -> c58..c65), skinned/world VP (slots 20..23 -> c29..c32),
    // and shadow MVP (slots 24..27 -> c12..c15) participate in RegsDistance, DrawStep, PairByConstants,
    // PlanCopies, and CountReversing.
    CHECK(kPredRegCount == 28 && kPredGroupCount == 7 && kPredFloatCount == 112);
    Regs a = Base(), b = Base();
    // Bone 3 last component (slot 19, float 79) and shadow MVP last component (slot 27, float 111).
    a.v[79] = 2.0f;
    b.v[79] = 1.0f;
    a.v[111] = 4.0f;
    b.v[111] = 3.0f;
    const uint32_t bone3_bit = 1u << 19;
    const uint32_t shadow_bit = 1u << 27;
    CHECK(RegsDistance(DrawConsts{kKeyA, a.v.data(), bone3_bit}, DrawConsts{kKeyA, b.v.data(), bone3_bit}) == 1.0);
    CHECK(RegsDistance(DrawConsts{kKeyA, a.v.data(), shadow_bit}, DrawConsts{kKeyA, b.v.data(), shadow_bit}) == 1.0);
    CHECK(Step(a, bone3_bit, b, bone3_bit) == 0.5f);
    // Reversing in group 5 (c29-c32, slots 20..23, floats 80..95) is counted by CountReversing.
    Regs48 n, p, pp;
    pp.v[80] = 0.0f;
    p.v[80] = 1.0f;
    n.v[80] = 0.0f;
    const uint32_t vp29_mask = 0xFu << 20;
    const std::vector<DrawConsts> vn = {{kKeyA, n.v.data(), vp29_mask}},
                                  vp = {{kKeyA, p.v.data(), vp29_mask}},
                                  vpp = {{kKeyA, pp.v.data(), vp29_mask}};
    const std::vector<uint32_t> id = {0};
    CHECK(CountReversing(vn, vp, vpp, id, id) == 1u);
  }
  CASE("b4.budget_guard_scene_enter_and_cold_start");
  {
    BudgetConfig cfg;
    cfg.multi_backoff_ticks = 10;
    cfg.multi_backoff_max_ticks = 30;
    BudgetGuard g(cfg);
    // Simulate stale fast estimates + a prior skip before entering a heavy fight scene.
    g.ObserveReal(0.4);
    g.ObservePass(0.5, 0.02, 1);
    CHECK(g.AllowedExtraPasses(3) == 3u);
    g.NoteSkipped();
    CHECK(g.skips() == 1u);

    // Entering a new fight scene clears stale menu/stage estimates while keeping lifetime stats.
    g.OnSceneEnter();
    CHECK(!g.have_real());
    CHECK(!g.have_pass());
    CHECK(g.skips() == 1u);
    CHECK(g.max_extra_cap() == 3u);
    CHECK(g.AllowedExtraPasses(3) == 1u);

    // Cold-start GPU clock ramp: real frame alone takes 10.0 ms -> do NOT probe into a stall!
    g.ObserveReal(10.0);
    CHECK(g.AllowedExtraPasses(3) == 0u);
    CHECK(!g.WantStartSave(3));

    // Once GPU boosts and real frame drops to 4.0 ms, allow the 1-pass warm-up probe.
    for (int i = 0; i < 12; ++i) g.ObserveReal(4.0);
    CHECK(g.AllowedExtraPasses(3) == 1u);
    CHECK(g.WantStartSave(3));

    // Measure 1-pass cost -> fits 180/240; test tighter multi-pass hold_wait threshold (>= 1.0 ms)
    // and exponential backoff + single-step recovery.
    g.ObservePass(3.2, 0.5, 1);
    CHECK(g.AllowedExtraPasses(3) >= 2u);
    g.NoteSubmittedExtra(3);
    for (int i = 0; i < 6; ++i) g.NoteHoldWait(0.9);
    CHECK(g.max_extra_cap() == 3u);
    for (int i = 0; i < 6; ++i) g.NoteHoldWait(1.2);  // >= 1.0 ms multi-pass stalls step down 3 -> 2
    CHECK(g.max_extra_cap() == 2u);
    CHECK(g.cooldown() == 0u);
    // Backoff expires after 10 ticks -> steps up +1 (2 -> 3).
    for (int i = 0; i < 9; ++i) g.NoteSubmittedExtra(2);
    CHECK(g.max_extra_cap() == 2u);
    g.NoteSubmittedExtra(2);
    CHECK(g.max_extra_cap() == 3u);
    // Second multi-pass stall doubles backoff (20 ticks).
    g.NoteSubmittedExtra(3);
    g.NoteHoldWait(1.2);
    CHECK(g.max_extra_cap() == 2u);
    for (int i = 0; i < 19; ++i) g.NoteSubmittedExtra(2);
    CHECK(g.max_extra_cap() == 2u);
    g.NoteSubmittedExtra(2);
    CHECK(g.max_extra_cap() == 3u);
    // Third multi-pass stall caps at multi_backoff_max_ticks (30 ticks).
    g.NoteSubmittedExtra(3);
    g.NoteHoldWait(1.2);
    CHECK(g.max_extra_cap() == 2u);
    for (int i = 0; i < 29; ++i) g.NoteSubmittedExtra(2);
    CHECK(g.max_extra_cap() == 2u);
    g.NoteSubmittedExtra(2);
    CHECK(g.max_extra_cap() == 3u);
  }
  CASE("b4.grow_buffer_bytes");
  {
    constexpr uint64_t kMiB = 1ull << 20;
    CHECK(GrowBufferBytes(0, 0) == 0u);
    CHECK(GrowBufferBytes(4 * kMiB, 3 * kMiB) == 4 * kMiB);
    CHECK(GrowBufferBytes(4 * kMiB, 4 * kMiB) == 4 * kMiB);
    CHECK(GrowBufferBytes(0, 1) == 1 * kMiB);
    CHECK(GrowBufferBytes(0, 3 * kMiB + 1) == 4 * kMiB);
    CHECK(GrowBufferBytes(1 * kMiB, 1 * kMiB + 1) == 2 * kMiB);
    CHECK(GrowBufferBytes(10 * kMiB, 10 * kMiB + 1) == 15 * kMiB);
    CHECK(GrowBufferBytes(10 * kMiB, 30 * kMiB) == 30 * kMiB);
  }
  CASE("b4.tex_needs_start_rewind");
  {
    // A texture starting the tick in COPY_DEST (newly created in D3D12TextureCache) has no prior
    // shader-readable state and is overwritten in full by LoadTextureData: needs no start-save rewind.
    CHECK(!TexNeedsStartRewind(true));
    // An existing texture starting in a readable state (e.g. PSR) still requires start-save coverage.
    CHECK(TexNeedsStartRewind(false));
  }
  CASE("b4.budget_guard_late_pass_backpressure");
  {
    BudgetConfig cfg;
    cfg.late_streak_threshold = 2;
    cfg.late_cooldown_ticks = 10;
    cfg.late_cooldown_max_ticks = 40;
    cfg.multi_backoff_ticks = 8;
    cfg.multi_backoff_max_ticks = 32;
    BudgetGuard g(cfg);
    // Real 6.0 ms + pass 6.5 ms fits avail_one (9.767 ms) so BudgetGuard alone would keep submitting,
    // even if queue backlog causes single-pass SlotLatest (+12.50 ms) misses.
    g.ObserveReal(6.0);
    g.ObservePass(6.5, 0.1, 1);
    CHECK(g.AllowedExtraPasses(1) == 1u);

    // 1 isolated late tick does NOT trip cooldown; a clean tick resets the streak.
    g.NotePassPacing(1, 0, 1);
    CHECK(g.cooldown() == 0u);
    CHECK(g.late_bumps() == 0u);
    CHECK(g.AllowedExtraPasses(1) == 1u);
    g.NotePassPacing(1, 1, 0);
    g.NotePassPacing(1, 0, 1);
    CHECK(g.cooldown() == 0u);
    CHECK(g.late_bumps() == 0u);

    // 2nd consecutive single-pass late tick trips exponential cooldown (10 ticks).
    g.NotePassPacing(1, 0, 1);
    CHECK(g.late_bumps() == 1u);
    CHECK(g.cooldown() == 10u);
    CHECK(g.AllowedExtraPasses(1) == 0u);
    CHECK(!g.WantStartSave(1));
    for (int i = 0; i < 9; ++i) g.NoteSkipped();
    CHECK(g.AllowedExtraPasses(1) == 0u);
    g.NoteSkipped();  // 10th skip ends cooldown -> 1 probe allowed
    CHECK(g.cooldown() == 0u);
    CHECK(g.AllowedExtraPasses(1) == 1u);

    // A failed probe while backed off immediately doubles cooldown (20 ticks) without waiting for 2 ticks.
    g.NotePassPacing(1, 0, 1);
    CHECK(g.late_bumps() == 2u);
    CHECK(g.cooldown() == 20u);
    for (int i = 0; i < 20; ++i) g.NoteSkipped();
    CHECK(g.AllowedExtraPasses(1) == 1u);

    // Next failed probe doubles again and caps at late_cooldown_max_ticks (40 ticks).
    g.NotePassPacing(1, 0, 1);
    CHECK(g.cooldown() == 40u);
    for (int i = 0; i < 40; ++i) g.NoteSkipped();
    g.NotePassPacing(1, 0, 1);
    CHECK(g.cooldown() == 40u);
    for (int i = 0; i < 40; ++i) g.NoteSkipped();

    // A clean presented tick resets backoff level so a later isolated late tick does not trip.
    g.NotePassPacing(1, 1, 0);
    g.NotePassPacing(1, 0, 1);
    CHECK(g.cooldown() == 0u);

    // Multi-pass late feedback: partly late ticks step max_extra_cap 3 -> 2 once a third of the last 16 ticks'
    // pictures is missed, without dropping to 60 fps; a complete miss right after that steps down 2 -> 1.
    g.OnSceneEnter();
    g.ObserveReal(2.0);
    g.ObservePass(2.0, 0.05, 1);
    CHECK(g.AllowedExtraPasses(3) == 3u);
    for (int i = 0; i < 15; ++i) g.NotePassPacing(3, 2, 1);
    CHECK(g.max_extra_cap() == 3u);
    CHECK(g.cooldown() == 0u);
    g.NotePassPacing(3, 2, 1);
    CHECK(g.max_extra_cap() == 2u);
    CHECK(g.cooldown() == 0u);
    CHECK(g.AllowedExtraPasses(3) == 2u);
    for (int i = 0; i < 5; ++i) g.NotePassPacing(2, 0, 2);
    CHECK(g.max_extra_cap() == 2u);
    g.NotePassPacing(2, 0, 2);
    CHECK(g.max_extra_cap() == 1u);
    CHECK(g.cooldown() == 0u);
    CHECK(g.AllowedExtraPasses(3) == 1u);
  }
  CASE("b4.budget_guard_start_save_skipped_consistency");
  {
    BudgetGuard g;
    // StartTick sees no headroom (real 8.5 + start 0.2 + pass 7.6 = 16.3 > 15.867) -> skips start save.
    g.ObserveReal(8.5);
    g.ObservePass(7.6, 0.2, 1);
    const bool want_start = g.WantStartSave(3);
    CHECK(!want_start);
    const bool start_skipped_for_guard = !want_start;

    // Mid-tick GpuHarvest observes lighter real frames so AllowedExtraPasses flips 0 -> 1 before Pass().
    g.ObserveReal(4.0);
    g.ObserveReal(4.0);
    CHECK(g.AllowedExtraPasses(3) == 1u);
    // Even though AllowedExtraPasses is now 1, this tick skipped its start save so it must stand down (0).
    CHECK(g.AllowedExtraPassesForTick(3, start_skipped_for_guard) == 0u);
    // Next tick takes its start save (start_skipped_for_guard == false) and runs normally.
    CHECK(g.WantStartSave(3));
    CHECK(g.AllowedExtraPassesForTick(3, false) == 1u);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// budget_guard.h over a whole fight: the guard called in the backends' order, 60 ticks a second, target 240 fps.

// What one tick's multi-pass batch does: pictures shown, and the wait on its fence at the next tick's start.
struct BatchFate {
  uint32_t shown;
  double hold_ms;
};

struct FightTotals {
  uint32_t shown = 0;     // predicted pictures shown
  uint32_t overruns = 0;  // multi-pass ticks with a late picture
  std::vector<uint32_t> overrun_ticks;
};

// The pacing report of a tick comes before the next tick's fence wait when its last slot ran out in time, and after it
// otherwise; the guard must cope with both.
enum class ReportOrder { kPacingFirst, kHoldWaitFirst };

// real_ms, pass_ms: the GPU time of the real frame and of one pass.
template <typename Fate>
FightTotals RunFight(BudgetGuard& g, uint32_t ticks, ReportOrder order, Fate fate, double real_ms = 2.0,
                     double pass_ms = 2.0) {
  FightTotals r;
  g.ObserveReal(real_ms);
  g.ObservePass(pass_ms, 0.05, 1);
  for (uint32_t t = 0; t < ticks; ++t) {
    const uint32_t extra = g.AllowedExtraPasses(3);
    if (extra == 0) {
      g.NoteSkipped();
      continue;
    }
    g.NoteSubmittedExtra(extra);
    const BatchFate f = fate(t, extra);
    r.shown += f.shown;
    if (extra > 1 && f.shown < extra) {
      ++r.overruns;
      r.overrun_ticks.push_back(t);
    }
    if (order == ReportOrder::kHoldWaitFirst && f.hold_ms > 0.0) g.NoteHoldWait(f.hold_ms);
    g.NotePassPacing(extra, f.shown, extra - f.shown);
    if (order == ReportOrder::kPacingFirst && f.hold_ms > 0.0) g.NoteHoldWait(f.hold_ms);
    g.ObserveReal(real_ms);
    g.ObservePass(pass_ms + 0.85 * pass_ms * double(extra - 1u), 0.05, extra);
  }
  return r;
}

// Late ticks at 3 passes until the guard is at one pass, `steady` ticks at 3 passes once it is back there, the late ticks
// again: the ticks at one pass that follow, which tell the back-off level the second time met. `late_at` makes one of
// the steady ticks late.
uint32_t BackoffAfterSteadyTicks(uint32_t steady, uint32_t late_at = UINT32_MAX) {
  BudgetGuard g;
  g.ObserveReal(2.0);
  g.ObservePass(2.0, 0.05, 1);
  auto tick = [&](bool late) {
    const uint32_t extra = g.AllowedExtraPasses(3);
    g.NoteSubmittedExtra(extra);
    g.NotePassPacing(extra, late ? 0u : extra, late ? extra : 0u);
    return extra;
  };
  uint32_t guard = 0;
  while (g.AllowedExtraPasses(3) > 1u && ++guard < 100u) tick(true);
  while (g.AllowedExtraPasses(3) < 3u && ++guard < 5000u) tick(false);
  for (uint32_t i = 0; i < steady; ++i) tick(i == late_at);
  while (g.AllowedExtraPasses(3) > 1u && ++guard < 5000u) tick(true);
  uint32_t at_one = 0;
  while (g.AllowedExtraPasses(3) == 1u && at_one < 5000u) {
    tick(false);
    ++at_one;
  }
  return at_one;
}

void TestGuardOverAFight() {
  constexpr uint32_t kMinute = 3600;
  constexpr uint32_t kTenSeconds = 600;
  CASE("fight.one_late_tick_per_10_s_costs_only_itself");
  {
    // Ample headroom, one wholly late tick every 10 s. NOT a guard that trips on one late tick (it kept about 80%).
    BudgetGuard g;
    const FightTotals r = RunFight(g, kMinute, ReportOrder::kPacingFirst, [](uint32_t t, uint32_t extra) {
      return BatchFate{t % kTenSeconds == 300u ? 0u : extra, 0.0};
    });
    CHECK(r.overruns == 6u);
    CHECK(double(r.shown) >= 0.98 * double(3u * kMinute));
    CHECK(r.shown == 3u * (kMinute - 6u));
  }
  CASE("fight.a_partly_late_tick_per_10_s_costs_only_itself");
  {
    BudgetGuard g;
    const FightTotals r = RunFight(g, kMinute, ReportOrder::kPacingFirst, [](uint32_t t, uint32_t extra) {
      return BatchFate{t % kTenSeconds == 300u ? extra - 1u : extra, 0.0};
    });
    CHECK(r.overruns == 6u);
    CHECK(r.shown == 3u * kMinute - 6u);
  }
  CASE("fight.late_at_every_multi_pass_tick_steps_down_as_before");
  {
    // Six wholly late ticks at 3 passes are a third of the window, six more at 2 passes, and then a probe of one tick
    // after 240, 480 and 600, 600 ... ticks at one pass.
    for (const ReportOrder order : {ReportOrder::kPacingFirst, ReportOrder::kHoldWaitFirst}) {
      BudgetGuard late_only;
      const FightTotals r = RunFight(late_only, kMinute, order, [](uint32_t, uint32_t extra) {
        return BatchFate{extra > 1u ? 0u : extra, 0.0};
      });
      CHECK(r.overruns <= 18u);
      CHECK(r.overruns >= 14u);  // it still tries again
      // The back-off grows: each wait is at least as long as the one before, up to the 10 s limit.
      bool grows = r.overrun_ticks.size() >= 14u;
      for (size_t i = 13; i < r.overrun_ticks.size(); ++i) {
        grows = grows && r.overrun_ticks[i] - r.overrun_ticks[i - 1] >= r.overrun_ticks[i - 1] - r.overrun_ticks[i - 2];
      }
      CHECK(grows);
      CHECK(!r.overrun_ticks.empty() && r.overrun_ticks.size() >= 2u &&
            r.overrun_ticks.back() - r.overrun_ticks[r.overrun_ticks.size() - 2] >= 600u);

      // The same with the wait on the pass fence that such a tick also brings.
      BudgetGuard late_and_held;
      const FightTotals h = RunFight(late_and_held, kMinute, order, [](uint32_t, uint32_t extra) {
        return extra > 1u ? BatchFate{0u, 3.0} : BatchFate{extra, 0.0};
      });
      // Each wait delays a real picture: three of them at 3 passes, not six, and three at 2; the next try is 240 ticks on.
      CHECK(h.overrun_ticks.size() >= 7u && h.overrun_ticks[5] == 5u && h.overrun_ticks[6] == 246u);
      CHECK(h.overruns <= 12u);
    }
  }
  CASE("fight.a_hitch_of_four_ticks_keeps_two_passes");
  {
    // Ample headroom, and every 10 s four ticks in a row that miss everything and are waited for. The first three take
    // the third pass away. NOT a guard that lets the fourth take the second one too: 240 of 600 ticks at one pass.
    for (const ReportOrder order : {ReportOrder::kPacingFirst, ReportOrder::kHoldWaitFirst}) {
      BudgetGuard g;
      uint32_t at_one = 0;
      const FightTotals r = RunFight(g, kMinute, order, [&](uint32_t t, uint32_t extra) {
        at_one += extra == 1u;
        const uint32_t at = t % kTenSeconds;
        return at >= 300u && at < 304u ? BatchFate{0u, 3.0} : BatchFate{extra, 0.0};
      });
      CHECK(at_one == 0u);
      CHECK(r.overruns == 24u);
      CHECK(double(r.shown) >= 0.9 * double(3u * kMinute));
    }
  }
  CASE("fight.three_passes_never_fit_two_do");
  {
    // Clean ticks at 2 passes say nothing about 3. NOT a level that sinks on any clean tick: it tries 3 passes again
    // every few seconds for the whole fight.
    BudgetGuard g;
    const FightTotals r = RunFight(g, kMinute, ReportOrder::kPacingFirst, [](uint32_t, uint32_t extra) {
      return BatchFate{extra > 2u ? 0u : extra, 0.0};
    });
    CHECK(r.overruns <= 13u);
    BudgetGuard p;
    const FightTotals q = RunFight(p, kMinute, ReportOrder::kPacingFirst, [](uint32_t, uint32_t extra) {
      return BatchFate{extra > 2u ? 2u : extra, 0.0};
    });
    // One picture of three missed at every tick: a window of them per try.
    CHECK(q.overruns <= 16u * 8u);
  }
  CASE("fight.the_backoff_level_sinks_one_step_per_120_steady_ticks");
  {
    // Going down to one pass charges two levels, and the ticks at 2 passes on the way back up give the one charged there
    // back. The wait at one pass is 120 << (level + 1): 480 at level 1, 240 at level 0. The late ticks of the second time
    // that come before its step down (five) are at 3 passes too.
    CHECK(BackoffAfterSteadyTicks(1) == 480u);
    CHECK(BackoffAfterSteadyTicks(114) == 480u);
    CHECK(BackoffAfterSteadyTicks(115) == 240u);
    CHECK(BackoffAfterSteadyTicks(2000) == 240u);
    // NOT in a row: with a late tick now and then, as any PC has, the level would never sink.
    CHECK(BackoffAfterSteadyTicks(115, 60) == 240u);
  }
  CASE("fight.a_hold_wait_per_second_costs_only_its_tick");
  {
    // A hitch makes the pictures late and holds the next tick up. NOT a guard that takes one such wait for a GPU that
    // cannot keep up: it kept 1.3 of 3 pictures on a PC whose GPU was 20% busy.
    for (const ReportOrder order : {ReportOrder::kPacingFirst, ReportOrder::kHoldWaitFirst}) {
      BudgetGuard g;
      const FightTotals r = RunFight(g, kMinute, order, [](uint32_t t, uint32_t extra) {
        return t % 60u == 30u ? BatchFate{0u, 12.0} : BatchFate{extra, 0.0};
      });
      CHECK(r.overruns == 60u);
      CHECK(g.hold_wait_bumps() == 60u);
      CHECK(r.shown == 3u * (kMinute - 60u));
    }
  }
  CASE("fight.hold_waits_that_keep_coming_step_down");
  {
    // Every fifth tick holds the next one up: twelve delayed real pictures a second. NOT a guard that ignores waits.
    BudgetGuard g;
    const FightTotals r = RunFight(g, kMinute, ReportOrder::kPacingFirst, [](uint32_t t, uint32_t extra) {
      return t % 5u == 0u && extra > 1u ? BatchFate{0u, 3.0} : BatchFate{extra, 0.0};
    });
    CHECK(r.overruns <= 60u);
    CHECK(r.overruns >= 6u);
  }
  CASE("fight.one_overrun_is_charged_once");
  {
    // The step down comes with the wait; the same batch's pacing report after it is about a count already given up.
    BudgetGuard g;
    for (int i = 0; i < 4; ++i) g.NotePassPacing(3, 0, 3);
    g.NoteSubmittedExtra(3);
    g.NoteHoldWait(5.0);
    CHECK(g.max_extra_cap() == 3u);
    g.NoteHoldWait(5.0);
    CHECK(g.max_extra_cap() == 2u);
    g.NotePassPacing(3, 0, 3);
    CHECK(g.max_extra_cap() == 2u);
    // Nor is it in the window of the new count: one shown tick and five late ones are no second step.
    g.NotePassPacing(2, 2, 0);
    for (int i = 0; i < 5; ++i) g.NotePassPacing(2, 0, 2);
    CHECK(g.max_extra_cap() == 2u);
  }
  CASE("fight.single_pass_ticks_have_their_own_streak_and_level");
  {
    // Two late single-pass ticks with a multi-pass tick between them are not two in a row.
    for (const uint32_t shown : {0u, 3u}) {
      BudgetGuard g;
      g.NotePassPacing(1, 0, 1);
      g.NotePassPacing(3, shown, 3u - shown);
      g.NotePassPacing(1, 0, 1);
      CHECK(g.cooldown() == 0u);
      g.NotePassPacing(1, 0, 1);
      CHECK(g.cooldown() == 30u);
    }
    // After a cooldown one late tick is enough for the next, until every picture of a tick was shown.
    for (const uint32_t shown : {2u, 3u}) {
      BudgetGuard g;
      g.NotePassPacing(1, 0, 1);
      g.NotePassPacing(1, 0, 1);
      for (int i = 0; i < 30; ++i) g.NoteSkipped();
      g.NotePassPacing(3, shown, 3u - shown);
      g.NotePassPacing(1, 0, 1);
      CHECK(g.cooldown() == (shown == 3u ? 0u : 60u));
    }
  }
}

// Late ticks that are neither single nor in a row, and a GPU whose estimates never allow three passes.
void TestGuardLatePatterns() {
  constexpr uint32_t kMinute = 3600;
  CASE("fight.two_pass_gpu_one_late_tick_costs_only_itself_after_a_step_down");
  {
    // Real 5 ms and pass 5 ms leave room for two passes. The first six ticks are late, which gives 120 ticks at one
    // pass; from then on one late tick every 10 s. The cap goes back up to 3, a count this GPU never tries: NOT a guard
    // that takes the cap for unconfirmed for ever and steps down at each single late tick.
    BudgetGuard g;
    const FightTotals r = RunFight(
        g, kMinute, ReportOrder::kPacingFirst,
        [](uint32_t t, uint32_t extra) {
          return BatchFate{t < 6u || t % 600u == 599u ? 0u : extra, 0.0};
        },
        5.0, 5.0);
    CHECK(r.overruns == 6u + 6u);
    CHECK(r.shown == 2u * kMinute - 6u * 2u - 120u - 6u * 2u);
    CHECK(g.max_extra_cap() == 3u);
  }
  CASE("fight.wholly_late_at_every_third_tick_steps_down");
  {
    // Never two in a row, and a third of the pictures lost. NOT a guard that only looks at streaks: 1200 overruns.
    BudgetGuard g;
    const FightTotals r = RunFight(g, kMinute, ReportOrder::kPacingFirst, [](uint32_t t, uint32_t extra) {
      return BatchFate{t % 3u == 0u ? 0u : extra, 0.0};
    });
    CHECK(r.overruns <= 80u);
    CHECK(r.overruns >= 6u);  // it still tries again
  }
  CASE("fight.six_wholly_late_ticks_in_sixteen");
  {
    const auto pattern = [](std::initializer_list<int> late, int ticks) {
      BudgetGuard g;
      for (int i = 0; i < ticks; ++i) {
        const bool l = std::find(late.begin(), late.end(), i) != late.end();
        g.NotePassPacing(3, l ? 0u : 3u, l ? 3u : 0u);
      }
      return g.max_extra_cap();
    };
    CHECK(pattern({0, 1, 2, 3, 4}, 16) == 3u);       // five
    CHECK(pattern({0, 1, 2, 3, 4, 5}, 6) == 2u);     // six in a row
    CHECK(pattern({0, 3, 6, 9, 12, 15}, 16) == 2u);  // the first and the sixteenth
    CHECK(pattern({0, 3, 6, 9, 12, 16}, 17) == 3u);  // the first and the seventeenth
  }
  CASE("fight.partly_late_ticks_now_and_then_cost_only_themselves");
  {
    // One of three pictures late at every third tick: stepping down would cost more pictures than it saves.
    BudgetGuard g;
    const FightTotals r = RunFight(g, kMinute, ReportOrder::kPacingFirst, [](uint32_t t, uint32_t extra) {
      return BatchFate{t % 3u == 0u && extra > 1u ? extra - 1u : extra, 0.0};
    });
    CHECK(r.shown == 3u * kMinute - kMinute / 3u);
  }
  CASE("fight.what_counts_in_the_window");
  {
    // Pictures count, not ticks: a third of a tick's pictures is a third of a wholly late tick.
    BudgetGuard partly;
    for (int i = 0; i < 4; ++i) partly.NotePassPacing(3, 0, 3);
    for (int i = 0; i < 3; ++i) partly.NotePassPacing(3, 2, 1);
    CHECK(partly.max_extra_cap() == 3u);
    partly.NotePassPacing(3, 2, 1);
    CHECK(partly.max_extra_cap() == 2u);
    // Late ticks with a single pass have their own cooldown and do not count.
    BudgetGuard single;
    for (int i = 0; i < 5; ++i) {
      single.NotePassPacing(1, 0, 1);
      single.NotePassPacing(1, 1, 0);
    }
    single.NotePassPacing(3, 0, 3);
    CHECK(single.max_extra_cap() == 3u);
    // A step down starts the window again: at two passes, one shown tick and five late ones are no second step.
    BudgetGuard again;
    for (int i = 0; i < 6; ++i) again.NotePassPacing(3, 0, 3);
    CHECK(again.max_extra_cap() == 2u);
    again.NotePassPacing(2, 2, 0);
    for (int i = 0; i < 5; ++i) again.NotePassPacing(2, 0, 2);
    CHECK(again.max_extra_cap() == 2u);
    again.NotePassPacing(2, 0, 2);
    CHECK(again.max_extra_cap() == 1u);
  }
  CASE("fight.a_new_scene_forgets_the_late_ticks");
  {
    BudgetGuard g;
    for (int i = 0; i < 5; ++i) g.NotePassPacing(3, 0, 3);
    g.OnSceneEnter();
    g.NotePassPacing(3, 0, 3);
    CHECK(g.max_extra_cap() == 3u);
    CHECK(g.late_bumps() == 0u);
  }
}

// scene.h SceneSpan: which gaps between fight ticks keep what the budget guard learnt.
void TestSceneSpan() {
  CASE("scene_span.first_fight");
  {
    const SceneSpan span;
    CHECK(span.IsNewScene(0));
    CHECK(span.IsNewScene(1));
    CHECK(span.IsNewScene(100000));
  }
  CASE("scene_span.gap_lengths");
  {
    SceneSpan span;
    span.NoteFightSwap(1000);
    CHECK(!span.IsNewScene(1001));  // no swap without a fight tick
    CHECK(!span.IsNewScene(1003));  // one scene discontinuity: the gate is shut at two swaps
    CHECK(!span.IsNewScene(1000 + kSceneGapSwaps));      // 29 swaps between
    CHECK(span.IsNewScene(1000 + kSceneGapSwaps + 1));   // exactly 30
    CHECK(span.IsNewScene(1000 + 3600));
    span.NoteFightSwap(5000);  // measured from the newest fight tick
    CHECK(!span.IsNewScene(5003));
  }
  CASE("scene_span.swap_numbers_wrap");
  {
    SceneSpan span;
    span.NoteFightSwap(0xFFFFFFFEu);
    CHECK(!span.IsNewScene(1));
    CHECK(span.IsNewScene(40));
  }
  CASE("scene_span.rollbacks_do_not_make_the_guard_try_again");
  {
    // A minute of a fight on a GPU that never makes a multi-pass tick, a rollback every second (two swaps without a
    // fight tick each). The guard is asked as the backends ask it. NOT a guard that starts over at every rollback:
    // overrunning ticks after each of them.
    constexpr uint32_t kMinute = 3600;
    BudgetGuard g;
    SceneSpan span;
    bool in_fight = false;
    uint32_t new_scenes = 0;
    uint32_t overruns = 0;
    for (uint32_t swap = 10; swap < 10 + kMinute; ++swap) {
      if (swap % 60u >= 58u) {
        in_fight = false;
        continue;
      }
      if (!in_fight) {
        in_fight = true;
        if (span.IsNewScene(swap)) {
          g.OnSceneEnter();
          ++new_scenes;
        }
      }
      span.NoteFightSwap(swap);
      const uint32_t extra = g.AllowedExtraPasses(3);
      if (extra == 0) {
        g.NoteSkipped();
      } else {
        g.NoteSubmittedExtra(extra);
        const uint32_t shown = extra > 1 ? 0u : extra;
        if (extra > 1) ++overruns;
        g.NotePassPacing(extra, shown, extra - shown);
        g.ObservePass(2.0 + 1.7 * double(extra - 1u), 0.05, extra);
      }
      g.ObserveReal(2.0);
    }
    CHECK(new_scenes == 1u);
    CHECK(overruns <= 18u);
    CHECK(overruns >= 4u);
  }
}

void TestVkPassHelpers() {
  CASE("vk.pass_helpers");
  {
    // VkTexNeedsStartRewind: UNDEFINED or TRANSFER_DST_OPTIMAL textures are freshly initialized and need no
    // start-save rewind; pre-existing shader-read/general textures require rewind.
    constexpr bool kRewindUndef = VkTexNeedsStartRewind(true, false);
    constexpr bool kRewindTransferDst = VkTexNeedsStartRewind(false, true);
    constexpr bool kRewindBoth = VkTexNeedsStartRewind(true, true);
    constexpr bool kRewindExisting = VkTexNeedsStartRewind(false, false);
    CHECK(!kRewindUndef);
    CHECK(!kRewindTransferDst);
    CHECK(!kRewindBoth);
    CHECK(kRewindExisting);

    // AlignUpU64: alignment <= 1 returns value unchanged; multiples remain exact; overflow-safe.
    constexpr uint64_t kAlign0 = AlignUpU64(0, 256);
    constexpr uint64_t kAlign1 = AlignUpU64(1, 256);
    constexpr uint64_t kAlign256 = AlignUpU64(256, 256);
    constexpr uint64_t kAlign4096 = AlignUpU64(4096, 64);
    constexpr uint64_t kAlignZero = AlignUpU64(17, 0);
    CHECK(kAlign0 == 0u);
    CHECK(kAlign1 == 256u);
    CHECK(kAlign256 == 256u);
    CHECK(kAlign4096 == 4096u);
    CHECK(kAlignZero == 17u);
    CHECK(AlignUpU64(17, 1) == 17u);
    CHECK(AlignUpU64(UINT64_MAX - 5, 256) >= UINT64_MAX - 5);

    // UboSliceFits: overflow-safe bounds check for uniform buffer dynamic slice.
    constexpr bool kFitExact = UboSliceFits(0, 4096, 4096);
    constexpr bool kFitPastEnd = UboSliceFits(256, 4096, 4096);
    constexpr bool kFitOffset = UboSliceFits(256, 4096, 4352);
    constexpr bool kFitOverflow = UboSliceFits(UINT64_MAX - 10, 4096, UINT64_MAX);
    CHECK(kFitExact);
    CHECK(!kFitPastEnd);
    CHECK(kFitOffset);
    CHECK(!kFitOverflow);

    // ClampExtraPasses: min(allowed, cap) for Vulkan pass-count capping.
    constexpr uint32_t kClamp3_1 = ClampExtraPasses(3, 1);
    constexpr uint32_t kClamp0_1 = ClampExtraPasses(0, 1);
    constexpr uint32_t kClamp2_3 = ClampExtraPasses(2, 3);
    CHECK(kClamp3_1 == 1u);
    CHECK(kClamp0_1 == 0u);
    CHECK(kClamp2_3 == 2u);

    // LateWindow fallback verification: when GPU timestamps are unavailable, 6 late frames in a 60-frame
    // window trip LateWindow standdown cleanly.
    LateWindow w(kStage1LateWindow, kStage1LateLimit, kStage1LateHold);
    Feed(w, 54, true, false);
    Feed(w, 5, true, true);
    CHECK(w.Allowed());
    w.Note(true, true);
    CHECK(!w.Allowed());
    w.Reset();
    CHECK(w.Allowed());
  }
  {
    CASE("cam_fallback.rows_and_predict");
    const Regs cam_n = Cam(2.0f);
    const Regs cam_p = Cam(1.0f);
    uint32_t packed[kPredRegCount];
    for (uint32_t r = 0; r < kPredRegCount; ++r) packed[r] = r;

    // Group 0 (c21-c24) matches cam_n -> rows 0..3 selected and predicted at t=0.5.
    const uint32_t rows0 = CameraFallbackRows(cam_n.v.data(), kCamBits, packed, cam_n.v.data());
    CHECK(rows0 == 0xFu);
    std::array<uint32_t, kPredFloatCount> out{};
    PredictCameraFallbackRows(cam_n.v.data(), cam_p.v.data(), rows0, 0.5f, out.data());
    for (uint32_t i = 0; i < 16; ++i) {
      CHECK(out[i] == PredictBits(Bits(cam_n.v[i]), Bits(cam_p.v[i]), 0.5f));
    }

    // Group 5 (c29-c32, bits 20..23, floats 80..95) matches cam_n -> rows 20..23 selected and predicted.
    Regs r5 = Base();
    std::memcpy(&r5.v[80], cam_n.v.data(), 16 * sizeof(float));
    const uint32_t rows5 = CameraFallbackRows(r5.v.data(), 0xFu << 20, packed, cam_n.v.data());
    CHECK(rows5 == (0xFu << 20));
    out.fill(0);
    PredictCameraFallbackRows(cam_n.v.data(), cam_p.v.data(), rows5, 0.5f, out.data());
    for (uint32_t i = 0; i < 16; ++i) {
      CHECK(out[80 + i] == PredictBits(Bits(cam_n.v[i]), Bits(cam_p.v[i]), 0.5f));
    }

    // Non-matching matrix (e.g. 2D HUD / shadow MVP / per-object MVP) -> 0.
    Regs other = cam_n;
    other.v[3] += 0.25f;
    CHECK(CameraFallbackRows(other.v.data(), kCamBits, packed, cam_n.v.data()) == 0u);

    // Partial used mask (only 3 of 4 camera rows) -> 0.
    CHECK(CameraFallbackRows(cam_n.v.data(), 0x7u, packed, cam_n.v.data()) == 0u);

    // Unpacked row (packed[2] == UINT32_MAX) is omitted from returned bitmask.
    packed[2] = UINT32_MAX;
    CHECK(CameraFallbackRows(cam_n.v.data(), kCamBits, packed, cam_n.v.data()) == 0xBu);
  }
}

void TestGuardRollbackAndCpuBudget() {
  CASE("rollback_churn.isolated_drains_keep_240fps");
  {
    // A fast GPU (real 2 ms, pass 2 ms) running 240 fps with only 1-2 isolated rollbacks in a 0.5 s window
    // keeps max_extra_cap == 3 and zero cooldown (clean online & offline untouched).
    BudgetGuard g;
    g.ObserveReal(2.0);
    g.ObservePass(5.0, 0.2, 3);
    g.NoteSubmittedExtra(3);
    g.NoteRollbackDrain(100);
    g.NoteRollbackDrain(115);
    CHECK(g.max_extra_cap() == 3u);
    CHECK(g.cooldown() == 0u);
    CHECK(g.rollback_bumps() == 0u);
    CHECK(g.AllowedExtraPasses(3) == 3u);
  }
  CASE("rollback_churn.sustained_drains_step_down_and_recover");
  {
    // 3+ rollback drains within 30 fight swaps (~6+ rollbacks/sec, like Jeff's 079.log Matches 2-8)
    // step multi-pass cap down 3 -> 2 -> 1 (240 -> 180 -> 120 fps) to cut CPU/GPU drain stalls 2-3x,
    // and smoothly recover back up after clean steady ticks.
    BudgetGuard g;
    g.ObserveReal(2.0);
    g.ObservePass(4.0, 0.1, 3);
    g.NoteSubmittedExtra(3);
    g.NoteRollbackDrain(100);
    g.NoteRollbackDrain(108);
    CHECK(g.max_extra_cap() == 3u);
    g.NoteRollbackDrain(116);  // 3rd drain within 30 swaps -> step 3 -> 2
    CHECK(g.max_extra_cap() == 2u);
    CHECK(g.rollback_bumps() == 1u);
    CHECK(g.AllowedExtraPasses(3) == 2u);

    // Continued rollback churn at cap 2 steps down 2 -> 1 (120 fps).
    g.NoteSubmittedExtra(2);
    g.NoteRollbackDrain(122);
    g.NoteRollbackDrain(130);
    g.NoteRollbackDrain(136);
    CHECK(g.max_extra_cap() == 1u);
    CHECK(g.rollback_bumps() == 2u);
    CHECK(g.AllowedExtraPasses(3) == 1u);

    // Quiet play recovers cap back toward 3.
    for (int i = 0; i < 600; ++i) g.NoteSubmittedExtra(g.AllowedExtraPasses(3));
    CHECK(g.max_extra_cap() >= 2u);
  }
  CASE("rollback_churn.storm_triggers_brief_cooldown_then_recovers");
  {
    // Extreme rollback storm (>= 8 drains in 30 swaps, like rb=20-39/s in 079.log M1/M6/M8) at cap 1
    // triggers a brief cooldown so the GPU command thread stays clear for DrainGpu, then resumes cleanly.
    BudgetGuard g;
    g.ObserveReal(2.0);
    g.ObservePass(2.0, 0.1, 1);
    g.NoteSubmittedExtra(3);
    for (uint32_t i = 0; i < 6; ++i) g.NoteRollbackDrain(200 + i * 2);
    CHECK(g.max_extra_cap() == 1u);
    // Storm continues at cap 1: 8 drains inside 30 swaps triggers cooldown.
    for (uint32_t i = 0; i < 8; ++i) g.NoteRollbackDrain(220 + i * 2);
    CHECK(g.cooldown() > 0u);
    CHECK(g.AllowedExtraPasses(3) == 0u);
    const uint32_t cd = g.cooldown();
    for (uint32_t i = 0; i < cd; ++i) g.NoteSkipped();
    CHECK(g.cooldown() == 0u);
    CHECK(g.AllowedExtraPasses(3) == 1u);
  }
  CASE("rollback_churn.scene_enter_clears_history");
  {
    BudgetGuard g;
    g.NoteRollbackDrain(10);
    g.NoteRollbackDrain(15);
    g.OnSceneEnter();
    g.NoteRollbackDrain(20);
    CHECK(g.max_extra_cap() == 3u);
    CHECK(g.rollback_bumps() == 0u);
  }
  CASE("pass_cpu.heavy_multipass_cpu_steps_down_even_on_fast_gpu");
  {
    // Ryzen 5800XT + RTX 5080 scenario (079.log): GPU finishes 3 passes fast (2 ms real, 4 ms GPU),
    // but CPU RecordPass takes 4.0 ms (> 2.5 ms multi-pass CPU limit), leaving the GPU command thread
    // trailing behind the guest CPU. BudgetGuard steps 3 -> 2 -> 1 without ever dropping below 1 pass (120 fps).
    BudgetGuard g;
    g.ObserveReal(2.0);
    g.ObservePass(4.0, 0.1, 3);
    for (int i = 0; i < 12; ++i) {
      const uint32_t extra = g.AllowedExtraPasses(3);
      g.NoteSubmittedExtra(extra);
      g.ObservePassCpu(extra == 3 ? 4.0 : (extra == 2 ? 2.8 : 1.3), extra);
    }
    CHECK(g.max_extra_cap() == 1u);
    CHECK(g.AllowedExtraPasses(3) == 1u);
    CHECK(g.pass_cpu_est_ms() > 0.0);

    // Fast CPU (0.8 ms for 3 passes) stays at 3 passes with zero step-downs.
    BudgetGuard fast;
    fast.ObserveReal(2.0);
    fast.ObservePass(4.0, 0.1, 3);
    for (int i = 0; i < 30; ++i) {
      fast.NoteSubmittedExtra(3);
      fast.ObservePassCpu(0.8, 3);
    }
    CHECK(fast.max_extra_cap() == 3u);
    CHECK(fast.AllowedExtraPasses(3) == 3u);
  }
}

}  // namespace

int main() {
#ifdef _WIN32
  SetErrorMode(0x0001u | 0x0002u);  // SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX
#endif
  const char* pl = std::getenv("UNLOCKED_TEST_PASS_LINES");
  g_pass_lines = pl != nullptr && pl[0] == '1';
  std::printf("unlocked_host_test start: %s\n", __FILE__);
  std::fflush(stdout);
  TestChooseRate();
  TestStandDownName();
  TestRegsDistance();
  TestPredictBits();
  TestSelectCamera();
  TestCameraStep();
  TestIsCut();
  TestDrawStep();
  TestDampFor();
  TestPairing();
  TestPacing();
  TestLateWindow();
  TestSceneGate();
  TestReclaimCap();
  TestHoldMachine();
  TestPassRules();
  TestScaledClass();
  TestConstCopies();
  TestGpuTime();
  TestBatch4();
  TestGuardOverAFight();
  TestGuardLatePatterns();
  TestSceneSpan();
  TestVkPassHelpers();
  TestGuardRollbackAndCpuBudget();
  (void)FromBits;
  if (g_failures != 0) {
    std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures);
    return 1;
  }
  std::printf("PASSED: %d checks, 0 failures\n", g_checks);
  return 0;
}
