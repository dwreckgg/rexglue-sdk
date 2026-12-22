// Standalone host test for rex/hid/pad_calibration.h (no SDL, no Catch2).
#include <rex/hid/pad_calibration.h>
#include <rex/hid/pad_remap.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool ok, const char* expr, int line) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
  }
}

#define EXPECT(expr) Check((expr), #expr, __LINE__)
#define EXPECT_NEAR(a, b, tol) Check(std::abs(int(a) - int(b)) <= (tol), #a " ~= " #b, __LINE__)

using namespace rex::hid;

void TestDefaultIdentity() {
  PadCalibration cal{};
  EXPECT(cal.IsDefault());
  EXPECT(cal.left.IsDefault());
  EXPECT(cal.right.IsDefault());
  EXPECT(FormatPadCalibration(cal).empty());

  PadState raw{};
  raw.buttons = kPadA | kPadGuide | kPadDPadLeft;
  raw.left_trigger = 17;
  raw.right_trigger = 200;
  raw.thumb_lx = -32768;
  raw.thumb_ly = 32767;
  raw.thumb_rx = -1;
  raw.thumb_ry = 0;

  PadState out = ApplyPadCalibration(cal, raw);
  EXPECT(out.buttons == raw.buttons);
  EXPECT(out.left_trigger == raw.left_trigger);
  EXPECT(out.right_trigger == raw.right_trigger);
  EXPECT(out.thumb_lx == raw.thumb_lx);
  EXPECT(out.thumb_ly == raw.thumb_ly);
  EXPECT(out.thumb_rx == raw.thumb_rx);
  EXPECT(out.thumb_ry == raw.thumb_ry);
}

void TestRecenterAndInt16Extremes() {
  // Review Focus #1: -32768 with positive center offset must not overflow i16.
  StickCalibration cal{};
  EXPECT(CaptureStickCenter(2000, -1500, &cal));
  EXPECT(!cal.IsDefault());
  EXPECT(cal.center_x == 2000);
  EXPECT(cal.center_y == -1500);
  EXPECT(!cal.has_range);

  // Neutral maps to (0, 0).
  const StickAxes neutral = ApplyStickCalibration(cal, 2000, -1500);
  EXPECT(neutral.x == 0);
  EXPECT(neutral.y == 0);

  // Full positive & negative physical extremes still reach full +/- range without overflow.
  const StickAxes pos = ApplyStickCalibration(cal, 32767, 32767);
  EXPECT(pos.x == 32767);
  EXPECT(pos.y == 32767);

  const StickAxes neg = ApplyStickCalibration(cal, -32768, -32768);
  EXPECT(neg.x == -32768);
  EXPECT(neg.y == -32768);

  // Worst-case center offset (+16384, -16384) with (-32768, +32767).
  StickCalibration extreme{};
  EXPECT(CaptureStickCenter(16384, -16384, &extreme));
  const StickAxes ex = ApplyStickCalibration(extreme, -32768, 32767);
  EXPECT(ex.x == -32768);
  EXPECT(ex.y == 32767);
}

void TestFullRangeSweepNormalization() {
  StickCalibration cal{};
  EXPECT(FinalizeStickRange(500, -500, -24000, 25000, -25000, 24000, &cal));
  EXPECT(cal.has_range);
  EXPECT(cal.center_x == 500);
  EXPECT(cal.center_y == -500);
  EXPECT(cal.min_x == -24000);
  EXPECT(cal.max_x == 25000);
  EXPECT(cal.min_y == -25000);
  EXPECT(cal.max_y == 24000);

  // Center -> 0,0.
  const StickAxes mid = ApplyStickCalibration(cal, 500, -500);
  EXPECT(mid.x == 0);
  EXPECT(mid.y == 0);

  // Recorded outer rim -> full +/- range.
  const StickAxes pos_x = ApplyStickCalibration(cal, 25000, -500);
  EXPECT(pos_x.x == 32767);
  EXPECT(pos_x.y == 0);

  const StickAxes neg_x = ApplyStickCalibration(cal, -24000, -500);
  EXPECT(neg_x.x == -32768);
  EXPECT(neg_x.y == 0);

  // Beyond recorded bounds clamps cleanly.
  const StickAxes over = ApplyStickCalibration(cal, 30000, -30000);
  EXPECT(over.x == 32767);
  EXPECT(over.y == -32768);
}

void TestCircularRadialDeadzoneAllQuadrants() {
  StickCalibration cal{};
  cal.deadzone_pct = 20;  // 20% radial deadzone (~6553.4)

  // Inside deadzone in all 4 quadrants + axes -> (0, 0).
  const StickAxes inside_cases[] = {
      ApplyStickCalibration(cal, 6000, 0),     ApplyStickCalibration(cal, -6000, 0),
      ApplyStickCalibration(cal, 0, 6000),     ApplyStickCalibration(cal, 0, -6000),
      ApplyStickCalibration(cal, 4000, 4000),  ApplyStickCalibration(cal, -4000, 4000),
      ApplyStickCalibration(cal, -4000, -4000), ApplyStickCalibration(cal, 4000, -4000),
  };
  for (const StickAxes& a : inside_cases) {
    EXPECT(a.x == 0 && a.y == 0);
  }

  // Smooth rescaling outside deadzone: 60% along +X -> (0.60 - 0.20) / 0.80 = 0.50 -> ~16384.
  const StickAxes mid_pos = ApplyStickCalibration(cal, 19660, 0);
  EXPECT_NEAR(mid_pos.x, 16384, 2);
  EXPECT(mid_pos.y == 0);

  // Negative axis symmetry: -60% along -X -> -0.50 -> ~-16384.
  const StickAxes mid_neg = ApplyStickCalibration(cal, -19661, 0);
  EXPECT_NEAR(mid_neg.x, -16384, 2);
  EXPECT(mid_neg.y == 0);

  // Quadrant 3 diagonal outside deadzone: (-0.6, -0.6), r=0.8485 -> smooth non-zero in Q3.
  const StickAxes q3 = ApplyStickCalibration(cal, -19661, -19661);
  EXPECT(q3.x < -15000 && q3.y < -15000);
  EXPECT_NEAR(q3.x, q3.y, 2);

  // Full rim reaches full output.
  const StickAxes rim_pos = ApplyStickCalibration(cal, 32767, 0);
  EXPECT(rim_pos.x == 32767);
  const StickAxes rim_neg = ApplyStickCalibration(cal, -32768, 0);
  EXPECT(rim_neg.x == -32768);
}

void TestTriggerThresholdsAndRemapComposition() {
  // Default (0) passes through untouched.
  for (int v : {0, 1, 15, 30, 31, 32, 128, 255}) {
    EXPECT(ApplyTriggerThreshold(static_cast<u8>(v), 0) == static_cast<u8>(v));
  }

  // Hair-trigger (10): below -> 0, at/above -> 255.
  EXPECT(ApplyTriggerThreshold(9, 10) == 0);
  EXPECT(ApplyTriggerThreshold(10, 10) == 255);
  EXPECT(ApplyTriggerThreshold(255, 10) == 255);

  // High bump-resistant threshold (180).
  EXPECT(ApplyTriggerThreshold(179, 180) == 0);
  EXPECT(ApplyTriggerThreshold(180, 180) == 255);

  // Composition with ApplyPadRemap (A=LT).
  PadRemap remap{};
  EXPECT(ParsePadRemap("A=LT", &remap));

  PadCalibration hair{};
  hair.left_trigger_threshold = 10;
  PadState raw_light{};
  raw_light.left_trigger = 12;  // below default 31, above custom 10
  PadState mapped_hair = ApplyPadRemap(remap, ApplyPadCalibration(hair, raw_light));
  EXPECT((mapped_hair.buttons & kPadA) != 0);

  PadCalibration stiff{};
  stiff.left_trigger_threshold = 180;
  PadState raw_mid{};
  raw_mid.left_trigger = 100;  // above default 31, below custom 180
  PadState mapped_stiff = ApplyPadRemap(remap, ApplyPadCalibration(stiff, raw_mid));
  EXPECT((mapped_stiff.buttons & kPadA) == 0);
}

void TestValidationHelpers() {
  StickCalibration cal{};
  cal.has_range = true;
  cal.center_x = 100;
  cal.min_x = -20000;
  cal.max_x = 20000;
  cal.min_y = -20000;
  cal.max_y = 20000;

  // Rejects stick held past kMaxCenterOffset (16384), leaving cal unchanged.
  EXPECT(!CaptureStickCenter(16385, 0, &cal));
  EXPECT(!CaptureStickCenter(0, -16385, &cal));
  EXPECT(cal.center_x == 100 && cal.has_range);

  // Accepts boundary 16384 and clears has_range.
  EXPECT(CaptureStickCenter(16384, -16384, &cal));
  EXPECT(cal.center_x == 16384 && cal.center_y == -16384 && !cal.has_range);

  // FinalizeStickRange rejects invalid center leaving cal untouched.
  EXPECT(!FinalizeStickRange(20000, 0, -30000, 30000, -30000, 30000, &cal));
  EXPECT(cal.center_x == 16384);

  // FinalizeStickRange with valid center but insufficient span updates center and clears has_range.
  StickCalibration partial{};
  partial.has_range = true;
  EXPECT(!FinalizeStickRange(300, -200, -5000, 5000, -20000, 20000, &partial));
  EXPECT(partial.center_x == 300 && partial.center_y == -200);
  EXPECT(!partial.has_range);
}

void TestParseFormatRoundTripAndHostileInput() {
  PadCalibration parsed{};
  EXPECT(ParsePadCalibration("", &parsed));
  EXPECT(parsed.IsDefault());

  PadCalibration full{};
  full.left.deadzone_pct = 15;
  full.right.deadzone_pct = 25;
  full.left_trigger_threshold = 40;
  full.right_trigger_threshold = 190;
  EXPECT(FinalizeStickRange(120, -85, -26000, 27000, -25000, 26500, &full.left));
  EXPECT(CaptureStickCenter(-400, 300, &full.right));

  const std::string text = FormatPadCalibration(full);
  EXPECT(!text.empty());
  PadCalibration roundtrip{};
  EXPECT(ParsePadCalibration(text, &roundtrip));
  EXPECT(roundtrip == full);

  // Review Focus #3: hostile / malformed TOML values never crash/NaN and keep valid fields.
  PadCalibration hostile{};
  EXPECT(!ParsePadCalibration(
      "ldz=12,rdz=999,lt=255,rt=80,lc=32000:0,rc=-500:400,lr=100:100:0:0,rr=5000:-5000:-20000:20000,bogus=1",
      &hostile));
  EXPECT(hostile.left.deadzone_pct == 12);
  EXPECT(hostile.right.deadzone_pct == 0);   // rdz=999 rejected
  EXPECT(hostile.left_trigger_threshold == 0);  // lt=255 rejected (max 254)
  EXPECT(hostile.right_trigger_threshold == 80);
  EXPECT(hostile.left.center_x == 0 && hostile.left.center_y == 0);  // lc=32000 rejected
  EXPECT(hostile.right.center_x == -500 && hostile.right.center_y == 400);
  EXPECT(!hostile.left.has_range);   // zero span rejected
  EXPECT(!hostile.right.has_range);  // inverted min > max rejected

  // Review finding #1: INT32_MIN / INT32_MAX in range bounds must not overflow i32 or bypass validation.
  PadCalibration overflow_max{};
  EXPECT(!ParsePadCalibration("lc=1000:0,lr=-32768:-2147483648:-32768:32767", &overflow_max));
  EXPECT(!overflow_max.left.has_range);

  PadCalibration overflow_min{};
  EXPECT(!ParsePadCalibration("lc=-1000:0,lr=2147483647:32767:-32768:32767", &overflow_min));
  EXPECT(!overflow_min.left.has_range);

  PadCalibration overflow_y{};
  EXPECT(!ParsePadCalibration("rc=0:1000,rr=-32768:32767:-32768:-2147483648", &overflow_y));
  EXPECT(!overflow_y.right.has_range);

  // ApplyPadCalibration on parsed hostile result produces finite, valid values.
  PadState raw{};
  raw.thumb_lx = -32768;
  raw.thumb_ly = 32767;
  raw.thumb_rx = -32768;
  raw.thumb_ry = 32767;
  raw.right_trigger = 80;
  const PadState safe = ApplyPadCalibration(hostile, raw);
  EXPECT(safe.thumb_lx == -32768 && safe.thumb_ly == 32767);
  EXPECT(safe.right_trigger == 255);
}

}  // namespace

int main() {
  TestDefaultIdentity();
  TestRecenterAndInt16Extremes();
  TestFullRangeSweepNormalization();
  TestCircularRadialDeadzoneAllQuadrants();
  TestTriggerThresholdsAndRemapComposition();
  TestValidationHelpers();
  TestParseFormatRoundTripAndHostileInput();

  if (g_failures == 0) {
    std::printf("PASSED: %d checks, 0 failures\n", g_checks);
    return 0;
  }
  std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures);
  return 1;
}
