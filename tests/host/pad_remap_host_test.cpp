// Host test for rex::input pad remapping (src/input/pad_remap.cpp).
// Built and run by run_pad_remap_test.bat; the Catch2 unit_tests target needs
// REXGLUE_BUILD_TESTS and a PPC toolchain, which this one does not.

#include <rex/input/pad_remap.h>

#include <cstdio>
#include <cstring>
#include <string>

using namespace rex::input;
using rex::X_RESULT;  // the X_ERROR_* macros name it unqualified (rex/system/xtypes.h:78-80)

static int g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

static PadRemap Parse(const char* text, bool* ok = nullptr) {
  PadRemap remap;
  bool result = ParsePadRemap(text, &remap);
  if (ok) *ok = result;
  return remap;
}

static X_INPUT_GAMEPAD Pad(uint16_t buttons, uint8_t lt = 0, uint8_t rt = 0) {
  X_INPUT_GAMEPAD pad;
  std::memset(&pad, 0, sizeof(pad));
  pad.buttons = buttons;
  pad.left_trigger = lt;
  pad.right_trigger = rt;
  return pad;
}

static uint16_t Buttons(const X_INPUT_GAMEPAD& pad) {
  return static_cast<uint16_t>(pad.buttons);
}

// Every physical control drives exactly one control.
static bool IsPermutation(const PadRemap& remap) {
  bool seen[kPadControlCount] = {};
  for (PadControl source : remap.source) {
    size_t i = static_cast<size_t>(source);
    if (seen[i]) return false;
    seen[i] = true;
  }
  return true;
}

static void TestNames() {
  PadControl c;
  CHECK(ParsePadControl("dright", &c) && c == PadControl::kDRight);
  CHECK(ParsePadControl(" Start ", &c) && c == PadControl::kStart);
  CHECK(!ParsePadControl("DPAD", &c));
  CHECK(PadControlName(PadControl::kLB) == "LB");
}

static void TestParseFormat() {
  bool ok = false;
  PadRemap swap = Parse("A=B,B=A", &ok);
  CHECK(ok);
  CHECK(swap.source[static_cast<size_t>(PadControl::kA)] == PadControl::kB);
  CHECK(swap.source[static_cast<size_t>(PadControl::kB)] == PadControl::kA);
  CHECK(FormatPadRemap(swap) == "A=B,B=A");
  // Case, spaces, order and empty items do not matter; output is in control order.
  CHECK(FormatPadRemap(Parse(" b = a ,, a=B ,")) == "A=B,B=A");
  // A later pair for the same target wins.
  CHECK(FormatPadRemap(Parse("A=X,A=Y")) == "A=Y");
  // Round trip.
  PadRemap again;
  CHECK(ParsePadRemap(FormatPadRemap(swap), &again) && again == swap);
  // Identity.
  CHECK(Parse("").IsIdentity());
  CHECK(FormatPadRemap(PadRemap()).empty());
  CHECK(FormatPadRemap(Parse("A=A")).empty());
}

static void TestBadPairsSkipped() {
  bool ok = true;
  PadRemap remap = Parse("A=B,Q=A,B,=X,X=Y=Z,B=A", &ok);
  CHECK(!ok);
  CHECK(FormatPadRemap(remap) == "A=B,B=A");
}

static void TestAssignSwaps() {
  PadRemap remap;
  AssignPadControl(&remap, PadControl::kA, PadControl::kB);
  CHECK(FormatPadRemap(remap) == "A=B,B=A");
  // B drove A; X takes B, so A gets X's old source (X).
  AssignPadControl(&remap, PadControl::kX, PadControl::kB);
  CHECK(FormatPadRemap(remap) == "A=X,B=A,X=B");
  CHECK(IsPermutation(remap));
  // Assigning a control its current source changes nothing.
  PadRemap before = remap;
  AssignPadControl(&remap, PadControl::kX, PadControl::kB);
  CHECK(remap == before);
  // Undo back to identity.
  AssignPadControl(&remap, PadControl::kX, PadControl::kX);
  AssignPadControl(&remap, PadControl::kA, PadControl::kA);
  CHECK(remap.IsIdentity());
  // Triggers and buttons swap the same way.
  AssignPadControl(&remap, PadControl::kLT, PadControl::kRB);
  CHECK(FormatPadRemap(remap) == "RB=LT,LT=RB");
  CHECK(IsPermutation(remap));
}

static void TestApplyButtons() {
  PadRemap swap = Parse("A=B,B=A");
  CHECK(Buttons(ApplyPadRemap(swap, Pad(X_INPUT_GAMEPAD_A))) == X_INPUT_GAMEPAD_B);
  CHECK(Buttons(ApplyPadRemap(swap, Pad(X_INPUT_GAMEPAD_B))) == X_INPUT_GAMEPAD_A);
  // A hand-edited, non-permutation remap: B drives both A and B, and A's own
  // press drives nothing (an implementation that ORs the raw buttons in fails).
  PadRemap shared = Parse("A=B");
  CHECK(Buttons(ApplyPadRemap(shared, Pad(X_INPUT_GAMEPAD_B))) ==
        (X_INPUT_GAMEPAD_A | X_INPUT_GAMEPAD_B));
  CHECK(Buttons(ApplyPadRemap(shared, Pad(X_INPUT_GAMEPAD_A))) == 0);
}

static void TestApplyTriggers() {
  // Button source -> trigger target: 255 / 0.
  PadRemap lt_from_a = Parse("LT=A,A=LT");
  X_INPUT_GAMEPAD out = ApplyPadRemap(lt_from_a, Pad(X_INPUT_GAMEPAD_A));
  CHECK(out.left_trigger == 0xFF);
  CHECK(Buttons(out) == 0);
  CHECK(ApplyPadRemap(lt_from_a, Pad(0)).left_trigger == 0);
  // Trigger source -> button target, both sides of the threshold.
  CHECK(Buttons(ApplyPadRemap(lt_from_a, Pad(0, kPadTriggerThreshold))) == 0);
  CHECK(Buttons(ApplyPadRemap(lt_from_a, Pad(0, kPadTriggerThreshold + 1))) ==
        X_INPUT_GAMEPAD_A);
  // Trigger -> trigger copies the analog value.
  X_INPUT_GAMEPAD swapped = ApplyPadRemap(Parse("LT=RT,RT=LT"), Pad(0, 10, 200));
  CHECK(swapped.left_trigger == 200);
  CHECK(swapped.right_trigger == 10);
}

static void TestPassThrough() {
  X_INPUT_GAMEPAD raw = Pad(X_INPUT_GAMEPAD_GUIDE | X_INPUT_GAMEPAD_Y, 40, 50);
  raw.thumb_lx = -1234;
  raw.thumb_ly = 2345;
  raw.thumb_rx = -32768;
  raw.thumb_ry = 32767;
  // Identity: byte-identical.
  X_INPUT_GAMEPAD same = ApplyPadRemap(PadRemap(), raw);
  CHECK(std::memcmp(&same, &raw, sizeof(raw)) == 0);
  // Non-identity: sticks and Guide unchanged.
  X_INPUT_GAMEPAD out = ApplyPadRemap(Parse("A=B,B=A"), raw);
  CHECK(static_cast<int16_t>(out.thumb_lx) == -1234);
  CHECK(static_cast<int16_t>(out.thumb_ly) == 2345);
  CHECK(static_cast<int16_t>(out.thumb_rx) == -32768);
  CHECK(static_cast<int16_t>(out.thumb_ry) == 32767);
  CHECK(Buttons(out) == (X_INPUT_GAMEPAD_GUIDE | X_INPUT_GAMEPAD_Y));
  CHECK(out.left_trigger == 40 && out.right_trigger == 50);
}

// GuestButtons: the guest never sees Guide (X_INPUT_GAMEPAD_GUIDE, include/rex/input/input.h:46).
// Separating inputs: bit 0x0400 alone (identity keeps it) and bit 0x0800 alone (a mask on the
// wrong bit drops it).
static void TestGuestButtonsDropOnlyGuide() {
  CHECK(X_INPUT_GAMEPAD_GUIDE == 0x0400);
  for (unsigned i = 0; i < 16; ++i) {
    const uint16_t bit = static_cast<uint16_t>(1u << i);
    const uint16_t want = bit == 0x0400 ? 0 : bit;
    const uint16_t got = GuestButtons(bit);
    if (got != want) {
      std::printf("FAIL %s:%d: GuestButtons(0x%04X) = 0x%04X, want 0x%04X\n", __FILE__, __LINE__,
                  bit, got, want);
      ++g_failures;
    }
  }
  CHECK(GuestButtons(0xFFFF) == 0xFBFF);
  CHECK(GuestButtons(0) == 0);
}

// A driver state with every field set to a value no zeroing or mask leaves alone.
static X_INPUT_STATE DriverState(uint16_t buttons) {
  X_INPUT_STATE s;
  std::memset(&s, 0, sizeof(s));
  s.packet_number = 77;
  s.gamepad = Pad(buttons, 40, 50);
  s.gamepad.thumb_lx = -1234;
  s.gamepad.thumb_ly = 2345;
  s.gamepad.thumb_rx = -32768;
  s.gamepad.thumb_ry = 32767;
  return s;
}

// What the caller passes when no driver succeeded: bytes the rule must not keep (0xA5A5 carries
// bit 0x0400, so a missing zeroing is not hidden by the mask).
static X_INPUT_STATE Garbage() {
  X_INPUT_STATE s;
  std::memset(&s, 0xA5, sizeof(s));
  return s;
}

// Every field but the buttons is zero (packet_number included).
static bool ZeroButButtons(const X_INPUT_STATE& s) {
  X_INPUT_STATE copy = s;
  copy.gamepad.buttons = 0;
  X_INPUT_STATE zero;
  std::memset(&zero, 0, sizeof(zero));
  return std::memcmp(&copy, &zero, sizeof(copy)) == 0;
}

// Every field but the buttons equals DriverState's.
static bool DriverFieldsKept(const X_INPUT_STATE& s) {
  X_INPUT_STATE copy = s;
  X_INPUT_STATE want = DriverState(0);
  copy.gamepad.buttons = 0;
  return std::memcmp(&copy, &want, sizeof(copy)) == 0;
}

static bool Same(const X_INPUT_STATE& a, const X_INPUT_STATE& b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// FinishGuestState: the tail of InputSystem::GetState (rulings HK1, HK32, HK33).
static void TestFinishGuestState() {
  constexpr bool kSucceeded = true, kNoSuccess = false, kConnected = true, kNotConnected = false;
  // Bits 0: today's three results; buttons masked on success, other fields kept.
  {
    X_INPUT_STATE s = DriverState(X_INPUT_GAMEPAD_A | X_INPUT_GAMEPAD_Y);
    CHECK(FinishGuestState(0, kSucceeded, kConnected, 0, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == (X_INPUT_GAMEPAD_A | X_INPUT_GAMEPAD_Y));
    CHECK(DriverFieldsKept(s));
  }
  {  // A real Guide press beside another button, single driver, bits 0: only Guide goes.
    X_INPUT_STATE s = DriverState(X_INPUT_GAMEPAD_GUIDE | X_INPUT_GAMEPAD_B);
    CHECK(FinishGuestState(0, kSucceeded, kConnected, 0, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == X_INPUT_GAMEPAD_B);
  }
  {  // A real Guide press alone -> 0 (separates the identity GuestButtons).
    X_INPUT_STATE s = DriverState(X_INPUT_GAMEPAD_GUIDE);
    CHECK(FinishGuestState(0, kSucceeded, kConnected, 0, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == 0);
    CHECK(DriverFieldsKept(s));
  }
  {  // No success, a driver connected: EMPTY, state untouched.
    X_INPUT_STATE s = Garbage();
    const X_INPUT_STATE before = s;
    CHECK(FinishGuestState(0, kNoSuccess, kConnected, 0, &s) == X_ERROR_EMPTY);
    CHECK(Same(s, before));
  }
  {  // No success, nothing connected: NOT_CONNECTED, state untouched.
    X_INPUT_STATE s = Garbage();
    const X_INPUT_STATE before = s;
    CHECK(FinishGuestState(0, kNoSuccess, kNotConnected, 0, &s) == X_ERROR_DEVICE_NOT_CONNECTED);
    CHECK(Same(s, before));
  }
  // Injected Guide on user 0 with no driver: SUCCESS, zeroed state, Guide masked away.
  // Separates: the zeroing skipped (garbage stays), the mask skipped on the inject path (0x0400).
  {
    X_INPUT_STATE s = Garbage();
    CHECK(FinishGuestState(0, kNoSuccess, kNotConnected, 0x0400, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == 0);
    CHECK(ZeroButButtons(s));
  }
  {  // The same with a driver connected but returning EMPTY.
    X_INPUT_STATE s = Garbage();
    CHECK(FinishGuestState(0, kNoSuccess, kConnected, 0x0400, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == 0);
    CHECK(ZeroButButtons(s));
  }
  {  // A non-Guide injected bit on user 0 with no driver: it is what the guest sees.
    X_INPUT_STATE s = Garbage();
    CHECK(FinishGuestState(0, kNoSuccess, kNotConnected, 0x1000, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == 0x1000);
    CHECK(ZeroButButtons(s));
  }
  // Injected bits over a driver state: ORed in, Guide masked, driver fields kept (no zeroing).
  // Separates: the mask skipped on the inject path (0x1410), zeroing a driver's state.
  {
    X_INPUT_STATE s = DriverState(0x0010);
    CHECK(FinishGuestState(0, kSucceeded, kConnected, 0x0400 | 0x1000, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == 0x1010);
    CHECK(DriverFieldsKept(s));
  }
  // HK32: the bits apply to user 0 only. Separates: the bits applied on every user.
  {  // User 1, no driver: NOT_CONNECTED, state untouched.
    X_INPUT_STATE s = Garbage();
    const X_INPUT_STATE before = s;
    CHECK(FinishGuestState(1, kNoSuccess, kNotConnected, 0x1000, &s) ==
          X_ERROR_DEVICE_NOT_CONNECTED);
    CHECK(Same(s, before));
  }
  {  // User 3, a driver connected but no success: EMPTY, state untouched.
    X_INPUT_STATE s = Garbage();
    const X_INPUT_STATE before = s;
    CHECK(FinishGuestState(3, kNoSuccess, kConnected, 0x1000, &s) == X_ERROR_EMPTY);
    CHECK(Same(s, before));
  }
  {  // User 1 with a driver: its own buttons only.
    X_INPUT_STATE s = DriverState(0x0010);
    CHECK(FinishGuestState(1, kSucceeded, kConnected, 0x1000, &s) == X_ERROR_SUCCESS);
    CHECK(Buttons(s.gamepad) == 0x0010);
    CHECK(DriverFieldsKept(s));
  }
}

// One step of the test-only log line's edge rule, as GetState drives it: `last` carries over.
static bool Step(uint32_t user, uint16_t bits, uint16_t guest, uint32_t* last) {
  const TestLogEdge e = NextTestLogEdge(user, bits, guest, *last);
  if (!e.log) {
    CHECK(e.next == *last);  // no line, no state change
  }
  *last = e.next;
  return e.log;
}

static void TestNextTestLogEdge() {
  uint32_t last = 0;
  // Bits never set: nothing logs and the state stays 0.
  CHECK(!Step(0, 0, 0x0000, &last));
  CHECK(!Step(0, 0, 0x1010, &last));
  CHECK(last == 0);
  // The first non-zero bits log, also when the guest sees 0 (Guide injected, then masked).
  CHECK(Step(0, 0x0400, 0x0000, &last));
  // The same pair again does not.
  CHECK(!Step(0, 0x0400, 0x0000, &last));
  CHECK(!Step(0, 0x0400, 0x0000, &last));
  // A changed result (a driver adds A) logs; the same again does not.
  CHECK(Step(0, 0x0400, 0x1000, &last));
  CHECK(!Step(0, 0x0400, 0x1000, &last));
  // Changed bits with the same result log (the pair decides, not the buttons alone); the second
  // pair has the first one's halves swapped (an OR in place of the shift would call them equal).
  CHECK(Step(0, 0x1000, 0x1010, &last));
  CHECK(Step(0, 0x0010, 0x1010, &last));
  // Users 1 and 3 never log and never move user 0's state, with bits set or not.
  const uint32_t kept = last;
  CHECK(!Step(1, 0x0400, 0x0000, &last));
  CHECK(!Step(3, 0x2000, 0x2000, &last));
  CHECK(!Step(1, 0, 0x0000, &last));
  CHECK(last == kept);
  // Bits back to 0 log once ...
  CHECK(Step(0, 0, 0x0000, &last));
  CHECK(last == 0);
  // ... then 0 again does not, whatever the guest buttons.
  CHECK(!Step(0, 0, 0x0000, &last));
  CHECK(!Step(0, 0, 0x0020, &last));
  // Bits set again log again.
  CHECK(Step(0, 0x0400, 0x0000, &last));
  // User 1 with bits set on a fresh state: never, the very first call included.
  uint32_t fresh = 0;
  CHECK(!Step(1, 0x0400, 0x0000, &fresh));
  CHECK(fresh == 0);
}

// A held user (the game's menu-close hold): every input field zero, the packet kept.
static void TestNeutralGuestState() {
  X_INPUT_STATE s{};
  s.packet_number = 0x01020304u;
  s.gamepad.buttons = uint16_t{0xF3FF};
  s.gamepad.left_trigger = 200;
  s.gamepad.right_trigger = 1;
  s.gamepad.thumb_lx = int16_t{-32768};
  s.gamepad.thumb_ly = int16_t{32767};
  s.gamepad.thumb_rx = int16_t{-1};
  s.gamepad.thumb_ry = int16_t{12345};
  NeutralGuestState(&s);
  CHECK(static_cast<uint32_t>(s.packet_number) == 0x01020304u);
  CHECK(static_cast<uint16_t>(s.gamepad.buttons) == 0);
  CHECK(s.gamepad.left_trigger == 0);
  CHECK(s.gamepad.right_trigger == 0);
  CHECK(static_cast<int16_t>(s.gamepad.thumb_lx) == 0);
  CHECK(static_cast<int16_t>(s.gamepad.thumb_ly) == 0);
  CHECK(static_cast<int16_t>(s.gamepad.thumb_rx) == 0);
  CHECK(static_cast<int16_t>(s.gamepad.thumb_ry) == 0);
  // then FinishGuestState: a success with no buttons; user 0's test bits still go in (test-only seam)
  CHECK(FinishGuestState(1, true, true, 0, &s) == X_ERROR_SUCCESS);
  CHECK(static_cast<uint16_t>(s.gamepad.buttons) == 0);
  CHECK(FinishGuestState(0, true, true, 0x0C00, &s) == X_ERROR_SUCCESS);
  CHECK(static_cast<uint16_t>(s.gamepad.buttons) == 0x0800);  // Guide dropped, 0x0800 kept
}

int main() {
  // Unbuffered, so a crash cannot swallow an earlier FAIL line.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  TestNames();
  TestParseFormat();
  TestBadPairsSkipped();
  TestAssignSwaps();
  TestApplyButtons();
  TestApplyTriggers();
  TestPassThrough();
  TestGuestButtonsDropOnlyGuide();
  TestFinishGuestState();
  TestNextTestLogEdge();
  TestNeutralGuestState();
  if (g_failures) {
    std::printf("%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("pad_remap: all checks passed\n");
  return 0;
}
