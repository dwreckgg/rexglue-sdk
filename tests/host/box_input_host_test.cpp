// Host test for rex::input::box, the pure step for pad, Enter and Esc on the
// XAM message boxes (src/input/box_input.cpp). Built and run by
// run_box_input_test.bat; the Catch2 unit_tests target needs
// REXGLUE_BUILD_TESTS and a PPC toolchain, which this one does not.

#include <rex/input/box_input.h>

#include <rex/input/input.h>  // only for the X_INPUT_GAMEPAD_* values pinned below

#include <climits>
#include <cstdio>

using namespace rex::input::box;

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    ++g_checks;                                                        \
    if (!(cond)) {                                                     \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

// The box's bits are the XInput ones (include/rex/input/input.h:38-48).
static_assert(kA == rex::input::X_INPUT_GAMEPAD_A);
static_assert(kB == rex::input::X_INPUT_GAMEPAD_B);
static_assert(kLeft == rex::input::X_INPUT_GAMEPAD_DPAD_LEFT);
static_assert(kRight == rex::input::X_INPUT_GAMEPAD_DPAD_RIGHT);

static PadSample Pad(PadRead read, uint16_t buttons = 0, int16_t lx = 0) {
  PadSample p;
  p.read = read;
  p.buttons = buttons;
  p.lx = lx;
  return p;
}

// Focus on, menu closed, every pad gone.
static Frame F() {
  Frame f;
  f.focus = true;
  f.app_menu_open = false;
  return f;
}

// Pad 0 read OK with these buttons; the other pads gone.
static Frame P0(uint16_t buttons, int16_t lx = 0) {
  Frame f = F();
  f.pads[0] = Pad(PadRead::kOk, buttons, lx);
  return f;
}

// Every pad read OK and up, except `slot` with these buttons.
static Frame AllUp(int slot = -1, uint16_t buttons = 0) {
  Frame f = F();
  for (int s = 0; s < 4; ++s) f.pads[s] = Pad(PadRead::kOk, s == slot ? buttons : 0);
  return f;
}

static Frame WithKeys(Frame f, bool confirm, bool back = false, bool left = false, bool right = false) {
  f.keys.confirm = confirm;
  f.keys.back = back;
  f.keys.left = left;
  f.keys.right = right;
  return f;
}

static Frame Unfocused(Frame f) {
  f.focus = false;
  return f;
}

static Frame MenuOpen(Frame f) {
  f.app_menu_open = true;
  return f;
}

// A step that did nothing at all.
static bool Nothing(const Step& s) {
  return s.press == -1 && s.route == Route::kNone && s.slot == -1 && !s.moved && !s.back_ignored;
}

static bool PadPress(const Step& s, int button, int slot) {
  return s.press == button && s.route == Route::kPad && s.slot == slot && !s.moved && !s.back_ignored;
}

static bool KeyPress(const Step& s, int button) {
  return s.press == button && s.route == Route::kKey && s.slot == -1 && !s.moved && !s.back_ignored;
}

static bool Moved(const Step& s, Route route, int slot) {
  return s.moved && s.press == -1 && s.route == route && s.slot == slot && !s.back_ignored;
}

static void TestReleaseFirstHeldADoesNotPress() {
  BoxInput b(0, 2, 0, DefaultBackButton(2));
  CHECK(Nothing(b.Update(P0(kA))));  // A held from before the box
  CHECK(Nothing(b.Update(P0(kA))));  // still held
  CHECK(Nothing(b.Update(P0(0))));
  Step s = b.Update(P0(kA));
  CHECK(s.press == b.highlight());
  CHECK(PadPress(s, 0, 0));
}

static void TestFreshAPressesHighlight() {
  BoxInput b(0, 2, 1, 1);
  CHECK(Nothing(b.Update(P0(0))));
  Step s = b.Update(P0(kA));
  CHECK(PadPress(s, 1, 0));  // the highlight (1), NOT the first button
}

static void TestActiveButtonClamped() {
  CHECK(BoxInput(0, 2, 7, 1).highlight() == 1);
  CHECK(BoxInput(0, 0, 0, -1).highlight() == 0);
  CHECK(BoxInput(0, 2, 1, 1).highlight() == 1);  // last accepted
  CHECK(BoxInput(0, 2, 2, 1).highlight() == 1);  // first clamped
  CHECK(BoxInput(0, 3, 0, 2).highlight() == 0);
  CHECK(BoxInput(0, 2, 0xFFFFFFFFu, 1).highlight() == 1);
  CHECK(BoxInput(0, 0, 5, -1).highlight() == 0);
}

static void TestZeroButtonsNeverPress() {
  CHECK(DefaultBackButton(0) == -1);
  BoxInput b(0, 0, 0, DefaultBackButton(0));
  CHECK(Nothing(b.Update(P0(0))));
  Step s = b.Update(P0(kA));
  CHECK(s.press == -1 && !s.back_ignored && !s.moved);
  CHECK(Nothing(b.Update(P0(0))));
  s = b.Update(P0(kB));
  CHECK(s.press == -1 && s.back_ignored);
  CHECK(Nothing(b.Update(P0(0))));
  s = b.Update(WithKeys(P0(0), true));  // Enter
  CHECK(s.press == -1 && !s.back_ignored && !s.moved);
  CHECK(Nothing(b.Update(P0(0))));
  s = b.Update(WithKeys(P0(0), false, true));  // Esc
  CHECK(s.press == -1 && s.back_ignored);
  CHECK(Nothing(b.Update(P0(0))));
  s = b.Update(P0(kLeft));
  CHECK(s.press == -1 && !s.moved);
  CHECK(Nothing(b.Update(P0(0))));
  s = b.Update(P0(kRight));
  CHECK(s.press == -1 && !s.moved);
  CHECK(b.highlight() == 0);
  // A back button passed in past the end still presses nothing.
  BoxInput c(0, 0, 0, 0);
  CHECK(Nothing(c.Update(P0(0))));
  s = c.Update(P0(kB));
  CHECK(s.press == -1 && s.back_ignored);
}

static void TestBDefaultTwoButtonsPressesLast() {
  CHECK(DefaultBackButton(2) == 1);
  CHECK(DefaultBackButton(3) == 2);
  BoxInput b(0, 2, 0, DefaultBackButton(2));
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kB)), 1, 0));  // the last button, not the highlight (0)
}

static void TestBOneButtonPressesIt() {
  CHECK(DefaultBackButton(1) == 0);
  BoxInput b(0, 1, 0, DefaultBackButton(1));
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kB)), 0, 0));
}

static void TestBNothingRule() {
  BoxInput b(0, 2, 0, -1);
  CHECK(Nothing(b.Update(P0(0))));
  Step s = b.Update(P0(kB));
  CHECK(s.press == -1 && s.back_ignored);
  CHECK(Nothing(b.Update(P0(kB))));  // held: ignored only on the edge step
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kA)), 0, 0));
}

static void TestResolveBack() {
  CHECK(ResolveBack(BackAnswer::Default(), 3) == 2);
  CHECK(ResolveBack(BackAnswer::Nothing(), 3) == -1);
  CHECK(ResolveBack(BackAnswer::Press(0), 2) == 0);
  CHECK(ResolveBack(BackAnswer::Press(1), 2) == 1);   // last accepted
  CHECK(ResolveBack(BackAnswer::Press(2), 2) == -1);  // first refused
  CHECK(ResolveBack(BackAnswer::Press(5), 2) == -1);
  CHECK(ResolveBack(BackAnswer::Press(-1), 2) == -1);
  CHECK(ResolveBack(BackAnswer::Default(), 1) == 0);
  CHECK(ResolveBack(BackAnswer::Default(), 0) == -1);
  CHECK(DefaultBackButton(0) == -1);
  CHECK(DefaultBackButton(-1) == -1);
}

static void TestMovesDpadAndStick() {
  BoxInput b(0, 3, 1, 2);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(P0(kLeft)), Route::kPad, 0));
  CHECK(b.highlight() == 0);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(P0(kLeft))));  // no wrap
  CHECK(b.highlight() == 0);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(P0(kRight)), Route::kPad, 0));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(P0(kRight)), Route::kPad, 0));
  CHECK(b.highlight() == 2);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(P0(kRight))));  // no wrap
  CHECK(b.highlight() == 2);
  CHECK(Nothing(b.Update(P0(0))));
  // The stick: strict threshold.
  CHECK(Nothing(b.Update(P0(0, -16384))));
  CHECK(b.highlight() == 2);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(P0(0, -16385)), Route::kPad, 0));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(P0(0, 16384))));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(P0(0, 16385)), Route::kPad, 0));
  CHECK(b.highlight() == 2);
  CHECK(Nothing(b.Update(P0(0))));
  // D-pad and stick in one direction are one key.
  CHECK(Moved(b.Update(P0(kLeft)), Route::kPad, 0));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(P0(kLeft, -20000))));
  CHECK(Nothing(b.Update(P0(0, -20000))));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(P0(0, -32768)), Route::kPad, 0));
  CHECK(b.highlight() == 0);
}

static void TestMovesOffForTypingBox() {
  BoxInput b(0, 2, 0, 1, false);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(P0(kRight))));
  CHECK(b.highlight() == 0);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(WithKeys(P0(0), false, false, false, true))));
  CHECK(b.highlight() == 0);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kA)), 0, 0));
}

static void TestOtherSlotIgnored() {
  BoxInput b(1, 2, 0, 1);
  CHECK(b.driving_slot() == 1);
  CHECK(Nothing(b.Update(AllUp())));
  CHECK(Nothing(b.Update(AllUp(0, kA))));
  CHECK(Nothing(b.Update(AllUp(0, kB))));
  CHECK(Nothing(b.Update(AllUp())));
  CHECK(PadPress(b.Update(AllUp(1, kA)), 0, 1));
}

static void TestNoPlayerFirstPadDrives() {
  BoxInput b(0xFF, 2, 0, 1);
  CHECK(b.driving_slot() == -1);
  CHECK(Nothing(b.Update(AllUp())));
  CHECK(Moved(b.Update(AllUp(2, kRight)), Route::kPad, 2));
  CHECK(b.driving_slot() == 2);
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(AllUp())));
  CHECK(Nothing(b.Update(AllUp(0, kA))));
  CHECK(Nothing(b.Update(AllUp())));
  CHECK(PadPress(b.Update(AllUp(2, kA)), 1, 2));

  // Same-frame edges on pads 1 and 3: slot 1 drives.
  BoxInput c(0xFF, 3, 0, 2);
  CHECK(Nothing(c.Update(AllUp())));
  Frame f = AllUp(1, kRight);
  f.pads[3] = Pad(PadRead::kOk, kRight);
  CHECK(Moved(c.Update(f), Route::kPad, 1));
  CHECK(c.driving_slot() == 1);
  CHECK(Nothing(c.Update(AllUp())));
  CHECK(Nothing(c.Update(AllUp(3, kRight))));
  CHECK(c.highlight() == 1);

  // user_index 4 is a no-player box too.
  BoxInput d(4, 2, 0, 1);
  CHECK(d.driving_slot() == -1);
  CHECK(Nothing(d.Update(AllUp())));
  CHECK(PadPress(d.Update(AllUp(3, kA)), 0, 3));
  CHECK(d.driving_slot() == 3);

  // Keys act without fixing a driving slot (R3); a later pad edge fixes it.
  BoxInput e(0xFF, 2, 0, 1);
  CHECK(Nothing(e.Update(AllUp())));
  CHECK(KeyPress(e.Update(WithKeys(AllUp(), true)), 0));
  CHECK(e.driving_slot() == -1);
  CHECK(Nothing(e.Update(AllUp())));
  CHECK(PadPress(e.Update(AllUp(3, kA)), 0, 3));
  CHECK(e.driving_slot() == 3);
}

static void TestNoFocusNoAction() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(Unfocused(P0(kA)))));  // a fresh edge without focus
  CHECK(Nothing(b.Update(P0(kA))));             // focus back, A still down
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kA)), 0, 0));
}

static void TestFocusReturnsWithEnterHeld() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(Unfocused(WithKeys(P0(0), true)))));
  CHECK(Nothing(b.Update(WithKeys(P0(0), true))));
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(KeyPress(b.Update(WithKeys(P0(0), true)), 0));
}

static void TestFocusRegainedRebaselines() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(Unfocused(P0(0)))));          // f1: focus off, keys up
  CHECK(Nothing(b.Update(WithKeys(P0(0), true))));     // f2: focus back, Enter down
  CHECK(Nothing(b.Update(P0(0))));                     // f3: up
  CHECK(KeyPress(b.Update(WithKeys(P0(0), true)), 0)); // f4: down
  // Pad twin.
  BoxInput c(0, 2, 0, 1);
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(Nothing(c.Update(Unfocused(P0(0)))));
  CHECK(Nothing(c.Update(P0(kA))));
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(PadPress(c.Update(P0(kA)), 0, 0));
}

static void TestMenuOpenPressSpent() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(MenuOpen(P0(kB)))));
  CHECK(Nothing(b.Update(P0(kB))));  // menu closed, B still down
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kB)), 1, 0));  // the back rule
  // Esc twin.
  BoxInput c(0, 2, 0, 1);
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(Nothing(c.Update(MenuOpen(WithKeys(P0(0), false, true)))));
  CHECK(Nothing(c.Update(WithKeys(P0(0), false, true))));
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(KeyPress(c.Update(WithKeys(P0(0), false, true)), 1));
}

static void TestMenuClosedByTheSamePressSpent() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(MenuOpen(P0(0)))));                     // f1: menu open, keys up
  CHECK(Nothing(b.Update(WithKeys(P0(0), false, true))));        // f2: closed, Esc down
  CHECK(Nothing(b.Update(P0(0))));                               // f3: up
  CHECK(KeyPress(b.Update(WithKeys(P0(0), false, true)), 1));    // f4: back rule
  // Pad twin: A on the menu's Close.
  BoxInput c(0, 2, 0, 1);
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(Nothing(c.Update(MenuOpen(P0(0)))));
  CHECK(Nothing(c.Update(P0(kA))));
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(PadPress(c.Update(P0(kA)), 0, 0));
}

static void TestUnplugReplugWithAHeld() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Nothing(b.Update(F())));      // pad 0 gone
  CHECK(Nothing(b.Update(P0(kA))));   // back with A held
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kA)), 0, 0));
  // Gone on the first frame, then A held.
  BoxInput c(0, 2, 0, 1);
  CHECK(Nothing(c.Update(F())));
  CHECK(Nothing(c.Update(P0(kA))));
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(PadPress(c.Update(P0(kA)), 0, 0));
}

static void TestBusyReadKeepsState() {
  BoxInput b(0, 2, 0, 1);
  CHECK(Nothing(b.Update(P0(0))));
  Frame busy = F();
  busy.pads[0] = Pad(PadRead::kBusy, kA);  // a busy read's buttons are not a sample
  CHECK(Nothing(b.Update(busy)));
  CHECK(PadPress(b.Update(P0(kA)), 0, 0));
  // A fresh edge already acted: busy, then A still down -> no second press.
  BoxInput c(0, 2, 0, 1);
  CHECK(Nothing(c.Update(P0(0))));
  CHECK(PadPress(c.Update(P0(kA)), 0, 0));
  Frame busy0 = F();
  busy0.pads[0] = Pad(PadRead::kBusy, 0);
  CHECK(Nothing(c.Update(busy0)));
  CHECK(Nothing(c.Update(P0(kA))));
  // Busy on the first frame, then A held.
  BoxInput d(0, 2, 0, 1);
  CHECK(Nothing(d.Update(busy0)));
  CHECK(Nothing(d.Update(P0(kA))));
}

static void TestLowestPadBeforeKeys() {
  BoxInput b(0xFF, 2, 1, 1);
  CHECK(Nothing(b.Update(AllUp())));
  CHECK(PadPress(b.Update(WithKeys(AllUp(2, kA), true)), 1, 2));
  CHECK(b.driving_slot() == 2);
  BoxInput c(0xFF, 2, 0, 1);
  CHECK(Nothing(c.Update(AllUp())));
  Frame f = AllUp(2, kA);
  f.pads[1] = Pad(PadRead::kOk, kA);
  CHECK(PadPress(c.Update(f), 0, 1));
}

static void TestKeysMirrorPad() {
  BoxInput b(0, 3, 1, 2);
  CHECK(Nothing(b.Update(WithKeys(P0(0), true))));  // Enter held from before the box
  CHECK(Nothing(b.Update(WithKeys(P0(0), true))));
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(KeyPress(b.Update(WithKeys(P0(0), true)), 1));
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(KeyPress(b.Update(WithKeys(P0(0), false, true)), 2));
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(WithKeys(P0(0), false, false, true)), Route::kKey, -1));
  CHECK(b.highlight() == 0);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(Moved(b.Update(WithKeys(P0(0), false, false, false, true)), Route::kKey, -1));
  CHECK(b.highlight() == 1);
  // Esc held from before the box waits for its release too.
  BoxInput c(0, 2, 0, 1);
  CHECK(Nothing(c.Update(WithKeys(P0(0), false, true))));
  CHECK(Nothing(c.Update(WithKeys(P0(0), false, true))));
}

static void TestOneActionPerStep() {
  BoxInput b(0, 3, 1, 2);
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kA | kB)), 1, 0));  // A wins: the highlight, NOT the back button (2)
  CHECK(Nothing(b.Update(P0(0))));
  CHECK(PadPress(b.Update(P0(kA | kRight)), 1, 0));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(P0(0))));
  // Action order before source order (R2): a pad Right and the Enter key in one frame.
  CHECK(KeyPress(b.Update(WithKeys(P0(kRight), true)), 1));
  CHECK(b.highlight() == 1);
  CHECK(Nothing(b.Update(WithKeys(P0(kRight), true))));  // the losing edge is spent
  CHECK(Nothing(b.Update(P0(0))));
  // A pad B and the Enter key: confirm first.
  CHECK(KeyPress(b.Update(WithKeys(P0(kB), true)), 1));
}

static void TestHoldEnds() {
  CHECK(kHoldBoundMs == 2000);
  CHECK(HoldEnds(PadRead::kOk, 0, 10, 2000) == true);
  CHECK(HoldEnds(PadRead::kOk, 0x1000, 10, 2000) == false);
  CHECK(HoldEnds(PadRead::kBusy, 0x1000, 10, 2000) == false);
  CHECK(HoldEnds(PadRead::kBusy, 0, 10, 2000) == false);  // busy says nothing about the buttons
  CHECK(HoldEnds(PadRead::kGone, 0x1000, 10, 2000) == true);
  CHECK(HoldEnds(PadRead::kOk, 0x1000, 2000, 2000) == false);  // last held ms
  CHECK(HoldEnds(PadRead::kOk, 0x1000, 2001, 2000) == true);   // first past
  CHECK(HoldEnds(PadRead::kBusy, 0x1000, 2001, 2000) == true);
}

static void TestHeldKeysMaskUntilUp() {
  bool down[256] = {};
  down[13] = true;
  down[27] = true;
  HeldKeys h;
  CHECK(!h.Masks(13));
  h.HoldAll(down);
  CHECK(h.Masks(13));
  CHECK(h.Masks(27));
  CHECK(!h.Masks(65));
  h.KeyUp(13);
  CHECK(!h.Masks(13));
  CHECK(h.Masks(27));
  bool none[256] = {};
  h.HoldAll(none);
  CHECK(!h.Masks(13) && !h.Masks(27) && !h.Masks(65));
  h.KeyUp(300);  // out of range: ignored
  CHECK(!h.Masks(256) && !h.Masks(300));
  down[255] = true;
  h.HoldAll(down);
  CHECK(h.Masks(255));
}

static void TestParseTestPresses() {
  auto p = ParseTestPresses("2000@30+10,1000@90+10");
  CHECK(p.has_value() && p->size() == 2);
  CHECK(p.has_value() && p->size() == 2 && (*p)[0].bits == 0x2000 && (*p)[0].from_frame == 30 &&
        (*p)[0].frames == 10);
  CHECK(p.has_value() && p->size() == 2 && (*p)[1].bits == 0x1000 && (*p)[1].from_frame == 90 &&
        (*p)[1].frames == 10);
  CHECK(!ParseTestPresses("").has_value());
  CHECK(!ParseTestPresses("2000@0+10").has_value());
  CHECK(!ParseTestPresses("2000@30+0").has_value());
  CHECK(!ParseTestPresses("-2000@30+10").has_value());
  CHECK(!ParseTestPresses("2000@-30+10").has_value());
  CHECK(!ParseTestPresses("2000@+30+10").has_value());
  CHECK(!ParseTestPresses("2000@30+10,").has_value());
  CHECK(!ParseTestPresses(",2000@30+10").has_value());
  CHECK(!ParseTestPresses(" 2000@30+10").has_value());
  CHECK(!ParseTestPresses("2000@30+10 ").has_value());
  CHECK(!ParseTestPresses("1000@1+1,1000@2+1,1000@3+1,1000@4+1,1000@5+1").has_value());
  CHECK(ParseTestPresses("1000@1+1,1000@2+1,1000@3+1,1000@4+1").has_value());  // 4: last accepted
  CHECK(!ParseTestPresses("G000@1+1").has_value());
  CHECK(!ParseTestPresses("200@1+1").has_value());
  CHECK(!ParseTestPresses("20000@1+1").has_value());
  CHECK(!ParseTestPresses("2000@1").has_value());
  CHECK(!ParseTestPresses("2000@1+").has_value());
  CHECK(!ParseTestPresses("2000@1+1+1").has_value());
  CHECK(!ParseTestPresses("2000@2147483648+1").has_value());  // above INT32_MAX
  CHECK(!ParseTestPresses("2000@1+2147483648").has_value());
  CHECK(!ParseTestPresses("2000@99999999999999999999+1").has_value());
  auto big = ParseTestPresses("2000@2147483647+2147483647");  // INT32_MAX: last accepted
  CHECK(big.has_value() && big->size() == 1 && (*big)[0].from_frame == INT_MAX &&
        (*big)[0].frames == INT_MAX);
  auto lower = ParseTestPresses("abCD@1+1");
  CHECK(lower.has_value() && lower->size() == 1 && (*lower)[0].bits == 0xABCD);

  std::vector<TestPress> presses = p.value_or(std::vector<TestPress>{});
  CHECK(TestBitsAt(presses, 29) == 0);
  CHECK(TestBitsAt(presses, 30) == 0x2000);
  CHECK(TestBitsAt(presses, 39) == 0x2000);
  CHECK(TestBitsAt(presses, 40) == 0);
  CHECK(TestBitsAt(presses, 89) == 0);
  CHECK(TestBitsAt(presses, 95) == 0x1000);
  CHECK(TestBitsAt(presses, 100) == 0);
  CHECK(TestBitsAt({TestPress{0x1000, 10, 5}, TestPress{0x2000, 12, 5}}, 13) == 0x3000);
  CHECK(TestBitsAt({TestPress{0x1000, INT_MAX, INT_MAX}}, INT_MAX) == 0x1000);  // no int overflow
  CHECK(TestBitsAt({TestPress{0x1000, INT_MAX, INT_MAX}}, INT_MAX - 1) == 0);
  CHECK(TestBitsAt({}, 30) == 0);
}

static void TestTestSeamDrivesAPadlessUnfocusedBox() {
  auto parsed = ParseTestPresses("2000@30+10,1000@90+10");
  CHECK(parsed.has_value());
  std::vector<TestPress> presses = parsed.value_or(std::vector<TestPress>{});
  BoxInput b(0, 2, 0, -1);
  int ignored_at = -1, pressed_at = -1, other_acts = 0;
  bool press_ok = false;
  for (int frame = 1; frame <= 120; ++frame) {
    Frame f;  // every pad gone
    f.focus = false;
    ApplyTestSeam(presses, frame, 0, &f);
    Step s = b.Update(f);
    if (frame == 30 && s.back_ignored && s.press == -1) {
      ignored_at = frame;
    } else if (frame == 90 && s.press != -1) {
      pressed_at = frame;
      press_ok = PadPress(s, 0, 0);
    } else if (!Nothing(s)) {
      ++other_acts;
    }
  }
  CHECK(ignored_at == 30);
  CHECK(pressed_at == 90 && press_ok);
  CHECK(other_acts == 0);

  // Empty presses leave the frame unchanged.
  Frame f;
  f.pads[0] = Pad(PadRead::kGone, 0x0055, 7);
  f.pads[2] = Pad(PadRead::kBusy, 0x0011, -9);
  f.focus = false;
  ApplyTestSeam({}, 30, 0, &f);
  CHECK(f.pads[0].read == PadRead::kGone && f.pads[0].buttons == 0x0055 && f.pads[0].lx == 7);
  CHECK(f.pads[2].read == PadRead::kBusy && f.pads[2].buttons == 0x0011 && f.pads[2].lx == -9);
  CHECK(!f.focus && !f.app_menu_open);

  // An OK read keeps its raw buttons and stick; a not-OK read's are dropped.
  Frame ok;
  ok.pads[0] = Pad(PadRead::kOk, 0x0001, 100);
  ApplyTestSeam(presses, 30, 0, &ok);
  CHECK(ok.pads[0].read == PadRead::kOk && ok.pads[0].buttons == 0x2001 && ok.pads[0].lx == 100);
  CHECK(ok.focus);
  Frame busy;
  busy.pads[2] = Pad(PadRead::kBusy, 0x0001, 100);
  ApplyTestSeam(presses, 31, 2, &busy);
  CHECK(busy.pads[2].read == PadRead::kOk && busy.pads[2].buttons == 0x2000 && busy.pads[2].lx == 0);
  CHECK(busy.pads[0].read == PadRead::kGone && busy.pads[0].buttons == 0);  // other slots untouched
  Frame quiet;
  ApplyTestSeam(presses, 50, 0, &quiet);  // no bits at frame 50: still OK and focused
  CHECK(quiet.pads[0].read == PadRead::kOk && quiet.pads[0].buttons == 0 && quiet.focus);
}

static void TestKeyRunsStaleUntilUp() {
  KeyRuns k;
  CHECK(!k.Stale(13));
  k.OnKey(13, true, true);  // the first event for Enter is a repeat
  CHECK(k.Stale(13));
  k.OnKey(13, true, true);
  CHECK(k.Stale(13));
  CHECK(!k.Stale(27));
  k.OnKey(13, false, true);
  CHECK(!k.Stale(13));
  k.OnKey(13, true, false);
  CHECK(!k.Stale(13));
  k.OnKey(13, true, true);  // a repeat of a run it saw start
  CHECK(!k.Stale(13));
  k.OnKey(300, true, true);  // ignored
  CHECK(!k.Stale(300));
  CHECK(!k.Stale(256));
  k.OnKey(255, true, true);
  CHECK(k.Stale(255));
}

static void TestKeyRunsResetForgetsRuns() {
  // A run seen going down, then Reset (the listener re-added, or focus lost with the key-up missed):
  // the next repeat is a run that began before the record listened.
  KeyRuns k;
  k.OnKey(13, true, false);
  k.OnKey(13, true, true);
  CHECK(!k.Stale(13));  // precondition: a run it saw start
  k.Reset();
  k.OnKey(13, true, true);
  CHECK(k.Stale(13));
  // A stale key, Reset: not stale.
  KeyRuns s;
  s.OnKey(27, true, true);
  CHECK(s.Stale(27));  // precondition
  s.Reset();
  CHECK(!s.Stale(27));
  CHECK(!s.Stale(13));
}

int main() {
  // Unbuffered, so a crash cannot swallow an earlier FAIL line.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  TestReleaseFirstHeldADoesNotPress();
  TestFreshAPressesHighlight();
  TestActiveButtonClamped();
  TestZeroButtonsNeverPress();
  TestBDefaultTwoButtonsPressesLast();
  TestBOneButtonPressesIt();
  TestBNothingRule();
  TestResolveBack();
  TestMovesDpadAndStick();
  TestMovesOffForTypingBox();
  TestOtherSlotIgnored();
  TestNoPlayerFirstPadDrives();
  TestNoFocusNoAction();
  TestFocusReturnsWithEnterHeld();
  TestFocusRegainedRebaselines();
  TestMenuOpenPressSpent();
  TestMenuClosedByTheSamePressSpent();
  TestUnplugReplugWithAHeld();
  TestBusyReadKeepsState();
  TestLowestPadBeforeKeys();
  TestKeysMirrorPad();
  TestOneActionPerStep();
  TestHoldEnds();
  TestHeldKeysMaskUntilUp();
  TestParseTestPresses();
  TestTestSeamDrivesAPadlessUnfocusedBox();
  TestKeyRunsStaleUntilUp();
  TestKeyRunsResetForgetsRuns();
  if (g_failures) {
    std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures);
    return 1;
  }
  std::printf("PASSED: %d checks, 0 failures\n", g_checks);
  return 0;
}
