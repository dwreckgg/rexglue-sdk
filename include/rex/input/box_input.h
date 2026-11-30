/**
 * Pad, Enter and Esc on the XAM message boxes: the pure step.
 *
 * A message box (XamShowMessageBoxUI and the typing box) asks BoxInput, once a
 * drawn frame, what the player's pad and keys did. The rules (release first,
 * one action per step, no wrap, focus and menu gates, which pad drives) live
 * here, with no ImGui and no kernel, so the host test can drive them frame by
 * frame. The helpers beside it are the other pure pieces of the same feature:
 * the end of the box hold on a pad (HoldEnds), keys masked after a close
 * (HeldKeys), the test seam (ParseTestPresses, ApplyTestSeam) and the drawer's
 * record of key runs that began before it listened (KeyRuns).
 */
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rex::input::box {

// Physical button bits (X_INPUT_GAMEPAD_* values).
constexpr uint16_t kA = 0x1000, kB = 0x2000, kLeft = 0x0004, kRight = 0x0008;
// Strict: the stick is a direction only when |lx| exceeds it.
constexpr int16_t kStickThreshold = 16384;
// The longest a box hold keeps a slot neutral after the close.
constexpr int64_t kHoldBoundMs = 2000;

// One read of GetRawState: SUCCESS, BUSY (the driver's try-lock), anything else.
enum class PadRead { kOk, kBusy, kGone };
struct PadSample {
  PadRead read = PadRead::kGone;
  uint16_t buttons = 0;
  int16_t lx = 0;
};
// Key DOWN states this frame.
struct Keys {
  bool confirm = false, back = false, left = false, right = false;
};
struct Frame {
  std::array<PadSample, 4> pads{};
  Keys keys{};
  bool focus = false;
  bool app_menu_open = false;
};

// What B / Esc does on a box: the default rule, nothing, or press one button.
struct BackAnswer {
  enum class Kind { kDefault, kNothing, kPress } kind = Kind::kDefault;
  int button = -1;
  static BackAnswer Default();
  static BackAnswer Nothing();
  static BackAnswer Press(int button);
};
struct BoxInfo {
  std::string_view title;
  std::string_view text;
  const std::vector<std::string>* buttons;
  uint32_t user_index;
};
// 0 -> -1, 1 -> 0, n >= 2 -> n - 1.
int DefaultBackButton(int button_count);
// kDefault -> DefaultBackButton; kNothing -> -1; kPress -> button if
// 0 <= button < count, else -1.
int ResolveBack(const BackAnswer& a, int button_count);

enum class Route { kNone, kPad, kKey };
struct Step {
  int press = -1;        // button pressed, -1 for none
  Route route = Route::kNone;
  int slot = -1;         // pad slot for Route::kPad, else -1
  bool moved = false;    // the highlight moved
  bool back_ignored = false;  // a B / Esc edge with no button to press
};

class BoxInput {
 public:
  // user_index 0-3 names the slot; anything else = first pad pressed.
  // back_button: ResolveBack's result.
  BoxInput(uint32_t user_index, int button_count, uint32_t active_button, int back_button,
           bool moves = true);
  // One drawn frame. Never presses when button_count == 0.
  Step Update(const Frame& f);
  // clamp(active_button, 0, count - 1); 0 when count == 0.
  int highlight() const;
  // -1 until known.
  int driving_slot() const;

 private:
  struct Controls {
    bool confirm = true, back = true, left = true, right = true;
  };
  Step Act(int action, Route route, int slot);

  uint32_t user_index_;
  int count_;
  int back_;
  bool moves_;
  int highlight_;
  int driving_;
  bool first_ = true;
  bool prev_focus_ = false;
  bool prev_menu_ = false;
  // Down until a read shows otherwise, so nothing held at the open can act.
  std::array<Controls, 4> prev_pads_{};
  Keys prev_keys_{};
};

// One guest read of a box-held slot: true when the hold ends (buttons all up
// on an OK read, the pad gone, or now past the deadline). now/deadline in ms
// on any monotonic clock.
bool HoldEnds(PadRead read, uint16_t raw_buttons, int64_t now_ms, int64_t deadline_ms);

// Keys down at a box close stay masked until their key-up.
class HeldKeys {
 public:
  void HoldAll(const bool (&down)[256]);
  void KeyUp(uint16_t vk);
  bool Masks(uint16_t vk) const;

 private:
  std::array<bool, 256> masked_{};
};

// Test seam: "HHHH@F+N[,...]", up to 4 entries (4 hex digits, start frame
// F >= 1, N >= 1 frames, both decimal up to INT32_MAX). nullopt on anything
// else.
struct TestPress {
  uint16_t bits;
  int from_frame;
  int frames;
};
std::optional<std::vector<TestPress>> ParseTestPresses(std::string_view text);
// OR of the entries with from <= frame < from + frames.
uint16_t TestBitsAt(const std::vector<TestPress>& presses, int frame);
// With presses non-empty: the read slot's sample becomes kOk (its raw buttons
// if it was kOk, else 0) OR the bits at `frame`, and f->focus = true. With
// presses empty, f is unchanged. read_slot 0-3 (anything else: unchanged).
void ApplyTestSeam(const std::vector<TestPress>& presses, int frame, int read_slot, Frame* f);

// The drawer's per-key record of down-runs that began before it listened: a
// key-down whose previous state was down, for a key this record has not seen
// go down, marks the key stale until its key-up. vk < 256; others ignored.
class KeyRuns {
 public:
  void OnKey(uint16_t vk, bool down, bool prev_state);
  bool Stale(uint16_t vk) const;
  // Forgets every key: nothing stale, nothing seen down. For when key-ups may
  // have been missed (the listener re-added, focus lost).
  void Reset();

 private:
  std::array<bool, 256> seen_down_{};
  std::array<bool, 256> stale_{};
};

}  // namespace rex::input::box
