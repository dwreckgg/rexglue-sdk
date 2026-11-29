/**
 * Per-controller-slot button remap for the SDL input driver.
 *
 * A remap says, for each remappable Xbox control (the target), which physical
 * control drives it (the source). It is stored as text in the cvars
 * pad_remap_p1 .. pad_remap_p4, e.g. "A=B,B=A,LT=RB" (target=source pairs);
 * controls not listed drive themselves. Analog sticks are not remappable.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <rex/input/input.h>
#include <rex/system/xtypes.h>

namespace rex::input {

// The remappable controls, in display and serialisation order.
enum class PadControl : uint8_t {
  kA,
  kB,
  kX,
  kY,
  kLB,
  kRB,
  kLT,
  kRT,
  kBack,
  kStart,
  kLS,
  kRS,
  kDUp,
  kDDown,
  kDLeft,
  kDRight,
};
inline constexpr size_t kPadControlCount = 16;

// A trigger counts as pressed above this value (the SDL driver's
// HID_SDL_TRIGG_THRES; sdl_input_driver.cpp static_asserts they match).
inline constexpr uint8_t kPadTriggerThreshold = 0x1F;

// The token used in pad_remap_pN text: A B X Y LB RB LT RT BACK START LS RS
// DUP DDOWN DLEFT DRIGHT.
std::string_view PadControlName(PadControl control);

// Case-insensitive inverse of PadControlName. Returns false if unknown.
bool ParsePadControl(std::string_view name, PadControl* out);

struct PadRemap {
  // source[target] = the physical control that drives `target`.
  std::array<PadControl, kPadControlCount> source;

  PadRemap();  // identity
  bool IsIdentity() const;
  bool operator==(const PadRemap&) const = default;
};

// Parses "T=S,T=S,..." on top of identity. Spaces are ignored, names are
// case-insensitive, empty items are skipped, a later pair for the same target
// wins. Unknown names and malformed items are skipped; the function then
// returns false, and every valid pair still applies.
bool ParsePadRemap(std::string_view text, PadRemap* out);

// The non-identity pairs in PadControl order, e.g. "A=B,B=A"; "" for
// identity. Round-trips with ParsePadRemap.
std::string FormatPadRemap(const PadRemap& remap);

// Makes `source` drive `target`. The control `source` drove before gets the
// source `target` had, so each physical control keeps driving exactly one
// control (a swap).
void AssignPadControl(PadRemap* remap, PadControl target, PadControl source);

// Whether `control` is pressed in `pad` (triggers: above kPadTriggerThreshold).
bool IsPadControlPressed(const X_INPUT_GAMEPAD& pad, PadControl control);

// The gamepad the guest sees: each target reads its source. A trigger source
// drives a button target when above the threshold; a button source drives a
// trigger target as 255 / 0; trigger to trigger copies the analog value.
// Sticks and the buttons that are not remappable (Guide) pass through.
X_INPUT_GAMEPAD ApplyPadRemap(const PadRemap& remap, const X_INPUT_GAMEPAD& raw);

// The buttons the guest sees: `buttons` with the Guide bit (0x0400) cleared and
// every other bit kept. The Guide button belongs to the port's menu; the raw
// read (InputSystem::GetRawState) keeps it.
uint16_t GuestButtons(uint16_t buttons);

// The tail of InputSystem::GetState, after the drivers' states are merged into
// `*state` (non-null). `driver_succeeded`: some driver returned
// X_ERROR_SUCCESS; `any_connected`: some driver returned anything but
// X_ERROR_DEVICE_NOT_CONNECTED; `test_bits`: InputSystem::SetTestButtons.
//  1. test_bits != 0 and user_index == 0: if no driver succeeded, `*state` is
//     zeroed first (every field, packet_number too); then the bits are ORed
//     into the buttons and the call counts as a success. Other users never
//     get the bits.
//  2. No success: X_ERROR_EMPTY if any driver is connected, else
//     X_ERROR_DEVICE_NOT_CONNECTED; `*state` is left as it was.
//  3. Success: the buttons become GuestButtons(buttons); X_ERROR_SUCCESS.
// With test_bits == 0 the result is what GetState returned before the mask.
X_RESULT FinishGuestState(uint32_t user_index, bool driver_succeeded, bool any_connected,
                          uint16_t test_bits, X_INPUT_STATE* state);

// A user the app holds neutral (ReXApp::OnHoldsGuestUser, e.g. the pad whose
// press closed a menu, until it is released): GetState gives it a state with
// every button, trigger and stick at zero before FinishGuestState. The
// packet_number is kept, so the guest still sees a connected pad.
void NeutralGuestState(X_INPUT_STATE* state);

// The edge rule of GetState's test-only log line
// "[input][TEST] test bits 0x.... -> guest buttons 0x....": one step of it.
// `last` is the last logged pair, packed (test_bits << 16) | guest_buttons, or 0
// when no pair with bits set is logged (the start, and after the line for bits
// going back to 0). `guest_buttons`: the buttons FinishGuestState left (0 when it
// did not succeed).
//  - user_index != 0: never logs; `next` = `last`.
//  - test_bits != 0: logs when the pair differs from `last`; `next` = the pair.
//  - test_bits == 0: logs once when `last` != 0 (the bits went back to 0);
//    `next` = 0.
// When `log` is false, `next` == `last`.
struct TestLogEdge {
  bool log;
  uint32_t next;
};
TestLogEdge NextTestLogEdge(uint32_t user_index, uint16_t test_bits, uint16_t guest_buttons,
                            uint32_t last);

}  // namespace rex::input
