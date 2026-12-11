/**
 * @file        hid/keyboard_mouse_pad.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <ranges>
#include <utility>

#include <rex/logging/log_category.h>
#include <rex/hid/pad.h>

#include "hid/input_internal.h"

namespace rex::hid::detail {

namespace {

constexpr rex::hid::PadDeviceID kKeyboardMouseDevice = rex::hid::PadDeviceID{0x4D4E4B00};
constexpr size_t kMaxQueuedKeystrokes = 256;
constexpr f64 kMouseBaseScale = 200.0;

bool IsModifierKey(VirtualKey key) {
  return key == VirtualKey::kShift || key == VirtualKey::kLShift || key == VirtualKey::kRShift ||
         key == VirtualKey::kControl || key == VirtualKey::kLControl ||
         key == VirtualKey::kRControl || key == VirtualKey::kMenu || key == VirtualKey::kLMenu ||
         key == VirtualKey::kRMenu;
}

KeyModifiers HeldModifiers(const bool (&key_down)[256]) {
  KeyModifiers mods = KeyModifiers::kNone;
  if (key_down[std::to_underlying(VirtualKey::kShift)] ||
      key_down[std::to_underlying(VirtualKey::kLShift)] ||
      key_down[std::to_underlying(VirtualKey::kRShift)]) {
    mods |= KeyModifiers::kShift;
  }
  if (key_down[std::to_underlying(VirtualKey::kControl)] ||
      key_down[std::to_underlying(VirtualKey::kLControl)] ||
      key_down[std::to_underlying(VirtualKey::kRControl)]) {
    mods |= KeyModifiers::kCtrl;
  }
  if (key_down[std::to_underlying(VirtualKey::kMenu)] ||
      key_down[std::to_underlying(VirtualKey::kLMenu)] ||
      key_down[std::to_underlying(VirtualKey::kRMenu)]) {
    mods |= KeyModifiers::kAlt;
  }
  return mods;
}

bool IsKeyActive(const bool (&key_down)[256], const bool (&key_held)[256], VirtualKey key) {
  const auto active = [&](VirtualKey vk) {
    const u16 index = static_cast<u16>(vk);
    return index < 256 && key_down[index] && !key_held[index];
  };
  switch (key) {
    case VirtualKey::kShift:
      return active(VirtualKey::kShift) || active(VirtualKey::kLShift) ||
             active(VirtualKey::kRShift);
    case VirtualKey::kControl:
      return active(VirtualKey::kControl) || active(VirtualKey::kLControl) ||
             active(VirtualKey::kRControl);
    case VirtualKey::kMenu:
      return active(VirtualKey::kMenu) || active(VirtualKey::kLMenu) ||
             active(VirtualKey::kRMenu);
    default:
      return active(key);
  }
}

bool MatchesKeyEvent(VirtualKey chord_key, VirtualKey event_key) {
  if (chord_key == event_key) {
    return true;
  }
  switch (chord_key) {
    case VirtualKey::kShift:
      return event_key == VirtualKey::kLShift || event_key == VirtualKey::kRShift;
    case VirtualKey::kControl:
      return event_key == VirtualKey::kLControl || event_key == VirtualKey::kRControl;
    case VirtualKey::kMenu:
      return event_key == VirtualKey::kLMenu || event_key == VirtualKey::kRMenu;
    default:
      return false;
  }
}

// True when another binding has a modified chord (e.g. Shift+Up) for `key` whose modifiers are
// currently held, so an unmodified binding on the same key (e.g. Up) yields to it.
bool HasActiveModifiedChordForKey(const std::array<std::vector<KeyChord>, kBindCount>& all_binds,
                                  VirtualKey key, KeyModifiers live) {
  if (live == KeyModifiers::kNone || IsModifierKey(key)) {
    return false;
  }
  for (const auto& chords : all_binds) {
    for (const KeyChord& other : chords) {
      if (other.modifiers != KeyModifiers::kNone && other.key == key &&
          HasFlags(live, other.modifiers)) {
        return true;
      }
    }
  }
  return false;
}

bool ChordModifiersMatch(const KeyChord& chord, KeyModifiers live,
                         const std::array<std::vector<KeyChord>, kBindCount>& all_binds) {
  if (chord.modifiers != KeyModifiers::kNone) {
    return HasFlags(live, chord.modifiers);
  }
  if (IsModifierKey(chord.key)) {
    return true;
  }
  return !HasActiveModifiedChordForKey(all_binds, chord.key, live);
}

bool IsBindPressed(const bool (&key_down)[256], const bool (&key_held)[256],
                   const std::vector<KeyChord>& chords,
                   const std::array<std::vector<KeyChord>, kBindCount>& all_binds) {
  const KeyModifiers live = HeldModifiers(key_down);
  return std::ranges::any_of(chords, [&](const KeyChord& chord) {
    return IsKeyActive(key_down, key_held, chord.key) &&
           ChordModifiersMatch(chord, live, all_binds);
  });
}

u8 VirtualKeyToHIDUsage(VirtualKey vk_enum) {
  const u32 vk = static_cast<u32>(vk_enum);
  if (vk >= 'A' && vk <= 'Z') {
    return static_cast<u8>(vk - 'A' + 0x04);
  }
  if (vk >= '1' && vk <= '9') {
    return static_cast<u8>(vk - '1' + 0x1E);
  }
  if (vk >= static_cast<u32>(VirtualKey::kF1) && vk <= static_cast<u32>(VirtualKey::kF12)) {
    return static_cast<u8>(vk - static_cast<u32>(VirtualKey::kF1) + 0x3A);
  }
  if (vk >= static_cast<u32>(VirtualKey::kF13) && vk <= static_cast<u32>(VirtualKey::kF24)) {
    return static_cast<u8>(vk - static_cast<u32>(VirtualKey::kF13) + 0x68);
  }
  if (vk >= static_cast<u32>(VirtualKey::kNumpad1) &&
      vk <= static_cast<u32>(VirtualKey::kNumpad9)) {
    return static_cast<u8>(vk - static_cast<u32>(VirtualKey::kNumpad1) + 0x59);
  }
  if (vk >= static_cast<u32>(VirtualKey::kLShift) && vk <= static_cast<u32>(VirtualKey::kLMenu)) {
    return static_cast<u8>(vk - static_cast<u32>(VirtualKey::kLShift) + 0xE1);
  }
  switch (vk_enum) {
    case VirtualKey::k0:
      return 0x27;
    case VirtualKey::kReturn:
      return 0x28;
    case VirtualKey::kEscape:
      return 0x29;
    case VirtualKey::kBack:
      return 0x2A;
    case VirtualKey::kTab:
      return 0x2B;
    case VirtualKey::kSpace:
      return 0x2C;
    case VirtualKey::kOemMinus:
      return 0x2D;
    case VirtualKey::kOemPlus:
      return 0x2E;
    case VirtualKey::kOem4:
      return 0x2F;
    case VirtualKey::kOem6:
      return 0x30;
    case VirtualKey::kOem5:
      return 0x31;
    case VirtualKey::kOem1:
      return 0x33;
    case VirtualKey::kOem7:
      return 0x34;
    case VirtualKey::kOem3:
      return 0x35;
    case VirtualKey::kOemComma:
      return 0x36;
    case VirtualKey::kOemPeriod:
      return 0x37;
    case VirtualKey::kOem2:
      return 0x38;
    case VirtualKey::kCapital:
      return 0x39;
    case VirtualKey::kSnapshot:
      return 0x46;
    case VirtualKey::kScroll:
      return 0x47;
    case VirtualKey::kPause:
      return 0x48;
    case VirtualKey::kInsert:
      return 0x49;
    case VirtualKey::kHome:
      return 0x4A;
    case VirtualKey::kPrior:
      return 0x4B;
    case VirtualKey::kDelete:
      return 0x4C;
    case VirtualKey::kEnd:
      return 0x4D;
    case VirtualKey::kNext:
      return 0x4E;
    case VirtualKey::kRight:
      return 0x4F;
    case VirtualKey::kLeft:
      return 0x50;
    case VirtualKey::kDown:
      return 0x51;
    case VirtualKey::kUp:
      return 0x52;
    case VirtualKey::kNumLock:
      return 0x53;
    case VirtualKey::kDivide:
      return 0x54;
    case VirtualKey::kMultiply:
      return 0x55;
    case VirtualKey::kSubtract:
      return 0x56;
    case VirtualKey::kAdd:
      return 0x57;
    case VirtualKey::kNumpad0:
      return 0x62;
    case VirtualKey::kDecimal:
      return 0x63;
    case VirtualKey::kApps:
      return 0x65;
    default:
      return 0x00;
  }
}

constexpr std::array<std::pair<size_t, u16>, 15> kButtonBinds = {{
    {kBindA, rex::hid::kPadA},
    {kBindB, rex::hid::kPadB},
    {kBindX, rex::hid::kPadX},
    {kBindY, rex::hid::kPadY},
    {kBindLeftShoulder, rex::hid::kPadLeftShoulder},
    {kBindRightShoulder, rex::hid::kPadRightShoulder},
    {kBindLStickPress, rex::hid::kPadLeftThumb},
    {kBindRStickPress, rex::hid::kPadRightThumb},
    {kBindBack, rex::hid::kPadBack},
    {kBindStart, rex::hid::kPadStart},
    {kBindGuide, rex::hid::kPadGuide},
    {kBindDPadUp, rex::hid::kPadDPadUp},
    {kBindDPadDown, rex::hid::kPadDPadDown},
    {kBindDPadLeft, rex::hid::kPadDPadLeft},
    {kBindDPadRight, rex::hid::kPadDPadRight},
}};

Error NotConnected() {
  return Error(ErrorCategory::kNotFound, "keyboard and mouse emulation is off");
}

}  // namespace

KeyboardMousePad::KeyboardMousePad(rex::hid::InputSettings& settings, hid::IBindingSet& bindings,
                                   const std::atomic<bool>& focused)
    : settings_(settings), bindings_(bindings), focused_(focused) {
  RefreshBinds();
}

KeyboardMousePad::~KeyboardMousePad() = default;

void KeyboardMousePad::RefreshBinds() {
  for (const std::string& message : bindings_.TakeParseErrors()) {
    REXHID_WARN("{}, the binding keeps its previous keys", message);
  }
  const u32 generation = bindings_.GetGeneration();
  if (generation == bind_generation_) {
    return;
  }
  bind_generation_ = generation;
  std::array<std::vector<KeyChord>, kBindCount> fresh;
  for (size_t i = 0; i < kBindCount; ++i) {
    for (const InputSource& source : bindings_.GetSources(i)) {
      if (source.type == InputSourceType::kKey) {
        fresh[i].push_back({static_cast<VirtualKey>(source.code), source.modifiers});
      }
    }
  }
  std::lock_guard lock(mutex_);
  binds_ = std::move(fresh);
}

bool KeyboardMousePad::IsEnabled() const {
  return settings_.mnk_mode.Get() || settings_.mnk_passthrough.Get();
}

bool KeyboardMousePad::IsPassthrough() const {
  return settings_.mnk_passthrough.Get();
}

u64 KeyboardMousePad::GetDeviceRevision() const {
  const u32 slot = static_cast<u32>(
      std::clamp(settings_.mnk_user_index.Get(), 0, static_cast<i32>(kMaxUsers - 1)));
  const u32 mode = (IsEnabled() ? 1u : 0u) | (IsPassthrough() ? 2u : 0u) | (slot << 2);
  if (listed_mode_.exchange(mode, std::memory_order_relaxed) != mode) {
    revision_.fetch_add(1, std::memory_order_relaxed);
  }
  return revision_.load(std::memory_order_relaxed);
}

void KeyboardMousePad::EnumerateDevices(std::vector<rex::hid::PadDevice>& out) {
  if (!IsEnabled()) {
    return;
  }
  rex::hid::PadDevice device;
  device.id = kKeyboardMouseDevice;
  device.name = IsPassthrough() ? "Keyboard" : "Keyboard and Mouse";
  out.push_back(std::move(device));
}

Result<rex::hid::PadCapabilities> KeyboardMousePad::GetDeviceCapabilities(
    rex::hid::PadDeviceID id) {
  if (!IsEnabled() || id != kKeyboardMouseDevice) {
    return std::unexpected(NotConnected());
  }
  if (IsPassthrough()) {
    rex::hid::PadCapabilities caps;
    caps.subtype = kSubtypeUSBKeyboard;
    return caps;
  }
  return MakeFullPadCapabilities();
}

bool KeyboardMousePad::IsPressed(size_t index) const {
  return IsBindPressed(key_down_, key_held_, binds_[index], binds_);
}

Result<rex::hid::PadState> KeyboardMousePad::GetDeviceState(rex::hid::PadDeviceID id) {
  if (!IsEnabled() || id != kKeyboardMouseDevice) {
    return std::unexpected(NotConnected());
  }
  if (IsPassthrough()) {
    return Err<rex::hid::PadState>(ErrorCategory::kNotFound,
                                   "passthrough keeps the user free for a pad");
  }

  const bool focused = focused_.load(std::memory_order_relaxed);
  pointer_lock_.store(settings_.mnk_mouse.Get() && focused, std::memory_order_relaxed);
  if (!focused) {
    return rex::hid::PadState{};
  }

  std::lock_guard guard(mutex_);

  rex::hid::PadState state;
  u16 buttons = 0;
  for (const auto& [index, bit] : kButtonBinds) {
    if (IsPressed(index)) {
      buttons |= bit;
    }
  }

  i32 lx = 0;
  i32 ly = 0;
  i32 rx = 0;
  i32 ry = 0;
  if (IsPressed(kBindLStickLeft)) {
    lx -= INT16_MAX;
  }
  if (IsPressed(kBindLStickRight)) {
    lx += INT16_MAX;
  }
  if (IsPressed(kBindLStickUp)) {
    ly += INT16_MAX;
  }
  if (IsPressed(kBindLStickDown)) {
    ly -= INT16_MAX;
  }
  if (IsPressed(kBindRStickLeft)) {
    rx -= INT16_MAX;
  }
  if (IsPressed(kBindRStickRight)) {
    rx += INT16_MAX;
  }
  if (IsPressed(kBindRStickUp)) {
    ry += INT16_MAX;
  }
  if (IsPressed(kBindRStickDown)) {
    ry -= INT16_MAX;
  }

  if (settings_.mnk_mouse.Get()) {
    const f64 sensitivity = settings_.mnk_sensitivity.Get();
    rx += static_cast<i32>(static_cast<f64>(mouse_dx_) * sensitivity * kMouseBaseScale);
    ry += static_cast<i32>(static_cast<f64>(-mouse_dy_) * sensitivity * kMouseBaseScale);
  }
  mouse_dx_ = 0.0f;
  mouse_dy_ = 0.0f;

  auto clamp16 = [](i32 value) {
    return static_cast<i16>(
        std::clamp(value, static_cast<i32>(INT16_MIN), static_cast<i32>(INT16_MAX)));
  };
  state.buttons = buttons;
  state.left_trigger = IsPressed(kBindLeftTrigger) ? 0xFF : 0;
  state.right_trigger = IsPressed(kBindRightTrigger) ? 0xFF : 0;
  state.thumb_lx = clamp16(lx);
  state.thumb_ly = clamp16(ly);
  state.thumb_rx = clamp16(rx);
  state.thumb_ry = clamp16(ry);
  return state;
}

u16 KeyboardMousePad::TakeDevicePresses(rex::hid::PadDeviceID id) {
  if (!IsEnabled() || IsPassthrough() || id != kKeyboardMouseDevice) {
    return 0;
  }
  std::lock_guard lock(mutex_);
  return std::exchange(pressed_, u16{0});
}

Result<void> KeyboardMousePad::SetDeviceVibration(rex::hid::PadDeviceID id,
                                                  const rex::hid::PadVibration&) {
  if (!IsEnabled() || id != kKeyboardMouseDevice) {
    return std::unexpected(NotConnected());
  }
  return {};
}

Result<rex::hid::PadKeystroke> KeyboardMousePad::TakeKeystroke() {
  if (!IsEnabled() || !IsPassthrough()) {
    return std::unexpected(NotConnected());
  }
  std::lock_guard lock(mutex_);
  if (queue_.empty()) {
    return Err<rex::hid::PadKeystroke>(ErrorCategory::kNotFound, "no keystroke is queued");
  }
  rex::hid::PadKeystroke keystroke = queue_.front();
  queue_.pop_front();
  return keystroke;
}

void KeyboardMousePad::HoldKeysDownNow() {
  std::lock_guard lock(mutex_);
  std::memcpy(key_held_, key_down_, sizeof(key_held_));
}

void KeyboardMousePad::OnEvent(InputEvent& event) {
  RefreshBinds();
  switch (event.type) {
    case InputEvent::Type::kKeyDown:
      OnKey(event, true);
      break;
    case InputEvent::Type::kKeyUp:
      OnKey(event, false);
      break;
    case InputEvent::Type::kKeyChar:
      OnChar(event);
      break;
    case InputEvent::Type::kButtonDown:
      OnButton(event, true);
      break;
    case InputEvent::Type::kButtonUp:
      OnButton(event, false);
      break;
    case InputEvent::Type::kMotion:
      OnMotion(event);
      break;
    case InputEvent::Type::kFocusLost:
      OnFocusLost();
      break;
    default:
      break;
  }
}

void KeyboardMousePad::PushKeystroke(const rex::hid::PadKeystroke& keystroke) {
  if (queue_.size() >= kMaxQueuedKeystrokes) {
    queue_.pop_front();
  }
  queue_.push_back(keystroke);
}

void KeyboardMousePad::SetKeyState(u16 key, bool down) {
  if (key < 256) {
    key_down_[key] = down;
  }
}

void KeyboardMousePad::LatchPresses(u16 key) {
  const KeyModifiers live = HeldModifiers(key_down_);
  const VirtualKey event_key = static_cast<VirtualKey>(key);
  for (const auto& [index, bit] : kButtonBinds) {
    if (std::ranges::any_of(binds_[index], [&](const KeyChord& chord) {
          return MatchesKeyEvent(chord.key, event_key) && ChordModifiersMatch(chord, live, binds_);
        })) {
      pressed_ = static_cast<u16>(pressed_ | bit);
    }
  }
}

void KeyboardMousePad::OnKey(const InputEvent& event, bool down) {
  const u16 index = static_cast<u16>(event.key);
  if (!down) {
    std::lock_guard lock(mutex_);
    if (index < 256) {
      key_held_[index] = false;
    }
    if (!IsEnabled()) {
      return;
    }
    if (IsPassthrough()) {
      rex::hid::PadKeystroke keystroke;
      keystroke.virtual_key = index;
      keystroke.hid_code = VirtualKeyToHIDUsage(event.key);
      u16 flags = kKeystrokeKeyUp;
      if (HasFlags(event.modifiers, KeyModifiers::kShift)) {
        flags |= kKeystrokeShift;
      }
      if (HasFlags(event.modifiers, KeyModifiers::kCtrl)) {
        flags |= kKeystrokeCtrl;
      }
      if (HasFlags(event.modifiers, KeyModifiers::kAlt)) {
        flags |= kKeystrokeAlt;
      }
      keystroke.flags = flags;
      PushKeystroke(keystroke);
      return;
    }
    SetKeyState(index, false);
    return;
  }
  if (!IsEnabled() || !focused_.load(std::memory_order_relaxed)) {
    return;
  }
  std::lock_guard lock(mutex_);
  if (IsPassthrough()) {
    rex::hid::PadKeystroke keystroke;
    keystroke.virtual_key = index;
    keystroke.hid_code = VirtualKeyToHIDUsage(event.key);
    u16 flags = kKeystrokeKeyDown;
    if (event.repeat) {
      flags |= kKeystrokeRepeat;
    }
    if (HasFlags(event.modifiers, KeyModifiers::kShift)) {
      flags |= kKeystrokeShift;
    }
    if (HasFlags(event.modifiers, KeyModifiers::kCtrl)) {
      flags |= kKeystrokeCtrl;
    }
    if (HasFlags(event.modifiers, KeyModifiers::kAlt)) {
      flags |= kKeystrokeAlt;
    }
    keystroke.flags = flags;
    PushKeystroke(keystroke);
    return;
  }
  if (index < 256 && !event.repeat) {
    key_held_[index] = false;
  }
  SetKeyState(index, true);
  if (!event.repeat) {
    LatchPresses(index);
  }
}

void KeyboardMousePad::OnChar(const InputEvent& event) {
  if (!IsEnabled() || !IsPassthrough()) {
    return;
  }
  std::lock_guard lock(mutex_);
  if (queue_.empty()) {
    return;
  }
  rex::hid::PadKeystroke& last = queue_.back();
  if (!(last.flags & kKeystrokeKeyDown) || last.unicode != 0) {
    return;
  }
  last.unicode = static_cast<u16>(event.character);
  last.flags = static_cast<u16>(last.flags | kKeystrokeValidUnicode);
}

void KeyboardMousePad::OnButton(const InputEvent& event, bool down) {
  VirtualKey key = VirtualKey::kNone;
  switch (event.button) {
    case MouseButton::kLeft:
      key = VirtualKey::kLButton;
      break;
    case MouseButton::kRight:
      key = VirtualKey::kRButton;
      break;
    case MouseButton::kMiddle:
      key = VirtualKey::kMButton;
      break;
    case MouseButton::kX1:
      key = VirtualKey::kXButton1;
      break;
    case MouseButton::kX2:
      key = VirtualKey::kXButton2;
      break;
    case MouseButton::kNone:
      return;
  }
  const u16 index = std::to_underlying(key);
  if (!down) {
    std::lock_guard lock(mutex_);
    if (index < 256) {
      key_held_[index] = false;
    }
    if (!IsEnabled()) {
      return;
    }
    SetKeyState(index, false);
    return;
  }
  if (!IsEnabled() || !focused_.load(std::memory_order_relaxed)) {
    return;
  }
  std::lock_guard lock(mutex_);
  if (index < 256) {
    key_held_[index] = false;
  }
  SetKeyState(index, true);
  if (!IsPassthrough()) {
    LatchPresses(index);
  }
}

void KeyboardMousePad::OnMotion(const InputEvent& event) {
  if (!IsEnabled() || !focused_.load(std::memory_order_relaxed)) {
    return;
  }
  std::lock_guard lock(mutex_);
  mouse_dx_ += event.dx;
  mouse_dy_ += event.dy;
}

void KeyboardMousePad::OnFocusLost() {
  pointer_lock_.store(false, std::memory_order_relaxed);
  std::lock_guard lock(mutex_);
  std::memset(key_down_, 0, sizeof(key_down_));
  std::memset(key_held_, 0, sizeof(key_held_));
  pressed_ = 0;
  mouse_dx_ = 0.0f;
  mouse_dy_ = 0.0f;
}

}  // namespace rex::hid::detail
