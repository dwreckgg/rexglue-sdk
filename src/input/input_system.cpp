/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <chrono>
#include <cmath>

#include <rex/dbg.h>
#include <rex/input/flags.h>
#include <rex/input/input_driver.h>
#include <rex/input/input_system.h>
#include <rex/input/mnk/mnk_input_driver.h>
#include <rex/input/nop/nop_input_driver.h>
#include <rex/input/pad_remap.h>
#include <rex/input/pad_vibration.h>
#include <rex/input/sdl/sdl_input_driver.h>
#include <rex/input/xinput/xinput_input_driver.h>
#include <rex/logging.h>

REXCVAR_DEFINE_STRING(input_backend, "sdl", "Input", "Input backend: sdl, xinput")
    .allowed({"sdl", "xinput"});

REXCVAR_DEFINE_BOOL(guide_button, false, "Input", "Enable guide button pass-through");

REXCVAR_DEFINE_BOOL(pad_vibration_p1, true, "Input",
                    "Player 1 controller vibration (off: the motors never run)");
REXCVAR_DEFINE_BOOL(pad_vibration_p2, true, "Input",
                    "Player 2 controller vibration (off: the motors never run)");
REXCVAR_DEFINE_BOOL(pad_vibration_p3, true, "Input",
                    "Player 3 controller vibration (off: the motors never run)");
REXCVAR_DEFINE_BOOL(pad_vibration_p4, true, "Input",
                    "Player 4 controller vibration (off: the motors never run)");
namespace rex::input {

InputSystem::InputSystem(rex::ui::Window* window) : window_(window) {}

InputSystem::~InputSystem() = default;

X_STATUS InputSystem::Setup() {
  return X_STATUS_SUCCESS;
}

void InputSystem::Shutdown() {
  drivers_.clear();
}

void InputSystem::AddDriver(std::unique_ptr<InputDriver> driver) {
  drivers_.push_back(std::move(driver));
}

void InputSystem::AttachWindow(rex::ui::Window* window) {
  window_ = window;
  for (auto& driver : drivers_) {
    driver->OnWindowAvailable(window);
  }
}

void InputSystem::SetActiveCallback(std::function<bool()> callback) {
  for (auto& driver : drivers_) {
    driver->set_is_active_callback(callback);
  }
  active_callback_ = std::move(callback);
}

namespace {
int64_t SteadyNowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

void InputSystem::SetMessageBoxHooks(std::function<box::BackAnswer(const box::BoxInfo&)> back,
                                     std::function<bool()> app_menu_open) {
  box_back_ = std::move(back);
  app_menu_open_ = std::move(app_menu_open);
}

box::BackAnswer InputSystem::MessageBoxBack(const box::BoxInfo& info) const {
  return box_back_ ? box_back_(info) : box::BackAnswer::Default();
}

bool InputSystem::AppMenuOpen() const {
  return app_menu_open_ ? app_menu_open_() : false;
}

void InputSystem::StartBoxHold(uint32_t slot, uint16_t buttons) {
  if (slot > 3 || buttons == 0) {
    return;
  }
  box_hold_buttons_[slot].store(buttons, std::memory_order_relaxed);
  box_hold_deadline_[slot].store(SteadyNowMs() + box::kHoldBoundMs, std::memory_order_release);
  REXLOG_INFO("[input] box hold: slot {} neutral until its buttons 0x{:04X} are up", slot,
              buttons);
}

void InputSystem::HoldKeysDownNow() {
  for (auto& driver : drivers_) {
    driver->HoldKeysDownNow();
  }
}

bool InputSystem::BoxHoldActive(uint32_t user_index) {
  if (user_index > 3) {
    return false;
  }
  int64_t deadline = box_hold_deadline_[user_index].load(std::memory_order_acquire);
  if (deadline == 0) {
    return false;
  }
  // GetRawState never blocks (a try-lock: BUSY keeps the hold), so guest threads may call it (PB19).
  X_INPUT_STATE raw = {};
  const X_RESULT read_result = GetRawState(user_index, &raw);
  const box::PadRead read = read_result == X_ERROR_SUCCESS ? box::PadRead::kOk
                            : read_result == X_ERROR_BUSY  ? box::PadRead::kBusy
                                                           : box::PadRead::kGone;
  if (!box::HoldEnds(read, static_cast<uint16_t>(raw.gamepad.buttons), SteadyNowMs(), deadline)) {
    return true;
  }
  // Two guest threads read user 0; the one that clears this deadline logs. A newer hold started
  // meanwhile has another deadline, so it is never cleared here.
  if (box_hold_deadline_[user_index].compare_exchange_strong(deadline, 0,
                                                             std::memory_order_acq_rel)) {
    REXLOG_INFO("[input] box hold: slot {} live again", user_index);
  }
  return false;
}

X_RESULT InputSystem::GetCapabilities(uint32_t user_index, uint32_t flags,
                                      X_INPUT_CAPABILITIES* out_caps) {
  SCOPE_profile_cpu_f("hid");

  bool any_connected = false;
  for (auto& driver : drivers_) {
    X_RESULT result = driver->GetCapabilities(user_index, flags, out_caps);
    if (result != X_ERROR_DEVICE_NOT_CONNECTED) {
      any_connected = true;
    }
    if (result == X_ERROR_SUCCESS) {
      return result;
    }
  }
  return any_connected ? X_ERROR_EMPTY : X_ERROR_DEVICE_NOT_CONNECTED;
}

X_RESULT InputSystem::GetRawState(uint32_t user_index, X_INPUT_STATE* out_state) {
  for (auto& driver : drivers_) {
    X_RESULT result = driver->GetRawState(user_index, out_state);
    if (result != X_ERROR_DEVICE_NOT_CONNECTED) {
      return result;
    }
  }
  return X_ERROR_DEVICE_NOT_CONNECTED;
}

X_RESULT InputSystem::GetState(uint32_t user_index, X_INPUT_STATE* out_state) {
  SCOPE_profile_cpu_f("hid");

  bool any_connected = false;
  bool first_result = true;
  X_INPUT_STATE merged = {};

  for (auto& driver : drivers_) {
    X_INPUT_STATE state = {};
    X_RESULT result = driver->GetState(user_index, &state);
    if (result != X_ERROR_DEVICE_NOT_CONNECTED) {
      any_connected = true;
    }
    if (result == X_ERROR_SUCCESS) {
      if (first_result) {
        merged = state;
        first_result = false;
      } else {
        // Merge: OR buttons, max triggers, max-magnitude sticks
        merged.gamepad.buttons = static_cast<uint16_t>(merged.gamepad.buttons) |
                                 static_cast<uint16_t>(state.gamepad.buttons);
        merged.gamepad.left_trigger =
            std::max(merged.gamepad.left_trigger, state.gamepad.left_trigger);
        merged.gamepad.right_trigger =
            std::max(merged.gamepad.right_trigger, state.gamepad.right_trigger);

        auto merge_axis = [](int16_t a, int16_t b) -> int16_t {
          return (std::abs(static_cast<int>(a)) >= std::abs(static_cast<int>(b))) ? a : b;
        };
        merged.gamepad.thumb_lx = merge_axis(merged.gamepad.thumb_lx, state.gamepad.thumb_lx);
        merged.gamepad.thumb_ly = merge_axis(merged.gamepad.thumb_ly, state.gamepad.thumb_ly);
        merged.gamepad.thumb_rx = merge_axis(merged.gamepad.thumb_rx, state.gamepad.thumb_rx);
        merged.gamepad.thumb_ry = merge_axis(merged.gamepad.thumb_ry, state.gamepad.thumb_ry);

        if (static_cast<uint32_t>(state.packet_number) >
            static_cast<uint32_t>(merged.packet_number)) {
          merged.packet_number = state.packet_number;
        }
      }
    }
  }

  // A user the app holds neutral (the pad whose press closed its menu, until released).
  if (!first_result && guest_hold_ && guest_hold_(user_index)) {
    NeutralGuestState(&merged);
  }
  // The SDK's box hold (PB11): the pad whose press closed a XAM message box, until released.
  // Checked on every call so the hold can end; OR'd with the app hold above.
  if (BoxHoldActive(user_index) && !first_result) {
    NeutralGuestState(&merged);
  }
  // The guest never sees the Guide bit; user 0 also gets the test buttons (pad_remap.h).
  const uint16_t test_bits = test_buttons_.load(std::memory_order_relaxed);
  const X_RESULT result =
      FinishGuestState(user_index, !first_result, any_connected, test_bits, &merged);
  // Test-only (the positive control that the test bits reach the guest): an edge-logged line for
  // user 0 (NextTestLogEdge, pad_remap.h). Bits never set: one relaxed load, nothing logged.
  // Callers for user 0 run on two threads (XamInputGetState's guest thread and the game's netplay
  // pad read in its frame hook); the compare-exchange lets one caller log each edge, and a caller
  // that loses it decides again against the pair the winner stored.
  if (user_index == 0) {
    uint32_t last = test_log_last_.load(std::memory_order_relaxed);
    if (test_bits != 0 || last != 0) {
      const uint16_t guest =
          result == X_ERROR_SUCCESS ? static_cast<uint16_t>(merged.gamepad.buttons) : uint16_t{0};
      TestLogEdge step = NextTestLogEdge(user_index, test_bits, guest, last);
      while (step.log) {
        if (test_log_last_.compare_exchange_weak(last, step.next, std::memory_order_relaxed)) {
          REXLOG_INFO("[input][TEST] test bits 0x{:04X} -> guest buttons 0x{:04X}", test_bits,
                      guest);
          break;
        }
        step = NextTestLogEdge(user_index, test_bits, guest, last);
      }
    }
  }
  if (result == X_ERROR_SUCCESS && out_state) {
    *out_state = merged;
  }
  return result;
}

X_RESULT InputSystem::SetState(uint32_t user_index, X_INPUT_VIBRATION* vibration) {
  SCOPE_profile_cpu_f("hid");

  // The per-slot switch: an off slot's drivers get a copy with both motors zero. They are still
  // called, so the result is the same either way, and *vibration (guest memory) is never written.
  const std::array<bool, 4> enabled = {REXCVAR_GET(pad_vibration_p1), REXCVAR_GET(pad_vibration_p2),
                                       REXCVAR_GET(pad_vibration_p3), REXCVAR_GET(pad_vibration_p4)};
  X_INPUT_VIBRATION send = VibrationToSend(user_index, *vibration, enabled);

  bool any_connected = false;
  for (auto& driver : drivers_) {
    X_RESULT result = driver->SetState(user_index, &send);
    if (result != X_ERROR_DEVICE_NOT_CONNECTED) {
      any_connected = true;
    }
    if (result == X_ERROR_SUCCESS) {
      return result;
    }
  }
  return any_connected ? X_ERROR_EMPTY : X_ERROR_DEVICE_NOT_CONNECTED;
}

X_RESULT InputSystem::GetKeystroke(uint32_t user_index, uint32_t flags,
                                   X_INPUT_KEYSTROKE* out_keystroke) {
  SCOPE_profile_cpu_f("hid");

  bool any_connected = false;
  for (auto& driver : drivers_) {
    X_INPUT_KEYSTROKE keystroke = {};
    X_RESULT result = driver->GetKeystroke(user_index, flags, out_keystroke ? &keystroke : nullptr);
    if (result != X_ERROR_DEVICE_NOT_CONNECTED) {
      any_connected = true;
    }
    if (result == X_ERROR_SUCCESS) {
      // PB16: the driver has consumed its event; while input is inactive (a box or overlay) or the
      // user is under the app hold or the box hold, the guest gets no DOWN or REPEAT keystroke.
      // A KEYUP always passes (R16): the driver sends one for each held button as input turns
      // inactive and sends none again, and an UP cannot act in the game.
      const bool key_up = (static_cast<uint16_t>(keystroke.flags) & X_INPUT_KEYSTROKE_KEYUP) != 0;
      if (!key_up &&
          ((active_callback_ && !active_callback_()) ||
           (guest_hold_ && guest_hold_(user_index)) || BoxHoldActive(user_index))) {
        return X_ERROR_EMPTY;
      }
      if (out_keystroke) {
        *out_keystroke = keystroke;
      }
      return result;
    }
    if (result == X_ERROR_EMPTY) {
      return result;
    }
  }
  return any_connected ? X_ERROR_EMPTY : X_ERROR_DEVICE_NOT_CONNECTED;
}

std::unique_ptr<InputSystem> CreateDefaultInputSystem(bool tool_mode) {
  auto input = std::make_unique<InputSystem>(nullptr);

  if (!tool_mode) {
#if REX_PLATFORM_WIN32
    if (REXCVAR_GET(input_backend) == "xinput") {
      auto xinput_driver = std::make_unique<xinput::XinputInputDriver>(nullptr, 0);
      if (xinput_driver->Setup() == X_STATUS_SUCCESS) {
        input->AddDriver(std::move(xinput_driver));
      }
    }
#endif

    if (REXCVAR_GET(input_backend) == "sdl") {
      auto sdl_driver = std::make_unique<sdl::SDLInputDriver>(nullptr, 0);
      if (sdl_driver->Setup() == X_STATUS_SUCCESS) {
        input->AddDriver(std::move(sdl_driver));
      }
    }

    // MnK driver (keyboard/mouse -> controller emulation)
    auto mnk_driver = std::make_unique<mnk::MnkInputDriver>(nullptr, 0);
    if (mnk_driver->Setup() == X_STATUS_SUCCESS) {
      input->AddDriver(std::move(mnk_driver));
    }
  }

  // NOP driver (primary in tool mode, fallback otherwise)
  uint8_t nop_index = tool_mode ? 0 : 1;
  input->AddDriver(std::make_unique<nop::NopInputDriver>(nullptr, nop_index));
  return input;
}

}  // namespace rex::input
