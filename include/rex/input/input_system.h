#pragma once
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

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include <rex/input/box_input.h>
#include <rex/input/input.h>
#include <rex/input/input_driver.h>
#include <rex/system/interfaces/input.h>

namespace rex::ui {
class Window;
}

namespace rex::input {

class InputSystem : public system::IInputSystem {
 public:
  explicit InputSystem(rex::ui::Window* window);
  ~InputSystem() override;

  rex::ui::Window* window() const { return window_; }

  X_STATUS Setup() override;
  void Shutdown() override;

  void AddDriver(std::unique_ptr<InputDriver> driver);
  void AttachWindow(rex::ui::Window* window);
  void SetActiveCallback(std::function<bool()> callback);

  X_RESULT GetCapabilities(uint32_t user_index, uint32_t flags, X_INPUT_CAPABILITIES* out_caps);
  X_RESULT GetState(uint32_t user_index, X_INPUT_STATE* out_state);
  X_RESULT SetState(uint32_t user_index, X_INPUT_VIBRATION* vibration);
  X_RESULT GetKeystroke(uint32_t user_index, uint32_t flags, X_INPUT_KEYSTROKE* out_keystroke);

  // InputDriver::GetRawState of the first driver that has the controller.
  X_RESULT GetRawState(uint32_t user_index, X_INPUT_STATE* out_state);

  // Test-only: buttons GetState ORs into user 0's state before the Guide mask
  // (FinishGuestState, pad_remap.h); 0 turns it off. Set by the game's test
  // switch only, never by a player path. GetRawState never sees them.
  void SetTestButtons(uint16_t bits) { test_buttons_.store(bits, std::memory_order_relaxed); }

  // Users the app holds neutral (ReXApp::OnHoldsGuestUser): GetState gives a held
  // user's merged state NeutralGuestState (pad_remap.h) before FinishGuestState.
  // Set once before the guest runs; called from every GetState, on any thread.
  void SetGuestHoldCallback(std::function<bool(uint32_t user_index)> callback) {
    guest_hold_ = std::move(callback);
  }

  // --- XAM message boxes (box_input.h) ---

  // The app's answers for the boxes (ReXApp::OnMessageBoxBack, OnAppMenuOpen).
  // Set once before the guest runs; called on any thread.
  void SetMessageBoxHooks(std::function<box::BackAnswer(const box::BoxInfo&)> back,
                          std::function<bool()> app_menu_open);
  // The app's B / Esc rule for a box; BackAnswer::Default() when unset.
  box::BackAnswer MessageBoxBack(const box::BoxInfo& info) const;
  // Whether the app's own menu is open over the boxes; false when unset.
  bool AppMenuOpen() const;

  // UI thread, when a box closes by a pad press: GetState gives `slot` a neutral
  // state until its buttons are all up, it is gone, or box::kHoldBoundMs have
  // passed. slot > 3 or buttons 0 holds nothing (PB11).
  void StartBoxHold(uint32_t slot, uint16_t buttons);
  // On every box close: every driver ignores the keys down now until their
  // key-up (InputDriver::HoldKeysDownNow, PB12).
  void HoldKeysDownNow();

  // Test-only (DOA4_TEST_BOX): presses the boxes add to the slot they read
  // (box::ApplyTestSeam). Set once on the UI thread before any box opens and
  // read only on the UI thread: no lock (PB14).
  void SetTestBoxPresses(std::vector<box::TestPress> presses) {
    test_box_presses_ = std::move(presses);
  }
  std::vector<box::TestPress> TestBoxPresses() const { return test_box_presses_; }

 private:
  // True while `user_index`'s box hold lasts; ends it (and logs "live again"
  // once) when box::HoldEnds says so. Any thread.
  bool BoxHoldActive(uint32_t user_index);

  std::function<bool()> active_callback_;
  std::function<bool(uint32_t)> guest_hold_;
  std::function<box::BackAnswer(const box::BoxInfo&)> box_back_;
  std::function<bool()> app_menu_open_;
  std::vector<box::TestPress> test_box_presses_;
  // Per slot: the box hold's deadline in steady-clock ms (0 = no hold), and the
  // buttons it waits for (for the log).
  std::atomic<int64_t> box_hold_deadline_[4]{};
  std::atomic<uint16_t> box_hold_buttons_[4]{};
  rex::ui::Window* window_ = nullptr;

  std::vector<std::unique_ptr<InputDriver>> drivers_;

  // A test-only flag, read once per GetState call; no data hangs on it.
  std::atomic<uint16_t> test_buttons_{0};
  // Test-only: the last pair GetState's "[input][TEST]" line logged for user 0, packed as
  // NextTestLogEdge's `last` (pad_remap.h); 0 when none is active.
  std::atomic<uint32_t> test_log_last_{0};
};

/// Create a default InputSystem with SDL + NOP drivers.
/// In tool mode, only the NOP driver is added.
std::unique_ptr<InputSystem> CreateDefaultInputSystem(bool tool_mode);

}  // namespace rex::input
