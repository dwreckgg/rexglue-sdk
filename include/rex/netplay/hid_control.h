/**
 * @file        netplay/hid_control.h
 * @brief       Title-facing HID control interface served by the rexhid module
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     A title does not link rexhid directly, so this is an interface served by
 *              InputModule and reached with REX_INTERFACE(rex::netplay::IHidTitleControl).
 */

#pragma once

#include <string>
#include <string_view>

#include <rex/hid/pad.h>
#include <rex/hid/pad_calibration.h>
#include <rex/hid/pad_remap.h>
#include <rex/module.h>
#include <rex/result.h>
#include <rex/types.h>

namespace rex::netplay {

/** Outcome of a non-blocking raw hardware pad read. */
enum class RawPadStatus : u8 {
  kOk,           /**< Raw hardware pad state read. */
  kBusy,         /**< Driver lock contended; retry on the next tick. */
  kNotConnected, /**< No physical pad is assigned to this user slot. */
};

/** Result of IHidTitleControl::GetRawPadState. */
struct RawPadReading {
  RawPadStatus status = RawPadStatus::kNotConnected;
  /** Unremapped hardware state with Guide kept, ignoring UI blocks, holds, and test bits. */
  rex::hid::PadState state;
};

/**
 * Extra input controls for a title: raw non-blocking pad polling (menus, Guide watch, remap
 * capture), per-slot neutral holds, per-slot button remapping, per-slot vibration gating,
 * keyboard player slot selection, keyboard key-release hold, and test button injection.
 */
REX_DECLARE_INTERFACE(IHidTitleControl, 2)
  /**
   * Non-blocking raw read of the physical hardware pad(s) assigned to a user slot. Does not apply
   * pad_remap, deadzones, guide masking, UI blocks, neutral holds, or test buttons. Synthetic
   * devices (keyboard/mouse and idle pad) are ignored. Safe to call on the UI thread.
   *
   * @param user Slot 0 to 3.
   */
  [[nodiscard]] virtual RawPadReading GetRawPadState(u32 user) = 0;

  /**
   * Holds a single user slot neutral to guest reads (GetState, TakePadPresses, GetKeystroke)
   * without affecting other slots or GetRawPadState. The slot still reports as connected.
   * Safe from any thread.
   *
   * @param user Slot 0 to 3.
   * @param held True to hold neutral, false to release.
   */
  virtual void SetUserNeutralHold(u32 user, bool held) = 0;

  /** Reports whether a user slot is currently held neutral. Safe from any thread. */
  [[nodiscard]] virtual bool IsUserNeutralHeld(u32 user) const = 0;

  /**
   * Masks every currently pressed keyboard key and mouse button in the keyboard-and-mouse pad
   * until its release event, so a key that closed a menu or dialog never reaches the guest.
   */
  virtual void HoldKeysDownNow() = 0;

  /** Returns the active parsed button remap for slot 0 to 3 (identity if out of range). */
  [[nodiscard]] virtual rex::hid::PadRemap GetPadRemap(u32 user) const = 0;

  /**
   * Sets the button remap for slot 0 to 3 (updates hid.pad_remap_p<user+1>).
   *
   * @return Ok, or an error if user >= 4 or the setting refused the write.
   */
  [[nodiscard]] virtual Result<void> SetPadRemap(u32 user, const rex::hid::PadRemap& remap) = 0;

  /** Returns the formatted remap text for slot 0 to 3 ("" for identity or out of range). */
  [[nodiscard]] virtual std::string GetPadRemapText(u32 user) const = 0;

  /**
   * Parses and applies a remap string ("A=B,B=A") for slot 0 to 3 (updates hid.pad_remap_pN).
   *
   * @return Ok, or an error if user >= 4 or the setting refused the write.
   */
  [[nodiscard]] virtual Result<void> SetPadRemapText(u32 user, std::string_view text) = 0;

  /** Returns the active parsed stick/trigger calibration for slot 0 to 3 (default if out of range). */
  [[nodiscard]] virtual rex::hid::PadCalibration GetPadCalibration(u32 user) const = 0;

  /**
   * Sets the stick/trigger calibration for slot 0 to 3 (updates hid.pad_calibration_p<user+1>).
   *
   * @return Ok, or an error if user >= 4 or the setting refused the write.
   */
  [[nodiscard]] virtual Result<void> SetPadCalibration(u32 user,
                                                       const rex::hid::PadCalibration& cal) = 0;

  /** Returns the formatted calibration text for slot 0 to 3 ("" for default or out of range). */
  [[nodiscard]] virtual std::string GetPadCalibrationText(u32 user) const = 0;

  /**
   * Parses and applies a calibration string for slot 0 to 3 (updates hid.pad_calibration_pN).
   *
   * @return Ok, or an error if user >= 4 or the setting refused the write.
   */
  [[nodiscard]] virtual Result<void> SetPadCalibrationText(u32 user, std::string_view text) = 0;

  /** Reports whether per-slot vibration is enabled for slot 0 to 3 (true if out of range). */
  [[nodiscard]] virtual bool GetSlotVibration(u32 user) const = 0;

  /**
   * Enables or disables vibration for slot 0 to 3 (updates hid.pad_vibration_p<user+1>).
   * Disabling immediately sends zero motor speeds to stop any active rumble on that slot.
   */
  [[nodiscard]] virtual Result<void> SetSlotVibration(u32 user, bool enabled) = 0;

  /** Returns the user slot (0 to 3) assigned to the keyboard-and-mouse pad. */
  [[nodiscard]] virtual u32 GetKeyboardUserIndex() const = 0;

  /** Sets the user slot (0 to 3) assigned to the keyboard-and-mouse pad (hid.mnk_user_index). */
  [[nodiscard]] virtual Result<void> SetKeyboardUserIndex(u32 user) = 0;

  /**
   * Test-only: button bits ORed into user 0's guest state before the guide_button mask.
   * 0 disables injection. GetRawPadState never sees these bits.
   */
  virtual void SetTestButtons(u16 bits) = 0;
};

}  // namespace rex::netplay
