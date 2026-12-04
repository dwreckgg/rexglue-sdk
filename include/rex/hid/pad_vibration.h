/**
 * @file        hid/pad_vibration.h
 * @brief       Per-slot controller vibration switch helpers
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     The settings hid.pad_vibration_p1 .. hid.pad_vibration_p4 (bool, default true)
 *              switch a slot's rumble off: InputSystem::SetVibration sends zero motor speeds to
 *              the drivers for a disabled slot while still calling the drivers.
 */

#pragma once

#include <array>
#include <string_view>

#include <rex/hid/pad.h>
#include <rex/types.h>

namespace rex::hid {

/** Full setting names for per-slot vibration switches. */
inline constexpr std::array<std::string_view, 4> kPadVibrationSettings = {
    "hid.pad_vibration_p1",
    "hid.pad_vibration_p2",
    "hid.pad_vibration_p3",
    "hid.pad_vibration_p4",
};

/**
 * Returns the vibration speeds to send to drivers for user_index: both motors zero when the slot
 * (0 to 3) is switched off in enabled, else requested unchanged. Slots >= 4 get requested.
 */
inline constexpr PadVibration VibrationToSend(u32 user_index, const PadVibration& requested,
                                              const std::array<bool, 4>& enabled) {
  if (user_index < enabled.size() && !enabled[user_index]) {
    return PadVibration{};
  }
  return requested;
}

}  // namespace rex::hid
