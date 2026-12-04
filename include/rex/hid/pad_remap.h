/**
 * @file        hid/pad_remap.h
 * @brief       Per-slot Xbox 360 gamepad button remapping helpers
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     Header-only so titles, host tests, and the rexhid module can use the exact same
 *              parse/format/apply logic without linking rexhid.
 *              A remap specifies, for each remappable Xbox control (the target), which physical
 *              control drives it (the source). Stored in hid.pad_remap_p1 .. hid.pad_remap_p4 as
 *              "target=source" pairs (e.g. "A=B,B=A,LT=RB"); controls not listed drive themselves.
 *              Analog sticks and the Guide button are not remappable.
 */

#pragma once

#include <array>
#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>

#include <rex/hid/pad.h>
#include <rex/types.h>

namespace rex::hid {

/** The remappable controls, in display and serialization order. */
enum class PadControl : u8 {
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

/** A trigger counts as pressed strictly above this value (matches trigger keystroke threshold). */
inline constexpr u8 kPadTriggerThreshold = 0x1F;

/** All button bits that PadRemap rewrites (everything except Guide and reserved bits). */
inline constexpr u16 kRemappableButtons =
    kPadA | kPadB | kPadX | kPadY | kPadLeftShoulder | kPadRightShoulder | kPadBack | kPadStart |
    kPadLeftThumb | kPadRightThumb | kPadDPadUp | kPadDPadDown | kPadDPadLeft | kPadDPadRight;

/** Full setting names for per-slot pad remaps. */
inline constexpr std::array<std::string_view, 4> kPadRemapSettings = {
    "hid.pad_remap_p1",
    "hid.pad_remap_p2",
    "hid.pad_remap_p3",
    "hid.pad_remap_p4",
};

namespace detail {

struct PadControlInfo {
  std::string_view name;
  u16 button; /**< 0 for triggers (kLT, kRT). */
};

inline constexpr std::array<PadControlInfo, kPadControlCount> kPadControls = {{
    {"A", kPadA},
    {"B", kPadB},
    {"X", kPadX},
    {"Y", kPadY},
    {"LB", kPadLeftShoulder},
    {"RB", kPadRightShoulder},
    {"LT", 0},
    {"RT", 0},
    {"BACK", kPadBack},
    {"START", kPadStart},
    {"LS", kPadLeftThumb},
    {"RS", kPadRightThumb},
    {"DUP", kPadDPadUp},
    {"DDOWN", kPadDPadDown},
    {"DLEFT", kPadDPadLeft},
    {"DRIGHT", kPadDPadRight},
}};

inline constexpr const PadControlInfo& PadControlInfoOf(PadControl control) {
  return kPadControls[static_cast<size_t>(control)];
}

inline constexpr bool IsTriggerControl(PadControl control) {
  return control == PadControl::kLT || control == PadControl::kRT;
}

inline constexpr u8 TriggerValueOf(const PadState& pad, PadControl control) {
  return control == PadControl::kLT ? pad.left_trigger : pad.right_trigger;
}

inline std::string_view TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
    s.remove_suffix(1);
  }
  return s;
}

}  // namespace detail

/**
 * Returns the token used in pad_remap_pN text:
 * A B X Y LB RB LT RT BACK START LS RS DUP DDOWN DLEFT DRIGHT.
 */
inline constexpr std::string_view PadControlName(PadControl control) {
  const size_t idx = static_cast<size_t>(control);
  return idx < kPadControlCount ? detail::kPadControls[idx].name : std::string_view{};
}

/** Case-insensitive inverse of PadControlName. Returns false if unknown or out is null. */
inline bool ParsePadControl(std::string_view name, PadControl* out) {
  if (!out) {
    return false;
  }
  name = detail::TrimAscii(name);
  for (size_t i = 0; i < kPadControlCount; ++i) {
    const std::string_view candidate = detail::kPadControls[i].name;
    if (candidate.size() != name.size()) {
      continue;
    }
    bool equal = true;
    for (size_t j = 0; j < name.size(); ++j) {
      if (std::toupper(static_cast<unsigned char>(name[j])) !=
          static_cast<unsigned char>(candidate[j])) {
        equal = false;
        break;
      }
    }
    if (equal) {
      *out = static_cast<PadControl>(i);
      return true;
    }
  }
  return false;
}

struct PadRemap {
  /** source[target] = the physical control that drives target. */
  std::array<PadControl, kPadControlCount> source{};

  constexpr PadRemap() {
    for (size_t i = 0; i < kPadControlCount; ++i) {
      source[i] = static_cast<PadControl>(i);
    }
  }

  constexpr bool IsIdentity() const { return *this == PadRemap(); }

  constexpr bool operator==(const PadRemap&) const = default;
};

/**
 * Parses "T=S,T=S,..." on top of identity. Spaces are ignored, names are case-insensitive, empty
 * items are skipped, and a later pair for the same target wins. Unknown names and malformed items
 * are skipped; the function then returns false while every valid pair still applies.
 */
inline bool ParsePadRemap(std::string_view text, PadRemap* out) {
  if (!out) {
    return false;
  }
  *out = PadRemap();
  bool all_valid = true;
  while (!text.empty()) {
    const size_t comma = text.find(',');
    const std::string_view item = detail::TrimAscii(text.substr(0, comma));
    text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
    if (item.empty()) {
      continue;
    }
    const size_t eq = item.find('=');
    PadControl target = PadControl::kA;
    PadControl source = PadControl::kA;
    if (eq == std::string_view::npos || item.find('=', eq + 1) != std::string_view::npos ||
        !ParsePadControl(item.substr(0, eq), &target) ||
        !ParsePadControl(item.substr(eq + 1), &source)) {
      all_valid = false;
      continue;
    }
    out->source[static_cast<size_t>(target)] = source;
  }
  return all_valid;
}

/**
 * Formats the non-identity pairs in PadControl order (e.g. "A=B,B=A"), or "" for identity.
 * Round-trips with ParsePadRemap.
 */
inline std::string FormatPadRemap(const PadRemap& remap) {
  std::string text;
  for (size_t i = 0; i < kPadControlCount; ++i) {
    const PadControl src = remap.source[i];
    if (src == static_cast<PadControl>(i)) {
      continue;
    }
    if (!text.empty()) {
      text += ',';
    }
    text += detail::kPadControls[i].name;
    text += '=';
    text += PadControlName(src);
  }
  return text;
}

/**
 * Makes source drive target. The control source drove before gets the source target had, so each
 * physical control keeps driving exactly one target (a swap).
 */
inline void AssignPadControl(PadRemap* remap, PadControl target, PadControl source) {
  if (!remap) {
    return;
  }
  auto& sources = remap->source;
  const PadControl previous = sources[static_cast<size_t>(target)];
  for (size_t i = 0; i < kPadControlCount; ++i) {
    if (sources[i] == source && static_cast<PadControl>(i) != target) {
      sources[i] = previous;
      break;
    }
  }
  sources[static_cast<size_t>(target)] = source;
}

/** Reports whether control is pressed in pad (triggers: strictly above kPadTriggerThreshold). */
inline bool IsPadControlPressed(const PadState& pad, PadControl control) {
  const size_t idx = static_cast<size_t>(control);
  if (idx >= kPadControlCount) {
    return false;
  }
  if (detail::IsTriggerControl(control)) {
    return detail::TriggerValueOf(pad, control) > kPadTriggerThreshold;
  }
  return (pad.buttons & detail::kPadControls[idx].button) != 0;
}

/**
 * Produces the remapped PadState: each target reads its source. A trigger source drives a button
 * target when above kPadTriggerThreshold; a button source drives a trigger target as 255 / 0;
 * trigger-to-trigger copies the analog value. Sticks and non-remappable buttons (Guide) pass
 * through unchanged.
 */
inline PadState ApplyPadRemap(const PadRemap& remap, const PadState& raw) {
  if (remap.IsIdentity()) {
    return raw;
  }
  PadState out = raw;
  u16 buttons = static_cast<u16>(raw.buttons & ~kRemappableButtons);
  u8 left_trigger = 0;
  u8 right_trigger = 0;
  for (size_t i = 0; i < kPadControlCount; ++i) {
    const PadControl target = static_cast<PadControl>(i);
    const PadControl source = remap.source[i];
    if (detail::IsTriggerControl(target)) {
      const u8 value = detail::IsTriggerControl(source)
                           ? detail::TriggerValueOf(raw, source)
                           : (IsPadControlPressed(raw, source) ? u8{0xFF} : u8{0});
      (target == PadControl::kLT ? left_trigger : right_trigger) = value;
    } else if (IsPadControlPressed(raw, source)) {
      buttons = static_cast<u16>(buttons | detail::PadControlInfoOf(target).button);
    }
  }
  out.buttons = buttons;
  out.left_trigger = left_trigger;
  out.right_trigger = right_trigger;
  return out;
}

/** Clears the Guide bit (0x0400) while keeping every other button bit. */
inline constexpr u16 GuestButtons(u16 buttons) {
  return static_cast<u16>(buttons & ~static_cast<u16>(kPadGuide));
}

/** Edge-logging state transition for test button injection on user 0. */
struct TestLogEdge {
  bool log = false;
  u32 next = 0;
};

inline constexpr TestLogEdge NextTestLogEdge(u32 user_index, u16 test_bits, u16 guest_buttons,
                                             u32 last) {
  if (user_index != 0) {
    return {false, last};
  }
  if (test_bits == 0) {
    return {last != 0, 0};
  }
  const u32 pair = (static_cast<u32>(test_bits) << 16) | guest_buttons;
  return {pair != last, pair};
}

}  // namespace rex::hid
