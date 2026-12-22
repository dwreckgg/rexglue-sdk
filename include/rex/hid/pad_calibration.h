/**
 * @file        hid/pad_calibration.h
 * @brief       Per-slot Xbox 360 gamepad stick calibration, deadzones, and trigger thresholds
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     Header-only so titles, host tests, and the rexhid module share the exact same
 *              parse/format/apply logic without linking rexhid.
 *              Stored in hid.pad_calibration_p1 .. hid.pad_calibration_p4 as compact comma-separated
 *              key=value pairs (empty string = all defaults).
 */

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

#include <rex/hid/pad.h>
#include <rex/types.h>

namespace rex::hid {

inline constexpr u8 kMaxDeadzonePct = 50;
inline constexpr i16 kMaxCenterOffset = 16384;    /**< 50% of half-axis; rejects held sticks on re-center. */
inline constexpr i32 kMinCalibrationSpan = 8192;  /**< ~25% of half-axis; prevents noise blow-up. */
inline constexpr u8 kMaxTriggerThreshold = 254;   /**< 0 = default pass-through, 1..254 = custom actuation. */

/** Full setting names for per-slot pad calibration. */
inline constexpr std::array<std::string_view, 4> kPadCalibrationSettings = {
    "hid.pad_calibration_p1",
    "hid.pad_calibration_p2",
    "hid.pad_calibration_p3",
    "hid.pad_calibration_p4",
};

struct StickAxes {
  i16 x = 0;
  i16 y = 0;

  constexpr bool operator==(const StickAxes&) const = default;
};

struct StickCalibration {
  i16 center_x = 0;
  i16 center_y = 0;
  bool has_range = false;
  i16 min_x = -32768;
  i16 max_x = 32767;
  i16 min_y = -32768;
  i16 max_y = 32767;
  u8 deadzone_pct = 0; /**< 0 = off, 1..50 = circular radial deadzone percent. */

  constexpr bool IsDefault() const {
    return center_x == 0 && center_y == 0 && !has_range && deadzone_pct == 0;
  }

  constexpr bool operator==(const StickCalibration&) const = default;
};

struct PadCalibration {
  StickCalibration left{};
  StickCalibration right{};
  u8 left_trigger_threshold = 0;  /**< 0 = pass-through default, 1..254 = custom actuation. */
  u8 right_trigger_threshold = 0; /**< 0 = pass-through default, 1..254 = custom actuation. */

  constexpr bool IsDefault() const {
    return left.IsDefault() && right.IsDefault() && left_trigger_threshold == 0 &&
           right_trigger_threshold == 0;
  }

  constexpr bool operator==(const PadCalibration&) const = default;
};

namespace detail {

inline std::string_view TrimCalAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
    s.remove_suffix(1);
  }
  return s;
}

inline bool ParseI32Exact(std::string_view s, i32* out) {
  s = TrimCalAscii(s);
  if (s.empty() || !out) {
    return false;
  }
  i32 value = 0;
  const char* begin = s.data();
  const char* end = begin + s.size();
  const auto res = std::from_chars(begin, end, value);
  if (res.ec != std::errc{} || res.ptr != end) {
    return false;
  }
  *out = value;
  return true;
}

inline bool IsValidCenter(i32 cx, i32 cy) {
  return cx >= -static_cast<i32>(kMaxCenterOffset) && cx <= static_cast<i32>(kMaxCenterOffset) &&
         cy >= -static_cast<i32>(kMaxCenterOffset) && cy <= static_cast<i32>(kMaxCenterOffset);
}

inline bool IsValidRange(i32 cx, i32 cy, i32 min_x, i32 max_x, i32 min_y, i32 max_y) {
  if (min_x < -32768 || min_x > 32767 || max_x < -32768 || max_x > 32767 || min_y < -32768 ||
      min_y > 32767 || max_y < -32768 || max_y > 32767) {
    return false;
  }
  return (max_x - cx) >= kMinCalibrationSpan && (cx - min_x) >= kMinCalibrationSpan &&
         (max_y - cy) >= kMinCalibrationSpan && (cy - min_y) >= kMinCalibrationSpan;
}

inline i16 QuantizeAxis(f64 v) {
  if (v >= 0.0) {
    const long long q = std::llround(v * 32767.0);
    return static_cast<i16>(std::clamp(q, 0LL, 32767LL));
  }
  const long long q = std::llround(v * 32768.0);
  return static_cast<i16>(std::clamp(q, -32768LL, 0LL));
}

}  // namespace detail

/** Applies stick center offset, range normalization, and smooth circular radial deadzone. */
inline StickAxes ApplyStickCalibration(const StickCalibration& cal, i16 raw_x, i16 raw_y) {
  if (cal.IsDefault()) {
    return {raw_x, raw_y};
  }

  const f64 cx = static_cast<f64>(cal.center_x);
  const f64 cy = static_cast<f64>(cal.center_y);
  const f64 dx = static_cast<f64>(raw_x) - cx;
  const f64 dy = static_cast<f64>(raw_y) - cy;

  const f64 min_span = static_cast<f64>(kMinCalibrationSpan);
  f64 pos_x = 32767.0;
  f64 neg_x = 32768.0;
  f64 pos_y = 32767.0;
  f64 neg_y = 32768.0;
  if (cal.has_range) {
    pos_x = std::max(min_span, static_cast<f64>(cal.max_x) - cx);
    neg_x = std::max(min_span, cx - static_cast<f64>(cal.min_x));
    pos_y = std::max(min_span, static_cast<f64>(cal.max_y) - cy);
    neg_y = std::max(min_span, cy - static_cast<f64>(cal.min_y));
  } else {
    pos_x = std::max(min_span, 32767.0 - cx);
    neg_x = std::max(min_span, 32768.0 + cx);
    pos_y = std::max(min_span, 32767.0 - cy);
    neg_y = std::max(min_span, 32768.0 + cy);
  }

  f64 nx = std::clamp(dx >= 0.0 ? dx / pos_x : dx / neg_x, -1.0, 1.0);
  f64 ny = std::clamp(dy >= 0.0 ? dy / pos_y : dy / neg_y, -1.0, 1.0);

  if (cal.deadzone_pct > 0) {
    const f64 dz =
        static_cast<f64>(std::min(cal.deadzone_pct, kMaxDeadzonePct)) / 100.0;
    const f64 r = std::hypot(nx, ny);
    if (r <= dz) {
      return {0, 0};
    }
    const f64 scale = (r - dz) / (r * (1.0 - dz));
    nx = std::clamp(nx * scale, -1.0, 1.0);
    ny = std::clamp(ny * scale, -1.0, 1.0);
  }

  return {detail::QuantizeAxis(nx), detail::QuantizeAxis(ny)};
}

/** Applies custom trigger actuation threshold (0 = pass-through, 1..254 = binary 0/255). */
inline constexpr u8 ApplyTriggerThreshold(u8 raw, u8 threshold) {
  if (threshold == 0) {
    return raw;
  }
  const u8 clamped = threshold > kMaxTriggerThreshold ? kMaxTriggerThreshold : threshold;
  return raw >= clamped ? u8{255} : u8{0};
}

/** Applies stick calibration/deadzones and trigger actuation thresholds to a hardware PadState. */
inline PadState ApplyPadCalibration(const PadCalibration& cal, const PadState& raw) {
  if (cal.IsDefault()) {
    return raw;
  }
  PadState out = raw;
  const StickAxes left = ApplyStickCalibration(cal.left, raw.thumb_lx, raw.thumb_ly);
  const StickAxes right = ApplyStickCalibration(cal.right, raw.thumb_rx, raw.thumb_ry);
  out.thumb_lx = left.x;
  out.thumb_ly = left.y;
  out.thumb_rx = right.x;
  out.thumb_ry = right.y;
  out.left_trigger = ApplyTriggerThreshold(raw.left_trigger, cal.left_trigger_threshold);
  out.right_trigger = ApplyTriggerThreshold(raw.right_trigger, cal.right_trigger_threshold);
  return out;
}

/**
 * Captures a stick's resting center offset. Rejects inputs beyond +/-kMaxCenterOffset leaving *cal
 * unchanged. When accepted, clears has_range (resetting min/max bounds to defaults).
 */
inline bool CaptureStickCenter(i16 raw_x, i16 raw_y, StickCalibration* cal) {
  if (!cal || !detail::IsValidCenter(raw_x, raw_y)) {
    return false;
  }
  cal->center_x = raw_x;
  cal->center_y = raw_y;
  cal->has_range = false;
  cal->min_x = -32768;
  cal->max_x = 32767;
  cal->min_y = -32768;
  cal->max_y = 32767;
  return true;
}

/**
 * Finalizes a guided stick sweep. Rejects centers past +/-kMaxCenterOffset leaving *cal unchanged.
 * With a valid center, updates center_x/center_y; sets has_range=true and returns true when all
 * four half-spans are >= kMinCalibrationSpan, else clears has_range (keeping the captured center)
 * and returns false.
 */
inline bool FinalizeStickRange(i16 cx, i16 cy, i16 min_x, i16 max_x, i16 min_y, i16 max_y,
                               StickCalibration* cal) {
  if (!cal || !detail::IsValidCenter(cx, cy)) {
    return false;
  }
  cal->center_x = cx;
  cal->center_y = cy;
  if (detail::IsValidRange(cx, cy, min_x, max_x, min_y, max_y)) {
    cal->has_range = true;
    cal->min_x = min_x;
    cal->max_x = max_x;
    cal->min_y = min_y;
    cal->max_y = max_y;
    return true;
  }
  cal->has_range = false;
  cal->min_x = -32768;
  cal->max_x = 32767;
  cal->min_y = -32768;
  cal->max_y = 32767;
  return false;
}

/**
 * Parses compact comma-separated key=value text ("ldz=15,lt=40,lc=120:-85,...").
 * Unknown keys or out-of-range values are skipped while valid pairs still apply; returns true
 * only when every non-empty item is valid.
 */
inline bool ParsePadCalibration(std::string_view text, PadCalibration* out) {
  if (!out) {
    return false;
  }
  *out = PadCalibration{};
  bool all_valid = true;

  struct PendingRange {
    bool present = false;
    i32 min_x = 0, max_x = 0, min_y = 0, max_y = 0;
  };
  PendingRange left_range{};
  PendingRange right_range{};

  auto parse_pair = [](std::string_view val, i32* a, i32* b) -> bool {
    const size_t sep = val.find(':');
    if (sep == std::string_view::npos || val.find(':', sep + 1) != std::string_view::npos) {
      return false;
    }
    return detail::ParseI32Exact(val.substr(0, sep), a) &&
           detail::ParseI32Exact(val.substr(sep + 1), b);
  };

  auto parse_quad = [](std::string_view val, i32* a, i32* b, i32* c, i32* d) -> bool {
    const size_t s1 = val.find(':');
    if (s1 == std::string_view::npos) return false;
    const size_t s2 = val.find(':', s1 + 1);
    if (s2 == std::string_view::npos) return false;
    const size_t s3 = val.find(':', s2 + 1);
    if (s3 == std::string_view::npos || val.find(':', s3 + 1) != std::string_view::npos) {
      return false;
    }
    return detail::ParseI32Exact(val.substr(0, s1), a) &&
           detail::ParseI32Exact(val.substr(s1 + 1, s2 - s1 - 1), b) &&
           detail::ParseI32Exact(val.substr(s2 + 1, s3 - s2 - 1), c) &&
           detail::ParseI32Exact(val.substr(s3 + 1), d);
  };

  while (!text.empty()) {
    const size_t comma = text.find(',');
    const std::string_view item = detail::TrimCalAscii(text.substr(0, comma));
    text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
    if (item.empty()) {
      continue;
    }
    const size_t eq = item.find('=');
    if (eq == std::string_view::npos || item.find('=', eq + 1) != std::string_view::npos) {
      all_valid = false;
      continue;
    }
    std::string key;
    const std::string_view raw_key = detail::TrimCalAscii(item.substr(0, eq));
    key.reserve(raw_key.size());
    for (char ch : raw_key) {
      key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    const std::string_view val = detail::TrimCalAscii(item.substr(eq + 1));

    if (key == "ldz" || key == "rdz") {
      i32 pct = 0;
      if (!detail::ParseI32Exact(val, &pct) || pct < 0 || pct > static_cast<i32>(kMaxDeadzonePct)) {
        all_valid = false;
        continue;
      }
      (key == "ldz" ? out->left.deadzone_pct : out->right.deadzone_pct) = static_cast<u8>(pct);
    } else if (key == "lt" || key == "rt") {
      i32 thr = 0;
      if (!detail::ParseI32Exact(val, &thr) || thr < 0 ||
          thr > static_cast<i32>(kMaxTriggerThreshold)) {
        all_valid = false;
        continue;
      }
      (key == "lt" ? out->left_trigger_threshold : out->right_trigger_threshold) =
          static_cast<u8>(thr);
    } else if (key == "lc" || key == "rc") {
      i32 cx = 0, cy = 0;
      if (!parse_pair(val, &cx, &cy) || !detail::IsValidCenter(cx, cy)) {
        all_valid = false;
        continue;
      }
      StickCalibration& stick = (key == "lc") ? out->left : out->right;
      stick.center_x = static_cast<i16>(cx);
      stick.center_y = static_cast<i16>(cy);
    } else if (key == "lr" || key == "rr") {
      PendingRange r{};
      if (!parse_quad(val, &r.min_x, &r.max_x, &r.min_y, &r.max_y)) {
        all_valid = false;
        continue;
      }
      r.present = true;
      (key == "lr" ? left_range : right_range) = r;
    } else {
      all_valid = false;
    }
  }

  auto apply_range = [&all_valid](const PendingRange& r, StickCalibration& stick) {
    if (!r.present) return;
    if (detail::IsValidRange(stick.center_x, stick.center_y, r.min_x, r.max_x, r.min_y, r.max_y)) {
      stick.has_range = true;
      stick.min_x = static_cast<i16>(r.min_x);
      stick.max_x = static_cast<i16>(r.max_x);
      stick.min_y = static_cast<i16>(r.min_y);
      stick.max_y = static_cast<i16>(r.max_y);
    } else {
      all_valid = false;
    }
  };
  apply_range(left_range, out->left);
  apply_range(right_range, out->right);

  return all_valid;
}

/** Formats non-default calibration fields in canonical order; returns "" for defaults. */
inline std::string FormatPadCalibration(const PadCalibration& cal) {
  std::string out;
  auto append = [&out](const std::string& item) {
    if (!out.empty()) out += ',';
    out += item;
  };
  if (cal.left.deadzone_pct > 0) {
    append("ldz=" + std::to_string(std::min(cal.left.deadzone_pct, kMaxDeadzonePct)));
  }
  if (cal.right.deadzone_pct > 0) {
    append("rdz=" + std::to_string(std::min(cal.right.deadzone_pct, kMaxDeadzonePct)));
  }
  if (cal.left_trigger_threshold > 0) {
    append("lt=" + std::to_string(std::min(cal.left_trigger_threshold, kMaxTriggerThreshold)));
  }
  if (cal.right_trigger_threshold > 0) {
    append("rt=" + std::to_string(std::min(cal.right_trigger_threshold, kMaxTriggerThreshold)));
  }
  if (cal.left.center_x != 0 || cal.left.center_y != 0) {
    append("lc=" + std::to_string(cal.left.center_x) + ":" + std::to_string(cal.left.center_y));
  }
  if (cal.right.center_x != 0 || cal.right.center_y != 0) {
    append("rc=" + std::to_string(cal.right.center_x) + ":" + std::to_string(cal.right.center_y));
  }
  if (cal.left.has_range) {
    append("lr=" + std::to_string(cal.left.min_x) + ":" + std::to_string(cal.left.max_x) + ":" +
           std::to_string(cal.left.min_y) + ":" + std::to_string(cal.left.max_y));
  }
  if (cal.right.has_range) {
    append("rr=" + std::to_string(cal.right.min_x) + ":" + std::to_string(cal.right.max_x) + ":" +
           std::to_string(cal.right.min_y) + ":" + std::to_string(cal.right.max_y));
  }
  return out;
}

}  // namespace rex::hid
