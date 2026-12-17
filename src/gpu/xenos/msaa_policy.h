/**
 * Pure register-bit policy for gpu.xenos.force_1x_msaa (used by CommandProcessor around
 * IssueDraw / IssueCopy). Draws and resolves guest 2x MSAA render targets as 1x so lower-end
 * GPUs (especially integrated GPUs where 2x MSAA is emulated as 4x) cut pixel/bandwidth load.
 *
 * A 1x surface uses half the EDRAM rows of the same 2x surface at the same base and pitch,
 * so every target stays inside the EDRAM space the guest laid out for 2x.
 */
#pragma once

#include <cstdint>

namespace rex::gpu::msaa_policy {

// RB_SURFACE_INFO::msaa_samples, bits 16..17: 0 = k1X, 1 = k2X, 2 = k4X.
inline constexpr uint32_t kMsaaShift = 16;
inline constexpr uint32_t kMsaaMask = 3u << kMsaaShift;

// RB_COPY_CONTROL::copy_sample_select, bits 4..6: 0 = k0.
inline constexpr uint32_t kSampleSelectShift = 4;
inline constexpr uint32_t kSampleSelectMask = 7u << kSampleSelectShift;

// True iff rb_surface_info selects 2x MSAA.
constexpr bool Is2xMsaa(uint32_t rb_surface_info) noexcept {
  return (rb_surface_info & kMsaaMask) == (1u << kMsaaShift);
}

// A 2x surface becomes 1x with all other 30 bits preserved; 1x, 4x, and reserved 3 pass through.
constexpr uint32_t SurfaceInfo1x(uint32_t rb_surface_info) noexcept {
  if (Is2xMsaa(rb_surface_info)) {
    return rb_surface_info & ~kMsaaMask;
  }
  return rb_surface_info;
}

// When a 2x surface is downgraded to 1x, resolve sample 0 (clearing copy_sample_select removes
// SanitizeCopySampleSelect's "Incorrect resolve sample selected" warning without touching other
// copy control bits). Native 1x, 4x, and reserved 3 surfaces pass through untouched.
constexpr uint32_t CopyControlFor(uint32_t orig_rb_surface_info,
                                  uint32_t rb_copy_control) noexcept {
  if (Is2xMsaa(orig_rb_surface_info)) {
    return rb_copy_control & ~kSampleSelectMask;
  }
  return rb_copy_control;
}

}  // namespace rex::gpu::msaa_policy
