/**
 * @file        gpu/xenos_title_control.h
 * @brief       Title-facing control and telemetry interface for the active Xenos GPU driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

#include <rex/module.h>
#include <rex/pace_stats.h>
#include <rex/types.h>

namespace rex::gpu {

/** Captured guest output frame, R8G8B8X8 pixels (4 bytes per pixel). */
struct CapturedFrame {
  u32 width = 0;
  u32 height = 0;
  size_t stride = 0;
  std::vector<u8> data;
};

/**
 * Title-facing Xenos control and telemetry interface served by GraphicsModule and forwarded to
 * the active Xenos graphics driver.
 */
REX_DECLARE_INTERFACE(IXenosTitleControl, 1)
  /** Number of guest swaps processed by the command processor. Any thread. */
  virtual u64 SwapCount() const = 0;

  /**
   * Monotonic counter bumped after every GPU-side write to guest memory (read pointer write-back,
   * scratch writes, REG_TO_MEM, MEM_WRITE, COND_WRITE, EVENT_WRITE_*, occlusion results, and
   * graphics interrupt dispatch). Any thread.
   */
  virtual u32 GuestWriteProgress() const = 0;

  /**
   * Blocks until GuestWriteProgress() differs from seen or timeout_us microseconds pass.
   *
   * @return True if progress advanced, false on timeout or when no command processor is active.
   */
  virtual bool WaitForGuestWriteProgress(u32 seen, u32 timeout_us) = 0;

  /**
   * Live-switches the swap post-processing effect ("none", "fxaa", "fxaa_extreme"). Applied on
   * the command processor thread at the next swap. Any thread.
   */
  virtual void SetSwapPostEffect(std::string_view effect) = 0;

  /**
   * Live-switches the resolve readback mode ("none", "fast", "some", "full") on the command
   * processor thread without mutating settings cross-thread. Any thread.
   */
  virtual void SetReadbackResolve(std::string_view mode) = 0;

  /** Enables or disables host present lag-trace mark recording. Any thread. */
  virtual void SetLagMarksEnabled(bool on) = 0;

  /**
   * Drains up to max_count recorded present marks into out, oldest first.
   *
   * @return Number of marks written to out.
   */
  virtual u32 DrainLagMarks(pace_stats::LagPresentMark* out, u32 max_count) = 0;

  /** Total present marks dropped due to a full ring buffer since launch. Any thread. */
  virtual u64 LagMarksDropped() const = 0;

  /**
   * Returns the last guest swap ordinal recorded on the calling thread (0 if none), writing its
   * QPC timestamp to qpc_out when non-null.
   */
  virtual u32 LastGuestSwap(i64* qpc_out) const = 0;

  /**
   * Writes the latest GPU timing and counter snapshot to out.
   *
   * @return True when populated from an active Xenos driver, false otherwise.
   */
  virtual bool GetGpuTimingStats(pace_stats::GpuTimingStats* out) const = 0;

  /**
   * Captures the latest guest output image (after render scale and FXAA, before window scaling
   * and overlays) as R8G8B8X8 pixels. Any thread.
   */
  virtual bool CaptureGuestOutput(CapturedFrame& out) = 0;
};

}  // namespace rex::gpu
