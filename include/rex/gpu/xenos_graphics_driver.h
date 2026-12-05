/**
 * @file        gpu/xenos_graphics_driver.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string_view>

#include <rex/gpu/graphics_driver.h>
#include <rex/gpu/xenos_title_control.h>
#include <rex/pace_stats.h>
#include <rex/savestate.h>
#include <rex/types.h>

namespace rex::gpu {

/**
 * A Xenos GPU. It adds what the guest kernel needs beyond presenting. GraphicsSystem routes the
 * kernel's calls here only when the title requires the Xenos family.
 */
class IXenosGraphicsDriver : public IGraphicsDriver {
 public:
  IXenosGraphicsDriver* AsXenos() final { return this; }

  /**
   * Starts reading commands from the guest ring buffer. Guest thread.
   *
   * @param size_log2 Log2 of its size in quadwords.
   */
  virtual void InitializeRingBuffer(u32 address, u32 size_log2) = 0;

  /**
   * Writes the ring's read pointer to guest memory as commands complete. Guest thread.
   *
   * @param address Guest physical address to write it to.
   * @param block_size_log2 Log2 of the quadwords between writes.
   */
  virtual void EnableReadPointerWriteBack(u32 address, u32 block_size_log2) = 0;

  /** Reads a GPU register for the guest. Any guest thread. */
  virtual u32 ReadRegister(u32 index) = 0;

  /** Writes a GPU register for the guest. Any guest thread. */
  virtual void WriteRegister(u32 index, u32 value) = 0;

  using GuestSwapReadFn = bool (*)(void* ctx, u32 address, u32 size, u8* dest);
  using GuestSwapWritePacketFn = void (*)(void* ctx, u32 swap_ordinal);
  virtual void OnGuestSwap([[maybe_unused]] GuestSwapReadFn read_fn,
                           [[maybe_unused]] void* read_ctx,
                           GuestSwapWritePacketFn write_packet, void* write_ctx) {
    if (write_packet) {
      write_packet(write_ctx, 0);
    }
  }

  // Title-facing control and telemetry hooks (forwarded by GraphicsSystem::IXenosTitleControl).
  virtual u64 GetSwapCount() const { return 0; }
  virtual u32 GetGuestWriteProgress() const { return 0; }
  virtual bool WaitForGuestWriteProgress([[maybe_unused]] u32 seen,
                                         [[maybe_unused]] u32 timeout_us) {
    return false;
  }
  virtual void SetSwapPostEffect([[maybe_unused]] std::string_view effect) {}
  virtual void SetReadbackResolve([[maybe_unused]] std::string_view mode) {}
  virtual void SetLagMarksEnabled([[maybe_unused]] bool on) {}
  virtual u32 DrainLagMarks([[maybe_unused]] pace_stats::LagPresentMark* out,
                            [[maybe_unused]] u32 max_count) {
    return 0;
  }
  virtual u64 GetLagMarksDropped() const { return 0; }
  virtual u32 GetLastGuestSwap(i64* qpc_out) const {
    if (qpc_out) {
      *qpc_out = 0;
    }
    return 0;
  }
  virtual bool GetGpuTimingStats([[maybe_unused]] pace_stats::GpuTimingStats* out) const {
    return false;
  }
  virtual bool CaptureGuestOutput([[maybe_unused]] CapturedFrame& out) { return false; }

  // Rollback savestate GPU drain / discard controls (default no-op for non-Xenos drivers).
  virtual savestate::GpuDrain DrainGpu([[maybe_unused]] u32 timeout_ms) {
    return savestate::GpuDrain::kNoGpu;
  }
  virtual void BeginGpuDiscard() {}
  virtual void EndGpuDiscard() {}
  virtual void ResetGpuDiscard() {}
  virtual savestate::GpuDiscardStats GetGpuDiscardStats() const { return {}; }
};

}  // namespace rex::gpu
