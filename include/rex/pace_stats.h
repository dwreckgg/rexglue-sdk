/**
 * @file        pace_stats.h
 * @brief       Frame pacing, latency trace marks, and GPU timing telemetry types
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace rex::pace_stats {

enum Channel : int { kVblank = 0, kSwap = 1, kPresent = 2, kGuestSwap = 3, kChannelCount = 4 };

/**
 * The GPU command processor thread's view of one swap packet (PM4_XE_SWAP), carried with the
 * guest output it refreshes to the host present that paints it. Times are host tick (QPC) counts.
 * A "wait" is a WAIT_REG_MEM whose condition did not hold at its first check.
 */
struct LagGpuSwap {
  int64_t qpc_swap = 0;             // Swap packet handler entry (IssueSwap follows at once).
  int64_t qpc_wait_enter = 0;       // Last wait since previous swap packet: first unmet check.
  int64_t qpc_wait_wake = 0;        // ... and the check at which its condition held.
  int64_t qpc_vblank = 0;           // Last guest vblank (MarkVblank) before that wake.
  int64_t wait_ticks = 0;           // Sum of all waits since previous swap packet (QPC ticks).
  uint32_t waits = 0;               // Number of waits since previous swap packet.
  uint32_t wait_poll = 0;           // Last wait's poll address (low 2 bits: endianness for mem).
  uint32_t wait_ref = 0;            // Last wait's reference value.
  uint32_t wait_info = 0;           // Last wait's wait_info (bit 4: mem poll; bits 0-2: cmp).
  uint32_t after_wait_packets = 0;  // Packets executed after wake up to and including swap packet.
  uint32_t after_wait_sig = 0;      // First 4 of them packed into bytes (opcode, 0x80=t0, 0x81=t1).
  uint32_t flags = 0;               // kLagGpuSwapEarly.
  uint32_t reserved = 0;
};
static_assert(sizeof(LagGpuSwap) == 72);

/** LagGpuSwap::flags bit 0: swap presented early at the vblank wait before its swap packet. */
inline constexpr uint32_t kLagGpuSwapEarly = 1;

/** Host present timing record paired with the guest swap it painted. */
struct LagPresentMark {
  int64_t qpc_before = 0;   // Just before host Present.
  int64_t qpc_after = 0;    // Just after host Present returned.
  uint32_t swap_index = 0;  // VdSwap ordinal of the guest output painted (0: none).
  uint32_t flags = 0;       // bit 0: tearing allowed; bit 1: exclusive FS; bit 2: sync_interval=1.
  int32_t present_hr = 0;   // HRESULT / status returned by Present.
  uint32_t reserved = 0;
  LagGpuSwap gpu;           // GPU thread marks for that guest output's swap packet.
};
static_assert(sizeof(LagPresentMark) == 104);

/** Per-thread record of the last guest VdSwap ordinal and QPC timestamp. */
struct LagThreadSwap {
  uint32_t index = 0;
  int64_t qpc = 0;
};

/**
 * Snapshot of GPU timing, command submission, upload, and swap/present telemetry.
 * Populated by the active Xenos driver and exposed through IXenosTitleControl::GetGpuTimingStats.
 */
struct GpuTimingStats {
  double gpu_frame_ms = 0.0;        // Total GPU busy time per frame across all zones (ms).
  double gpu_setup_ms = 0.0;        // Setup / misc zone (ms/frame).
  double gpu_draw_ms = 0.0;         // Draw calls zone (ms/frame).
  double gpu_rt_ms = 0.0;           // Render target transfers and clears zone (ms/frame).
  double gpu_tex_ms = 0.0;          // Texture loads zone (ms/frame).
  double gpu_upload_ms = 0.0;       // Shared memory uploads zone (ms/frame).
  double gpu_resolve_ms = 0.0;      // EDRAM resolves zone (ms/frame).
  double gpu_swap_ms = 0.0;         // Swap / post-process zone (ms/frame).
  double gpu_idle_ms = 0.0;         // Inter-submission GPU idle time (ms/frame).
  double gpu_thread_cpu_ms = 0.0;   // Graphics command processor thread CPU time per frame (ms).
  double window_seconds = 0.0;      // Wall duration of the last harvested window (s).
  uint64_t window_frames = 0;       // Guest swaps in the last harvested window.
  uint64_t command_submissions = 0; // Total host command list submissions since launch.
  uint64_t window_submissions = 0;  // Submissions in the last harvested window.
  uint64_t guest_swap_count = 0;    // Total guest swaps (PM4_XE_SWAP) since launch.
  uint64_t host_present_count = 0;  // Total host presents completed since launch.
  uint64_t upload_calls = 0;        // Total shared memory UploadRanges calls since launch.
  uint64_t upload_bytes = 0;        // Total bytes uploaded to shared memory since launch.
  uint64_t prefetch_pages = 0;      // Total pages prefetched since launch.
  bool gpu_timestamps_valid = false;
};

inline bool Enabled() {
  static const bool enabled = [] {
#if defined(_WIN32)
    char* v = nullptr;
    size_t len = 0;
    const bool ok = (_dupenv_s(&v, &len, "REX_PACE_STATS") == 0) && v && v[0] && v[0] != '0';
    std::free(v);
    return ok;
#else
    const char* v = std::getenv("REX_PACE_STATS");
    return v && v[0] && v[0] != '0';
#endif
  }();
  return enabled;
}

inline int64_t NowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace rex::pace_stats
