/**
 * Pure policy helpers for native graphics driver selection, null-register fallback, and
 * main-thread presentation routing in GraphicsSystem, GraphicsModule, and App.
 */
#pragma once

#include <cstdint>

#include <rex/driver.h>

namespace rex::gpu::native_policy {

// Returns true iff a selected graphics driver satisfies the title's GraphicsFamily requirement.
constexpr bool AcceptsGraphicsDriver(rex::GraphicsFamily required, bool is_xenos) noexcept {
  switch (required) {
    case rex::GraphicsFamily::kXenos:
      return is_xenos;
    case rex::GraphicsFamily::kAny:
      return true;
    case rex::GraphicsFamily::kNone:
      return false;
  }
  return false;
}

// Covers both driver == nullptr and native drivers with xenos == nullptr so guest MMIO reads,
// writes, and read-pointer writeback stay functional whenever no Xenos driver is attached.
constexpr bool UsesNullRegisterFallback(bool has_xenos) noexcept {
  return !has_xenos;
}

// Caps UI event wait latency when the main thread also drives TickMainThreadPresent() without
// truncating 1 ms waits to 0 ms in SDL's MsgWaitForMultipleObjects loop; native drivers push a
// registered SDL user event whenever a guest frame or capture needs immediate wake-up.
constexpr uint32_t RunFrameWaitTimeoutMs(bool main_thread_present,
                                         uint32_t default_wait_ms) noexcept {
  return main_thread_present && default_wait_ms > 16u ? 16u : default_wait_ms;
}

// Only spawn the dedicated present thread when a driver exists and does not require main-thread
// presentation.
constexpr bool ShouldSpawnPresentThread(bool has_driver,
                                        bool requires_main_thread_present) noexcept {
  return has_driver && !requires_main_thread_present;
}

// Returns the App::OnRun() post-frame sleep in milliseconds:
// - 1 ms for Xenos / non-main-thread drivers (preserves original behavior)
// - 0 ms for main-thread present drivers: RunFrameWaitTimeoutMs caps SDL_WaitEventTimeout at 16 ms
//   so idle/minimized loops already sleep in the OS event wait without busy-spinning, while
//   sleeping 5 ms on a skipped wake (e.g. a mouse/keyboard event arriving between 60 Hz guest
//   frames) would sleep past WakeUiLoop() and add 5-15 ms of presentation latency/jitter.
constexpr uint32_t OnRunSleepMs(bool main_thread_present, bool presented) noexcept {
  (void)presented;
  return main_thread_present ? 0u : 1u;
}

}  // namespace rex::gpu::native_policy
