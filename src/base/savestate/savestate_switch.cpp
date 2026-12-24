/**
 * rex::savestate T15s (plan R-19, M3 as replaced by the T15s brief P4; ledger R201): detail::DisableCore, the part of
 * Disable a host test can run. The glue's Disable (savestate_glue.cpp) calls it, then clears its memory pointer.
 *
 * This file includes no kernel or graphics header, so a host test can compile it (tests/host/
 * run_savestate_observe_test.bat). The steps and the race they accept are stated at DisableCore in savestate.h.
 */

#include <rex/savestate.h>

#include <atomic>
#include <cstring>

namespace rex::savestate::detail {

namespace {

constexpr size_t kMapSize = size_t(1) << 20;
constexpr uint32_t kLockLimitMs = 1000;

constinit std::atomic<bool> g_disabled{false};
constinit std::atomic<bool> g_gpu_discard{false};

}  // namespace

bool DisableCore(void (*error_line)(const char* text)) {
  if (g_disabled.exchange(true, std::memory_order_acq_rel)) {
    return false;  // a second call does nothing
  }
  uint8_t* const map = Map();
  const bool locked = LogLockForDisable(kLockLimitMs);
  if (!locked && error_line) {
    error_line(
        "savestate Disable: the page log's lock was not free within 1 s (a holder suspended or killed inside the "
        "miss?); turning the core off without it");
  }
  // Under the lock (or, without it, by atomic stores): the log OFF, the map zeroed, the switch off. A miss that read
  // an armed byte before the zeroing and takes the lock after it finds the log off, or its key byte quiet, and copies
  // nothing.
  LogMarkOff();
  if (map) {
    if (locked) {
      std::memset(map, 0, kMapSize);  // no miss holds the lock, so none is between its claim and its release
    } else {
      for (size_t i = 0; i < kMapSize; i++) {
        std::atomic_ref<uint8_t>(map[i]).store(0, std::memory_order_relaxed);
      }
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }
  }
  std::atomic_ref<uint8_t>(g_armed_any).store(0, std::memory_order_seq_cst);
  std::atomic_ref<uint8_t>(g_on).store(0, std::memory_order_seq_cst);
  if (locked) {
    LogUnlockForDisable();
  }
  // A held cut released (CutEnd steps the generation and wakes every gated leave, whoever holds it): a gated kind 1 or
  // 2 thread leaves its wait, loops, and finds no cut. Then the observers off. T15s fix 1 (K3, ledger R204): the g_on
  // store above (seq_cst) and CutEnd's generation load (seq_cst) are this side of a Dekker pair with CutBegin (its
  // step, fence and second switch load): a cut begun just before this call is either seen and released here or ended
  // by CutBegin itself.
  CutEnd();
  SetMemObserver(nullptr);
  SetThreadObserver(nullptr);
  return true;
}

void SetGpuDiscardActive(bool active) {
  g_gpu_discard.store(active, std::memory_order_release);
}

}  // namespace rex::savestate::detail

namespace rex::savestate {

bool IsGpuDiscardActive() {
  return detail::g_gpu_discard.load(std::memory_order_acquire);
}

}  // namespace rex::savestate
