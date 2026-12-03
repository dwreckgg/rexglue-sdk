/**
 * @file        rex/thread/pause_safe_region.h
 * @brief       POSIX thread pausing: pause-safe regions and test seams for Suspend/Resume
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

#include <rex/platform.h>

static_assert(!REX_PLATFORM_WIN32,
              "rex/thread/pause_safe_region.h is POSIX-only; no Windows translation unit "
              "includes it");

namespace rex::thread {

// While a thread is inside a pause-safe region, a pause (a Suspend from another
// thread, or a self-Suspend) is not taken where it lands: it is recorded and
// taken when the thread leaves its outermost region. The thread layer takes
// every one of its internal locks inside a region, so a paused thread never
// holds one. Regions nest; entering and leaving one makes no system call.
// A region must never enclose guest code or a user callback. Nor may it enclose
// a Wait or WaitMultiple on a thread-layer object: while a pause is pending,
// their restart (spec P2) would retry without end. XThread::SelfSuspend's
// condition-variable wait is not such a Wait.
class PauseSafeRegion {
 public:
  PauseSafeRegion() noexcept;
  // Leaving the outermost region takes the pauses recorded inside it, so it may
  // wait. noexcept(false): an async cancel (Terminate from another thread) that
  // arrives during that wait unwinds out of it instead of ending the process.
  ~PauseSafeRegion() noexcept(false);
  PauseSafeRegion(const PauseSafeRegion&) = delete;
  PauseSafeRegion& operator=(const PauseSafeRegion&) = delete;

  // True when a pause was recorded on this thread and not taken yet.
  static bool PausePending() noexcept;
  // How many regions this thread is inside.
  static uint32_t Depth() noexcept;
};

}  // namespace rex::thread

namespace rex::thread::test_seam {

// For tests only. While set, a Suspend of another thread treats its suspend
// signal as failed (ESRCH) instead of calling pthread_kill.
void SetSuspendSignalFails(bool fails) noexcept;

// The real-time signal number a Suspend of another thread sends.
int SuspendSignal() noexcept;

// For tests only. A thread whose start routine has returned calls hook inside
// its kFinished hold (state_mutex_ held, inside that hold's region), before it
// sets the handle's signalled state. nullptr turns it off.
void SetExitHoldHook(void (*hook)()) noexcept;

}  // namespace rex::thread::test_seam
