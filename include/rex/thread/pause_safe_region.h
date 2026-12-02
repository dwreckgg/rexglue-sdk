/**
 * @file        rex/thread/pause_safe_region.h
 * @brief       POSIX thread pausing: test seams for Suspend/Resume
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <rex/platform.h>

static_assert(!REX_PLATFORM_WIN32,
              "rex/thread/pause_safe_region.h is POSIX-only; no Windows translation unit "
              "includes it");

namespace rex::thread::test_seam {

// For tests only. While set, a Suspend of another thread treats its suspend
// signal as failed (ESRCH) instead of calling pthread_kill.
void SetSuspendSignalFails(bool fails) noexcept;

// The real-time signal number a Suspend of another thread sends.
int SuspendSignal() noexcept;

// For tests only. Declared here; its body comes with the exit-hold seam.
void SetExitHoldHook(void (*hook)()) noexcept;

}  // namespace rex::thread::test_seam
