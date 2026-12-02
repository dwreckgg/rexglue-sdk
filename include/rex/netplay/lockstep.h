/**
 * @file        netplay/lockstep.h
 * @brief       Switches that keep host timing away from the guest in a lockstep session
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     Every switch is off by default, and off the SDK behaves as without it.
 */

#pragma once

#include <rex/platform.h>
#include <rex/types.h>

// rexbase: guest time (src/base/clock.cpp)

extern "C" {

/**
 * Answers a guest time read.
 *
 * @param kind 0 for the time base in guest ticks, 1 for the system time as a FILETIME.
 * @param value Receives the time.
 * @return True with a value, or false to read the host clock (a host thread, outside a session).
 */
using RexGuestTimeOverride = bool (*)(int kind, rex::u64* value);

/**
 * Sets the function that rex::Clock asks first on every guest time read, on the reading thread.
 * Guest mftb, KeQueryInterruptTime and the uptime in milliseconds read kind 0. KeQuerySystemTime
 * and the absolute due times of waits, delays and timers read kind 1.
 *
 * @param fn The function, or null for the host clock.
 */
REX_API void rex_set_guest_time_override(RexGuestTimeOverride fn);

}  // extern "C"

// rexkernel: overlapped completions (src/kernel/dispatcher.cpp)

extern "C" {

/**
 * Switches deferred overlapped completions inline. While on, a deferred completion runs on the
 * calling thread before the call returns, with no delay, and the XAM dialogs do not sleep before
 * they report that they closed.
 *
 * @param on 1 for inline, 0 for the dispatch thread and its delay.
 */
REX_KERNEL_API void rex_overlapped_inline(int on);

}  // extern "C"
