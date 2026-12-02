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

#include <rex/module.h>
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

// rexkernel: notifications (src/kernel/object/notify_listener_object.cpp)

extern "C" {

/**
 * Starts or ends the notification lockstep. While on, a notification becomes visible to the title
 * at the first rex_notify_frame after it was queued. Notifications queued before the start are
 * visible, and a host controller that connects or leaves posts none.
 *
 * @param on 1 to start, 0 to end and show every queued notification.
 */
REX_KERNEL_API void rex_notify_lockstep(int on);

/** Marks a frame boundary. Every notification queued so far becomes visible. */
REX_KERNEL_API void rex_notify_frame();

/** Returns how many notifications the title dequeued in the lockstep since the program started. */
REX_KERNEL_API rex::u32 rex_notify_delivered();

}  // extern "C"

// rexfilesystem: file times (src/filesystem/node.cpp). A title does not link rexfilesystem, so this
// is an interface of its module, found with REX_INTERFACE(rex::netplay::IFileTimes).

namespace rex::netplay {

/** Sets the times that every file and directory reports to the title. */
REX_DECLARE_INTERFACE(IFileTimes, 1)
  /**
   * Makes every file and directory report one time as its create, access and write time. The host
   * times differ between two installs of the same game folder. It is read at every query, and the
   * nodes keep their own times.
   *
   * @param filetime The FILETIME to report, 0 for the own times.
   */
  virtual void SetFixedTimestamp(u64 filetime) = 0;

  /** Returns the time every node reports, 0 when each reports its own. */
  virtual u64 GetFixedTimestamp() const = 0;
};

}  // namespace rex::netplay
