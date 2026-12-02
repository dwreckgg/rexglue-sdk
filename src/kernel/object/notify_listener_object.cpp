/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/kernel/object/notification_broadcaster.h>
#include <rex/kernel/object/notify_listener_object.h>

#include <atomic>
#include <cstddef>

#include <rex/assert.h>
#include <rex/logging/log_category.h>
#include <rex/netplay/lockstep.h>
#include <rex/platform/sync.h>

#include "kernel/notification_broadcaster.h"

namespace rex::kernel {

namespace {

std::atomic<bool> g_notify_lockstep{false};
/** The number of the next notification. */
std::atomic<u64> g_notify_sequence{0};
/** In the lockstep, notifications numbered below this are visible. */
std::atomic<u64> g_notify_visible{0};
std::atomic<u32> g_notify_delivered{0};

}  // namespace

bool IsNotifyLockstep() {
  return g_notify_lockstep.load(std::memory_order_acquire);
}

NotifyListenerObject::NotifyListenerObject(u64 mask_in, u32 max_version_in)
    : mask(mask_in), max_version(max_version_in) {
  wait_handle = rex::platform::Event::CreateManualResetEvent(false);
  REX_ASSERT(wait_handle != nullptr);
}

void NotifyListenerObject::Enqueue(XNotificationID id, u32 data) {
  auto key = XNotificationKey(id);
  if ((mask & static_cast<u64>(1ULL << key.mask_index)) == 0) {
    return;
  }
  if (key.version > max_version) {
    return;
  }
  std::lock_guard<std::mutex> lock(notifications_lock);
  notifications.push_back(std::pair<XNotificationID, u32>(id, data));
  sequences.push_back(g_notify_sequence.fetch_add(1, std::memory_order_acq_rel));
  wait_handle->Set();
}

bool NotifyListenerObject::Dequeue(XNotificationID* out_id, u32* out_data) {
  std::lock_guard<std::mutex> lock(notifications_lock);
  const bool lockstep = IsNotifyLockstep();
  if (notifications.empty()) {
    if (lockstep) {
      wait_handle->Reset();
    }
    return false;
  }
  if (lockstep && sequences.front() >= g_notify_visible.load(std::memory_order_acquire)) {
    return false;
  }
  *out_id = notifications.front().first;
  *out_data = notifications.front().second;
  notifications.erase(notifications.begin());
  sequences.erase(sequences.begin());
  if (lockstep) {
    g_notify_delivered.fetch_add(1, std::memory_order_relaxed);
  }
  if (notifications.empty()) {
    wait_handle->Reset();
  }
  return true;
}

bool NotifyListenerObject::DequeueByID(XNotificationID id, u32* out_data) {
  std::lock_guard<std::mutex> lock(notifications_lock);
  const bool lockstep = IsNotifyLockstep();
  const u64 visible = g_notify_visible.load(std::memory_order_acquire);
  for (size_t i = 0; i < notifications.size(); ++i) {
    if (lockstep && sequences[i] >= visible) {
      break;
    }
    if (notifications[i].first != id) {
      continue;
    }
    *out_data = notifications[i].second;
    notifications.erase(notifications.begin() + static_cast<std::ptrdiff_t>(i));
    sequences.erase(sequences.begin() + static_cast<std::ptrdiff_t>(i));
    if (lockstep) {
      g_notify_delivered.fetch_add(1, std::memory_order_relaxed);
    }
    if (notifications.empty()) {
      wait_handle->Reset();
    }
    return true;
  }
  return false;
}

}  // namespace rex::kernel

extern "C" void rex_notify_lockstep(int on) {
  rex::kernel::g_notify_visible.store(rex::kernel::g_notify_sequence.load());
  rex::kernel::g_notify_lockstep.store(on != 0, std::memory_order_release);
}

extern "C" void rex_notify_frame() {
  rex::kernel::g_notify_visible.store(rex::kernel::g_notify_sequence.load(),
                                      std::memory_order_release);
}

extern "C" rex::u32 rex_notify_delivered() {
  return rex::kernel::g_notify_delivered.load(std::memory_order_relaxed);
}
