/**
 * The command processor's drain (T15s, ledger R201; brief t15s-brief.md P2): the pure part, header only, so the host
 * test (tests/host/cp_drain_host_test.cpp) compiles it with a fake worker loop. CommandProcessor (command_processor.h,
 * .cpp) uses the queue helpers for its queued functions; the glue's DrainGpu (savestate_glue.cpp) uses DrainFence and
 * DrainStep.
 *
 * The batch rule. The worker runs its queued functions in batches: at the top of each pass it moves the whole queue
 * into a local under the queue's mutex and runs that batch; a function queued while the batch runs waits for the next
 * pass, which comes after the ring has been consumed. So a step that queues itself again (DrainStep) runs once a pass
 * and never re-runs in the pass that queued it. The count of queued functions is an atomic written only under the
 * mutex; every emptiness test reads it (no lock).
 */

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <utility>

namespace rex::gpu::cp_drain {

// The write index before the guest set one (CommandProcessor's worker treats it as an empty ring).
constexpr uint32_t kWritePtrUnset = 0xBAADF00Du;

// Pushes a function under the mutex and stores the new count there.
template <class Queue>
void PushPending(std::mutex& mutex, Queue& queue, std::atomic<size_t>& count, typename Queue::value_type fn) {
  std::lock_guard<std::mutex> lock(mutex);
  queue.push(std::move(fn));
  count.store(queue.size(), std::memory_order_release);
}

// Whether no function is queued: one load of the count (no lock).
inline bool PendingEmpty(const std::atomic<size_t>& count) {
  return count.load(std::memory_order_acquire) == 0;
}

// The top of a pass: when the count is not 0, moves the whole queue out under the mutex and runs that batch on the
// calling thread, in order. A function the batch queues lands in the emptied queue and runs in the next call.
template <class Queue>
void RunPendingBatch(std::mutex& mutex, Queue& queue, std::atomic<size_t>& count) {
  if (PendingEmpty(count)) {
    return;
  }
  Queue batch;
  {
    std::lock_guard<std::mutex> lock(mutex);
    batch.swap(queue);
    count.store(0, std::memory_order_release);
  }
  while (!batch.empty()) {
    auto fn = std::move(batch.front());
    batch.pop();
    fn();
  }
}

// The drain's fence: held by std::shared_ptr by the caller and by every queued step, so it outlives a caller that
// timed out and left (rex::thread::Fence has no timed wait and lives on the caller's stack).
struct DrainFence {
  std::mutex mutex;
  std::condition_variable cv;
  bool done = false;

  void Signal() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      done = true;
    }
    cv.notify_all();
  }
  // True once signalled; false when `limit` passed first (a condition-variable time-out: at the timer resolution).
  bool WaitFor(std::chrono::milliseconds limit) {
    std::unique_lock<std::mutex> lock(mutex);
    return cv.wait_for(lock, limit, [this] { return done; });
  }
};

// One step of the drain, run on the worker's thread at the top of a pass (a queued function). Loop gives
// read_ptr_index() (the worker's read index, its own thread's), write_ptr_index() (a live load of the atomic write
// index), QueueForNextPass(fn) and AwaitHostQueueIdle(). While the ring is not empty NOW (read against a fresh load of
// the write index, never a snapshot: the read index jumps to whatever write index was current when the worker
// consumed, so a snapshot can be stepped over by a later submission), the step queues a copy of itself for the next
// pass and returns, so the worker consumes the ring in between (waiting here would block the only thread that
// consumes it). Once empty, it waits for the host GPU queue (the back end's await) and signals the fence.
template <class Loop>
void DrainStep(Loop& loop, std::shared_ptr<DrainFence> fence) {
  const uint32_t write = loop.write_ptr_index();
  if (write != kWritePtrUnset && loop.read_ptr_index() != write) {
    loop.QueueForNextPass([&loop, fence]() { DrainStep(loop, fence); });
    return;
  }
  loop.AwaitHostQueueIdle();
  fence->Signal();
}

// Whether a pre-swap vblank WAIT_REG_MEM should be released immediately: only while savestate is enabled, and either
// the current swap is being discarded (rollback re-sim) or a DrainGpu call is actively waiting for the worker.
inline bool ShouldReleasePreSwapWait(bool savestate_enabled, bool discarding, uint32_t drain_active_count) {
  return savestate_enabled && (discarding || drain_active_count != 0);
}

// RAII scope that increments an active-drain counter and invokes a wake callback on construction, then decrements the
// counter on destruction (guarantees cleanup even on timeout or early return).
class DrainWaitScope {
 public:
  template <class WakeFn>
  DrainWaitScope(std::atomic<uint32_t>& counter, WakeFn&& wake) : counter_(counter) {
    counter_.fetch_add(1, std::memory_order_seq_cst);
    wake();
  }
  ~DrainWaitScope() { counter_.fetch_sub(1, std::memory_order_seq_cst); }
  DrainWaitScope(const DrainWaitScope&) = delete;
  DrainWaitScope& operator=(const DrainWaitScope&) = delete;

 private:
  std::atomic<uint32_t>& counter_;
};

// Guards against a deadlock when cp_discard or DrainGpu bypasses a pre-swap vblank WAIT_REG_MEM
// by writing the release value (0) directly to the scratch word without disarming the title's
// D3D vblank countdown. If the stale vblank ISR later fires between the next frame's
// WriteRegister(SCRATCH_REGx, 1) and its immediately following writeback-fence WAIT_REG_MEM(==1),
// the ISR overwrites the scratch word back to 0 and WAIT_REG_MEM would otherwise wait forever.
// Command processor worker thread only (no locks or atomics).
class PreSwapScratchGuard {
 public:
  void OnPreSwapWaitBypassed(uint32_t phys_addr, uint32_t released_val) {
    bypassed_active_ = true;
    bypassed_phys_addr_ = phys_addr;
    bypassed_released_val_ = released_val;
  }

  void OnPreSwapWaitCompletedNormally(uint32_t phys_addr) {
    if (bypassed_active_ && phys_addr == bypassed_phys_addr_) {
      bypassed_active_ = false;
    }
  }

  void OnScratchWrite(uint32_t phys_addr, uint32_t host_val) {
    last_scratch_valid_ = true;
    last_scratch_phys_addr_ = phys_addr;
    last_scratch_host_val_ = host_val;
  }

  void ClearLastScratchWrite() { last_scratch_valid_ = false; }

  bool TryRecoverClobberedScratchFence(uint32_t phys_addr, uint32_t wait_function, uint32_t mask,
                                       uint32_t ref, uint32_t observed_val,
                                       uint32_t decoded_written_val,
                                       uint32_t* out_restore_host_val) {
    if (!bypassed_active_ || !last_scratch_valid_) {
      return false;
    }
    if (phys_addr != bypassed_phys_addr_ || phys_addr != last_scratch_phys_addr_) {
      return false;
    }
    if (wait_function != 0x3u) {
      return false;
    }
    if ((decoded_written_val & mask) != ref) {
      return false;
    }
    if ((observed_val & mask) != (bypassed_released_val_ & mask)) {
      return false;
    }
    if (out_restore_host_val != nullptr) {
      *out_restore_host_val = last_scratch_host_val_;
    }
    bypassed_active_ = false;
    last_scratch_valid_ = false;
    ++recovered_count_;
    return true;
  }

  void Reset() {
    bypassed_active_ = false;
    bypassed_phys_addr_ = 0;
    bypassed_released_val_ = 0;
    last_scratch_valid_ = false;
    last_scratch_phys_addr_ = 0;
    last_scratch_host_val_ = 0;
  }

  bool bypassed_active() const { return bypassed_active_; }
  uint32_t last_scratch_host_val_for_decode() const { return last_scratch_host_val_; }
  uint64_t recovered_count() const { return recovered_count_; }

 private:
  bool bypassed_active_ = false;
  uint32_t bypassed_phys_addr_ = 0;
  uint32_t bypassed_released_val_ = 0;
  bool last_scratch_valid_ = false;
  uint32_t last_scratch_phys_addr_ = 0;
  uint32_t last_scratch_host_val_ = 0;
  uint64_t recovered_count_ = 0;
};

}  // namespace rex::gpu::cp_drain
