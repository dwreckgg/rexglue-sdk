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

}  // namespace rex::gpu::cp_drain
