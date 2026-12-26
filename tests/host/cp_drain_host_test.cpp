// Host test for the command processor's drain (T15s, ledger R201; brief t15s-brief.md P2, P6 (g)): the pure part in
// include/rex/graphics/cp_drain.h, which CommandProcessor (the queue of functions its worker runs, CallInThread,
// QueueForNextPass) and the glue's DrainGpu use. The command processor itself is not compiled here: DrainGpu on the
// real worker, the back ends' AwaitHostQueueIdle and the 5 ms wake are wiring, shown by T15g's runs.
//
// The fake loop models the worker's pass (command_processor.cpp WorkerThreadMain): run the batch of queued functions
// present at the pass's start (cp_drain::RunPendingBatch), then consume the ring (read = write) from pass
// `consume_from` on. Its contract, from the real worker: a queued function runs on the loop's thread at the top of a
// pass, before that pass consumes the ring; the read index moves only when the ring is consumed; the write index is
// read live (an atomic another thread may advance). Two guards turn a wrong drain into a FAIL instead of a hang: more
// than kMaxPushes pushes in one pass (a step re-run in the same pass) are dropped and flagged, and more than kMaxReads
// reads of the write index in one pass (a step waiting in place) make it answer "empty" and flag it. A watchdog ends
// the process after 30 s with a FAIL line (the runner's time bound).
//
// Run through run_cp_drain_test.bat. Last line: "PASSED: N checks, 0 failures" or "FAILED: N checks, F failures";
// the exit code is non-zero on a failure.

#include <rex/gpu/cp_drain.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace cd = rex::gpu::cp_drain;

static int g_checks = 0;
static int g_failures = 0;
static const char* g_group = "-";

#define CHECK(cond, ...)                                     \
  do {                                                       \
    ++g_checks;                                              \
    if (!(cond)) {                                           \
      ++g_failures;                                          \
      std::printf("FAIL [%s] line %d: ", g_group, __LINE__); \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
      std::fflush(stdout);                                   \
    }                                                        \
  } while (0)

static void Group(const char* name) {
  g_group = name;
  std::printf("GROUP %s\n", name);
  std::fflush(stdout);
}

constexpr int kMaxPushes = 64;
constexpr int kMaxReads = 4096;

struct FakeLoop {
  std::mutex mutex;
  std::queue<std::function<void()>> queue;
  std::atomic<size_t> count{0};
  uint32_t read = 0;                    // the loop's thread only
  std::atomic<uint32_t> write{0};       // any thread
  int pass = 0;                         // the loop's thread only
  std::atomic<int> consume_from{1};     // the ring is consumed at the end of every pass >= this
  int idle_calls = 0;
  bool idle_saw_empty = true;           // the ring was empty at every idle call
  int pushes_this_pass = 0;
  bool runaway = false;                 // a step re-run in the same pass
  int reads_this_pass = 0;
  bool stuck = false;                   // a step waiting in place
  std::function<void(int)> after_pass;  // runs after the pass consumed the ring (a later submission)
  std::function<void()> on_idle;

  uint32_t read_ptr_index() const { return read; }
  uint32_t write_ptr_index() {
    if (++reads_this_pass > kMaxReads) {
      stuck = true;
      return read;  // answer "empty" so a wait in place ends
    }
    return write.load();
  }
  void QueueForNextPass(std::function<void()> fn) {
    if (++pushes_this_pass > kMaxPushes) {
      runaway = true;
      return;  // dropped: the pass ends instead of re-running forever
    }
    cd::PushPending(mutex, queue, count, std::move(fn));
  }
  bool AwaitHostQueueIdle() {
    idle_calls++;
    idle_saw_empty = idle_saw_empty && read == write.load();
    if (on_idle) {
      on_idle();
    }
    return true;
  }
  void Pass() {
    ++pass;
    pushes_this_pass = 0;
    reads_this_pass = 0;
    cd::RunPendingBatch(mutex, queue, count);
    if (pass >= consume_from.load()) {
      read = write.load();
    }
    if (after_pass) {
      after_pass(pass);
    }
  }
};

// Queues the drain's first step as DrainGpu does (QueueForNextPass from the caller's thread).
static void QueueDrain(FakeLoop& loop, const std::shared_ptr<cd::DrainFence>& fence) {
  cd::PushPending(loop.mutex, loop.queue, loop.count,
                  std::function<void()>([&loop, fence] { cd::DrainStep(loop, fence); }));
}

static bool Done(const std::shared_ptr<cd::DrainFence>& fence) {
  return fence->WaitFor(std::chrono::milliseconds(0));
}

// Passes until the fence is signalled or the budget is spent; the pass that signalled it, or 0.
static int PassesUntilDone(FakeLoop& loop, const std::shared_ptr<cd::DrainFence>& fence, int budget) {
  for (int i = 0; i < budget; i++) {
    loop.Pass();
    if (Done(fence)) {
      return loop.pass;
    }
  }
  return 0;
}

// Group q: the batch rule. A function queued while a batch runs waits for the next pass.
static void RunBatchRule() {
  Group("q");
  FakeLoop loop;
  CHECK(cd::PendingEmpty(loop.count), "a new queue is not empty");
  std::vector<std::pair<char, int>> ran;
  loop.QueueForNextPass([&] {
    ran.emplace_back('A', loop.pass);
    loop.QueueForNextPass([&] { ran.emplace_back('B', loop.pass); });
  });
  CHECK(!cd::PendingEmpty(loop.count), "a queue holding one function reads empty");
  loop.Pass();
  CHECK(ran.size() == 1 && ran[0].first == 'A' && ran[0].second == 1,
        "pass 1 ran %zu functions (want A alone): B, queued by A, ran in the same pass", ran.size());
  CHECK(!cd::PendingEmpty(loop.count), "after pass 1 the function A queued is not pending");
  loop.Pass();
  CHECK(ran.size() == 2 && ran[1].first == 'B' && ran[1].second == 2, "B did not run in pass 2 (ran %zu)",
        ran.size());
  CHECK(cd::PendingEmpty(loop.count), "after pass 2 the queue is not empty");
  CHECK(!loop.runaway, "a pass re-ran queued functions past %d pushes", kMaxPushes);
  // Two functions queued before a pass both run in it, in order.
  ran.clear();
  loop.QueueForNextPass([&] { ran.emplace_back('C', loop.pass); });
  loop.QueueForNextPass([&] { ran.emplace_back('D', loop.pass); });
  loop.Pass();
  CHECK(ran.size() == 2 && ran[0].first == 'C' && ran[1].first == 'D' && ran[0].second == 3 && ran[1].second == 3,
        "two functions queued before pass 3 did not both run in it, in order (ran %zu)", ran.size());
}

// Group s: the step signals only after the ring is empty, then the idle hook runs once.
static void RunSignalAfterEmpty() {
  Group("s");
  {
    FakeLoop loop;
    loop.write = 10;
    loop.consume_from = 3;  // the ring stays non-empty through passes 1 and 2
    auto fence = std::make_shared<cd::DrainFence>();
    QueueDrain(loop, fence);
    loop.Pass();
    loop.Pass();
    loop.Pass();
    CHECK(!Done(fence), "signalled by pass 3, before a pass saw the ring empty (it was consumed at pass 3's end)");
    const int at = PassesUntilDone(loop, fence, 20);
    CHECK(at == 4, "signalled at pass %d, want 4 (the first pass after the ring emptied)", at);
    CHECK(loop.idle_calls == 1, "the idle hook ran %d times, want 1", loop.idle_calls);
    CHECK(loop.idle_saw_empty, "the idle hook ran while the ring was not empty");
    CHECK(!loop.stuck, "a step waited in place (read the write index more than %d times in a pass)", kMaxReads);
    CHECK(!loop.runaway, "a step re-ran in the same pass");
  }
  {
    // An empty ring at the start: signalled in the first pass.
    FakeLoop loop;
    loop.write = 7;
    loop.read = 7;
    auto fence = std::make_shared<cd::DrainFence>();
    QueueDrain(loop, fence);
    const int at = PassesUntilDone(loop, fence, 20);
    CHECK(at == 1 && loop.idle_calls == 1, "an empty ring: signalled at pass %d with %d idle calls, want 1 1", at,
          loop.idle_calls);
  }
  {
    // The unset write pointer (0xBAADF00D) reads as an empty ring, as in the worker's wait condition.
    FakeLoop loop;
    loop.write = cd::kWritePtrUnset;
    loop.consume_from = INT_MAX;
    auto fence = std::make_shared<cd::DrainFence>();
    QueueDrain(loop, fence);
    const int at = PassesUntilDone(loop, fence, 20);
    CHECK(at == 1, "the unset write pointer: signalled at pass %d, want 1", at);
  }
}

// Group n: "empty now", never against a snapshot of the write index: a submission after the step first looked.
static void RunNowNotSnapshot() {
  Group("n");
  FakeLoop loop;
  loop.write = 10;
  loop.consume_from = 1;
  loop.after_pass = [&](int pass) {
    if (pass == 1) {
      loop.write = 20;  // submitted after pass 1 consumed up to 10
    }
  };
  bool empty_at_idle = false;
  loop.on_idle = [&] { empty_at_idle = loop.read == 20 && loop.write.load() == 20; };
  auto fence = std::make_shared<cd::DrainFence>();
  QueueDrain(loop, fence);
  const int at = PassesUntilDone(loop, fence, 20);
  CHECK(at == 3, "signalled at pass %d, want 3 (pass 2 still had 10..20 to consume)", at);
  CHECK(empty_at_idle && loop.idle_saw_empty, "the idle hook ran before the later submission was consumed");
}

// The loop on its own thread, as the worker runs, until `stop`.
struct LoopThread {
  FakeLoop& loop;
  std::atomic<bool> stop{false};
  std::thread thread;
  explicit LoopThread(FakeLoop& l) : loop(l) {
    thread = std::thread([this] {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (!stop.load() && std::chrono::steady_clock::now() < deadline) {
        loop.Pass();
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
  }
  ~LoopThread() {
    stop = true;
    thread.join();
  }
};

// Group w: the caller's wait returns true once the loop signals.
static void RunWaitSignalled() {
  Group("w");
  FakeLoop loop;
  loop.write = 10;
  loop.consume_from = 5;
  auto fence = std::make_shared<cd::DrainFence>();
  bool got = false;
  std::chrono::steady_clock::duration took{};
  {
    LoopThread runner(loop);
    QueueDrain(loop, fence);
    const auto t0 = std::chrono::steady_clock::now();
    got = fence->WaitFor(std::chrono::milliseconds(2000));
    took = std::chrono::steady_clock::now() - t0;
  }
  CHECK(got, "WaitFor(2000 ms) false although the loop empties the ring at pass 5");
  CHECK(took < std::chrono::milliseconds(1500), "WaitFor returned only after %lld ms",
        (long long)std::chrono::duration_cast<std::chrono::milliseconds>(took).count());
  CHECK(loop.idle_calls == 1 && loop.idle_saw_empty, "idle calls %d (want 1), ring empty at it %d", loop.idle_calls,
        int(loop.idle_saw_empty));
}

// Group t: the caller's time-out while the ring never empties; the fence outlives the caller and is signalled once
// the ring empties.
static void RunTimeout() {
  Group("t");
  FakeLoop loop;
  loop.write = 10;
  loop.consume_from = INT_MAX;  // never, until the test moves it
  std::weak_ptr<cd::DrainFence> weak;
  std::mutex held_mutex;
  std::shared_ptr<cd::DrainFence> held;  // taken at the idle hook, right before the step signals
  loop.on_idle = [&] {
    std::lock_guard<std::mutex> lock(held_mutex);
    held = weak.lock();
  };
  bool got = true;
  std::chrono::steady_clock::duration took{};
  bool alive_after_drop = false;
  bool signalled = false;
  {
    LoopThread runner(loop);
    auto fence = std::make_shared<cd::DrainFence>();
    weak = fence;
    QueueDrain(loop, fence);
    const auto t0 = std::chrono::steady_clock::now();
    got = fence->WaitFor(std::chrono::milliseconds(60));
    took = std::chrono::steady_clock::now() - t0;
    fence.reset();  // the caller gives up and drops its reference
    alive_after_drop = !weak.expired();
    loop.consume_from = 0;  // the ring empties at the next pass
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      std::shared_ptr<cd::DrainFence> h;
      {
        std::lock_guard<std::mutex> lock(held_mutex);
        h = held;
      }
      if (h) {
        signalled = h->WaitFor(std::chrono::milliseconds(1000));
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  CHECK(!got, "WaitFor(60 ms) true while the ring never emptied");
  CHECK(took >= std::chrono::milliseconds(55), "WaitFor(60 ms) gave up after %lld ms",
        (long long)std::chrono::duration_cast<std::chrono::milliseconds>(took).count());
  CHECK(alive_after_drop, "the fence was freed when the caller dropped it (the queued step does not hold it)");
  CHECK(signalled, "after the caller left and the ring emptied, the fence the step held was not signalled");
  CHECK(loop.idle_calls == 1 && loop.idle_saw_empty, "idle calls %d (want 1), ring empty at it %d", loop.idle_calls,
        int(loop.idle_saw_empty));
}

// Group r: pre-swap WAIT_REG_MEM drain release predicate and RAII scope (M3 DrainGpu speedup).
static void RunDrainWaitRelease() {
  Group("r");
  CHECK(!cd::ShouldReleasePreSwapWait(false, false, 0), "disabled savestate with nothing active");
  CHECK(!cd::ShouldReleasePreSwapWait(false, true, 0), "disabled savestate must not release on discard");
  CHECK(!cd::ShouldReleasePreSwapWait(false, false, 1), "disabled savestate must not release on drain");
  CHECK(!cd::ShouldReleasePreSwapWait(false, true, 2), "disabled savestate must not release on both");
  CHECK(!cd::ShouldReleasePreSwapWait(true, false, 0), "enabled savestate with neither discard nor drain");
  CHECK(cd::ShouldReleasePreSwapWait(true, true, 0), "enabled savestate with discard active");
  CHECK(cd::ShouldReleasePreSwapWait(true, false, 1), "enabled savestate with drain active");
  CHECK(cd::ShouldReleasePreSwapWait(true, true, 3), "enabled savestate with both active");

  std::atomic<uint32_t> active{0};
  int wakes = 0;
  {
    cd::DrainWaitScope outer(active, [&] { ++wakes; });
    CHECK(active.load() == 1, "outer scope incremented counter to %u (want 1)", active.load());
    CHECK(wakes == 1, "outer scope woke %d times (want 1)", wakes);
    {
      cd::DrainWaitScope inner(active, [&] { ++wakes; });
      CHECK(active.load() == 2, "nested scope incremented counter to %u (want 2)", active.load());
      CHECK(wakes == 2, "nested scope woke %d times (want 2)", wakes);
    }
    CHECK(active.load() == 1, "after inner scope exit counter is %u (want 1)", active.load());
  }
  CHECK(active.load() == 0, "after outer scope exit counter is %u (want 0)", active.load());
}

// Group f: pre-swap bypass + stale-vblank clobber recovery on the next frame's scratch writeback fence.
static void RunPreSwapScratchGuard() {
  Group("f");
  constexpr uint32_t kScratch1 = 0x1f56d004u;
  constexpr uint32_t kScratch0 = 0x1f56d000u;
  constexpr uint32_t kMaskAll = 0xFFFFFFFFu;

  // 1. Without a prior pre-swap bypass, recovery must never fire.
  {
    cd::PreSwapScratchGuard guard;
    guard.OnScratchWrite(kScratch1, 1u);
    uint32_t restore = 0xDEADBEEFu;
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "must not recover when no pre-swap wait was bypassed");
    CHECK(guard.recovered_count() == 0, "recovered_count=%llu want 0",
          static_cast<unsigned long long>(guard.recovered_count()));
  }

  // 2. Exact deadlock repro: bypass pre-swap wait (writes 0), then next frame writes scratch=1,
  //    stale vblank clobbers it back to 0 before WAIT_REG_MEM(==1) reads it.
  {
    cd::PreSwapScratchGuard guard;
    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnScratchWrite(kScratch1, 1u);
    uint32_t restore = 0;
    CHECK(guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "must recover scratch writeback fence clobbered back to 0 after pre-swap bypass");
    CHECK(restore == 1u, "restore=%u want 1", restore);
    CHECK(guard.recovered_count() == 1, "recovered_count=%llu want 1",
          static_cast<unsigned long long>(guard.recovered_count()));

    // Recovery disarms the bypass flag so a second call without a new bypass must not fire.
    guard.OnScratchWrite(kScratch1, 1u);
    restore = 0;
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "must not recover a second time after disarm");
  }

  // 3. Wrong address, wrong wait function, unexpected observed value, or non-matching written value.
  {
    cd::PreSwapScratchGuard guard;
    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnScratchWrite(kScratch1, 1u);
    uint32_t restore = 0;
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch0, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "wrong poll address must not recover");
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 4u, kMaskAll, 1u, 0u, 1u, &restore),
          "non-equality wait function must not recover");
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 2u, 1u, &restore),
          "observed value other than bypassed released value must not recover");
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 2u, 0u, 1u, &restore),
          "written value not matching ref must not recover");
    // Still armed after rejected probes.
    CHECK(guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "rejected probes must not disarm valid recovery");
  }

  // 4. An intervening non-NOP packet clears last-scratch tracking.
  {
    cd::PreSwapScratchGuard guard;
    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnScratchWrite(kScratch1, 1u);
    guard.ClearLastScratchWrite();
    uint32_t restore = 0;
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "cleared last-scratch write must not recover");
    // Bypass stays armed across frames until a real pre-swap wait completes or recovery runs.
    guard.OnScratchWrite(kScratch1, 1u);
    CHECK(guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "bypass must stay armed for the subsequent frame's scratch write");
  }

  // 5. Normal completion of a pre-swap wait on the same address disarms; other address does not.
  {
    cd::PreSwapScratchGuard guard;
    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnPreSwapWaitCompletedNormally(kScratch0);
    guard.OnScratchWrite(kScratch1, 1u);
    uint32_t restore = 0;
    CHECK(guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "completion on unrelated address must not disarm");

    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnPreSwapWaitCompletedNormally(kScratch1);
    guard.OnScratchWrite(kScratch1, 1u);
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "normal pre-swap wait completion on same address must disarm");
  }

  // 6. Reset clears both armed bypass and last-scratch state, and host_val is returned verbatim.
  {
    cd::PreSwapScratchGuard guard;
    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnScratchWrite(kScratch1, 0x01000000u);
    uint32_t restore = 0;
    CHECK(guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "decoded_written_val matches ref while host_val is returned verbatim");
    CHECK(restore == 0x01000000u, "restore=%#x want 0x01000000", restore);

    guard.OnPreSwapWaitBypassed(kScratch1, 0u);
    guard.OnScratchWrite(kScratch1, 1u);
    guard.Reset();
    CHECK(!guard.TryRecoverClobberedScratchFence(kScratch1, 3u, kMaskAll, 1u, 0u, 1u, &restore),
          "Reset must disarm guard");
  }
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::thread([] {
    std::this_thread::sleep_for(std::chrono::seconds(30));
    std::printf("FAIL [watchdog] the test ran past 30 s (a drain that never ends)\n");
    std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures + 1);
    std::fflush(stdout);
    std::_Exit(3);
  }).detach();
  RunBatchRule();
  RunSignalAfterEmpty();
  RunNowNotSnapshot();
  RunWaitSignalled();
  RunTimeout();
  RunDrainWaitRelease();
  RunPreSwapScratchGuard();
  if (g_failures != 0) {
    std::printf("FAILED: %d checks, %d failures\n", g_checks, g_failures);
    return 1;
  }
  std::printf("PASSED: %d checks, 0 failures\n", g_checks);
  return 0;
}
