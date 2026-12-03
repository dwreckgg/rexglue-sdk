/**
 * @file        tests/unit/core/thread_pause_region_test.cpp
 * @brief       POSIX-only unit tests for thread pausing (Suspend/Resume)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// Built on POSIX only (tests/unit/CMakeLists.txt adds it under if(NOT WIN32)):
// these cases drive rex/thread/pause_safe_region.h (pause-safe regions and the
// test seams).

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

#include <pthread.h>
#include <signal.h>

#include <catch2/catch_test_macros.hpp>
#include <rex/thread.h>
#include <rex/thread/pause_safe_region.h>

#include "thread_test_helpers.h"

namespace seam = rex::thread::test_seam;
using rex::thread::PauseSafeRegion;

namespace {

// Gates a region worker waits on, beside the shared State. Shared by a
// shared_ptr captured by value, as State is.
struct Gates {
  std::atomic<bool> release{false};
  std::atomic<bool> release2{false};
  std::atomic<bool> inner_done{false};
  std::atomic<bool> go{false};
};

// Counts until the gate opens. Stop ends it too, so a guard's teardown after a
// failed REQUIRE never waits on a gate the test did not open.
void CountUntil(const std::atomic<bool>& gate, State& s) {
  while (!gate.load() && !s.stop.load()) {
    s.counter.fetch_add(1, std::memory_order_relaxed);
  }
}

// The exit-hold hook of R6: unblocks the suspend signal on the exiting thread,
// so a signal left pending while it was blocked lands inside the kFinished hold.
void UnblockSuspendSignal() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, seam::SuspendSignal());
  pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
}

// A worker that enters one region, sets reached, counts until release, leaves
// the region and counts until stop.
std::unique_ptr<Thread> CreateOneRegionWorker(std::shared_ptr<State> s, std::shared_ptr<Gates> g) {
  return Thread::Create(Thread::CreationParameters{}, [s, g] {
    {
      PauseSafeRegion region;
      s->reached = true;
      CountUntil(g->release, *s);
    }
    CountUntil(s->stop, *s);
  });
}

}  // namespace

// A Suspend whose signal cannot be sent must leave nothing behind: the
// suspend count stays 0 (so a Resume has nothing to undo), the thread keeps
// running, and the next Suspend and Resume work as on a fresh thread.
TEST_CASE("a failed suspend signal leaves no trace", "[thread][lt23-R7]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(false, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "R7 a failed suspend signal");
  REQUIRE(MovesWithin(s->counter, 2000ms));

  // Declared after the Running guard, so it is destroyed first: the seam is
  // off again before the guard resumes and waits for the thread.
  struct SeamOff {
    ~SeamOff() { seam::SetSuspendSignalFails(false); }
  } seam_off;
  seam::SetSuspendSignalFails(true);
  uint32_t p = kUnwritten;
  REQUIRE(!thread->Suspend(&p));
  seam::SetSuspendSignalFails(false);
  REQUIRE(p == 0);  // the count before the call was 0

  REQUIRE(!thread->Resume());  // the count is 0 again
  REQUIRE(MovesWithin(s->counter, 2000ms));

  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// Thread bug 3. A pause that lands inside a region is not taken there: the
// worker keeps counting until it leaves the region, then stays paused until
// the Resume. Each sleep of 50 ms after a Suspend or Resume made while the
// worker is inside lets that signal land before the test reads or releases.

TEST_CASE("a pause inside a region is taken when the region ends", "[thread][lt23-R1]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = CreateOneRegionWorker(s, g);
  REQUIRE(created);
  Running thread(std::move(created), s, "R1 a pause inside a region");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());
  std::this_thread::sleep_for(50ms);
  REQUIRE(MovesWithin(s->counter, 2000ms));  // still counting inside the region
  g->release = true;
  REQUIRE_STAYS_STILL(s->counter);  // paused at the region's end
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// Review Focus 2: the Resume arrives before the worker leaves its region. The
// worker must not stop at the region's end, and the token that Resume posted
// must be gone afterwards: a later Suspend still pauses.
TEST_CASE("a pause resumed before its region ends leaves no token behind", "[thread][lt23-R2]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = CreateOneRegionWorker(s, g);
  REQUIRE(created);
  Running thread(std::move(created), s, "R2 a pause resumed inside its region");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());
  REQUIRE(thread->Resume());
  std::this_thread::sleep_for(50ms);
  g->release = true;
  REQUIRE(MovesWithin(s->counter, 2000ms));  // not stopped at the region's end

  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);  // no stray token lets it run on
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// Regions nest. A pause that lands in the inner region is taken at the outer
// region's end, not at the inner one's.
TEST_CASE("a pause is taken at the outermost region exit only", "[thread][lt23-R3]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s, g] {
    {
      PauseSafeRegion outer;
      {
        PauseSafeRegion inner;
        s->reached = true;
        CountUntil(g->release, *s);
      }
      g->inner_done = true;
      CountUntil(g->release2, *s);
    }
    CountUntil(s->stop, *s);
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "R3 nested regions");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());
  std::this_thread::sleep_for(50ms);
  g->release = true;
  REQUIRE(BecomesTrue(g->inner_done, 2000ms));  // the inner region's end took no pause
  REQUIRE(MovesWithin(s->counter, 2000ms));
  g->release2 = true;
  REQUIRE_STAYS_STILL(s->counter);  // the outer region's end took it
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// Two pause episodes land in one region (Suspend, Resume, Suspend). The first
// is taken and released at once at the region's end (its token was posted);
// the second holds the worker until the last Resume.
TEST_CASE("two pauses deferred in one region hold the thread until the last Resume",
          "[thread][lt23-R4]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = CreateOneRegionWorker(s, g);
  REQUIRE(created);
  Running thread(std::move(created), s, "R4 two pauses in one region");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());
  REQUIRE(thread->Resume());
  REQUIRE(thread->Suspend());
  std::this_thread::sleep_for(50ms);
  g->release = true;
  REQUIRE_STAYS_STILL(s->counter);
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// Review Focus 1, spec P1a: Terminate from another thread reaches a thread
// that waits at a region's end for a deferred pause, and the thread ends.
TEST_CASE("Terminate of a thread parked at a region exit ends it", "[thread][lt23-R5]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = CreateOneRegionWorker(s, g);
  REQUIRE(created);
  Running thread(std::move(created), s, "R5 Terminate at a region exit");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());
  std::this_thread::sleep_for(50ms);
  g->release = true;
  REQUIRE_STAYS_STILL(s->counter);  // parked at the region's end
  thread->Terminate(3);
  const WaitCall end = WaitWithin(thread.get(), 5000ms);
  if (end.success) {
    thread.Disarm();  // the successful Wait joined it
  } else if (!end.finished) {
    thread.Abandon();  // the timed-out Wait still owns the join
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);
}

// Spec P3: a pause sent before the thread finished, and deferred into its
// kFinished hold, keeps it from setting its signalled state until the Resume.
// The worker blocks the suspend signal, so the Suspend's signal stays pending;
// the exit-hold hook unblocks it inside the kFinished hold.
TEST_CASE("a pause deferred into the exit hold is released by Resume", "[thread][lt23-R6]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s, g] {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, seam::SuspendSignal());
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    s->reached = true;
    while (!g->go.load() && !s->stop.load()) {
      std::this_thread::yield();
    }
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "R6 a pause deferred into the exit hold");

  // Declared after the Running guard, so it is destroyed first.
  struct HookOff {
    ~HookOff() { seam::SetExitHoldHook(nullptr); }
  } hook_off;
  seam::SetExitHoldHook(&UnblockSuspendSignal);

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());  // its signal stays pending (blocked)
  g->go = true;
  std::this_thread::sleep_for(100ms);

  const WaitCall early = WaitWithin(thread.get(), 1000ms, 300ms);
  if (early.success) {
    thread.Disarm();  // the successful Wait joined it
  } else if (!early.finished) {
    thread.Abandon();  // the timed-out Wait still owns the join
  }
  REQUIRE(early.finished);
  REQUIRE(!early.success);  // paused before it set its signalled state

  REQUIRE(thread->Resume());
  const WaitCall end = WaitWithin(thread.get(), 6000ms, 5000ms);
  if (end.success) {
    thread.Disarm();
  } else if (!end.finished) {
    thread.Abandon();
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);
}

// Plan D3: a self-Suspend inside a region does not wait there; the pause is
// taken at the region's end and needs a Resume as usual.
TEST_CASE("a self-Suspend inside a region pauses at the region's end", "[thread][lt23-R8]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s, g] {
    {
      PauseSafeRegion region;
      Thread::GetCurrentThread()->Suspend();
      s->after = true;
      CountUntil(g->release, *s);
    }
    CountUntil(s->stop, *s);
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "R8 a self-Suspend inside a region");

  REQUIRE(BecomesTrue(s->after, 2000ms));  // the self-Suspend returned inside the region
  g->release = true;
  REQUIRE_STAYS_STILL(s->counter);
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// Ruling C3. Worker X suspends and resumes a sibling Y in a loop, so X spends
// most of its time holding Y's state lock (the signal and the semaphore post
// are sent under it). X is paused and resumed from here; while X is paused,
// Y's own Suspend and Resume must not wait for a lock X holds. A probabilistic
// case: each cycle is one chance for X's pause to land inside Y's hold.
TEST_CASE("a thread paused while it suspends another thread does not hold that thread's lock",
          "[thread][lt23-R9]") {
  constexpr int kR9Cycles = kHammerCycles;
  // One teardown deadline for both guards.
  auto teardown = std::make_shared<TeardownDeadline>(10000ms);
  auto sy = std::make_shared<State>();
  auto created_y = CreateCounting(false, sy);
  REQUIRE(created_y);
  // Y's guard is declared first, so X's guard (which stops X) ends first.
  Running y(std::move(created_y), sy, "R9 sibling Y", teardown);
  Thread* const y_thread = y.get();

  auto sx = std::make_shared<State>();
  auto created_x = Thread::Create(Thread::CreationParameters{}, [sx, y_thread] {
    while (!sx->stop) {
      y_thread->Suspend();
      y_thread->Resume();
      sx->counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  REQUIRE(created_x);
  Running x(std::move(created_x), sx, "R9 worker X", teardown);

  REQUIRE(MovesWithin(sx->counter, 2000ms));
  for (int cycle = 1; cycle <= kR9Cycles; ++cycle) {
    INFO("cycle " << cycle);
    const Call paused_x = SuspendWithin(x.get());
    REQUIRE(paused_x.finished);
    REQUIRE(paused_x.result);
    const Call paused_y = SuspendWithin(y.get());
    REQUIRE(paused_y.finished);
    REQUIRE(paused_y.result);
    const Call resumed_y = ResumeWithin(y.get());
    REQUIRE(resumed_y.finished);
    REQUIRE(resumed_y.result);
    const Call resumed_x = ResumeWithin(x.get());
    REQUIRE(resumed_x.finished);
    REQUIRE(resumed_x.result);
    REQUIRE(MovesWithin(sx->counter, 2000ms));
  }
}

// Ruling C2, spec "Finished threads": Resume of a terminated thread brings its
// count to 0 but never makes it unfinished, so the next Suspend still refuses.
TEST_CASE("Resume never un-finishes a thread", "[thread][lt23-R10]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(false, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "R10 Resume never un-finishes a thread");

  REQUIRE(MovesWithin(s->counter, 2000ms));
  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);
  thread->Terminate(5);
  REQUIRE(thread->Resume());    // count 1 -> 0
  REQUIRE(!thread->Suspend());  // still finished
  const WaitCall end = WaitWithin(thread.get(), 5000ms);
  if (end.success) {
    thread.Disarm();
  } else if (!end.finished) {
    thread.Abandon();
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);
}

// Spec P1b, the handler's half (review I1). At shutdown a descheduled thread
// can still have its suspend signal pending when another thread's Terminate
// has set terminating_, dropped the token debt and sent the cancel. The
// handler that then runs (at depth 0) must return, not wait for a token that
// no Resume will post. Made deterministic: the worker blocks the suspend
// signal and disables cancellation until the Terminate is done, then unblocks
// the signal (the handler runs there) and lets the cancel act.
TEST_CASE("a suspend signal still pending at Terminate does not hold the thread",
          "[thread][lt23-R11]") {
  auto s = std::make_shared<State>();
  auto g = std::make_shared<Gates>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s, g] {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, seam::SuspendSignal());
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, nullptr);
    s->reached = true;
    while (!g->go.load() && !s->stop.load()) {
      std::this_thread::yield();
    }
    pthread_sigmask(SIG_UNBLOCK, &set, nullptr);  // the pending suspend signal lands here
    s->after = true;
    pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, nullptr);
    pthread_testcancel();
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "R11 a suspend signal pending at Terminate");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  REQUIRE(thread->Suspend());  // its signal stays pending (blocked)
  thread->Terminate(3);        // terminating_ set; the cancel stays pending (disabled)
  g->go = true;
  const WaitCall end = WaitWithin(thread.get(), 5000ms);
  if (end.success) {
    thread.Disarm();  // the successful Wait joined it
  } else if (!end.finished) {
    thread.Abandon();  // the timed-out Wait still owns the join
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);
}
