/**
 * @file        tests/unit/core/thread_suspend_test.cpp
 * @brief       Unit tests for rex::thread::Thread Suspend/Resume
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// A thread created suspended must pause on every later Suspend, whether the
// Suspend comes from another thread or from the thread itself. On POSIX the
// first Resume of such a thread used to post the suspend semaphore although
// nothing waited on it; the stray token let the next Suspend return at once.

#include <atomic>
#include <functional>
#include <memory>

#include <catch2/catch_test_macros.hpp>
#include <rex/thread.h>

#include "thread_test_helpers.h"

namespace {

// Case M for one object: a worker waits once on obj, then sets its after. While
// the worker is paused, obj is signalled; the controller must be able to take
// it, and the worker must wait on until obj is signalled again.
void CheckPausedWaiterDoesNotTake(std::shared_ptr<rex::thread::WaitHandle> obj,
                                  std::function<void()> signal, const char* case_name) {
  INFO(case_name);
  auto s = std::make_shared<State>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s, obj] {
    s->reached = true;
    rex::thread::Wait(obj.get(), false);
    s->after = true;
  });
  REQUIRE(created);
  Running thread(std::move(created), s, case_name);
  REQUIRE(BecomesTrue(s->reached, 2000ms));
  std::this_thread::sleep_for(50ms);  // inside its Wait by now

  const Call paused = SuspendWithin(thread.get());
  REQUIRE(paused.finished);
  REQUIRE(paused.result);
  std::this_thread::sleep_for(50ms);
  REQUIRE(FinishesWithin(2000ms, signal));
  std::this_thread::sleep_for(100ms);
  const WaitCall took = WaitWithin(obj, 2000ms, 0ms);
  REQUIRE(took.finished);
  REQUIRE(took.success);  // the controller takes it; the paused worker did not
  const Call resumed = ResumeWithin(thread.get());
  REQUIRE(resumed.finished);
  REQUIRE(resumed.result);
  std::this_thread::sleep_for(200ms);
  REQUIRE(!s->after);  // the worker waits on
  REQUIRE(FinishesWithin(2000ms, signal));
  REQUIRE(BecomesTrue(s->after, 2000ms));
}

}  // namespace

TEST_CASE("created suspended: Suspend from another thread pauses it", "[thread][lt23-A]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(true, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "A created suspended, Suspend from another thread");

  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
  for (int cycle = 1; cycle <= 3; ++cycle) {
    INFO("cycle " << cycle);
    REQUIRE(thread->Suspend());
    REQUIRE_STAYS_STILL(s->counter);
    REQUIRE(thread->Resume());
    REQUIRE(MovesWithin(s->counter, 2000ms));
  }
}

TEST_CASE("created suspended: self-Suspend pauses it", "[thread][lt23-B]") {
  auto s = std::make_shared<State>();
  Thread::CreationParameters params;
  params.create_suspended = true;
  auto created = Thread::Create(params, [s] {
    s->reached = true;
    Thread::GetCurrentThread()->Suspend();
    s->after = true;
    while (!s->stop) {
      std::this_thread::yield();
    }
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "B created suspended, self-Suspend");

  REQUIRE(thread->Resume());
  REQUIRE(BecomesTrue(s->reached, 2000ms));
  std::this_thread::sleep_for(200ms);
  REQUIRE(!s->after);
  REQUIRE(thread->Resume());
  REQUIRE(BecomesTrue(s->after, 2000ms));
}

TEST_CASE("created running: Suspend pauses it (control)", "[thread][lt23-C]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(false, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "C created running, Suspend (control)");

  REQUIRE(MovesWithin(s->counter, 2000ms));
  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

TEST_CASE("Suspend during the start wait does not strand the thread", "[thread][lt23-E]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(true, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "E Suspend during the start wait");

  REQUIRE(thread->Suspend());  // suspend count 2
  std::this_thread::sleep_for(50ms);
  REQUIRE(thread->Resume());
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

TEST_CASE("64 threads created suspended and resumed at once all start", "[thread][lt23-D]") {
  auto s = std::make_shared<State>();
  // One 10 s teardown deadline for all 64 guards, so a failure here ends as a
  // REQUIRE failure, not as a runner timeout after 64 waits of 5 s each.
  auto teardown = std::make_shared<TeardownDeadline>(10000ms);
  std::vector<Running> threads;
  threads.reserve(kManyThreads);
  for (size_t i = 0; i < kManyThreads; ++i) {
    Thread::CreationParameters params;
    params.create_suspended = true;
    auto created = Thread::Create(params, [s, i] { s->started[i] = true; });
    REQUIRE(created);
    threads.emplace_back(std::move(created), s, "D 64 threads created suspended", teardown);
    REQUIRE(threads.back()->Resume());
  }

  const auto all_started = [&s] {
    for (const auto& flag : s->started) {
      if (!flag.load()) {
        return false;
      }
    }
    return true;
  };
  const auto deadline = std::chrono::steady_clock::now() + 10000ms;
  while (!all_started() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(5ms);
  }
  size_t started_count = 0;
  for (const auto& flag : s->started) {
    started_count += flag.load() ? 1 : 0;
  }
  INFO("started " << started_count << " of " << kManyThreads);
  REQUIRE(all_started());
  // Each Running guard waits for its thread when the vector is destroyed.
}

// What TerminateTitle does at shutdown: another thread terminates a thread that
// is frozen in the suspend handler's sem_wait. The Wait below must end it; a
// Terminate that does not reach a thread frozen there hangs in that Wait.
TEST_CASE("Terminate of a thread suspended from another thread ends it", "[thread][lt23-F]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(true, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "F Terminate of a suspended thread");

  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);  // frozen in the suspend handler
  thread->Terminate(7);
  REQUIRE(rex::thread::Wait(thread.get(), false, 5000ms) == WaitResult::kSuccess);
  thread.Disarm();
}

// Thread bugs 2 and 3. Every call that can hang runs under FinishesWithin, so a
// hang ends as a REQUIRE failure, not as a runner timeout.

// Two Suspends from another thread send two suspend signals. Each signal's
// handler must have its own token: the second Resume must free the thread.
TEST_CASE("two Suspends from another thread need two Resumes", "[thread][lt23-G]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(false, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "G two Suspends need two Resumes");

  REQUIRE(MovesWithin(s->counter, 2000ms));
  const Call first = SuspendWithin(thread.get());
  REQUIRE(first.finished);
  REQUIRE(first.result);
  REQUIRE(first.previous == 0);
  const Call second = SuspendWithin(thread.get());
  REQUIRE(second.finished);
  REQUIRE(second.result);
  REQUIRE(second.previous == 1);
  REQUIRE_STAYS_STILL(s->counter);

  const Call resume1 = ResumeWithin(thread.get());
  REQUIRE(resume1.finished);
  REQUIRE(resume1.result);
  REQUIRE(resume1.previous == 2);
  REQUIRE_STAYS_STILL(s->counter);

  const Call resume2 = ResumeWithin(thread.get());
  REQUIRE(resume2.finished);
  REQUIRE(resume2.result);
  REQUIRE(resume2.previous == 1);
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// set_name takes the thread's state lock. A pause that lands while the thread
// holds it must not make the next Suspend or Resume wait for that lock forever.
TEST_CASE("Suspend and Resume of a thread busy in set_name never hang", "[thread][lt23-H]") {
  auto s = std::make_shared<State>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s] {
    while (!s->stop) {
      Thread::GetCurrentThread()->set_name("lt-h");
      s->counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "H Suspend and Resume of a thread busy in set_name");

  REQUIRE(MovesWithin(s->counter, 2000ms));
  for (int cycle = 1; cycle <= kHammerCycles; ++cycle) {
    INFO("cycle " << cycle);
    const Call paused = SuspendWithin(thread.get());
    REQUIRE(paused.finished);
    REQUIRE(paused.result);
    std::this_thread::sleep_for(1ms);
    const Call resumed = ResumeWithin(thread.get());
    REQUIRE(resumed.finished);
    REQUIRE(resumed.result);
  }
}

// Event::Set takes the Event's lock. A pause that lands while the worker holds
// it must not make the Event unusable for other threads.
TEST_CASE("an Event a paused thread was setting stays usable", "[thread][lt23-I]") {
  auto s = std::make_shared<State>();
  std::shared_ptr<Event> ev = Event::CreateManualResetEvent(false);
  REQUIRE(ev);
  auto created = Thread::Create(Thread::CreationParameters{}, [s, ev] {
    while (!s->stop) {
      ev->Set();
      ev->Reset();
      s->counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "I an Event a paused thread was setting");

  REQUIRE(MovesWithin(s->counter, 2000ms));
  for (int cycle = 1; cycle <= kHammerCycles; ++cycle) {
    INFO("cycle " << cycle);
    const Call paused = SuspendWithin(thread.get());
    REQUIRE(paused.finished);
    REQUIRE(paused.result);
    REQUIRE(FinishesWithin(2000ms, [ev] {
      ev->Set();
      rex::thread::Wait(ev.get(), false, 0ms);
    }));
    const Call resumed = ResumeWithin(thread.get());
    REQUIRE(resumed.finished);
    REQUIRE(resumed.result);
  }
}

// A thread asleep in a Wait is paused twice, and its object is signalled while
// the second pause holds. It must stay still until the last Resume.
TEST_CASE("two pauses while a thread sleeps in a Wait hold it until the last Resume",
          "[thread][lt23-J]") {
  auto s = std::make_shared<State>();
  std::shared_ptr<Event> ev = Event::CreateAutoResetEvent(false);
  REQUIRE(ev);
  auto created = Thread::Create(Thread::CreationParameters{}, [s, ev] {
    s->reached = true;
    rex::thread::Wait(ev.get(), false);
    while (!s->stop) {
      s->counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "J two pauses inside a Wait");

  // The first pause must land while the worker is inside its Wait, not before.
  REQUIRE(BecomesTrue(s->reached, 2000ms));
  std::this_thread::sleep_for(50ms);
  const Call pause1 = SuspendWithin(thread.get());
  REQUIRE(pause1.finished);
  REQUIRE(pause1.result);
  std::this_thread::sleep_for(50ms);
  const Call resume1 = ResumeWithin(thread.get());
  REQUIRE(resume1.finished);
  REQUIRE(resume1.result);
  const Call pause2 = SuspendWithin(thread.get());
  REQUIRE(pause2.finished);
  REQUIRE(pause2.result);
  std::this_thread::sleep_for(50ms);
  REQUIRE(SetWithin(ev));

  REQUIRE(s->counter.load() == 0);
  REQUIRE_STAYS_STILL(s->counter);
  const Call resume2 = ResumeWithin(thread.get());
  REQUIRE(resume2.finished);
  REQUIRE(resume2.result);
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

// A thread whose routine has returned refuses Suspend, and Resume after it.
TEST_CASE("a finished thread refuses Suspend and Resume", "[thread][lt23-K]") {
  auto s = std::make_shared<State>();
  auto created = Thread::Create(Thread::CreationParameters{}, [s] { s->after = true; });
  REQUIRE(created);
  Running thread(std::move(created), s, "K a finished thread");

  REQUIRE(BecomesTrue(s->after, 2000ms));
  std::this_thread::sleep_for(200ms);
  const Call suspend = SuspendWithin(thread.get());
  CAPTURE(suspend.finished, suspend.result, suspend.previous);
  REQUIRE(suspend.finished);
  REQUIRE(!suspend.result);
  REQUIRE(suspend.previous == 0);
  const Call resume = ResumeWithin(thread.get());
  CAPTURE(resume.finished, resume.result, resume.previous);
  REQUIRE(resume.finished);
  REQUIRE(!resume.result);

  const WaitCall end = WaitWithin(thread.get(), 5000ms);
  if (end.success) {
    thread.Disarm();  // the successful Wait joined it
  } else if (!end.finished) {
    thread.Abandon();  // the timed-out Wait still owns the join
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);
}

// Spec test 6, the go/no-go: Terminate must end a thread that sleeps inside a
// Wait, and the Event it waited on must stay usable afterwards.
TEST_CASE("Terminate of a thread waiting on an Event ends it", "[thread][lt23-L0]") {
  auto s = std::make_shared<State>();
  std::shared_ptr<Event> ev = Event::CreateManualResetEvent(false);
  REQUIRE(ev);
  auto created = Thread::Create(Thread::CreationParameters{}, [s, ev] {
    s->reached = true;
    rex::thread::Wait(ev.get(), false);
    s->after = true;
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "L0 Terminate of a thread waiting on an Event");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  std::this_thread::sleep_for(100ms);
  thread->Terminate(7);
  const WaitCall end = WaitWithin(thread.get(), 5000ms);
  if (end.success) {
    thread.Disarm();  // the successful Wait joined it
  } else if (!end.finished) {
    thread.Abandon();  // the timed-out Wait still owns the join
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);

  auto ok = std::make_shared<std::atomic<bool>>(false);
  REQUIRE(FinishesWithin(2000ms, [ev, ok] {
    ev->Set();
    ok->store(rex::thread::Wait(ev.get(), false, 1000ms) == WaitResult::kSuccess);
  }));
  REQUIRE(ok->load());
}

// As L0, with the waiting thread paused when it is terminated.
TEST_CASE("Terminate of a thread paused while it waits on an Event ends it", "[thread][lt23-L]") {
  auto s = std::make_shared<State>();
  std::shared_ptr<Event> ev = Event::CreateManualResetEvent(false);
  REQUIRE(ev);
  auto created = Thread::Create(Thread::CreationParameters{}, [s, ev] {
    s->reached = true;
    rex::thread::Wait(ev.get(), false);
    s->after = true;
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "L Terminate of a thread paused in a Wait");

  REQUIRE(BecomesTrue(s->reached, 2000ms));
  std::this_thread::sleep_for(100ms);
  const Call paused = SuspendWithin(thread.get());
  REQUIRE(paused.finished);
  REQUIRE(paused.result);
  std::this_thread::sleep_for(50ms);
  thread->Terminate(7);
  const WaitCall end = WaitWithin(thread.get(), 5000ms);
  if (end.success) {
    thread.Disarm();  // the successful Wait joined it
  } else if (!end.finished) {
    thread.Abandon();  // the timed-out Wait still owns the join
  }
  REQUIRE(end.finished);
  REQUIRE(end.success);

  auto ok = std::make_shared<std::atomic<bool>>(false);
  REQUIRE(FinishesWithin(2000ms, [ev, ok] {
    ev->Set();
    ok->store(rex::thread::Wait(ev.get(), false, 1000ms) == WaitResult::kSuccess);
  }));
  REQUIRE(ok->load());
}

// A paused waiter must not take the object it waits on: the pause holds it
// outside the wait, so another thread can take the object first. One SECTION
// per object, so each half runs whatever the other's result.
TEST_CASE("a paused waiter does not take its object", "[thread][lt23-M]") {
  SECTION("auto-reset Event") {
    std::shared_ptr<Event> ev = Event::CreateAutoResetEvent(false);
    REQUIRE(ev);
    CheckPausedWaiterDoesNotTake(ev, [ev] { ev->Set(); }, "M paused waiter, auto-reset Event");
  }
  SECTION("Semaphore(0, 1)") {
    std::shared_ptr<Semaphore> sem = Semaphore::Create(0, 1);
    REQUIRE(sem);
    CheckPausedWaiterDoesNotTake(sem, [sem] { sem->Release(1, nullptr); },
                                 "M paused waiter, Semaphore(0, 1)");
  }
}
