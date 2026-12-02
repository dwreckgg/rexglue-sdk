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

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <rex/thread.h>

using rex::thread::Event;
using rex::thread::Semaphore;
using rex::thread::Thread;
using rex::thread::WaitResult;
using namespace std::chrono_literals;

namespace {

constexpr size_t kManyThreads = 64;

// Suspend/Resume cycles of the hammer cases (H, I).
constexpr int kHammerCycles = 100;

// Runs fn on a detached std::thread and returns whether it finished within the
// limit, polled every 5 ms. It always waits at least one poll period and polls
// once more after the limit has passed, so a call that has already finished
// counts as finished even at a limit of 0. On a timeout the thread is leaked,
// never joined: it may be stuck for good inside the code under test.
// fn captures only shared_ptr copies or the raw Thread* of a Running guard
// (which leaks its thread on a teardown timeout), never a reference to a stack
// local, so a caller that is still stuck never outlives what it points at.
bool FinishesWithin(std::chrono::milliseconds limit, std::function<void()> fn) {
  auto done = std::make_shared<std::atomic<bool>>(false);
  std::thread([done, fn = std::move(fn)] {
    fn();
    done->store(true);
  }).detach();
  const auto deadline = std::chrono::steady_clock::now() + limit;
  do {
    std::this_thread::sleep_for(5ms);
    if (done->load()) {
      return true;
    }
  } while (std::chrono::steady_clock::now() < deadline);
  return done->load();
}

// Shared with the worker by a shared_ptr captured by value: a failed REQUIRE
// unwinds the test body while the worker may still be running.
struct State {
  std::atomic<uint64_t> counter{0};
  std::atomic<bool> stop{false};
  std::atomic<bool> reached{false};
  std::atomic<bool> after{false};
  std::array<std::atomic<bool>, kManyThreads> started{};
};

// A teardown time budget shared by the guards that hold it. The first guard to
// end starts the clock, so N guards together wait at most the budget, not the
// budget each. Guards end on the test thread only.
class TeardownDeadline {
 public:
  explicit TeardownDeadline(std::chrono::milliseconds budget) : budget_(budget) {}

  std::chrono::milliseconds budget() const { return budget_; }

  std::chrono::milliseconds Remaining() {
    const auto now = std::chrono::steady_clock::now();
    if (!started_) {
      deadline_ = now + budget_;
      started_ = true;
    }
    if (now >= deadline_) {
      return 0ms;
    }
    return std::chrono::duration_cast<std::chrono::milliseconds>(deadline_ - now);
  }

 private:
  const std::chrono::milliseconds budget_;
  bool started_ = false;
  std::chrono::steady_clock::time_point deadline_{};
};

// Ends one worker on every exit path of a test case, a failed REQUIRE included:
// sets stop, resumes until the suspend count is zero, then waits for the thread
// until the teardown deadline (its own 5 s, or one shared with other guards).
// A thread that does not end in time is leaked, never destroyed, because
// destroying it while it runs would free state the thread still uses. The
// Resumes and the Wait run together under FinishesWithin, because a Resume can
// hang too (a thread paused while it holds a lock the Resume needs).
class Running {
 public:
  Running(std::unique_ptr<Thread> thread, std::shared_ptr<State> state, const char* case_name,
          std::shared_ptr<TeardownDeadline> deadline = nullptr)
      : thread_(std::move(thread)),
        state_(std::move(state)),
        case_name_(case_name),
        deadline_(deadline ? std::move(deadline) : std::make_shared<TeardownDeadline>(5000ms)) {}
  Running(const Running&) = delete;
  Running& operator=(const Running&) = delete;
  Running(Running&&) = default;

  ~Running() {
    if (!thread_) {
      return;
    }
    if (ended_) {
      return;  // already ended and waited for; the thread object is destroyed
    }
    state_->stop.store(true);
    const auto limit = deadline_->Remaining();
    Thread* const thread = thread_.get();
    auto ended = std::make_shared<std::atomic<bool>>(false);
    const bool finished = FinishesWithin(limit, [thread, limit, ended] {
      for (int i = 0; i < 8; ++i) {
        if (!thread->Resume()) {
          break;
        }
      }
      ended->store(rex::thread::Wait(thread, false, limit) == WaitResult::kSuccess);
    });
    if (!finished || !ended->load()) {
      std::printf("thread_suspend_test: %s: a thread did not end within the %lld ms teardown "
                  "deadline; leaked\n",
                  case_name_, static_cast<long long>(deadline_->budget().count()));
      std::fflush(stdout);
      thread_.release();
    }
  }

  // For a thread the test has ended itself and waited for with a kSuccess
  // result: the destructor then neither resumes nor waits again (a second Wait
  // would join the thread a second time). The other cases never call this.
  void Disarm() { ended_ = true; }

  // For a thread whose Wait did not return within its FinishesWithin limit:
  // that detached Wait still owns the join (it joins the thread when the
  // thread ends), so the guard must never Wait on it again, or the thread
  // would be joined twice. Resumes it (so a pause cannot keep it from
  // ending) and leaks it, with no Wait.
  void Abandon() {
    if (!thread_ || ended_) {
      return;
    }
    state_->stop.store(true);
    Thread* const thread = thread_.get();
    FinishesWithin(deadline_->Remaining(), [thread] {
      for (int i = 0; i < 8; ++i) {
        if (!thread->Resume()) {
          break;
        }
      }
    });
    std::printf("thread_suspend_test: %s: a Wait on the thread timed out and still owns its "
                "join; leaked\n",
                case_name_);
    std::fflush(stdout);
    thread_.release();
  }

  Thread* get() const { return thread_.get(); }
  Thread* operator->() const { return thread_.get(); }

 private:
  std::unique_ptr<Thread> thread_;
  std::shared_ptr<State> state_;
  const char* case_name_;
  std::shared_ptr<TeardownDeadline> deadline_;
  bool ended_ = false;
};

// A never-suspended counter on a plain std::thread (not rex::thread, so it does
// not depend on the code under test). It runs from construction to destruction,
// and the destructor stops and joins it, so every exit path joins it.
class Sibling {
 public:
  Sibling() : thread_([this] {
      while (!stop_.load(std::memory_order_relaxed)) {
        counter_.fetch_add(1, std::memory_order_relaxed);
      }
    }) {}
  Sibling(const Sibling&) = delete;
  Sibling& operator=(const Sibling&) = delete;
  ~Sibling() {
    stop_.store(true);
    thread_.join();
  }

  uint64_t count() const { return counter_.load(); }

 private:
  std::atomic<uint64_t> counter_{0};
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// The readings of one StaysStill window: the worker's counter and the sibling's,
// each read at the window's start and end.
struct Window {
  uint64_t first;
  uint64_t second;
  uint64_t sibling_first;
  uint64_t sibling_second;
};

// Reads the counter 50 ms after the call (so that a Suspend's signal has
// landed) and again 200 ms later, with a Sibling counting through the window.
// Raises nothing, so the sibling is joined before any check runs.
Window ReadWindow(const std::atomic<uint64_t>& counter) {
  Sibling sibling;
  std::this_thread::sleep_for(50ms);
  Window w{};
  w.first = counter.load();
  w.sibling_first = sibling.count();
  std::this_thread::sleep_for(200ms);
  w.second = counter.load();
  w.sibling_second = sibling.count();
  return w;
}

// The counter does not move over a 200 ms window. Both readings are printed on
// a failure. If the never-suspended sibling did not move in the same window,
// the window was starved: it proves nothing, and the check fails rather than
// passes. A macro, so a failure reports the calling line.
#define REQUIRE_STAYS_STILL(counter)                                                         \
  do {                                                                                       \
    const Window window_ = ReadWindow(counter);                                              \
    CAPTURE(window_.first, window_.second, window_.sibling_first, window_.sibling_second);   \
    if (window_.sibling_second == window_.sibling_first) {                                   \
      FAIL("window starved: the never-suspended sibling thread did not move in the 200 ms " \
           "window, so the window proves nothing");                                          \
    }                                                                                        \
    REQUIRE(window_.first == window_.second);                                                \
  } while (false)

// True when the counter moves within the given time, polled every 5 ms.
bool MovesWithin(const std::atomic<uint64_t>& counter, std::chrono::milliseconds limit) {
  const uint64_t start = counter.load();
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (counter.load() != start) {
      return true;
    }
    std::this_thread::sleep_for(5ms);
  }
  return counter.load() != start;
}

// Polls a flag every 5 ms until it is set or the time runs out.
bool BecomesTrue(const std::atomic<bool>& flag, std::chrono::milliseconds limit) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (flag.load()) {
      return true;
    }
    std::this_thread::sleep_for(5ms);
  }
  return flag.load();
}

std::unique_ptr<Thread> CreateCounting(bool create_suspended, std::shared_ptr<State> s) {
  Thread::CreationParameters params;
  params.create_suspended = create_suspended;
  return Thread::Create(params, [s] {
    while (!s->stop) {
      s->counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
}

// One Suspend or Resume, run under FinishesWithin.
enum class Op { kSuspend, kResume };

struct Call {
  bool finished;      // the call returned within the limit
  bool result;        // its return value (false when it did not finish)
  uint32_t previous;  // what it wrote to out_previous_suspend_count
};

// out_previous_suspend_count starts at a value no call here can report, so a
// call that leaves it unwritten shows as 99.
constexpr uint32_t kUnwritten = 99;

Call CallWithin(Thread* thread, Op op, std::chrono::milliseconds limit = 2000ms) {
  auto result = std::make_shared<std::atomic<bool>>(false);
  auto previous = std::make_shared<std::atomic<uint32_t>>(kUnwritten);
  const bool finished = FinishesWithin(limit, [thread, op, result, previous] {
    uint32_t p = kUnwritten;
    const bool r = op == Op::kSuspend ? thread->Suspend(&p) : thread->Resume(&p);
    previous->store(p);
    result->store(r);
  });
  return Call{finished, finished && result->load(), previous->load()};
}

Call SuspendWithin(Thread* thread) { return CallWithin(thread, Op::kSuspend); }
Call ResumeWithin(Thread* thread) { return CallWithin(thread, Op::kResume); }

struct WaitCall {
  bool finished;  // Wait returned within the limit
  bool success;   // it returned kSuccess
};

// rex::thread::Wait(handle, false, timeout) under FinishesWithin. handle is the
// raw Thread* of a Running guard or a shared_ptr to an Event or Semaphore.
template <typename Handle>
WaitCall WaitWithin(Handle handle, std::chrono::milliseconds limit,
                    std::chrono::milliseconds timeout = std::chrono::milliseconds::max()) {
  auto success = std::make_shared<std::atomic<bool>>(false);
  const bool finished = FinishesWithin(limit, [handle, timeout, success] {
    success->store(rex::thread::Wait(&*handle, false, timeout) == WaitResult::kSuccess);
  });
  return WaitCall{finished, finished && success->load()};
}

// Set() of an Event under FinishesWithin.
bool SetWithin(std::shared_ptr<Event> ev, std::chrono::milliseconds limit = 2000ms) {
  return FinishesWithin(limit, [ev] { ev->Set(); });
}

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

TEST_CASE("created suspended: Suspend from another thread pauses it", "[thread]") {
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

TEST_CASE("created suspended: self-Suspend pauses it", "[thread]") {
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

TEST_CASE("created running: Suspend pauses it (control)", "[thread]") {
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

TEST_CASE("Suspend during the start wait does not strand the thread", "[thread]") {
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

TEST_CASE("64 threads created suspended and resumed at once all start", "[thread]") {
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
TEST_CASE("Terminate of a thread suspended from another thread ends it", "[thread]") {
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
    rex::thread::Wait(ev.get(), false);
    while (!s->stop) {
      s->counter.fetch_add(1, std::memory_order_relaxed);
    }
  });
  REQUIRE(created);
  Running thread(std::move(created), s, "J two pauses inside a Wait");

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
// outside the wait, so another thread can take the object first.
TEST_CASE("a paused waiter does not take its object", "[thread][lt23-M]") {
  std::shared_ptr<Event> ev = Event::CreateAutoResetEvent(false);
  REQUIRE(ev);
  CheckPausedWaiterDoesNotTake(ev, [ev] { ev->Set(); }, "M paused waiter, auto-reset Event");

  std::shared_ptr<Semaphore> sem = Semaphore::Create(0, 1);
  REQUIRE(sem);
  CheckPausedWaiterDoesNotTake(sem, [sem] { sem->Release(1, nullptr); },
                               "M paused waiter, Semaphore(0, 1)");
}
