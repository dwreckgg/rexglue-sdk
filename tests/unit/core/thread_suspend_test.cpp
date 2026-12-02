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
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <rex/thread.h>

using rex::thread::Thread;
using rex::thread::WaitResult;
using namespace std::chrono_literals;

namespace {

constexpr size_t kManyThreads = 64;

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
// destroying it while it runs would free state the thread still uses.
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
    for (int i = 0; i < 8; ++i) {
      if (!thread_->Resume()) {
        break;
      }
    }
    if (rex::thread::Wait(thread_.get(), false, deadline_->Remaining()) != WaitResult::kSuccess) {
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
