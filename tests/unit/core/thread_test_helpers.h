/**
 * @file        tests/unit/core/thread_test_helpers.h
 * @brief       Test-only helpers shared by the thread Suspend/Resume tests
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// Shared by thread_suspend_test.cpp (every platform) and
// thread_pause_region_test.cpp (POSIX only), so it stays portable. Everything
// sits in an anonymous namespace: each translation unit that includes it gets
// its own copy, with internal linkage.

#pragma once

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
inline bool FinishesWithin(std::chrono::milliseconds limit, std::function<void()> fn) {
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
inline Window ReadWindow(const std::atomic<uint64_t>& counter) {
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
inline bool MovesWithin(const std::atomic<uint64_t>& counter, std::chrono::milliseconds limit) {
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
inline bool BecomesTrue(const std::atomic<bool>& flag, std::chrono::milliseconds limit) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (flag.load()) {
      return true;
    }
    std::this_thread::sleep_for(5ms);
  }
  return flag.load();
}

inline std::unique_ptr<Thread> CreateCounting(bool create_suspended, std::shared_ptr<State> s) {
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

inline Call CallWithin(Thread* thread, Op op, std::chrono::milliseconds limit = 2000ms) {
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

inline Call SuspendWithin(Thread* thread) { return CallWithin(thread, Op::kSuspend); }
inline Call ResumeWithin(Thread* thread) { return CallWithin(thread, Op::kResume); }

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
inline bool SetWithin(std::shared_ptr<Event> ev, std::chrono::milliseconds limit = 2000ms) {
  return FinishesWithin(limit, [ev] { ev->Set(); });
}

}  // namespace
