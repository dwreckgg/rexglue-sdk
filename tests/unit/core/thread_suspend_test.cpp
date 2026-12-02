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

// Ends one worker on every exit path of a test case, a failed REQUIRE included:
// sets stop, resumes until the suspend count is zero, then waits for the thread.
// A thread that does not end in time is leaked, never destroyed, because
// destroying it while it runs would free state the thread still uses.
class Running {
 public:
  Running(std::unique_ptr<Thread> thread, std::shared_ptr<State> state, const char* case_name)
      : thread_(std::move(thread)), state_(std::move(state)), case_name_(case_name) {}
  Running(const Running&) = delete;
  Running& operator=(const Running&) = delete;
  Running(Running&&) = default;

  ~Running() {
    if (!thread_) {
      return;
    }
    state_->stop.store(true);
    for (int i = 0; i < 8; ++i) {
      if (!thread_->Resume()) {
        break;
      }
    }
    if (rex::thread::Wait(thread_.get(), false, 5000ms) != WaitResult::kSuccess) {
      std::printf("thread_suspend_test: %s: a thread did not end within 5 s; leaked\n",
                  case_name_);
      std::fflush(stdout);
      thread_.release();
    }
  }

  Thread* get() const { return thread_.get(); }
  Thread* operator->() const { return thread_.get(); }

 private:
  std::unique_ptr<Thread> thread_;
  std::shared_ptr<State> state_;
  const char* case_name_;
};

// True when the counter does not move over 200 ms, read 50 ms after the call
// so that a Suspend's signal has landed.
bool StaysStill(const std::atomic<uint64_t>& counter) {
  std::this_thread::sleep_for(50ms);
  const uint64_t first = counter.load();
  std::this_thread::sleep_for(200ms);
  const uint64_t second = counter.load();
  return first == second;
}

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
    REQUIRE(StaysStill(s->counter));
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
  REQUIRE(StaysStill(s->counter));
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
  REQUIRE(StaysStill(s->counter));
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}

TEST_CASE("64 threads created suspended and resumed at once all start", "[thread]") {
  auto s = std::make_shared<State>();
  std::vector<Running> threads;
  threads.reserve(kManyThreads);
  for (size_t i = 0; i < kManyThreads; ++i) {
    Thread::CreationParameters params;
    params.create_suspended = true;
    auto created = Thread::Create(params, [s, i] { s->started[i] = true; });
    REQUIRE(created);
    threads.emplace_back(std::move(created), s, "D 64 threads created suspended");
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
