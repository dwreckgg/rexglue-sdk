/**
 * @file        hid/pad_refresher.h
 * @brief       Dedicated thread that refreshes gamepads on request
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     Header-only, standard library only (no SDL, no other rex header), so both
 *              rexhid-sdl3 and standalone host tests can include it directly.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define REX_PAD_REFRESHER_RELAX() _mm_pause()
#else
#define REX_PAD_REFRESHER_RELAX() ((void)0)
#endif

namespace rex::hid {

class PadRefresher {
 public:
  enum class Result : uint8_t {
    kFresh,     /**< A round that began after this call has ended. */
    kRecent,    /**< A round ended less than recent_us ago: no new round. */
    kTimedOut,  /**< The round did not end within the limit. */
    kSkipped,   /**< Rounds are slow (a caller timed out): requested, no wait. */
    kStopped,   /**< No thread (start_thread false, no refresh fn, failed start), or Stop(). */
  };

  struct Counts {
    uint64_t rounds;
    uint64_t fresh;
    uint64_t recent;
    uint64_t timed_out;
    uint64_t skipped;
    uint64_t stopped;
    int64_t longest_round_us;
    int64_t round_us_sum;
    int64_t longest_start_delay_us;
  };

  static constexpr int64_t kLongMeanRoundUs = 500;
  static constexpr uint64_t kLongMeanMinRounds = 1000;

  struct RoundCost {
    int64_t mean_us;
    bool warn;
  };

  static RoundCost RoundCostOf(const Counts& counts) {
    RoundCost cost{0, false};
    if (counts.rounds) {
      cost.mean_us = counts.round_us_sum / static_cast<int64_t>(counts.rounds);
    }
    cost.warn = counts.rounds >= kLongMeanMinRounds && cost.mean_us > kLongMeanRoundUs;
    return cost;
  }

  struct Options {
    std::function<void()> refresh;
    /** Other work of the thread, run after a round has been reported and after Nudge(). */
    std::function<void()> between_rounds;
    std::function<void()> thread_setup;
    std::function<int64_t()> now_us;
    int64_t recent_us = 1000;
    int64_t spin_us = 300;
    std::function<void()> yield;
    std::function<void()> after_request;
    std::function<void()> after_noted;
    std::function<void()> at_deadline;
    bool start_thread = true;
  };

  explicit PadRefresher(Options options) : options_(std::move(options)) {
    if (!options_.start_thread || !options_.refresh) {
      return;
    }
    try {
      thread_ = std::thread([this] { ThreadMain(); });
      started_ = true;
    } catch (const std::system_error&) {
      // No thread: running() stays false and every call returns kStopped.
    }
  }

  ~PadRefresher() { Stop(); }

  PadRefresher(const PadRefresher&) = delete;
  PadRefresher& operator=(const PadRefresher&) = delete;

  bool running() const { return started_ && !stopped_.load(std::memory_order_acquire); }

  /**
   * Requests a refresh round and waits up to limit. Never runs refresh on the calling thread.
   * When allow_recent is false, bypasses the recent_us coalescing check and requests a fresh round.
   */
  Result RefreshAndWait(std::chrono::microseconds limit, bool allow_recent = true) {
    if (!running()) {
      ++stopped_count_;
      return Result::kStopped;
    }
    if (allow_recent && rounds_.load(std::memory_order_acquire) != 0 &&
        NowUs() - last_end_us_.load(std::memory_order_acquire) < options_.recent_us) {
      ++recent_;
      return Result::kRecent;
    }
    const bool slow = slow_.load(std::memory_order_acquire);
    const int64_t asked_us = SteadyUs();
    request_us_.store(asked_us);
    if (slow) {
      slow_request_us_.store(asked_us);
    }
    const uint64_t mine = requested_.fetch_add(1) + 1;
    wake_.fetch_add(1);
    wake_.notify_one();
    if (options_.after_request) {
      options_.after_request();
    }

    if (slow) {
      ++skipped_;
      return Result::kSkipped;
    }

    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + limit;
    const auto spin_end = start + std::chrono::microseconds(options_.spin_us);
    for (;;) {
      if (done_.load(std::memory_order_acquire) >= mine) {
        ++fresh_;
        return Result::kFresh;
      }
      if (stopped_.load(std::memory_order_acquire)) {
        ++stopped_count_;
        return Result::kStopped;
      }
      if (slow_.load(std::memory_order_acquire)) {
        ++skipped_;
        return Result::kSkipped;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (options_.at_deadline) {
          options_.at_deadline();
        }
        if (done_.load(std::memory_order_acquire) >= mine) {
          ++fresh_;
          return Result::kFresh;
        }
        slow_limit_us_.store(limit.count(), std::memory_order_release);
        slow_.store(true, std::memory_order_release);
        ++timed_out_;
        return Result::kTimedOut;
      }
      if (now < spin_end) {
        REX_PAD_REFRESHER_RELAX();
      } else if (options_.yield) {
        options_.yield();
      } else {
        std::this_thread::yield();
      }
    }
  }

  /** Wakes the thread for between_rounds, without a round and without a wait. */
  void Nudge() {
    wake_.fetch_add(1);
    wake_.notify_one();
  }

  void Stop() {
    stopped_.store(true);
    wake_.fetch_add(1);
    wake_.notify_all();
    std::lock_guard<std::mutex> lock(join_mutex_);
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  Counts counts() const {
    Counts c{};
    c.rounds = rounds_.load(std::memory_order_acquire);
    c.fresh = fresh_.load(std::memory_order_acquire);
    c.recent = recent_.load(std::memory_order_acquire);
    c.timed_out = timed_out_.load(std::memory_order_acquire);
    c.skipped = skipped_.load(std::memory_order_acquire);
    c.stopped = stopped_count_.load(std::memory_order_acquire);
    c.longest_round_us = longest_round_us_.load(std::memory_order_acquire);
    c.round_us_sum = round_us_sum_.load(std::memory_order_acquire);
    c.longest_start_delay_us = longest_start_delay_us_.load(std::memory_order_acquire);
    return c;
  }

  int64_t longest_round_us() const { return longest_round_us_.load(std::memory_order_acquire); }
  int64_t last_round_begin_us() const { return last_begin_us_.load(std::memory_order_acquire); }
  int64_t last_round_end_us() const { return last_end_us_.load(std::memory_order_acquire); }

 private:
  static int64_t SteadyUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  int64_t NowUs() const {
    if (options_.now_us) {
      return options_.now_us();
    }
    return SteadyUs();
  }

  void ThreadMain() {
    if (options_.thread_setup) {
      options_.thread_setup();
    }
    uint64_t served = 0;
    for (;;) {
      const uint32_t woken = wake_.load();
      if (stopped_.load(std::memory_order_acquire)) {
        return;
      }
      const uint64_t noted = requested_.load();
      const int64_t asked_us = request_us_.load();
      const int64_t asked_slow_us = slow_request_us_.load();
      if (options_.after_noted) {
        options_.after_noted();
      }
      if (noted == served) {
        if (options_.between_rounds) {
          options_.between_rounds();
        }
        wake_.wait(woken);
        continue;
      }
      const int64_t begin = NowUs();
      const int64_t t0 = SteadyUs();
      options_.refresh();
      const int64_t t1 = SteadyUs();
      const int64_t end = NowUs();
      const int64_t took_us = t1 - t0;
      if (took_us > longest_round_us_.load(std::memory_order_relaxed)) {
        longest_round_us_.store(took_us, std::memory_order_release);
      }
      round_us_sum_.store(round_us_sum_.load(std::memory_order_relaxed) + took_us,
                          std::memory_order_release);
      const int64_t start_delay_us = t0 - asked_us;
      if (start_delay_us > longest_start_delay_us_.load(std::memory_order_relaxed)) {
        longest_start_delay_us_.store(start_delay_us, std::memory_order_release);
      }
      if (slow_.load(std::memory_order_acquire) &&
          (t1 - asked_slow_us) * 2 < slow_limit_us_.load(std::memory_order_acquire)) {
        slow_.store(false, std::memory_order_release);
      }
      last_begin_us_.store(begin);
      last_end_us_.store(end);
      rounds_.fetch_add(1);
      done_.store(noted);
      served = noted;
      if (options_.between_rounds) {
        options_.between_rounds();
      }
    }
  }

  Options options_;
  bool started_ = false;
  std::atomic<bool> stopped_{false};

  std::atomic<uint64_t> requested_{0};
  std::atomic<uint64_t> done_{0};
  std::atomic<uint32_t> wake_{0};
  std::atomic<bool> slow_{false};
  std::atomic<int64_t> slow_limit_us_{0};
  std::atomic<int64_t> slow_request_us_{0};

  std::atomic<int64_t> request_us_{0};

  std::atomic<uint64_t> rounds_{0};
  std::atomic<int64_t> last_begin_us_{0};
  std::atomic<int64_t> last_end_us_{0};
  std::atomic<int64_t> longest_round_us_{0};
  std::atomic<int64_t> round_us_sum_{0};
  std::atomic<int64_t> longest_start_delay_us_{0};

  std::atomic<uint64_t> fresh_{0};
  std::atomic<uint64_t> recent_{0};
  std::atomic<uint64_t> timed_out_{0};
  std::atomic<uint64_t> skipped_{0};
  std::atomic<uint64_t> stopped_count_{0};

  std::mutex join_mutex_;
  std::thread thread_;
};

}  // namespace rex::hid

#undef REX_PAD_REFRESHER_RELAX
