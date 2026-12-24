/**
 * @file        tests/unit/hid/pad_refresher_test.cpp
 * @brief       The pad thread's work between its refresh rounds
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <atomic>
#include <chrono>
#include <thread>

#include <rex/hid/pad_refresher.h>
#include "rex_test.h"

namespace {

using rex::hid::PadRefresher;
using std::chrono::milliseconds;
using std::chrono::seconds;

template <typename Condition>
bool WaitUntil(Condition condition) {
  const auto start = std::chrono::steady_clock::now();
  while (!condition()) {
    if (std::chrono::steady_clock::now() - start > seconds(10)) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

REX_TEST_CASE("a nudge runs the work between rounds without a round", "[hid][refresher]") {
  std::atomic<int> work{0};
  std::atomic<int> done{0};
  PadRefresher::Options options;
  options.refresh = [] {};
  options.between_rounds = [&] { done += work.exchange(0); };
  PadRefresher refresher(std::move(options));
  REQUIRE(refresher.running());
  for (int i = 1; i <= 200; ++i) {
    ++work;
    refresher.Nudge();
    // None is lost, also not one that comes while the thread is on its way to sleep.
    REQUIRE(WaitUntil([&] { return done == i; }));
  }
  CHECK(refresher.counts().rounds == 0);
}

REX_TEST_CASE("a read does not wait for the work after its round", "[hid][refresher]") {
  std::atomic<bool> release{false};
  std::atomic<int> started{0};
  std::atomic<bool> hold{false};
  PadRefresher::Options options;
  options.refresh = [] {};
  options.between_rounds = [&] {
    if (hold) {
      ++started;
      while (!release) {
        std::this_thread::yield();
      }
    }
  };
  PadRefresher refresher(std::move(options));
  REQUIRE(refresher.running());
  hold = true;
  CHECK(refresher.RefreshAndWait(seconds(10), false) == PadRefresher::Result::kFresh);
  CHECK(WaitUntil([&] { return started == 1; }));
  CHECK(refresher.counts().rounds == 1);
  release = true;
}

REX_TEST_CASE("reads that never pause leave room for the work between rounds", "[hid][refresher]") {
  std::atomic<int> work_done{0};
  std::atomic<int> rounds{0};
  PadRefresher* self = nullptr;
  std::atomic<bool> ready{false};
  PadRefresher::Options options;
  // A pad so slow that the next read has asked before the round ends.
  options.refresh = [&] {
    while (!ready) {
      std::this_thread::yield();
    }
    if (++rounds < 50) {
      std::thread([&] { (void)self->RefreshAndWait(milliseconds(0), false); }).join();
    }
  };
  options.between_rounds = [&] {
    if (rounds > 0 && rounds < 40) {
      ++work_done;
    }
  };
  PadRefresher refresher(std::move(options));
  REQUIRE(refresher.running());
  self = &refresher;
  ready = true;
  (void)refresher.RefreshAndWait(milliseconds(0), false);
  CHECK(WaitUntil([&] { return rounds == 50; }));
  CHECK(work_done > 0);
}
