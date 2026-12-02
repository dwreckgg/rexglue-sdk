/**
 * @file        tests/unit/kernel/overlapped_test.cpp
 * @brief       Overlapped request completion
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>

#include <rex/kernel/title_runtime.h>
#include <rex/kernel/thread_registry.h>
#include <rex/kernel/types/io.h>
#include <rex/netplay/lockstep.h>

#include "kernel_fixture.h"
#include "kernel/title_state.h"

using rex::kernel::XOVERLAPPED;
using rex::test::Caller;
using rex::test::KernelFixture;

REX_TEST_CASE("Complete writes the result, the extended error and the length", "[kernel]") {
  KernelFixture fixture;
  fixture.RunOnGuestThread([](Caller& c) {
    const u32 overlapped = c.Alloc(sizeof(XOVERLAPPED));
    StateOf(c.GetRuntime())
        .GetOverlappedDispatcher()
        .Complete(overlapped,
                  {.result = rex::kernel::X_ERROR_SUCCESS, .extended_error = 5, .length = 64});
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, result)) == rex::kernel::X_ERROR_SUCCESS);
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, length)) == 64);
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, extended_error)) == 5);
  });
}

namespace {

template <typename Ready>
void SpinUntil(Ready ready) {
  constexpr u32 kSpins = 256;
  u32 spins = 0;
  while (!ready()) {
    if (++spins == kSpins) {
      spins = 0;
      std::this_thread::yield();
    }
  }
}

}  // namespace

REX_TEST_CASE("Complete derives the extended error and the length from a failure", "[kernel]") {
  KernelFixture fixture;
  fixture.RunOnGuestThread([](Caller& c) {
    const u32 overlapped = c.Alloc(sizeof(XOVERLAPPED));
    StateOf(c.GetRuntime())
        .GetOverlappedDispatcher()
        .Complete(overlapped, {.result = rex::kernel::X_ERROR_NO_SUCH_USER});
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, result)) ==
            rex::kernel::X_ERROR_NO_SUCH_USER);
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, length)) == 0xFFFFFFFF);
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, extended_error)) ==
            rex::kernel::X_ERROR_NO_SUCH_USER);
  });
}

REX_TEST_CASE("CompleteDeferred writes an explicit length on a failure", "[kernel]") {
  KernelFixture fixture;
  fixture.RunOnGuestThread([](Caller& c) {
    const u32 overlapped = c.Alloc(sizeof(XOVERLAPPED));
    StateOf(c.GetRuntime()).GetOverlappedDispatcher().CompleteDeferred(overlapped, [] {
      return rex::kernel::CompletionOptions{.result = rex::kernel::X_ERROR_FUNCTION_FAILED,
                                            .length = 0};
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (c.LoadAcquire32(overlapped + offsetof(XOVERLAPPED, result)) ==
               rex::kernel::X_ERROR_IO_PENDING &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(c.LoadAcquire32(overlapped + offsetof(XOVERLAPPED, result)) ==
            rex::kernel::X_ERROR_FUNCTION_FAILED);
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, length)) == 0);
    REQUIRE(c.Load32(overlapped + offsetof(XOVERLAPPED, extended_error)) ==
            rex::kernel::X_ERROR_FUNCTION_FAILED);
  });
}

REX_TEST_CASE("XamGetOverlappedResult sees the event set once the result is complete", "[kernel]") {
  constexpr u32 kRounds = 20000;
  constexpr u32 kQuit = 0xFFFFFFFF;
  KernelFixture fixture;
  fixture.RunOnGuestThread([](Caller& c) {
    const u32 handle_ptr = c.Alloc(4);
    REQUIRE(c.Kernel("NtCreateEvent", {handle_ptr, 0, 0, 0}) == 0);
    const u32 event = c.Load32(handle_ptr);
    const u32 overlapped = c.Alloc(sizeof(XOVERLAPPED));
    const u32 length = c.Alloc(4);
    const u32 poll = c.AllocQuad(0);
    c.Store32(overlapped + offsetof(XOVERLAPPED, event), event);

    std::atomic<u32> go{0};
    std::atomic<u32> completed{0};
    const u32 completer = c.Spawn([&](Caller& s) {
      u32 seen = 0;
      for (;;) {
        SpinUntil([&] { return go.load(std::memory_order_acquire) != seen; });
        const u32 round = go.load(std::memory_order_acquire);
        if (round == kQuit) {
          return;
        }
        seen = round;
        s.XAM("XMsgCompleteIORequest", {overlapped, 0, 0, 8});
        completed.store(round, std::memory_order_release);
      }
    });

    u32 wrong = 0;
    u32 unset = 0;
    for (u32 round = 1; round <= kRounds; ++round) {
      c.Store32(overlapped + offsetof(XOVERLAPPED, result), rex::kernel::X_ERROR_IO_PENDING);
      c.Kernel("NtClearEvent", {event});
      go.store(round, std::memory_order_release);
      SpinUntil([&] {
        return c.LoadAcquire32(overlapped + offsetof(XOVERLAPPED, result)) !=
               rex::kernel::X_ERROR_IO_PENDING;
      });
      if (c.XAM("XamGetOverlappedResult", {overlapped, length, 0}) != 0) {
        ++wrong;
      }
      if (c.Kernel("NtWaitForSingleObjectEx", {event, 1, 0, poll}) != 0) {
        ++unset;
      }
      while (completed.load(std::memory_order_acquire) != round) {
        std::this_thread::yield();
      }
    }
    go.store(kQuit, std::memory_order_release);
    Join(c, completer);
    CHECK(wrong == 0);
    CHECK(unset == 0);
  });
}

namespace {

struct InlineOff {
  ~InlineOff() { rex_overlapped_inline(0); }
};

/** The steps of a deferred completion in order, each with whether it ran on the calling thread. */
struct DeferredSteps {
  std::atomic<u32> count{0};
  std::atomic<bool> own_thread{true};
  std::array<std::atomic<char>, 3> order{};

  void Add(char step, std::thread::id caller) {
    if (std::this_thread::get_id() != caller) {
      own_thread = false;
    }
    if (const u32 index = count.fetch_add(1); index < order.size()) {
      order[index] = step;
    }
  }
};

void DeferSteps(Caller& c, u32 overlapped, DeferredSteps& steps) {
  const std::thread::id caller = std::this_thread::get_id();
  StateOf(c.GetRuntime())
      .GetOverlappedDispatcher()
      .CompleteDeferred(
          overlapped,
          [&steps, caller] {
            steps.Add('w', caller);
            return rex::kernel::CompletionOptions{.result = rex::kernel::X_ERROR_SUCCESS,
                                                  .length = 64};
          },
          [&steps, caller] { steps.Add('<', caller); },
          [&steps, caller] { steps.Add('>', caller); });
}

}  // namespace

// Red when the completion runs inline with the switch off.
REX_TEST_CASE("CompleteDeferred completes on the dispatch thread by default",
              "[kernel][lockstep]") {
  KernelFixture fixture;
  DeferredSteps steps;
  fixture.RunOnGuestThread([&steps](Caller& c) {
    const u32 overlapped = c.Alloc(sizeof(XOVERLAPPED));
    CHECK_FALSE(StateOf(c.GetRuntime()).GetOverlappedDispatcher().IsInline());
    DeferSteps(c, overlapped, steps);
    // The 100 ms delay comes before the work.
    CHECK(c.LoadAcquire32(overlapped + offsetof(XOVERLAPPED, result)) ==
          rex::kernel::X_ERROR_IO_PENDING);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (steps.count.load() < 3 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(steps.count.load() == 3);
    CHECK_FALSE(steps.own_thread.load());
  });
}

// Red when the work is still queued to the dispatch thread, or when the inline path sleeps.
REX_TEST_CASE("CompleteDeferred completes on the calling thread with rex_overlapped_inline",
              "[kernel][lockstep]") {
  KernelFixture fixture;
  InlineOff off;
  fixture.RunOnGuestThread([](Caller& c) {
    rex_overlapped_inline(1);
    CHECK(StateOf(c.GetRuntime()).GetOverlappedDispatcher().IsInline());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
      const u32 overlapped = c.Alloc(sizeof(XOVERLAPPED));
      DeferredSteps steps;
      DeferSteps(c, overlapped, steps);
      const u32 done = steps.count.load();
      CHECK(done == 3);
      CHECK(steps.own_thread.load());
      CHECK(steps.order[0].load() == '<');
      CHECK(steps.order[1].load() == 'w');
      CHECK(steps.order[2].load() == '>');
      CHECK(c.Load32(overlapped + offsetof(XOVERLAPPED, result)) == rex::kernel::X_ERROR_SUCCESS);
      CHECK(c.Load32(overlapped + offsetof(XOVERLAPPED, length)) == 64);
      CHECKED_ELSE(done == 3) {
        // The queued steps would outlive the body.
        std::this_thread::sleep_for(std::chrono::seconds(1));
        return;
      }
    }
    // Ten delays of 100 ms take 1000 ms.
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(900));
  });
}
