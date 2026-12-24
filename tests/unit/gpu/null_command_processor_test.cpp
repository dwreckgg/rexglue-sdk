/**
 * @file        tests/unit/gpu/null_command_processor_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <string_view>
#include <thread>

#include <rex/platform/sync.h>

#include "fake_driver_context.h"
#include "fake_title_context.h"
#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/null/null_xenos_graphics_driver.h"
#include "test_memory.h"

namespace {

struct Fixture {
  Fixture() { rex::test::ReleaseTestMemory(); }
  ~Fixture() { rex::test::ReleaseTestMemory(); }
};

struct ParkCounts {
  std::atomic<int> parks{0};
  std::atomic<int> longest_ms{0};
  /** A park took the signal of the event that a kick sets. */
  std::atomic<bool> took_the_kick{false};
};

/** Draws nothing and counts how its worker parks on an empty ring. */
class ParkingCommandProcessor final : public rex::gpu::CommandProcessor {
 public:
  ParkingCommandProcessor(ParkCounts& counts, rex::gpu::XenosGraphicsDriverBase* driver,
                          const rex::TitleInfo& info, rex::IPhysicalMemory& memory,
                          rex::IPhysicalWriteWatch& watch, rex::IGuestInterrupts& interrupts)
      : CommandProcessor(driver, info, memory, watch, interrupts), counts_(counts) {}

  bool IssueSwap(rex::u32, rex::u32, rex::u32) override { return false; }

 protected:
  bool SetupContext() override { return true; }
  void ShutdownContext() override {}
  rex::gpu::Shader* LoadShader(rex::xenos::ShaderType, rex::u32, const rex::u32*,
                               rex::u32) override {
    return nullptr;
  }
  bool IssueDraw(rex::xenos::PrimitiveType, rex::u32, IndexBuffer*, bool) override {
    return true;
  }
  bool IssueCopy() override { return true; }
  void WaitForWork(std::chrono::milliseconds timeout) override {
    ++counts_.parks;
    if (timeout.count() > counts_.longest_ms) {
      counts_.longest_ms = static_cast<int>(timeout.count());
    }
    if (!counts_.took_the_kick) {
      constexpr auto kNoTime = std::chrono::milliseconds(0);
      write_ptr_index_event_->Set();
      CommandProcessor::WaitForWork(kNoTime);
      // A vblank can set the event again in between, then the next park looks once more.
      counts_.took_the_kick = rex::platform::Wait(write_ptr_index_event_.get(), false, kNoTime) ==
                              rex::platform::WaitResult::kTimeout;
    }
    CommandProcessor::WaitForWork(timeout);
  }

 private:
  ParkCounts& counts_;
};

class ParkingDriver final : public rex::gpu::XenosGraphicsDriverBase {
 public:
  std::string_view GetName() const override { return "parking"; }
  rex::Result<void> SetSurface(const rex::NativeWindow&) override { return rex::Ok(); }
  ParkCounts counts;

 protected:
  void CreateProvider(bool) override {}

 private:
  std::unique_ptr<rex::gpu::CommandProcessor> CreateCommandProcessor() override {
    return std::make_unique<ParkingCommandProcessor>(counts, this, title_info_, *physical_memory_,
                                                     *write_watch_, *guest_interrupts_);
  }
};

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "Shutdown stops vblanks before the command processor goes away",
                     "[gpu]") {
  for (rex::u32 cycle = 0; cycle < 10; ++cycle) {
    rex::test::FakeTitleContext title(rex::test::GetTestMemory());
    rex::test::FakeDriverContext context;
    rex::gpu::null::NullXenosGraphicsDriver driver;
    REQUIRE(driver.Initialize(context));
    REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    driver.DetachTitle();
    driver.Shutdown();
  }
}

REX_TEST_CASE_METHOD(Fixture, "The command processor shuts down promptly while it waits idle",
                     "[gpu]") {
  constexpr auto kIdleTime = std::chrono::milliseconds(200);
  constexpr auto kShutdownBound = std::chrono::seconds(2);

  rex::test::FakeTitleContext title(rex::test::GetTestMemory());
  rex::test::FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  std::this_thread::sleep_for(kIdleTime);
  const auto start = std::chrono::steady_clock::now();
  driver.DetachTitle();
  CHECK(std::chrono::steady_clock::now() - start < kShutdownBound);
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "The worker parks on an empty ring through WaitForWork", "[gpu]") {
  rex::test::FakeTitleContext title(rex::test::GetTestMemory());
  rex::test::FakeDriverContext context;
  ParkingDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  const auto within_two_seconds = [](auto&& condition) {
    const auto start = std::chrono::steady_clock::now();
    while (!condition()) {
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(2)) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
  };
  CHECK(within_two_seconds([&] { return driver.counts.parks >= 3; }));
  CHECK(driver.counts.longest_ms == 5);
  CHECK(within_two_seconds([&] { return driver.counts.took_the_kick.load(); }));
  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "Enabling the read pointer write back stores the read pointer",
                     "[gpu]") {
  constexpr rex::u32 kWriteBackAddress = 0x100;
  constexpr auto kStoreBound = std::chrono::seconds(2);

  rex::test::FakeTitleContext title(rex::test::GetTestMemory());
  rex::test::FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  driver.EnableReadPointerWriteBack(kWriteBackAddress, 6);

  const auto start = std::chrono::steady_clock::now();
  bool stored = false;
  while (!stored && std::chrono::steady_clock::now() - start < kStoreBound) {
    for (const auto& store : title.GetStores()) {
      stored = stored || store.address == kWriteBackAddress;
    }
    if (!stored) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  CHECK(stored);
  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "WaitForGuestWriteProgress does not lose concurrent NoteGuestWrite wakeups",
                     "[gpu]") {
  rex::test::FakeTitleContext title(rex::test::GetTestMemory());
  rex::test::FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  constexpr int kRounds = 400;
  std::atomic<bool> stop{false};
  std::atomic<int> timeouts{0};
  // Drive rapid guest writes via EnableReadPointerWriteBack / WriteRegister on another thread,
  // or directly test WaitForGuestWriteProgress via driver's title control interface.
  // Trigger guest writes from the CP thread by toggling read-pointer writeback.
  std::thread waiter([&] {
    for (int i = 0; i < kRounds && !stop.load(std::memory_order_relaxed); ++i) {
      const rex::u32 seen = driver.GetGuestWriteProgress();
      if (!driver.WaitForGuestWriteProgress(seen, 50000 /* 50 ms */)) {
        timeouts.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });
  for (int i = 0; i < kRounds * 4; ++i) {
    driver.EnableReadPointerWriteBack(0x100, 6);
    std::this_thread::yield();
  }
  stop.store(true, std::memory_order_relaxed);
  waiter.join();
  CHECK(timeouts.load() == 0);

  driver.DetachTitle();
  driver.Shutdown();
}
