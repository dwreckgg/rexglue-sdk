/**
 * @file        tests/unit/gpu/xenos_base_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <atomic>
#include <chrono>
#include <initializer_list>
#include <thread>
#include <utility>
#include <vector>

#include <rex/logging/log_category.h>
#include <rex/xenos/register.h>
#include <rex/xenos/format.h>
#include <rex/xenos/packet.h>

#include "fake_driver_context.h"
#include "fake_title_context.h"
#include "gpu/xenos/null/null_xenos_graphics_driver.h"
#include "gpu/xenos/pipeline/texture/cache.h"
#include "gpu/xenos/shared_memory.h"
#include "test_memory.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>

namespace {

using rex::test::FakeDriverContext;
using rex::test::FakeTitleContext;

struct Fixture {
  Fixture() { rex::test::ReleaseTestMemory(); }
  ~Fixture() { rex::test::ReleaseTestMemory(); }
};

constexpr rex::u32 kWritePointerRegister = 0x01C5;

void Put(rex::kernel::GuestAddressSpace& memory, rex::u32 physical, rex::u32 value) {
  *memory.TranslatePhysical<be_u32*>(physical) = value;
}

rex::u32 Get(rex::kernel::GuestAddressSpace& memory, rex::u32 physical) {
  return memory.TranslatePhysical<const be_u32*>(physical)->Load(std::memory_order_acquire);
}

template <typename Done>
bool WaitFor(Done done) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!done() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return done();
}

struct Ring {
  rex::u32 base = 0;
  rex::u32 writeback = 0;
  rex::u32 target = 0;
  rex::u32 count = 0;
};

Ring Submit(rex::kernel::GuestAddressSpace& memory, rex::gpu::null::NullXenosGraphicsDriver& driver,
            rex::xenos::Endian endian) {
  const rex::u32 block = memory.SystemHeapAlloc(0x2000, 0x1000, rex::kernel::kSystemHeapPhysical);
  Ring ring;
  ring.base = memory.GetPhysicalAddress(block);
  ring.writeback = ring.base + 0x1000;
  ring.target = ring.base + 0x1100;
  const auto swap = std::to_underlying(endian);
  const rex::u32 packets[] = {
      rex::xenos::BuildPacketType3(rex::xenos::PM4_MEM_WRITE, 2),
      ring.target | swap,
      0xCAFEF00D,
      rex::xenos::BuildPacketType3(rex::xenos::PM4_EVENT_WRITE_SHD, 3),
      0,
      (ring.target + 4) | swap,
      0x12345678,
  };
  ring.count = static_cast<rex::u32>(std::size(packets));
  for (rex::u32 i = 0; i < ring.count; ++i) {
    Put(memory, ring.base + i * 4, packets[i]);
  }
  driver.InitializeRingBuffer(ring.base, 9);
  driver.EnableReadPointerWriteBack(ring.writeback, 6);
  driver.WriteRegister(kWritePointerRegister, ring.count);
  return ring;
}

class TestSharedMemory final : public rex::gpu::SharedMemory {
 public:
  explicit TestSharedMemory(FakeTitleContext& title) : SharedMemory(title, title) {
    InitializeCommon();
  }

  rex::u32 PageSizeLog2() const { return GetPageSizeLog2(); }
  using SharedMemory::EndWatchAheadFrame;
  using SharedMemory::SetWatchAhead;

  rex::u32 uploads = 0;
  rex::u64 pages = 0;
  bool record = false;
  /** False leaves the uploaded pages invalid, so the next request uploads them again. */
  bool mark_valid = true;
  std::vector<std::pair<rex::u32, rex::u32>> recorded;

 protected:
  bool UploadRanges(const std::vector<std::pair<rex::u32, rex::u32>>& ranges) override {
    ++uploads;
    for (const auto& [start, count] : ranges) {
      pages += count;
      if (mark_valid) {
        MarkRangeValid(start << GetPageSizeLog2(), count << GetPageSizeLog2(), false);
      }
    }
    if (record) {
      recorded.insert(recorded.end(), ranges.begin(), ranges.end());
    }
    return true;
  }
};

/** One range requested through RequestRange and through RequestRanges on fresh shared memory. */
struct RequestOutcome {
  bool result = false;
  rex::u32 uploads = 0;
  rex::u64 pages = 0;
  std::vector<std::pair<rex::u32, rex::u32>> recorded;
  bool operator==(const RequestOutcome&) const = default;
};

RequestOutcome Outcome(FakeTitleContext& title, rex::u32 start, rex::u32 length, bool single) {
  TestSharedMemory shared(title);
  shared.record = true;
  RequestOutcome outcome;
  if (single) {
    outcome.result = shared.RequestRange(start, length);
  } else {
    const std::pair<rex::u32, rex::u32> range(start, length);
    outcome.result = shared.RequestRanges(&range, 1);
  }
  outcome.uploads = shared.uploads;
  outcome.pages = shared.pages;
  outcome.recorded = shared.recorded;
  return outcome;
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "null command processor runs a ring", "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  const Ring ring = Submit(memory, driver, rex::xenos::Endian::k8in32);
  CHECK(WaitFor([&] { return Get(memory, ring.writeback) == ring.count; }));
  CHECK(Get(memory, ring.target) == 0xCAFEF00D);
  CHECK(Get(memory, ring.target + 4) == 0x12345678);

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "fence write is release ordered", "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  const Ring ring = Submit(memory, driver, rex::xenos::Endian::k8in32);
  REQUIRE(WaitFor([&] { return Get(memory, ring.writeback) == ring.count; }));
  driver.DetachTitle();

  const auto stores = title.GetStores();
  const rex::u32 fence_address = ring.target + 4;
  const auto fence = std::ranges::find_if(
      stores, [&](const FakeTitleContext::Store& store) { return store.address == fence_address; });
  REQUIRE(fence != stores.end());
  CHECK(fence->value == 0x12345678);
  const auto writeback = std::ranges::find_if(stores, [&](const FakeTitleContext::Store& store) {
    return store.address == ring.writeback && store.value == ring.count;
  });
  REQUIRE(writeback != stores.end());
  CHECK(writeback->value == ring.count);
  CHECK(fence < writeback);
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "write listener invalidates shared memory", "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  REQUIRE(title.listeners.size() == 1);

  constexpr rex::u32 kStart = 0x10000;
  constexpr rex::u32 kLength = 0x1000;
  REQUIRE(shared.RequestRange(kStart, kLength));
  CHECK(shared.uploads == 1);
  REQUIRE(shared.RequestRange(kStart, kLength));
  CHECK(shared.uploads == 1);

  title.listeners[0]->OnPhysicalWrite({kStart, kLength}, true);
  REQUIRE(shared.RequestRange(kStart, kLength));
  CHECK(shared.uploads == 2);
}

REX_TEST_CASE_METHOD(Fixture, "a watch removed under the lock does not fire", "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  REQUIRE(title.listeners.size() == 1);

  constexpr rex::u32 kStart = 0x10000;
  constexpr rex::u32 kLength = 0x1000;
  int fired = 0;
  const rex::gpu::SharedMemory::WatchCallback callback = [](void* context, void*, rex::u64, bool) {
    ++*static_cast<int*>(context);
  };
  {
    auto lock = shared.AcquireLock();
    auto handle = shared.WatchMemoryRange(lock, kStart, kLength, callback, &fired, nullptr, 0);
    REQUIRE(handle);
    shared.UnwatchMemoryRange(lock, handle);
  }
  title.listeners[0]->OnPhysicalWrite({kStart, kLength}, true);
  CHECK(fired == 0);

  // A watch left in place fires once, and the range it took from the free list is reused.
  {
    auto lock = shared.AcquireLock();
    REQUIRE(shared.WatchMemoryRange(lock, kStart, kLength, callback, &fired, nullptr, 0));
  }
  title.listeners[0]->OnPhysicalWrite({kStart, kLength}, true);
  CHECK(fired == 1);
  title.listeners[0]->OnPhysicalWrite({kStart, kLength}, true);
  CHECK(fired == 1);
}

REX_TEST_CASE_METHOD(Fixture, "RequestRange uploads the pages RequestRanges uploads for one range",
                     "[gpu][xenos][shared_memory]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  constexpr rex::u32 kSize = rex::gpu::SharedMemory::kBufferSize;
  const std::pair<rex::u32, rex::u32> cases[] = {
      {0x10000, 0x10000},
      {0x10000, 0x1000},
      {0x10001, 1},
      {0x10FFF, 2},
      {0x20000, 0},
      {0, 0},
      {kSize, 0},
      {kSize + 1, 0},
      {kSize - 0x1000, 0x1000},
      {kSize - 0x1000, 0x1001},
      {kSize, 1},
      {kSize + 1, 1},
      {0x7FFFFFFF, 0x1000},
      {0xFFFFFFFF, 2},
      {kSize - 1, 1},
      {0x100, 0xFFFFFFFF},
  };
  for (const auto& [start, length] : cases) {
    INFO("start " << start << " length " << length);
    const RequestOutcome single = Outcome(title, start, length, true);
    const RequestOutcome vector_path = Outcome(title, start, length, false);
    CHECK(single == vector_path);
    CHECK(single.result == (length == 0 || (start <= kSize && kSize - start >= length)));
  }
}

REX_TEST_CASE_METHOD(Fixture, "RequestRange of valid and invalid ranges, with the work counted",
                     "[gpu][xenos][shared_memory][benchmark]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  constexpr rex::u32 kRange = 0x10000;
  constexpr rex::u32 kValidStart = 0x100000;
  constexpr rex::u32 kInvalidStart = 0x1000000;
  REQUIRE(shared.RequestRange(kValidStart, kRange));
  rex::u64 valid_calls = 0;
  const rex::u32 valid_uploads_before = shared.uploads;
  BENCHMARK("baseline: an empty call") {
    return valid_calls;
  };
  BENCHMARK("RequestRange, valid 64 KiB range") {
    ++valid_calls;
    return shared.RequestRange(kValidStart, kRange);
  };
  const rex::u32 valid_uploads = shared.uploads - valid_uploads_before;
  // The uploaded pages stay invalid, so every request below uploads its range again.
  shared.mark_valid = false;
  rex::u64 invalid_calls = 0;
  rex::u64 invalid_succeeded = 0;
  const rex::u64 invalid_pages_before = shared.pages;
  BENCHMARK("RequestRange, invalid 64 KiB range that uploads") {
    ++invalid_calls;
    const bool ok = shared.RequestRange(kInvalidStart, kRange);
    invalid_succeeded += ok;
    return ok;
  };
  const rex::u64 invalid_pages = shared.pages - invalid_pages_before;
  rex::u64 small_calls = 0;
  const rex::u64 small_pages_before = shared.pages;
  BENCHMARK("RequestRange, invalid 4 KiB range that uploads") {
    ++small_calls;
    return shared.RequestRange(kInvalidStart + 0x400000, 0x1000);
  };
  const rex::u64 small_pages = shared.pages - small_pages_before;
  WARN("valid range: " << valid_calls << " calls, " << valid_uploads << " uploads; invalid 64 KiB: "
                       << invalid_calls << " calls, " << invalid_succeeded << " succeeded, "
                       << invalid_pages << " pages uploaded; invalid 4 KiB: " << small_calls
                       << " calls, " << small_pages << " pages uploaded");
  CHECK(valid_uploads == 0);
  CHECK(invalid_succeeded == invalid_calls);
  CHECK(invalid_pages == invalid_calls * (kRange >> shared.PageSizeLog2()));
  // A request covers whole pages, so with 16 KiB host pages a 4 KiB range uploads one page.
  const rex::u32 page_size = rex::u32{1} << shared.PageSizeLog2();
  CHECK(small_pages == small_calls * ((0x1000 + page_size - 1) / page_size));
}

namespace {

struct WaitRings {
  rex::u32 first = 0;
  rex::u32 first_count = 0;
  rex::u32 second = 0;
  rex::u32 second_count = 0;
  rex::u32 gate = 0;
  rex::u32 reached_marker = 0;
  rex::u32 first_marker = 0;
  rex::u32 second_marker = 0;
};

constexpr rex::u32 kReachedValue = 0x0F0F0F0F;

// The first ring stores a reached marker, waits on memory the second step writes, then stores a
// marker. The second ring only stores a marker. The processor runs a ring up to its write pointer
// before it applies a pending ring change, so once the reached marker is stored the processor is
// in the wait.
WaitRings BuildWaitRings(rex::kernel::GuestAddressSpace& memory) {
  const rex::u32 block = memory.SystemHeapAlloc(0x2000, 0x1000, rex::kernel::kSystemHeapPhysical);
  WaitRings rings;
  const rex::u32 base = memory.GetPhysicalAddress(block);
  rings.first = base;
  rings.second = base + 0x400;
  rings.gate = base + 0x1200;
  rings.first_marker = base + 0x1100;
  rings.second_marker = base + 0x1104;
  rings.reached_marker = base + 0x1108;
  const auto swap = std::to_underlying(rex::xenos::Endian::k8in32);
  const rex::u32 first[] = {
      rex::xenos::BuildPacketType3(rex::xenos::PM4_MEM_WRITE, 2),
      rings.reached_marker | swap,
      kReachedValue,
      rex::xenos::BuildPacketType3(rex::xenos::PM4_WAIT_REG_MEM, 5),
      0x13,
      rings.gate | swap,
      1,
      0xFFFFFFFF,
      0x0A,
      rex::xenos::BuildPacketType3(rex::xenos::PM4_MEM_WRITE, 2),
      rings.first_marker | swap,
      0x11111111,
  };
  const rex::u32 second[] = {
      rex::xenos::BuildPacketType3(rex::xenos::PM4_MEM_WRITE, 2),
      rings.second_marker | swap,
      0x22222222,
  };
  rings.first_count = static_cast<rex::u32>(std::size(first));
  rings.second_count = static_cast<rex::u32>(std::size(second));
  for (rex::u32 i = 0; i < rings.first_count; ++i) {
    Put(memory, rings.first + i * 4, first[i]);
  }
  for (rex::u32 i = 0; i < rings.second_count; ++i) {
    Put(memory, rings.second + i * 4, second[i]);
  }
  return rings;
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture,
                     "a ring buffer set up while the processor waits on memory does not block the "
                     "caller",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  const WaitRings rings = BuildWaitRings(memory);
  driver.InitializeRingBuffer(rings.first, 9);
  driver.WriteRegister(kWritePointerRegister, rings.first_count);
  REQUIRE(WaitFor([&] { return Get(memory, rings.reached_marker) == kReachedValue; }));

  std::atomic<bool> returned{false};
  std::thread guest([&] {
    driver.InitializeRingBuffer(rings.second, 9);
    returned.store(true);
    Put(memory, rings.gate, 1);
  });
  const bool call_returned = WaitFor([&] { return returned.load(); });
  CHECK(call_returned);
  if (!call_returned) {
    Put(memory, rings.gate, 1);
  }
  guest.join();
  CHECK(WaitFor([&] { return Get(memory, rings.first_marker) == 0x11111111; }));

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture,
                     "a ring buffer set up during a memory wait applies before the next packet",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  const WaitRings rings = BuildWaitRings(memory);
  driver.InitializeRingBuffer(rings.first, 9);
  driver.WriteRegister(kWritePointerRegister, rings.first_count);
  REQUIRE(WaitFor([&] { return Get(memory, rings.reached_marker) == kReachedValue; }));

  driver.InitializeRingBuffer(rings.second, 9);
  driver.WriteRegister(kWritePointerRegister, rings.second_count);
  Put(memory, rings.gate, 1);

  CHECK(WaitFor([&] { return Get(memory, rings.first_marker) == 0x11111111; }));
  CHECK(WaitFor([&] { return Get(memory, rings.second_marker) == 0x22222222; }));

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "IsRangeValid is false for a requested range after a CPU write",
                     "[gpu][xenos][shared_memory]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  REQUIRE(title.listeners.size() == 1);

  constexpr rex::u32 kWritten = 0x100000;
  constexpr rex::u32 kUntouched = 0x200000;
  constexpr rex::u32 kNeverRequested = 0x300000;
  constexpr rex::u32 kLength = 0x10000;
  REQUIRE(shared.RequestRange(kWritten, kLength));
  REQUIRE(shared.RequestRange(kUntouched, kLength));

  {
    auto lock = shared.AcquireLock();
    CHECK(shared.IsRangeValid(lock, kWritten, kLength));
    CHECK(shared.IsRangeValid(lock, kUntouched, kLength));
    CHECK_FALSE(shared.IsRangeValid(lock, kNeverRequested, kLength));
  }

  title.listeners[0]->OnPhysicalWrite({kWritten + 0x8000, 0x10}, true);
  {
    auto lock = shared.AcquireLock();
    CHECK_FALSE(shared.IsRangeValid(lock, kWritten, kLength));
    CHECK(shared.IsRangeValid(lock, kUntouched, kLength));
  }

  REQUIRE(shared.RequestRange(kWritten, kLength));
  {
    auto lock = shared.AcquireLock();
    CHECK(shared.IsRangeValid(lock, kWritten, kLength));
  }
}

namespace {

// 1 << (9 + 3) bytes, 1024 dwords.
constexpr rex::u32 kPacketRingSizeLog2 = 9;
constexpr rex::u32 kPacketRingDwords = (1u << (kPacketRingSizeLog2 + 3)) / 4;

constexpr rex::u32 kShaderConstant =
    std::to_underlying(rex::xenos::Register::SHADER_CONSTANT_000_X) + 8;

// Packets written one after another into a ring, wrapping at its end. Run hands the new packets
// to the processor and waits until it executed them.
class PacketRing {
 public:
  PacketRing(rex::kernel::GuestAddressSpace& memory,
             rex::gpu::null::NullXenosGraphicsDriver& driver)
      : memory_(memory), driver_(driver) {
    const rex::u32 block = memory.SystemHeapAlloc(0x2000, 0x1000, rex::kernel::kSystemHeapPhysical);
    base_ = memory.GetPhysicalAddress(block);
    driver.InitializeRingBuffer(base_, kPacketRingSizeLog2);
  }

  /** Guest memory after the ring, for the packets to store to. */
  rex::u32 Results() const { return base_ + 0x1000; }

  void Append(std::initializer_list<rex::u32> packets) {
    for (const rex::u32 packet : packets) {
      Put(memory_, base_ + (position_ % kPacketRingDwords) * 4, packet);
      ++position_;
    }
  }

  /** Appends type 2 packets until `position` dwords from the start of the ring. */
  void PadTo(rex::u32 position) {
    while (position_ < position) {
      Append({rex::xenos::BuildPacketType2()});
    }
  }

  /** Stores the register `index` at Results() + 4 * `slot`. */
  void ReadBack(rex::u32 index, rex::u32 slot) {
    Append({rex::xenos::BuildPacketType3(rex::xenos::PM4_REG_TO_MEM, 2), index,
            (Results() + slot * 4) | std::to_underlying(rex::xenos::Endian::k8in32)});
  }

  bool Run() {
    const rex::u32 done = Results() + 0xFFC;
    const rex::u32 run = ++runs_;
    Append({rex::xenos::BuildPacketType3(rex::xenos::PM4_MEM_WRITE, 2),
            done | std::to_underlying(rex::xenos::Endian::k8in32), run});
    driver_.WriteRegister(kWritePointerRegister, position_ % kPacketRingDwords);
    return WaitFor([&] { return Get(memory_, done) == run; });
  }

  rex::u32 Result(rex::u32 slot) const { return Get(memory_, Results() + slot * 4); }

 private:
  rex::kernel::GuestAddressSpace& memory_;
  rex::gpu::null::NullXenosGraphicsDriver& driver_;
  rex::u32 base_ = 0;
  rex::u32 position_ = 0;
  rex::u32 runs_ = 0;
};

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "a type 0 packet writes consecutive registers", "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  PacketRing ring(memory, driver);
  ring.Append({rex::xenos::BuildPacketType0(kShaderConstant, 4), 1, 2, 3, 4});
  for (rex::u32 i = 0; i < 4; ++i) {
    ring.ReadBack(kShaderConstant + i, i);
  }
  REQUIRE(ring.Run());
  for (rex::u32 i = 0; i < 4; ++i) {
    CHECK(ring.Result(i) == i + 1);
  }

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "a one register type 0 packet writes every value to one register",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  PacketRing ring(memory, driver);
  ring.Append({rex::xenos::BuildPacketType0(kShaderConstant + 1, 1), 5});
  ring.Append({rex::xenos::BuildPacketType0(kShaderConstant, 3, true), 7, 8, 9});
  ring.ReadBack(kShaderConstant, 0);
  ring.ReadBack(kShaderConstant + 1, 1);
  REQUIRE(ring.Run());
  CHECK(ring.Result(0) == 9);
  CHECK(ring.Result(1) == 5);

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "a type 0 packet across the end of the ring writes every register",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  PacketRing ring(memory, driver);
  // Run appends three dwords, so the header lands four dwords before the end and the last value
  // wraps.
  ring.PadTo(kPacketRingDwords - 7);
  REQUIRE(ring.Run());
  ring.Append({rex::xenos::BuildPacketType0(kShaderConstant, 4), 1, 2, 3, 4});
  for (rex::u32 i = 0; i < 4; ++i) {
    ring.ReadBack(kShaderConstant + i, i);
  }
  REQUIRE(ring.Run());
  for (rex::u32 i = 0; i < 4; ++i) {
    CHECK(ring.Result(i) == i + 1);
  }

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture,
                     "a type 0 packet that ends at the end of the ring writes every register",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  PacketRing ring(memory, driver);
  // Run appends three dwords, so the header lands five dwords before the end and the last value
  // is the last dword of the ring.
  ring.PadTo(kPacketRingDwords - 8);
  REQUIRE(ring.Run());
  ring.Append({rex::xenos::BuildPacketType0(kShaderConstant, 4), 1, 2, 3, 4});
  for (rex::u32 i = 0; i < 4; ++i) {
    ring.ReadBack(kShaderConstant + i, i);
  }
  REQUIRE(ring.Run());
  for (rex::u32 i = 0; i < 4; ++i) {
    CHECK(ring.Result(i) == i + 1);
  }

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "a type 0 packet past the register file keeps extended registers",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  constexpr auto kFirst = static_cast<rex::u32>(rex::xenos::RegisterFile::kRegisterCount - 2);
  PacketRing ring(memory, driver);
  ring.Append({rex::xenos::BuildPacketType0(kFirst, 4), 1, 2, 3, 4});
  for (rex::u32 i = 0; i < 4; ++i) {
    ring.ReadBack(kFirst + i, i);
  }
  REQUIRE(ring.Run());
  for (rex::u32 i = 0; i < 4; ++i) {
    CHECK(ring.Result(i) == i + 1);
  }

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "a scratch register in a type 0 range is written back to memory",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  constexpr rex::u32 kScratch0 = std::to_underlying(rex::xenos::Register::SCRATCH_REG0);
  PacketRing ring(memory, driver);
  const rex::u32 scratch = ring.Results() + 0x800;
  ring.Append(
      {rex::xenos::BuildPacketType0(std::to_underlying(rex::xenos::Register::SCRATCH_ADDR), 1),
       scratch});
  ring.Append(
      {rex::xenos::BuildPacketType0(std::to_underlying(rex::xenos::Register::SCRATCH_UMSK), 1), 1});
  ring.Append({rex::xenos::BuildPacketType0(kScratch0 - 1, 3), 0x11, 0x22, 0x33});
  REQUIRE(ring.Run());
  CHECK(Get(memory, scratch) == 0x22);

  driver.DetachTitle();
  driver.Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "an upload watches the pages of its block from two frames ago",
                     "[gpu][xenos][shared_memory]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  REQUIRE(title.listeners.size() == 1);
  const rex::u32 page = rex::u32{1} << shared.PageSizeLog2();
  const rex::u32 block = page * 64 * 100;
  // Pages 4 and 5 of the block touch, page 9 is apart, the last one is in the next block.
  const std::vector<rex::u32> addresses = {block + 4 * page, block + 5 * page, block + 9 * page,
                                           block + 64 * page};
  const auto watched = [&title] {
    std::vector<std::pair<rex::u32, rex::u32>> ranges;
    for (const rex::PhysicalRange& range : title.watched) {
      ranges.emplace_back(range.address, range.length);
    }
    title.watched.clear();
    return ranges;
  };
  const auto write = [&](rex::u32 address) {
    title.listeners[0]->OnPhysicalWrite({address, page}, true);
  };
  using Ranges = std::vector<std::pair<rex::u32, rex::u32>>;

  const bool enabled = GENERATE(false, true);
  shared.SetWatchAhead(enabled);
  for (const rex::u32 address : addresses) {
    REQUIRE(shared.RequestRange(address, page));
  }
  CHECK(shared.uploads == 4);
  watched();

  // One frame later the pages are not expected yet.
  shared.EndWatchAheadFrame();
  for (const rex::u32 address : addresses) {
    write(address);
  }
  REQUIRE(shared.RequestRange(addresses[0], page));
  CHECK(watched() == Ranges{{addresses[0], page}});
  write(addresses[0]);

  // Two frames later they are, except in another block.
  shared.EndWatchAheadFrame();
  REQUIRE(shared.RequestRange(addresses[0], page));
  CHECK(watched() == (enabled ? Ranges{{addresses[0], 2 * page}, {addresses[2], page}}
                              : Ranges{{addresses[0], page}}));
  // Watched is not uploaded: each page is still copied at its own request.
  CHECK(shared.uploads == 6);
  REQUIRE(shared.RequestRange(addresses[2], page));
  CHECK(shared.uploads == 7);
  // A valid page needs no watch.
  CHECK(watched() == (enabled ? Ranges{{addresses[1], page}, {addresses[2], page}}
                              : Ranges{{addresses[2], page}}));

  // A write to a page that was watched early still makes the next request upload it.
  REQUIRE(shared.RequestRange(addresses[1], page));
  CHECK(shared.uploads == 8);
  REQUIRE(shared.RequestRange(addresses[1], page));
  CHECK(shared.uploads == 8);
  write(addresses[1]);
  REQUIRE(shared.RequestRange(addresses[1], page));
  CHECK(shared.uploads == 9);

  // GPU writes watch their own range only.
  watched();
  write(addresses[0]);
  shared.RangeWrittenByGPU(addresses[2], page);
  CHECK(watched() == Ranges{{addresses[2], page}});
}

REX_TEST_CASE_METHOD(Fixture, "a request sees one invalid page anywhere in its range",
                     "[gpu][xenos][shared_memory]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  const rex::u32 page = rex::u32{1} << shared.PageSizeLog2();
  // Starts and ends inside a block and covers a whole one.
  const rex::u32 first = 64 * 50 + 60;
  constexpr rex::u32 kPages = 4 + 64 + 3;
  REQUIRE(shared.RequestRange(first * page, kPages * page));
  CHECK(shared.pages == kPages);
  for (rex::u32 i = 0; i < kPages; ++i) {
    title.listeners[0]->OnPhysicalWrite({(first + i) * page, 1}, true);
    REQUIRE(shared.RequestRange(first * page + 1, kPages * page - 2));
    CHECK(shared.pages == kPages + i + 1);
  }
  // The neighbours of the range do not matter.
  title.listeners[0]->OnPhysicalWrite({(first - 1) * page, 1}, true);
  title.listeners[0]->OnPhysicalWrite({(first + kPages) * page, 1}, true);
  const rex::u32 uploads = shared.uploads;
  REQUIRE(shared.RequestRange(first * page, kPages * page));
  CHECK(shared.uploads == uploads);
}

REX_TEST_CASE_METHOD(Fixture, "frame-end page refresh only resets dirty 16 MB blocks",
                     "[gpu][xenos][shared_memory]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  REQUIRE(title.listeners.size() == 1);

  // Two ranges in distinct 16 MB dirty blocks: block 0 (0x00100000) and block 2 (0x02100000).
  constexpr rex::u32 kCleanAddr = 0x00100000;
  constexpr rex::u32 kDirtyAddr = 0x02100000;
  constexpr rex::u32 kDirtyPeer = 0x02200000;  // same 16 MB block as kDirtyAddr
  constexpr rex::u32 kLen = 0x1000;

  REQUIRE(shared.RequestRange(kCleanAddr, kLen));
  REQUIRE(shared.RequestRange(kDirtyAddr, kLen));
  REQUIRE(shared.RequestRange(kDirtyPeer, kLen));
  CHECK(shared.uploads == 3);

  // No GPU writes and no CPU write watches -> frame-end refresh keeps all CPU-uploaded pages valid.
  shared.SetSystemPageFlagsValidWithGPUDataWritten();
  REQUIRE(shared.RequestRange(kCleanAddr, kLen));
  REQUIRE(shared.RequestRange(kDirtyAddr, kLen));
  CHECK(shared.uploads == 3);

  // A GPU write in block 2 dirties block 2 only: kCleanAddr (block 0) stays valid, kDirtyAddr
  // (CPU-uploaded in block 2) is refreshed, and kDirtyPeer (GPU-written) remains valid.
  shared.RangeWrittenByGPU(kDirtyPeer, kLen);
  shared.SetSystemPageFlagsValidWithGPUDataWritten();
  REQUIRE(shared.RequestRange(kCleanAddr, kLen));
  CHECK(shared.uploads == 3);
  REQUIRE(shared.RequestRange(kDirtyPeer, kLen));
  CHECK(shared.uploads == 3);
  REQUIRE(shared.RequestRange(kDirtyAddr, kLen));
  CHECK(shared.uploads == 4);

  // Explicit ClearCache still resets all non-GPU-written blocks.
  shared.ClearCache();
  REQUIRE(shared.RequestRange(kCleanAddr, kLen));
  CHECK(shared.uploads == 5);
}

namespace {

class TestTextureCache final : public rex::gpu::TextureCache {
 public:
  TestTextureCache(const rex::xenos::RegisterFile& register_file,
                   const rex::gpu::XenosSettings& settings, rex::gpu::SharedMemory& shared_memory)
      : TextureCache(register_file, settings, shared_memory, 1, 1) {}

  bool ValidateFetch(const rex::xenos::TextureFetch& fetch) const {
    TextureKey key;
    GetTextureKeyFromFetchConstant(fetch, key, nullptr);
    return key.is_valid != 0;
  }

  /** What a request leaves in a binding, without the texture. */
  struct Result {
    std::array<rex::u8, sizeof(TextureKey)> key{};
    rex::u32 host_swizzle = 0;
    rex::u32 integer_scale_bits = 0;
    rex::u8 swizzled_signs = 0;
    bool operator==(const Result&) const = default;
  };
  /** Requests slot 0 after a write to its constant. */
  Result Request() {
    TextureFetchConstantWritten(0);
    RequestTextures(1);
    Result result;
    if (const TextureBinding* binding = GetValidTextureBinding(0)) {
      std::memcpy(result.key.data(), &binding->key, sizeof(binding->key));
      result.host_swizzle = binding->host_swizzle;
      result.integer_scale_bits = binding->integer_scale_bits;
      result.swizzled_signs = binding->swizzled_signs;
      wrong_textures += binding->texture && binding->texture->GetKey() != binding->key;
    }
    return result;
  }
  const Texture* BoundTexture() const {
    const TextureBinding* binding = GetValidTextureBinding(0);
    return binding ? binding->texture : nullptr;
  }

  int created = 0;
  int wrong_textures = 0;
  bool create = true;

 protected:
  rex::u32 GetHostFormatSwizzle(TextureKey) const override {
    return rex::xenos::REXGPU_SWIZZLE_0000;
  }
  rex::u32 GetMaxHostTextureWidthHeight(rex::xenos::DataDimension) const override { return 8192; }
  rex::u32 GetMaxHostTextureDepthOrArraySize(rex::xenos::DataDimension) const override {
    return 2048;
  }
  class FakeTexture final : public Texture {
   public:
    FakeTexture(TextureCache& cache, const TextureKey& key) : Texture(cache, key) {}
  };
  std::unique_ptr<Texture> CreateTexture(TextureKey key) override {
    ++created;
    return create ? std::make_unique<FakeTexture>(*this, key) : nullptr;
  }
  bool LoadHostTextureDataFromResidentMemory(Texture&, bool, bool) override { return false; }
};

rex::xenos::TextureFetch MakeValid2DFetch() {
  rex::xenos::TextureFetch fetch = {};
  fetch.type = rex::xenos::FetchConstantType::kTexture;
  fetch.dimension = rex::xenos::DataDimension::k2DOrStacked;
  fetch.format = rex::xenos::TextureFormat::k_DXT1;
  fetch.tiled = 1;
  fetch.pitch = 128 >> 5;
  fetch.base_address = 0x01000;
  fetch.size_2d.width = 127;
  fetch.size_2d.height = 127;
  return fetch;
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "texture fetch validation rejects corrupt and out-of-bounds keys",
                     "[gpu][xenos][texture_cache]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile regs;
  struct TestXenosSettings final : rex::gpu::XenosSettings {};
  TestXenosSettings settings;
  TestTextureCache cache(regs, settings, shared);

  // Valid 2D, 3D, and Cube textures pass.
  CHECK(cache.ValidateFetch(MakeValid2DFetch()));

  auto valid_cube = MakeValid2DFetch();
  valid_cube.dimension = rex::xenos::DataDimension::kCube;
  valid_cube.size_2d.stack_depth = 5;
  CHECK(cache.ValidateFetch(valid_cube));

  auto valid_3d = MakeValid2DFetch();
  valid_3d.dimension = rex::xenos::DataDimension::k3D;
  valid_3d.size_3d.width = 15;
  valid_3d.size_3d.height = 15;
  valid_3d.size_3d.depth = 15;
  CHECK(cache.ValidateFetch(valid_3d));

  // Invalid dimension flag combinations must be rejected.
  auto bad_cube_depth = valid_cube;
  bad_cube_depth.size_2d.stack_depth = 3;
  CHECK_FALSE(cache.ValidateFetch(bad_cube_depth));

  auto bad_cube_stacked = valid_cube;
  bad_cube_stacked.stacked = 1;
  CHECK_FALSE(cache.ValidateFetch(bad_cube_stacked));

  auto bad_3d_stacked = valid_3d;
  bad_3d_stacked.stacked = 1;
  CHECK_FALSE(cache.ValidateFetch(bad_3d_stacked));

  auto bad_1d_stacked = MakeValid2DFetch();
  bad_1d_stacked.dimension = rex::xenos::DataDimension::k1D;
  bad_1d_stacked.tiled = 0;
  bad_1d_stacked.stacked = 1;
  bad_1d_stacked.size_1d.width = 63;
  CHECK_FALSE(cache.ValidateFetch(bad_1d_stacked));

  // Zero-bytes-per-block 1-bit formats must be rejected.
  auto bad_1bit = MakeValid2DFetch();
  bad_1bit.format = rex::xenos::TextureFormat::k_1;
  CHECK_FALSE(cache.ValidateFetch(bad_1bit));

  // Huge 2D stacked texture whose guest footprint overflows 512 MB (and 32-bit stride).
  auto huge_stacked = MakeValid2DFetch();
  huge_stacked.format = rex::xenos::TextureFormat::k_32_32_32_32_FLOAT;
  huge_stacked.stacked = 1;
  huge_stacked.size_2d.width = 8191;
  huge_stacked.size_2d.height = 8191;
  huge_stacked.size_2d.stack_depth = 63;
  huge_stacked.pitch = 511;
  CHECK_FALSE(cache.ValidateFetch(huge_stacked));

  // Base level extending past the 512 MB physical RAM ceiling.
  auto base_oob = MakeValid2DFetch();
  base_oob.format = rex::xenos::TextureFormat::k_8_8_8_8;
  base_oob.base_address = 0x1FFFF;  // last 4 KB page of 512 MB
  base_oob.size_2d.width = 1023;
  base_oob.size_2d.height = 1023;
  base_oob.pitch = 1024 >> 5;
  CHECK_FALSE(cache.ValidateFetch(base_oob));

  // Mip chain extending past the 512 MB physical RAM ceiling.
  auto mip_oob = MakeValid2DFetch();
  mip_oob.format = rex::xenos::TextureFormat::k_8_8_8_8;
  mip_oob.base_address = 0x01000;
  mip_oob.mip_address = 0x1FFFF;  // last 4 KB page of 512 MB
  mip_oob.mip_max_level = 10;
  mip_oob.size_2d.width = 1023;
  mip_oob.size_2d.height = 1023;
  mip_oob.pitch = 1024 >> 5;
  CHECK_FALSE(cache.ValidateFetch(mip_oob));
}

namespace {

/** Sets an environment variable for a scope. */
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) { Set(value); }
  ~ScopedEnv() { Set(""); }

 private:
  void Set(const char* value) {
#if defined(_MSC_VER)
    _putenv_s(name_, value);
#else
    setenv(name_, value, 1);
#endif
  }
  const char* name_;
};

void SetFetch(rex::xenos::RegisterFile& regs, const rex::xenos::TextureFetch& fetch) {
  std::memcpy(&regs.values[std::to_underlying(rex::xenos::Register::SHADER_CONSTANT_FETCH_00_0)],
              &fetch, sizeof(fetch));
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "a kept fetch result is the one the constant gives",
                     "[gpu][xenos][texture_cache]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile regs;
  struct TestXenosSettings final : rex::gpu::XenosSettings {};
  TestXenosSettings settings;
  std::unique_ptr<TestTextureCache> reference;
  {
    const ScopedEnv off("DOA4_GX_TEXTURE_KEYS", "0");
    reference = std::make_unique<TestTextureCache>(regs, settings, shared);
  }
  TestTextureCache cache(regs, settings, shared);

  // Each constant differs from the first one in one bit, so a comparison that leaves out any bit
  // gives a wrong result. The first one comes again between them.
  const rex::xenos::TextureFetch base = MakeValid2DFetch();
  int valid = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (rex::u32 bit = 0; bit < sizeof(base) * 8; ++bit) {
      INFO("bit " << bit);
      rex::xenos::TextureFetch fetch = base;
      reinterpret_cast<rex::u8*>(&fetch)[bit / 8] ^= rex::u8(1u << (bit % 8));
      SetFetch(regs, fetch);
      const auto expected = reference->Request();
      CHECK(cache.Request() == expected);
      valid += expected != TestTextureCache::Result{};
      SetFetch(regs, base);
      CHECK(cache.Request() == reference->Request());
    }
  }
  CHECK(valid > 200);

  // Many constants, more than there are entries.
  std::mt19937 random(1);
  for (int i = 0; i < 4000; ++i) {
    rex::xenos::TextureFetch fetch = base;
    fetch.base_address = 0x1000 + random() % 1500;
    fetch.size_2d.width = random() % 3 * 32 + 31;
    SetFetch(regs, fetch);
    REQUIRE(cache.Request() == reference->Request());
  }
  // Constants that differ in one dword alone, so many that some of them share an entry. With mips,
  // because dword 5 is their address.
  rex::xenos::TextureFetch mipped = base;
  mipped.mip_max_level = 3;
  mipped.mip_address = 0x03000;
  for (rex::u32 dword = 0; dword < 6; ++dword) {
    INFO("dword " << dword);
    for (int i = 0; i < 6000; ++i) {
      rex::xenos::TextureFetch fetch = mipped;
      rex::u32 value;
      std::memcpy(&value, reinterpret_cast<rex::u8*>(&fetch) + dword * 4, 4);
      // The low bits hold the type in dword 0.
      value ^= (random() % 4096) << (dword == 0 ? 2 : 12);
      std::memcpy(reinterpret_cast<rex::u8*>(&fetch) + dword * 4, &value, 4);
      SetFetch(regs, fetch);
      REQUIRE(cache.Request() == reference->Request());
    }
  }
  CHECK(cache.wrong_textures == 0);
}

REX_TEST_CASE_METHOD(Fixture, "a destroyed texture is not used from a kept fetch result",
                     "[gpu][xenos][texture_cache]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile regs;
  struct TestXenosSettings final : rex::gpu::XenosSettings {};
  TestXenosSettings settings;
  TestTextureCache cache(regs, settings, shared);
  const rex::xenos::TextureFetch first = MakeValid2DFetch();
  rex::xenos::TextureFetch second = first;
  second.base_address = 0x02000;

  SetFetch(regs, first);
  cache.Request();
  const auto* texture = cache.BoundTexture();
  REQUIRE(texture != nullptr);
  SetFetch(regs, second);
  cache.Request();
  CHECK(cache.BoundTexture() != texture);
  SetFetch(regs, first);
  cache.Request();
  CHECK(cache.BoundTexture() == texture);
  CHECK(cache.created == 2);

  cache.ClearCache();
  cache.Request();
  CHECK(cache.BoundTexture() != nullptr);
  CHECK(cache.created == 3);
  SetFetch(regs, second);
  cache.Request();
  CHECK(cache.created == 4);

  // A failure is tried again at the next change of the binding.
  cache.ClearCache();
  cache.create = false;
  cache.Request();
  CHECK(cache.BoundTexture() == nullptr);
  cache.create = true;
  SetFetch(regs, first);
  cache.Request();
  SetFetch(regs, second);
  cache.Request();
  CHECK(cache.BoundTexture() != nullptr);
}

namespace {

/** Runs packets on a new driver and returns its registers. */
std::vector<rex::u32> RegistersAfter(const std::vector<std::vector<rex::u32>>& batches,
                                     bool& finished) {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));
  std::vector<rex::u32> registers;
  {
    PacketRing ring(memory, driver);
    finished = true;
    for (const auto& batch : batches) {
      for (const rex::u32 dword : batch) {
        ring.Append({dword});
      }
      finished &= ring.Run();
    }
    const rex::u32* values = driver.GetRegisterFile()->values;
    registers.assign(values, values + rex::xenos::RegisterFile::kRegisterCount);
  }
  driver.DetachTitle();
  driver.Shutdown();
  rex::test::ReleaseTestMemory();
  return registers;
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "register ranges give the registers that single writes give",
                     "[gpu][xenos]") {
  // The registers before the shader constants, in ranges of changing length, apart from those that
  // would make the scratch registers write to memory. Only some of the unknown ones are written,
  // because each of them is logged. The ranges wrap at different places of the ring.
  constexpr rex::u32 kEnd = std::to_underlying(rex::xenos::Register::SHADER_CONSTANT_000_X) + 8;
  const auto is_skipped = [](rex::u32 index) {
    // The header of a write to register 0 alone is 0, which is a filler.
    return index == 0 || index == std::to_underlying(rex::xenos::Register::SCRATCH_ADDR) ||
           index == std::to_underlying(rex::xenos::Register::SCRATCH_UMSK) ||
           (index % 64 != 0 && rex::xenos::RegisterFile::GetRegisterInfo(index) == nullptr);
  };
  std::mt19937 random(7);
  std::vector<std::vector<rex::u32>> batches(1);
  for (int pass = 0; pass < 3; ++pass) {
    for (rex::u32 index = 0; index < kEnd;) {
      rex::u32 count = pass == 0 ? 1 : 1 + random() % (pass == 1 ? 7 : 60);
      count = std::min(count, kEnd - index);
      for (rex::u32 i = 0; i < count; ++i) {
        if (is_skipped(index + i)) {
          count = i;
          break;
        }
      }
      if (!count) {
        ++index;
        continue;
      }
      if (batches.back().size() + count > 900) {
        batches.emplace_back();
      }
      batches.back().push_back(rex::xenos::BuildPacketType0(index, count));
      for (rex::u32 i = 0; i < count; ++i) {
        batches.back().push_back(random() >> 1);
      }
      index += count;
    }
  }

  bool finished = false;
  std::vector<rex::u32> expected;
  {
    const ScopedEnv off("DOA4_GX_PLAIN_REGISTERS", "0");
    expected = RegistersAfter(batches, finished);
    REQUIRE(finished);
  }
  const std::vector<rex::u32> registers = RegistersAfter(batches, finished);
  REQUIRE(finished);
  int different = 0;
  for (size_t i = 0; i < registers.size(); ++i) {
    if (registers[i] != expected[i] && ++different < 10) {
      UNSCOPED_INFO("register " << std::hex << i << ": " << registers[i] << " expected "
                                << expected[i]);
    }
  }
  CHECK(different == 0);
  size_t known = 0;
  for (rex::u32 i = 0; i < kEnd; ++i) {
    known += !is_skipped(i);
  }
  CHECK(static_cast<size_t>(std::ranges::count_if(
            registers, [](rex::u32 value) { return value != 0; })) >= known);
}

REX_TEST_CASE_METHOD(Fixture, "a coherency status write sets its dirty flag", "[gpu][xenos]") {
  constexpr rex::u32 kStatus = std::to_underlying(rex::xenos::Register::COHER_STATUS_HOST);
  // Alone, first, last and inside a range.
  for (const auto& [before, after] : {std::pair{0u, 0u}, {0u, 1u}, {1u, 0u}, {1u, 1u}}) {
    INFO("registers before " << before << ", after " << after);
    std::vector<rex::u32> packet{
        rex::xenos::BuildPacketType0(kStatus - before, 1 + before + after)};
    packet.resize(2 + before + after, 0x22);
    bool finished = false;
    const std::vector<rex::u32> registers = RegistersAfter({packet}, finished);
    REQUIRE(finished);
    CHECK(registers[kStatus - 1] == (before ? 0x22 : 0));
    CHECK(registers[kStatus] == 0x80000022);
    CHECK(registers[kStatus + 1] == (after ? 0x22 : 0));
  }
}

REX_TEST_CASE_METHOD(Fixture, "gamma ramp writes move the ramp index", "[gpu][xenos]") {
  constexpr rex::u32 kMode = std::to_underlying(rex::xenos::Register::DC_LUT_RW_MODE);
  constexpr rex::u32 kIndex = std::to_underlying(rex::xenos::Register::DC_LUT_RW_INDEX);
  constexpr rex::u32 kSequence = std::to_underlying(rex::xenos::Register::DC_LUT_SEQ_COLOR);
  constexpr rex::u32 kPwl = std::to_underlying(rex::xenos::Register::DC_LUT_PWL_DATA);
  constexpr rex::u32 kColor30 = std::to_underlying(rex::xenos::Register::DC_LUT_30_COLOR);
  const auto write = [](rex::u32 index, rex::u32 value) {
    return std::vector<rex::u32>{rex::xenos::BuildPacketType0(index, 1), value};
  };
  const auto index_after = [](const std::vector<std::vector<rex::u32>>& batches) {
    bool finished = false;
    const std::vector<rex::u32> registers = RegistersAfter(batches, finished);
    REQUIRE(finished);
    return registers[kIndex];
  };
  CHECK(index_after({write(kIndex, 5), write(kColor30, 1)}) == 6);
  CHECK(index_after({write(kIndex, 5), write(kSequence, 1), write(kSequence, 1)}) == 5);
  CHECK(index_after({write(kIndex, 5), write(kSequence, 1), write(kSequence, 1),
                     write(kSequence, 1)}) == 6);
  // An index write starts again at the first component.
  CHECK(index_after({write(kIndex, 5), write(kSequence, 1), write(kSequence, 1), write(kIndex, 7),
                     write(kSequence, 1)}) == 7);
  // The mode and the index as one range.
  CHECK(index_after({{rex::xenos::BuildPacketType0(kMode, 2), 1, 9}, write(kPwl, 1), write(kPwl, 1),
                     write(kPwl, 1)}) == 10);
}

REX_TEST_CASE_METHOD(Fixture, "scratch registers are written back from any packet",
                     "[gpu][xenos]") {
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  FakeDriverContext context;
  rex::gpu::null::NullXenosGraphicsDriver driver;
  REQUIRE(driver.Initialize(context));
  REQUIRE(driver.AttachTitle(rex::TitleInfo{}, title, title, title));

  constexpr rex::u32 kScratch0 = std::to_underlying(rex::xenos::Register::SCRATCH_REG0);
  PacketRing ring(memory, driver);
  const rex::u32 scratch = ring.Results() + 0x800;
  ring.Append(
      {rex::xenos::BuildPacketType0(std::to_underlying(rex::xenos::Register::SCRATCH_ADDR), 1),
       scratch});
  ring.Append(
      {rex::xenos::BuildPacketType0(std::to_underlying(rex::xenos::Register::SCRATCH_UMSK), 1),
       0xFF});
  ring.Append({rex::xenos::BuildPacketType0(kScratch0, 2), 0x11, 0x22});
  ring.Append({rex::xenos::BuildPacketType0(kScratch0 + 7, 1), 0x33});
  REQUIRE(ring.Run());
  CHECK(Get(memory, scratch) == 0x11);
  CHECK(Get(memory, scratch + 4) == 0x22);
  CHECK(Get(memory, scratch + 28) == 0x33);

  driver.DetachTitle();
  driver.Shutdown();
}
