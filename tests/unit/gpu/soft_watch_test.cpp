/**
 * @file        tests/unit/gpu/soft_watch_test.cpp
 * @brief       Write watches without host protection, in the heaps and in the shared memory
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License - see LICENSE for details.
 */

#include "rex_test.h"

#include <array>
#include <atomic>
#include <cstring>
#include <utility>
#include <vector>

#include <catch2/generators/catch_generators.hpp>

#include <rex/kernel/heap.h>
#include <rex/kernel/title_runtime.h>
#include <rex/memory.h>

#include "../kernel/kernel_fixture.h"
#include "fake_title_context.h"
#include "gpu/xenos/guest_shader_cache.h"
#include "gpu/xenos/shared_memory.h"
#include "kernel/title_context.h"
#include "kernel/title_state.h"
#include "test_memory.h"

namespace {

using rex::PhysicalRange;
using rex::u32;
using rex::u8;
using rex::memory::PageAccess;

constexpr u32 kPage = 0x1000;
constexpr u32 kReadWrite = rex::kernel::kMemoryProtectRead | rex::kernel::kMemoryProtectWrite;
/** What D3D leaves on a buffer after its lock: XPAGE_READONLY | XPAGE_WRITECOMBINE. */
constexpr u32 kLocked = rex::kernel::kMemoryProtectRead | rex::kernel::kMemoryProtectWriteCombine;

struct CountingListener final : rex::IPhysicalWriteListener {
  PhysicalRange OnPhysicalWrite(PhysicalRange range, bool) override {
    ranges.push_back(range);
    return {0, 0xFFFFFFFF};
  }
  std::vector<PhysicalRange> ranges;
};

/** Physical pages of a running title, with the calls the title and the GPU make on them. */
class TitlePages {
 public:
  TitlePages(u32 size, u32 guest_page_size)
      : memory_(*StateOf(fixture_.GetRuntime()).GetAddressSpace()),
        context(fixture_.GetRuntime()),
        heap_(memory_.LookupHeapByType(true, guest_page_size)) {
    REQUIRE(heap_->GetPageSize() == guest_page_size);
    REQUIRE(heap_->Alloc(
        size, guest_page_size,
        rex::kernel::kMemoryAllocationReserve | rex::kernel::kMemoryAllocationCommit, kReadWrite,
        false, &address_));
  }
  ~TitlePages() { heap_->Release(address_); }

  u32 Physical(u32 page) const { return memory_.GetPhysicalAddress(address_) + page * kPage; }
  u8* Host(u32 page) const { return memory_.TranslateVirtual<u8*>(address_ + page * kPage); }
  bool Protect(u32 page, u32 size, u32 protect) {
    return heap_->Protect(address_ + page * kPage, size, protect);
  }
  u32 Table(u32 page) const {
    u32 protect = 0;
    REQUIRE(heap_->QueryProtect(address_ + page * kPage, &protect));
    return protect;
  }
  PageAccess Access(u32 page) const {
    size_t length = kPage;
    PageAccess access = PageAccess::kNoAccess;
    REQUIRE(rex::memory::QueryProtect(Host(page), length, access));
    return access;
  }
  void WatchHard(u32 page, u32 count = 1) {
    context.WatchPhysicalWrites(PhysicalRange{Physical(page), count * kPage});
  }
  /** Allows soft watches and returns the pages that have one afterwards. */
  std::vector<u32> WatchSoft(std::span<const PhysicalRange> ranges) {
    std::vector<PhysicalRange> soft;
    context.WatchPhysicalWritesSoft(ranges, soft);
    std::vector<u32> pages;
    for (const PhysicalRange& range : soft) {
      for (u32 i = 0; i < range.length; i += kPage) {
        pages.push_back((range.address + i - Physical(0)) / kPage);
      }
    }
    return pages;
  }
  std::vector<u32> WatchSoft(u32 page, u32 count = 1) {
    const PhysicalRange range{Physical(page), count * kPage};
    return WatchSoft({&range, 1});
  }
  /** One lock and unlock of watched pages by the title, after which a soft watch is possible. */
  void Cycle(u32 page, u32 count = 1) {
    WatchHard(page, count);
    REQUIRE(Protect(page, count * kPage, kReadWrite));
    REQUIRE(Protect(page, count * kPage, kLocked));
  }

 private:
  rex::test::KernelFixture fixture_;
  rex::kernel::GuestAddressSpace& memory_;

 public:
  rex::kernel::TitleContext context;

 private:
  rex::kernel::BaseHeap* heap_;
  u32 address_ = 0;

  friend class KernelSharedMemory;
};

using Pages = std::vector<u32>;

}  // namespace

REX_TEST_CASE("a soft watch leaves the host page writable and fires on the title's lock",
              "[kernel][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CountingListener listener;
  const rex::ScopeGuard handle = title.context.AddWriteListener(listener);

  title.Cycle(0);
  REQUIRE(listener.ranges.size() == 1);
  for (size_t round = 2; round < 6; ++round) {
    CHECK(title.WatchSoft(0) == Pages{0});
    CHECK(title.Access(0) == PageAccess::kReadWrite);
    CHECK(title.Table(0) == kLocked);
    // Watching it again changes nothing, and the caller still learns that the watch is soft.
    CHECK(title.WatchSoft(0) == Pages{0});

    REQUIRE(title.Protect(0, kPage, kReadWrite));
    CHECK(listener.ranges.size() == round);
    CHECK(listener.ranges.back().address == title.Physical(0));
    CHECK(listener.ranges.back().length == kPage);
    CHECK(title.Table(0) == kReadWrite);
    CHECK(title.Access(0) == PageAccess::kReadWrite);
    // The watch is over until the next request.
    REQUIRE(title.Protect(0, kPage, kLocked));
    REQUIRE(title.Protect(0, kPage, kReadWrite));
    CHECK(listener.ranges.size() == round);
    REQUIRE(title.Protect(0, kPage, kLocked));
  }
}

REX_TEST_CASE("only a page that the title rewrites through locks gets a soft watch",
              "[kernel][soft_watch]") {
  TitlePages title(4 * kPage, kPage);
  // Page 0: locked data that was never rewritten, such as a static buffer.
  REQUIRE(title.Protect(0, kPage, kLocked));
  CHECK(title.WatchSoft(0) == Pages{});
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  // Page 1: rewritten before, but the title can write it now.
  title.Cycle(1);
  REQUIRE(title.Protect(1, kPage, kReadWrite));
  CHECK(title.WatchSoft(1) == Pages{});
  CHECK(title.Access(1) == PageAccess::kReadOnly);
  CHECK(title.context.ArePhysicalWritesWatched({title.Physical(1), 4}));
  // Page 2: the host page of real read only memory is read only too, so no watch is possible.
  title.Cycle(2);
  REQUIRE(title.Protect(2, kPage, rex::kernel::kMemoryProtectRead));
  CHECK(title.WatchSoft(2) == Pages{});
  CHECK_FALSE(title.context.ArePhysicalWritesWatched({title.Physical(2), 4}));
  // Page 3: a page with a hard watch keeps it.
  title.Cycle(3);
  title.WatchHard(3);
  CHECK(title.WatchSoft(3) == Pages{});
  CHECK(title.Access(3) == PageAccess::kReadOnly);
}

REX_TEST_CASE("a lock of a soft watched page makes no host call", "[kernel][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  title.Cycle(0);
  REQUIRE(title.WatchSoft(0) == Pages{0});
  // A host call of the lock would undo this change, which the kernel knows nothing about.
  REQUIRE(rex::memory::Protect(title.Host(0), kPage, PageAccess::kReadOnly));
  REQUIRE(title.Protect(0, kPage, kReadWrite));
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  REQUIRE(title.Protect(0, kPage, kLocked));
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  REQUIRE(title.WatchSoft(0) == Pages{0});
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  REQUIRE(rex::memory::Protect(title.Host(0), kPage, PageAccess::kReadWrite));

  // The control: the same lock after a hard watch does make one.
  title.WatchHard(0);
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  REQUIRE(title.Protect(0, kPage, kReadWrite));
  CHECK(title.Access(0) == PageAccess::kReadWrite);
}

REX_TEST_CASE("a plain write to a soft watched page does not end the watch", "[kernel][soft_watch]") {
  // With DOA4_SOFT_WATCH_VERIFY=1 this is the control of the check: it logs exactly one page.
  TitlePages title(2 * kPage, kPage);
  CountingListener listener;
  const rex::ScopeGuard handle = title.context.AddWriteListener(listener);
  title.Cycle(0, 2);
  REQUIRE(title.WatchSoft(0, 2) == Pages{0, 1});
  const size_t before = listener.ranges.size();
  *reinterpret_cast<volatile u8*>(title.Host(1) + 0x7FF) = 1;
  CHECK(listener.ranges.size() == before);
  REQUIRE(title.Protect(0, 2 * kPage, kReadWrite));
  REQUIRE(listener.ranges.size() == before + 1);
  CHECK(listener.ranges.back().length == 2 * kPage);
}

REX_TEST_CASE("a hard watch replaces a soft one and only hard watches count",
              "[kernel][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CountingListener listener;
  const rex::ScopeGuard handle = title.context.AddWriteListener(listener);
  title.Cycle(0);
  REQUIRE(title.WatchSoft(0) == Pages{0});
  CHECK_FALSE(title.context.ArePhysicalWritesWatched({title.Physical(0), 4}));

  title.WatchHard(0);
  CHECK(title.context.ArePhysicalWritesWatched({title.Physical(0), 4}));
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  // The title's fault on a plain write reaches the listeners again.
  const size_t before = listener.ranges.size();
  *reinterpret_cast<volatile u8*>(title.Host(0)) = 1;
  CHECK(listener.ranges.size() == before + 1);
  CHECK(title.Access(0) == PageAccess::kReadWrite);
  CHECK_FALSE(title.context.ArePhysicalWritesWatched({title.Physical(0), 4}));
  // A page taken back needs a new rewrite before it is soft again.
  CHECK(title.WatchSoft(0) == Pages{});
  CHECK(title.Access(0) == PageAccess::kReadOnly);
}

REX_TEST_CASE("one protection call for hard watches never covers a soft watched page",
              "[kernel][soft_watch]") {
  TitlePages title(12 * kPage, kPage);
  CountingListener listener;
  const rex::ScopeGuard handle = title.context.AddWriteListener(listener);
  // Pages 2 and 6 are rewritten by the title, the others are not. Page 4 is watched already.
  title.Cycle(2);
  title.Cycle(6);
  REQUIRE(title.WatchSoft(6) == Pages{6});
  title.WatchHard(4);
  // Page 2 is inside the first range, pages 4 and 6 are between two ranges.
  const std::array<PhysicalRange, 3> ranges{{{title.Physical(1), 3 * kPage},
                                             {title.Physical(5), kPage},
                                             {title.Physical(7), kPage}}};
  CHECK(title.WatchSoft(ranges) == Pages{2});
  for (u32 page = 0; page < 12; ++page) {
    INFO("page " << page);
    const bool hard = page == 1 || (page >= 3 && page <= 5) || page == 7;
    CHECK(title.Access(page) == (hard ? PageAccess::kReadOnly : PageAccess::kReadWrite));
    CHECK(title.context.ArePhysicalWritesWatched({title.Physical(page), 4}) == hard);
  }
  // A lock over both kinds leaves every page writable and unwatched.
  const size_t before = listener.ranges.size();
  REQUIRE(title.Protect(0, 12 * kPage, kReadWrite));
  CHECK(listener.ranges.size() == before + 1);
  for (u32 page = 0; page < 12; ++page) {
    INFO("page " << page);
    CHECK(title.Access(page) == PageAccess::kReadWrite);
  }
  REQUIRE(title.Protect(0, 12 * kPage, kReadWrite));
  CHECK(listener.ranges.size() == before + 1);
}

REX_TEST_CASE("a lock of a part of a guest page ends every soft watch in it",
              "[kernel][soft_watch]") {
  if (rex::memory::GetPageSize() != kPage) {
    SKIP("needs 4 KB host pages");
  }
  TitlePages title(0x20000, 0x10000);
  CountingListener listener;
  const rex::ScopeGuard handle = title.context.AddWriteListener(listener);
  title.Cycle(0, 32);
  REQUIRE(title.WatchSoft(3).size() == 1);
  REQUIRE(title.WatchSoft(9).size() == 1);
  REQUIRE(title.WatchSoft(20).size() == 1);
  listener.ranges.clear();
  // The table entry that becomes writable covers pages 0 to 15.
  REQUIRE(title.Protect(3, kPage, kReadWrite));
  CHECK(title.Table(9) == kReadWrite);
  CHECK(title.Table(20) == kLocked);
  REQUIRE(listener.ranges.size() == 1);
  CHECK(listener.ranges[0].address == title.Physical(0));
  CHECK(listener.ranges[0].length == 0x10000);
  // Page 9 is writable now, so its next watch has to be hard. Page 20 is still soft.
  CHECK(title.WatchSoft(9) == Pages{});
  CHECK(title.Access(9) == PageAccess::kReadOnly);
  CHECK(title.WatchSoft(20) == Pages{20});
}

REX_TEST_CASE("a commit that makes a page writable ends its soft watch", "[kernel][soft_watch]") {
  rex::test::KernelFixture fixture;
  auto& memory = *StateOf(fixture.GetRuntime()).GetAddressSpace();
  rex::kernel::TitleContext context(fixture.GetRuntime());
  auto* heap = memory.LookupHeapByType(true, kPage);
  CountingListener listener;
  const rex::ScopeGuard handle = context.AddWriteListener(listener);
  u32 address = 0;
  REQUIRE(heap->Alloc(
      kPage, kPage, rex::kernel::kMemoryAllocationReserve | rex::kernel::kMemoryAllocationCommit,
      kReadWrite, false, &address));
  const PhysicalRange range{memory.GetPhysicalAddress(address), kPage};
  context.WatchPhysicalWrites(range);
  REQUIRE(heap->Protect(address, kPage, kReadWrite));
  REQUIRE(heap->Protect(address, kPage, kLocked));
  std::vector<PhysicalRange> soft;
  context.WatchPhysicalWritesSoft({&range, 1}, soft);
  REQUIRE(soft.size() == 1);
  const size_t before = listener.ranges.size();
  REQUIRE(heap->AllocFixed(address, kPage, kPage, rex::kernel::kMemoryAllocationCommit, kLocked));
  CHECK(listener.ranges.size() == before);
  REQUIRE(
      heap->AllocFixed(address, kPage, kPage, rex::kernel::kMemoryAllocationCommit, kReadWrite));
  CHECK(listener.ranges.size() == before + 1);
  CHECK(heap->Release(address));
}

REX_TEST_CASE("the title reads the same protection with soft and with hard watches",
              "[kernel][soft_watch]") {
  rex::test::KernelFixture fixture;
  fixture.RunOnGuestThread([](rex::test::Caller& c) {
    auto& memory = *StateOf(c.GetRuntime()).GetAddressSpace();
    rex::kernel::TitleContext context(c.GetRuntime());
    const u32 address =
        c.Kernel("MmAllocatePhysicalMemoryEx", {0, 4 * kPage, 0x404, 0, 0xFFFFFFFF, 0});
    CHECKED_ELSE(address != 0) {
      FAIL_CHECK("no memory");
      return;
    }
    const PhysicalRange range{memory.GetPhysicalAddress(address), 4 * kPage};
    size_t soft_rounds = 0;
    for (const bool allow_soft : {false, true}) {
      for (int round = 0; round < 4; ++round) {
        std::vector<PhysicalRange> soft;
        const auto watch = [&] {
          if (allow_soft) {
            context.WatchPhysicalWritesSoft({&range, 1}, soft);
          } else {
            context.WatchPhysicalWrites(range);
          }
        };
        watch();
        // What the title's emitter buffer code does: ask, and lock or unlock by the answer.
        c.Kernel("MmSetAddressProtect", {address, 4 * kPage, 0x4});
        CHECK(c.Kernel("MmQueryAddressProtect", {address}) == 0x4);
        CHECK(c.Kernel("MmQueryAddressProtect", {address + 3 * kPage}) == 0x4);
        watch();
        CHECK(c.Kernel("MmQueryAddressProtect", {address}) == 0x4);
        c.Kernel("MmSetAddressProtect", {address, 4 * kPage, 0x402});
        CHECK(c.Kernel("MmQueryAddressProtect", {address}) == 0x402);
        soft.clear();
        c.Kernel("MmSetAddressProtect", {address, 4 * kPage, 0x4});
        c.Kernel("MmSetAddressProtect", {address, 4 * kPage, 0x402});
        watch();
        soft_rounds += !soft.empty();
        CHECK(c.Kernel("MmQueryAddressProtect", {address}) == 0x402);
        CHECK(c.Kernel("MmQueryAddressProtect", {address + 3 * kPage}) == 0x402);
      }
    }
    CHECK(soft_rounds == 4);
    c.Kernel("MmFreePhysicalMemory", {0, address});
  });
}

namespace {

/** Shared memory that copies the bytes a draw would see, as the D3D12 one does. */
class CopyingSharedMemory final : public rex::gpu::SharedMemory {
 public:
  CopyingSharedMemory(rex::IPhysicalMemory& memory, rex::IPhysicalWriteWatch& watch)
      : SharedMemory(memory, watch), memory_(memory) {
    InitializeCommon();
    SetSoftWatch(true);
  }
  ~CopyingSharedMemory() override { ShutdownCommon(); }
  using SharedMemory::EndSoftWatchFrame;
  using SharedMemory::kSoftWatchFrames;
  using SharedMemory::SetSoftWatch;

  /** The frame end of the D3D12 command processor. */
  void EndFrame() {
    EndSoftWatchFrame();
    SetSystemPageFlagsValidWithGPUDataWritten();
  }
  u8 Draw(u32 address) {
    REQUIRE(RequestRange(address, 4));
    return copies_[address >> GetPageSizeLog2()];
  }
  u8 Byte(u32 address) const { return copies_[address >> GetPageSizeLog2()]; }
  u32 uploads = 0;
  u32 GetPageSize() const { return u32{1} << GetPageSizeLog2(); }

 protected:
  bool UploadRanges(const std::vector<std::pair<u32, u32>>& ranges) override {
    for (const auto& [first, count] : ranges) {
      MarkRangeValid(first << GetPageSizeLog2(), count << GetPageSizeLog2(), false);
      for (u32 page = first; page < first + count; ++page) {
        std::byte value{};
        if (!memory_.CopyFromPhysical(page << GetPageSizeLog2(), {&value, 1})) {
          return false;
        }
        copies_[page] = static_cast<u8>(value);
        ++uploads;
      }
    }
    return true;
  }

 private:
  rex::IPhysicalMemory& memory_;
  std::vector<u8> copies_ = std::vector<u8>(kBufferSize >> 12);
};

rex::gpu::Shader* ShaderOf(u8 byte) {
  static char shaders[256];
  return reinterpret_cast<rex::gpu::Shader*>(&shaders[byte]);
}

}  // namespace

REX_TEST_CASE("a draw sees each rewrite of a soft watched buffer at once", "[gpu][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  const u32 address = title.Physical(0);
  for (u8 value = 1; value < 120; ++value) {
    REQUIRE(title.Protect(0, kPage, kReadWrite));
    *title.Host(0) = value;
    REQUIRE(title.Protect(0, kPage, kLocked));
    CHECK(shared.Draw(address) == value);
    // From the second lock on the host page is never protected.
    CHECK((title.Access(0) == PageAccess::kReadWrite) == (value > 1));
    // Two rewrites in a frame. However many frames pass, a page in use does not go back to a hard
    // watch.
    if (value % 2 == 0) {
      shared.EndFrame();
      CHECK(title.Access(0) == PageAccess::kReadWrite);
    }
  }
}

REX_TEST_CASE("a write that no lock announces shows in the next frame", "[gpu][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  const u32 address = title.Physical(0);
  title.Cycle(0);
  CHECK(shared.Draw(address) == 0);
  REQUIRE(title.Access(0) == PageAccess::kReadWrite);
  shared.EndFrame();
  // Many frames later than the last lock the refresh still covers the page.
  for (u8 value = 1; value < 40; ++value) {
    INFO("frame " << static_cast<int>(value));
    *reinterpret_cast<volatile u8*>(title.Host(0)) = value;
    shared.EndFrame();
    CHECK(shared.Draw(address) == value);
  }
}

REX_TEST_CASE("a soft watched page the title leaves alone goes back to a hard watch",
              "[gpu][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  const u32 address = title.Physical(0);
  title.Cycle(0);
  shared.Draw(address);
  u32 frames = 0;
  while (title.Access(0) == PageAccess::kReadWrite && frames < 100) {
    shared.EndFrame();
    shared.Draw(address);
    ++frames;
  }
  CHECK(frames >= CopyingSharedMemory::kSoftWatchFrames);
  CHECK(frames <= 2 * CopyingSharedMemory::kSoftWatchFrames);
  CHECK(title.context.ArePhysicalWritesWatched({address, 4}));
  // It is copied once more at most and then stays valid.
  shared.EndFrame();
  shared.Draw(address);
  const u32 uploads = shared.uploads;
  for (int i = 0; i < 40; ++i) {
    shared.EndFrame();
    shared.Draw(address);
  }
  CHECK(shared.uploads == uploads);
}

REX_TEST_CASE("a shader on a soft watched page is loaded again after a plain write",
              "[gpu][shader_cache][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  rex::gpu::GuestShaderCache cache(shared, title.context);
  // The page holds a dynamic buffer and microcode.
  const u32 address = title.Physical(0);
  const u32 buffer = address + 0x800;
  int loads = 0;
  const auto get = [&] {
    return cache.Get(rex::xenos::ShaderType::kVertex, address, 16, [&] {
      ++loads;
      return ShaderOf(*title.Host(0));
    });
  };
  title.Cycle(0);
  shared.Draw(buffer);
  REQUIRE(title.Access(0) == PageAccess::kReadWrite);

  *title.Host(0) = 1;
  CHECK(get() == ShaderOf(1));
  // The cache only keeps it behind a hard watch, and the draws do not take that away.
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  shared.EndFrame();
  shared.Draw(buffer);
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  CHECK(get() == ShaderOf(1));
  CHECK(loads == 1);
  *reinterpret_cast<volatile u8*>(title.Host(0)) = 2;
  CHECK(get() == ShaderOf(2));
  CHECK(loads == 2);

  // The same through locks, with the buffer drawn between them.
  for (u8 value = 3; value < 20; ++value) {
    REQUIRE(title.Protect(0, kPage, kReadWrite));
    *title.Host(0) = value;
    REQUIRE(title.Protect(0, kPage, kLocked));
    shared.Draw(buffer);
    CHECK(get() == ShaderOf(value));
    *reinterpret_cast<volatile u8*>(title.Host(0)) = static_cast<u8>(value + 100);
    CHECK(get() == ShaderOf(static_cast<u8>(value + 100)));
  }
}

REX_TEST_CASE("a texture on a soft watched page fires on a plain write", "[gpu][soft_watch]") {
  TitlePages title(4 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  title.Cycle(0, 4);
  // Page 0 was drawn as a buffer before, page 1 was not.
  shared.Draw(title.Physical(0));
  REQUIRE(title.Access(0) == PageAccess::kReadWrite);
  const std::array<std::pair<u32, u32>, 2> ranges{
      {{title.Physical(1), kPage}, {title.Physical(0), kPage}}};
  REQUIRE(shared.RequestRangesForConversion(ranges.data(), ranges.size()));
  int fired = 0;
  {
    const rex::ScopeGuard lock = shared.AcquireLock();
    REQUIRE(shared.IsRangeValid(lock, title.Physical(0), 2 * kPage));
    for (u32 page = 0; page < 2; ++page) {
      shared.WatchMemoryRange(
          lock, title.Physical(page), kPage,
          [](void* context, void*, rex::u64, bool) { ++*static_cast<int*>(context); }, &fired,
          nullptr, 0);
    }
  }
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  CHECK(title.Access(1) == PageAccess::kReadOnly);
  // A fault ends the watches around the page too, so each page needs its own round.
  *reinterpret_cast<volatile u8*>(title.Host(GENERATE(0u, 1u))) = 1;
  CHECK(fired == 2);
  // Buffers drawn afterwards are soft watched again.
  CHECK(title.Access(2) == PageAccess::kReadWrite);
  shared.Draw(title.Physical(2));
  CHECK(title.Access(2) == PageAccess::kReadWrite);
  CHECK_FALSE(title.context.ArePhysicalWritesWatched({title.Physical(2), 4}));
}

REX_TEST_CASE("pages written by the GPU have hard watches and stay valid", "[gpu][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  const u32 address = title.Physical(0);
  title.Cycle(0);
  shared.Draw(address);
  REQUIRE(title.Access(0) == PageAccess::kReadWrite);
  shared.RangeWrittenByGPU(address, kPage);
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  const u32 uploads = shared.uploads;
  for (int i = 0; i < 40; ++i) {
    shared.EndFrame();
    shared.Draw(address);
  }
  CHECK(shared.uploads == uploads);
}

REX_TEST_CASE("a soft watch marks its 16 MB block for the frame end refresh",
              "[gpu][soft_watch]") {
  rex::test::ReleaseTestMemory();
  {
    rex::test::FakeTitleContext title(rex::test::GetTestMemory());
    CopyingSharedMemory shared(title, title);
    constexpr u32 kSoft = 0x02100000;
    constexpr u32 kPeer = 0x02200000;
    constexpr u32 kOtherBlock = 0x04100000;
    shared.Draw(kPeer);
    shared.Draw(kOtherBlock);
    shared.SetSystemPageFlagsValidWithGPUDataWritten();
    shared.Draw(kPeer);
    CHECK(shared.uploads == 2);

    title.soft_watches = true;
    shared.Draw(kSoft);
    CHECK(shared.uploads == 3);
    shared.SetSystemPageFlagsValidWithGPUDataWritten();
    shared.Draw(kOtherBlock);
    CHECK(shared.uploads == 3);
    shared.Draw(kSoft);
    shared.Draw(kPeer);
    CHECK(shared.uploads == 5);

    // The kill switch asks for hard watches only.
    shared.SetSoftWatch(false);
    title.soft_requests = 0;
    shared.InvalidateAllPages();
    shared.Draw(kSoft);
    CHECK(title.soft_requests == 0);
  }
  rex::test::ReleaseTestMemory();
}

REX_TEST_CASE("protecting a hard watched page with read-only write-combine keeps host read-only",
              "[kernel][soft_watch]") {
  const u32 guest_page = GENERATE(kPage, 16 * kPage);
  const u32 page_stride = guest_page / kPage;
  TitlePages title(2 * guest_page, guest_page);
  CountingListener listener;
  const rex::ScopeGuard handle = title.context.AddWriteListener(listener);

  // Page 0 is hard-watched; marking it kLocked (0x402 = READONLY|WRITECOMBINE) must not drop
  // the host PAGE_READONLY protection even though ToPageAccess(0x402) is kReadWrite.
  title.WatchHard(0, page_stride);
  REQUIRE(title.Access(0) == PageAccess::kReadOnly);
  REQUIRE(title.Protect(0, guest_page, kLocked));
  CHECK(title.Table(0) == kLocked);
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  CHECK(title.context.ArePhysicalWritesWatched({title.Physical(0), guest_page}));

  // A plain CPU write must still fault and notify the listener.
  const size_t before = listener.ranges.size();
  *reinterpret_cast<volatile u8*>(title.Host(0)) = 0x42;
  CHECK(listener.ranges.size() == before + 1);
  CHECK(title.Access(0) == PageAccess::kReadWrite);

  // Mixed range: page 0 hard-watched, page 1 unwatched no-access (0x01). Protecting both
  // with kLocked must keep page 0 host-read-only while restoring page 1 to host-read-write.
  REQUIRE(title.Protect(0, guest_page, kReadWrite));
  REQUIRE(title.Protect(page_stride, guest_page, rex::kernel::kMemoryProtectNoAccess));
  REQUIRE(title.Access(page_stride) == PageAccess::kNoAccess);
  title.WatchHard(0, page_stride);
  REQUIRE(title.Access(0) == PageAccess::kReadOnly);
  REQUIRE(title.Protect(0, 2 * guest_page, kLocked));
  CHECK(title.Access(0) == PageAccess::kReadOnly);
  CHECK(title.Access(page_stride) == PageAccess::kReadWrite);
}

REX_TEST_CASE("conversion uploads a plain write made while a page was soft watched",
              "[gpu][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  const u32 address = title.Physical(0);

  *title.Host(0) = 0x11;
  title.Cycle(0);
  REQUIRE(shared.Draw(address) == 0x11);
  REQUIRE(title.Access(0) == PageAccess::kReadWrite);

  // Plain CPU write without Protect or EndFrame while soft-watched.
  *reinterpret_cast<volatile u8*>(title.Host(0)) = 0x5A;
  const std::pair<u32, u32> range{address, kPage};
  REQUIRE(shared.RequestRangesForConversion(&range, 1));
  CHECK(shared.Byte(address) == 0x5A);
  CHECK(title.Access(0) == PageAccess::kReadOnly);
}

REX_TEST_CASE("unwatched read-only physical pages invalidate shared memory on unlock and release",
              "[gpu][kernel][soft_watch]") {
  // Part 1: Protect from pure read-only (0x02, unwatched) to read-write must invalidate.
  {
    TitlePages title(2 * kPage, kPage);
    CopyingSharedMemory shared(title.context, title.context);
    const u32 address = title.Physical(0);
    *title.Host(0) = 0x11;
    REQUIRE(title.Protect(0, kPage, rex::kernel::kMemoryProtectRead));
    REQUIRE(shared.Draw(address) == 0x11);
    CHECK_FALSE(title.context.ArePhysicalWritesWatched({address, kPage}));

    REQUIRE(title.Protect(0, kPage, kReadWrite));
    *title.Host(0) = 0x22;
    CHECK(shared.Draw(address) == 0x22);
    CHECK(title.Access(0) == PageAccess::kReadOnly);
  }

  // Part 2: Releasing a read-only (unwatched) physical allocation must invalidate shared memory
  // so a reused allocation uploads fresh bytes and arms a hard watch.
  {
    rex::test::KernelFixture fixture;
    auto& memory = *StateOf(fixture.GetRuntime()).GetAddressSpace();
    rex::kernel::TitleContext context(fixture.GetRuntime());
    CopyingSharedMemory shared(context, context);
    auto* heap = memory.LookupHeapByType(true, kPage);
    REQUIRE(heap != nullptr);

    u32 addr1 = 0;
    REQUIRE(heap->Alloc(kPage, kPage,
                        rex::kernel::kMemoryAllocationReserve | rex::kernel::kMemoryAllocationCommit,
                        kReadWrite, false, &addr1));
    const u32 phys1 = memory.GetPhysicalAddress(addr1);
    *memory.TranslateVirtual<u8*>(addr1) = 0x33;
    REQUIRE(heap->Protect(addr1, kPage, rex::kernel::kMemoryProtectRead));
    REQUIRE(shared.Draw(phys1) == 0x33);
    CHECK_FALSE(context.ArePhysicalWritesWatched({phys1, kPage}));

    REQUIRE(heap->Release(addr1));

    u32 addr2 = 0;
    REQUIRE(heap->Alloc(kPage, kPage,
                        rex::kernel::kMemoryAllocationReserve | rex::kernel::kMemoryAllocationCommit,
                        kReadWrite, false, &addr2));
    REQUIRE(memory.GetPhysicalAddress(addr2) == phys1);
    *memory.TranslateVirtual<u8*>(addr2) = 0x44;
    const std::pair<u32, u32> range{phys1, kPage};
    REQUIRE(shared.RequestRangesForConversion(&range, 1));
    CHECK(shared.Byte(phys1) == 0x44);

    size_t len = kPage;
    PageAccess access = PageAccess::kNoAccess;
    REQUIRE(rex::memory::QueryProtect(memory.TranslateVirtual<u8*>(addr2), len, access));
    CHECK(access == PageAccess::kReadOnly);
    REQUIRE(heap->Release(addr2));
  }
}

REX_TEST_CASE("prefetch skips gpu-written pages and physical alloc invalidates prefetched freed pages",
              "[gpu][kernel][soft_watch]") {
  // Part 1: A GPU-written frontbuffer requested for display is not recorded into upload_history_
  // and therefore is not speculatively prefetched from zeroed guest RAM after being released.
  {
    rex::test::KernelFixture fixture;
    auto& memory = *StateOf(fixture.GetRuntime()).GetAddressSpace();
    rex::kernel::TitleContext context(fixture.GetRuntime());
    CopyingSharedMemory shared(context, context);
    auto* heap = memory.LookupHeapByType(true, kPage);
    REQUIRE(heap != nullptr);

    // Enable prefetch recording.
    CHECK(shared.PrefetchFrameUploads(true) == 0);

    u32 addr = 0;
    REQUIRE(heap->Alloc(kPage, kPage,
                        rex::kernel::kMemoryAllocationReserve | rex::kernel::kMemoryAllocationCommit,
                        kReadWrite, false, &addr));
    const u32 phys = memory.GetPhysicalAddress(addr);
    *memory.TranslateVirtual<u8*>(addr) = 0x00;

    // GPU resolves into the frontbuffer, then swap loads it.
    shared.RangeWrittenByGPU(phys, kPage);
    const std::pair<u32, u32> range{phys, kPage};
    REQUIRE(shared.RequestRangesForConversion(&range, 1));
    CHECK(shared.PrefetchFrameUploads(true) == 0);

    // Title frees the old frontbuffer; two frames later prefetch must upload 0 pages.
    REQUIRE(heap->Release(addr));
    CHECK(shared.PrefetchFrameUploads(true) == 0);
    CHECK(shared.PrefetchFrameUploads(true) == 0);
  }

  // Part 2: Even when a CPU-uploaded range IS prefetched while freed (marking valid=1 with no
  // write watch), reallocating those physical pages via AllocRange / Alloc / AllocFixed must
  // invalidate SharedMemory so writes to the new allocation are uploaded and hard-watched.
  {
    rex::test::KernelFixture fixture;
    auto& memory = *StateOf(fixture.GetRuntime()).GetAddressSpace();
    rex::kernel::TitleContext context(fixture.GetRuntime());
    CopyingSharedMemory shared(context, context);
    auto* heap = memory.LookupHeapByType(true, kPage);
    REQUIRE(heap != nullptr);

    CHECK(shared.PrefetchFrameUploads(true) == 0);

    // Initial CPU allocation, uploaded and recorded into upload_history_.
    const u32 addr1 = memory.AllocPhysical(kPage, kPage, kReadWrite, 0, 0xFFFFFFFFu, kPage);
    REQUIRE(addr1 != 0);
    const u32 phys = memory.GetPhysicalAddress(addr1);
    *memory.TranslateVirtual<u8*>(addr1) = 0x11;
    const std::pair<u32, u32> range{phys, kPage};
    REQUIRE(shared.RequestRangesForConversion(&range, 1));
    CHECK(shared.Byte(phys) == 0x11);
    CHECK(shared.PrefetchFrameUploads(true) == 0);  // history[0] -> history[1]

    // Release and overwrite raw physical RAM with zeros (simulating unallocated zeroed memory).
    REQUIRE(heap->Release(addr1));
    *memory.TranslatePhysical<u8*>(phys) = 0x00;
    // Prefetch runs while unallocated: shifts history[1] -> history[2] and uploads zeros with
    // zero write watches armed.
    REQUIRE(shared.PrefetchFrameUploads(true) == 1);
    CHECK(shared.Byte(phys) == 0x00);
    CHECK_FALSE(context.ArePhysicalWritesWatched({phys, kPage}));

    // Reallocate the exact same physical page via AllocPhysical (PhysicalHeap::AllocRange), write
    // movie data, and convert. Without AllocRange invalidation, this would stay stuck at 0x00.
    const u32 addr2 = memory.AllocPhysical(kPage, kPage, kReadWrite, 0, 0xFFFFFFFFu, kPage);
    REQUIRE(addr2 != 0);
    REQUIRE(memory.GetPhysicalAddress(addr2) == phys);
    *memory.TranslateVirtual<u8*>(addr2) = 0x77;
    REQUIRE(shared.RequestRangesForConversion(&range, 1));
    CHECK(shared.Byte(phys) == 0x77);
    CHECK(context.ArePhysicalWritesWatched({phys, kPage}));

    // A subsequent CPU write (next movie frame) must fault and upload fresh data.
    *reinterpret_cast<volatile u8*>(memory.TranslateVirtual<u8*>(addr2)) = 0x88;
    REQUIRE(shared.RequestRangesForConversion(&range, 1));
    CHECK(shared.Byte(phys) == 0x88);
    REQUIRE(heap->Release(addr2));
  }
}

REX_TEST_CASE("protecting pure read-only physical memory to write-combine invalidates shared memory",
              "[gpu][kernel][soft_watch]") {
  TitlePages title(2 * kPage, kPage);
  CopyingSharedMemory shared(title.context, title.context);
  const u32 address = title.Physical(0);

  *title.Host(0) = 0x11;
  REQUIRE(title.Protect(0, kPage, rex::kernel::kMemoryProtectRead));
  REQUIRE(shared.Draw(address) == 0x11);
  CHECK_FALSE(title.context.ArePhysicalWritesWatched({address, kPage}));

  // Transitioning 0x02 (host kReadOnly) -> 0x402 (kLocked, host kReadWrite) makes the page
  // host-writable without a watch, so SharedMemory must be invalidated.
  REQUIRE(title.Protect(0, kPage, kLocked));
  *reinterpret_cast<volatile u8*>(title.Host(0)) = 0x55;
  CHECK(shared.Draw(address) == 0x55);
}

REX_TEST_CASE("host physical writes invalidate unwatched shared memory pages",
              "[gpu][kernel][soft_watch]") {
  // Part 1: TitleContext::CopyToPhysical into an unwatched pure read-only (0x02) physical page
  // cached in SharedMemory must force-invalidate SharedMemory so the next draw uploads new data.
  {
    TitlePages title(2 * kPage, kPage);
    CopyingSharedMemory shared(title.context, title.context);
    const u32 address = title.Physical(0);

    *title.Host(0) = 0x11;
    REQUIRE(title.Protect(0, kPage, rex::kernel::kMemoryProtectRead));
    REQUIRE(shared.Draw(address) == 0x11);
    CHECK_FALSE(title.context.ArePhysicalWritesWatched({address, kPage}));

    const std::array<std::byte, 1> payload{std::byte{0x66}};
    REQUIRE(title.context.CopyToPhysical(address, payload).has_value());
    CHECK(shared.Draw(address) == 0x66);
  }

  // Part 2: PhysicalHeap::TriggerCallbacks(..., force_invalidate = true) on an unwatched
  // GPU-written read-only page (as used by FileObject::Read and savestate::InvalidateGpu) must
  // clear the stale GPU-valid bit while still returning false when no watch was armed.
  {
    rex::test::KernelFixture fixture;
    auto& memory = *StateOf(fixture.GetRuntime()).GetAddressSpace();
    rex::kernel::TitleContext context(fixture.GetRuntime());
    CopyingSharedMemory shared(context, context);

    const u32 addr = memory.AllocPhysical(kPage, kPage, rex::kernel::kMemoryProtectRead, 0,
                                          0xFFFFFFFFu, kPage);
    REQUIRE(addr != 0);
    const u32 phys = memory.GetPhysicalAddress(addr);
    auto* heap = memory.LookupHeap(addr);
    REQUIRE(heap != nullptr);
    REQUIRE(heap->GetHeapType() == rex::kernel::HeapType::kGuestPhysical);
    auto* phys_heap = static_cast<rex::kernel::PhysicalHeap*>(heap);

    shared.RangeWrittenByGPU(phys, kPage);
    shared.EndFrame();
    CHECK_FALSE(context.ArePhysicalWritesWatched({phys, kPage}));

    *memory.TranslatePhysical<u8*>(phys) = 0x99;
    CHECK_FALSE(phys_heap->TriggerCallbacks(addr, kPage, true, true, true, true));

    const std::pair<u32, u32> range{phys, kPage};
    REQUIRE(shared.RequestRangesForConversion(&range, 1));
    CHECK(shared.Byte(phys) == 0x99);
    REQUIRE(heap->Release(addr));
  }
}

REX_TEST_CASE("repeated GPU resolves on already-watched pages skip WatchPhysicalWrites and handle edge cases",
              "[gpu][soft_watch]") {
  struct CountingWriteWatch final : rex::IPhysicalWriteWatch {
    explicit CountingWriteWatch(rex::IPhysicalWriteWatch& inner) : inner_(inner) {}
    rex::ScopeGuard AddWriteListener(rex::IPhysicalWriteListener& listener) override {
      return inner_.AddWriteListener(listener);
    }
    void WatchPhysicalWrites(PhysicalRange range) override {
      ++hard_watch_calls;
      inner_.WatchPhysicalWrites(range);
    }
    void WatchPhysicalWrites(std::span<const PhysicalRange> ranges) override {
      ++hard_watch_calls;
      inner_.WatchPhysicalWrites(ranges);
    }
    void WatchPhysicalWritesSoft(std::span<const PhysicalRange> ranges,
                                 std::vector<PhysicalRange>& soft_ranges) override {
      ++soft_watch_calls;
      inner_.WatchPhysicalWritesSoft(ranges, soft_ranges);
    }
    bool ArePhysicalWritesWatched(PhysicalRange range) override {
      return inner_.ArePhysicalWritesWatched(range);
    }
    rex::ScopeGuard LockWriteWatches() override { return inner_.LockWriteWatches(); }

    rex::IPhysicalWriteWatch& inner_;
    size_t hard_watch_calls = 0;
    size_t soft_watch_calls = 0;
  };

  TitlePages title(5 * kPage, kPage);
  CountingWriteWatch watch(title.context);
  CopyingSharedMemory shared(title.context, watch);
  const u32 address = title.Physical(0);

  // 1. First resolve sets valid + gpu_written and calls WatchPhysicalWrites once.
  shared.RangeWrittenByGPU(address, 4 * kPage);
  CHECK(watch.hard_watch_calls == 1);
  CHECK(title.context.ArePhysicalWritesWatched({address, 4 * kPage}));

  // 2. Repeated per-frame resolves (e.g. Zack's Shop / Avatar Customize offscreen RTs) skip
  //    WatchPhysicalWrites completely while keeping all pages hard-watched.
  for (int f = 0; f < 5; ++f) {
    shared.RangeWrittenByGPU(address, 4 * kPage);
    shared.EndFrame();
    CHECK(title.context.ArePhysicalWritesWatched({address, 4 * kPage}));
  }
  CHECK(watch.hard_watch_calls == 1);

  // 3. A CPU write faults and invalidates page 0; the next resolve must re-watch and subsequent
  //    resolves skip again.
  *title.Host(0) = 0x42;
  CHECK(shared.Draw(address) == 0x42);
  const size_t before_rearm = watch.hard_watch_calls;
  shared.RangeWrittenByGPU(address, 4 * kPage);
  CHECK(watch.hard_watch_calls == before_rearm + 1);
  CHECK(title.context.ArePhysicalWritesWatched({address, 4 * kPage}));
  shared.RangeWrittenByGPU(address, 4 * kPage);
  CHECK(watch.hard_watch_calls == before_rearm + 1);

  // 4. If a page in the range has a soft watch, RangeWrittenByGPU must NOT skip; it must clear
  //    the soft watch and promote the page to hard-watched.
  title.Cycle(1);
  shared.Draw(title.Physical(1));
  REQUIRE(title.Access(1) == PageAccess::kReadWrite);
  REQUIRE_FALSE(title.context.ArePhysicalWritesWatched({title.Physical(1), kPage}));
  const size_t before_soft_promote = watch.hard_watch_calls;
  shared.RangeWrittenByGPU(address, 4 * kPage);
  CHECK(watch.hard_watch_calls == before_soft_promote + 1);
  CHECK(title.Access(1) == PageAccess::kReadOnly);
  CHECK(title.context.ArePhysicalWritesWatched({address, 4 * kPage}));

  // 5. Pure read-only page (untouched page 4) at first resolve cannot be hard-watched; when later
  //    protected RW, PhysicalHeap::Protect force-invalidates it so the next resolve re-arms a real hard watch.
  const u32 ro_addr = title.Physical(4);
  REQUIRE(title.Protect(4, kPage, rex::kernel::kMemoryProtectRead));
  const size_t before_ro_first = watch.hard_watch_calls;
  shared.RangeWrittenByGPU(ro_addr, kPage);
  CHECK(watch.hard_watch_calls == before_ro_first + 1);
  CHECK_FALSE(title.context.ArePhysicalWritesWatched({ro_addr, kPage}));

  REQUIRE(title.Protect(4, kPage, kReadWrite));
  shared.RangeWrittenByGPU(ro_addr, kPage);
  CHECK(watch.hard_watch_calls == before_ro_first + 2);
  CHECK(title.context.ArePhysicalWritesWatched({ro_addr, kPage}));
  *title.Host(4) = 0x99;
  CHECK(shared.Draw(ro_addr) == 0x99);
}
