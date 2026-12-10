/**
 * @file        tests/unit/gpu/guest_shader_cache_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License - see LICENSE for details.
 */

#include "rex_test.h"

#include <utility>
#include <vector>

#include "fake_title_context.h"
#include "gpu/xenos/guest_shader_cache.h"
#include "gpu/xenos/shared_memory.h"
#include "test_memory.h"

namespace {

using rex::u32;
using rex::gpu::GuestShaderCache;
using rex::gpu::Shader;
using rex::xenos::ShaderType;

class TestSharedMemory final : public rex::gpu::SharedMemory {
 public:
  explicit TestSharedMemory(rex::test::FakeTitleContext& title) : SharedMemory(title, title) {
    InitializeCommon();
  }

 protected:
  bool UploadRanges(const std::vector<std::pair<u32, u32>>&) override { return true; }
};

// Only the addresses are used.
Shader* FakeShader(u32 number) {
  static char shaders[16];
  return reinterpret_cast<Shader*>(&shaders[number]);
}

struct CacheFixture {
  CacheFixture() { rex::test::ReleaseTestMemory(); }
  ~CacheFixture() { rex::test::ReleaseTestMemory(); }

  /** Gets a shader whose bytes are those of FakeShader(number) now. */
  Shader* Get(u32 address, u32 number, u32 dword_count = 16, ShaderType type = ShaderType::kVertex) {
    return cache.Get(type, address, dword_count, [&] {
      ++loads;
      return FakeShader(number);
    });
  }
  /** A write by the title, with the callback the watch makes. */
  void Write(u32 address, u32 length) {
    title.listeners.at(0)->OnPhysicalWrite({address, length}, true);
  }

  rex::test::FakeTitleContext title{rex::test::GetTestMemory()};
  TestSharedMemory shared{title};
  GuestShaderCache cache{shared, title};
  int loads = 0;
};

constexpr u32 kAddress = 0x123000;

}  // namespace

REX_TEST_CASE_METHOD(CacheFixture, "a shader is read once while nothing writes its page",
                     "[gpu][shader_cache]") {
  CHECK(Get(kAddress, 1) == FakeShader(1));
  CHECK(title.watched.size() == 1);
  CHECK(title.watched[0].address == kAddress);
  CHECK(title.watched[0].length == 64);
  for (int i = 0; i < 100; ++i) {
    CHECK(Get(kAddress, 2) == FakeShader(1));
  }
  // The same memory through another mirror.
  CHECK(Get(kAddress | 0xA0000000, 2) == FakeShader(1));
  Write(kAddress - 0x1000, 0x1000);
  Write(kAddress + 0x1000, 0x1000);
  CHECK(Get(kAddress, 2) == FakeShader(1));
  CHECK(loads == 1);
}

REX_TEST_CASE_METHOD(CacheFixture, "a write to any page of a shader makes the next load read it",
                     "[gpu][shader_cache]") {
  // From the last dword of one page to the first of the third.
  constexpr u32 kStart = kAddress + 0xFFC;
  constexpr u32 kDwords = 1 + 1024 + 1;
  for (const u32 page : {0u, 1u, 2u}) {
    INFO("page " << page);
    cache.Clear();
    loads = 0;
    REQUIRE(Get(kStart, 1, kDwords) == FakeShader(1));
    REQUIRE(Get(kStart, 2, kDwords) == FakeShader(1));
    Write(kAddress + page * 0x1000, 4);
    CHECK(Get(kStart, 2, kDwords) == FakeShader(2));
    CHECK(loads == 2);
  }
}

REX_TEST_CASE_METHOD(CacheFixture, "a write of the emulator itself makes the next load read",
                     "[gpu][shader_cache]") {
  REQUIRE(Get(kAddress, 1) == FakeShader(1));
  cache.NoteWrite(kAddress + 0x1000, 4);
  cache.NoteWrite(kAddress, 0);
  CHECK(Get(kAddress, 2) == FakeShader(1));
  cache.NoteWrite((kAddress + 0xFFC) | 0xC0000000, 4);
  CHECK(Get(kAddress, 2) == FakeShader(2));
}

REX_TEST_CASE_METHOD(CacheFixture, "a GPU write to the page makes the next load read",
                     "[gpu][shader_cache]") {
  REQUIRE(Get(kAddress, 1) == FakeShader(1));
  shared.RangeWrittenByGPU(kAddress, 0x1000);
  CHECK(Get(kAddress, 2) == FakeShader(2));
}

REX_TEST_CASE_METHOD(CacheFixture, "a shader in memory the watch does not cover is always read",
                     "[gpu][shader_cache]") {
  title.writes_watched = false;
  for (u32 i = 0; i < 12; ++i) {
    CHECK(Get(kAddress, i) == FakeShader(i));
  }
  CHECK(loads == 12);
}

REX_TEST_CASE_METHOD(CacheFixture, "a write while the bytes are read is not lost",
                     "[gpu][shader_cache]") {
  Shader* const torn = cache.Get(ShaderType::kVertex, kAddress, 16, [&] {
    Write(kAddress, 4);
    return FakeShader(1);
  });
  CHECK(torn == FakeShader(1));
  CHECK(Get(kAddress, 2) == FakeShader(2));
}

REX_TEST_CASE_METHOD(CacheFixture, "the size and the type of a load are part of its identity",
                     "[gpu][shader_cache]") {
  REQUIRE(Get(kAddress, 1, 16) == FakeShader(1));
  CHECK(Get(kAddress, 2, 17) == FakeShader(2));
  CHECK(Get(kAddress, 3, 16, ShaderType::kPixel) == FakeShader(3));
  CHECK(Get(kAddress + 4, 4, 16) == FakeShader(4));
}

REX_TEST_CASE_METHOD(CacheFixture, "shaders that share a slot stay apart", "[gpu][shader_cache]") {
  // More places than the cache has entries.
  for (int pass = 0; pass < 2; ++pass) {
    for (u32 i = 0; i < 5000; ++i) {
      REQUIRE(Get(kAddress + i * 0x40, i % 13) == FakeShader(i % 13));
    }
    // One address with more sizes than that.
    for (u32 i = 1; i < 5000; ++i) {
      REQUIRE(Get(kAddress, i % 11, i) == FakeShader(i % 11));
    }
  }
}

REX_TEST_CASE_METHOD(CacheFixture, "a cleared cache reads every shader again",
                     "[gpu][shader_cache]") {
  REQUIRE(Get(kAddress, 1) == FakeShader(1));
  cache.Clear();
  CHECK(Get(kAddress, 2) == FakeShader(2));
}

REX_TEST_CASE_METHOD(CacheFixture, "a failed load is not kept", "[gpu][shader_cache]") {
  CHECK(cache.Get(ShaderType::kVertex, kAddress, 16, [] { return static_cast<Shader*>(nullptr); }) ==
        nullptr);
  CHECK(Get(kAddress, 2) == FakeShader(2));
}

REX_TEST_CASE_METHOD(CacheFixture, "sizes that cannot be kept are read every time",
                     "[gpu][shader_cache]") {
  CHECK(Get(kAddress, 1, 0) == FakeShader(1));
  CHECK(Get(kAddress, 2, 0) == FakeShader(2));
  CHECK(Get(kAddress, 1, 0xFFFF) == FakeShader(1));
  CHECK(Get(kAddress, 2, 0xFFFF) == FakeShader(2));
  // Past the end of physical memory.
  CHECK(Get(0x1FFFFFFC, 1, 2) == FakeShader(1));
  CHECK(Get(0x1FFFFFFC, 2, 2) == FakeShader(2));
  CHECK(Get(0x1FFFFFFC, 3, 1) == FakeShader(3));
  CHECK(title.watched.size() == 1);
}

REX_TEST_CASE_METHOD(CacheFixture, "a page that is written often is watched less often",
                     "[gpu][shader_cache]") {
  for (u32 i = 0; i < 1000; ++i) {
    REQUIRE(Get(kAddress, i % 7) == FakeShader(i % 7));
    Write(kAddress, 4);
  }
  CHECK(loads == 1000);
  CHECK(title.watched.size() < 20);
  // It is kept again once the writes stop.
  for (u32 i = 0; i < 2100; ++i) {
    REQUIRE(Get(kAddress, 5) == FakeShader(5));
  }
  loads = 0;
  CHECK(Get(kAddress, 6) == FakeShader(5));
  CHECK(loads == 0);
}

REX_TEST_CASE("a destroyed shader cache gets no more writes", "[gpu][shader_cache]") {
  rex::test::ReleaseTestMemory();
  {
    rex::test::FakeTitleContext title(rex::test::GetTestMemory());
    TestSharedMemory shared(title);
    {
      GuestShaderCache cache(shared, title);
      cache.Get(ShaderType::kVertex, kAddress, 16, [] { return FakeShader(1); });
    }
    title.listeners.at(0)->OnPhysicalWrite({kAddress, 4}, true);
  }
  rex::test::ReleaseTestMemory();
}
