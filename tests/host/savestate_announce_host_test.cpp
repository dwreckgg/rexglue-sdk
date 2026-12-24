// Host test for rex::savestate T8: the announce and the detector (design 6.5; plan T8 and G1-F; briefs t8-brief.md
// and t8-table-ruling.md).
//
// Run through run_savestate_announce_test.bat, which compiles this file, rex/types.h and rex/memory/utils.h WITH
// REX_SAVESTATE_ANNOUNCE defined (as the DLL's site targets compile them). With no argument the exe is the driver: it
// starts itself once for each mode, so every check sees the state production code made (there is no test-only
// reset; group e writes g_on itself, said there). Each mode but "off"'s first half builds a guest space laid out as
// Memory::MapViews lays it out and calls Enable on it. The driver prints every child line, then
// "savestate_announce: N checks, F failures", and exits non-zero when F is not 0, when a child crashed, or when a
// check group did not run.
//
// Host writes are made the way the SDK's host code makes them: through rex::memory::store, store_and_swap and
// endian_store's assignment (the announce inside them), or by hand: BeforeHostWrite(pointer, length) and then the
// raw write. "The miss ran before the write" is shown by a load: the page is written in frame 1, Boundary(2), Load(1)
// must give the page's bytes from before the write (the log's copy was taken before the bytes changed).

#define _CRT_SECURE_NO_WARNINGS  // sscanf in the driver
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include <rex/memory/virtual_memory.h>
#include <rex/string/text.h>  // util_copy_truncating (fix round 1, F6)
#include <rex/memory/map_table.h>
#include <rex/savestate.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/memory/endian.h>
#include <rex/types.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/memory/endian.h>

#include <windows.h>

#include <intrin.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "savestate_test_space.h"

#if !defined(REX_SAVESTATE_ANNOUNCE)
#error "this test compiles the helpers with REX_SAVESTATE_ANNOUNCE defined (run_savestate_announce_test.bat)"
#endif

// Test doubles for rexcore's copy_and_swap routines (src/core/memory.cpp, which this runner does not link):
// rex::memory::copy_and_swap<T> (utils.h) names all six, and util_copy_and_swap_* (string/util.h) call it after
// their announce. Each swaps element by element; only the bytes they write matter to group b2.
namespace rex::memory {
template <typename U>
static void SwapEach(void* dest, const void* src, size_t count) {
  for (size_t i = 0; i < count; i++) {
    U v;
    std::memcpy(&v, static_cast<const uint8_t*>(src) + i * sizeof(U), sizeof(U));
    v = rex::byte_swap(v);
    std::memcpy(static_cast<uint8_t*>(dest) + i * sizeof(U), &v, sizeof(U));
  }
}
void copy_and_swap_16_aligned(void* dest, const void* src, size_t count) { SwapEach<uint16_t>(dest, src, count); }
void copy_and_swap_16_unaligned(void* dest, const void* src, size_t count) { SwapEach<uint16_t>(dest, src, count); }
void copy_and_swap_32_aligned(void* dest, const void* src, size_t count) { SwapEach<uint32_t>(dest, src, count); }
void copy_and_swap_32_unaligned(void* dest, const void* src, size_t count) { SwapEach<uint32_t>(dest, src, count); }
void copy_and_swap_64_aligned(void* dest, const void* src, size_t count) { SwapEach<uint64_t>(dest, src, count); }
void copy_and_swap_64_unaligned(void* dest, const void* src, size_t count) { SwapEach<uint64_t>(dest, src, count); }
}  // namespace rex::memory

static Space g_space;

static uint8_t* Host(uint32_t guest_address) {
  return HostOf(g_space, guest_address);
}

static uint8_t MapAt(uint32_t page) {
  uint8_t* const map = ss::Map();
  return map ? std::atomic_ref<uint8_t>(map[page & 0xFFFFFu]).load(std::memory_order_acquire) : 0xEE;
}

// A store as the generated code makes it (as in T6's test): the byte test, the miss, the store.
static void Store32(uint32_t address, uint32_t value) {
  uint8_t* const map = ss::Map();
  if (map) {
    const uint8_t first = *reinterpret_cast<volatile uint8_t*>(&map[address >> 12]);
    const uint8_t last = *reinterpret_cast<volatile uint8_t*>(&map[(address + 3) >> 12]);
    if (first != 0 || last != 0) {
      rex_savestate_miss(address, 4);
    }
  }
  *reinterpret_cast<volatile uint32_t*>(Host(address)) = value;
}

using PageBytes = std::array<uint8_t, 4096>;

// A page's bytes, read through the host address `page_host` (the page's first byte).
static PageBytes SnapAt(const uint8_t* page_host) {
  PageBytes bytes;
  std::memcpy(bytes.data(), page_host, bytes.size());
  return bytes;
}

static PageBytes Snap(uint32_t page) {
  return SnapAt(Host(page << 12));
}

static bool SameAt(const uint8_t* page_host, const PageBytes& bytes) {
  return std::memcmp(page_host, bytes.data(), bytes.size()) == 0;
}

static bool Same(uint32_t page, const PageBytes& bytes) {
  return SameAt(Host(page << 12), bytes);
}

// Commits a page through the view of `page` and fills it with bytes below 0x80 (a written byte with its top bit set
// always differs).
static bool Prepare(uint32_t page, uint8_t seed) {
  if (!CommitPage(Host(page << 12))) {
    return false;
  }
  uint8_t* const host = Host(page << 12);
  for (uint32_t i = 0; i < 4096; i++) {
    host[i] = uint8_t((i * 7u + seed) & 0x7Fu);
  }
  return true;
}

static bool PrepareAll(std::initializer_list<uint32_t> pages) {
  bool ok = true;
  uint8_t seed = 3;
  for (uint32_t p : pages) {
    ok = Prepare(p, seed) && ok;
    seed = uint8_t(seed + 11);
  }
  CHECK(ok, "precondition: a page could not be committed");
  return ok;
}

static bool SetUp(const char* tag) {
  if (!MakeSpace(g_space, tag)) {
    CHECK(false, "precondition: the guest space could not be made");
    return false;
  }
  const bool on = ss::Enable(SetupOf(g_space));
  CHECK(on, "precondition: Enable failed");
  if (on) {
    ss::Start(10);
  }
  return on;
}

static uint32_t Tid() {
  return uint32_t(GetCurrentThreadId());
}

static const char* SiteName(ss::DetectorSite s) {
  switch (s) {
    case ss::DetectorSite::kHelperKind3:
      return "kHelperKind3";
    case ss::DetectorSite::kCpEventWriteExt:
      return "kCpEventWriteExt";
    case ss::DetectorSite::kCpSampleCountsZpd:
      return "kCpSampleCountsZpd";
    case ss::DetectorSite::kD3d12SampleCountsZpd:
      return "kD3d12SampleCountsZpd";
    case ss::DetectorSite::kD3d12OcclusionResult:
      return "kD3d12OcclusionResult";
    case ss::DetectorSite::kD3d12Memexport:
      return "kD3d12Memexport";
    case ss::DetectorSite::kD3d12ResolveReadback:
      return "kD3d12ResolveReadback";
  }
  return "?";
}

#define CHECK_TRIPLE(stats, i, want_key, want_thread, want_site)                                                  \
  do {                                                                                                            \
    const ss::DetectorTriple& t_ = (stats).triples[(i)];                                                          \
    CHECK(t_.page_key == uint32_t(want_key) && t_.thread == uint32_t(want_thread) && t_.site == (want_site),      \
          "triple %d is (%05X, %u, %s), want (%05X, %u, %s)", int(i), unsigned(t_.page_key), unsigned(t_.thread), \
          SiteName(t_.site), unsigned(want_key), unsigned(want_thread), SiteName(want_site));                    \
  } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Group e: the switch off. First before Enable (no map: every call is a no-op and nothing faults), then after
// Enable with g_on set to 0 by the test for a moment (the only way to see that BeforeHostWrite itself tests the
// flag: before Enable the slow part would find no map and return as well), then g_on back to 1: the same call
// reaches the miss (the positive control).

static void RunOff() {
  BeginGroup("e");
  CHECK(ss::Map() == nullptr && ss::g_on == 0, "precondition: the switch is on before Enable");
  uint8_t buffer[64] = {};
  ss::BeforeHostWrite(buffer, sizeof(buffer));
  ss::BeforeHostWriteSlow(buffer, sizeof(buffer));  // the slow part itself, before Enable: returns, faults nothing
  rex::BE<uint32_t>* field = reinterpret_cast<rex::BE<uint32_t>*>(buffer);
  *field = 0x01020304u;
  rex::memory::store_and_swap<uint32_t>(buffer + 8, 0x05060708u);
  ss::DetectorNote(buffer, 4, ss::DetectorSite::kCpEventWriteExt);
  CHECK(ss::MissCalls() == 0, "before Enable: MissCalls %" PRIu64 ", want 0", ss::MissCalls());
  CHECK(buffer[0] == 1 && buffer[8] == 5, "before Enable: the writes did not land");

  // F10: Enable refuses a Setup whose physical base is not virtual_membase + 0x100000000 (the announce derives the
  // physical view from the table's last row), and places nothing; the right Setup then succeeds.
  if (!MakeSpace(g_space, "off")) {
    CHECK(false, "precondition: the guest space could not be made");
    EndGroup();
    return;
  }
  ss::Setup bad = SetupOf(g_space);
  bad.physical_membase += 0x1000;
  CHECK(!ss::Enable(bad), "Enable accepted physical_membase != virtual_membase + 0x100000000");
  CHECK(ss::Map() == nullptr && ss::g_on == 0, "a refused Enable left the map or the switch on");
  const bool on = ss::Enable(SetupOf(g_space));
  CHECK(on, "Enable refused the right Setup after a refusal");
  if (!on) {
    EndGroup();
    return;
  }
  ss::Start(10);
  const uint32_t page = 0x10010;
  PrepareAll({page});
  ss::Watch(page, 1);
  ss::Boundary(1);
  CHECK(MapAt(page) == 1, "precondition: the page is not armed");
  const uint64_t m0 = ss::MissCalls();
  CHECK(ss::g_armed_any != 0, "precondition: a page is watched and g_armed_any is 0");
  ss::g_armed_any = 0;  // the switch BeforeHostWrite tests: no page watched
  ss::BeforeHostWrite(Host(page << 12), 4);
  ss::g_armed_any = 1;
  CHECK(ss::MissCalls() == m0, "g_armed_any 0: BeforeHostWrite reached the miss (MissCalls +%" PRIu64 ")",
        ss::MissCalls() - m0);
  CHECK(MapAt(page) == 1, "g_armed_any 0: the map byte changed");
  ss::BeforeHostWrite(Host(page << 12), 4);
  CHECK(ss::MissCalls() == m0 + 1, "g_armed_any 1: MissCalls +%" PRIu64 ", want +1 (the positive control)",
        ss::MissCalls() - m0);
  CHECK(MapAt(page) == 0, "g_armed_any 1: the page was not copied (map byte %u)", unsigned(MapAt(page)));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group a: the helpers. Group b: the hand-site patterns.

static void RunHelpers() {
  if (!SetUp("helpers")) {
    return;
  }
  BeginGroup("a");
  {
    const uint32_t p[6] = {0x10001, 0x10002, 0x10003, 0x10004, 0x10005, 0x10006};
    PrepareAll({p[0], p[1], p[2], p[3], p[4], p[5]});
    for (uint32_t page : p) {
      ss::Watch(page, 1);
    }
    ss::Boundary(1);
    PageBytes before[6];
    for (int i = 0; i < 6; i++) {
      before[i] = Snap(p[i]);
    }
    // p[5]: a be-to-be copy (the compiler's copy assignment) is not announced (ruling A3): made first, so the miss
    // count below is that of the five announcing writes alone.
    const rex::BE<uint32_t> source(0xF5F6F7F8u);
    const uint64_t m_copy = ss::MissCalls();
    *reinterpret_cast<rex::BE<uint32_t>*>(Host(p[5] << 12) + 28) = source;
    CHECK(ss::MissCalls() == m_copy && MapAt(p[5]) == 1,
          "a be-to-be copy announced (MissCalls +%" PRIu64 ", map byte %u): the documented hand-site case moved",
          ss::MissCalls() - m_copy, unsigned(MapAt(p[5])));

    const uint64_t m0 = ss::MissCalls();
    rex::memory::store<uint32_t>(Host(p[0] << 12) + 8, 0xA1A2A3A4u);
    rex::memory::store_and_swap<uint32_t>(Host(p[1] << 12) + 12, 0xB1B2B3B4u);
    *reinterpret_cast<rex::BE<uint32_t>*>(Host(p[2] << 12) + 16) = 0xC1C2C3C4u;
    rex::BE<uint32_t>* counter = reinterpret_cast<rex::BE<uint32_t>*>(Host(p[3] << 12) + 20);
    (*counter)++;
    rex::memory::store_and_swap<std::string_view>(Host(p[4] << 12) + 24, std::string_view("\xF0\xF1\xF2"));
    CHECK(ss::MissCalls() == m0 + 5, "five announcing writes: MissCalls +%" PRIu64 ", want +5",
          ss::MissCalls() - m0);
    for (int i = 0; i < 5; i++) {
      CHECK(MapAt(p[i]) == 0, "write %d: page %05X not copied (map byte %u)", i, unsigned(p[i]),
            unsigned(MapAt(p[i])));
      CHECK(!Same(p[i], before[i]), "precondition: write %d did not land", i);
    }
    CHECK(ss::FrameStats(1).pages == 5, "FrameStats(1).pages %u, want 5", unsigned(ss::FrameStats(1).pages));
    ss::Boundary(2);
    const ss::LoadResult r = ss::Load(1);
    CHECK(r == ss::LoadResult::kOk, "Load(1) refused");
    for (int i = 0; i < 5; i++) {
      CHECK(Same(p[i], before[i]), "write %d (page %05X): Load(1) did not give the bytes from before the write", i,
            unsigned(p[i]));
    }
  }
  EndGroup();

  BeginGroup("b");
  {
    // The hand pattern every hand site uses: BeforeHostWrite(pointer, length), then the raw write. The sites' own
    // code is compiled only in the DLL; it is shown by rung 1 (T16, T17), not in Stage 2 (G1-F).
    const uint32_t q[4] = {0x10021, 0x10022, 0x10023, 0x10024};
    PrepareAll({q[0], q[1], q[2], q[3]});
    for (uint32_t page : q) {
      ss::Watch(page, 1);
    }
    ss::Boundary(3);  // Load(1) reopened frame 1; 3 is not 2: every kept frame dropped, frame 3 opens
    PageBytes before[4];
    for (int i = 0; i < 4; i++) {
      before[i] = Snap(q[i]);
    }
    const uint64_t m0 = ss::MissCalls();
    uint8_t* byte_field = Host(q[0] << 12) + 3;  // a one-byte field (current_irql, apc enqueued)
    ss::BeforeHostWrite(byte_field, 1);
    *byte_field = 0x91;
    volatile long* atomic_field = reinterpret_cast<volatile long*>(Host(q[1] << 12) + 16);  // an atomic (lock_count)
    ss::BeforeHostWrite(const_cast<long*>(atomic_field), 4);
    _InterlockedExchange(atomic_field, long(0x92939495));
    uint8_t* range = Host(q[2] << 12);  // a two-page memset (commit zeroing, Memory::Zero)
    ss::BeforeHostWrite(range, 2 * 4096);
    std::memset(range, 0xEE, 2 * 4096);
    CHECK(ss::MissCalls() == m0 + 4, "hand patterns: MissCalls +%" PRIu64 ", want +4", ss::MissCalls() - m0);
    ss::Boundary(4);
    CHECK(ss::Load(3) == ss::LoadResult::kOk, "Load(3) refused");
    for (int i = 0; i < 4; i++) {
      CHECK(Same(q[i], before[i]), "hand pattern page %d: Load(3) did not give the bytes from before the write", i);
    }
  }
  EndGroup();

  BeginGroup("b2");
  {
    // Fix rounds 1 and 2 (F1, F6, E1): the header helpers that announce for their callers, each write starting a
    // few bytes before a page end with BOTH pages watched and armed, so an announce shorter than the write misses
    // the second page: MissCalls +2 per write and Load gives both pages back. The bytes in the second page are,
    // case by case: Zero() 4 of 8; Zero(256) 156; void Zero(100) 90; the truncating copies only their terminator
    // (1 byte for char, 2 for char16_t); the maybe-truncating copies 4 bytes of 8.
    constexpr int kCases = 7;
    const char* const names[kCases] = {
        "MappedPtr<uint64_t>::Zero()",          "MappedPtr<uint64_t>::Zero(256)",
        "MappedPtr<void>::Zero(100)",           "CopyTruncating(char*)",
        "CopyTruncating(char16_t*)",            "CopyAndSwapTruncating(char16_t*)",
        "CopyUnterminated(char*)"};
    uint32_t first[kCases];
    for (int i = 0; i < kCases; i++) {
      first[i] = 0x10050 + 2 * uint32_t(i);
      CHECK(Prepare(first[i], uint8_t(3 + 22 * i)) && Prepare(first[i] + 1, uint8_t(14 + 22 * i)),
            "precondition: pages of case %d not committed", i);
      ss::Watch(first[i], 2);
    }
    ss::Boundary(10);  // Load(3) reopened frame 3; 10 is not 4: every kept frame dropped, frame 10 opens
    PageBytes before[kCases][2];
    for (int i = 0; i < kCases; i++) {
      before[i][0] = Snap(first[i]);
      before[i][1] = Snap(first[i] + 1);
    }
    for (int i = 0; i < kCases; i++) {
      uint8_t* const end = Host((first[i] + 1) << 12);  // the second page's first byte
      const uint32_t end_guest = (first[i] + 1) << 12;
      const uint64_t m = ss::MissCalls();
      switch (i) {
        case 0:
          rex::memory::MappedPtr<uint64_t>(reinterpret_cast<uint64_t*>(end - 4), end_guest - 4).Zero();
          break;
        case 1:
          rex::memory::MappedPtr<uint64_t>(reinterpret_cast<uint64_t*>(end - 100), end_guest - 100).Zero(256);
          break;
        case 2:
          rex::memory::MappedPtr<void>(end - 10, end_guest - 10).Zero(100);
          break;
        case 3:
          rex::string::CopyTruncating(reinterpret_cast<char*>(end - 7), std::string_view("abcdefg"), 8);
          break;
        case 4:
          rex::string::CopyTruncating(reinterpret_cast<char16_t*>(end - 6), std::u16string_view(u"abc"), 4);
          break;
        case 5:
          rex::string::CopyAndSwapTruncating(reinterpret_cast<char16_t*>(end - 6), std::u16string_view(u"abc"),
                                                     4);
          break;
        case 6:
          rex::string::CopyUnterminated(reinterpret_cast<char*>(end - 4), std::string_view("abcdefgh"), 8);
          break;
      }
      CHECK(ss::MissCalls() == m + 2 && MapAt(first[i]) == 0 && MapAt(first[i] + 1) == 0,
            "%s across a page end: MissCalls +%" PRIu64 ", map bytes %u %u (want +2, 0 0)", names[i],
            ss::MissCalls() - m, unsigned(MapAt(first[i])), unsigned(MapAt(first[i] + 1)));
      CHECK(!Same(first[i], before[i][0]) && !Same(first[i] + 1, before[i][1]),
            "precondition: %s did not write both pages", names[i]);
    }
    ss::Boundary(11);
    CHECK(ss::Load(10) == ss::LoadResult::kOk, "Load(10) refused");
    for (int i = 0; i < kCases; i++) {
      CHECK(Same(first[i], before[i][0]) && Same(first[i] + 1, before[i][1]),
            "%s: Load(10) did not give both pages' bytes from before the write (first %d, second %d)", names[i],
            int(Same(first[i], before[i][0])), int(Same(first[i] + 1, before[i][1])));
    }
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group c: the detector.

static void RunDetector() {
  if (!SetUp("detector")) {
    return;
  }
  BeginGroup("c");
  const uint32_t w1 = 0x10031;  // watched, armed
  const uint32_t w2 = 0x10032;  // watched, copied by a guest store this frame (map byte 0: watched, not armed)
  const uint32_t l1 = 0x10033;  // watched at Boundary(1), unwatched before Boundary(2): listed by kept frame 1
  const uint32_t u1 = 0x10034;  // never watched
  PrepareAll({w1, w2, l1, u1});

  // No frame open yet: a kind-3 write and a hand note count nothing anywhere and change no map byte.
  {
    std::thread early([&] {
      ss::SetHostThreadKind(3, "test_early");
      rex::memory::store_and_swap<uint32_t>(Host(w1 << 12), 0x01010101u);
      ss::DetectorNote(Host(w1 << 12), 4, ss::DetectorSite::kCpEventWriteExt);
    });
    early.join();
  }

  ss::Watch(w1, 1);
  ss::Watch(w2, 1);
  ss::Watch(l1, 1);
  ss::Boundary(1);
  ss::Unwatch(l1, 1);
  ss::Boundary(2);
  CHECK(ss::DetectorFrameStats(1).count == 0, "frame 1 counted %u before any write",
        unsigned(ss::DetectorFrameStats(1).count));
  Store32((w2 << 12) + 64, 0x80808080u);  // a guest store copies w2 in frame 2
  CHECK(MapAt(w1) == 1 && MapAt(w2) == 0 && MapAt(l1) == 1 && MapAt(u1) == 0,
        "precondition: map bytes w1 %u w2 %u l1 %u u1 %u, want 1 0 1 0", unsigned(MapAt(w1)), unsigned(MapAt(w2)),
        unsigned(MapAt(l1)), unsigned(MapAt(u1)));
  const uint64_t m0 = ss::MissCalls();
  const ss::LogStats s0 = ss::FrameStats(2);
  const PageBytes w1_before = Snap(w1);

  uint32_t tid = 0;
  std::thread kind3([&] {
    ss::SetHostThreadKind(3, "test_kind3");
    tid = Tid();
    rex::memory::store_and_swap<uint32_t>(Host(w1 << 12) + 4, 0xDEADBEEFu);  // helper, armed page
    rex::memory::store_and_swap<uint32_t>(Host(w2 << 12) + 8, 0xDEADBEEFu);  // helper, watched not armed
    rex::memory::store<uint32_t>(Host(l1 << 12) + 12, 0xCAFEF00Du);          // helper, listed by a kept frame
    rex::memory::store<uint32_t>(Host(u1 << 12) + 16, 0xCAFEF00Du);          // helper, unwatched: nothing
    ss::DetectorNote(Host(w1 << 12) + 32, 4, ss::DetectorSite::kCpEventWriteExt);
    ss::DetectorNote(Host(w1 << 12) + 36, 4, ss::DetectorSite::kD3d12Memexport);
    ss::DetectorNote(Host(w1 << 12) + 40, 4, ss::DetectorSite::kD3d12ResolveReadback);
    ss::DetectorNote(Host(u1 << 12) + 40, 4, ss::DetectorSite::kD3d12ResolveReadback);  // unwatched: nothing
  });
  kind3.join();
  CHECK(tid != 0 && tid != Tid(), "precondition: the kind-3 thread's id");
  CHECK(ss::MissCalls() == m0, "kind 3: the miss ran (MissCalls +%" PRIu64 ")", ss::MissCalls() - m0);
  CHECK(MapAt(w1) == 1 && MapAt(l1) == 1, "kind 3: a map byte changed (w1 %u, l1 %u)", unsigned(MapAt(w1)),
        unsigned(MapAt(l1)));
  CHECK(ss::FrameStats(2).pages == s0.pages, "kind 3: logged (pages %u, was %u)", unsigned(ss::FrameStats(2).pages),
        unsigned(s0.pages));
  CHECK(!Same(w1, w1_before), "precondition: the kind-3 writes did not land");
  const ss::DetectorStats d2 = ss::DetectorFrameStats(2);
  CHECK(d2.count == 6 && d2.kept == 6, "frame 2: count %u kept %u, want 6 6", unsigned(d2.count),
        unsigned(d2.kept));
  if (d2.kept == 6) {
    CHECK_TRIPLE(d2, 0, w1, tid, ss::DetectorSite::kHelperKind3);
    CHECK_TRIPLE(d2, 1, w2, tid, ss::DetectorSite::kHelperKind3);
    CHECK_TRIPLE(d2, 2, l1, tid, ss::DetectorSite::kHelperKind3);
    CHECK_TRIPLE(d2, 3, w1, tid, ss::DetectorSite::kCpEventWriteExt);
    CHECK_TRIPLE(d2, 4, w1, tid, ss::DetectorSite::kD3d12Memexport);
    CHECK_TRIPLE(d2, 5, w1, tid, ss::DetectorSite::kD3d12ResolveReadback);
  }
  CHECK(ss::DetectorFrameStats(1).count == 0, "frame 1 counted %u (the writes were frame 2's)",
        unsigned(ss::DetectorFrameStats(1).count));

  // The cap: 65 notes in frame 3, the first 64 triples kept (the 64th distinct from the 65th).
  ss::Boundary(3);
  std::thread many([&] {
    for (int i = 0; i < 65; i++) {
      const ss::DetectorSite site = i == 63   ? ss::DetectorSite::kD3d12OcclusionResult
                                    : i == 64 ? ss::DetectorSite::kCpSampleCountsZpd
                                              : ss::DetectorSite::kD3d12SampleCountsZpd;
      ss::DetectorNote(Host(w1 << 12) + 4 * i, 4, site);
    }
  });
  many.join();
  const ss::DetectorStats d3 = ss::DetectorFrameStats(3);
  CHECK(d3.count == 65 && d3.kept == 64, "frame 3: count %u kept %u, want 65 64", unsigned(d3.count),
        unsigned(d3.kept));
  CHECK(d3.triples[62].site == ss::DetectorSite::kD3d12SampleCountsZpd &&
            d3.triples[63].site == ss::DetectorSite::kD3d12OcclusionResult,
        "frame 3: triples 62, 63 sites %s %s, want kD3d12SampleCountsZpd kD3d12OcclusionResult",
        SiteName(d3.triples[62].site), SiteName(d3.triples[63].site));
  CHECK(ss::DetectorFrameStats(2).count == 6, "frame 2 (kept) lost its count: %u",
        unsigned(ss::DetectorFrameStats(2).count));

  // Load(2): frame 3 is gone and frame 2 is open again with nothing counted.
  CHECK(ss::Load(2) == ss::LoadResult::kOk, "Load(2) refused");
  CHECK(ss::DetectorFrameStats(3).count == 0 && ss::DetectorFrameStats(3).kept == 0,
        "after Load(2): frame 3 still counted %u", unsigned(ss::DetectorFrameStats(3).count));
  CHECK(ss::DetectorFrameStats(2).count == 0 && ss::DetectorFrameStats(2).kept == 0,
        "after Load(2): the reopened frame 2 still counted %u", unsigned(ss::DetectorFrameStats(2).count));
  ss::Boundary(3);
  CHECK(ss::DetectorFrameStats(3).count == 0, "the new frame 3 counted %u", unsigned(ss::DetectorFrameStats(3).count));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups d and g: keying a host pointer.

static void RunKeys() {
  if (!SetUp("keys")) {
    return;
  }
  BeginGroup("d");
  const uint32_t phys_page = 0xA0200;  // physical 0x00200000
  const uint32_t last_page = 0xBFFFF;  // the last physical page, which the E view reaches at guest 0xFFFFE000
  const uint32_t g_key = ss::PageKey(0xE0300000u);  // group g's page
  const uint32_t range[] = {0xA0310, 0xA0311, 0xA0312, 0xA0313, 0xA0314};  // group g's range and its neighbours
  PrepareAll({phys_page, last_page, g_key, range[0], range[1], range[2], range[3], range[4]});
  // The test space's own check (as T5's group d): the host pointer of guest 0xFFFFE000 and physical_membase +
  // 0x1FFFF000 are one byte of the file, and the guest rule gives the same page.
  // Committed through these pointers first: with a wrong mapping the checks below fail by name, not in a crash.
  uint8_t* const last_host = Host(0xFFFFE000u);
  if (!CommitPage(last_host) || !CommitPage(Host(0xE0300000u))) {
    CHECK(false, "precondition: a page of the E view could not be committed");
    return;
  }
  last_host[100] = 0xA5;
  CHECK(g_space.physical_membase[0x1FFFF000ull + 100] == 0xA5,
        "precondition: the host pointer of guest 0xFFFFE000 is not physical page 0x1FFFF");
  CHECK(ss::PageKey(0xFFFFE000u) == last_page, "precondition: PageKey(0xFFFFE000) = %05X, want %05X",
        unsigned(ss::PageKey(0xFFFFE000u)), unsigned(last_page));
  // Group g's page, the same way.
  Host(0xE0300000u)[200] = 0x5C;
  CHECK(g_space.physical_membase[0x00301000ull + 200] == 0x5C,
        "precondition: the host pointer of guest 0xE0300000 is not physical page 0x00301");
  ss::Watch(phys_page, 1);
  ss::Watch(last_page, 1);
  ss::Watch(g_key, 1);
  for (const uint32_t key : range) {
    ss::Watch(key, 1);
  }
  ss::Boundary(1);
  const PageBytes phys_before = Snap(phys_page);
  const PageBytes last_before = Snap(last_page);
  const PageBytes g_before = Snap(g_key);

  const uint64_t m0 = ss::MissCalls();
  rex::memory::store<uint32_t>(g_space.physical_membase + 0x200000ull + 8, 0xE1E2E3E4u);  // physical host range
  CHECK(ss::MissCalls() == m0 + 1 && MapAt(phys_page) == 0,
        "physical pointer: MissCalls +%" PRIu64 ", map byte %u (want +1, 0)", ss::MissCalls() - m0,
        unsigned(MapAt(phys_page)));
  uint8_t outside[32] = {};
  const uint64_t m1 = ss::MissCalls();
  ss::BeforeHostWrite(outside, sizeof(outside));                              // neither range: the stack
  ss::BeforeHostWrite(g_space.virtual_membase - 16, 16);                      // the map's last bytes
  ss::BeforeHostWrite(g_space.virtual_membase + 0x120000000ull, 4096);        // just past the raw physical view
  CHECK(ss::MissCalls() == m1, "a pointer in neither range reached the miss (+%" PRIu64 ")", ss::MissCalls() - m1);
  ss::BeforeHostWrite(last_host, 0);  // length 0 on an armed page: nothing (A8)
  CHECK(ss::MissCalls() == m1 && MapAt(last_page) == 1, "length 0 reached the miss (+%" PRIu64 ", map byte %u)",
        ss::MissCalls() - m1, unsigned(MapAt(last_page)));
  rex::memory::store<uint32_t>(last_host + 32, 0xD1D2D3D4u);  // guest 0xFFFFE000's host pointer
  CHECK(ss::MissCalls() == m1 + 1 && MapAt(last_page) == 0,
        "host pointer at guest 0xFFFFE000: MissCalls +%" PRIu64 ", map byte of %05X %u (want +1, 0)",
        ss::MissCalls() - m1, unsigned(last_page), unsigned(MapAt(last_page)));
  EndGroup();

  BeginGroup("g");
  // An E0 host pointer (savestate_test_space.h HostOf) gives the key of its A0 alias: guest 0xE0300000 is physical
  // 0x00301000, so A0301.
  CHECK(g_key == 0xA0301, "precondition: PageKey(0xE0300000) = %05X, want A0301", unsigned(g_key));
  const uint64_t m2 = ss::MissCalls();
  rex::memory::store<uint32_t>(Host(0xE0300000u) + 8, 0xC5C6C7C8u);
  CHECK(ss::MissCalls() == m2 + 1 && MapAt(g_key) == 0,
        "E0 host pointer: MissCalls +%" PRIu64 ", map byte of %05X %u (want +1, 0)", ss::MissCalls() - m2,
        unsigned(g_key), unsigned(MapAt(g_key)));
  // A range of three pages, as an item's vertices are written: exactly its pages, neither the one before nor the one
  // after (guest 0xE0310010 + 0x2800: physical 0x00311, 0x00312, 0x00313).
  ss::BeforeHostWrite(Host(0xE0310010u), 0x2800);
  const int before = MapAt(range[0]), first = MapAt(range[1]), mid = MapAt(range[2]), last = MapAt(range[3]),
            after = MapAt(range[4]);
  CHECK(before == 1 && first == 0 && mid == 0 && last == 0 && after == 1,
        "E0 range: map bytes of A0310..A0314 are %d %d %d %d %d, want 1 0 0 0 1", before, first, mid, last, after);
  EndGroup();

  // Both groups: the copies were the bytes from before the writes.
  ss::Boundary(2);
  const bool loaded = ss::Load(1) == ss::LoadResult::kOk;
  BeginGroup("d");
  CHECK(loaded, "Load(1) refused");
  CHECK(Same(phys_page, phys_before), "physical pointer: Load(1) did not give the bytes from before the write");
  CHECK(Same(last_page, last_before), "guest 0xFFFFE000's host pointer: Load(1) did not restore page %05X",
        unsigned(last_page));
  EndGroup();
  BeginGroup("g");
  CHECK(Same(g_key, g_before), "E0 host pointer: Load(1) did not restore page %05X", unsigned(g_key));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group q: the 0xE0000000 view's two edges. The wanted keys are worked out by hand: guest 0xDFFFF000 and 0xFFFFE000 are
// physical page 0x1FFFF, 0xE0000000 is physical page 1, and the last page (0xFFFFF000) takes physical page 0's key.

static void RunEdges() {
  if (!SetUp("edges")) {
    return;
  }
  BeginGroup("q");
  const uint32_t pages[] = {0xA0000, 0xA0001, 0xA0002, 0xBFFFE, 0xBFFFF};
  PrepareAll({pages[0], pages[1], pages[2], pages[3], pages[4]});
  for (const uint32_t page : pages) {
    ss::Watch(page, 1);
  }
  struct Case {
    const char* what;
    uint32_t guest;
    size_t length;
    int want[5];  // the map bytes after the announce: 0 = saved
  };
  const Case cases[] = {
      {"across 0xE0000000", 0xDFFFF800u, 0x1000, {1, 0, 1, 1, 0}},
      {"into the last page", 0xFFFFE800u, 0x1000, {0, 1, 1, 1, 0}},
      {"the last page alone", 0xFFFFF010u, 16, {0, 1, 1, 1, 1}},
  };
  uint32_t frame = 1;
  for (const Case& c : cases) {
    ss::Boundary(frame++);
    int got[5];
    for (int i = 0; i < 5; ++i) {
      got[i] = MapAt(pages[i]);
    }
    CHECK(got[0] == 1 && got[1] == 1 && got[2] == 1 && got[3] == 1 && got[4] == 1,
          "%s: precondition: map bytes %d %d %d %d %d, want all armed", c.what, got[0], got[1], got[2], got[3], got[4]);
    ss::BeforeHostWrite(Host(c.guest), c.length);
    bool same = true;
    for (int i = 0; i < 5; ++i) {
      got[i] = MapAt(pages[i]);
      same = same && got[i] == c.want[i];
    }
    CHECK(same, "%s: map bytes of A0000 A0001 A0002 BFFFE BFFFF are %d %d %d %d %d, want %d %d %d %d %d", c.what, got[0],
          got[1], got[2], got[3], got[4], c.want[0], c.want[1], c.want[2], c.want[3], c.want[4]);
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups f and h: ranges.

static void RunRanges() {
  if (!SetUp("ranges")) {
    return;
  }
  BeginGroup("f");
  const uint32_t f0 = 0x10101, f1 = 0x10102, f2 = 0x10103;
  PrepareAll({f0, f1, f2});
  ss::Watch(f1, 1);
  // Group h's pages are watched before Boundary(1) too: Load(1) writes back only the pages frame 1 lists.
  uint32_t h[16];
  for (uint32_t i = 0; i < 16; i++) {
    h[i] = 0x10200 + i;
    CHECK(Prepare(h[i], uint8_t(i + 1)), "precondition: page %u not committed", unsigned(i));
  }
  ss::Watch(h[0], 1);
  ss::Watch(h[7], 1);
  ss::Watch(h[15], 1);
  ss::Boundary(1);
  const PageBytes f1_before = Snap(f1);
  uint8_t* const start = Host(f0 << 12) + 100;  // f0's tail, f1 whole, f2's head
  const uint64_t m0 = ss::MissCalls();
  ss::BeforeHostWrite(start, 2 * 4096);
  CHECK(ss::MissCalls() == m0 + 1, "three pages, the middle armed: MissCalls +%" PRIu64 ", want +1",
        ss::MissCalls() - m0);
  CHECK(MapAt(f1) == 0 && ss::FrameStats(1).pages == 1, "the middle page not copied (map %u, pages %u)",
        unsigned(MapAt(f1)), unsigned(ss::FrameStats(1).pages));
  std::memset(start, 0xEE, 2 * 4096);
  EndGroup();

  BeginGroup("h");
  CHECK(MapAt(h[0]) == 1 && MapAt(h[7]) == 1 && MapAt(h[15]) == 1 && MapAt(h[1]) == 0,
        "precondition: pages 0, 7, 15 armed and 1 not");
  const PageBytes hb0 = Snap(h[0]), hb7 = Snap(h[7]), hb15 = Snap(h[15]);
  const uint64_t m1 = ss::MissCalls();
  ss::BeforeHostWrite(Host(h[0] << 12), 16 * 4096);
  CHECK(ss::MissCalls() == m1 + 3, "16 pages, 0, 7, 15 armed: MissCalls +%" PRIu64 ", want +3",
        ss::MissCalls() - m1);
  CHECK(MapAt(h[0]) == 0 && MapAt(h[7]) == 0 && MapAt(h[15]) == 0, "not every armed page copied (%u %u %u)",
        unsigned(MapAt(h[0])), unsigned(MapAt(h[7])), unsigned(MapAt(h[15])));
  std::memset(Host(h[0] << 12), 0xEE, 16 * 4096);
  EndGroup();

  ss::Boundary(2);
  const bool loaded = ss::Load(1) == ss::LoadResult::kOk;
  BeginGroup("f");
  CHECK(loaded, "Load(1) refused");
  CHECK(Same(f1, f1_before), "the middle page: Load(1) did not give its bytes from before the write");
  CHECK(Host(f0 << 12)[100] == 0xEE && Host(f2 << 12)[0] == 0xEE, "an unwatched page of the range was written back");
  EndGroup();
  BeginGroup("h");
  CHECK(Same(h[0], hb0) && Same(h[7], hb7) && Same(h[15], hb15), "an armed page of 16 not restored (0 %d, 7 %d, 15 %d)",
        int(Same(h[0], hb0)), int(Same(h[7], hb7)), int(Same(h[15], hb15)));
  EndGroup();

  BeginGroup("r");
  // Fix round 1 (F11): a host range that runs past the raw physical view's end (0x11FFFFFFF) is cut there. Guest
  // page 0 is armed: a walk past the end would key the pages beyond the table to key 0 and miss on it.
  // Fix round 2 (E2): page 0 is committed, so a walk past the end copies it (a FAIL line), not a fault.
  CHECK(Prepare(0, 0x21), "precondition: guest page 0 not committed");
  ss::Watch(0, 1);  // frame 1 is open again (Load(1) above): armed at once
  CHECK(MapAt(0) == 1, "precondition: guest page 0 is not armed");
  const uint64_t m2 = ss::MissCalls();
  ss::BeforeHostWrite(g_space.virtual_membase + 0x11FFFF000ull, 2 * 4096);  // the last physical page and one past it
  CHECK(ss::MissCalls() == m2 && MapAt(0) == 1,
        "a range past 0x11FFFFFFF reached the miss (+%" PRIu64 ", page 0's map byte %u): the clamp is gone",
        ss::MissCalls() - m2, unsigned(MapAt(0)));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group k: the thread kinds.

static void RunKinds() {
  BeginGroup("k");
  // Before anything set it, on two threads: kind 0 (the production initial value, read before any Set).
  uint8_t first_main = ss::HostThreadKind();
  uint8_t first_other = 0xFF;
  std::thread([&] { first_other = ss::HostThreadKind(); }).join();
  CHECK(first_main == 0 && first_other == 0, "initial kinds %u %u, want 0 0", unsigned(first_main),
        unsigned(first_other));
  EndGroup();
  if (!SetUp("kinds")) {
    return;
  }
  BeginGroup("k");
  const uint32_t k1 = 0x10301, k2 = 0x10302;
  PrepareAll({k1, k2});
  ss::Watch(k1, 1);
  ss::Watch(k2, 1);
  ss::Boundary(1);
  const PageBytes k1_before = Snap(k1);
  const uint64_t m0 = ss::MissCalls();
  uint8_t seen[6] = {};
  const char* seen_name[5] = {};  // T15f (M3): the names beside the kinds
  std::thread worker([&] {
    ss::SetHostThreadKind(2, "worker");
    seen[0] = ss::HostThreadKind();
    seen_name[0] = ss::HostThreadKindName();
    rex::memory::store_and_swap<uint32_t>(Host(k1 << 12) + 4, 0x99999999u);  // kind 2: announced like kind 0
    {
      ss::HostThreadKindScope outer(3, "outer");
      seen[1] = ss::HostThreadKind();
      seen_name[1] = ss::HostThreadKindName();
      {
        ss::HostThreadKindScope inner(0, "inner");
        seen[2] = ss::HostThreadKind();
        seen_name[2] = ss::HostThreadKindName();
      }
      seen[3] = ss::HostThreadKind();
      seen_name[3] = ss::HostThreadKindName();
      rex::memory::store_and_swap<uint32_t>(Host(k2 << 12) + 4, 0x98989898u);  // kind 3 in the scope: counted
    }
    seen[4] = ss::HostThreadKind();
    seen_name[4] = ss::HostThreadKindName();
  });
  worker.join();
  CHECK(seen[0] == 2 && seen[1] == 3 && seen[2] == 0 && seen[3] == 3 && seen[4] == 2,
        "kinds seen %u %u %u %u %u, want 2 3 0 3 2", unsigned(seen[0]), unsigned(seen[1]), unsigned(seen[2]),
        unsigned(seen[3]), unsigned(seen[4]));
  CHECK(ss::HostThreadKind() == 0, "the main thread's kind changed");
  // T15f (M3): each scope sets its name and its destructor puts back the name it found (pointer identity: the
  // literals are the setters' own). The likeliest wrong version (the destructor restores the kind only) leaves
  // "inner" at [3] and [4].
  auto nm = [](const char* n) { return n ? n : "(null)"; };
  CHECK(seen_name[0] && seen_name[1] && seen_name[2] && seen_name[3] && seen_name[4] &&
            std::strcmp(seen_name[0], "worker") == 0 && std::strcmp(seen_name[1], "outer") == 0 &&
            std::strcmp(seen_name[2], "inner") == 0 && std::strcmp(seen_name[3], "outer") == 0 &&
            std::strcmp(seen_name[4], "worker") == 0,
        "names seen %s %s %s %s %s, want worker outer inner outer worker", nm(seen_name[0]), nm(seen_name[1]),
        nm(seen_name[2]), nm(seen_name[3]), nm(seen_name[4]));
  CHECK(ss::MissCalls() == m0 + 1 && MapAt(k1) == 0, "kind 2: MissCalls +%" PRIu64 ", map byte %u (want +1, 0)",
        ss::MissCalls() - m0, unsigned(MapAt(k1)));
  CHECK(MapAt(k2) == 1, "kind 3 in a scope: the page was copied");
  const ss::DetectorStats d1 = ss::DetectorFrameStats(1);
  CHECK(d1.count == 1 && d1.kept == 1 && d1.triples[0].page_key == k2,
        "kind 2 counted, or the scope's kind-3 write not counted: count %u kept %u", unsigned(d1.count),
        unsigned(d1.kept));
  ss::Boundary(2);
  CHECK(ss::Load(1) == ss::LoadResult::kOk && Same(k1, k1_before), "kind 2: Load(1) did not restore the page");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups v, w, x, y, z (mode "logged") and o (mode "loggedoff"): LoggedHostWrite, site 6's logged write (T17a; ledger
// R332, R333). T1 stays for every other kind-3 write: group c's "kind 3: the miss ran" and "kind 3: logged" rows pin
// it (BeforeHostWriteSlow on a kind-3 thread copies nothing).

// Set when a row left a thread blocked (a FAIL line printed): main then ends the child with _Exit after RESULT.
static bool g_abandoned = false;

template <typename F>
static bool WaitFor(F done, int limit_ms) {
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms);
  while (!done()) {
    if (std::chrono::steady_clock::now() >= give_up) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// The thread_kind seam of T-a: the calling thread's own kind (so LogMiss's kind-3 count is live in this test).
static uint8_t KindSeam() {
  return ss::HostThreadKind();
}

// The hook's handshake (the hook takes no argument): the hook records whether the write's copy is already done (the
// destination equals the source: StraddleRow sets the three g_hook_ values first, with a source that differs from
// the destination's bytes before the write), sets inside, then waits for release (bounded: 10 s). The hook runs after
// the copy, inside the hold (ledger R336): the probes below then show the hold covers the copy, not only the hook.
static std::atomic<bool> g_hook_inside{false};
static std::atomic<bool> g_hook_release{false};
static std::atomic<bool> g_hook_copied{false};
static const void* g_hook_dest = nullptr;
static const void* g_hook_src = nullptr;
static size_t g_hook_len = 0;
static void BlockingHook() {
  g_hook_copied.store(std::memcmp(g_hook_dest, g_hook_src, g_hook_len) == 0);
  g_hook_inside.store(true);
  WaitFor([] { return g_hook_release.load(); }, 10000);
}

// StraddleRow's flags: static (reset at the row's start), so a thread left detached never refers into a dead frame.
static std::atomic<bool> g_row_a_done{false}, g_row_b_started{false}, g_row_b_done{false};

// T-b / T-b2: thread A runs LoggedHostWrite with the blocking hook; once A is inside (after its copy), the copy must
// be done and the log lock must be held (TryLockLogForTest false); then thread B runs Boundary(next), which must not
// complete in 200 ms while A is inside; then A is released and both must complete in 5 s. Between B's start and A's
// release no thread calls a shared-lock API (a queued exclusive waiter blocks new shared acquires on an SRW lock).
// False = a thread did not finish (left detached, g_abandoned set): the caller then calls nothing that takes the lock.
static bool StraddleRow(const char* row, void* to, const void* from, size_t length, uint32_t next) {
  g_hook_inside.store(false);
  g_hook_release.store(false);
  g_hook_copied.store(false);
  g_hook_dest = to;
  g_hook_src = from;
  g_hook_len = length;
  g_row_a_done.store(false);
  g_row_b_started.store(false);
  g_row_b_done.store(false);
  ss::SetLoggedWriteHookForTest(&BlockingHook);
  std::thread a([to, from, length] {
    ss::LoggedHostWrite(to, from, length, ss::DetectorSite::kD3d12ResolveReadback);
    g_row_a_done.store(true);
  });
  const bool inside = WaitFor([] { return g_hook_inside.load(); }, 2000);
  CHECK(inside, "%s: the hook was not called within 2 s (write done %d)", row, int(g_row_a_done.load()));
  CHECK(g_hook_copied.load(), "%s: the copy was not done inside the hold", row);
  const bool held = inside && !g_row_a_done.load() && !ss::TryLockLogForTest();
  CHECK(held, "%s: the log lock was free while the hook ran (no hold across the copy and the hook)", row);
  std::thread b([next] {
    g_row_b_started.store(true);
    ss::Boundary(next);
    g_row_b_done.store(true);
  });
  const bool b_seen = WaitFor([] { return g_row_b_started.load(); }, 2000);
  CHECK(b_seen, "%s: thread B did not start", row);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const bool b_early = g_row_b_done.load();
  CHECK(!b_early, "%s: Boundary(%u) completed while the write was inside its hold", row, unsigned(next));
  g_hook_release.store(true);
  const bool finished = WaitFor([] { return g_row_a_done.load() && g_row_b_done.load(); }, 5000);
  CHECK(finished, "%s: after the release the write (done %d) or Boundary (done %d) did not complete in 5 s", row,
        int(g_row_a_done.load()), int(g_row_b_done.load()));
  ss::SetLoggedWriteHookForTest(nullptr);
  if (finished) {
    a.join();
    b.join();
  } else {
    a.detach();
    b.detach();
    g_abandoned = true;
  }
  return finished;
}

static void RunLogged() {
  // T-d, path 2 (the switch off: no map before Enable): the bytes are written, nothing is counted.
  BeginGroup("z");
  {
    uint8_t buffer[16] = {};
    const uint8_t source[16] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 2, 3, 4, 5, 6, 7};
    CHECK(ss::Map() == nullptr, "precondition: the switch is on before Enable");
    ss::LoggedHostWrite(buffer, source, sizeof(source), ss::DetectorSite::kD3d12ResolveReadback);
    CHECK(std::memcmp(buffer, source, sizeof(source)) == 0 && ss::MissCalls() == 0,
          "switch off: the bytes not written, or the miss ran (MissCalls %" PRIu64 ")", ss::MissCalls());
  }
  EndGroup();
  if (!SetUp("logged")) {
    return;
  }
  const uint32_t p1 = 0x10401, p2 = 0x10402, p3 = 0x10403;  // T-a: watched
  const uint32_t q1 = 0x10411, q2 = 0x10412, q3 = 0x10413;  // T-c: q1, q3 watched, q2 not
  const uint32_t r1 = 0xA0501, r2 = 0xA0502;                // T-b, T-b2: physical 0x00501000, 0x00502000, watched
  const uint32_t u1 = 0x10421, v1 = 0x10422;                // T-d: never watched (v1 armed by hand)
  PrepareAll({p1, p2, p3, q1, q2, q3, r1, r2, u1, v1});
  for (uint32_t page : {p1, p2, p3, q1, q3, r1, r2}) {
    ss::Watch(page, 1);
  }
  ss::Boundary(1);

  // T-a: a logged write on a kind-3 thread, over the boundary of p1 and p2, with LogMiss's kind count made live.
  BeginGroup("w");
  CHECK(MapAt(p1) == 1 && MapAt(p2) == 1 && MapAt(p3) == 1, "precondition: p1 %u p2 %u p3 %u not armed",
        unsigned(MapAt(p1)), unsigned(MapAt(p2)), unsigned(MapAt(p3)));
  const PageBytes pb1 = Snap(p1), pb2 = Snap(p2);
  std::vector<uint8_t> source_a(300, 0xC5);
  uint8_t* const dest_a = Host(p1 << 12) + 4000;  // 96 bytes of p1, 204 of p2
  ss::LogStats control = {}, after = {};
  uint8_t kind_seen = 0;
  std::thread ta([&] {
    ss::SetHostThreadKind(3, "test_t17a");
    kind_seen = ss::HostThreadKind();
    ss::SetSeams(ss::Seams{&KindSeam, nullptr, nullptr, nullptr, nullptr, nullptr});
    rex_savestate_miss(p3 << 12, 4);  // the control row: a kind-3 miss IS counted
    control = ss::FrameStats(1);
    ss::LoggedHostWrite(dest_a, source_a.data(), source_a.size(), ss::DetectorSite::kD3d12ResolveReadback);
    after = ss::FrameStats(1);
    ss::SetSeams(ss::Seams{});
    ss::SetHostThreadKind(0, nullptr);
  });
  ta.join();
  CHECK(kind_seen == 3, "precondition: the thread's kind %u, want 3", unsigned(kind_seen));
  CHECK(control.kind3_miss == 1 && control.kind3_page == p3,
        "control: a kind-3 miss on p3 gave kind3_miss %u kind3_page %05X, want 1 %05X (the seam is not live)",
        unsigned(control.kind3_miss), unsigned(control.kind3_page), unsigned(p3));
  CHECK(after.pages == control.pages + 2, "LoggedHostWrite over p1 and p2: pages %u, want %u + 2",
        unsigned(after.pages), unsigned(control.pages));
  CHECK(after.kind3_miss == 1 && after.kind3_page == p3,
        "LoggedHostWrite counted a kind-3 miss: kind3_miss %u kind3_page %05X, want 1 %05X",
        unsigned(after.kind3_miss), unsigned(after.kind3_page), unsigned(p3));
  CHECK(MapAt(p1) == 0 && MapAt(p2) == 0, "map bytes p1 %u p2 %u, want 0 0 (claimed and copied)",
        unsigned(MapAt(p1)), unsigned(MapAt(p2)));
  CHECK(Host(p1 << 12)[4000] == 0xC5 && Host(p1 << 12)[4095] == 0xC5 && Host(p2 << 12)[0] == 0xC5 &&
            Host(p2 << 12)[203] == 0xC5 && Host(p2 << 12)[204] != 0xC5,
        "the bytes did not land as written");
  CHECK(ss::Load(1) == ss::LoadResult::kOk, "Load(1) refused");
  CHECK(Same(p1, pb1) && Same(p2, pb2), "Load(1): p1 %d p2 %d not the bytes from before the write (the copies)",
        int(Same(p1, pb1)), int(Same(p2, pb2)));
  EndGroup();

  // T-c: the count. Frame 2: DetectorNote over q1..q3; frame 3: LoggedHostWrite over the same range. Same count,
  // same kept triples (q2 is not kept by the log: not counted).
  BeginGroup("y");
  ss::Boundary(2);
  uint8_t* const dest_c = Host(q1 << 12) + 100;
  const size_t length_c = 2 * 4096;
  std::vector<uint8_t> source_c(length_c, 0x3A);
  ss::DetectorNote(dest_c, length_c, ss::DetectorSite::kD3d12ResolveReadback);
  ss::Boundary(3);
  ss::LoggedHostWrite(dest_c, source_c.data(), length_c, ss::DetectorSite::kD3d12ResolveReadback);
  const ss::DetectorStats dn = ss::DetectorFrameStats(2);
  const ss::DetectorStats dl = ss::DetectorFrameStats(3);
  CHECK(dn.count == 2 && dn.kept == 2, "DetectorNote: count %u kept %u, want 2 2", unsigned(dn.count),
        unsigned(dn.kept));
  CHECK(dl.count == dn.count && dl.kept == dn.kept, "LoggedHostWrite: count %u kept %u, DetectorNote's %u %u",
        unsigned(dl.count), unsigned(dl.kept), unsigned(dn.count), unsigned(dn.kept));
  for (uint32_t i = 0; i < dn.kept && i < dl.kept && i < ss::kDetectorKept; i++) {
    CHECK(dl.triples[i].page_key == dn.triples[i].page_key && dl.triples[i].thread == dn.triples[i].thread &&
              dl.triples[i].site == dn.triples[i].site,
          "triple %u: (%05X, %u, %s), DetectorNote's (%05X, %u, %s)", unsigned(i), unsigned(dl.triples[i].page_key),
          unsigned(dl.triples[i].thread), SiteName(dl.triples[i].site), unsigned(dn.triples[i].page_key),
          unsigned(dn.triples[i].thread), SiteName(dn.triples[i].site));
  }
  if (dl.kept == 2) {
    CHECK_TRIPLE(dl, 0, q1, Tid(), ss::DetectorSite::kD3d12ResolveReadback);
    CHECK_TRIPLE(dl, 1, q3, Tid(), ss::DetectorSite::kD3d12ResolveReadback);
  }
  EndGroup();

  // T-b: the straddle. Frame 3 is open; r1 and r2 armed; the write goes through the raw physical view, as site 6's.
  BeginGroup("x");
  CHECK(MapAt(r1) == 1 && MapAt(r2) == 1, "precondition: r1 %u r2 %u not armed", unsigned(MapAt(r1)),
        unsigned(MapAt(r2)));
  const PageBytes rb1 = Snap(r1), rb2 = Snap(r2);
  uint8_t* const dest_b = g_space.physical_membase + 0x501000ull + 3000;  // 1096 bytes of r1, 904 of r2
  std::vector<uint8_t> source_b(2000, 0xB7);
  if (!StraddleRow("T-b", dest_b, source_b.data(), source_b.size(), 4)) {
    EndGroup();
    return;
  }
  CHECK(Host(r1 << 12)[3000] == 0xB7 && Host(r2 << 12)[903] == 0xB7, "T-b: the bytes did not land");
  CHECK(ss::Load(4) == ss::LoadResult::kOk && Host(r1 << 12)[3000] == 0xB7 && Host(r2 << 12)[903] == 0xB7,
        "T-b: Load(4) refused or took the write back (the write is frame 3's)");
  CHECK(ss::Load(3) == ss::LoadResult::kOk && Same(r1, rb1) && Same(r2, rb2),
        "T-b: Load(3) refused or did not give the bytes from before the write");

  // T-b2: frame 3 again; a first write copies r1 and r2 (map bytes quiet); a second one, its hook blocking, must
  // still hold the lock: Boundary(4) waits for it.
  std::vector<uint8_t> source_b2(2000, 0x6D);
  ss::LoggedHostWrite(dest_b, source_b.data(), source_b.size(), ss::DetectorSite::kD3d12ResolveReadback);
  CHECK(MapAt(r1) == 0 && MapAt(r2) == 0, "T-b2 precondition: r1 %u r2 %u not copied", unsigned(MapAt(r1)),
        unsigned(MapAt(r2)));
  if (!StraddleRow("T-b2", dest_b, source_b2.data(), source_b2.size(), 4)) {
    EndGroup();
    return;
  }
  CHECK(ss::Load(4) == ss::LoadResult::kOk && Host(r1 << 12)[3000] == 0x6D && Host(r2 << 12)[903] == 0x6D,
        "T-b2: Load(4) refused or took the write back");
  CHECK(ss::Load(3) == ss::LoadResult::kOk && Same(r1, rb1) && Same(r2, rb2),
        "T-b2: Load(3) refused or did not give the bytes from before frame 3's writes");
  EndGroup();

  // T-d, the rest of path 4's per-page rule and path 2's range test. Frame 3 is open.
  BeginGroup("v");
  const uint32_t pages0 = ss::FrameStats(3).pages;
  const uint64_t m0 = ss::MissCalls();
  const uint8_t four[4] = {0xF1, 0xF2, 0xF3, 0xF4};
  ss::LoggedHostWrite(Host(u1 << 12) + 8, four, 4, ss::DetectorSite::kD3d12ResolveReadback);
  CHECK(std::memcmp(Host(u1 << 12) + 8, four, 4) == 0 && MapAt(u1) == 0 && ss::FrameStats(3).pages == pages0,
        "an unarmed page: not written, or copied (pages %u, was %u)", unsigned(ss::FrameStats(3).pages),
        unsigned(pages0));
  ss::SetPageArmed(v1, true);
  CHECK(MapAt(v1) == 1, "precondition: v1 not armed by hand");
  ss::LoggedHostWrite(Host(v1 << 12) + 8, four, 4, ss::DetectorSite::kD3d12ResolveReadback);
  CHECK(std::memcmp(Host(v1 << 12) + 8, four, 4) == 0 && MapAt(v1) == 0 && ss::FrameStats(3).pages == pages0,
        "an armed page the log does not keep: not written (%d), not disarmed (map %u), or copied (pages %u)",
        int(std::memcmp(Host(v1 << 12) + 8, four, 4) == 0), unsigned(MapAt(v1)), unsigned(ss::FrameStats(3).pages));
  uint8_t outside[8] = {};
  ss::LoggedHostWrite(outside, four, 4, ss::DetectorSite::kD3d12ResolveReadback);
  CHECK(std::memcmp(outside, four, 4) == 0 && ss::FrameStats(3).pages == pages0 && ss::MissCalls() == m0,
        "a pointer outside the host range: not written, or logged");
  EndGroup();
}

// T-d, path 3 (Off, observation 0958): a lock holder that never lets go, then the mark; the write must return
// without the lock, write its bytes and disarm the armed pages of its range. Its own child: Off is one-way.
static void RunLoggedOff() {
  if (!SetUp("loggedoff")) {
    return;
  }
  BeginGroup("o");
  const uint32_t o1 = 0x10431, o2 = 0x10432;
  PrepareAll({o1, o2});
  ss::Watch(o1, 1);
  ss::Watch(o2, 1);
  ss::Boundary(1);
  CHECK(MapAt(o1) == 1 && MapAt(o2) == 1, "precondition: o1 %u o2 %u not armed", unsigned(MapAt(o1)),
        unsigned(MapAt(o2)));
  bool locked = false;
  std::thread holder([&] { locked = ss::detail::LogLockForDisable(1000); });  // never unlocked
  holder.join();
  CHECK(locked, "precondition: LogLockForDisable did not take the lock");
  ss::detail::LogMarkOff();
  const uint8_t twelve[12] = {0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC};
  uint8_t* const dest = Host(o1 << 12) + 4090;  // 6 bytes of o1, 6 of o2
  std::atomic<bool> done{false};
  std::thread w([&] {
    ss::LoggedHostWrite(dest, twelve, sizeof(twelve), ss::DetectorSite::kD3d12ResolveReadback);
    done.store(true);
  });
  const bool returned = WaitFor([&] { return done.load(); }, 5000);
  CHECK(returned, "Off: LoggedHostWrite did not return in 5 s (it waits on the log lock)");
  if (!returned) {
    w.detach();
    g_abandoned = true;
    EndGroup();
    return;
  }
  w.join();
  CHECK(std::memcmp(dest, twelve, sizeof(twelve)) == 0, "Off: the bytes did not land");
  CHECK(MapAt(o1) == 0 && MapAt(o2) == 0, "Off: the armed pages not disarmed (o1 %u o2 %u)", unsigned(MapAt(o1)),
        unsigned(MapAt(o2)));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// The driver.

struct ModeRun {
  const char* mode;
  std::vector<std::string> groups;
};

static const ModeRun kRuns[] = {
    {"off", {"e"}},        {"helpers", {"a", "b", "b2"}}, {"detector", {"c"}},
    {"keys", {"d", "g"}},  {"edges", {"q"}},  {"ranges", {"f", "h", "r"}},   {"kinds", {"k"}},
    {"logged", {"z", "w", "y", "x", "v"}},  {"loggedoff", {"o"}},
};

static int RunDriver(const char* self, const char* only) {
  int checks = 0, failures = 0;
  for (const ModeRun& run : kRuns) {
    if (only && std::strcmp(only, run.mode) != 0) {
      continue;
    }
    const std::string command = std::string("\"\"") + self + "\" " + run.mode + "\"";
    FILE* pipe = _popen(command.c_str(), "r");
    if (!pipe) {
      std::printf("FAIL [driver] could not start mode %s\n", run.mode);
      failures++;
      continue;
    }
    char line[1024];
    int child_checks = -1, child_failures = -1, child_fail_lines = 0;
    char child_groups[256] = {};
    while (std::fgets(line, sizeof(line), pipe)) {
      std::fputs(line, stdout);
      child_fail_lines += std::strncmp(line, "FAIL [", 6) == 0;
      std::sscanf(line, "RESULT checks=%d failures=%d groups=%255s", &child_checks, &child_failures, child_groups);
    }
    const int code = _pclose(pipe);
    std::printf("CHILD %s exit %d\n", run.mode, code);
    if (child_checks < 0) {
      std::printf("FAIL [driver] mode %s printed no RESULT line (crashed?)\n", run.mode);
      failures += 1 + child_fail_lines;
    } else {
      checks += child_checks;
      failures += child_failures;
      if (code != 0 && child_failures == 0) {
        std::printf("FAIL [driver] mode %s exit %d with no failure counted\n", run.mode, code);
        failures++;
      }
    }
    const std::string done = std::string(",") + child_groups + ",";
    for (const std::string& g : run.groups) {
      if (done.find("," + g + ",") == std::string::npos) {
        std::printf("FAIL [driver] group %s did not run\n", g.c_str());
        failures++;
      }
    }
  }
  std::printf("savestate_announce: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    return RunDriver(argv[0], nullptr);
  }
  const std::string mode = argv[1];
  if (mode == "only" && argc >= 3) {
    return RunDriver(argv[0], argv[2]);
  }
  if (mode == "off") {
    RunOff();
  } else if (mode == "helpers") {
    RunHelpers();
  } else if (mode == "detector") {
    RunDetector();
  } else if (mode == "keys") {
    RunKeys();
  } else if (mode == "edges") {
    RunEdges();
  } else if (mode == "ranges") {
    RunRanges();
  } else if (mode == "kinds") {
    RunKinds();
  } else if (mode == "logged") {
    RunLogged();
  } else if (mode == "loggedoff") {
    RunLoggedOff();
  } else {
    std::printf("unknown mode %s\n", mode.c_str());
    return 2;
  }
  std::printf("RESULT checks=%d failures=%d groups=%s\n", g_checks, g_failures,
              g_groups_done.empty() ? "-" : g_groups_done.c_str());
  if (g_abandoned) {
    std::fflush(stdout);
    std::_Exit(g_failures == 0 ? 0 : 1);  // a thread was left blocked (a FAIL line says which): no teardown
  }
  return g_failures == 0 ? 0 : 1;
}
