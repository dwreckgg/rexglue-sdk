// Host test for rex::savestate T6: the page log (design 6.3, 6.4; plan T6 and G1-F; brief t6-brief.md).
//
// Run through run_savestate_log_test.bat. With no argument the exe is the driver: it starts itself once for each
// mode, so every check sees the state production code made (there is no test-only reset). Each mode but "never"
// builds a guest space laid out as Memory::MapViews lays it out and calls Enable on it. The driver prints every
// child line, then "savestate_log: N checks, F failures", and exits non-zero when F is not 0, when a child crashed,
// or when a check group did not run.
//
// Stores into guest memory are made the way the generated code makes them (Store32): read the store map byte of the
// store's page, call rex_savestate_miss(address, 4) when it is not 0, then store through the guest view's host
// address. Every wait for another thread is a timed wait that prints a FAIL line when it expires.
//
// Group eregs runs the register harness of group e (savestate_regs_test.h, carried from tarball/doa4-recomp,
// GPL-3.0, runtime/tests/runtime_tests.cpp) on a miss that copies.

#define _CRT_SECURE_NO_WARNINGS  // sscanf in the driver

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>
#include <rex/savestate.h>

#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "savestate_regs_test.h"
#include "savestate_test_space.h"

static Space g_space;

static uint8_t* Host(uint32_t guest_address) {
  return HostOf(g_space, guest_address);
}

// A map byte, read as another thread may be writing it.
static uint8_t MapAt(uint32_t page) {
  uint8_t* const map = ss::Map();
  return map ? std::atomic_ref<uint8_t>(map[page & 0xFFFFFu]).load(std::memory_order_acquire) : 0xEE;
}

// A store as the generated code makes it: the byte test of the first and the last byte's page, the miss, the store.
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

static PageBytes Snap(uint32_t page) {
  PageBytes bytes;
  std::memcpy(bytes.data(), Host(page << 12), bytes.size());
  return bytes;
}

static bool Same(uint32_t page, const PageBytes& bytes) {
  return std::memcmp(Host(page << 12), bytes.data(), bytes.size()) == 0;
}

// Commits a page through the view of `page` and fills it with a pattern whose bytes are all below 0x80, so a
// stored value with its top bit set always differs from it.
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
  uint8_t seed = 1;
  for (uint32_t p : pages) {
    ok = Prepare(p, seed) && ok;
    seed = uint8_t(seed + 13);
  }
  CHECK(ok, "precondition: a page could not be committed");
  return ok;
}

static bool StatsEqual(const ss::LogStats& a, const ss::LogStats& b) {
  return a.pages == b.pages && a.overflow == b.overflow && a.kind3_miss == b.kind3_miss &&
         a.not_loadable == b.not_loadable;
}

static bool StatsZero(const ss::LogStats& s) {
  return StatsEqual(s, ss::LogStats{0, 0, 0, 0});
}

static const char* ResultName(ss::LoadResult r) {
  switch (r) {
    case ss::LoadResult::kOk:
      return "kOk";
    case ss::LoadResult::kNotLoadable:
      return "kNotLoadable";
    case ss::LoadResult::kProtectOnRelease:
      return "kProtectOnRelease";
    case ss::LoadResult::kNotStarted:
      return "kNotStarted";
    case ss::LoadResult::kNoMemory:
      return "kNoMemory";
  }
  return "?";
}

#define CHECK_LOAD(frame, want)                                                                              \
  do {                                                                                                       \
    const ss::LoadResult got_ = ss::Load(frame);                                                             \
    CHECK(got_ == (want), "Load(%u) gave %s, want %s", unsigned(frame), ResultName(got_), ResultName(want)); \
  } while (0)

#define CHECK_PAGES(frame, want)                                                                                 \
  do {                                                                                                           \
    const ss::LogStats st_ = ss::FrameStats(frame);                                                              \
    CHECK(st_.pages == uint32_t(want), "FrameStats(%u).pages %u, want %u", unsigned(frame), unsigned(st_.pages), \
          unsigned(want));                                                                                       \
  } while (0)

// ---------------------------------------------------------------------------------------------------------------
// The alias oracle, computed from kViews in the test and calling nothing of the code under test: a page's "place"
// is where its bytes live in the file (the physical part taken modulo its size, R52's fold of the last E0 page);
// two pages alias when they have the same place.

static uint32_t PlaceIndex(uint32_t page) {
  const uint64_t file = mt::GuestFileOffset(page << 12);
  if (file >= mt::kPhysicalFileBase) {
    return 0x100000u + uint32_t(((file - mt::kPhysicalFileBase) % mt::kPhysicalSize) >> 12);
  }
  return uint32_t(file >> 12);
}

constexpr uint32_t kPlaceCount = 0x120000u;
static std::vector<uint32_t> g_place;  // page -> place, filled once per mode that needs it

static void FillPlaces() {
  if (g_place.empty()) {
    g_place.resize(0x100000);
    for (uint32_t p = 0; p < 0x100000u; p++) {
      g_place[p] = PlaceIndex(p);
    }
  }
}

// Every page aliasing `page` (itself included), by the oracle.
static std::vector<uint32_t> Aliases(uint32_t page) {
  FillPlaces();
  std::vector<uint32_t> out;
  const uint32_t want = g_place[page];
  for (uint32_t p = 0; p < 0x100000u; p++) {
    if (g_place[p] == want) {
      out.push_back(p);
    }
  }
  return out;
}

static bool AliasesAre(uint32_t page, uint8_t value, std::string* detail) {
  bool ok = true;
  for (uint32_t p : Aliases(page)) {
    if (MapAt(p) != value) {
      ok = false;
      char text[48];
      std::snprintf(text, sizeof(text), " %05X=%u", p, unsigned(MapAt(p)));
      *detail += text;
    }
  }
  return ok;
}

#define CHECK_ALIASES(page, value, what)                                                                     \
  do {                                                                                                       \
    std::string d_;                                                                                          \
    const bool ok_ = AliasesAre(page, value, &d_);                                                           \
    CHECK(ok_, "%s: page %05X's alias bytes want %u, got%s", what, unsigned(page), unsigned(value), d_.c_str()); \
  } while (0)

static int CountNonZero() {
  const uint8_t* map = ss::Map();
  if (!map) {
    return -1;
  }
  int n = 0;
  for (size_t i = 0; i < kMapSize; i++) {
    n += map[i] != 0;
  }
  return n;
}

static bool OpenSpace(const char* tag) {
  if (!MakeSpace(g_space, tag)) {
    return false;
  }
  return ss::Enable(SetupOf(g_space));
}

// ---------------------------------------------------------------------------------------------------------------
// Group n: never enabled. Every T6 call before Enable does nothing; Start before Enable leaves Load at
// kNotStarted after a Boundary. The positive control (a Watch, Start and Boundary after Enable arm a page) shows
// the "nothing" results are the state's, not a log that never does anything.

static void RunNever() {
  BeginGroup("n");
  CHECK(ss::Map() == nullptr, "precondition: a map before Enable");
  ss::SetLogLimitForTest(4);
  ss::Watch(0x40000, 1);
  ss::Unwatch(0x40001, 1);
  ss::Start(10);
  ss::Boundary(1);
  ss::MarkNotLoadable(1, 5);
  ss::SetSeams(ss::Seams{});
  CHECK(!ss::CanLoad(1), "CanLoad(1) true before Enable");
  CHECK_LOAD(1, ss::LoadResult::kNotStarted);
  CHECK(StatsZero(ss::FrameStats(1)), "FrameStats(1) not zero before Enable");
  const ss::LoadCounts lc = ss::LastLoadCounts();
  CHECK(lc.restored == 0 && lc.skipped_equal == 0 && lc.runs == 0, "LastLoadCounts not zero before Enable");
  ss::Stop();
  CHECK(ss::LogLimit() == 65536, "LogLimit() %u after SetLogLimitForTest(4) before Enable, want 65536",
        unsigned(ss::LogLimit()));
  const bool placed = OpenSpace("log_never");
  CHECK(placed, "precondition: Enable failed");
  if (placed) {
    PrepareAll({0x40000, 0x40001});
    ss::Boundary(1);
    CHECK_LOAD(1, ss::LoadResult::kNotStarted);  // the Start before Enable changed nothing
    CHECK(!ss::CanLoad(1), "CanLoad(1) true: the Start before Enable started the log");
    // Positive control: now Start, Watch and Boundary arm.
    ss::Start(10);
    ss::Watch(0x40001, 1);
    ss::Boundary(2);
    CHECK(MapAt(0x40001) == 1, "positive control: page 40001 watched after Start, not armed by Boundary(2)");
    CHECK(MapAt(0x40000) == 0, "page 40000, watched before Enable, is armed");
    CHECK_LOAD(2, ss::LoadResult::kOk);
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group a: the hammer. Each round: Boundary(r); the test's copy of the page; two threads, released together by a
// spin barrier, each store a round-dependent value at their own offset through the store form; then the frame's
// log holds one copy (FrameStats(r).pages == 1) and that copy is the page as at Boundary(r), shown by Load(r)
// (memory then equals the test's copy; the next round is Boundary(r + 1)).

constexpr int kHammerRounds = 100000;

struct HammerShared {
  std::atomic<uint32_t> go{0};
  std::atomic<uint32_t> done{0};
  std::atomic<uint32_t> round{0};
  std::atomic<bool> stop{false};
  std::atomic<int> worker_timeouts{0};
};

static void HammerWorker(HammerShared* s, uint32_t address, uint32_t tag) {
  uint32_t seen = 0;
  for (;;) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    uint32_t spins = 0;
    while (s->go.load(std::memory_order_acquire) == seen && !s->stop.load(std::memory_order_acquire)) {
      _mm_pause();
      if ((++spins & 0xFFF) == 0 && std::chrono::steady_clock::now() > deadline) {
        s->worker_timeouts.fetch_add(1);
        return;
      }
    }
    if (s->stop.load(std::memory_order_acquire)) {
      return;
    }
    seen = s->go.load(std::memory_order_acquire);
    const uint32_t r = s->round.load(std::memory_order_acquire);
    Store32(address, 0x80000000u | (r << 1) | tag);
    s->done.fetch_add(1, std::memory_order_acq_rel);
  }
}

// page_two: 0 when both threads store to `page`; otherwise thread two's own page (a3: two first copies of a frame
// into its fresh chunk at once, review F2), and the frame's log must hold two copies.
static void Hammer(const char* group, uint32_t page, uint32_t page_two, uint32_t address_one, uint32_t address_two,
                   uint32_t first_round, bool setup) {
  BeginGroup(group);
  if (setup) {
    PrepareAll({page, page_two ? page_two : page});
    ss::Watch(page, 1);
    if (page_two) {
      ss::Watch(page_two, 1);
    }
    ss::Start(10);
  }
  const uint32_t want_pages = page_two ? 2 : 1;
  HammerShared s;
  std::thread one(HammerWorker, &s, address_one, 0u);
  std::thread two(HammerWorker, &s, address_two, 1u);
  int ran = 0, bad_pages = 0, bad_load = 0, bad_copy = 0, both_missed = 0, printed = 0;
  bool main_timeout = false;
  for (int i = 0; i < kHammerRounds; i++) {
    const uint32_t r = first_round + uint32_t(i);
    ss::Boundary(r);
    const PageBytes before = Snap(page);
    const PageBytes before_two = page_two ? Snap(page_two) : before;
    const uint64_t misses_before = ss::MissCalls();
    s.round.store(r, std::memory_order_release);
    s.done.store(0, std::memory_order_release);
    s.go.fetch_add(1, std::memory_order_acq_rel);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    uint32_t spins = 0;
    while (s.done.load(std::memory_order_acquire) < 2) {
      _mm_pause();
      if ((++spins & 0xFFF) == 0 && std::chrono::steady_clock::now() > deadline) {
        main_timeout = true;
        break;
      }
    }
    if (main_timeout) {
      break;
    }
    ran++;
    both_missed += ss::MissCalls() - misses_before == 2;
    const ss::LogStats st = ss::FrameStats(r);
    const ss::LoadResult lr = ss::Load(r);
    const bool pages_ok = st.pages == want_pages;
    const bool load_ok = lr == ss::LoadResult::kOk;
    const bool copy_ok = load_ok && Same(page, before) && (!page_two || Same(page_two, before_two));
    bad_pages += !pages_ok;
    bad_load += !load_ok;
    bad_copy += load_ok && !copy_ok;
    if ((!pages_ok || !copy_ok) && printed < 3) {
      printed++;
      std::printf("%s: round %u: pages %u, Load %s, memory %s the copy at Boundary\n", group, unsigned(r),
                  unsigned(st.pages), ResultName(lr), copy_ok ? "equals" : "differs from");
    }
  }
  s.stop.store(true, std::memory_order_release);
  one.join();
  two.join();
  CHECK(!main_timeout, "round %d: the two threads did not both store within 2 s", ran + 1);
  CHECK(s.worker_timeouts.load() == 0, "%d worker waits expired", s.worker_timeouts.load());
  CHECK(ran == kHammerRounds, "%d of %d rounds ran", ran, kHammerRounds);
  CHECK(bad_pages == 0, "%d of %d rounds: the frame's log did not hold exactly %u copies", bad_pages, ran,
        unsigned(want_pages));
  CHECK(bad_load == 0, "%d of %d rounds: Load(r) refused", bad_load, ran);
  CHECK(bad_copy == 0, "%d of %d rounds: the logged copy was not the page as at Boundary(r)", bad_copy, ran);
  std::printf("%s: %d rounds, both threads entered the miss in %d\n", group, ran, both_missed);
  // Review F8: the race was run (a floor, not a rate; about 99,000 are seen).
  CHECK(both_missed >= 10000, "both threads entered the miss in only %d of %d rounds (want at least 10,000)",
        both_missed, ran);
  EndGroup();
}

static void RunHammer() {
  if (!OpenSpace("log_hammer")) {
    BeginGroup("a1");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  // (a1) both threads through one address's page (A0); (a2) one through A0, one through C0 (ruling L4).
  Hammer("a1", 0xA1000, 0, 0xA1000100u, 0xA1000800u, 1, true);
  Hammer("a2", 0xA1000, 0, 0xA1000100u, 0xC1000800u, 1 + kHammerRounds, false);
  // (a3) each thread its own watched page: the frame's first two copies race for its fresh chunk (review F2). The
  // log is restarted with both pages watched; every round's frame opens with no chunk.
  ss::Stop();
  ss::Unwatch(0xA1000, 1);
  Hammer("a3", 0x40100, 0x40200, 0x40100100u, 0x40200800u, 1, true);
}

// ---------------------------------------------------------------------------------------------------------------
// Group b: boundary, window 3.

static void RunBoundary() {
  BeginGroup("b");
  if (!OpenSpace("log_boundary")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t p = 0x40010;
  PrepareAll({p});
  ss::Watch(p, 1);
  ss::Start(3);
  ss::Boundary(1);
  CHECK(MapAt(p) == 1, "page armed by Boundary(1): %u", unsigned(MapAt(p)));
  Store32(p << 12, 0x80000001u);
  CHECK_PAGES(1, 1);
  CHECK(MapAt(p) == 0, "page still armed after its first store in frame 1");
  ss::Boundary(2);
  CHECK(MapAt(p) == 1, "page not armed again by Boundary(2)");
  Store32((p << 12) + 8, 0x80000002u);
  CHECK_PAGES(2, 1);
  ss::Boundary(3);
  CHECK(MapAt(p) == 1, "the page written in frame 2 is not armed again after Boundary(3)");
  Store32((p << 12) + 16, 0x80000003u);
  Store32((p << 12) + 20, 0x80000004u);
  CHECK_PAGES(3, 1);
  CHECK_PAGES(1, 1);  // still kept
  ss::Boundary(4);
  CHECK(!ss::CanLoad(1), "CanLoad(1) true after Boundary(4) with window 3");
  CHECK(ss::CanLoad(2), "CanLoad(2) false after Boundary(4) with window 3");
  CHECK(ss::CanLoad(4), "CanLoad(4) (the open frame) false");
  CHECK(StatsZero(ss::FrameStats(1)), "FrameStats(1) not zero after frame 1 was dropped");
  CHECK_PAGES(2, 1);
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group c: Load(F) gives a page as at Boundary(F) when it was written in F, F+1 and F+2; an equal page is skipped;
// a read-only page is restored and keeps its protection; Load of the open frame.

static void RunLoad() {
  BeginGroup("c");
  if (!OpenSpace("log_load")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t p1 = 0x40020, p2 = 0x40021, p3 = 0x40022;
  PrepareAll({p1, p2, p3});
  ss::Watch(p1, 3);
  ss::Start(10);
  ss::Boundary(5);
  const PageBytes s1 = Snap(p1), s2 = Snap(p2), s3 = Snap(p3);
  Store32((p1 << 12) + 0x40, 0x80000005u);
  const uint32_t old2 = *reinterpret_cast<uint32_t*>(Host((p2 << 12) + 0x80));
  Store32((p2 << 12) + 0x80, 0x80000006u);
  Store32((p2 << 12) + 0x80, old2);  // written back: the page holds its copy again
  Store32((p3 << 12) + 0xC0, 0x80000007u);
  uint8_t* const p3_host = Host(p3 << 12);
  CHECK(rm::Protect(p3_host, 0x1000, rm::PageAccess::kReadOnly), "precondition: Protect read-only failed");
  size_t len_before = 0x1000, len_after = 0x1000;
  rm::PageAccess acc_before = rm::PageAccess::kNoAccess, acc_after = rm::PageAccess::kNoAccess;
  CHECK(rm::QueryProtect(p3_host, len_before, acc_before) && acc_before == rm::PageAccess::kReadOnly,
        "precondition: the page is not read-only on the guest view");
  ss::Boundary(6);
  Store32((p1 << 12) + 0x40, 0x80000016u);
  ss::Boundary(7);
  Store32((p1 << 12) + 0x44, 0x80000017u);
  CHECK_PAGES(5, 3);
  CHECK_PAGES(6, 1);
  CHECK_PAGES(7, 1);
  CHECK(ss::CanLoad(5), "CanLoad(5) false");
  CHECK_LOAD(5, ss::LoadResult::kOk);
  CHECK(Same(p1, s1), "page 1 (written in F, F+1, F+2) not as at Boundary(F): not the oldest copy");
  CHECK(Same(p2, s2), "page 2 not as at Boundary(F)");
  CHECK(Same(p3, s3), "page 3 (read-only on the guest view) not restored");
  const ss::LoadCounts lc = ss::LastLoadCounts();
  CHECK(lc.restored == 2 && lc.skipped_equal == 1 && lc.runs == 0,
        "LastLoadCounts restored %u skipped_equal %u runs %u, want 2 1 0", unsigned(lc.restored),
        unsigned(lc.skipped_equal), unsigned(lc.runs));
  CHECK(rm::QueryProtect(p3_host, len_after, acc_after), "QueryProtect failed after the load");
  CHECK(acc_after == acc_before && len_after == len_before,
        "the load changed the guest view's protection: access %d length %zu, was %d %zu", int(acc_after), len_after,
        int(acc_before), len_before);
  CHECK(!ss::CanLoad(6) && StatsZero(ss::FrameStats(6)), "frame 6 kept after Load(5)");
  // Load of the open frame itself.
  CHECK(MapAt(p1) == 1, "page 1 not armed after Load(5)");
  Store32((p1 << 12) + 0x48, 0x80000018u);
  CHECK_PAGES(5, 1);
  CHECK_LOAD(5, ss::LoadResult::kOk);
  CHECK(Same(p1, s1), "Load(5) of the open frame: page 1 not as at Boundary(5)");
  CHECK(ss::LastLoadCounts().restored == 1, "Load of the open frame: restored %u, want 1",
        unsigned(ss::LastLoadCounts().restored));
  rm::Protect(p3_host, 0x1000, rm::PageAccess::kReadWrite);
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group d: overflow with the limit 4 (census T1: their overflowed page stays quiet forever; ours is re-armed).

static void RunOverflow() {
  BeginGroup("d");
  if (!OpenSpace("log_overflow")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t p0 = 0x40030;
  PrepareAll({p0, p0 + 1, p0 + 2, p0 + 3, p0 + 4, p0 + 5});
  ss::SetLogLimitForTest(4);
  CHECK(ss::LogLimit() == 4, "LogLimit() %u after SetLogLimitForTest(4)", unsigned(ss::LogLimit()));
  ss::Watch(p0, 6);
  ss::Start(10);
  ss::Boundary(1);
  Store32(p0 << 12, 0x80000001u);
  ss::Boundary(2);
  for (uint32_t i = 0; i < 5; i++) {
    Store32((p0 + i) << 12, 0x80000010u + i);
  }
  const ss::LogStats st = ss::FrameStats(2);
  CHECK(st.pages == 4 && st.overflow == 1, "FrameStats(2) pages %u overflow %u, want 4 1", unsigned(st.pages),
        unsigned(st.overflow));
  CHECK(MapAt(p0 + 4) == 0, "the overflowed page is still armed in its frame");
  CHECK(!ss::CanLoad(2), "CanLoad(2) true for the overflowed frame");
  CHECK_PAGES(1, 1);  // frame 1 is kept
  CHECK(!ss::CanLoad(1), "CanLoad(1) true: a load to 1 would cross the overflowed frame 2");
  CHECK_LOAD(2, ss::LoadResult::kNotLoadable);
  ss::Boundary(3);
  CHECK(ss::CanLoad(3), "CanLoad(3) false: the frame after the overflowed one");
  CHECK(MapAt(p0 + 4) == 1, "the overflowed page is not armed again by Boundary(3)");
  Store32(((p0 + 4) << 12) + 4, 0x80000020u);
  CHECK_PAGES(3, 1);  // their bug, not ported: the overflowed page is logged in the next frame
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups d2, e: the production limit in a fresh mode; three hops (G1-F's calls), save-load-save, then Load(10)
// followed by Load(9).

static void RunHops() {
  if (!OpenSpace("log_hops")) {
    BeginGroup("d2");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  BeginGroup("d2");
  CHECK(ss::LogLimit() == 65536, "LogLimit() %u in a fresh mode, want 65536", unsigned(ss::LogLimit()));
  EndGroup();

  BeginGroup("e");
  const uint32_t a = 0x40040, b = 0x40041, c = 0x40042;
  PrepareAll({a, b, c});
  ss::Watch(a, 3);
  ss::Start(10);
  ss::Boundary(9);
  const PageBytes a9 = Snap(a), b9 = Snap(b), c9 = Snap(c);
  Store32(a << 12, 0x80000009u);
  ss::Boundary(10);
  const PageBytes a10 = Snap(a), b10 = Snap(b), c10 = Snap(c);
  CHECK(!(a9 == a10), "precondition: page A is the same at 9 and 10");
  Store32((a << 12) + 4, 0x80000101u);
  Store32((b << 12) + 4, 0x80000102u);
  const ss::LogStats first = ss::FrameStats(10);
  ss::Boundary(11);
  CHECK_LOAD(10, ss::LoadResult::kOk);
  CHECK(Same(a, a10) && Same(b, b10) && Same(c, c10), "hop 1: memory not as at Boundary(10)");
  Store32((b << 12) + 8, 0x80000103u);
  Store32((c << 12) + 8, 0x80000104u);
  ss::Boundary(11);
  Store32((a << 12) + 8, 0x80000105u);
  CHECK_LOAD(10, ss::LoadResult::kOk);
  CHECK(Same(a, a10) && Same(b, b10) && Same(c, c10), "hop 2: memory not as at Boundary(10)");
  CHECK_PAGES(10, 0);
  // Save, load, save again: the same writes give the same log.
  Store32((a << 12) + 4, 0x80000101u);
  Store32((b << 12) + 4, 0x80000102u);
  const ss::LogStats second = ss::FrameStats(10);
  CHECK(StatsEqual(first, second) && first.pages == 2,
        "save, load, save again: FrameStats(10) pages %u then %u (want 2 both times)", unsigned(first.pages),
        unsigned(second.pages));
  CHECK_LOAD(10, ss::LoadResult::kOk);
  CHECK(Same(a, a10) && Same(b, b10) && Same(c, c10), "hop 3: the second log's copies are not the pages at 10");
  // (e2) Load(10) then Load(9).
  CHECK(ss::CanLoad(9), "CanLoad(9) false");
  CHECK_LOAD(9, ss::LoadResult::kOk);
  CHECK(Same(a, a9) && Same(b, b9) && Same(c, c9), "e2: Load(10) then Load(9): memory not as at Boundary(9)");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group f: the listed set (design 6.4, ruling L3), window 3. F = 1.

static void RunUnwatch() {
  BeginGroup("f");
  if (!OpenSpace("log_unwatch")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t u = 0x40050, w = 0xA0050;
  PrepareAll({u, w});
  ss::Watch(u, 1);
  ss::Start(3);
  ss::Boundary(1);
  const PageBytes u1 = Snap(u);
  ss::Boundary(2);
  ss::Unwatch(u, 1);
  CHECK(MapAt(u) == 1, "Unwatch disarmed the page at once");
  ss::Watch(w, 1);
  CHECK_ALIASES(w, 1, "f2: a page watched while frame 2 is open is not armed at once");
  const uint32_t w2 = 0xA0051;  // watched with W and never written: only the load's disarm can clear it
  ss::Watch(w2, 1);
  Store32((u << 12) + 0x10, 0x80000201u);
  Store32((w << 12) + 0x10, 0x80000202u);
  const PageBytes w_written = Snap(w);
  CHECK_PAGES(2, 2);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(u, u1), "f: a page unwatched in frame 2 and written after is not put back by Load(1)");
  CHECK(Same(w, w_written), "f2: a page watched after Boundary(1) was written back by Load(1)");
  CHECK_ALIASES(w, 0, "f2: after Load(1), the page watched after Boundary(1)");
  CHECK_ALIASES(w2, 0, "f2: after Load(1), the unwritten page watched after Boundary(1)");
  CHECK(MapAt(u) == 1, "f3: after Load(1), the page unwatched after Boundary(1) is not armed again");
  ss::Boundary(2);
  CHECK_ALIASES(w, 0, "f2: after Load(1) and Boundary(2), the page watched after Boundary(1) (still watched?)");
  CHECK(MapAt(u) == 1, "f3: page U not armed by Boundary(2) after the load");
  // Armed and logged while frame 2 (which lists it) is kept, not after the boundary that drops frame 2.
  ss::Unwatch(u, 1);
  Store32((u << 12) + 0x20, 0x80000203u);
  CHECK_PAGES(2, 1);
  ss::Boundary(3);
  CHECK(MapAt(u) == 1, "page U (listed by kept frame 2) not armed by Boundary(3)");
  Store32((u << 12) + 0x24, 0x80000204u);
  CHECK_PAGES(3, 1);
  ss::Boundary(4);
  CHECK(MapAt(u) == 1, "page U (listed by kept frame 2) not armed by Boundary(4)");
  Store32((u << 12) + 0x28, 0x80000205u);
  CHECK_PAGES(4, 1);
  ss::Boundary(5);  // drops frame 2, the last kept frame that listed U
  CHECK(MapAt(u) == 0, "page U still armed after Boundary(5) dropped frame 2");
  Store32((u << 12) + 0x2C, 0x80000206u);
  CHECK_PAGES(5, 0);
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group g: aliases (plan G1-F B5): one copy a frame under one key whichever view writes the page.

static void RunAlias() {
  BeginGroup("g");
  if (!OpenSpace("log_alias")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t k = 0xA1234;     // physical 0x01234000: A0 A1234, C0 C1234, E0 E1233
  const uint32_t xex = 0x81234;   // 0x91234 keys to it
  const uint32_t low = 0xA005A;   // 0x7F05A keys to it
  PrepareAll({k, xex, low});
  ss::Watch(k, 1);
  ss::Watch(0x91234, 1);  // by its 0x9... page: keyed 0x81234
  ss::Watch(0x7F05A, 1);  // by its 0x7F... page: keyed A005A
  ss::Start(10);
  ss::Boundary(1);
  const PageBytes k1 = Snap(k);
  CHECK_ALIASES(k, 1, "Boundary(1): physical page");
  CHECK(MapAt(0xE1233) == 1, "the E0 byte of page A1234 not armed");
  CHECK_ALIASES(xex, 1, "Boundary(1): xex page");
  CHECK_ALIASES(low, 1, "Boundary(1): page under 7F");
  Store32(0xA1234040u, 0x80000301u);
  CHECK_PAGES(1, 1);
  CHECK_ALIASES(k, 0, "after the A0 store");
  ss::Boundary(2);
  Store32(0xC1234044u, 0x80000302u);
  CHECK_PAGES(2, 1);
  CHECK_ALIASES(k, 0, "after the C0 store");
  ss::Boundary(3);
  Store32(0xE1233048u, 0x80000303u);
  CHECK_PAGES(3, 1);
  CHECK_ALIASES(k, 0, "after the E0 store");
  ss::Boundary(4);
  Store32(0x91234100u, 0x80000304u);
  CHECK_PAGES(4, 1);
  CHECK_ALIASES(xex, 0, "after the 0x9... store");
  ss::Boundary(5);
  Store32(0x7F05A100u, 0x80000305u);
  CHECK_PAGES(5, 1);
  CHECK_ALIASES(low, 0, "after the 0x7F... store");
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(k, k1), "Load(1): the physical page written through A0, C0, E0 not as at Boundary(1)");
  const ss::LoadCounts lc = ss::LastLoadCounts();
  CHECK(lc.restored == 3 && lc.runs == 2, "Load(1): restored %u runs %u, want 3 (one page a key) and 2",
        unsigned(lc.restored), unsigned(lc.runs));
  // Watch of an E0 page key arms the A0 key of the E0 fold (L7): 0xE0000000 is physical 0x1000, key A0001.
  ss::Watch(0xE0000, 1);
  CHECK(MapAt(0xA0001) == 1 && MapAt(0xC0001) == 1 && MapAt(0xE0000) == 1 && MapAt(0x7F001) == 1,
        "Watch(0xE0000, 1) armed A0001 %u C0001 %u E0000 %u 7F001 %u, want all 1", unsigned(MapAt(0xA0001)),
        unsigned(MapAt(0xC0001)), unsigned(MapAt(0xE0000)), unsigned(MapAt(0x7F001)));
  CHECK(MapAt(0xA0000) == 0 && MapAt(0xE0001) == 0, "Watch(0xE0000, 1) armed a neighbour");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group h: Stop.

static void RunStop() {
  BeginGroup("h");
  if (!OpenSpace("log_stop")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t v = 0x40060, ph = 0xA0060;
  PrepareAll({v, ph});
  ss::Watch(v, 1);
  ss::Watch(ph, 1);
  ss::Start(10);
  ss::Boundary(1);
  Store32(v << 12, 0x80000401u);
  CHECK_PAGES(1, 1);
  CHECK_ALIASES(ph, 1, "precondition: the unwritten physical page armed before Stop");
  ss::Stop();
  const int left = CountNonZero();
  CHECK(left == 0, "Stop left %d map bytes set", left);
  CHECK_LOAD(1, ss::LoadResult::kNotStarted);
  CHECK(!ss::CanLoad(1), "CanLoad(1) true after Stop");
  CHECK(StatsZero(ss::FrameStats(1)), "FrameStats(1) not zero after Stop");
  ss::Start(10);
  ss::Boundary(5);
  CHECK(MapAt(v) == 1, "after Stop, Start, Boundary(5): the watched page is not armed");
  CHECK_ALIASES(ph, 1, "after Stop, Start, Boundary(5)");
  const PageBytes v5 = Snap(v);
  Store32((v << 12) + 4, 0x80000402u);
  CHECK_PAGES(5, 1);
  CHECK_LOAD(5, ss::LoadResult::kOk);
  CHECK(Same(v, v5), "after Stop and Start: Load(5) did not put the page back");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups i, k, l: the seams.

static std::atomic<bool> g_protect_on_release{false};
static thread_local bool t_kind3 = false;
static std::vector<std::pair<uint32_t, uint32_t>> g_invalidations;
static std::atomic<bool> g_canload_done{false};
static std::atomic<bool> g_canload_answer{false};
static bool g_canload_in_time = false;
static std::thread g_canload_thread;
static uint32_t g_canload_frame = 0;

static bool SeamProtect() {
  return g_protect_on_release.load();
}
static uint8_t SeamKind() {
  return t_kind3 ? 3 : 1;
}
static bool SeamInvalidate(uint32_t address, uint32_t length) {
  g_invalidations.emplace_back(address, length);
  if (g_invalidations.size() == 1) {
    // A second thread takes the log lock shared (CanLoad) while this call runs: it must return within 2 s.
    g_canload_done = false;
    g_canload_thread = std::thread([] {
      g_canload_answer = ss::CanLoad(g_canload_frame);
      g_canload_done = true;
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!g_canload_done.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    g_canload_in_time = g_canload_done.load();
  }
  return true;
}

static void RunSeams() {
  if (!OpenSpace("log_seams")) {
    BeginGroup("i");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t v = 0x40070, v2 = 0x40071, pa = 0xA0100, pb = 0xA0101, pc = 0xA0105;
  PrepareAll({v, v2, pa, pb, pc});
  ss::Watch(v, 2);
  ss::Watch(pa, 2);
  ss::Watch(pc, 1);
  ss::SetSeams(ss::Seams{&SeamKind, &SeamProtect, &SeamInvalidate, nullptr, nullptr});
  ss::Start(10);

  BeginGroup("i");
  ss::Boundary(1);
  const PageBytes v1 = Snap(v);
  Store32(v << 12, 0x80000501u);
  const PageBytes written = Snap(v);
  g_protect_on_release = true;
  CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);
  CHECK(Same(v, written), "a load refused with kProtectOnRelease wrote a byte");
  CHECK_LOAD(99, ss::LoadResult::kProtectOnRelease);  // the order of L9: before kNotLoadable
  g_protect_on_release = false;
  // T15s (P5 (c)): the seam answered true at the loads above, so the "seen on" bit holds until the next Start.
  CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);
  CHECK(Same(v, written), "a load refused by the sticky protect_on_release bit wrote a byte");
  CHECK(Same(v, written) && !Same(v, v1), "precondition: the page's copy differs from it");
  ss::Stop();
  ss::Start(10);  // the seam answers false: the bit is cleared
  ss::Boundary(1);
  const PageBytes v1b = Snap(v);
  Store32(v << 12, 0x80000511u);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(v, v1b), "with the seam false since Start, Load(1) did not put the page back");
  EndGroup();

  BeginGroup("k");
  ss::Boundary(2);
  std::atomic<bool> stored{false};
  std::thread kind3([&] {
    t_kind3 = true;
    Store32((v << 12) + 4, 0x80000502u);
    stored = true;
  });
  kind3.join();
  CHECK(stored.load(), "the kind 3 thread did not store");
  const ss::LogStats k2 = ss::FrameStats(2);
  CHECK(k2.pages == 1 && k2.kind3_miss == 1, "a kind 3 thread's miss: pages %u kind3_miss %u, want 1 1",
        unsigned(k2.pages), unsigned(k2.kind3_miss));
  ss::Boundary(3);
  Store32((v << 12) + 8, 0x80000503u);
  const ss::LogStats k3 = ss::FrameStats(3);
  CHECK(k3.pages == 1 && k3.kind3_miss == 0, "another thread's miss: pages %u kind3_miss %u, want 1 0",
        unsigned(k3.pages), unsigned(k3.kind3_miss));
  EndGroup();

  BeginGroup("l");
  ss::Boundary(4);
  const PageBytes s_v2 = Snap(v2), s_pa = Snap(pa), s_pb = Snap(pb), s_pc = Snap(pc);
  Store32((v2 << 12) + 0x10, 0x80000601u);
  Store32((pa << 12) + 0x10, 0x80000602u);
  Store32(0xC0101010u, 0x80000603u);  // page A0101 through C0
  Store32((pc << 12) + 0x10, 0x80000604u);
  CHECK_PAGES(4, 4);
  g_invalidations.clear();
  g_canload_frame = 4;
  CHECK_LOAD(4, ss::LoadResult::kOk);
  if (g_canload_thread.joinable()) {
    g_canload_thread.join();
  }
  CHECK(Same(v2, s_v2) && Same(pa, s_pa) && Same(pb, s_pb) && Same(pc, s_pc), "Load(4) did not restore the pages");
  const std::vector<std::pair<uint32_t, uint32_t>> want = {{0xA0100000u, 0x2000u}, {0xA0105000u, 0x1000u}};
  std::string got;
  for (const auto& [address, length] : g_invalidations) {
    char text[40];
    std::snprintf(text, sizeof(text), " (%08X, %X)", address, length);
    got += text;
  }
  CHECK(g_invalidations == want, "invalidate calls%s, want (A0100000, 2000) (A0105000, 1000)", got.c_str());
  bool all_a0 = true;
  for (const auto& [address, length] : g_invalidations) {
    all_a0 = all_a0 && address >= 0xA0000000u && address + (length - 1) <= 0xBFFFFFFFu;
  }
  CHECK(all_a0, "an invalidate address outside A0000000-BFFFFFFF");
  const ss::LoadCounts lc = ss::LastLoadCounts();
  CHECK(lc.restored == 4 && lc.runs == 2, "LastLoadCounts restored %u runs %u, want 4 2", unsigned(lc.restored),
        unsigned(lc.runs));
  CHECK(lc.invalidate_none == 0, "LastLoadCounts invalidate_none %u, want 0 (the seam answered true each time)",
        unsigned(lc.invalidate_none));
  CHECK(g_canload_in_time, "inside the invalidate call, a second thread's CanLoad did not return within 2 s");
  CHECK(g_canload_answer.load(), "inside the invalidate call, CanLoad(4) was false");
  EndGroup();

  // Group k3p (T15f, plan R-22 (e), ledger R256): a frame's kind-3 page and thread name are its FIRST kind-3 miss's.
  // Two kind-3 threads with two names miss on two pages in one frame (the first on v, then the second on v2), a
  // kind-1 miss after them: the frame keeps v and the first's name. The likeliest wrong version (each kind-3 miss
  // stores) shows v2 and the second name. Frame 2 (group k, set before the name seam existed: the five-member Seams)
  // keeps its page with no name; frame 3 (no kind-3 miss) shows none; frame 5 reopened by a load shows none again.
  BeginGroup("k3p");
  {
    static const char kFirst[] = "first_kind3";
    static const char kSecond[] = "second_kind3";
    static thread_local const char* t_name = nullptr;
    ss::SetSeams(ss::Seams{&SeamKind, &SeamProtect, &SeamInvalidate, nullptr, nullptr,
                           [] { return t_name; }});
    const ss::LogStats f2 = ss::FrameStats(2);
    CHECK(f2.kind3_miss == 1 && f2.kind3_page == v && f2.kind3_thread == nullptr,
          "frame 2 (one kind-3 miss on %05X, no name seam then): kind3_miss %u page %05X thread %s, want 1 %05X null",
          v, f2.kind3_miss, f2.kind3_page, f2.kind3_thread ? f2.kind3_thread : "(null)", v);
    const ss::LogStats f3 = ss::FrameStats(3);
    CHECK(f3.kind3_page == 0xFFFFFFFFu && f3.kind3_thread == nullptr,
          "frame 3 (no kind-3 miss): page %08X thread %s, want FFFFFFFF null", f3.kind3_page,
          f3.kind3_thread ? f3.kind3_thread : "(null)");
    ss::Boundary(5);
    std::thread first([&] {
      t_kind3 = true;
      t_name = kFirst;
      Store32((v << 12) + 0x20, 0x80000701u);
    });
    first.join();
    std::thread second([&] {
      t_kind3 = true;
      t_name = kSecond;
      Store32((v2 << 12) + 0x20, 0x80000702u);
    });
    second.join();
    Store32((pa << 12) + 0x20, 0x80000703u);  // this thread: kind 1, its name null
    const ss::LogStats f5 = ss::FrameStats(5);
    CHECK(f5.kind3_miss == 2 && f5.pages == 3, "precondition: frame 5 kind3_miss %u pages %u, want 2 3",
          f5.kind3_miss, f5.pages);
    CHECK(f5.kind3_page == v && f5.kind3_thread == kFirst, "(e) frame 5: kind3_page %05X thread %s, want %05X and "
          "\"%s\" (the first kind-3 miss's)", f5.kind3_page, f5.kind3_thread ? f5.kind3_thread : "(null)", v, kFirst);
    ss::Boundary(6);
    CHECK_LOAD(5, ss::LoadResult::kOk);
    const ss::LogStats r5 = ss::FrameStats(5);
    CHECK(r5.kind3_page == 0xFFFFFFFFu && r5.kind3_thread == nullptr && r5.kind3_miss == 0,
          "frame 5 reopened by Load(5): kind3_miss %u page %08X thread %s, want 0 FFFFFFFF null (reset with the frame)",
          r5.kind3_miss, r5.kind3_page, r5.kind3_thread ? r5.kind3_thread : "(null)");
    ss::SetSeams(ss::Seams{&SeamKind, &SeamProtect, &SeamInvalidate, nullptr, nullptr});
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group j: limits.

static void RunLimits() {
  BeginGroup("j");
  if (!OpenSpace("log_limits")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t p = 0x40080;
  PrepareAll({p});
  ss::Watch(p, 1);
  CHECK_LOAD(1, ss::LoadResult::kNotStarted);  // before Start
  ss::Boundary(1);
  CHECK(MapAt(p) == 0 && !ss::CanLoad(1), "a Boundary before Start armed a watched page (%u) or opened a frame",
        unsigned(MapAt(p)));
  ss::Start(3);
  ss::Start(10);  // a second Start changes nothing: the window stays 3
  for (uint32_t f = 1; f <= 5; f++) {
    ss::Boundary(f);
    Store32((p << 12) + 4 * f, 0x80000700u + f);
  }
  const PageBytes now = Snap(p);
  CHECK(!ss::CanLoad(2), "CanLoad(2) true with window 3 after Boundary(5) (the second Start changed the window?)");
  CHECK(ss::CanLoad(3), "CanLoad(3) false");
  CHECK_LOAD(2, ss::LoadResult::kNotLoadable);
  CHECK(Same(p, now), "a refused Load(2) wrote a byte");
  ss::MarkNotLoadable(4, 7);
  ss::MarkNotLoadable(4, 9);
  ss::MarkNotLoadable(4, 0);
  ss::MarkNotLoadable(99, 5);
  CHECK(ss::FrameStats(4).not_loadable == 7, "FrameStats(4).not_loadable %u, want 7 (the first reason)",
        unsigned(ss::FrameStats(4).not_loadable));
  CHECK(StatsZero(ss::FrameStats(99)), "FrameStats(99) of a frame not kept is not zero");
  CHECK(!ss::CanLoad(4) && !ss::CanLoad(3), "CanLoad(4) or CanLoad(3) true with frame 4 marked");
  CHECK_LOAD(4, ss::LoadResult::kNotLoadable);
  CHECK_LOAD(3, ss::LoadResult::kNotLoadable);
  CHECK(Same(p, now), "a refused Load of a marked frame wrote a byte");
  CHECK(ss::CanLoad(5), "CanLoad(5) (the open frame, after the marked one) false");
  ss::Boundary(9);  // skips 6-8: drops every kept frame
  CHECK(!ss::CanLoad(5) && StatsZero(ss::FrameStats(5)), "frame 5 kept across a skipping Boundary(9)");
  CHECK(!ss::CanLoad(4) && StatsZero(ss::FrameStats(4)), "frame 4 kept across a skipping Boundary(9)");
  CHECK(ss::CanLoad(9), "CanLoad(9) false after Boundary(9)");
  CHECK(!ss::CanLoad(7) && !ss::CanLoad(8),
        "after the skipping Boundary(9): CanLoad(7) %d CanLoad(8) %d, frames never opened", int(ss::CanLoad(7)),
        int(ss::CanLoad(8)));
  ss::Boundary(10);
  ss::Boundary(8);  // a number below the open one: drops every kept frame too
  CHECK(!ss::CanLoad(7) && !ss::CanLoad(9) && ss::CanLoad(8),
        "after Boundary(10), Boundary(8): CanLoad 7 %d 8 %d 9 %d", int(ss::CanLoad(7)), int(ss::CanLoad(8)),
        int(ss::CanLoad(9)));
  // A frame not kept whose ring slot is the open frame's (8 + 64): ignored (review F8).
  ss::MarkNotLoadable(8 + 64, 5);
  CHECK(ss::CanLoad(8) && ss::FrameStats(8).not_loadable == 0,
        "MarkNotLoadable(72) of a frame not kept marked frame 8 (same ring slot): CanLoad(8) %d not_loadable %u",
        int(ss::CanLoad(8)), unsigned(ss::FrameStats(8).not_loadable));
  ss::Stop();
  CHECK_LOAD(9, ss::LoadResult::kNotStarted);
  ss::Start(0);
  ss::Boundary(1);
  CHECK_LOAD(1, ss::LoadResult::kNotStarted);
  ss::Start(65);
  ss::Boundary(1);
  CHECK_LOAD(1, ss::LoadResult::kNotStarted);
  ss::Start(64);
  ss::Boundary(1);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group w: the sweep. Watch every page, then a strided set; the whole map against the alias oracle each time.

static int CompareWithOracle(const std::vector<uint8_t>& watched_place, const char* what) {
  const uint8_t* map = ss::Map();
  int mismatches = 0;
  for (uint32_t p = 0; p < 0x100000u; p++) {
    const uint8_t want = watched_place[g_place[p]] ? 1 : 0;
    if (map[p] != want) {
      if (mismatches < 8) {
        std::printf("w: %s: byte %05X is %u, want %u\n", what, p, unsigned(map[p]), unsigned(want));
      }
      mismatches++;
    }
  }
  return mismatches;
}

static void RunSweep() {
  BeginGroup("w");
  if (!OpenSpace("log_sweep")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  FillPlaces();
  const uint32_t window = 2;
  ss::Start(window);
  std::vector<uint8_t> watched(kPlaceCount, 0);
  // Every page of the eight guest rows.
  ss::Watch(0, 0x100000);
  ss::Boundary(1);
  std::fill(watched.begin(), watched.end(), uint8_t(1));
  int m = CompareWithOracle(watched, "every page watched");
  CHECK(m == 0, "every page watched: %d map bytes differ from the oracle", m);
  ss::Unwatch(0, 0x100000);
  uint32_t f = 2;
  for (uint32_t i = 0; i < window + 2; i++) {
    ss::Boundary(f++);
  }
  CHECK(CountNonZero() == 0, "everything unwatched, %u boundaries later: %d bytes set", window + 2, CountNonZero());
  // A strided set: every 7th page and every 11th from 3, so every row has watched and unwatched pages.
  std::fill(watched.begin(), watched.end(), uint8_t(0));
  uint32_t count = 0;
  for (uint32_t p = 0; p < 0x100000u; p++) {
    if (p % 7 == 0 || p % 11 == 3) {
      ss::Watch(p, 1);
      watched[g_place[p]] = 1;
      count++;
    }
  }
  ss::Boundary(f++);
  m = CompareWithOracle(watched, "strided set");
  CHECK(m == 0, "a strided set of %u pages watched: %d map bytes differ from the oracle", count, m);
  for (uint32_t p = 0; p < 0x100000u; p++) {
    if (p % 7 == 0 || p % 11 == 3) {
      ss::Unwatch(p, 1);
    }
  }
  for (uint32_t i = 0; i < window + 2; i++) {
    ss::Boundary(f++);
  }
  CHECK(CountNonZero() == 0, "the strided set unwatched, %u boundaries later: %d bytes set", window + 2,
        CountNonZero());
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group z: edges. L6 (a miss of length 0 counts the call and touches nothing), L7 (ranges past 0x100000 refused).

static void RunEdges() {
  BeginGroup("z");
  if (!OpenSpace("log_edges")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t p = 0x40090;
  PrepareAll({p, p + 1});
  ss::Watch(p, 2);
  ss::Start(10);
  ss::Boundary(1);
  CHECK(MapAt(p) == 1 && MapAt(p + 1) == 1, "precondition: pages 40090 and 40091 armed by Boundary(1)");
  const std::vector<uint8_t> map_before(ss::Map(), ss::Map() + kMapSize);
  const uint64_t calls = ss::MissCalls();
  rex_savestate_miss((p + 1) << 12, 0);  // T5 keyed its last byte as address - 1: page 40090
  CHECK(ss::MissCalls() == calls + 1, "a miss of length 0: MissCalls rose by %" PRIu64 ", want 1",
        ss::MissCalls() - calls);
  CHECK(std::memcmp(map_before.data(), ss::Map(), kMapSize) == 0, "a miss of length 0 changed a map byte");
  CHECK_PAGES(1, 0);
  ss::Watch(0xFFFFF, 2);  // past 0x100000: refused whole
  CHECK(MapAt(0) == 0 && MapAt(0xFFFFF) == 0, "Watch(0xFFFFF, 2) armed byte 0 (%u) or FFFFF (%u)",
        unsigned(MapAt(0)), unsigned(MapAt(0xFFFFF)));
  ss::Watch(0xFFFF0, 0x20);
  ss::Watch(5, 0);
  ss::Boundary(2);
  CHECK(MapAt(0) == 0 && MapAt(0xFFFFF) == 0 && MapAt(0xFFFF0) == 0 && MapAt(5) == 0,
        "after Boundary(2): a refused or empty Watch armed byte 0 %u, FFFFF %u, FFFF0 %u, 5 %u", unsigned(MapAt(0)),
        unsigned(MapAt(0xFFFFF)), unsigned(MapAt(0xFFFF0)), unsigned(MapAt(5)));
  // Positive control: the last page itself can be watched (it keys to A0000 by R52's fold).
  ss::Watch(0xFFFFF, 1);
  CHECK(MapAt(0xFFFFF) == 1 && MapAt(0xA0000) == 1, "Watch(0xFFFFF, 1) did not arm FFFFF (%u) and A0000 (%u)",
        unsigned(MapAt(0xFFFFF)), unsigned(MapAt(0xA0000)));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups r1-r6: ruling R64 (review F1). G1-F: Load(F) gives memory as at Boundary(F) for every kept F, also after
// an earlier load; design 6.4: a load to a frame where the page was listed still finds its copy, whoever wrote the
// page after the release. So Load(F) keeps, in the reopened frame F's log, the oldest copy (frames F on) of a page
// that an older kept frame lists and F does not; the copy counts in FrameStats(F).pages and against LogLimit().
// Window 3. Each sequence after the first starts from Stop and Start (no frame kept).

static void Restart() {
  ss::Stop();
  ss::Start(3);
}

static void RunCarry() {
  if (!OpenSpace("log_carry")) {
    BeginGroup("r1");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t r = 0x40300, rc = 0x40301, r2 = 0x40302, r3 = 0x40303, r4 = 0x40304, r5 = 0x40305;
  const uint32_t r6a = 0x40306, r6b = 0x40307;

  // (1) The reviewer's PROBE-A, after its control PROBE-C (the same steps without Load(2)).
  BeginGroup("r1");
  PrepareAll({r, rc, r2, r3, r4, r5, r6a, r6b});
  ss::Watch(rc, 1);
  ss::Start(3);
  ss::Boundary(1);
  const PageBytes c1 = Snap(rc);
  ss::Unwatch(rc, 1);
  ss::Boundary(2);
  Store32((rc << 12) + 0x10, 0x80000801u);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(rc, c1), "PROBE-C (no Load(2) first): Load(1) did not give R as at Boundary(1)");
  Restart();
  ss::Watch(r, 1);
  ss::Boundary(1);
  const PageBytes s1 = Snap(r);
  ss::Unwatch(r, 1);  // frame 1 lists R, frame 2 will not
  ss::Boundary(2);
  CHECK(MapAt(r) == 1, "PROBE-A: R not armed after Boundary(2) (kept frame 1 lists it)");
  Store32((r << 12) + 0x10, 0x80000802u);
  CHECK_PAGES(2, 1);
  const PageBytes written = Snap(r);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(Same(r, written), "PROBE-A: Load(2) wrote R back, which frame 2 does not list (L3)");
  CHECK(ss::CanLoad(1), "PROBE-A: CanLoad(1) false after Load(2)");
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(r, s1), "PROBE-A: Load(2) then Load(1): R not as at Boundary(1) (design 6.4)");
  EndGroup();

  // (2) R first written after Load(2), in the reopened frame 2: armed there, its copy taken, Load(1) puts it back.
  BeginGroup("r2");
  Restart();
  ss::Watch(r2, 1);
  ss::Boundary(1);
  const PageBytes s2 = Snap(r2);
  ss::Unwatch(r2, 1);
  ss::Boundary(2);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(MapAt(r2) == 1,
        "after Load(2): R (listed by kept frame 1, no copy from 2 on) not armed in the reopened frame 2");
  Store32((r2 << 12) + 0x20, 0x80000803u);
  CHECK_PAGES(2, 1);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(r2, s2), "R written only after Load(2): Load(1) did not give R as at Boundary(1)");
  EndGroup();

  // (3) Save, load, save again over (1): Load(2) twice in a row, then Load(1).
  BeginGroup("r3");
  Restart();
  ss::Watch(r3, 1);
  ss::Boundary(1);
  const PageBytes s3 = Snap(r3);
  ss::Unwatch(r3, 1);
  ss::Boundary(2);
  Store32((r3 << 12) + 0x30, 0x80000804u);
  const PageBytes w3 = Snap(r3);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(Same(r3, w3), "Load(2) twice wrote R back (L3)");
  CHECK_PAGES(2, 1);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(r3, s3), "Load(2), Load(2), Load(1): R not as at Boundary(1)");
  EndGroup();

  // (4) Written in frame 2 and again in the reopened frame 2: one copy in frame 2's log.
  BeginGroup("r4");
  Restart();
  ss::Watch(r4, 1);
  ss::Boundary(1);
  const PageBytes s4 = Snap(r4);
  ss::Unwatch(r4, 1);
  ss::Boundary(2);
  Store32((r4 << 12) + 0x40, 0x80000805u);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK_PAGES(2, 1);  // the carried copy counts
  CHECK(MapAt(r4) == 0, "the carried page is armed in the reopened frame 2 (its copy is in the log)");
  Store32((r4 << 12) + 0x44, 0x80000806u);
  CHECK_PAGES(2, 1);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(r4, s4), "written in 2 and in the reopened 2: Load(1) did not give R as at Boundary(1)");
  EndGroup();

  // (5) It stops being armed at the boundary that drops the last frame listing it, with a load in between.
  BeginGroup("r5");
  Restart();
  ss::Watch(r5, 1);
  ss::Boundary(1);
  ss::Unwatch(r5, 1);
  ss::Boundary(2);
  Store32((r5 << 12) + 0x50, 0x80000807u);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  ss::Boundary(3);
  CHECK(MapAt(r5) == 1, "R not armed by Boundary(3) (kept frame 1 lists it)");
  ss::Boundary(4);  // drops frame 1
  CHECK(MapAt(r5) == 0, "R still armed after Boundary(4) dropped frame 1, the last frame listing it");
  Store32((r5 << 12) + 0x54, 0x80000808u);
  CHECK_PAGES(4, 0);
  EndGroup();

  // (6) A carry that does not fit: an overflow of the reopened frame (L8), the page armed again at the next boundary.
  BeginGroup("r6");
  ss::SetLogLimitForTest(1);
  Restart();
  ss::Watch(r6a, 2);
  ss::Boundary(1);
  ss::Unwatch(r6a, 2);
  ss::Boundary(2);
  Store32(r6a << 12, 0x80000809u);
  ss::Boundary(3);
  Store32(r6b << 12, 0x8000080Au);
  CHECK(ss::CanLoad(2), "precondition: CanLoad(2) false before the carrying load");
  CHECK_LOAD(2, ss::LoadResult::kOk);
  const ss::LogStats st6 = ss::FrameStats(2);
  CHECK(st6.pages == 1 && st6.overflow == 1, "two carries into a log of limit 1: pages %u overflow %u, want 1 1",
        unsigned(st6.pages), unsigned(st6.overflow));
  CHECK(!ss::CanLoad(2) && !ss::CanLoad(1), "after the overflowing carry: CanLoad(2) %d CanLoad(1) %d, want 0 0",
        int(ss::CanLoad(2)), int(ss::CanLoad(1)));
  ss::Boundary(3);
  CHECK(MapAt(r6a) == 1 && MapAt(r6b) == 1,
        "after Boundary(3): the carried pages armed %u %u, want 1 1 (frame 1 kept)", unsigned(MapAt(r6a)),
        unsigned(MapAt(r6b)));
  ss::SetLogLimitForTest(65536);
  EndGroup();
}

// Groups r7-r10 (re-review V1, from its probe_rv2.inc v1-v4): the carry's parameters away from window 3, F = 2,
// K = 1 and one copy. Expected values from G1-F (Load(F) gives memory as at Boundary(F), every kept F, after an
// earlier load), design 6.4 and R64 D1 (the OLDEST copy from F on is carried, counted once in FrameStats(F).pages).

static void RunCarry2() {
  if (!OpenSpace("log_carry2")) {
    BeginGroup("r7");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t p1 = 0x40500, p2 = 0x40501, p3 = 0x40502, p4 = 0x40503;

  // r7 (v1): window 4, P listed by the oldest kept frame K = 1 only (not by 2, 3); Load(3) then Load(1).
  BeginGroup("r7");
  PrepareAll({p1, p2, p3, p4});
  ss::Watch(p1, 1);
  ss::Start(4);
  ss::Boundary(1);
  const PageBytes a1 = Snap(p1);
  ss::Unwatch(p1, 1);
  ss::Boundary(2);
  ss::Boundary(3);
  Store32((p1 << 12) + 0x10, 0x80000A01u);
  const PageBytes w1 = Snap(p1);
  CHECK_LOAD(3, ss::LoadResult::kOk);
  CHECK(Same(p1, w1), "r7: Load(3) wrote P back (L3)");
  CHECK_PAGES(3, 1);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(p1, a1), "r7: window 4, listed by frame 1 only: Load(3) then Load(1): P not as at Boundary(1)");
  EndGroup();

  // r8 (v2): window 4, P listed by the middle frame 2 only (not K = 1, not F-1 = 3, not F = 4); Load(4), Load(2).
  BeginGroup("r8");
  ss::Stop();
  ss::Start(4);
  ss::Boundary(1);
  ss::Watch(p2, 1);
  ss::Boundary(2);
  const PageBytes a2 = Snap(p2);
  ss::Unwatch(p2, 1);
  ss::Boundary(3);
  ss::Boundary(4);
  Store32((p2 << 12) + 0x20, 0x80000A02u);
  const PageBytes w2 = Snap(p2);
  CHECK_LOAD(4, ss::LoadResult::kOk);
  CHECK(Same(p2, w2), "r8: Load(4) wrote P back (L3)");
  CHECK_PAGES(4, 1);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(Same(p2, a2), "r8: window 4, listed by frame 2 only: Load(4) then Load(2): P not as at Boundary(2)");
  EndGroup();

  // r9 (v3): a carried page with copies in two frames from F on (2 and 3): the oldest is carried, once.
  BeginGroup("r9");
  ss::Stop();
  ss::Start(4);
  ss::Watch(p3, 1);
  ss::Boundary(1);
  const PageBytes a3 = Snap(p3);
  ss::Unwatch(p3, 1);
  ss::Boundary(2);
  Store32((p3 << 12) + 0x30, 0x80000A03u);  // frame 2's copy: P as at Boundary(2), which is P as at Boundary(1)
  ss::Boundary(3);
  Store32((p3 << 12) + 0x34, 0x80000A04u);  // frame 3's copy: P after the first store
  const PageBytes w3 = Snap(p3);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(Same(p3, w3), "r9: Load(2) wrote P back (L3)");
  CHECK_PAGES(2, 1);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(p3, a3), "r9: copies in 2 and 3: Load(2) then Load(1): P not as at Boundary(1)");
  EndGroup();

  // r10 (v4): P left (not listed by frame 2) and came back (listed by 3); Load(3), a store, Load(2), Load(1).
  BeginGroup("r10");
  ss::Stop();
  ss::Start(4);
  ss::Watch(p4, 1);
  ss::Boundary(1);
  const PageBytes a4 = Snap(p4);
  ss::Unwatch(p4, 1);
  ss::Boundary(2);
  ss::Watch(p4, 1);
  ss::Boundary(3);
  Store32((p4 << 12) + 0x40, 0x80000A05u);
  ss::Boundary(4);
  Store32((p4 << 12) + 0x44, 0x80000A06u);
  CHECK_LOAD(3, ss::LoadResult::kOk);
  CHECK(Same(p4, a4), "r10: Load(3) (frame 3 lists P): P not as at Boundary(3)");
  Store32((p4 << 12) + 0x48, 0x80000A07u);
  const PageBytes w4 = Snap(p4);
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(Same(p4, w4), "r10: Load(2) wrote P back (L3)");
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(p4, a4), "r10: left and came back: Load(3), Load(2), Load(1): P not as at Boundary(1)");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Groups nm1, nm2, pr, iv (T15s, ledger R201; brief P3, P5, P6 (a), (e), (f)): Load reserves before its first write
// (kNoMemory, SetCarryLimitForTest), the sticky protect_on_release bit, invalidate's false answers counted.
// "No byte written" is shown by bytes: every page the refused load would write holds a value its copy does not
// (a store made after the frame's boundary), so a write of the copy shows.

static std::atomic<bool> g_nm_protect{false};
static std::vector<std::pair<uint32_t, uint32_t>> g_nm_inv;
static uint32_t g_nm_false_at = 0;

static bool NmProtect() {
  return g_nm_protect.load();
}

static bool NmInvalidate(uint32_t address, uint32_t length) {
  g_nm_inv.emplace_back(address, length);
  return address != g_nm_false_at;
}

static bool LoadCountsEqual(const ss::LoadCounts& a, const ss::LoadCounts& b) {
  return a.restored == b.restored && a.skipped_equal == b.skipped_equal && a.runs == b.runs &&
         a.invalidate_none == b.invalidate_none;
}

static void RunNoMem() {
  if (!OpenSpace("log_nomem")) {
    BeginGroup("nm1");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t a = 0x40500, c1 = 0x40501, c2 = 0x40502, w = 0x40503;
  const uint32_t pa = 0xA0300, pb = 0xA0301, pc = 0xA0302, pd = 0xA0305;
  PrepareAll({a, c1, c2, w, pa, pb, pc, pd});

  // nm1: two carried pages (listed by frame 1, not by frame 2, copied in frame 2) need 8192 bytes of carry buffer.
  BeginGroup("nm1");
  ss::Watch(c1, 2);
  ss::Watch(a, 1);
  ss::Start(3);
  ss::Boundary(1);
  const PageBytes c1_1 = Snap(c1), c2_1 = Snap(c2);
  ss::Unwatch(c1, 2);
  ss::Boundary(2);
  const PageBytes a_2 = Snap(a);
  Store32((a << 12) + 0x10, 0x80000A01u);
  Store32((c1 << 12) + 0x10, 0x80000A02u);
  Store32((c2 << 12) + 0x10, 0x80000A03u);
  ss::Watch(w, 1);  // watched after Boundary(2): a Load(2) takes it out of the watched set and disarms it
  CHECK(!Same(a, a_2) && !Same(c1, c1_1) && !Same(c2, c2_1), "precondition: a page equals its copy");
  CHECK(MapAt(w) == 1, "precondition: W not armed by its Watch in an open frame");
  CHECK_PAGES(2, 3);
  const PageBytes la = Snap(a), lc1 = Snap(c1), lc2 = Snap(c2), lw = Snap(w);
  const std::vector<uint8_t> map1(ss::Map(), ss::Map() + kMapSize);
  const ss::LogStats f1 = ss::FrameStats(1), f2 = ss::FrameStats(2);
  const ss::LoadCounts counts1 = ss::LastLoadCounts();
  ss::SetCarryLimitForTest(2 * 4096 - 1);  // the first refused size
  CHECK_LOAD(2, ss::LoadResult::kNoMemory);
  CHECK(Same(a, la) && Same(c1, lc1) && Same(c2, lc2) && Same(w, lw), "a load refused with kNoMemory wrote a byte");
  CHECK(std::memcmp(map1.data(), ss::Map(), kMapSize) == 0, "a load refused with kNoMemory changed the store map");
  CHECK(StatsEqual(ss::FrameStats(1), f1) && StatsEqual(ss::FrameStats(2), f2),
        "a load refused with kNoMemory changed a frame's counts");
  CHECK(ss::CanLoad(1) && ss::CanLoad(2), "a load refused with kNoMemory dropped a kept frame");
  CHECK(LoadCountsEqual(ss::LastLoadCounts(), counts1), "a load refused with kNoMemory changed LastLoadCounts");
  ss::SetCarryLimitForTest(2 * 4096);  // the last accepted size
  CHECK_LOAD(2, ss::LoadResult::kOk);
  CHECK(Same(a, a_2), "Load(2) with the limit at the need did not restore A");
  CHECK(Same(c1, lc1) && Same(c2, lc2), "Load(2) wrote a carried page back (L3)");
  CHECK_PAGES(2, 2);  // the two carried copies
  CHECK(MapAt(w) == 0, "control: after Load(2), W (watched after Boundary(2)) is still armed");
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(c1, c1_1) && Same(c2, c2_1), "Load(1) after the carrying Load(2): C1, C2 not as at Boundary(1)");
  ss::SetCarryLimitForTest(0);
  EndGroup();

  // nm2: three restored physical pages need 12 bytes of physical keys (no carry).
  BeginGroup("nm2");
  Restart();
  ss::Watch(pa, 3);
  ss::Boundary(1);
  const PageBytes pa1 = Snap(pa), pb1 = Snap(pb), pc1 = Snap(pc);
  Store32((pa << 12) + 0x20, 0x80000A11u);
  Store32((pb << 12) + 0x20, 0x80000A12u);
  Store32((pc << 12) + 0x20, 0x80000A13u);
  CHECK(!Same(pa, pa1) && !Same(pb, pb1) && !Same(pc, pc1), "precondition: a physical page equals its copy");
  const PageBytes lpa = Snap(pa), lpb = Snap(pb), lpc = Snap(pc);
  const std::vector<uint8_t> map2(ss::Map(), ss::Map() + kMapSize);
  const ss::LogStats g1 = ss::FrameStats(1);
  const ss::LoadCounts counts2 = ss::LastLoadCounts();
  ss::SetCarryLimitForTest(3 * 4 - 1);
  CHECK_LOAD(1, ss::LoadResult::kNoMemory);
  CHECK(Same(pa, lpa) && Same(pb, lpb) && Same(pc, lpc), "a load refused with kNoMemory wrote a physical page");
  CHECK(std::memcmp(map2.data(), ss::Map(), kMapSize) == 0, "a load refused with kNoMemory changed the store map");
  CHECK(StatsEqual(ss::FrameStats(1), g1) && ss::CanLoad(1), "a load refused with kNoMemory changed frame 1");
  CHECK(LoadCountsEqual(ss::LastLoadCounts(), counts2), "a load refused with kNoMemory changed LastLoadCounts");
  ss::SetCarryLimitForTest(3 * 4);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(pa, pa1) && Same(pb, pb1) && Same(pc, pc1), "Load(1) with the limit at the need did not restore");
  const ss::LoadCounts n2 = ss::LastLoadCounts();
  CHECK(n2.restored == 3 && n2.runs == 1, "Load(1): restored %u runs %u, want 3 1", unsigned(n2.restored),
        unsigned(n2.runs));
  ss::SetCarryLimitForTest(0);
  EndGroup();

  // pr: the sticky "protect_on_release seen on" bit (P5 (c)).
  BeginGroup("pr");
  ss::SetSeams(ss::Seams{nullptr, &NmProtect, &NmInvalidate, nullptr, nullptr});
  Restart();
  ss::Boundary(1);
  Store32((a << 12) + 0x30, 0x80000A21u);
  g_nm_protect = true;
  ss::Boundary(2);  // on at a Boundary
  g_nm_protect = false;
  Store32((a << 12) + 0x34, 0x80000A22u);
  const PageBytes pr_a = Snap(a);
  CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);  // off at the Load: refused
  CHECK(Same(a, pr_a), "a load refused by the sticky bit wrote a byte");
  ss::Boundary(3);  // a Boundary with the seam off keeps the bit
  CHECK_LOAD(3, ss::LoadResult::kProtectOnRelease);
  Restart();  // Start with the seam off clears it
  ss::Boundary(1);
  Store32((a << 12) + 0x38, 0x80000A23u);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  ss::Stop();
  g_nm_protect = true;
  ss::Start(3);  // on at Start
  g_nm_protect = false;
  ss::Boundary(1);
  Store32((a << 12) + 0x3C, 0x80000A24u);
  CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);
  Restart();
  ss::Boundary(1);
  Store32((a << 12) + 0x40, 0x80000A25u);
  g_nm_protect = true;
  CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);  // on at the Load
  g_nm_protect = false;
  CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);  // and the bit holds
  EndGroup();

  // iv: invalidate's false answers counted (R60 F2).
  BeginGroup("iv");
  Restart();
  ss::Watch(pd, 1);
  ss::Boundary(1);
  Store32((pa << 12) + 0x50, 0x80000A31u);
  Store32((pb << 12) + 0x50, 0x80000A32u);
  Store32((pd << 12) + 0x50, 0x80000A33u);
  g_nm_inv.clear();
  g_nm_false_at = pd << 12;
  CHECK_LOAD(1, ss::LoadResult::kOk);
  const ss::LoadCounts iv1 = ss::LastLoadCounts();
  CHECK(g_nm_inv.size() == 2 && iv1.runs == 2, "precondition: %zu invalidate calls, runs %u, want 2 2",
        g_nm_inv.size(), unsigned(iv1.runs));
  CHECK(iv1.invalidate_none == 1, "invalidate_none %u, want 1 (the seam answered false for A0305000)",
        unsigned(iv1.invalidate_none));
  ss::Boundary(2);
  Store32((pa << 12) + 0x54, 0x80000A34u);
  Store32((pd << 12) + 0x54, 0x80000A35u);
  g_nm_false_at = 0;
  CHECK_LOAD(2, ss::LoadResult::kOk);
  const ss::LoadCounts iv2 = ss::LastLoadCounts();
  CHECK(iv2.invalidate_none == 0 && iv2.runs == 2, "every call answered true: invalidate_none %u runs %u, want 0 2",
        unsigned(iv2.invalidate_none), unsigned(iv2.runs));
  ss::SetSeams(ss::Seams{});
  EndGroup();
}

// Group n2: SetSeams before Enable is kept (review F3).

static bool EarlyProtect() {
  return true;
}

static void RunEarly() {
  BeginGroup("n2");
  ss::SetSeams(ss::Seams{nullptr, &EarlyProtect, nullptr, nullptr, nullptr});
  CHECK_LOAD(1, ss::LoadResult::kNotStarted);  // before Enable, with a seam set
  const bool placed = OpenSpace("log_early");
  CHECK(placed, "precondition: Enable failed");
  if (placed) {
    PrepareAll({0x40400});
    ss::Watch(0x40400, 1);
    ss::Start(10);
    ss::Boundary(1);
    Store32(0x40400010u, 0x80000901u);
    CHECK_LOAD(1, ss::LoadResult::kProtectOnRelease);  // the seam set before Enable is in force
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group eregs: group e's register harness on a miss that copies (ruling L12), then on an unkept page.

static bool g_ymm_ran = false;

static void CheckRegisters(const uint64_t* in, const uint64_t* out, bool avx, const char* what) {
  static const char* const kGprs[] = {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10"};
  int gpr_bad = 0, xmm_bad = 0, ymm_bad = 0;
  for (size_t i = 0; i < kWords; i++) {
    if (i < kYmmWords) {
      if (!avx && (i % 4) >= 2) {
        continue;
      }
      if (out[i] != in[i]) {
        ((i % 4) >= 2 ? ymm_bad : xmm_bad)++;
        std::printf("eregs: %s: ymm%zu's word %zu %016" PRIX64 ", was %016" PRIX64 "\n", what, i / 4, i % 4, out[i],
                    in[i]);
      }
    } else if (out[i] != in[i]) {
      gpr_bad++;
      std::printf("eregs: %s: %s %016" PRIX64 ", was %016" PRIX64 "\n", what, kGprs[i - kYmmWords], out[i], in[i]);
    }
  }
  CHECK(gpr_bad == 0, "%s: %d general purpose registers changed", what, gpr_bad);
  CHECK(xmm_bad == 0, "%s: %d XMM words (xmm0-15, low halves) changed", what, xmm_bad);
  CHECK(ymm_bad == 0, "%s: %d YMM upper-half words changed", what, ymm_bad);
}

static void RunRegs() {
  BeginGroup("eregs");
  if (!OpenSpace("log_regs")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const bool avx = CpuHasAvx();
  alignas(32) uint64_t in[kWords];
  for (size_t i = 0; i < kWords; i++) {
    in[i] = (0x0123456789ABCDEFull * uint64_t(i + 1)) ^ (uint64_t(i) << 56);
  }
  const uint32_t key = 0xA1358, unkept = 0xA2000;
  PrepareAll({key, unkept});
  ss::Watch(key, 1);
  ss::Start(10);
  ss::Boundary(1);
  CHECK(MapAt(key) == 1, "precondition: the watched page is not armed");
  struct Call {
    const char* what;
    uint32_t address;
  };
  const Call calls[] = {
      {"a copying miss", 0xA1358010u},
      {"a miss on the page copied already", 0xA1358020u},
      {"a miss on an unkept armed page", 0xA2000010u},
  };
  for (const Call& c : calls) {
    if (c.address == 0xA2000010u) {
      ss::SetPageArmed(unkept, true);
    }
    in[kYmmWords + 1] = c.address;
    in[kYmmWords + 2] = 4;
    alignas(32) uint64_t out[kWords] = {};
    const uint64_t before = ss::MissCalls();
    if (avx) {
      CallMissYmm(in, out);
    } else {
      CallMissXmm(in, out);
    }
    CHECK(ss::MissCalls() == before + 1, "%s: the miss's body did not run", c.what);
    CheckRegisters(in, out, avx, c.what);
    if (c.address == 0xA1358010u) {
      CHECK_PAGES(1, 1);
      CHECK(MapAt(key) == 0, "a copying miss left the page armed");
    }
  }
  CHECK(MapAt(unkept) == 0, "the miss on an unkept armed page did not clear it");
  CHECK_PAGES(1, 1);
  g_ymm_ran = avx;
  std::printf("eregs: YMM half ran: %s\n", avx ? "yes" : "no (the CPU reports no AVX)");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// T11s: masked pages (plan G2-I, ledger R119 TS2, brief t11s-brief.md S2 and A1 (a)-(e)). A mask's bit order is
// G2-I's: bit (i & 7) of mask[i >> 3] set = byte i saved. The masks are built here from that sentence, never from
// the code under test. Every stored value has its top bit set, so it differs from the Prepare pattern (below 0x80).

using MaskBytes = std::array<uint8_t, 512>;

// The mask that saves bytes [from, to) of the page and no other.
static MaskBytes MaskRange(uint32_t from, uint32_t to) {
  MaskBytes m{};
  for (uint32_t i = from; i < to; i++) {
    m[i >> 3] = uint8_t(m[i >> 3] | (1u << (i & 7)));
  }
  return m;
}

static bool WatchM(uint32_t page, const MaskBytes& m) {
  return ss::WatchMasked(page, *reinterpret_cast<const uint8_t(*)[512]>(m.data()));
}

// A store of 4 bytes at a byte offset of a page, as the generated code makes it (unaligned allowed).
static void StoreAt(uint32_t page, uint32_t offset, uint32_t value) {
  Store32((page << 12) + offset, value);
}

static uint8_t ByteOf(uint32_t page, uint32_t offset) {
  return *Host((page << 12) + offset);
}

// The page is `want` on the bytes where `saved` is true and `live` elsewhere; prints the first byte that is not.
static bool PageIs(uint32_t page, const PageBytes& want, const PageBytes& live, const MaskBytes& saved,
                   const char* what) {
  const uint8_t* const now = Host(page << 12);
  for (uint32_t i = 0; i < 4096; i++) {
    const bool in = (saved[i >> 3] >> (i & 7)) & 1;
    const uint8_t expect = in ? want[i] : live[i];
    if (now[i] != expect) {
      std::printf("  %s: byte %u is 0x%02X, want 0x%02X (%s; saved 0x%02X live 0x%02X)\n", what, i, now[i], expect,
                  in ? "a masked byte" : "an unmasked byte", want[i], live[i]);
      return false;
    }
  }
  return true;
}

// Group mn: before Enable WatchMasked refuses (false, nothing); after it, a page past 0xFFFFF is refused; the
// positive control (a mask on a fresh page) gives true.
static void RunMaskNever() {
  BeginGroup("mn");
  const MaskBytes all = MaskRange(0, 4096);
  CHECK(ss::Map() == nullptr, "precondition: the map exists before Enable");
  CHECK(!WatchM(0x40400, all), "WatchMasked before Enable returned true");
  if (!OpenSpace("log_masknever")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  CHECK(!WatchM(0x100000, all), "WatchMasked of page 0x100000 (past the guest's pages) returned true");
  CHECK(WatchM(0xFFFFF, all), "positive control: WatchMasked of the last page 0xFFFFF returned false");
  CHECK(WatchM(0x40400, all), "positive control: WatchMasked after Enable returned false");
  EndGroup();
}

static void RunMasks() {
  if (!OpenSpace("log_masks")) {
    BeginGroup("ma");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  // The brief's mask: bytes 0-27 not saved, 28-4095 saved.
  const MaskBytes m28 = MaskRange(28, 4096);
  const MaskBytes all = MaskRange(0, 4096);
  ss::Start(3);

  // (a) F = 1. Bytes 10-13 (unmasked) and 100-103 (masked) written in F+1, and 26-29 across the mask's edge (26, 27
  // unmasked, 28, 29 masked). Load(1) puts back 100-103, 28, 29 and leaves 10-13, 26, 27 as written. The likeliest
  // wrong version (the mask ignored in the write, m1) puts back bytes 10-13 too.
  BeginGroup("ma");
  {
    const uint32_t a = 0x40410;
    PrepareAll({a});
    CHECK(WatchM(a, m28), "WatchMasked(A) returned false");
    ss::Boundary(1);
    const PageBytes s1 = Snap(a);
    ss::Boundary(2);
    StoreAt(a, 10, 0x8A8B8C8Du);
    StoreAt(a, 100, 0x81828384u);
    StoreAt(a, 26, 0x91929394u);
    const PageBytes written = Snap(a);
    CHECK(!(written == s1) && ByteOf(a, 100) != s1[100] && ByteOf(a, 10) != s1[10],
          "precondition: the stores did not change bytes 10 and 100");
    CHECK_PAGES(2, 1);  // the log copies the whole page (one copy)
    CHECK_LOAD(1, ss::LoadResult::kOk);
    CHECK(ByteOf(a, 100) == s1[100], "byte 100 (masked) not put back: 0x%02X, want 0x%02X", ByteOf(a, 100), s1[100]);
    CHECK(ByteOf(a, 10) == written[10], "byte 10 (unmasked) put back: 0x%02X, want the written 0x%02X",
          ByteOf(a, 10), written[10]);
    CHECK(ByteOf(a, 27) == written[27] && ByteOf(a, 28) == s1[28],
          "the mask's edge: byte 27 0x%02X (want written 0x%02X), byte 28 0x%02X (want saved 0x%02X)", ByteOf(a, 27),
          written[27], ByteOf(a, 28), s1[28]);
    CHECK(PageIs(a, s1, written, m28, "A after Load(1)"), "page A not s1 on its masked bytes and live elsewhere");
    const ss::LoadCounts lc = ss::LastLoadCounts();
    CHECK(lc.restored == 1 && lc.skipped_equal == 0, "LastLoadCounts restored %u skipped_equal %u, want 1 0",
          unsigned(lc.restored), unsigned(lc.skipped_equal));
    ss::Unwatch(a, 1);
  }
  EndGroup();

  // (b) The "already holds the copy" test compares the masked bytes only. B differs from its copy only in bytes
  // 10-13 (unmasked): skipped, and bytes 10-13 keep their live value. B2 differs in bytes 100-103 (masked): written.
  // The likeliest wrong version (the whole page compared, m2) counts B as restored: restored 2, skipped 0.
  BeginGroup("mb");
  {
    const uint32_t b = 0x40420, b2 = 0x40421;
    ss::Stop();
    ss::Start(3);
    PrepareAll({b, b2});
    CHECK(WatchM(b, m28) && WatchM(b2, m28), "WatchMasked(B, B2) returned false");
    ss::Boundary(1);
    const PageBytes s2 = Snap(b2);
    ss::Boundary(2);
    StoreAt(b, 10, 0x8A8B8C8Du);
    StoreAt(b2, 100, 0x81828384u);
    const PageBytes live_b = Snap(b);
    const PageBytes live_b2 = Snap(b2);
    CHECK_PAGES(2, 2);
    CHECK_LOAD(1, ss::LoadResult::kOk);
    const ss::LoadCounts lc = ss::LastLoadCounts();
    CHECK(lc.skipped_equal == 1 && lc.restored == 1,
          "LastLoadCounts skipped_equal %u restored %u, want 1 1 (B equal on its masked bytes, B2 not)",
          unsigned(lc.skipped_equal), unsigned(lc.restored));
    CHECK(Same(b, live_b), "page B (equal on its masked bytes) changed by the load");
    CHECK(PageIs(b2, s2, live_b2, m28, "B2 after Load(1)"), "page B2 not s2 on its masked bytes and live elsewhere");
    ss::Unwatch(b, 1);
    ss::Unwatch(b2, 1);
  }
  EndGroup();

  // (c) Whole and masked; Unwatch; a different mask while logged.
  BeginGroup("mc");
  {
    const uint32_t c = 0x40430, c2 = 0x40431, d = 0x40432, e = 0x40433, g = 0x40434;
    ss::Stop();
    ss::Start(3);
    PrepareAll({c, c2, d, e, g});
    // c1: masked, then watched whole: whole. c2: whole, then masked: WatchMasked true, stays whole.
    CHECK(WatchM(c, m28), "WatchMasked(C) returned false");
    ss::Watch(c, 1);
    ss::Watch(c2, 1);
    CHECK(WatchM(c2, m28), "WatchMasked of a page watched whole returned false (G2-I: it stays whole)");
    // D: masked, unwatched in frame 1's window; a different mask while logged is refused.
    CHECK(WatchM(d, m28), "WatchMasked(D) returned false");
    ss::Boundary(1);
    const PageBytes c_1 = Snap(c), c2_1 = Snap(c2), d_1 = Snap(d);
    ss::Unwatch(d, 1);
    ss::Boundary(2);  // frame 2 does not list D; kept frame 1 does
    CHECK(MapAt(d) == 1, "precondition: D (listed by kept frame 1) not armed after Boundary(2)");
    CHECK(WatchM(d, m28), "the same mask again on D (logged, unwatched) returned false");
    ss::Unwatch(d, 1);
    CHECK(!WatchM(d, all), "a DIFFERENT mask on D while logged returned true");
    StoreAt(c, 10, 0x8A8B8C8Du);
    StoreAt(c2, 10, 0x8A8B8C8Du);
    StoreAt(d, 10, 0x8A8B8C8Du);
    StoreAt(d, 100, 0x81828384u);
    const PageBytes d_live = Snap(d);
    CHECK_LOAD(1, ss::LoadResult::kOk);
    CHECK(Same(c, c_1), "C (masked, then watched whole) not restored whole: byte 10 0x%02X, want 0x%02X",
          ByteOf(c, 10), c_1[10]);
    CHECK(Same(c2, c2_1), "C2 (whole, then masked) not restored whole: byte 10 0x%02X, want 0x%02X", ByteOf(c2, 10),
          c2_1[10]);
    CHECK(PageIs(d, d_1, d_live, m28, "D after Load(1)"),
          "D (unwatched in the window; a different mask refused) not restored by its own mask");
    ss::Unwatch(c, 1);
    ss::Unwatch(c2, 1);
    ss::Unwatch(d, 1);

    // E: masked, unwatched; the Boundary that drops the last frame listing it drops the mask (window 3).
    ss::Stop();
    ss::Start(3);
    CHECK(WatchM(e, m28), "WatchMasked(E) returned false");
    ss::Boundary(11);
    ss::Unwatch(e, 1);
    ss::Boundary(12);
    ss::Boundary(13);  // kept 11, 12, 13: frame 11 lists E
    CHECK(MapAt(e) == 1, "precondition: E (listed by kept frame 11) not armed at frame 13");
    CHECK(!WatchM(e, all), "a different mask on E while frame 11 (which lists it) is kept returned true");
    ss::Boundary(14);  // drops frame 11
    CHECK(MapAt(e) == 0, "E still armed after Boundary(14): the refused WatchMasked watched it");
    CHECK(WatchM(e, all), "after the Boundary that dropped E from the logged set, another mask returned false");
    ss::Boundary(15);
    const PageBytes e15 = Snap(e);
    StoreAt(e, 10, 0x8A8B8C8Du);
    CHECK_LOAD(15, ss::LoadResult::kOk);
    CHECK(Same(e, e15), "E's new mask (every byte) not in force: byte 10 0x%02X, want 0x%02X", ByteOf(e, 10),
          e15[10]);
    ss::Unwatch(e, 1);

    // G: masked and logged, then watched whole: every later Load, of any kept frame, restores it whole; a mask
    // after that on the page (watched whole) changes nothing.
    ss::Stop();
    ss::Start(3);
    CHECK(WatchM(g, m28), "WatchMasked(G) returned false");
    ss::Boundary(21);
    const PageBytes g21 = Snap(g);
    ss::Boundary(22);
    ss::Watch(g, 1);
    StoreAt(g, 10, 0x8A8B8C8Du);
    StoreAt(g, 100, 0x81828384u);
    CHECK_LOAD(21, ss::LoadResult::kOk);
    CHECK(Same(g, g21), "G (watched whole over its mask) not restored whole by Load(21): byte 10 0x%02X, want 0x%02X",
          ByteOf(g, 10), g21[10]);
    CHECK(WatchM(g, m28), "WatchMasked of G (watched whole) returned false");
    StoreAt(g, 12, 0x8A8B8C8Du);
    CHECK_LOAD(21, ss::LoadResult::kOk);
    CHECK(Same(g, g21), "G after a mask over its whole watch not restored whole: byte 12 0x%02X, want 0x%02X",
          ByteOf(g, 12), g21[12]);
    ss::Unwatch(g, 1);

    // W: watched whole, unwatched in the window (logged whole by kept frame 31): a mask is refused, and Load(31)
    // restores it whole.
    const uint32_t w = 0x40435;
    ss::Stop();
    ss::Start(3);
    PrepareAll({w});
    ss::Watch(w, 1);
    ss::Boundary(31);
    const PageBytes w31 = Snap(w);
    ss::Unwatch(w, 1);
    ss::Boundary(32);
    CHECK(MapAt(w) == 1, "precondition: W (listed whole by kept frame 31) not armed after Boundary(32)");
    CHECK(!WatchM(w, m28), "a mask on W (logged whole, not watched) returned true");
    StoreAt(w, 10, 0x8A8B8C8Du);
    CHECK_LOAD(31, ss::LoadResult::kOk);
    CHECK(Same(w, w31), "W (logged whole; its mask refused) not restored whole: byte 10 0x%02X, want 0x%02X",
          ByteOf(w, 10), w31[10]);
    ss::Unwatch(w, 1);
  }
  EndGroup();

  // (d) Bit order: only bit 0 of byte 0 set saves byte 0, not byte 7; only bit 7 of byte 1 saves byte 15, not 8.
  BeginGroup("md");
  {
    const uint32_t h = 0x40440, h2 = 0x40441;
    ss::Stop();
    ss::Start(3);
    PrepareAll({h, h2});
    MaskBytes bit0{}, bit15{};
    bit0[0] = 0x01;
    bit15[1] = 0x80;
    CHECK(WatchM(h, bit0) && WatchM(h2, bit15), "WatchMasked(H, H2) returned false");
    ss::Boundary(1);
    const PageBytes h_1 = Snap(h), h2_1 = Snap(h2);
    ss::Boundary(2);
    StoreAt(h, 0, 0x81828384u);
    StoreAt(h, 4, 0x85868788u);
    StoreAt(h2, 8, 0x81828384u);
    StoreAt(h2, 12, 0x85868788u);
    const PageBytes h_w = Snap(h), h2_w = Snap(h2);
    CHECK_LOAD(1, ss::LoadResult::kOk);
    CHECK(ByteOf(h, 0) == h_1[0] && ByteOf(h, 7) == h_w[7],
          "mask bit 0 of byte 0: byte 0 0x%02X (want saved 0x%02X), byte 7 0x%02X (want written 0x%02X)",
          ByteOf(h, 0), h_1[0], ByteOf(h, 7), h_w[7]);
    CHECK(PageIs(h, h_1, h_w, bit0, "H"), "page H not saved on byte 0 only");
    CHECK(ByteOf(h2, 15) == h2_1[15] && ByteOf(h2, 8) == h2_w[8],
          "mask bit 7 of byte 1: byte 15 0x%02X (want saved 0x%02X), byte 8 0x%02X (want written 0x%02X)",
          ByteOf(h2, 15), h2_1[15], ByteOf(h2, 8), h2_w[8]);
    CHECK(PageIs(h2, h2_1, h2_w, bit15, "H2"), "page H2 not saved on byte 15 only");
    ss::Unwatch(h, 2);
  }
  EndGroup();

  // (e) Membership across hops (observation 0870), window 3, F = 1: P is listed at 1, not at 2 or 3 (logged through
  // kept frame 1); Q is listed at 2 and 3, not at 1. Load(3) then Load(1). Load(3) puts back Q's masked bytes as at Boundary(3) and does not
  // write P (frame 3 does not list it; its copy is carried); Load(1) puts back P's masked bytes as at Boundary(1)
  // (frame 1's copy) and does not write Q. Unmasked bytes keep their live values throughout.
  BeginGroup("me");
  {
    const uint32_t p = 0x40450, q = 0x40451;
    ss::Stop();
    ss::Start(3);
    PrepareAll({p, q});
    CHECK(WatchM(p, m28), "WatchMasked(P) returned false");
    ss::Boundary(1);
    const PageBytes p1 = Snap(p);
    StoreAt(p, 10, 0x8A8B8C8Du);
    StoreAt(p, 100, 0x81828384u);
    ss::Unwatch(p, 1);
    CHECK(WatchM(q, m28), "WatchMasked(Q) in frame 1 returned false");
    ss::Boundary(2);
    StoreAt(p, 104, 0x85868788u);
    StoreAt(q, 10, 0x8A8B8C8Du);
    StoreAt(q, 100, 0x81828384u);
    ss::Boundary(3);
    const PageBytes q3 = Snap(q);
    StoreAt(p, 108, 0x89898989u);
    StoreAt(p, 12, 0x8C8C8C8Cu);
    StoreAt(q, 14, 0x8E8E8E8Eu);
    StoreAt(q, 104, 0x85868788u);
    const PageBytes p_live = Snap(p), q_live = Snap(q);
    CHECK_LOAD(3, ss::LoadResult::kOk);
    CHECK(Same(p, p_live), "Load(3) wrote P, which frame 3 does not list");
    CHECK(PageIs(q, q3, q_live, m28, "Q after Load(3)"), "Q after Load(3) not as at Boundary(3) on its masked bytes");
    const PageBytes q_after3 = Snap(q);
    CHECK(ss::CanLoad(1), "CanLoad(1) false after Load(3)");
    CHECK_LOAD(1, ss::LoadResult::kOk);
    CHECK(PageIs(p, p1, p_live, m28, "P after Load(1)"), "P after Load(3), Load(1) not as at Boundary(1) on its masked "
          "bytes");
    CHECK(Same(q, q_after3), "Load(1) wrote Q, which frame 1 does not list");
    ss::Unwatch(p, 2);
  }
  EndGroup();
}

// T11s fix 1 (ledger R127, review M3): two rules of WatchMasked no mask group could fail on.
static void RunMaskKey() {
  if (!OpenSpace("log_maskkey")) {
    BeginGroup("mk");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const MaskBytes m28 = MaskRange(28, 4096);
  const MaskBytes m40 = MaskRange(40, 4096);

  // (mk) WatchMasked keys the page by PageKey, as Watch does. PageKey folds an address to the page of the longest
  // view row holding the same bytes (savestate_map.cpp PageKey over kViews): page 0x91234 (the 0x9... xex view) is
  // the same bytes as 0x81234 and keys to 0x81234 (group g). The mask is given through 0x91234; the page is written,
  // restored and masked again through 0x81234. The likeliest wrong version (the raw page number as the key, mutant
  // mA) keeps the mask and the watch under 0x91234, a key no store names: the store through 0x81234 is not logged,
  // Load(1) puts nothing back, and a different mask through 0x81234 is taken (no entry, not logged, under 0x81234).
  BeginGroup("mk");
  {
    const uint32_t x = 0x81234, mirror = 0x91234;
    FillPlaces();
    CHECK(g_place[mirror] == g_place[x] && g_place[0x81235] != g_place[x],
          "precondition (the alias oracle): 0x91234 not the same bytes as 0x81234, or 0x81235 is");
    ss::Start(3);
    PrepareAll({x});
    CHECK(WatchM(mirror, m28), "WatchMasked(0x91234) returned false");
    ss::Boundary(1);
    const PageBytes s1 = Snap(x);
    ss::Boundary(2);
    StoreAt(x, 10, 0x8A8B8C8Du);
    StoreAt(x, 100, 0x81828384u);
    const PageBytes written = Snap(x);
    CHECK(ByteOf(x, 100) != s1[100] && ByteOf(x, 10) != s1[10],
          "precondition: the stores did not change bytes 10, 100");
    CHECK_PAGES(2, 1);  // the store through 0x81234 is logged under the key the mask was given under
    CHECK_LOAD(1, ss::LoadResult::kOk);
    CHECK(PageIs(x, s1, written, m28, "0x81234 after Load(1)"),
          "page 0x81234 (masked through 0x91234) not s1 on its masked bytes and live elsewhere after Load(1)");
    CHECK(!WatchM(x, m40),
          "WatchMasked(0x81234, another mask) while the page is logged (masked through 0x91234) returned true");
    CHECK(WatchM(x, m28), "WatchMasked(0x81234, the same mask as through 0x91234) returned false");
    ss::Unwatch(x, 1);
  }
  EndGroup();

  // (mo) WatchMasked in an open frame arms the page at once, as Watch does (design 6.4): its map byte (and every
  // alias's) is 1 before the next Boundary, and a store later in the same frame is logged in that frame. The
  // likeliest wrong version (armed only at the next Boundary, mutant mB) leaves the byte 0 and the store unlogged.
  // Outside an open frame the two agree. Load cannot tell them apart: a page watched after Boundary(F) is not written
  // back by Load(F) (group f2), so the observables are the map byte and the frame's page count (review M3).
  BeginGroup("mo");
  {
    const uint32_t p = 0x40460;
    ss::Stop();
    ss::Start(3);
    PrepareAll({p});
    ss::Boundary(1);
    CHECK(MapAt(p) == 0, "precondition: page 0x40460 armed before WatchMasked");
    CHECK(WatchM(p, m28), "WatchMasked(P) in open frame 1 returned false");
    CHECK_ALIASES(p, 1, "mo: a page masked while frame 1 is open");
    const PageBytes s1 = Snap(p);
    StoreAt(p, 100, 0x81828384u);
    CHECK(ByteOf(p, 100) != s1[100], "precondition: the store did not change byte 100");
    CHECK_PAGES(1, 1);  // the store in frame 1, after the mask, is logged in frame 1
    ss::Unwatch(p, 1);
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Mode stamps (T11 fix 2, ledger R155, R157; brief t11-fix2s-brief.md section 3 (a)-(i)): stamped watches. "Watched"
// is read through window 1: the next Boundary arms exactly the pages watched at it (Rearm: the logged set is the
// open frame's listed set, the watched set at the call), so the key's map byte after it says whether it is watched.
// Stamps are small literals: the log never reads the order counter.

static uint32_t g_st_frame = 0;

static bool WatchedNext(uint32_t page) {
  ss::Boundary(++g_st_frame);
  return MapAt(ss::PageKey(page << 12)) == 1;
}

static uint64_t Skipped() {
  return ss::UnwatchSkippedPages();
}

static void RunStamps() {
  // s0: before Enable, Unwatch with a stamp does nothing and the skip count is 0.
  BeginGroup("s0");
  CHECK(ss::Map() == nullptr, "precondition: the map exists before Enable");
  ss::Watch(0x40500, 1, 5);
  ss::Unwatch(0x40500, 1, 1);
  CHECK(Skipped() == 0, "UnwatchSkippedPages before Enable is %" PRIu64 ", want 0", Skipped());
  EndGroup();

  if (!OpenSpace("log_stamps")) {
    BeginGroup("sa");
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  ss::Start(1);
  ss::Boundary(++g_st_frame);

  // (a) Watch at t, Unwatch at s > t: cleared, nothing skipped.
  BeginGroup("sa");
  {
    const uint32_t p = 0x40510;
    const uint64_t k = Skipped();
    ss::Watch(p, 1, 10);
    CHECK(WatchedNext(p), "precondition: Watch(p, 1, 10) did not watch p");
    ss::Unwatch(p, 1, 11);
    CHECK(!WatchedNext(p), "Watch at 10, Unwatch at 11: p still watched");
    CHECK(Skipped() == k, "Watch at 10, Unwatch at 11: %" PRIu64 " pages skipped, want 0", Skipped() - k);
  }
  EndGroup();

  // (b) Watch at t, Unwatch at s < t: stays watched (and armed at once in the open frame), one skip a page. The range
  // q..q+2 mixes: q and q+1 watched at 30, q+2 at 5; Unwatch(q, 3, 10) skips q and q+1 (2 pages) and clears q+2. The
  // likeliest wrong versions: today's Unwatch (no stamp: all three cleared, 0 skipped), a whole-range decision (all
  // three kept or all cleared).
  BeginGroup("sb");
  {
    const uint32_t p = 0x40520;
    const uint64_t k = Skipped();
    ss::Watch(p, 1, 20);
    CHECK(MapAt(p) == 1, "precondition: a page watched in an open frame is not armed at once");
    ss::Unwatch(p, 1, 19);
    CHECK(MapAt(p) == 1, "Watch at 20, Unwatch at 19: p not armed in the open frame");
    CHECK(Skipped() == k + 1, "Watch at 20, Unwatch at 19: %" PRIu64 " pages skipped, want 1", Skipped() - k);
    CHECK(WatchedNext(p), "Watch at 20, Unwatch at 19: p not watched at the next Boundary");
    const uint32_t q = 0x40530;
    ss::Watch(q, 2, 30);
    ss::Watch(q + 2, 1, 5);
    const uint64_t k2 = Skipped();
    ss::Unwatch(q, 3, 10);
    CHECK(Skipped() == k2 + 2, "Unwatch(q, 3, 10) over stamps 30, 30, 5: %" PRIu64 " pages skipped, want 2",
          Skipped() - k2);
    ss::Boundary(++g_st_frame);
    CHECK(MapAt(q) == 1 && MapAt(q + 1) == 1 && MapAt(q + 2) == 0,
          "Unwatch(q, 3, 10) over stamps 30, 30, 5: watched %u %u %u, want 1 1 0", unsigned(MapAt(q)),
          unsigned(MapAt(q + 1)), unsigned(MapAt(q + 2)));
  }
  EndGroup();

  // (c) s == t: stays (the compare is strict), one skip.
  BeginGroup("sc");
  {
    const uint32_t p = 0x40540;
    ss::Watch(p, 1, 40);
    const uint64_t k = Skipped();
    ss::Unwatch(p, 1, 40);
    CHECK(Skipped() == k + 1, "Watch at 40, Unwatch at 40: %" PRIu64 " pages skipped, want 1", Skipped() - k);
    CHECK(WatchedNext(p), "Watch at 40, Unwatch at 40: p cleared (the compare must be strict)");
    ss::Unwatch(p, 1, 41);
    CHECK(!WatchedNext(p), "Watch at 40, Unwatch at 41: p still watched");
  }
  EndGroup();

  // (d) A masked page under (a)-(c): skipped at s < t and s == t with its mask kept (a different mask is still
  // refused while the page is logged; a dropped mask would leave the page whole, which takes any mask: true),
  // cleared at s > t.
  BeginGroup("sd");
  {
    const MaskBytes m28 = MaskRange(28, 4096);
    const MaskBytes m40 = MaskRange(40, 4096);
    const uint32_t m = 0x40550;
    CHECK(ss::WatchMasked(m, *reinterpret_cast<const uint8_t(*)[512]>(m28.data()), 50),
          "precondition: WatchMasked(m, m28, 50) returned false");
    const uint64_t k = Skipped();
    ss::Unwatch(m, 1, 49);
    ss::Unwatch(m, 1, 50);
    CHECK(Skipped() == k + 2, "masked page at 50, Unwatch at 49 and 50: %" PRIu64 " skipped, want 2", Skipped() - k);
    CHECK(WatchedNext(m), "masked page at 50, Unwatch at 49 and 50: cleared");
    CHECK(!WatchM(m, m40), "masked page left watched: another mask taken (its mask was dropped)");
    CHECK(WatchM(m, m28), "masked page left watched: its own mask refused");
    // That WatchMasked had seq 0: the stamp stays 50 (the larger), so an Unwatch at 50 still leaves the page.
    ss::Unwatch(m, 1, 50);
    CHECK(WatchedNext(m), "masked page at 50, WatchMasked again at 0, Unwatch at 50: cleared (the stamp went down)");
    ss::Unwatch(m, 1, 51);
    CHECK(!WatchedNext(m), "masked page at 50, Unwatch at 51: still watched");
  }
  EndGroup();

  // (e) The defaults: Watch() then Unwatch() clears, as today; a stamped Watch then a default Unwatch
  // (kUnwatchAlways) clears too; nothing skipped.
  BeginGroup("se");
  {
    const uint32_t p = 0x40560, p2 = 0x40561;
    const uint64_t k = Skipped();
    ss::Watch(p, 1);
    ss::Watch(p2, 1, 0xFFFFFFFFFFull);
    CHECK(WatchedNext(p) && WatchedNext(p2), "precondition: the two watches did not watch");
    ss::Unwatch(p, 1);
    ss::Unwatch(p2, 1);
    CHECK(!WatchedNext(p) && MapAt(p2) == 0, "default Unwatch left a page watched (p %u, p2 %u)",
          unsigned(MapAt(p)), unsigned(MapAt(p2)));
    CHECK(Skipped() == k, "the defaults: %" PRIu64 " pages skipped, want 0", Skipped() - k);
  }
  EndGroup();

  // (f) Aliasing: Watch at t through E0 page 0xE0200, Unwatch at s < t through A0 page 0xA0201, the same physical
  // page (PageKey folds both to the A0 page 0xA0201: E0's view starts 0x1000 into physical memory, group g). Stays.
  BeginGroup("sf");
  {
    const uint32_t e = 0xE0200, a = 0xA0201;
    CHECK(ss::PageKey(e << 12) == a && ss::PageKey(a << 12) == a, "precondition: PageKey(E0200) %05X, PageKey(A0201) "
          "%05X, want both A0201", unsigned(ss::PageKey(e << 12)), unsigned(ss::PageKey(a << 12)));
    ss::Watch(e, 1, 60);
    const uint64_t k = Skipped();
    ss::Unwatch(a, 1, 59);
    CHECK(Skipped() == k + 1, "aliased: %" PRIu64 " skipped, want 1", Skipped() - k);
    CHECK(WatchedNext(a), "Watch at 60 through E0200, Unwatch at 59 through A0201: the page was cleared");
    ss::Unwatch(a, 1, 61);
    CHECK(!WatchedNext(e), "positive control: Unwatch at 61 through A0201 left E0200's page watched");
  }
  EndGroup();

  // (g) Watch at t then Watch at u < t: the stamp stays t, so an Unwatch at s in (u, t] leaves it watched.
  BeginGroup("sg");
  {
    const uint32_t p = 0x40570;
    ss::Watch(p, 1, 70);
    ss::Watch(p, 1, 65);
    ss::Unwatch(p, 1, 68);
    CHECK(WatchedNext(p), "Watch at 70, Watch at 65, Unwatch at 68: cleared (the stamp went down to 65)");
    ss::Unwatch(p, 1, 70);
    CHECK(WatchedNext(p), "Watch at 70, Watch at 65, Unwatch at 70: cleared");
    ss::Unwatch(p, 1, 71);
    CHECK(!WatchedNext(p), "Watch at 70, Watch at 65, Unwatch at 71: still watched");
    // The masked form raises the stamp too: WatchMasked at 90 over a page watched at 85.
    const MaskBytes m28 = MaskRange(28, 4096);
    const uint32_t r = 0x40571;
    ss::Watch(r, 1, 85);
    CHECK(ss::WatchMasked(r, *reinterpret_cast<const uint8_t(*)[512]>(m28.data()), 90),
          "precondition: WatchMasked over a page watched whole returned false");
    ss::Unwatch(r, 1, 88);
    CHECK(WatchedNext(r), "Watch at 85, WatchMasked at 90, Unwatch at 88: cleared (WatchMasked did not raise it)");
    ss::Unwatch(r, 1, 91);
    CHECK(!WatchedNext(r), "Watch at 85, WatchMasked at 90, Unwatch at 91: still watched");
  }
  EndGroup();

  // (h) A clear resets the stamp: Watch at t, Unwatch at s > t (cleared), Watch at u < t, Unwatch at v in (u, t]:
  // cleared. Without the reset the stamp would still be t and v would be skipped.
  BeginGroup("sh");
  {
    const uint32_t p = 0x40580;
    ss::Watch(p, 1, 80);
    ss::Unwatch(p, 1, 81);
    CHECK(!WatchedNext(p), "precondition: Watch at 80, Unwatch at 81: still watched");
    ss::Watch(p, 1, 75);
    const uint64_t k = Skipped();
    ss::Unwatch(p, 1, 78);
    CHECK(!WatchedNext(p), "after a clear, Watch at 75, Unwatch at 78: still watched (the clear kept stamp 80)");
    CHECK(Skipped() == k, "after a clear, Watch at 75, Unwatch at 78: %" PRIu64 " skipped, want 0", Skipped() - k);
  }
  EndGroup();

  // (i) The refusals stay: a range past 0x100000 is refused whole (nothing cleared, nothing skipped, no stamp
  // written), count 0 does nothing; the positive control clears.
  BeginGroup("si");
  {
    const uint32_t last = 0xFFFFF;
    ss::Watch(last, 1, 5);
    CHECK(WatchedNext(last), "precondition: Watch(0xFFFFF, 1, 5) did not watch");
    ss::Watch(0xFFFFE, 3, 1000);  // refused whole: no stamp written on 0xFFFFF
    const uint64_t k = Skipped();
    ss::Unwatch(0xFFFFE, 3, 2);  // refused whole: 0xFFFFF is at 5, so a taken call would skip it
    ss::Unwatch(last, 0, 100);   // count 0: nothing
    CHECK(Skipped() == k, "refused Unwatch calls counted %" PRIu64 " skips", Skipped() - k);
    CHECK(WatchedNext(last), "a refused or empty Unwatch cleared 0xFFFFF");
    ss::Unwatch(last, 1, 6);
    CHECK(!WatchedNext(last), "Unwatch(0xFFFFF, 1, 6) over a watch at 5 left it watched (a refused Watch at 1000 "
          "wrote its stamp?)");
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// T16a (rulings Z9, R283; brief t16a-brief.md section 2, S5 check items a1, a4-a6, a8, a9): the judge's exports.
// Modes judge (groups jk, jm), drop (group jd) and freerun (group jf), each a fresh process, so the drop switch and
// the free-running register start at their defaults. Expected keys, masks and ranges are written here from the
// rules (PageKey: physical page n keys to 0xA0000 + n, the E0 row one page off, a 0x9 page to its 0x8 page; G2-I's
// bit order, MaskRange above), never read from the code under test.
// Guards (rows BASE or a stub already passes; their RED is their mutants' FAIL lines, observation 1001): the
// before-Enable and before-Watch rows, the false-and-untouched rows of ListedMask, and the drop group's "switch 0
// copies" rows.

static constexpr uint32_t kSentinelKey = 0xFFFFFFFFu;

// ListedKeys into `capacity` sentinels (capacity > 0); returns the answer, the buffer in *buf.
static size_t KeysInto(std::vector<uint32_t>* buf, size_t capacity, size_t max) {
  buf->assign(capacity, kSentinelKey);
  return ss::ListedKeys(buf->data(), max);
}

// `got` holds `want` in its first want.size() slots and sentinels after them; the differences go to *detail.
static bool KeysAre(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want, std::string* detail) {
  bool ok = true;
  for (size_t i = 0; i < got.size(); i++) {
    const uint32_t expect = i < want.size() ? want[i] : kSentinelKey;
    if (got[i] != expect) {
      char text[64];
      std::snprintf(text, sizeof(text), " [%zu]=%05X want %05X", i, unsigned(got[i]), unsigned(expect));
      *detail += text;
      ok = false;
    }
  }
  return ok;
}

#define CHECK_KEYS(capacity, max, want_count, want, what)                                                       \
  do {                                                                                                          \
    std::vector<uint32_t> buf_;                                                                                 \
    const size_t n_ = KeysInto(&buf_, capacity, max);                                                           \
    std::string d_;                                                                                             \
    const bool same_ = KeysAre(buf_, want, &d_);                                                                \
    CHECK(n_ == size_t(want_count) && same_, "%s: ListedKeys(buf[%zu], %zu) returned %zu, want %zu;%s", what, \
          size_t(capacity), size_t(max), n_, size_t(want_count), d_.c_str());                                   \
  } while (0)

static bool AllBytes(const uint8_t* bytes, size_t n, uint8_t value) {
  for (size_t i = 0; i < n; i++) {
    if (bytes[i] != value) {
      return false;
    }
  }
  return true;
}

// ListedMask of `key` into a buffer of 0xA5: false, and the buffer untouched (a guard: a stub passes it).
#define CHECK_NO_MASK(key, what)                                                                         \
  do {                                                                                                   \
    uint8_t b_[512];                                                                                     \
    std::memset(b_, 0xA5, sizeof(b_));                                                                   \
    const bool got_ = ss::ListedMask(key, b_);                                                           \
    CHECK(!got_ && AllBytes(b_, sizeof(b_), 0xA5), "%s: ListedMask(%05X) gave %d, buffer untouched %d", \
          what, unsigned(key), int(got_), int(AllBytes(b_, sizeof(b_), 0xA5)));                          \
  } while (0)

// Group jk: ListedKeys (and a5's before-Watch rows for both reads).
static void RunJudgeKeys() {
  BeginGroup("jk");
  CHECK(ss::Map() == nullptr, "precondition: a map before Enable");
  CHECK(ss::ListedKeys(nullptr, 0) == 0, "ListedKeys before Enable returned %zu, want 0", ss::ListedKeys(nullptr, 0));
  CHECK_NO_MASK(0x40000, "before Enable");
  if (!OpenSpace("log_judge")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  CHECK(ss::ListedKeys(nullptr, 0) == 0, "ListedKeys after Enable, before the first Watch, returned %zu, want 0",
        ss::ListedKeys(nullptr, 0));
  CHECK_NO_MASK(0x40000, "after Enable, before the first Watch");
  // Watches in a non-ascending order of calls: one physical page through three of its aliases, an xex page through
  // its 0x9 alias, a run of three, and a pair across a 64-bit word of the set (3F | 40).
  ss::Watch(0x40005, 1);
  ss::Watch(0xE1233, 1);  // physical 0x01234000 by its E0 alias: key A1234
  ss::Watch(0x4003F, 2);
  ss::Watch(0x40001, 1);
  ss::Watch(0x91234, 1);  // keyed 0x81234
  ss::Watch(0xC1234, 1);  // the same physical page by C0: key A1234 again
  ss::Watch(0x40010, 3);
  ss::Watch(0xA1234, 1);  // and by its key
  const std::vector<uint32_t> all = {0x40001, 0x40005, 0x40010, 0x40011, 0x40012, 0x4003F, 0x40040, 0x81234, 0xA1234};
  CHECK(ss::ListedKeys(nullptr, 0) == 9, "ListedKeys(nullptr, 0) returned %zu, want 9", ss::ListedKeys(nullptr, 0));
  CHECK(ss::ListedKeys(nullptr, 100) == 9, "ListedKeys(nullptr, 100) returned %zu, want 9",
        ss::ListedKeys(nullptr, 100));
  CHECK_KEYS(16, 16, 9, all, "nine keys, ascending, the physical page once");
  CHECK_KEYS(9, 9, 9, all, "max equal to the count");
  const std::vector<uint32_t> first3 = {0x40001, 0x40005, 0x40010};
  CHECK_KEYS(16, 3, 9, first3, "max 3 below the count: the first 3 written, the count returned");
  const std::vector<uint32_t> none;
  CHECK_KEYS(4, 0, 9, none, "max 0: nothing written, the count returned");
  // After an Unwatch (a plain page, and the physical page by another alias) and after later Watches.
  ss::Unwatch(0x40005, 1);
  ss::Unwatch(0xC1234, 1);
  const std::vector<uint32_t> after_unwatch = {0x40001, 0x40010, 0x40011, 0x40012, 0x4003F, 0x40040, 0x81234};
  CHECK_KEYS(16, 16, 7, after_unwatch, "after Unwatch(40005) and Unwatch(C1234)");
  ss::Watch(0x40020, 1);
  ss::Watch(0x00003, 1);
  const std::vector<uint32_t> after_watch = {0x00003, 0x40001, 0x40010, 0x40011, 0x40012,
                                             0x40020, 0x4003F, 0x40040, 0x81234};
  CHECK_KEYS(16, 16, 9, after_watch, "after Watch(40020) and Watch(3)");
  EndGroup();
}

// Group jm: ListedMask (mode judge, after jk: the space is open and jk's keys are watched).
static void RunJudgeMasks() {
  BeginGroup("jm");
  if (ss::Map() == nullptr) {
    CHECK(false, "precondition: group jk's Enable did not hold");
    EndGroup();
    return;
  }
  // A mask with two runs, neither byte-aligned at both ends: bytes 5..12 and 4000..4092.
  MaskBytes m = MaskRange(5, 13);
  const MaskBytes high = MaskRange(4000, 4093);
  for (size_t i = 0; i < m.size(); i++) {
    m[i] = uint8_t(m[i] | high[i]);
  }
  const uint32_t masked = 0x40400, whole = 0x40401, unlisted = 0x40402, made_whole = 0x40403, dropped = 0x40404;
  CHECK(PrepareAll({masked, whole, unlisted, made_whole, dropped}), "precondition: Prepare failed");
  CHECK(WatchM(masked, m), "precondition: WatchMasked(40400) refused");
  ss::Watch(whole, 1);
  CHECK(WatchM(made_whole, m), "precondition: WatchMasked(40403) refused");
  ss::Watch(made_whole, 1);  // a whole watch makes the masked page whole (Watch drops its mask)
  CHECK(WatchM(dropped, m), "precondition: WatchMasked(40404) refused");
  uint8_t got[512];
  std::memset(got, 0xA5, sizeof(got));
  const bool has = ss::ListedMask(masked, got);
  CHECK(has && std::memcmp(got, m.data(), sizeof(got)) == 0,
        "ListedMask(40400) gave %d; mask equal to WatchMasked's %d (got[0] %02X want %02X, got[1] %02X want %02X)",
        int(has), int(std::memcmp(got, m.data(), sizeof(got)) == 0), got[0], m[0], got[1], m[1]);
  CHECK_NO_MASK(whole, "a whole key");
  CHECK_NO_MASK(unlisted, "an unlisted key");
  CHECK_NO_MASK(made_whole, "a masked key a whole Watch made whole");
  CHECK_NO_MASK(0x100000, "a key past 0xFFFFF");
  CHECK(!ss::ListedMask(masked, nullptr), "ListedMask(40400, nullptr) returned true");
  // Load applies exactly the mask ListedMask returns: stores inside and outside it in frame 1, then Load(1); the page
  // is as at Boundary(1) on the bytes the returned mask saves (PageIs reads it by G2-I's bit order) and as stored on
  // every other byte.
  MaskBytes returned{};
  std::memcpy(returned.data(), got, returned.size());
  ss::Start(10);
  ss::Boundary(1);
  const PageBytes before = Snap(masked);
  StoreAt(masked, 4, 0x80818283u);     // byte 4 outside, 5..7 inside
  StoreAt(masked, 12, 0x84858687u);    // byte 12 inside, 13..15 outside
  StoreAt(masked, 3998, 0x88898A8Bu);  // 3998, 3999 outside, 4000, 4001 inside
  StoreAt(masked, 2000, 0x8C8D8E8Fu);  // all outside
  const PageBytes stored = Snap(masked);
  ss::Boundary(2);
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(PageIs(masked, before, stored, returned, "Load(1)"),
        "Load(1): page 40400 not as at Boundary(1) on ListedMask's bytes and as stored elsewhere");
  // a1: a masked key Unwatched while the logged set holds it: Unwatch drops no mask (DropMasksOutside runs at the
  // next Boundary, Load or Stop), but the key is not watched: false, the buffer untouched.
  ss::Unwatch(dropped, 1);
  CHECK_NO_MASK(dropped, "a masked key Unwatched after Load(1), its mask still held");
  // The mask was still held: the same mask is accepted again (a dropped mask would be refused here, "logged whole
  // by a kept frame"), and ListedMask then gives it.
  CHECK(WatchM(dropped, m), "precondition of the a1 row: WatchMasked(40404) with its own mask refused");
  std::memset(got, 0xA5, sizeof(got));
  CHECK(ss::ListedMask(dropped, got) && std::memcmp(got, m.data(), sizeof(got)) == 0,
        "ListedMask(40404) after the second WatchMasked: false or a different mask");
  EndGroup();
}

// Group jd: SetMissDropForTest. One frame: a miss with the switch 0 copies (guard), then on (1) a miss through an
// alias of a physical page is dropped, a second miss on it copies nothing, on (5) drops another page, and back at 0
// a miss copies again. Load(1) then shows the dropped pages absent from frame 1's log.
static void RunJudgeDrop() {
  BeginGroup("jd");
  if (!OpenSpace("log_drop")) {
    CHECK(false, "the test space could not be made or Enable failed");
    EndGroup();
    return;
  }
  const uint32_t k = 0xA1234;  // physical 0x01234000: A0 A1234, C0 C1234, E0 E1233
  const uint32_t plain = 0x40000, before_on = 0x40001, after_off = 0x40002;
  CHECK(PrepareAll({k, plain, before_on, after_off}), "precondition: Prepare failed");
  ss::Watch(k, 1);
  ss::Watch(plain, 1);
  ss::Watch(before_on, 1);
  ss::Watch(after_off, 1);
  ss::Start(10);
  ss::Boundary(1);
  const PageBytes k1 = Snap(k), before_on1 = Snap(before_on), after_off1 = Snap(after_off);
  CHECK_ALIASES(k, 1, "Boundary(1)");
  Store32(0x40001010u, 0x80000401u);
  CHECK_PAGES(1, 1);  // guard: the switch at its default copies
  ss::SetMissDropForTest(1);
  Store32(0xC1234040u, 0x80000402u);  // through C0
  {
    const ss::LogStats st = ss::FrameStats(1);
    CHECK(st.pages == 1 && st.overflow == 0, "after the dropped miss: pages %u overflow %u, want 1 and 0",
          unsigned(st.pages), unsigned(st.overflow));
  }
  CHECK_ALIASES(k, 0, "after the dropped miss (other aliases cleared, key stored 0)");
  rex_savestate_miss(0xA1234044u, 4);  // called directly: the map bytes are 0, so Store32 would not call it
  CHECK_PAGES(1, 1);
  ss::SetMissDropForTest(5);  // any non-zero value is on (ruling a8)
  Store32(0x40000020u, 0x80000403u);
  CHECK_PAGES(1, 1);
  CHECK_ALIASES(plain, 0, "after the second dropped miss");
  const PageBytes k_stored = Snap(k), plain_stored = Snap(plain);
  CHECK(!Same(k, k1), "precondition: the dropped store did not change page A1234");
  ss::SetMissDropForTest(0);
  Store32(0x40002010u, 0x80000404u);
  CHECK_PAGES(1, 2);  // guard: off again, a miss copies
  ss::Boundary(2);
  // A dropped page has no copy in frame 1, so Rearm (which re-arms the closing frame's copied pages) leaves it quiet.
  CHECK_ALIASES(k, 0, "Boundary(2): the dropped page is not re-armed");
  CHECK_ALIASES(before_on, 1, "Boundary(2): a copied page is re-armed");
  CHECK_LOAD(1, ss::LoadResult::kOk);
  CHECK(Same(before_on, before_on1) && Same(after_off, after_off1),
        "Load(1): the copied pages 40001 and 40002 not as at Boundary(1)");
  CHECK(Same(k, k_stored) && Same(plain, plain_stored),
        "Load(1): a dropped page was restored (A1234 as stored %d, 40000 as stored %d)", int(Same(k, k_stored)),
        int(Same(plain, plain_stored)));
  EndGroup();
}

// Group jf: the free-running register, the log never enabled (a4). The ninth range refused: the host sees the core's
// false answer and the unchanged count; NoteFreeRunning's log line is in savestate_glue.cpp (DLL only, not here, a9).
static void RunJudgeFreeRunning() {
  BeginGroup("jf");
  CHECK(ss::Map() == nullptr, "precondition: a map in a mode that never enables");
  CHECK(ss::FreeRunning(nullptr, 0) == 0, "FreeRunning before any note returned %zu, want 0",
        ss::FreeRunning(nullptr, 0));
  static const char* const kNames[10] = {"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"};
  const uint32_t address[10] = {0x831A7AD0u, 0x00001000u, 0x7FFF0010u, 0x40000000u, 0x00000004u,
                                0xBFFFFFFCu, 0x831A7AC0u, 0x00000010u, 0x00000020u, 0x00000030u};  // not sorted
  const uint32_t bytes[10] = {4, 8, 1, 4096, 2, 4, 4, 16, 3, 5};
  for (int i = 0; i < 8; i++) {
    CHECK(ss::detail::AddFreeRunning(address[i], bytes[i], kNames[i]), "AddFreeRunning of range %d refused", i);
  }
  static const char kSentinelName[] = "sentinel";
  auto fill = [&](ss::FreeRunningRange* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
      out[i] = ss::FreeRunningRange{0xEEEEEEEEu, 0xEEEEEEEEu, kSentinelName};
    }
  };
  // out[0 .. want) are ranges 0 .. want in order (the name pointer as given), out[want .. n) sentinels.
  auto same = [&](const ss::FreeRunningRange* out, size_t n, size_t want) {
    for (size_t i = 0; i < n; i++) {
      const bool ok = i < want ? out[i].address == address[i] && out[i].bytes == bytes[i] && out[i].name == kNames[i]
                               : out[i].address == 0xEEEEEEEEu && out[i].bytes == 0xEEEEEEEEu &&
                                     out[i].name == kSentinelName;
      if (!ok) {
        std::printf("  slot %zu: address %08X bytes %u name %s\n", i, unsigned(out[i].address),
                    unsigned(out[i].bytes), out[i].name ? out[i].name : "(null)");
        return false;
      }
    }
    return true;
  };
  ss::FreeRunningRange out[10];
  CHECK(ss::FreeRunning(nullptr, 0) == 8, "FreeRunning(nullptr, 0) returned %zu, want 8", ss::FreeRunning(nullptr, 0));
  fill(out, 10);
  size_t n = ss::FreeRunning(out, 10);
  CHECK(n == 8 && same(out, 10, 8), "FreeRunning(out, 10) returned %zu, want 8, the order kept", n);
  fill(out, 10);
  n = ss::FreeRunning(out, 3);
  CHECK(n == 8 && same(out, 10, 3), "FreeRunning(out, 3) returned %zu, want 8, three written", n);
  // The ninth and a tenth are refused: nothing stored, the count stays 8, the eight unchanged.
  CHECK(!ss::detail::AddFreeRunning(address[8], bytes[8], kNames[8]), "the ninth range was accepted");
  CHECK(!ss::detail::AddFreeRunning(address[9], bytes[9], kNames[9]), "a tenth range was accepted");
  fill(out, 10);
  n = ss::FreeRunning(out, 10);
  CHECK(n == 8 && same(out, 10, 8), "after the ninth and tenth: FreeRunning(out, 10) returned %zu, want 8", n);
  CHECK(ss::Map() == nullptr, "the register enabled the log");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// The driver.

struct ModeRun {
  const char* mode;
  std::vector<std::string> groups;
};

static const ModeRun kRuns[] = {
    {"never", {"n"}},
    {"hammer", {"a1", "a2", "a3"}},
    {"carry", {"r1", "r2", "r3", "r4", "r5", "r6"}},
    {"carry2", {"r7", "r8", "r9", "r10"}},
    {"early", {"n2"}},
    {"nomem", {"nm1", "nm2", "pr", "iv"}},
    {"boundary", {"b"}},
    {"load", {"c"}},
    {"overflow", {"d"}},
    {"hops", {"d2", "e"}},
    {"unwatch", {"f"}},
    {"alias", {"g"}},
    {"stop", {"h"}},
    {"seams", {"i", "k", "l", "k3p"}},
    {"limits", {"j"}},
    {"sweep", {"w"}},
    {"edges", {"z"}},
    {"regs", {"eregs"}},
    {"masknever", {"mn"}},
    {"masks", {"ma", "mb", "mc", "md", "me"}},
    {"maskkey", {"mk", "mo"}},
    {"stamps", {"s0", "sa", "sb", "sc", "sd", "se", "sf", "sg", "sh", "si"}},
    {"judge", {"jk", "jm"}},
    {"drop", {"jd"}},
    {"freerun", {"jf"}},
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
    int child_checks = -1, child_failures = -1, child_ymm = -1, child_fail_lines = 0;
    char child_groups[256] = {};
    while (std::fgets(line, sizeof(line), pipe)) {
      std::fputs(line, stdout);
      child_fail_lines += std::strncmp(line, "FAIL [", 6) == 0;
      std::sscanf(line, "RESULT checks=%d failures=%d ymm=%d groups=%255s", &child_checks, &child_failures,
                  &child_ymm, child_groups);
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
    if (std::string(run.mode) == "regs" && child_ymm != 1) {
      std::printf("FAIL [driver] group eregs's YMM half did not run on this machine\n");
      failures++;
    }
  }
  std::printf("savestate_log: %d checks, %d failures\n", checks, failures);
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
  if (mode == "never") {
    RunNever();
  } else if (mode == "hammer") {
    RunHammer();
  } else if (mode == "boundary") {
    RunBoundary();
  } else if (mode == "load") {
    RunLoad();
  } else if (mode == "overflow") {
    RunOverflow();
  } else if (mode == "hops") {
    RunHops();
  } else if (mode == "unwatch") {
    RunUnwatch();
  } else if (mode == "alias") {
    RunAlias();
  } else if (mode == "stop") {
    RunStop();
  } else if (mode == "seams") {
    RunSeams();
  } else if (mode == "limits") {
    RunLimits();
  } else if (mode == "sweep") {
    RunSweep();
  } else if (mode == "edges") {
    RunEdges();
  } else if (mode == "regs") {
    RunRegs();
  } else if (mode == "carry") {
    RunCarry();
  } else if (mode == "carry2") {
    RunCarry2();
  } else if (mode == "early") {
    RunEarly();
  } else if (mode == "nomem") {
    RunNoMem();
  } else if (mode == "masknever") {
    RunMaskNever();
  } else if (mode == "masks") {
    RunMasks();
  } else if (mode == "maskkey") {
    RunMaskKey();
  } else if (mode == "stamps") {
    RunStamps();
  } else if (mode == "judge") {
    RunJudgeKeys();
    RunJudgeMasks();
  } else if (mode == "drop") {
    RunJudgeDrop();
  } else if (mode == "freerun") {
    RunJudgeFreeRunning();
  } else {
    std::printf("unknown mode %s\n", mode.c_str());
    return 2;
  }
  std::printf("RESULT checks=%d failures=%d ymm=%d groups=%s\n", g_checks, g_failures, g_ymm_ran ? 1 : 0,
              g_groups_done.empty() ? "-" : g_groups_done.c_str());
  return g_failures == 0 ? 0 : 1;
}
