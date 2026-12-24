// Host test for rex::savestate T5: the switch, the store map, the miss (design 6.1, 6.2).
//
// Run through run_savestate_map_test.bat. With no argument the exe is the driver: it starts itself once for each
// state a check needs, so every check sees the state production code made (there is no test-only reset):
//   never    - Enable is never called: the production initial values, and the off path (group c)
//   refused  - Enable refuses an unaligned base, then a base whose megabyte below the test took first, then succeeds
//              once that megabyte is freed (group b)
//   placed   - Enable succeeds on a guest space laid out as Memory::MapViews lays it out (groups a, d, d2, e, f, g, h)
// The driver prints every child line, then "savestate_map: N checks, F failures", and exits non-zero when F is
// not 0, when a child crashed, or when a check group did not run.
//
// Group e (the miss keeps every register) is carried from tarball/doa4-recomp (GPL-3.0),
// runtime/tests/runtime_tests.cpp, test_store_miss_preserves_registers.

#define _CRT_SECURE_NO_WARNINGS  // sscanf in the driver

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>
#include <rex/savestate.h>

#include <intrin.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "savestate_regs_test.h"
#include "savestate_test_space.h"

static int CountNonZero(const uint8_t* map) {
  int n = 0;
  for (size_t i = 0; i < kMapSize; i++) {
    n += map[i] != 0;
  }
  return n;
}

static std::set<uint32_t> SetIndexes(const uint8_t* map) {
  std::set<uint32_t> out;
  for (size_t i = 0; i < kMapSize; i++) {
    if (map[i]) {
      out.insert(uint32_t(i));
    }
  }
  return out;
}

static std::string Format(const std::set<uint32_t>& s) {
  std::string out = "{";
  char buf[16];
  for (uint32_t v : s) {
    std::snprintf(buf, sizeof(buf), "%s%05X", out.size() > 1 ? " " : "", v);
    out += buf;
  }
  return out + "}";
}

static uint8_t MapByte(uint32_t index) {
  const uint8_t* map = ss::Map();
  return map ? map[index] : 0xEE;  // 0xEE: no map (reads as "not cleared" and "not zero")
}

// ---------------------------------------------------------------------------------------------------------------
// never: Enable is never called.

static void RunNever() {
  BeginGroup("c");
  // The production initial values, read before anything else runs (no reset seam exists).
  CHECK(!ss::Enabled(), "Enabled() is true before Enable");
  CHECK(ss::g_on == 0, "g_on is %u before Enable", unsigned(ss::g_on));
  CHECK(ss::Map() == nullptr, "Map() is %p before Enable", static_cast<void*>(ss::Map()));
  CHECK(ss::MissCalls() == 0, "MissCalls() is %" PRIu64 " before any miss", ss::MissCalls());
  // The off path: arming and a miss do nothing but the count, and touch no map.
  ss::SetPageArmed(0xA1358, true);
  rex_savestate_miss(0xA1358010u, 4);
  CHECK(ss::MissCalls() == 1, "MissCalls() is %" PRIu64 " after one miss with the switch off, want 1",
        ss::MissCalls());
  CHECK(ss::Map() == nullptr && !ss::Enabled() && ss::g_on == 0, "the off path changed the switch or placed a map");
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// refused: the megabyte below the base is taken before Enable.

static void RunRefused() {
  BeginGroup("b");
  // A setup with no base is refused and leaves the switch off.
  CHECK(!ss::Enable(ss::Setup{nullptr, nullptr, rm::kFileMappingHandleInvalid}), "Enable with no base returned true");
  CHECK(!ss::Enabled() && ss::Map() == nullptr && ss::g_on == 0, "Enable with no base left state behind");

  // The space is made first, so the unaligned-base call below passes a real mapping (T7 fix 1, review F5): with the
  // invalid handle the save view's step would refuse even if the alignment refusal were gone.
  Space space;
  if (!MakeSpace(space, "refused")) {
    CHECK(false, "the test space could not be made");
    EndGroup();
    return;
  }

  // A base 4 KB aligned but not 64 KB aligned (G1-I, P3; review F4). A reservation's base is rounded down to the
  // allocation granularity, so the megabyte below such a base is reserved somewhere else: Enable must release that
  // reservation and refuse. Expected: false, Enabled() false, Map() null, g_on 0, and the range it touched free.
  // The successful Enable that follows (P3) is the one at the end of this group, on the aligned guest base.
  {
    constexpr size_t kArea = 4 * kMapSize;
    void* area = rm::AllocFixed(nullptr, kArea, rm::AllocationType::kReserve, rm::PageAccess::kNoAccess);
    CHECK(area && rm::DeallocFixed(area, 0, rm::DeallocationType::kRelease),
          "precondition: the test could not find a free 4 MB area");
    uint8_t* aligned = static_cast<uint8_t*>(area) + 2 * kMapSize;
    uint8_t* unaligned = aligned + 0x1000;
    const uintptr_t granularity = rm::GetAllocationGranularity();
    CHECK(area && uintptr_t(aligned) % granularity == 0 && uintptr_t(unaligned) % granularity != 0,
          "precondition: %p is not granularity-aligned, or %p is", static_cast<void*>(aligned),
          static_cast<void*>(unaligned));
    const bool unaligned_on =
        area && ss::Enable(ss::Setup{unaligned, space.physical_membase, space.mapping});
    CHECK(!unaligned_on, "Enable on the unaligned base %p returned true", static_cast<void*>(unaligned));
    CHECK(!ss::Enabled(), "Enabled() is true after Enable refused the unaligned base");
    CHECK(ss::Map() == nullptr, "Map() is %p after Enable refused the unaligned base", static_cast<void*>(ss::Map()));
    CHECK(ss::g_on == 0, "g_on is %u after Enable refused the unaligned base", unsigned(ss::g_on));
    // The range the refused call reserved runs from the rounded-down base (aligned - 1 MB) to the page holding
    // unaligned's last byte below it; it is free when the test can reserve all of it, 64 KB past aligned, itself.
    uint8_t* probe_base = aligned - kMapSize;
    const size_t probe_length = kMapSize + granularity;
    void* probe = area ? rm::AllocFixed(probe_base, probe_length, rm::AllocationType::kReserve,
                                        rm::PageAccess::kNoAccess)
                       : nullptr;
    CHECK(probe == probe_base, "the range %p..%p is not free after Enable refused the unaligned base (got %p)",
          static_cast<void*>(probe_base), static_cast<void*>(probe_base + probe_length), probe);
    if (probe) {
      rm::DeallocFixed(probe, 0, rm::DeallocationType::kRelease);
    }
  }

  uint8_t* below = space.virtual_membase - kMapSize;
  void* taken = rm::AllocFixed(below, kMapSize, rm::AllocationType::kReserveCommit, rm::PageAccess::kReadWrite);
  CHECK(taken == below, "precondition: the test could not take the megabyte below the base itself");
  if (taken) {
    static_cast<volatile uint8_t*>(taken)[0] = 0x77;
  }

  CHECK(!ss::Enable(SetupOf(space)), "Enable returned true with the megabyte below the base taken");
  CHECK(!ss::Enabled(), "Enabled() is true after a refused Enable");
  CHECK(ss::Map() == nullptr, "Map() is %p after a refused Enable", static_cast<void*>(ss::Map()));
  CHECK(ss::g_on == 0, "g_on is %u after a refused Enable", unsigned(ss::g_on));
  CHECK(taken && static_cast<volatile uint8_t*>(taken)[0] == 0x77, "a refused Enable changed the taken megabyte");

  // P3: a failed call may be repeated; once the megabyte is free it succeeds and places the map there.
  CHECK(rm::DeallocFixed(below, 0, rm::DeallocationType::kRelease), "precondition: the test could not free it");
  CHECK(ss::Enable(SetupOf(space)), "Enable returned false after the megabyte was freed");
  CHECK(ss::Enabled() && ss::g_on != 0, "the switch is off after a successful Enable");
  CHECK(ss::Map() == below, "Map() is %p after the repeated Enable, want %p", static_cast<void*>(ss::Map()),
        static_cast<void*>(below));
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// placed: Enable succeeds.

static void GroupA(const Space& space) {
  BeginGroup("a");
  const ss::Setup setup = SetupOf(space);
  CHECK(ss::Enable(setup), "Enable returned false on a free megabyte");
  CHECK(ss::Enabled(), "Enabled() is false after Enable");
  CHECK(ss::g_on != 0, "g_on is 0 after Enable");
  uint8_t* map = ss::Map();
  CHECK(map == space.virtual_membase - kMapSize, "Map() is %p, want virtual_membase - 1 MB = %p",
        static_cast<void*>(map), static_cast<void*>(space.virtual_membase - kMapSize));
  CHECK(map && map + (0xFFFFF000u >> 12) == space.virtual_membase - 1,
        "Map() + (0xFFFFF000 >> 12) is not the byte just below virtual_membase");
  const int nonzero = map ? CountNonZero(map) : -1;
  CHECK(nonzero == 0, "%d map bytes are not 0 after Enable", nonzero);
  bool rw = map != nullptr;
  if (map) {
    volatile uint8_t* v = map;
    const uint32_t probes[] = {0x00000, 0x80000, 0xFFFFF};
    for (uint32_t i : probes) {
      v[i] = uint8_t(0xA5 ^ i);
      rw = rw && v[i] == uint8_t(0xA5 ^ i);
      v[i] = 0;
    }
  }
  CHECK(rw, "the map is not readable and writable");
  // A second Enable, on the same setup and on another base, is refused and changes nothing.
  CHECK(!ss::Enable(setup), "a second Enable on the same setup returned true");
  ss::Setup other = setup;
  other.virtual_membase = space.virtual_membase + 0x200000000ull;
  CHECK(!ss::Enable(other), "a second Enable on another base returned true");
  CHECK(ss::Map() == map && map != nullptr, "a second Enable moved the map from %p to %p", static_cast<void*>(map),
        static_cast<void*>(ss::Map()));
  CHECK(ss::Enabled(), "a second Enable turned the switch off");
  EndGroup();
}

struct KeyCase {
  const char* what;
  uint32_t address;     // the address under test
  uint32_t alias;       // its canonical alias (A0 for physical, 0x8... for xex); 0 = none, no byte test
  uint32_t want_key;    // derived in the comment beside each row
};

static void GroupD(const Space& space) {
  BeginGroup("d");
  // Physical offsets: none a multiple of 64 KiB, each at least 0x1000 from the others, so a key from a formula
  // that forgets the E fold (+0x1000), folds the wrong way (-0x1000), or leaves a view unfolded differs.
  const KeyCase cases[] = {
      // A0 itself: physical 0x00ABC123 -> key 0xA0ABC (the raw physical view is the byte test's other side).
      {"A0", 0xA0ABC123u, 0, 0xA0ABCu},
      // C0: physical 0x0135E456 -> A0 0xA135E456 -> key 0xA135E (unfolded: 0xC135E).
      {"C0", 0xC135E456u, 0xA135E456u, 0xA135Eu},
      // E0: 0xE1357789 is physical 0x01357789 + 0x1000 = 0x01358789 -> A0 0xA1358789 -> key 0xA1358
      //     (no fold: 0xA1357; fold reversed: 0xA1356; unfolded: 0xE1357).
      {"E0", 0xE1357789u, 0xA1358789u, 0xA1358u},
      // 0x7F: physical 0x0005A9AB -> A0 0xA005A9AB -> key 0xA005A (unfolded: 0x7F05A).
      {"7F", 0x7F05A9ABu, 0xA005A9ABu, 0xA005Au},
      // 0x9: file 0x81234CDE -> 0x8 view 0x81234CDE -> key 0x81234 (unfolded: 0x91234).
      {"9x", 0x91234CDEu, 0x81234CDEu, 0x81234u},
      // E0 next-to-last page: physical 0x1FFFE234 + 0x1000 = 0x1FFFF234 -> key 0xBFFFF (no fold: 0xBFFFE).
      {"E0 next-to-last", 0xFFFFE234u, 0xBFFFF234u, 0xBFFFFu},
  };
  int index = 0;
  for (const KeyCase& c : cases) {
    // The other side of the byte test: the alias, or the raw physical view for the A0 row.
    uint8_t* host_x = HostOf(space, c.address);
    uint8_t* host_y = c.alias ? HostOf(space, c.alias) : space.physical_membase + (c.address - 0xA0000000u);
    // Commit through the side that belongs to the file page (committing through either commits the section).
    const bool committed = CommitPage(host_y) && CommitPage(host_x);
    CHECK(committed, "precondition (%s): could not commit the page at %08X", c.what, c.address);
    if (committed) {
      volatile uint8_t* x = host_x;
      volatile uint8_t* y = host_y;
      const uint8_t v1 = uint8_t(0x31 + 2 * index), v2 = uint8_t(0xC4 - 2 * index);
      *x = v1;
      const bool forward = *y == v1;
      *y = v2;
      const bool backward = *x == v2;
      CHECK(forward && backward, "precondition (%s): %08X and its alias are not one byte (%d %d)", c.what,
            c.address, int(forward), int(backward));
    }
    const uint32_t key = ss::PageKey(c.address);
    CHECK(key == c.want_key, "PageKey(%08X) (%s) is %05X, want %05X", c.address, c.what, key, c.want_key);
    if (c.alias) {
      const uint32_t alias_key = ss::PageKey(c.alias);
      CHECK(alias_key == c.want_key, "PageKey(%08X) (alias of %s) is %05X, want %05X", c.alias, c.what, alias_key,
            c.want_key);
    }
    index++;
  }
  // E0 last page (P5's edge): on no heap, so no store reaches it; its key is page 0's (R52), inside the table. With
  // 4 KB host pages it lies one page past the physical memory, with larger ones it is physical page 0.
  CHECK(ss::PageKey(0xFFFFF234u) == 0xA0000u, "PageKey(FFFFF234) is %05X, want A0000", ss::PageKey(0xFFFFF234u));
  // Outside every alias set: the address's own page.
  CHECK(ss::PageKey(0x00010000u) == 0x00010u, "PageKey(00010000) is %05X, want 00010", ss::PageKey(0x00010000u));
  CHECK(ss::PageKey(0x40000000u) == 0x40000u, "PageKey(40000000) is %05X, want 40000", ss::PageKey(0x40000000u));
  CHECK(ss::PageKey(0x00010FFFu) == 0x00010u, "PageKey(00010FFF) is %05X, want 00010", ss::PageKey(0x00010FFFu));
  EndGroup();
}

static void GroupD2() {
  BeginGroup("d2");
  struct ArmCase {
    uint32_t key;
    std::set<uint32_t> want;
  };
  // Each set: the key's page and every guest page sharing its file page (memory_map_table.h).
  const ArmCase cases[] = {
      // physical 0x01358000: A0, C0, E0 (0xE0000000 + 0x01358000 - 0x1000); past 16 MB, so no 0x7F page.
      {0xA1358u, {0xA1358u, 0xC1358u, 0xE1357u}},
      // physical 0x0005A000: A0, C0, E0, and 0x7F (under 16 MB).
      {0xA005Au, {0x7F05Au, 0xA005Au, 0xC005Au, 0xE0059u}},
      // The 0x7F row's two edges: physical 0x00FFF000 is its last page (0x7FFFF); 0x01000000 is one past it (a
      // "relative > length" off-by-one would add 0x80000, the page after the 0x7F row).
      {0xA0FFFu, {0x7FFFFu, 0xA0FFFu, 0xC0FFFu, 0xE0FFEu}},
      {0xA1000u, {0xA1000u, 0xC1000u, 0xE0FFFu}},
      // xex: 0x8 and 0x9.
      {0x81234u, {0x81234u, 0x91234u}},
      // no aliases.
      {0x00010u, {0x00010u}},
      {0x40000u, {0x40000u}},
      // physical page 0: its E0 alias is the last E0 page (the Windows host layout, see group d's "E0 last").
      {0xA0000u, {0x7F000u, 0xA0000u, 0xC0000u, 0xFFFFFu}},
      // the last physical page: E0 0xFFFFE.
      {0xBFFFFu, {0xBFFFFu, 0xDFFFFu, 0xFFFFEu}},
  };
  const uint8_t* map = ss::Map();
  CHECK(map != nullptr, "no map");
  for (const ArmCase& c : cases) {
    ss::SetPageArmed(c.key, true);
    const std::set<uint32_t> got = map ? SetIndexes(map) : std::set<uint32_t>{};
    CHECK(got == c.want, "SetPageArmed(%05X, true) set %s, want %s", c.key, Format(got).c_str(),
          Format(c.want).c_str());
    bool all_one = map != nullptr;
    for (uint32_t i : c.want) {
      all_one = all_one && map[i] == 1;
    }
    CHECK(all_one, "SetPageArmed(%05X, true) did not write 1 to every byte of the set", c.key);
    ss::SetPageArmed(c.key, false);
    const int left = map ? CountNonZero(map) : -1;
    CHECK(left == 0, "SetPageArmed(%05X, false) left %d bytes set", c.key, left);
  }
  // Two keys armed: clearing one leaves the other's whole set.
  ss::SetPageArmed(0xA1358u, true);
  ss::SetPageArmed(0xA1359u, true);
  ss::SetPageArmed(0xA1358u, false);
  const std::set<uint32_t> got = map ? SetIndexes(map) : std::set<uint32_t>{};
  const std::set<uint32_t> want = {0xA1359u, 0xC1359u, 0xE1358u};
  CHECK(got == want, "after arming A1358 and A1359 and clearing A1358: %s, want %s", Format(got).c_str(),
        Format(want).c_str());
  ss::SetPageArmed(0xA1359u, false);
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group e: the miss keeps every register (carried from tarball/doa4-recomp, GPL-3.0, runtime_tests.cpp:2559-2650).

// The register harness (CpuHasAvx, kYmmWords, kWords, CallMissYmm, CallMissXmm) is in savestate_regs_test.h,
// shared with the page log test (T6).

static bool g_ymm_ran = false;

static void GroupE() {
  BeginGroup("e");
  const bool avx = CpuHasAvx();
  static const char* const kGprs[] = {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10"};
  // Every word its own non-zero pattern, so a swap of two registers or a lost upper half both show.
  alignas(32) uint64_t in[kWords];
  for (size_t i = 0; i < kWords; i++) {
    in[i] = (0x0123456789ABCDEFull * uint64_t(i + 1)) ^ (uint64_t(i) << 56);
  }
  bool patterns_ok = true;
  for (size_t i = 0; i < kWords; i++) {
    patterns_ok = patterns_ok && in[i] != 0;
    for (size_t k = 0; k < i; k++) {
      patterns_ok = patterns_ok && in[i] != in[k];
    }
  }
  CHECK(patterns_ok, "precondition: the register patterns are not all distinct and non-zero");
  const uint32_t address = 0xA1358010u;  // key 0xA1358
  for (int armed = 0; armed < 2; armed++) {
    // A miss on a page armed by SetPageArmed, and one on a quiet page.
    ss::SetPageArmed(0xA1358u, armed != 0);
    const uint8_t before = MapByte(0xA1358u);
    in[kYmmWords + 1] = address;  // rcx, rdx: the arguments
    in[kYmmWords + 2] = 4;
    alignas(32) uint64_t out[kWords] = {};
    const uint64_t calls_before = ss::MissCalls();
    if (avx) {
      CallMissYmm(in, out);
    } else {
      CallMissXmm(in, out);
    }
    const uint64_t calls_after = ss::MissCalls();
    // Evidence the miss's body ran: it counted and cleared the armed byte.
    CHECK(calls_after == calls_before + 1, "%s miss: MissCalls() rose by %" PRIu64 ", want 1",
          armed ? "an armed page's" : "a quiet page's", calls_after - calls_before);
    CHECK(!armed || (before == 1 && MapByte(0xA1358u) == 0),
          "an armed page's miss: map byte A1358 %u before, %u after (want 1, 0)", unsigned(before),
          unsigned(MapByte(0xA1358u)));
    for (size_t i = 0; i < kWords; i++) {
      if (i < kYmmWords) {
        if (!avx && (i % 4) >= 2) {
          continue;  // no upper halves without AVX
        }
        CHECK(out[i] == in[i], "%s miss: ymm%zu's word %zu %016" PRIX64 ", was %016" PRIX64,
              armed ? "an armed page's" : "a quiet page's", i / 4, i % 4, out[i], in[i]);
      } else {
        CHECK(out[i] == in[i], "%s miss: %s %016" PRIX64 ", was %016" PRIX64,
              armed ? "an armed page's" : "a quiet page's", kGprs[i - kYmmWords], out[i], in[i]);
      }
    }
  }
  g_ymm_ran = avx;
  std::printf("e: YMM half ran: %s\n", avx ? "yes" : "no (the CPU reports no AVX)");
  ss::SetPageArmed(0xA1358u, false);
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------

static void GroupF() {
  BeginGroup("f");
  // An unaligned store across two pages: both pages cleared, one call counted.
  ss::SetPageArmed(0xA2468u, true);
  ss::SetPageArmed(0xA2469u, true);
  CHECK(MapByte(0xA2468u) == 1 && MapByte(0xA2469u) == 1, "precondition: pages A2468 and A2469 not armed");
  uint64_t c0 = ss::MissCalls();
  rex_savestate_miss(0xA2468FFEu, 4);
  CHECK(MapByte(0xA2468u) == 0, "a 4-byte miss at A2468FFE left its first page armed (%u)",
        unsigned(MapByte(0xA2468u)));
  CHECK(MapByte(0xA2469u) == 0, "a 4-byte miss at A2468FFE left its last page armed (%u)",
        unsigned(MapByte(0xA2469u)));
  CHECK(ss::MissCalls() - c0 == 1, "MissCalls() rose by %" PRIu64 " for one miss, want 1", ss::MissCalls() - c0);
  // At a page's start: that page only.
  ss::SetPageArmed(0xA246Au, true);
  ss::SetPageArmed(0xA246Bu, true);
  rex_savestate_miss(0xA246A000u, 4);
  CHECK(MapByte(0xA246Au) == 0, "a 4-byte miss at A246A000 left its page armed");
  CHECK(MapByte(0xA246Bu) == 1, "a 4-byte miss at A246A000 cleared the next page (%u)", unsigned(MapByte(0xA246Bu)));
  // Ending on a page's last byte: that page only (the last byte is address + length - 1).
  ss::SetPageArmed(0xA246Cu, true);
  ss::SetPageArmed(0xA246Du, true);
  rex_savestate_miss(0xA246CFFCu, 4);
  CHECK(MapByte(0xA246Cu) == 0, "a 4-byte miss at A246CFFC left its page armed");
  CHECK(MapByte(0xA246Du) == 1, "a 4-byte miss at A246CFFC cleared the next page (%u)", unsigned(MapByte(0xA246Du)));
  ss::SetPageArmed(0xA246Bu, false);
  ss::SetPageArmed(0xA246Du, false);
  const uint8_t* map = ss::Map();
  CHECK(map && CountNonZero(map) == 0, "bytes left set at the end of group f");
  EndGroup();
}

static void GroupG() {
  BeginGroup("g");
  struct AliasMiss {
    const char* what;
    uint32_t key;
    uint32_t address;
    uint32_t length;
    std::set<uint32_t> pages;  // every byte the miss must clear
  };
  const AliasMiss cases[] = {
      {"C0", 0xA1358u, 0xC1358010u, 4, {0xA1358u, 0xC1358u, 0xE1357u}},
      {"E0", 0xA1358u, 0xE1357FF0u, 4, {0xA1358u, 0xC1358u, 0xE1357u}},
      {"7F", 0xA005Au, 0x7F05A000u, 1, {0x7F05Au, 0xA005Au, 0xC005Au, 0xE0059u}},
      {"9x", 0x81234u, 0x91234100u, 2, {0x81234u, 0x91234u}},
  };
  const uint8_t* map = ss::Map();
  CHECK(map != nullptr, "no map");
  for (const AliasMiss& c : cases) {
    ss::SetPageArmed(c.key, true);
    bool armed = map != nullptr;
    for (uint32_t p : c.pages) {
      armed = armed && map[p] == 1;
    }
    CHECK(armed, "precondition (%s): key %05X's set not armed", c.what, c.key);
    rex_savestate_miss(c.address, c.length);
    const std::set<uint32_t> left = map ? SetIndexes(map) : std::set<uint32_t>{0xFFFFFFFFu};
    CHECK(left.empty(), "a miss at %08X (%s) left %s armed", c.address, c.what, Format(left).c_str());
    ss::SetPageArmed(c.key, false);
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Group h: PageKey and SetPageArmed over every page against an oracle (review F5). The oracle is written from the
// requirement (plan G1-F "Aliases", brief ruling P5, ruling R52 for the last E0 page) as a table of guest ranges
// and the rule for each; it calls nothing of the code under test and does not read the view table.

enum class KeyRule {
  kOwn,       // the page keys to itself
  kXex,       // a 0x9... page keys to its 0x8... page
  kPhysical,  // a page of physical memory keys to its A0 page
};

struct OracleRow {
  uint32_t first;
  uint32_t last;  // inclusive
  KeyRule rule;
  uint32_t physical_of_first;  // kPhysical: the physical address of the row's first byte
};

constexpr OracleRow kOracle[] = {
    {0x00000000u, 0x7EFFFFFFu, KeyRule::kOwn, 0},
    {0x7F000000u, 0x7FFFFFFFu, KeyRule::kPhysical, 0},  // the first 16 MiB of physical memory
    {0x80000000u, 0x8FFFFFFFu, KeyRule::kOwn, 0},
    {0x90000000u, 0x9FFFFFFFu, KeyRule::kXex, 0},
    {0xA0000000u, 0xBFFFFFFFu, KeyRule::kPhysical, 0},
    {0xC0000000u, 0xDFFFFFFFu, KeyRule::kPhysical, 0},
    {0xE0000000u, 0xFFFFFFFFu, KeyRule::kPhysical, 0x1000},  // P5: 0xE0000000 + x is physical x + 0x1000
};

static uint32_t OracleKey(uint32_t address) {
  for (const OracleRow& row : kOracle) {
    if (address < row.first || address > row.last) {
      continue;
    }
    switch (row.rule) {
      case KeyRule::kOwn:
        return address >> 12;
      case KeyRule::kXex:
        return (address - 0x10000000u) >> 12;
      case KeyRule::kPhysical: {
        uint64_t physical = uint64_t(address - row.first) + row.physical_of_first;
        if (physical >= 0x20000000u) {
          physical -= 0x20000000u;  // R52: the last E0 page (0xFFFFF) is physical page 0's, key 0xA0000
        }
        return uint32_t((0xA0000000ull + physical) >> 12);
      }
    }
  }
  return 0xFFFFFFFFu;  // not reached: the rows cover every 32-bit address
}

static std::string FormatCapped(const std::set<uint32_t>& s) {
  std::set<uint32_t> head;
  for (uint32_t v : s) {
    if (head.size() == 8) {
      break;
    }
    head.insert(v);
  }
  return Format(head) + (s.size() > 8 ? " (+" + std::to_string(s.size() - 8) + " more)" : "");
}

// The set indexes of the map in order, at most `cap` of them stored, and how many there are; 8 bytes at a time.
static size_t ScanSet(const uint8_t* map, uint32_t* out, size_t cap) {
  size_t n = 0;
  for (size_t w = 0; w < kMapSize; w += 8) {
    uint64_t v;
    std::memcpy(&v, map + w, 8);
    if (v == 0) {
      continue;
    }
    for (size_t i = w; i < w + 8; i++) {
      if (map[i]) {
        if (n < cap) {
          out[n] = uint32_t(i);
        }
        n++;
      }
    }
  }
  return n;
}

static void GroupH() {
  BeginGroup("h");
  int mismatches = 0;
#define H_MISMATCH(...)                  \
  do {                                   \
    if (++mismatches <= 16) {            \
      std::printf("h mismatch: ");       \
      std::printf(__VA_ARGS__);          \
      std::printf("\n");                 \
    }                                    \
  } while (0)

  // The oracle's key of every page (by its first byte), and the alias set of a key: every page with that key.
  std::vector<uint32_t> oracle(kMapSize);
  for (uint32_t page = 0; page < kMapSize; page++) {
    oracle[page] = OracleKey(page << 12);
  }
  auto alias_set = [&](uint32_t key) {
    std::set<uint32_t> out;
    for (uint32_t page = 0; page < kMapSize; page++) {
      if (oracle[page] == key) {
        out.insert(page);
      }
    }
    return out;
  };
  // The oracle is not vacuous: two of its sets, written out by hand from the rules above.
  CHECK(alias_set(0xA0000u) == (std::set<uint32_t>{0x7F000u, 0xA0000u, 0xC0000u, 0xFFFFFu}) &&
            alias_set(0x81234u) == (std::set<uint32_t>{0x81234u, 0x91234u}),
        "precondition: the oracle's sets of A0000 and 81234 are %s and %s", FormatCapped(alias_set(0xA0000u)).c_str(),
        FormatCapped(alias_set(0x81234u)).c_str());
  // The 16 MiB edge of physical memory, by hand from the view rows (G1-I, G1-F "Aliases"): the 0x7F row shows
  // physical 0 to 0x00FFFFFF, so physical page 0x00FFF000 is its last page: 0x7FFFF, A0 0xA0FFF, C0 0xC0FFF, and E0
  // 0xE0000000 + 0x00FFF000 - 0x1000 = page 0xE0FFE. Physical 0x01000000 is past the 0x7F row: A0 0xA1000, C0
  // 0xC1000, E0 0xE0000000 + 0x01000000 - 0x1000 = page 0xE0FFF, and no 0x7F page.
  const std::set<uint32_t> edge_last_7f = {0x7FFFFu, 0xA0FFFu, 0xC0FFFu, 0xE0FFEu};
  const std::set<uint32_t> edge_past_7f = {0xA1000u, 0xC1000u, 0xE0FFFu};
  CHECK(alias_set(0xA0FFFu) == edge_last_7f && alias_set(0xA1000u) == edge_past_7f,
        "precondition: the oracle's sets of A0FFF and A1000 are %s and %s, want %s and %s",
        FormatCapped(alias_set(0xA0FFFu)).c_str(), FormatCapped(alias_set(0xA1000u)).c_str(),
        FormatCapped(edge_last_7f).c_str(), FormatCapped(edge_past_7f).c_str());

  // (1) Every page's first and last byte.
  int first_bad = 0, last_bad = 0;
  for (uint32_t page = 0; page < kMapSize; page++) {
    const uint32_t first = page << 12, last = first | 0xFFFu;
    const uint32_t got_first = ss::PageKey(first), got_last = ss::PageKey(last);
    if (got_first != oracle[page]) {
      first_bad++;
      H_MISMATCH("page %05X: PageKey(%08X) got %05X want %05X", page, first, got_first, oracle[page]);
    }
    if (got_last != OracleKey(last)) {
      last_bad++;
      H_MISMATCH("page %05X: PageKey(%08X) got %05X want %05X", page, last, got_last, OracleKey(last));
    }
  }
  CHECK(first_bad == 0, "PageKey of a page's first byte differs from the oracle on %d pages", first_bad);
  CHECK(last_bad == 0, "PageKey of a page's last byte differs from the oracle on %d pages", last_bad);

  // (2) Arming each row edge's key sets exactly the oracle's alias set (whole-map scan); clearing clears it. Each
  // view row's first page, last page and the page after its last, and the 16 MiB edge of the 0x7F row as A0 and E0
  // show it; E0's first page (0xE0000) has key 0xA0001.
  const uint32_t edge_pages[] = {
      0x00000u, 0x3FFFFu, 0x40000u, 0x7EFFFu, 0x7F000u, 0x7FFFFu, 0x80000u, 0x8FFFFu, 0x90000u, 0x9FFFFu,
      0xA0000u, 0xBFFFFu, 0xC0000u, 0xDFFFFu, 0xE0000u, 0xFFFFFu, 0xA0FFFu, 0xA1000u, 0xE0FFEu, 0xE0FFFu,
  };
  const uint8_t* map = ss::Map();
  CHECK(map != nullptr, "no map");
  std::set<uint32_t> edge_keys;
  for (uint32_t page : edge_pages) {
    edge_keys.insert(oracle[page]);
  }
  CHECK(edge_keys.count(0xA0001u) == 1, "precondition: E0's first page does not key to A0001 in the oracle");
  int arm_bad = 0, clear_bad = 0;
  for (uint32_t key : edge_keys) {
    const std::set<uint32_t> want = alias_set(key);
    ss::SetPageArmed(key, true);
    const std::set<uint32_t> got = map ? SetIndexes(map) : std::set<uint32_t>{};
    if (got != want) {
      arm_bad++;
      H_MISMATCH("SetPageArmed(%05X, true) set %s, want %s", key, FormatCapped(got).c_str(),
                 FormatCapped(want).c_str());
    }
    ss::SetPageArmed(key, false);
    const int left = map ? CountNonZero(map) : -1;
    if (left != 0) {
      clear_bad++;
      H_MISMATCH("SetPageArmed(%05X, false) left %d bytes set", key, left);
    }
  }
  CHECK(arm_bad == 0, "%d of %zu edge keys armed a set other than the oracle's", arm_bad, edge_keys.size());
  CHECK(clear_bad == 0, "%d of %zu edge keys were not cleared", clear_bad, edge_keys.size());

  // (3) Non-canonical keys arm the canonical set of their page.
  const uint32_t non_canonical[] = {0xC0001u, 0xE0000u, 0x7F001u, 0x90000u, 0xFFFFFu, 0x9FFFFu};
  int nc_arm_bad = 0, nc_clear_bad = 0;
  for (uint32_t key : non_canonical) {
    const std::set<uint32_t> want = alias_set(oracle[key]);
    ss::SetPageArmed(key, true);
    const std::set<uint32_t> got = map ? SetIndexes(map) : std::set<uint32_t>{};
    if (got != want) {
      nc_arm_bad++;
      H_MISMATCH("SetPageArmed(%05X, true) (canonical %05X) set %s, want %s", key, oracle[key],
                 FormatCapped(got).c_str(), FormatCapped(want).c_str());
    }
    ss::SetPageArmed(key, false);
    const int left = map ? CountNonZero(map) : -1;
    if (left != 0) {
      nc_clear_bad++;
      H_MISMATCH("SetPageArmed(%05X, false) left %d bytes set", key, left);
    }
  }
  CHECK(nc_arm_bad == 0, "%d of 6 non-canonical keys armed a set other than their page's canonical set",
        nc_arm_bad);
  CHECK(nc_clear_bad == 0, "%d of 6 non-canonical keys were not cleared", nc_clear_bad);

  // (4) A strided sweep (review of fix 1, finding 1): for every page p = 0, s, 2s, ... with a prime stride s, the
  // oracle's key of p is armed: the whole-map scan must equal the oracle's set of that key; cleared: the map must be
  // all zero again. A prime stride so that a hole of a power-of-two size cannot fall between samples.
  constexpr uint32_t kStride = 7;
  std::vector<uint64_t> by_key(kMapSize);  // (oracle key << 20) | page, sorted: the oracle's sets by key
  for (uint32_t page = 0; page < kMapSize; page++) {
    by_key[page] = (uint64_t(oracle[page]) << 20) | page;
  }
  std::sort(by_key.begin(), by_key.end());
  uint8_t* const sweep_map = ss::Map();
  const auto sweep_start = std::chrono::steady_clock::now();
  uint32_t sweep_keys = 0;
  int sweep_arm_bad = 0, sweep_clear_bad = 0, sweep_mismatches_before = mismatches;
  for (uint32_t p = 0; sweep_map && p < kMapSize; p += kStride) {
    const uint32_t key = oracle[p];
    const auto lo = std::lower_bound(by_key.begin(), by_key.end(), uint64_t(key) << 20);
    const auto hi = std::lower_bound(by_key.begin(), by_key.end(), uint64_t(key + 1) << 20);
    sweep_keys++;
    ss::SetPageArmed(key, true);
    uint32_t got[17];
    const size_t n = ScanSet(sweep_map, got, 17);
    bool same = n == size_t(hi - lo);
    for (size_t i = 0; same && i < n; i++) {
      same = got[i] == uint32_t(lo[i] & 0xFFFFFu);
    }
    if (!same) {
      sweep_arm_bad++;
      std::set<uint32_t> got_set(got, got + std::min<size_t>(n, 17)), want_set;
      for (auto it = lo; it != hi; ++it) {
        want_set.insert(uint32_t(*it & 0xFFFFFu));
      }
      H_MISMATCH("sweep page %05X: SetPageArmed(%05X, true) set %zu bytes %s, want %s", p, key, n,
                 FormatCapped(got_set).c_str(), FormatCapped(want_set).c_str());
    }
    ss::SetPageArmed(key, false);
    const size_t left = ScanSet(sweep_map, got, 0);
    if (left != 0) {
      sweep_clear_bad++;
      H_MISMATCH("sweep page %05X: SetPageArmed(%05X, false) left %zu bytes set", p, key, left);
      std::memset(sweep_map, 0, kMapSize);  // the test's own reset, so the next key is judged alone
    }
  }
  const double sweep_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - sweep_start).count();
  const uint32_t sweep_want_keys = (uint32_t(kMapSize) + kStride - 1) / kStride;
  CHECK(sweep_keys == sweep_want_keys && sweep_arm_bad == 0,
        "sweep: %d of %u keys armed a set other than the oracle's (want %u keys swept)", sweep_arm_bad, sweep_keys,
        sweep_want_keys);
  CHECK(sweep_keys == sweep_want_keys && sweep_clear_bad == 0, "sweep: %d of %u keys were not cleared",
        sweep_clear_bad, sweep_keys);
  std::printf("h(4): stride %u, %u keys armed and cleared, %d mismatches, %.2f s\n", kStride, sweep_keys,
              mismatches - sweep_mismatches_before, sweep_seconds);
#undef H_MISMATCH
  std::printf("h: %zu pages keyed at first and last byte, %zu edge keys and 6 non-canonical keys armed, %d mismatches"
              "%s\n",
              size_t(kMapSize), edge_keys.size(), mismatches, mismatches > 16 ? " (first 16 printed)" : "");
  EndGroup();
}

static void RunPlaced() {
  Space space;
  if (!MakeSpace(space, "placed")) {
    BeginGroup("a");
    CHECK(false, "the test space could not be made");
    EndGroup();
    return;
  }
  GroupA(space);
  GroupD(space);
  GroupD2();
  GroupE();
  GroupF();
  GroupG();
  GroupH();
}

// ---------------------------------------------------------------------------------------------------------------
// The driver.

struct ModeRun {
  const char* mode;
  std::vector<std::string> groups;
};

static int RunDriver(const char* self) {
  const ModeRun runs[] = {
      {"never", {"c"}},
      {"refused", {"b"}},
      {"placed", {"a", "d", "d2", "e", "f", "g", "h"}},
  };
  int checks = 0, failures = 0;
  for (const ModeRun& run : runs) {
    // cmd /c strips one pair of outer quotes, hence the extra pair.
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
      // A crashed child's FAIL lines still count, so F always equals the number of FAIL lines printed.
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
    if (std::string(run.mode) == "placed" && child_ymm != 1) {
      std::printf("FAIL [driver] group e's YMM half did not run on this machine\n");
      failures++;
    }
  }
  std::printf("savestate_map: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    return RunDriver(argv[0]);
  }
  const std::string mode = argv[1];
  if (mode == "never") {
    RunNever();
  } else if (mode == "refused") {
    RunRefused();
  } else if (mode == "placed") {
    RunPlaced();
  } else {
    std::printf("unknown mode %s\n", mode.c_str());
    return 2;
  }
  std::printf("RESULT checks=%d failures=%d ymm=%d groups=%s\n", g_checks, g_failures, g_ymm_ran ? 1 : 0,
              g_groups_done.empty() ? "-" : g_groups_done.c_str());
  return g_failures == 0 ? 0 : 1;
}
