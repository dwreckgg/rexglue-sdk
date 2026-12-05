// Host test for rex::savestate T7: the save view and its write probe (design 6.9).
//
// Run through run_savestate_view_test.bat. With no argument the exe is the driver: it starts itself once for each
// state a check needs, so every check sees the state production code made (there is no test-only reset):
//   never    - Enable is never called (group n)
//   refused  - Enable is refused because the view cannot be placed, then because the megabyte is taken, then
//              succeeds (group r)
//   placed   - Enable succeeds on a guest space laid out as Memory::MapViews lays it out (groups a, b, b2, c, d, e, f)
// The driver prints every child line, then "savestate_view: N checks, F failures", and exits non-zero when F is
// not 0, when a child crashed, or when a check group did not run.
//
// The property under test (design 6.9): a second view of one mapping reads and writes the same bytes, has its own
// protection and sees every page the first view has committed; save and load never change page protection.

#define _CRT_SECURE_NO_WARNINGS  // sscanf in the driver
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>  // VirtualQuery: a page's commit state and its allocation (preconditions of d, f)
#endif

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>
#include <rex/savestate.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "savestate_test_space.h"

#include "../../src/base/savestate/savestate_place.h"  // detail::SaveViewLength, for the report

// ---------------------------------------------------------------------------------------------------------------
// Helpers. Every read and write goes through a volatile byte pointer, one byte at a time, so the compiler cannot
// fold a write through one view into a read through another.

static uint64_t Pattern(uint32_t address, uint32_t salt) {
  // Differs by address and by salt, no byte repeated in a way a page-start or wrong-page pointer could match.
  uint64_t x = (uint64_t(address) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(salt + 1) * 0xC2B2AE3D27D4EB4Full);
  return x ^ (x >> 29);
}

static void Put(uint8_t* p, uint64_t v) {
  volatile uint8_t* q = p;
  for (int i = 0; i < 8; i++) {
    q[i] = uint8_t(v >> (8 * i));
  }
}

static uint64_t Get(const uint8_t* p) {
  const volatile uint8_t* q = p;
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) {
    v |= uint64_t(q[i]) << (8 * i);
  }
  return v;
}

// The protection QueryProtect reports for the page holding p, as an int (PageAccess values: 0 none, 1 read-only,
// 3 read-write); -1 for a null pointer or a failed query.
static int AccessOf(const void* p) {
  if (!p) {
    return -1;
  }
  size_t length = 1;
  rm::PageAccess access = rm::PageAccess::kNoAccess;
  if (!rm::QueryProtect(const_cast<void*>(p), length, access)) {
    return -1;
  }
  return int(access);
}

constexpr int kNone = int(rm::PageAccess::kNoAccess);
constexpr int kRO = int(rm::PageAccess::kReadOnly);
constexpr int kRW = int(rm::PageAccess::kReadWrite);

static uint8_t* PageOf(uint8_t* p) {
  return reinterpret_cast<uint8_t*>(uintptr_t(p) & ~uintptr_t(0xFFF));
}

static uintptr_t PageNumber(const uint8_t* p) {
  return uintptr_t(p) >> 12;
}

// Writes a pattern through w and reads it through r; writes a second through r and reads it through w. Writes only
// through a pointer whose page reads read-write (a FAIL line instead of an access violation).
static void BothWays(const char* what, uint8_t* save, uint8_t* guest, uint32_t address) {
  const int save_access = AccessOf(save);
  const int guest_access = AccessOf(guest);
  CHECK(save != nullptr, "%s: SavePtr(%08X) is null", what, address);
  CHECK(save_access == kRW, "%s: the save view's page of %08X reads access %d, want read-write", what, address,
        save_access);
  CHECK(guest_access == kRW, "precondition: %s: the guest page of %08X reads access %d, want read-write", what,
        address, guest_access);
  const bool can = save && save_access == kRW && guest_access == kRW;
  const uint64_t p1 = Pattern(address, 1);
  const uint64_t p2 = Pattern(address, 2);
  if (can) {
    Put(save, p1);
  }
  const uint64_t got1 = can ? Get(guest) : 0;
  CHECK(can && got1 == p1, "%s: wrote %016" PRIX64 " through SavePtr(%08X), the guest address reads %016" PRIX64,
        what, p1, address, got1);
  if (can) {
    Put(guest, p2);
  }
  const uint64_t got2 = can ? Get(save) : 0;
  CHECK(can && got2 == p2, "%s: wrote %016" PRIX64 " through the guest address %08X, SavePtr reads %016" PRIX64,
        what, p2, address, got2);
}

// True when p lies inside the nine guest views [virtual_membase, virtual_membase + 0x120000000).
static bool InGuestViews(const Space& space, const uint8_t* p) {
  return p >= space.virtual_membase && p < space.virtual_membase + 0x120000000ull;
}

// ---------------------------------------------------------------------------------------------------------------
// never: Enable is never called.

static void RunNever() {
  BeginGroup("n");
  CHECK(!ss::Enabled(), "Enabled() is true before Enable");
  CHECK(ss::SavePtr(0) == nullptr, "SavePtr(0) is %p before Enable", static_cast<void*>(ss::SavePtr(0)));
  CHECK(ss::SavePtr(0xA0000000u) == nullptr, "SavePtr(A0000000) is %p before Enable",
        static_cast<void*>(ss::SavePtr(0xA0000000u)));
  CHECK(ss::detail::SaveViewLength() == 0, "the view's length is %" PRIu64 " before Enable",
        ss::detail::SaveViewLength());
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// refused: the view cannot be placed; then the megabyte is taken; then Enable succeeds.

// After a refused Enable: the switch off, no map, no view, and the megabyte below the base free (the test takes it
// itself, then frees it).
static void CheckRefusedState(const char* why, uint8_t* below) {
  CHECK(!ss::Enabled(), "%s: Enabled() is true", why);
  CHECK(ss::g_on == 0, "%s: g_on is %u", why, unsigned(ss::g_on));
  CHECK(ss::Map() == nullptr, "%s: Map() is %p", why, static_cast<void*>(ss::Map()));
  CHECK(ss::SavePtr(0x10000) == nullptr, "%s: SavePtr(10000) is %p", why, static_cast<void*>(ss::SavePtr(0x10000)));
  CHECK(ss::detail::SaveViewLength() == 0, "%s: the view's length is %" PRIu64, why, ss::detail::SaveViewLength());
  void* taken = rm::AllocFixed(below, kMapSize, rm::AllocationType::kReserveCommit, rm::PageAccess::kReadWrite);
  CHECK(taken == below, "%s: the megabyte below the base is not free (AllocFixed gave %p, want %p)", why, taken,
        static_cast<void*>(below));
  if (taken) {
    rm::DeallocFixed(taken, 0, rm::DeallocationType::kRelease);
  }
}

#if defined(_WIN32)
// The number of mapped allocations (MEM_MAPPED regions grouped by AllocationBase) whose regions sum to 4 GB or more.
// Each of the nine guest views is 1 GB or less, so this counts none of them; a whole-file save view is one. It lets
// group r see a view left mapped by a refused Enable even when the view pointer stayed null (T7 fix 1, review F4;
// the reviewer's np_runs/rbk/scratch/T7/review/rv1/leak_probe.cpp is the model).
static int CountBigMappedViews() {
  int n = 0;
  uint8_t* p = nullptr;
  void* current_base = nullptr;
  uint64_t current_size = 0;
  MEMORY_BASIC_INFORMATION mbi;
  while (VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi)) {
    if (mbi.Type == MEM_MAPPED) {
      if (mbi.AllocationBase != current_base) {
        if (current_size >= 0x100000000ull) n++;
        current_base = mbi.AllocationBase;
        current_size = 0;
      }
      current_size += mbi.RegionSize;
    }
    p = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
  }
  if (current_size >= 0x100000000ull) n++;
  return n;
}

static void CheckBigViews(const char* when, int want) {
  const int now = CountBigMappedViews();
  std::printf("r: mapped views of 4 GB or more %s: %d (want %d)\n", when, now, want);
  CHECK(now == want, "%s: %d mapped views of 4 GB or more, want %d", when, now, want);
}
#endif

static void RunRefused() {
  BeginGroup("r");
  Space space;
  if (!MakeSpace(space, "view_refused")) {
    CHECK(false, "the test space could not be made");
    EndGroup();
    return;
  }
  uint8_t* below = space.virtual_membase - kMapSize;

#if defined(_WIN32)
  const int big0 = CountBigMappedViews();
  std::printf("r: mapped views of 4 GB or more before r1: %d\n", big0);
  // The counter's own control: a view of the mapping 4 KB short of 4 GB is not counted, so a counter that counts
  // mapped allocations of any size goes red here (its "exactly one more" at r4 could not see it).
  {
    void* under = rm::MapFileView(space.mapping, nullptr, size_t(0xFFFFF000ull), rm::PageAccess::kReadWrite, 0);
    CHECK(under != nullptr, "precondition: a view of 4 GB - 4 KB could not be mapped");
    CheckBigViews("with a view of 4 GB - 4 KB mapped", big0);
    if (under) {
      rm::UnmapFileView(space.mapping, under, 0);
    }
  }
#else
  std::printf("r: the mapped-view count does not run off Windows (it walks the address space with VirtualQuery)\n");
#endif

#if defined(_WIN32)
  // r1: a real mapping that is too small for a view of the whole file (64 KB): the OS refuses the view at both
  // lengths V1 tries, so this reaches the refusal of MapFileView itself (not the invalid-handle check).
  {
    const std::string name = "rex_savestate_view_test_small_" + std::to_string(GetCurrentProcessId());
    const rm::FileMappingHandle small = rm::CreateFileMappingHandle(name, 0x10000, rm::PageAccess::kReadWrite, false);
    CHECK(small != rm::kFileMappingHandleInvalid, "precondition: the 64 KB mapping could not be made");
    ss::Setup setup = SetupOf(space);
    setup.mapping = small;
    CHECK(small != rm::kFileMappingHandleInvalid && !ss::Enable(setup),
          "Enable returned true on a mapping too small for the whole-file view");
    CheckRefusedState("view refused (64 KB mapping)", below);
    CheckBigViews("after r1", big0);
  }
#else
  std::printf("r1: no check off Windows (a POSIX mmap past the end of a shm file succeeds)\n");
#endif

  // r2: the invalid handle, with the real bases.
  {
    ss::Setup setup = SetupOf(space);
    setup.mapping = rm::kFileMappingHandleInvalid;
    CHECK(!ss::Enable(setup), "Enable returned true with mapping = kFileMappingHandleInvalid");
    CheckRefusedState("view refused (invalid mapping)", below);
#if defined(_WIN32)
    CheckBigViews("after r2", big0);
#endif
  }

  // r3: the megabyte is taken and the mapping is real: refused, and no view is left behind.
  {
    void* taken = rm::AllocFixed(below, kMapSize, rm::AllocationType::kReserveCommit, rm::PageAccess::kReadWrite);
    CHECK(taken == below, "precondition: the test could not take the megabyte below the base itself");
    CHECK(!ss::Enable(SetupOf(space)), "Enable returned true with the megabyte below the base taken");
    CHECK(ss::SavePtr(0x10000) == nullptr, "megabyte taken: SavePtr(10000) is %p after the refused Enable",
          static_cast<void*>(ss::SavePtr(0x10000)));
    CHECK(ss::detail::SaveViewLength() == 0, "megabyte taken: the view's length is %" PRIu64,
          ss::detail::SaveViewLength());
    CHECK(!ss::Enabled() && ss::Map() == nullptr, "megabyte taken: the switch or the map was left on");
#if defined(_WIN32)
    CheckBigViews("after r3", big0);  // a view mapped before the megabyte's refusal and left there shows here
#endif
    if (taken) {
      rm::DeallocFixed(taken, 0, rm::DeallocationType::kRelease);
    }
  }

  // r4: a refused call may be repeated: the real mapping and a free megabyte succeed.
  CHECK(ss::Enable(SetupOf(space)), "Enable with the real mapping returned false after the refusals");
  CHECK(ss::Enabled() && ss::Map() == below, "after the successful Enable: Enabled %d, Map() %p (want %p)",
        int(ss::Enabled()), static_cast<void*>(ss::Map()), static_cast<void*>(below));
  CHECK(ss::SavePtr(0x10000) != nullptr, "SavePtr(10000) is null after a successful Enable");
#if defined(_WIN32)
  CheckBigViews("after r4 (the positive control: the one save view)", big0 + 1);
#endif
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// placed: Enable succeeds.

struct RowCase {
  const char* what;
  uint32_t address;  // a guest address of the row, in-page offset not 0
  bool raw;          // the ninth row: the guest side is physical_membase + (address - 0xA0000000)
};

// One address in each of the eight guest rows and the raw physical view; all on different file pages.
constexpr RowCase kRowCases[] = {
    {"row 0 (00000000, 4k)", 0x12345678u, false},
    {"row 1 (40000000, 64k)", 0x5A5A5123u, false},
    {"row 2 (7F000000, phys 16 MB)", 0x7F123456u, false},
    {"row 3 (80000000, xex 64k)", 0x82345ABCu, false},
    {"row 4 (90000000, xex 4k)", 0x9ABCD234u, false},
    {"row 5 (A0000000, phys 64k)", 0xA1357246u, false},
    {"row 6 (C0000000, phys 16mb)", 0xC2468ACEu, false},
    {"row 7 (E0000000, phys 4k)", 0xE3579BD0u, false},
    {"row 8 (raw physical)", 0xA4567890u, true},
};

static uint8_t* GuestSide(const Space& space, const RowCase& c) {
  return c.raw ? space.physical_membase + (c.address - 0xA0000000u) : HostOf(space, c.address);
}

// Before Enable: the (a) pages are committed through the guest side and given a pattern, so (a) also shows that the
// view sees pages committed BEFORE it was mapped ((d) shows the pages committed after).
static bool PrepareA(const Space& space) {
  bool ok = true;
  for (const RowCase& c : kRowCases) {
    uint8_t* guest = GuestSide(space, c);
    ok = CommitPage(guest) && ok;
    if (ok) {
      Put(guest, Pattern(c.address, 0));
    }
  }
  return ok;
}

static void GroupA(const Space& space, bool prepared, bool on) {
  BeginGroup("a");
  CHECK(on, "Enable returned false on the test space");
  CHECK(prepared, "precondition: the (a) pages could not be committed before Enable");
  for (const RowCase& c : kRowCases) {
    uint8_t* save = ss::SavePtr(c.address);
    uint8_t* guest = GuestSide(space, c);
    CHECK(save && !InGuestViews(space, save), "%s: SavePtr(%08X) = %p lies inside the guest views", c.what,
          c.address, static_cast<void*>(save));
    // The bytes written before the view existed.
    const bool readable = save && AccessOf(save) >= kRO;
    const uint64_t before = readable ? Get(save) : 0;
    CHECK(readable && before == Pattern(c.address, 0),
          "%s: SavePtr(%08X) reads %016" PRIX64 ", want the %016" PRIX64 " written before Enable", c.what, c.address,
          before, Pattern(c.address, 0));
    BothWays(c.what, save, guest, c.address);
  }
  EndGroup();
}

static void GroupB(const Space& space) {
  BeginGroup("b");
  // 0x8... and its 0x9... alias: one pointer.
  {
    const uint32_t x = 0x03456789u;
    uint8_t* p8 = ss::SavePtr(0x80000000u + x);
    uint8_t* p9 = ss::SavePtr(0x90000000u + x);
    CHECK(p8 && p8 == p9, "SavePtr(%08X) = %p, SavePtr(%08X) = %p: not one pointer", 0x80000000u + x,
          static_cast<void*>(p8), 0x90000000u + x, static_cast<void*>(p9));
  }
  // Physical p under A0, C0, E0 and (below 16 MiB) 0x7F: one pointer, the raw physical byte p. The p values are not
  // multiples of 64 KiB and lie at least 0x1000 apart.
  const uint32_t ps[] = {0x00ABC123u, 0x00F0E567u, 0x12345ABCu};
  for (uint32_t p : ps) {
    uint8_t* a0 = ss::SavePtr(0xA0000000u + p);
    uint8_t* c0 = ss::SavePtr(0xC0000000u + p);
    uint8_t* e0 = ss::SavePtr(0xE0000000u + p - 0x1000u);  // the E view's one-page fold (table row 7)
    CHECK(a0 && a0 == c0, "p %08X: SavePtr under A0 %p, under C0 %p", p, static_cast<void*>(a0),
          static_cast<void*>(c0));
    CHECK(a0 && a0 == e0, "p %08X: SavePtr under A0 %p, under E0 (%08X) %p", p, static_cast<void*>(a0),
          0xE0000000u + p - 0x1000u, static_cast<void*>(e0));
    if (p < 0x01000000u) {
      uint8_t* f7 = ss::SavePtr(0x7F000000u + p);
      CHECK(a0 && a0 == f7, "p %08X: SavePtr under A0 %p, under 7F %p", p, static_cast<void*>(a0),
            static_cast<void*>(f7));
    }
    // The raw physical byte p: written through physical_membase + p, read through the A0 pointer.
    uint8_t* raw = space.physical_membase + p;
    const bool committed = CommitPage(raw);
    CHECK(committed, "precondition: the raw physical page of %08X could not be committed", p);
    const uint64_t v = Pattern(p, 3);
    if (committed) {
      Put(raw, v);
    }
    const bool readable = a0 && AccessOf(a0) >= kRO;
    const uint64_t got = readable ? Get(a0) : 0;
    CHECK(readable && got == v, "p %08X: wrote %016" PRIX64 " through physical_membase + p, SavePtr reads %016" PRIX64,
          p, v, got);
  }
  EndGroup();
}

// The page of SavePtr(a) equals the page of SavePtr(PageKey(a) << 12), over a strided sweep of the eight guest rows
// with both ends of every row. Pointer arithmetic only.
static void GroupB2() {
  BeginGroup("b2");
  constexpr uint32_t kStridePages = 0xFF;  // odd, so the sweep's pages fall at every in-row 64 KB phase
  std::vector<uint32_t> pages;
  for (const mt::ViewRow& row : mt::kViews) {
    if (row.virtual_address_start > 0xFFFFFFFFull) {
      continue;  // the raw physical row has no guest address
    }
    const uint32_t first = uint32_t(row.virtual_address_start >> 12);
    const uint32_t last = uint32_t(row.virtual_address_end >> 12);
    pages.push_back(first);
    pages.push_back(last);
    for (uint32_t pg = first + kStridePages; pg < last; pg += kStridePages) {
      pages.push_back(pg);
    }
  }
  int compared = 0, keyed_elsewhere = 0, mismatches = 0, nulls = 0;
  for (uint32_t pg : pages) {
    const uint32_t a = (pg << 12) | 0x7F5u;
    const uint32_t key = ss::PageKey(a);
    uint8_t* sa = ss::SavePtr(a);
    uint8_t* sk = ss::SavePtr(key << 12);
    compared++;
    keyed_elsewhere += key != (a >> 12);
    if (!sa || !sk) {
      if (nulls++ < 4) {
        // Detail lines are not FAIL lines: the counted FAILs are the CHECKs below (F equals the FAIL lines).
        std::printf("  b2 detail: SavePtr(%08X) = %p or SavePtr(%08X) = %p is null\n", a, static_cast<void*>(sa),
                    key << 12, static_cast<void*>(sk));
      }
      continue;
    }
    if (PageNumber(sa) != PageNumber(sk)) {
      if (mismatches++ < 8) {
        std::printf("  b2 detail: page of SavePtr(%08X) %p != page of SavePtr(PageKey << 12 = %08X) %p\n", a,
                    static_cast<void*>(sa), key << 12, static_cast<void*>(sk));
      }
    }
  }
  std::printf("b2: %d pages compared, %d with PageKey(a) != a >> 12, %d mismatches, %d nulls\n", compared,
              keyed_elsewhere, mismatches, nulls);
  CHECK(compared >= 4000, "only %d pages compared, want at least 4000", compared);
  CHECK(keyed_elsewhere > 0, "no page had PageKey(a) != a >> 12: every check compared a pointer with itself");
  CHECK(nulls == 0, "%d pages gave a null SavePtr", nulls);
  CHECK(mismatches == 0, "%d pages disagree with their key's page", mismatches);
  EndGroup();
}

// The probe: a write through SavePtr lands on a page the guest view made read-only, then no-access, and neither the
// guest page's protection nor the save view's changes.
static void Probe(const char* what, const Space& space, uint32_t protect_address, uint32_t write_address) {
  uint8_t* guest = HostOf(space, protect_address);
  uint8_t* guest_page = PageOf(guest);
  uint8_t* save = ss::SavePtr(write_address);
  const bool committed = CommitPage(guest);
  CHECK(committed, "precondition: %s: the guest page of %08X could not be committed", what, protect_address);
  CHECK(save != nullptr, "%s: SavePtr(%08X) is null", what, write_address);
  if (committed) {
    Put(guest, Pattern(protect_address, 10));
  }

  // Read-only.
  CHECK(AccessOf(save) == kRW, "%s: the save page reads access %d before the guest page is made read-only", what,
        AccessOf(save));
  CHECK(rm::Protect(guest_page, 0x1000, rm::PageAccess::kReadOnly), "precondition: %s: Protect read-only failed",
        what);
  CHECK(AccessOf(guest) == kRO, "precondition: %s: the guest page reads access %d after Protect read-only", what,
        AccessOf(guest));
  CHECK(AccessOf(save) == kRW, "%s: the save page reads access %d after the guest page was made read-only", what,
        AccessOf(save));
  const uint64_t v1 = Pattern(write_address, 11);
  const bool can1 = save && AccessOf(save) == kRW;
  if (can1) {
    save = ss::SavePtr(write_address);  // asked again right before the write, as a load asks it (a SavePtr that
    Put(save, v1);                      // touched the guest page's protection would do it now)
  }
  const uint64_t back1 = can1 ? Get(save) : 0;
  CHECK(can1 && back1 == v1, "%s: read-only guest page: wrote %016" PRIX64 " through SavePtr, it reads %016" PRIX64,
        what, v1, back1);
  const uint64_t guest1 = AccessOf(guest) >= kRO ? Get(guest) : 0;
  CHECK(guest1 == v1, "%s: read-only guest page: the guest address reads %016" PRIX64 ", want %016" PRIX64, what,
        guest1, v1);
  CHECK(AccessOf(guest) == kRO, "%s: the guest page reads access %d after the write, want read-only", what,
        AccessOf(guest));
  CHECK(AccessOf(save) == kRW, "%s: the save page reads access %d after the write", what, AccessOf(save));

  // No access.
  CHECK(rm::Protect(guest_page, 0x1000, rm::PageAccess::kNoAccess), "precondition: %s: Protect no-access failed",
        what);
  CHECK(AccessOf(guest) == kNone, "precondition: %s: the guest page reads access %d after Protect no-access", what,
        AccessOf(guest));
  CHECK(AccessOf(save) == kRW, "%s: the save page reads access %d after the guest page was made no-access", what,
        AccessOf(save));
  const uint64_t v2 = Pattern(write_address, 12);
  const bool can2 = save && AccessOf(save) == kRW;
  if (can2) {
    save = ss::SavePtr(write_address);
    Put(save, v2);
  }
  const uint64_t back2 = can2 ? Get(save) : 0;
  CHECK(can2 && back2 == v2, "%s: no-access guest page: wrote %016" PRIX64 " through SavePtr, it reads %016" PRIX64,
        what, v2, back2);
  CHECK(AccessOf(guest) == kNone, "%s: the guest page reads access %d after the write, want no-access", what,
        AccessOf(guest));
  CHECK(AccessOf(save) == kRW, "%s: the save page reads access %d after the write", what, AccessOf(save));

  // Read-write again: the guest address shows the bytes.
  CHECK(rm::Protect(guest_page, 0x1000, rm::PageAccess::kReadWrite), "precondition: %s: Protect read-write failed",
        what);
  const uint64_t guest2 = AccessOf(guest) >= kRO ? Get(guest) : 0;
  CHECK(guest2 == v2, "%s: after read-write again the guest address reads %016" PRIX64 ", want %016" PRIX64, what,
        guest2, v2);
}

static void GroupC(const Space& space) {
  BeginGroup("c");
  Probe("first row", space, 0x003459A0u, 0x003459A0u);
  // A physical page protected through its A0 address, written through the SavePtr of its C0 address.
  const uint32_t q = 0x05A5B3C4u;
  Probe("physical A0/C0", space, 0xA0000000u + q, 0xC0000000u + q);
  EndGroup();
}

// A page committed through the guest view after Enable returned. "Not committed before" is shown by QueryProtect
// (no access on a reserved page) and, on Windows, by VirtualQuery's state (MEM_RESERVE), on the guest page and on
// the save view's page.
static void CommittedAfter(const char* what, const Space& space, uint32_t address) {
  uint8_t* guest = HostOf(space, address);
  uint8_t* save = ss::SavePtr(address);
  CHECK(AccessOf(guest) == kNone, "precondition: %s: the guest page of %08X reads access %d before its commit", what,
        address, AccessOf(guest));
#if defined(_WIN32)
  MEMORY_BASIC_INFORMATION gi = {}, si = {};
  const bool gq = VirtualQuery(guest, &gi, sizeof(gi)) != 0;
  CHECK(gq && gi.State == MEM_RESERVE, "precondition: %s: the guest page's state is %lX before its commit, want "
        "MEM_RESERVE", what, gq ? static_cast<unsigned long>(gi.State) : 0ul);
  const bool sq = save && VirtualQuery(save, &si, sizeof(si)) != 0;
  CHECK(sq && si.State == MEM_RESERVE, "precondition: %s: the save page's state is %lX before the commit, want "
        "MEM_RESERVE", what, sq ? static_cast<unsigned long>(si.State) : 0ul);
#endif
  const bool committed = CommitPage(guest);
  CHECK(committed, "precondition: %s: the commit through the guest view failed", what);
  BothWays(what, save, guest, address);
}

static void GroupD(const Space& space) {
  BeginGroup("d");
  CommittedAfter("row 1 after Enable", space, 0x4ABCD5EFu);
  CommittedAfter("row 3 after Enable", space, 0x8765A1B2u);
  EndGroup();
}

static void GroupE(const Space& space) {
  BeginGroup("e");
#if defined(_WIN32)
  // V3: on Windows the generated code reaches 0xFFFFF000 at host base + 0x100000000, physical page 0.
  uint8_t* last = ss::SavePtr(0xFFFFF000u);
  uint8_t* a0 = ss::SavePtr(0xA0000000u);
  CHECK(last && last == a0, "SavePtr(FFFFF000) = %p, SavePtr(A0000000) = %p", static_cast<void*>(last),
        static_cast<void*>(a0));
  const uint32_t k = 0x123;
  uint8_t* guest = HostOf(space, 0xFFFFF000u + k);
  const bool committed = CommitPage(guest);
  CHECK(committed, "precondition: the guest page of FFFFF000 could not be committed");
  const uint64_t v = Pattern(0xFFFFF000u + k, 20);
  if (committed) {
    Put(guest, v);
  }
  uint8_t* save = ss::SavePtr(0xFFFFF000u + k);
  const bool readable = save && AccessOf(save) >= kRO;
  const uint64_t got = readable ? Get(save) : 0;
  CHECK(readable && got == v, "wrote %016" PRIX64 " through HostOf(FFFFF123), SavePtr(FFFFF123) reads %016" PRIX64, v,
        got);
#else
  (void)space;
  std::printf("e: no check off Windows (the last E0 page lies past the file there; no store reaches it)\n");
#endif
  EndGroup();
}

static void GroupF(const Space& space) {
  BeginGroup("f");
  uint8_t* start = ss::SavePtr(0);
  uint8_t* last_phys = ss::SavePtr(0xDFFFFFFFu);
  uint8_t* last_virt = ss::SavePtr(0x7EFFFFFFu);
  const uint64_t length = ss::detail::SaveViewLength();
  const uint64_t pages = (mt::MappingFileSize() + 0xFFF) & ~0xFFFull;  // the OS maps whole pages
  std::printf("f: the save view is %" PRIX64 " bytes at %p (MappingFileSize %" PRIX64 ")\n", length,
              static_cast<void*>(start), uint64_t(mt::MappingFileSize()));
  CHECK(start != nullptr, "SavePtr(0) is null");
  CHECK(length == mt::MappingFileSize() || length == pages, "the view's length is %" PRIX64, length);
  // The table's offsets (memory_map_table.h rows 6 and 1): C0's last byte is file byte 0x100000000 + 0x1FFFFFFF; the
  // last byte of row 1 is file byte 0x7EFFFFFF.
  CHECK(start && last_phys && uint64_t(last_phys - start) == 0x11FFFFFFFull,
        "SavePtr(DFFFFFFF) - SavePtr(0) = %" PRIX64 ", want 11FFFFFFF", uint64_t(last_phys - start));
  CHECK(start && last_virt && uint64_t(last_virt - start) == 0x7EFFFFFFull,
        "SavePtr(7EFFFFFF) - SavePtr(0) = %" PRIX64 ", want 7EFFFFFF", uint64_t(last_virt - start));
  // Inside the one mapping: the last physical byte is file byte MappingFileSize() itself (the file is one byte short
  // of 4.5 GB), so it lies on the view's last page, inside the page-rounded length.
  CHECK(start && last_phys && uint64_t(last_phys - start) < pages && uint64_t(last_virt - start) < pages,
        "the two bytes do not lie inside %" PRIX64 " bytes from SavePtr(0)", pages);
#if defined(_WIN32)
  MEMORY_BASIC_INFORMATION a = {}, b = {};
  const bool qa = start && VirtualQuery(start, &a, sizeof(a)) != 0;
  const bool qb = last_phys && VirtualQuery(last_phys, &b, sizeof(b)) != 0;
  CHECK(qa && qb && a.AllocationBase == start && b.AllocationBase == start,
        "the last physical byte's mapping starts at %p, SavePtr(0)'s at %p, want both %p", qb ? b.AllocationBase : nullptr,
        qa ? a.AllocationBase : nullptr, static_cast<void*>(start));
#endif
  // The last physical byte, written and read through the view after its page is committed through the guest side.
  uint8_t* guest = HostOf(space, 0xDFFFFFF8u);
  CHECK(CommitPage(guest), "precondition: the last physical page could not be committed through C0");
  uint8_t* save8 = ss::SavePtr(0xDFFFFFF8u);  // the last 8 bytes, so the pattern ends on the last byte
  BothWays("last physical bytes", save8, guest, 0xDFFFFFF8u);
  EndGroup();
}

static void RunPlaced() {
  Space space;
  if (!MakeSpace(space, "view_placed")) {
    BeginGroup("a");
    CHECK(false, "the test space could not be made");
    EndGroup();
    return;
  }
  const bool prepared = PrepareA(space);
  const bool on = ss::Enable(SetupOf(space));
  std::printf("placed: Enable %s, the view is %" PRIX64 " bytes\n", on ? "true" : "false",
              ss::detail::SaveViewLength());
  GroupA(space, prepared, on);
  GroupB(space);
  GroupB2();
  GroupC(space);
  GroupD(space);
  GroupE(space);
  GroupF(space);
}

// ---------------------------------------------------------------------------------------------------------------
// The driver.

struct ModeRun {
  const char* mode;
  std::vector<std::string> groups;
};

static int RunDriver(const char* self) {
  const ModeRun runs[] = {
      {"never", {"n"}},
      {"refused", {"r"}},
      {"placed", {"a", "b", "b2", "c", "d", "e", "f"}},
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
  }
  std::printf("savestate_view: %d checks, %d failures\n", checks, failures);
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
  std::printf("RESULT checks=%d failures=%d groups=%s\n", g_checks, g_failures,
              g_groups_done.empty() ? "-" : g_groups_done.c_str());
  return g_failures == 0 ? 0 : 1;
}
