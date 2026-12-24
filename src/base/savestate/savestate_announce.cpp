/**
 * rex::savestate T8: the announce and the detector (design 6.5; plan G1-I, G1-F; briefs t8-brief.md and
 * t8-table-ruling.md).
 *
 * The announce keys a HOST pointer by the file page it reaches (ruling A7): the 4 GB view and the raw physical view
 * are the rows of memory_map_table.h, mapped at virtual_membase + row start from the file offset map_table's
 * ViewFileOffset gives (GuestAddressSpace::MapViews and savestate_test_space.h MapViewsAt call the same function). So
 * the E0 view's one-page shift comes out of the table, with whatever part of it the host's page size allows. The raw
 * physical view is the table's last row, at virtual_membase + 0x100000000: Memory's physical_membase
 * (xmemory.cpp:172). virtual_membase is Map() + 1 MB (Enable places the map just below it).
 *
 * This file reaches the OS through rex::memory and the thread id call only and includes no kernel or graphics
 * header, so a host test can compile it (tests/host/run_savestate_announce_test.bat).
 */

#include <rex/savestate.h>

#include <atomic>
#include <cstring>

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rex::savestate {

namespace detail {
// savestate_log.cpp: counts a write to the page `key` in the open frame (the detector's log part).
void DetectorCount(uint32_t key, uint32_t thread, DetectorSite site);
// savestate_log.cpp (T17a): LoggedHostWrite's log part, paths 3 and 4 (the range checked and counted here first).
void LogHostWrite(uint64_t first, uint64_t last, uint32_t (*key_of)(uint64_t), void* to, const void* from,
                  size_t length);
}  // namespace detail

namespace {

namespace mt = rex::memory::map_table;

constexpr uint64_t kMapSize = uint64_t(1) << 20;
constexpr uint64_t kHostSpan = mt::kViews[mt::kViewCount - 1].virtual_address_end + 1;  // 0x120000000
constexpr uint32_t kPhysicalKeyFirst = 0xA0000;  // the A0 key of physical page 0

constinit thread_local uint8_t t_kind = 0;
// T15f (plan R-22, M3): the kind's name, set by every setter beside t_kind (a string literal; null until set). It
// serves threads with no record (SetHostThreadKind's, HostThreadKindScope's); a thread with a record keeps the name
// in the record too (KindNameOfCurrentThread reads the record first).
constinit thread_local const char* t_kind_name = nullptr;

// The file offset the 0xE0000000 view is mapped at on this host.
uint64_t EViewFileOffset() {
  static const uint64_t offset = mt::ViewFileOffset(mt::kViews[7], rex::memory::GetPageSize());
  return offset;
}

// The key of the page a host offset (from virtual_membase, below kHostSpan) reaches.
// O(1) direct arithmetic matching map_table::kViews; e_view is EViewFileOffset(), read once per range. The E view's last
// page is on no heap and takes page 0's key, as PageKey gives it; with 4 KB host pages it lies past the physical memory,
// with larger ones it is page 0 (savestate_place.h).
inline uint32_t KeyOfHostOffsetWithEView(uint64_t offset, uint64_t e_view) {
  if (__builtin_expect(offset < 0x7F000000ull, 1)) {
    return uint32_t(offset >> 12);
  }
  if (offset >= 0x100000000ull) {
    return kPhysicalKeyFirst + uint32_t(((offset - 0x100000000ull) & (mt::kPhysicalSize - 1)) >> 12);
  }
  if (offset < 0x80000000ull) {
    return kPhysicalKeyFirst + uint32_t((offset - 0x7F000000ull) >> 12);
  }
  if (offset < 0x90000000ull) {
    return uint32_t(offset >> 12);
  }
  if (offset < 0xA0000000ull) {
    return uint32_t((offset - 0x10000000ull) >> 12);
  }
  if (offset < 0xC0000000ull) {
    return uint32_t(offset >> 12);
  }
  if (offset < 0xE0000000ull) {
    return uint32_t((offset - 0x20000000ull) >> 12);
  }
  const uint64_t file = e_view + (offset - 0xE0000000ull);
  return kPhysicalKeyFirst + uint32_t(((file - mt::kPhysicalFileBase) & (mt::kPhysicalSize - 1)) >> 12);
}

uint32_t KeyOfHostOffset(uint64_t offset) {
  return KeyOfHostOffsetWithEView(offset, EViewFileOffset());
}

// The host range as offsets from virtual_membase: false when the switch is off, the range is empty, or it starts
// outside [virtual_membase, virtual_membase + kHostSpan). A range that runs past the end is cut there.
bool HostRange(const void* host_pointer, size_t length, uint64_t* first, uint64_t* last) {
  uint8_t* const map = Map();
  if (!map || length == 0) {
    return false;
  }
  const uintptr_t base = uintptr_t(map) + kMapSize;
  const uintptr_t p = uintptr_t(host_pointer);
  if (p < base || p - base >= kHostSpan) {
    return false;
  }
  *first = p - base;
  const uint64_t end = *first + (length - 1);
  *last = end < kHostSpan && end >= *first ? end : kHostSpan - 1;
  return true;
}

uint32_t ThreadId() {
#if defined(_WIN32)
  return uint32_t(GetCurrentThreadId());
#elif defined(__linux__)
  return uint32_t(syscall(SYS_gettid));
#else
  return 0;
#endif
}

void CountRange(uint64_t first, uint64_t last, DetectorSite site) {
  const uint32_t thread = ThreadId();
  for (uint64_t page = first >> 12; page <= last >> 12; page++) {
    detail::DetectorCount(KeyOfHostOffset(page << 12), thread, site);
  }
}

}  // namespace

void BeforeHostWriteSlow(const void* host_pointer, size_t length) {
  uint64_t first, last;
  if (!HostRange(host_pointer, length, &first, &last)) {
    return;
  }
  if (t_kind == 3) {
    CountRange(first, last, DetectorSite::kHelperKind3);  // ruling T1: counted, never logged
    return;
  }
  uint8_t* const map = Map();
  const uint64_t e_view = EViewFileOffset();
  for (uint64_t page = first >> 12; page <= last >> 12; page++) {
    const uint32_t key = KeyOfHostOffsetWithEView(page << 12, e_view);
    if (std::atomic_ref<uint8_t>(map[key]).load(std::memory_order_acquire) == 0) {
      continue;  // not armed: nothing to copy (A8)
    }
    const uint64_t page_first = page << 12;
    const uint64_t from = first > page_first ? first : page_first;
    const uint64_t to = last < (page_first | 0xFFF) ? last : (page_first | 0xFFF);
    // The miss's own path (A8): it counts the call, copies the page if the log keeps it, clears it otherwise.
    rex_savestate_miss((key << 12) | uint32_t(from & 0xFFF), uint32_t(to - from + 1));
  }
}

void SetHostThreadKind(uint8_t kind, const char* name) {
  t_kind = kind;
  t_kind_name = name;  // T15f (R-22, M3): the name beside the kind (plain path: B7's list, savestate.h at the setter)
}

uint8_t HostThreadKind() {
  return t_kind;
}

const char* HostThreadKindName() {
  return t_kind_name;
}

HostThreadKindScope::HostThreadKindScope(uint8_t kind, const char* name)
    : saved_(t_kind), saved_name_(t_kind_name) {
  t_kind = kind;
  t_kind_name = name;
}

HostThreadKindScope::~HostThreadKindScope() {
  t_kind = saved_;
  t_kind_name = saved_name_;  // both put back (T15f, M3)
}

void DetectorNoteSlow(const void* host_pointer, size_t length, DetectorSite site) {
  uint64_t first, last;
  if (!HostRange(host_pointer, length, &first, &last)) {
    return;
  }
  CountRange(first, last, site);
}

// T17a (ledger R332, R333; savestate.h): the count first, before any log lock (DetectorCount takes it shared itself),
// then the plain copy outside the host range, else the log part (savestate_log.cpp) with this file's keying.
void LoggedHostWrite(void* host_pointer, const void* source, size_t length, DetectorSite site) {
  DetectorNote(host_pointer, length, site);
  uint64_t first, last;
  if (!HostRange(host_pointer, length, &first, &last)) {
    std::memcpy(host_pointer, source, length);  // the switch off, length 0, or outside the host span
    return;
  }
  detail::LogHostWrite(first, last, &KeyOfHostOffset, host_pointer, source, length);
}

}  // namespace rex::savestate
