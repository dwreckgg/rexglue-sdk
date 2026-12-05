/**
 * rex::savestate T7: the save view (design 6.9).
 *
 * A second mapping of the whole guest memory file, placed by Enable (savestate_map.cpp) after the store map, at an
 * address the OS chooses (on POSIX a fixed address would silently replace whatever is there, census S7). It is
 * mapped read-write and never re-protected, so a write through it lands whatever protection the guest views give
 * the same page, and it changes none of them. It is never unmapped. With the switch off nothing here maps anything.
 *
 * This file reaches the OS through rex::memory only and includes no kernel or graphics header, so a host test can
 * compile it (tests/host/run_savestate_view_test.bat).
 */

#include <rex/savestate.h>

#include <cstring>
#include <type_traits>

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>

#include "savestate_place.h"

namespace rex::savestate {

namespace {

namespace mt = rex::memory::map_table;

// Set once, inside Enable, before any guest code runs; only read afterwards (see SavePtr in savestate.h).
constinit uint8_t* g_view = nullptr;
constinit uint64_t g_view_length = 0;
#if defined(REX_SAVESTATE_PROTECT_FALLBACK)
constinit uint8_t* g_virtual_membase = nullptr;  // for WriteByRaisingProtection only
#endif

}  // namespace

namespace detail {

bool PlaceSaveView(rex::memory::FileMappingHandle mapping, [[maybe_unused]] uint8_t* virtual_membase) {
  // Enable calls this once at most after a call that placed the view (it succeeds once), so g_view is null here.
  if (mapping == rex::memory::kFileMappingHandleInvalid) {
    return false;
  }
  // V1: the whole file from offset 0. If the OS refuses that length, the length rounded up to the allocation
  // granularity once.
  uint64_t length = mt::MappingFileSize();
  void* view = rex::memory::MapFileView(mapping, nullptr, size_t(length), rex::memory::PageAccess::kReadWrite, 0);
  if (!view) {
    const uint64_t granularity = rex::memory::GetAllocationGranularity();
    length = (length + granularity - 1) / granularity * granularity;
    view = rex::memory::MapFileView(mapping, nullptr, size_t(length), rex::memory::PageAccess::kReadWrite, 0);
  }
  if (!view) {
    return false;
  }
  g_view = static_cast<uint8_t*>(view);
  g_view_length = length;
#if defined(REX_SAVESTATE_PROTECT_FALLBACK)
  g_virtual_membase = virtual_membase;
#endif
  return true;
}

uint64_t SaveViewLength() {
  return g_view_length;
}

}  // namespace detail

uint8_t* SavePtr(uint32_t guest_address) {
  uint8_t* const view = g_view;
  if (!view) {
    return nullptr;  // before Enable succeeded
  }
  const detail::Place place = detail::PlaceOf(guest_address);
  return view + (place.physical ? mt::kPhysicalFileBase + place.offset : place.offset);
}

#if defined(REX_SAVESTATE_PROTECT_FALLBACK)
// The fallback of design 6.9 (Wine and Proton, should a second view not behave there): for each host page of the
// range, read its protection, raise it to read-write, copy, put the old protection back. No build turns it on and
// nothing calls it: compiled by the host runner, never run. It writes through the guest view's host address, as the
// generated code reaches it (on Windows, 0x1000 more from 0xE0000000 up: REX_RAW_ADDR, codegen init_h.inja).
bool WriteByRaisingProtection(uint32_t guest_address, const void* bytes, size_t length) {
  uint8_t* const base = g_virtual_membase;
  if (!base) {
    return false;
  }
  const uint8_t* from = static_cast<const uint8_t*>(bytes);
  uint64_t address = guest_address;
  while (length) {
    const uint64_t page_end = (address | 0xFFF) + 1;
    const size_t chunk = size_t(page_end - address < length ? page_end - address : length);
#if defined(_WIN32)
    const uint64_t host_offset = address >= 0xE0000000u ? 0x1000u : 0u;
#else
    const uint64_t host_offset = 0;
#endif
    uint8_t* const host = base + address + host_offset;
    uint8_t* const page = reinterpret_cast<uint8_t*>(uintptr_t(host) & ~uintptr_t(0xFFF));
    size_t query_length = 0x1000;
    rex::memory::PageAccess old_access = rex::memory::PageAccess::kNoAccess;
    if (!rex::memory::QueryProtect(page, query_length, old_access)) {
      return false;
    }
    if (!rex::memory::Protect(page, 0x1000, rex::memory::PageAccess::kReadWrite)) {
      return false;
    }
    std::memcpy(host, from, chunk);
    if (!rex::memory::Protect(page, 0x1000, old_access)) {
      return false;
    }
    from += chunk;
    address += chunk;
    length -= chunk;
  }
  return true;
}
#endif

}  // namespace rex::savestate
