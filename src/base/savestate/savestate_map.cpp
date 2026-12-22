/**
 * rex::savestate T5: the switch and the store map (design 6.1, 6.2).
 *
 * The map is one byte for each 4 KB page of the 4 GB guest space, 1 MB just below the guest base, as in
 * tarball/doa4-recomp (GPL-3.0, runtime/ppc_overrides.h: PPCStoreMap). It is placed only by Enable, which then
 * places the save view (T7, savestate_view.cpp): with the switch off nothing here allocates or maps anything.
 *
 * This file reaches the OS through rex::memory only and includes no kernel or graphics header, so a host test can
 * compile it (tests/host/run_savestate_map_test.bat).
 */

#include <rex/savestate.h>

#include <atomic>

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>

#include "savestate_place.h"

namespace rex::savestate {

REX_SAVESTATE_API constinit uint8_t g_on = 0;  // constinit: no dynamic initialiser, readable before any static constructor ran
REX_SAVESTATE_API constinit uint8_t g_armed_any = 0;
REX_SAVESTATE_API constinit uintptr_t g_virt_base = 0;

namespace {

constexpr size_t kMapSize = size_t(1) << 20;  // one byte for each 4 KB page of 4 GB
constexpr uint32_t kPageShift = 12;

constinit uint8_t* g_map = nullptr;

namespace mt = rex::memory::map_table;

// Compile-time guard: SetPageArmed and ClearAliasesButKey use direct O(1) alias math derived from mt::kViews.
static_assert(mt::kViewCount == 9);
static_assert(mt::kViews[0].virtual_address_start == 0x00000000ull && mt::kViews[0].virtual_address_end == 0x3FFFFFFFull);
static_assert(mt::kViews[1].virtual_address_start == 0x40000000ull && mt::kViews[1].virtual_address_end == 0x7EFFFFFFull);
static_assert(mt::kViews[2].virtual_address_start == 0x7F000000ull && mt::kViews[2].virtual_address_end == 0x7FFFFFFFull &&
              mt::kViews[2].target_address == mt::kPhysicalFileBase);
static_assert(mt::kViews[3].virtual_address_start == 0x80000000ull && mt::kViews[3].virtual_address_end == 0x8FFFFFFFull &&
              mt::kViews[3].target_address == 0x80000000ull);
static_assert(mt::kViews[4].virtual_address_start == 0x90000000ull && mt::kViews[4].virtual_address_end == 0x9FFFFFFFull &&
              mt::kViews[4].target_address == 0x80000000ull);
static_assert(mt::kViews[5].virtual_address_start == 0xA0000000ull && mt::kViews[5].virtual_address_end == 0xBFFFFFFFull &&
              mt::kViews[5].target_address == mt::kPhysicalFileBase);
static_assert(mt::kViews[6].virtual_address_start == 0xC0000000ull && mt::kViews[6].virtual_address_end == 0xDFFFFFFFull &&
              mt::kViews[6].target_address == mt::kPhysicalFileBase);
static_assert(mt::kViews[7].virtual_address_start == 0xE0000000ull && mt::kViews[7].virtual_address_end == 0xFFFFFFFFull &&
              mt::kViews[7].target_address == mt::kPhysicalFileBase + 0x1000ull);
static_assert(mt::kViews[8].virtual_address_start == 0x100000000ull);

}  // namespace

bool Enable(const Setup& setup) {
  if (g_on) {
    return false;  // once only: a second call changes nothing
  }
  if (!setup.virtual_membase) {
    return false;
  }
  // T8 fix round 1 (F10): the announce (savestate_announce.cpp) finds the raw physical view at virtual_membase plus
  // the table's last row start, as Memory lays it out (xmemory.cpp:172); a Setup that says otherwise is refused.
  if (setup.physical_membase != setup.virtual_membase + mt::kPhysicalFileBase) {
    return false;
  }
  uint8_t* const want = setup.virtual_membase - kMapSize;
  // Reserve first, then commit: a reservation refuses a range that is already taken on every platform (on POSIX a
  // commit-type AllocFixed would re-protect an existing mapping instead).
  void* const reserved = rex::memory::AllocFixed(want, kMapSize, rex::memory::AllocationType::kReserve,
                                                 rex::memory::PageAccess::kReadWrite);
  if (reserved != want) {
    if (reserved) {
      rex::memory::DeallocFixed(reserved, kMapSize, rex::memory::DeallocationType::kRelease);
    }
    return false;
  }
  if (rex::memory::AllocFixed(want, kMapSize, rex::memory::AllocationType::kCommit,
                              rex::memory::PageAccess::kReadWrite) != want) {
    rex::memory::DeallocFixed(want, kMapSize, rex::memory::DeallocationType::kRelease);
    return false;
  }
  // The save view (T7), after the megabyte: refused (an invalid mapping, or the OS refusing the view), the megabyte
  // is released and nothing is left half-made.
  if (!detail::PlaceSaveView(setup.mapping, setup.virtual_membase)) {
    rex::memory::DeallocFixed(want, kMapSize, rex::memory::DeallocationType::kRelease);
    return false;
  }
  g_map = want;  // fresh pages read 0: nothing is armed
  g_virt_base = reinterpret_cast<uintptr_t>(setup.virtual_membase);
  g_armed_any = 0;
  g_on = 1;
  return true;
}

bool Enabled() {
  return g_on != 0;
}

uint8_t* Map() {
  return g_map;
}

// The key is the page of the first guest row, by length and then by start, that shows the same place: A0 for
// physical memory (A0, C0 and E0 show all 512 MiB, 0x7F only 16 MiB), 0x8... for the xex rows. Derived from the
// view table, not written per range.
uint32_t PageKey(uint32_t guest_address) {
  if (guest_address < 0x7F000000u) {
    return guest_address >> kPageShift;
  }
  if (guest_address < 0x80000000u) {
    return 0xA0000u + ((guest_address - 0x7F000000u) >> kPageShift);
  }
  if (guest_address < 0x90000000u) {
    return guest_address >> kPageShift;
  }
  if (guest_address < 0xA0000000u) {
    return (guest_address - 0x10000000u) >> kPageShift;
  }
  if (guest_address < 0xC0000000u) {
    return guest_address >> kPageShift;
  }
  if (guest_address < 0xE0000000u) {
    return (guest_address - 0x20000000u) >> kPageShift;
  }
  return 0xA0000u + (((guest_address - 0xE0000000u + 0x1000u) & 0x1FFFFFFFu) >> kPageShift);
}

void SetPageArmed(uint32_t page_key, bool armed) {
  uint8_t* const map = g_map;
  if (!map) {
    return;  // switch off: there is no map
  }
  if (armed) {
    std::atomic_ref<uint8_t>(g_armed_any).store(1, std::memory_order_release);
  }
  const uint8_t value = armed ? 1 : 0;
  // Normalize via PageKey so non-canonical keys and keys past 0xFFFFF (wrapping on << 12) arm every alias directly.
  const uint32_t k = PageKey(page_key << kPageShift);
  if (k < 0x7F000u) {
    map[k] = value;
    return;
  }
  if (k < 0xA0000u) {
    map[k] = value;
    map[k + 0x10000u] = value;
    return;
  }
  const uint32_t p = k - 0xA0000u;
  map[k] = value;
  map[0xC0000u + p] = value;
  map[0xE0000u + ((p - 1u) & 0x1FFFFu)] = value;
  if (p < 0x1000u) {
    map[0x7F000u + p] = value;
  }
}

namespace detail {

// T6 ruling L4 (log before clear): the miss's winner calls this after its copy, then stores 0 to the key byte
// itself. Release stores through std::atomic_ref: other misses read these bytes concurrently.
void ClearAliasesButKey(uint32_t page_key) {
  uint8_t* const map = g_map;
  if (!map) {
    return;
  }
  const uint32_t key_index = page_key & 0xFFFFFu;
  const uint32_t k = PageKey(page_key << kPageShift);
  if (k < 0x7F000u) {
    return;  // unique virtual page: no aliases to clear
  }
  auto clear_if_alias = [&](uint32_t idx) {
    if (idx != key_index) {
      std::atomic_ref<uint8_t>(map[idx]).store(0, std::memory_order_release);
    }
  };
  if (k < 0xA0000u) {
    clear_if_alias(k);
    clear_if_alias(k + 0x10000u);
    return;
  }
  const uint32_t p = k - 0xA0000u;
  clear_if_alias(k);
  clear_if_alias(0xC0000u + p);
  clear_if_alias(0xE0000u + ((p - 1u) & 0x1FFFFu));
  if (p < 0x1000u) {
    clear_if_alias(0x7F000u + p);
  }
}

}  // namespace detail

}  // namespace rex::savestate
