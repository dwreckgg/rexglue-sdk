/**
 * rex::savestate: where a guest page's bytes live in the guest memory file, one rule for the store map's page key
 * (savestate_map.cpp) and the save view's pointer (savestate_view.cpp), so the two cannot disagree (T7, ruling V2).
 *
 * This header includes nothing but memory_map_table.h and the two C headers.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <rex/memory/map_table.h>
#include <rex/memory/virtual_memory.h>

namespace rex::savestate::detail {

// Where a guest page's bytes live, as one number: for a physical row, the offset into the 512 MiB of physical
// memory, taken modulo that size; otherwise the file offset. The modulo is for the last E0 page (0xFFFFF000) alone.
// It is on no heap (they end at 0xFFD00000), so no store reaches it. With 4 KB host pages it lies one page past the
// physical memory and page 0's key only keeps it inside the table; with larger host pages it IS physical page 0.
struct Place {
  bool physical;
  uint64_t offset;
};

constexpr Place PlaceOf(uint32_t guest_address) {
  namespace mt = rex::memory::map_table;
  const uint64_t file = mt::GuestFileOffset(guest_address);
  if (file >= mt::kPhysicalFileBase) {
    return {true, (file - mt::kPhysicalFileBase) % mt::kPhysicalSize};
  }
  return {false, file};
}

// savestate_view.cpp: places the save view (Enable calls it after the store map's megabyte is in place). The
// mapping is a rex::memory::FileMappingHandle (an intptr_t). False when the OS refused the view; then nothing is
// mapped and the view pointer stays null. virtual_membase is kept for WriteByRaisingProtection only.
bool PlaceSaveView(rex::memory::FileMappingHandle mapping, uint8_t* virtual_membase);

// The length of the placed save view in bytes (0 before it is placed): MappingFileSize(), or that rounded up to the
// allocation granularity when the OS refused the first (ruling V1). For the host test's report.
uint64_t SaveViewLength();

}  // namespace rex::savestate::detail

#if defined(REX_SAVESTATE_PROTECT_FALLBACK)
namespace rex::savestate {
// savestate_view.cpp, behind the same define, which no build turns on: written, compiled, never run (T7 Step 3).
bool WriteByRaisingProtection(uint32_t guest_address, const void* bytes, size_t length);
}  // namespace rex::savestate
#endif
