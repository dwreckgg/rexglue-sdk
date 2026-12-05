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
// memory, taken modulo that size; otherwise the file offset. The modulo is the product's host layout on Windows:
// the generated code reaches E0 address a at host base + a + 0x1000 (REX_PHYS_HOST_OFFSET, codegen init_h.inja),
// so the last E0 page (0xFFFFF000) lands at base + 0x100000000, which is the raw physical view's byte 0: physical
// page 0. Elsewhere that page lies past the file and no store reaches it, so treating it as page 0 there only arms
// a byte no store tests.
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
