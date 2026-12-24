/**
 * The guest memory views: where each guest address range is mapped in the one backing file. This is the only copy
 * of the table: Memory::MapViews and UnmapViews (src/system/xmemory.cpp) map the nine rows from it (Memory::Initialize
 * makes the file), and the rollback savestate core's page keys and save view read it too (T7 moved `map_info` here).
 *
 * This header includes nothing but <cstdint> and <cstddef>, so a host test can build a guest space from it.
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace rex::memory::map_table {

struct ViewRow {
  uint64_t virtual_address_start;
  uint64_t virtual_address_end;  // inclusive
  uint64_t target_address;       // the file offset the view starts at, before ViewFileOffset's rounding
};

// Same rows, same order as xmemory.cpp's former map_info: row n is Memory::views_.all_views[n].
inline constexpr ViewRow kViews[] = {
    // (1024mb) - virtual 4k pages
    {0x00000000, 0x3FFFFFFF, 0x0000000000000000ull},
    // (1024mb) - virtual 64k pages (cont)
    {0x40000000, 0x7EFFFFFF, 0x0000000040000000ull},
    //   (16mb) - GPU writeback + 15mb of XPS?
    {0x7F000000, 0x7FFFFFFF, 0x0000000100000000ull},
    //  (256mb) - xex 64k pages
    {0x80000000, 0x8FFFFFFF, 0x0000000080000000ull},
    //  (256mb) - xex 4k pages
    {0x90000000, 0x9FFFFFFF, 0x0000000080000000ull},
    //  (512mb) - physical 64k pages
    {0xA0000000, 0xBFFFFFFF, 0x0000000100000000ull},
    //          - physical 16mb pages
    {0xC0000000, 0xDFFFFFFF, 0x0000000100000000ull},
    //          - physical 4k pages
    {0xE0000000, 0xFFFFFFFF, 0x0000000100001000ull},
    //          - physical raw
    {0x100000000, 0x11FFFFFFF, 0x0000000100000000ull},
};
inline constexpr size_t kViewCount = sizeof(kViews) / sizeof(kViews[0]);

// The file offset the host maps a row at: the row's target rounded down to the host's PAGE size. Every host the SDK
// runs on takes a page aligned offset (Windows through placeholders, see MapFileView), so with 4 KB pages the
// 0xE0000000 row keeps its 0x1000; with larger pages it loses it and code adds it (detail::PhysicalHostOffset,
// mapped_ptr.h). The one copy of this rule: GuestAddressSpace::MapViews, the announce's page key and the host tests'
// guest space all call it. A second copy, left on the old 64 KB rounding, made the announce save the page before the
// written one.
inline constexpr uint64_t ViewFileOffset(const ViewRow& row, uint64_t host_page_size) {
  return row.target_address & ~(host_page_size - 1);
}
static_assert(ViewFileOffset(kViews[7], 0x1000) == 0x100001000ull, "4 KB pages keep the 0xE0000000 view's page");
static_assert(ViewFileOffset(kViews[7], 0x4000) == 0x100000000ull, "16 KB pages cannot");

// The size of the section GuestAddressSpace makes. With 4 KB pages the 0xE0000000 row ends one page past the physical
// memory; the size is rounded up to the host's allocation granularity.
inline constexpr uint64_t SectionSize(uint64_t host_granularity) {
  return (0x120000000ull + host_granularity + host_granularity - 1) / host_granularity * host_granularity;
}
static_assert(SectionSize(0x10000) == 0x120010000ull, "Windows: 64 KB granularity");
static_assert(SectionSize(0x1000) == 0x120001000ull, "Linux with 4 KB pages");

// The part of the backing file the save view covers ("entire 4gb space + 512mb physical").
inline constexpr uint64_t MappingFileSize() {
  return 0x11FFFFFFFull;
}

// The physical memory's part of the file: where the raw physical view (the last row) starts, and its length.
inline constexpr uint64_t kPhysicalFileBase = 0x100000000ull;
inline constexpr uint64_t kPhysicalSize = 0x20000000ull;

// The file offset of a guest address, by the table: the row's target plus the address's distance from the row's
// start. For an address in 0xE0000000-0xFFFFFFFF this is 0x100001000 + (address - 0xE0000000): the E view's
// one-page fold. For the last E page (0xFFFFF000-0xFFFFFFFF) it lies past the physical part of the file; see
// src/system/savestate/savestate_place.h for what the product's host translation makes of that page.
inline constexpr uint64_t GuestFileOffset(uint32_t guest_address) {
  for (size_t i = kViewCount; i-- > 0;) {
    const ViewRow& row = kViews[i];
    if (guest_address >= row.virtual_address_start && guest_address <= row.virtual_address_end) {
      return row.target_address + (guest_address - row.virtual_address_start);
    }
  }
  return ~0ull;  // not reached: the rows cover every 32-bit address
}

}  // namespace rex::memory::map_table
