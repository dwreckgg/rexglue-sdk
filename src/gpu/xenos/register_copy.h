/**
 * @file        gpu/xenos/register_copy.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License - see LICENSE for details.
 */

#pragma once

#include <simde/x86/ssse3.h>

#include <rex/memory/endian.h>
#include <rex/types.h>

namespace rex::gpu {

/**
 * Copies big endian register values from guest memory. A frame has about ten thousand of these
 * copies and most are of 2 to 16 values, so this is inline where memory::copy_and_swap is a call
 * into another library.
 *
 * @param source The values, of any alignment.
 */
inline void CopyRegistersFromGuest(u32* dest, const void* source, u32 count) {
  const u8* bytes = static_cast<const u8*>(source);
  const simde__m128i swap =
      simde_mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
  for (; count >= 4; count -= 4) {
    simde_mm_storeu_si128(
        reinterpret_cast<simde__m128i*>(dest),
        simde_mm_shuffle_epi8(
            simde_mm_loadu_si128(reinterpret_cast<const simde__m128i*>(bytes)), swap));
    dest += 4;
    bytes += 4 * sizeof(u32);
  }
  for (; count != 0; --count) {
    *dest++ = memory::load<be_u32>(bytes);
    bytes += sizeof(u32);
  }
}

}  // namespace rex::gpu
