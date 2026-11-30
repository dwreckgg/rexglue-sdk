/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 * @modified    2026 - XMA_LOOP_DATA moved here from xboxkrnl_audio_xma.cpp; the loop-data store shared by
 *              XMAInitializeContext and XMASetLoopData (XMASetLoopData read its request as an XMA_CONTEXT_DATA)
 */

#pragma once

#include <cstdint>

#include <rex/audio/xma/context.h>
#include <rex/types.h>

namespace rex::audio {

// The guest's XMA_LOOP_DATA: 12 bytes, big-endian, passed by pointer to XMASetLoopData and embedded in
// XMA_CONTEXT_INIT for XMAInitializeContext.
struct XMA_LOOP_DATA {
  rex::be<uint32_t> loop_start;
  rex::be<uint32_t> loop_end;
  uint8_t loop_count;
  uint8_t loop_subframe_end;
  uint8_t loop_subframe_skip;
};
static_assert(sizeof(XMA_LOOP_DATA) == 12, "guest XMA_LOOP_DATA is 12 bytes");

// The guest's loop data into the context's five loop fields (an unpacked copy; the caller stores it). Every other
// field keeps its value.
inline void ApplyXmaLoopData(XMA_CONTEXT_DATA& context, const XMA_LOOP_DATA& loop_data) {
  context.loop_start = loop_data.loop_start;
  context.loop_end = loop_data.loop_end;
  context.loop_count = loop_data.loop_count;
  context.loop_subframe_end = loop_data.loop_subframe_end;
  context.loop_subframe_skip = loop_data.loop_subframe_skip;
}

// What XMASetLoopData does: the guest context (big-endian bytes at context_bytes) gets the request's loop fields;
// every other field keeps its value.
inline void StoreXmaLoopData(void* context_bytes, const XMA_LOOP_DATA* loop_data) {
  XMA_CONTEXT_DATA context(context_bytes);
  ApplyXmaLoopData(context, *loop_data);
  context.Store(context_bytes);
}

}  // namespace rex::audio
