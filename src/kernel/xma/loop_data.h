/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 * @modified    2026 - XMA_LOOP_DATA shared by XMAInitializeContext and XMASetLoopData
 */

#pragma once

#include <rex/assert.h>
#include <rex/types.h>

#include "kernel/xma/context.h"

namespace rex::kernel {

/**
 * The guest's 12-byte big-endian XMA_LOOP_DATA passed by pointer to XMASetLoopData and embedded in
 * XMA_CONTEXT_INIT for XMAInitializeContext.
 */
struct XMA_LOOP_DATA {
  be_u32 loop_start;
  be_u32 loop_end;
  u8 loop_count;
  u8 loop_subframe_end;
  u8 loop_subframe_skip;
};
REX_STATIC_ASSERT_SIZE(XMA_LOOP_DATA, 12);

/** Copies the guest's loop fields into an unpacked XMA_CONTEXT_DATA; other fields are unchanged. */
inline void ApplyXmaLoopData(XMA_CONTEXT_DATA& context, const XMA_LOOP_DATA& loop_data) {
  context.loop_start = loop_data.loop_start;
  context.loop_end = loop_data.loop_end;
  context.loop_count = loop_data.loop_count;
  context.loop_subframe_end = loop_data.loop_subframe_end;
  context.loop_subframe_skip = loop_data.loop_subframe_skip;
}

/** Updates the five loop fields of a guest XMA context in memory from a guest XMA_LOOP_DATA. */
inline void StoreXmaLoopData(void* context_bytes, const XMA_LOOP_DATA* loop_data) {
  XMA_CONTEXT_DATA context(context_bytes);
  ApplyXmaLoopData(context, *loop_data);
  context.Store(context_bytes);
}

}  // namespace rex::kernel
