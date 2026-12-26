/**
 * rex::savestate kernel glue: the exports that live in rexkernel.dll because they reach
 * TitleState, GuestAddressSpace, ThreadRegistry, KernelThread, and IGraphicsControl.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <rex/platform.h>
#include <rex/savestate.h>

namespace rex::kernel {
class TitleRuntime;
}  // namespace rex::kernel

namespace rex::savestate {

// Binds the savestate seams (thread_kind, protect_on_release, invalidate, current_record,
// read_sp_lr, thread_kind_name) and calls Enable() with runtime's GuestAddressSpace mapping.
// Call in OnTitleLaunch after TitleState::Load() and before TitleState::Launch().
REX_KERNEL_API bool EnableFor(rex::kernel::TitleRuntime& runtime);

// Fires GPU physical memory invalidation callbacks for [guest_address, guest_address + length)
// after a savestate Load writes through the save view.
REX_KERNEL_API bool InvalidateGpu(uint32_t guest_address, uint32_t length);

// Copies / writes the non-volatile PPC register set (kNvSetBytes) for parked thread `thread_id`.
REX_KERNEL_API bool CopyThreadNv(uint32_t thread_id, uint8_t* out);
REX_KERNEL_API void CopyThreadsNvBatch(const uint32_t* thread_ids, uint8_t* const* outs,
                                       bool* oks, size_t count);
REX_KERNEL_API bool WriteThreadNv(uint32_t thread_id, const uint8_t* in);
REX_KERNEL_API void WriteThreadsNvBatch(const uint32_t* thread_ids, const uint8_t* const* ins,
                                        bool* oks, size_t count);

// Registers a free-running guest memory range (e.g. KeTimeStampBundle uptime) for the judge.
REX_KERNEL_API void NoteFreeRunning(uint32_t guest_address, uint32_t bytes, const char* name);

// Enumerates live kernel threads into `out` (up to `capacity`), optionally reporting ended count.
REX_KERNEL_API size_t ThreadCensus(ThreadRow* out, size_t capacity,
                                   size_t* ended_left_out = nullptr);
// Fast census for park polling: enumerates rows without hashing NV register contexts.
REX_KERNEL_API size_t ThreadCensusNoHash(ThreadRow* out, size_t capacity,
                                         size_t* ended_left_out = nullptr);
// Computes ctx_hash once after parking for rows whose NV set will not be restored directly.
REX_KERNEL_API void FillThreadHashes(ThreadRow* rows, size_t count);

// Drains the command processor ring buffer and awaits submitted host GPU work (M3 pre-swap wait
// release active while draining).
REX_KERNEL_API GpuDrain DrainGpu(uint32_t timeout_ms);

// Rollback GPU discard mode controls (M1/M2 swap-ordinal discard).
REX_KERNEL_API void BeginGpuDiscard();
REX_KERNEL_API void EndGpuDiscard();
REX_KERNEL_API GpuDiscardStats GetGpuDiscardStats();

// Permanently disables savestate at shutdown and clears the glue's runtime pointer.
REX_KERNEL_API void Disable();

}  // namespace rex::savestate
