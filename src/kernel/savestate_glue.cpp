/**
 * rex::savestate kernel glue (rexkernel.dll): wires savestate core (rexbase.dll) to TitleState,
 * GuestAddressSpace, ThreadRegistry, KernelThread, and IGraphicsControl.
 */

#include <rex/kernel/savestate_glue.h>

#include <atomic>

#include <rex/kernel/heap.h>
#include <rex/kernel/object/kernel_thread.h>
#include <rex/kernel/runtime_settings.h>
#include <rex/kernel/thread_state.h>
#include <rex/kernel/title_runtime.h>
#include <rex/logging/log_category.h>
#include <rex/ppc/context.h>

#include "gpu/graphics_control.h"
#include "kernel/categories.h"
#include "kernel/settings_access.h"
#include "kernel/thread_registry.h"
#include "kernel/title_state.h"

namespace rex::savestate {

namespace {

using rex::kernel::KernelThread;
using rex::kernel::TitleState;

constinit std::atomic<TitleState*> g_state{nullptr};
constinit std::atomic<uint64_t> g_discard_frames_final{0};
constinit std::atomic<uint64_t> g_discard_draws_final{0};
constinit std::atomic<uint64_t> g_discard_waits_final{0};

bool SeamProtectOnRelease() {
  return rex::kernel::GetRuntimeSettings().protect_on_release.Get();
}

bool SeamInvalidate(uint32_t guest_address, uint32_t length) {
  return InvalidateGpu(guest_address, length);
}

void LogDisableError(const char* text) {
  REXKRNL_ERROR("{}", text);
}

KernelThread* CurrentKernelThread() {
  return KernelThread::IsInThread() ? KernelThread::GetCallingThread() : nullptr;
}

ThreadRecord* SeamCurrentRecord() {
  KernelThread* const thread = CurrentKernelThread();
  return thread ? thread->GetSavestateRecord() : nullptr;
}

void SeamReadSpLr(uint32_t* sp, uint32_t* lr) {
  *sp = 0;
  *lr = 0;
  KernelThread* const thread = CurrentKernelThread();
  if (!thread || !thread->GetThreadState() || !thread->GetThreadState()->GetContext()) {
    return;
  }
  const PPCContext* const ctx = thread->GetThreadState()->GetContext();
  *sp = ctx->r1.u32;
  *lr = static_cast<uint32_t>(ctx->lr);
}

uint64_t ContextHashOf(KernelThread* thread, uint8_t kind) {
  if (!thread || !thread->GetThreadState()) {
    return 0;
  }
  return CensusCtxHash(kind, thread->GetThreadState()->GetContext());
}

TitleState* ActiveState() {
  if (TitleState* const state = g_state.load(std::memory_order_acquire)) {
    return state;
  }
  if (KernelThread* const thread = CurrentKernelThread()) {
    return &rex::kernel::StateOf(thread->GetRuntime());
  }
  return nullptr;
}

}  // namespace

bool EnableFor(rex::kernel::TitleRuntime& runtime) {
  TitleState& state = rex::kernel::StateOf(runtime);
  rex::kernel::GuestAddressSpace* const memory = state.GetAddressSpace();
  if (!memory) {
    return false;
  }
  SetSeams(Seams{&KindOfCurrentThread, &SeamProtectOnRelease, &SeamInvalidate, &SeamCurrentRecord,
                 &SeamReadSpLr, &KindNameOfCurrentThread});
  const Setup setup{memory->GetVirtualMembase(), memory->GetPhysicalMembase(),
                    memory->GetMapping()};
  if (!Enable(setup)) {
    return false;
  }
  g_discard_frames_final.store(0, std::memory_order_relaxed);
  g_discard_draws_final.store(0, std::memory_order_relaxed);
  g_discard_waits_final.store(0, std::memory_order_relaxed);
  g_state.store(&state, std::memory_order_release);
  return true;
}

bool InvalidateGpu(uint32_t guest_address, uint32_t length) {
  TitleState* const state = g_state.load(std::memory_order_acquire);
  if (!state) {
    return false;
  }
  rex::kernel::GuestAddressSpace* const memory = state->GetAddressSpace();
  if (!memory) {
    return false;
  }
  rex::kernel::BaseHeap* const heap = memory->LookupHeap(guest_address);
  if (!heap || heap->GetHeapType() != rex::kernel::HeapType::kGuestPhysical) {
    return false;
  }
  return static_cast<rex::kernel::PhysicalHeap*>(heap)->TriggerCallbacks(
      guest_address, length, true, true, true, true);
}

GpuDrain DrainGpu(uint32_t timeout_ms) {
  if (!Enabled()) {
    return GpuDrain::kNoGpu;
  }
  TitleState* const state = g_state.load(std::memory_order_acquire);
  if (!state) {
    return GpuDrain::kNoGpu;
  }
  rex::gpu::IGraphicsControl* const graphics = state->GetGraphicsControl();
  if (!graphics) {
    return GpuDrain::kNoGpu;
  }
  return graphics->DrainGpu(timeout_ms);
}

void BeginGpuDiscard() {
  if (!Enabled()) {
    return;
  }
  if (TitleState* const state = g_state.load(std::memory_order_acquire)) {
    if (rex::gpu::IGraphicsControl* const graphics = state->GetGraphicsControl()) {
      graphics->BeginGpuDiscard();
      detail::SetGpuDiscardActive(true);
    }
  }
}

void EndGpuDiscard() {
  detail::SetGpuDiscardActive(false);
  if (!Enabled()) {
    return;
  }
  if (TitleState* const state = g_state.load(std::memory_order_acquire)) {
    if (rex::gpu::IGraphicsControl* const graphics = state->GetGraphicsControl()) {
      graphics->EndGpuDiscard();
    }
  }
}

GpuDiscardStats GetGpuDiscardStats() {
  if (TitleState* const state = g_state.load(std::memory_order_acquire)) {
    if (rex::gpu::IGraphicsControl* const graphics = state->GetGraphicsControl()) {
      return graphics->GetGpuDiscardStats();
    }
  }
  return GpuDiscardStats{
      g_discard_frames_final.load(std::memory_order_relaxed),
      g_discard_draws_final.load(std::memory_order_relaxed),
      g_discard_waits_final.load(std::memory_order_relaxed),
  };
}

void Disable() {
  detail::DisableCore(&LogDisableError);
  detail::SetGpuDiscardActive(false);
  if (TitleState* const state = g_state.exchange(nullptr, std::memory_order_acq_rel)) {
    if (rex::gpu::IGraphicsControl* const graphics = state->GetGraphicsControl()) {
      const GpuDiscardStats final_stats = graphics->GetGpuDiscardStats();
      g_discard_frames_final.store(final_stats.frames, std::memory_order_relaxed);
      g_discard_draws_final.store(final_stats.draws, std::memory_order_relaxed);
      g_discard_waits_final.store(final_stats.waits, std::memory_order_relaxed);
      graphics->ResetGpuDiscard();
    }
  }
}

bool CopyThreadNv(uint32_t thread_id, uint8_t* out) {
  if (!out) {
    return false;
  }
  TitleState* const state = ActiveState();
  if (!state) {
    return false;
  }
  bool ok = false;
  state->GetThreadRegistryImpl().WithThreadLocked(thread_id, [&](KernelThread* thread) {
    if (!thread || !thread->GetThreadState() || !thread->GetThreadState()->GetContext()) {
      return;
    }
    const ThreadRecord rec = ReadThreadRecord(*thread->GetSavestateRecord());
    if (!NvAllowed(rec.kind)) {
      return;
    }
    CopyNvSet(*thread->GetThreadState()->GetContext(), out);
    ok = true;
  });
  return ok;
}

void CopyThreadsNvBatch(const uint32_t* thread_ids, uint8_t* const* outs, bool* oks, size_t count) {
  if (!thread_ids || !outs || !oks || count == 0) {
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    oks[i] = false;
  }
  TitleState* const state = ActiveState();
  if (!state) {
    return;
  }
  state->GetThreadRegistryImpl().ForEachLocked([&](KernelThread* thread) {
    if (!thread || !thread->GetThreadState() || !thread->GetThreadState()->GetContext()) {
      return;
    }
    const uint32_t tid = thread->GetThreadID();
    for (size_t i = 0; i < count; ++i) {
      if (thread_ids[i] != tid || !outs[i]) {
        continue;
      }
      const ThreadRecord rec = ReadThreadRecord(*thread->GetSavestateRecord());
      if (NvAllowed(rec.kind)) {
        CopyNvSet(*thread->GetThreadState()->GetContext(), outs[i]);
        oks[i] = true;
      }
    }
  });
}

bool WriteThreadNv(uint32_t thread_id, const uint8_t* in) {
  if (!in || !CutHeldByCaller()) {
    return false;
  }
  TitleState* const state = ActiveState();
  if (!state) {
    return false;
  }
  bool ok = false;
  state->GetThreadRegistryImpl().WithThreadLocked(thread_id, [&](KernelThread* thread) {
    if (!thread || !thread->GetThreadState() || !thread->GetThreadState()->GetContext()) {
      return;
    }
    const ThreadRecord rec = ReadThreadRecord(*thread->GetSavestateRecord());
    if (!NvAllowed(rec.kind)) {
      return;
    }
    WriteNvSet(*thread->GetThreadState()->GetContext(), in);
    ok = true;
  });
  return ok;
}

void WriteThreadsNvBatch(const uint32_t* thread_ids, const uint8_t* const* ins, bool* oks, size_t count) {
  if (!thread_ids || !ins || !oks || count == 0) {
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    oks[i] = false;
  }
  if (!CutHeldByCaller()) {
    return;
  }
  TitleState* const state = ActiveState();
  if (!state) {
    return;
  }
  state->GetThreadRegistryImpl().ForEachLocked([&](KernelThread* thread) {
    if (!thread || !thread->GetThreadState() || !thread->GetThreadState()->GetContext()) {
      return;
    }
    const uint32_t tid = thread->GetThreadID();
    for (size_t i = 0; i < count; ++i) {
      if (thread_ids[i] != tid || !ins[i]) {
        continue;
      }
      const ThreadRecord rec = ReadThreadRecord(*thread->GetSavestateRecord());
      if (NvAllowed(rec.kind)) {
        WriteNvSet(*thread->GetThreadState()->GetContext(), ins[i]);
        oks[i] = true;
      }
    }
  });
}

void NoteFreeRunning(uint32_t guest_address, uint32_t bytes, const char* name) {
  if (!detail::AddFreeRunning(guest_address, bytes, name)) {
    REXKRNL_ERROR(
        "savestate NoteFreeRunning: full ({} ranges), dropped 0x{:08X} ({} bytes, {})",
        kFreeRunningMax, guest_address, bytes, name ? name : "null");
  }
}

size_t ThreadCensus(ThreadRow* out, size_t capacity, size_t* ended_left_out) {
  size_t listed = 0;
  size_t ended = 0;
  TitleState* const state = ActiveState();
  if (!state) {
    if (ended_left_out) {
      *ended_left_out = 0;
    }
    return 0;
  }
  state->GetThreadRegistryImpl().ForEachLocked([&](KernelThread* thread) {
    if (!thread) {
      return;
    }
    const uint32_t start = thread->IsGuestThread() ? thread->GetCreationParams()->start_address : 0;
    const size_t before = listed;
    CensusAdd(thread->GetThreadID(), start, thread->GetGuestObject(), *thread->GetSavestateRecord(),
              out, capacity, &listed, &ended);
    if (listed > before && before < capacity) {
      out[before].ctx_hash = ContextHashOf(thread, out[before].kind);
    }
  });
  if (ended_left_out) {
    *ended_left_out = ended;
  }
  return listed;
}

size_t ThreadCensusNoHash(ThreadRow* out, size_t capacity, size_t* ended_left_out) {
  size_t listed = 0;
  size_t ended = 0;
  TitleState* const state = ActiveState();
  if (!state) {
    if (ended_left_out) {
      *ended_left_out = 0;
    }
    return 0;
  }
  state->GetThreadRegistryImpl().ForEachLocked([&](KernelThread* thread) {
    if (!thread) {
      return;
    }
    const uint32_t start = thread->IsGuestThread() ? thread->GetCreationParams()->start_address : 0;
    CensusAdd(thread->GetThreadID(), start, thread->GetGuestObject(), *thread->GetSavestateRecord(),
              out, capacity, &listed, &ended);
  });
  if (ended_left_out) {
    *ended_left_out = ended;
  }
  return listed;
}

void FillThreadHashes(ThreadRow* rows, size_t count) {
  if (!rows || count == 0) {
    return;
  }
  TitleState* const state = ActiveState();
  if (!state) {
    return;
  }
  state->GetThreadRegistryImpl().ForEachLocked([&](KernelThread* thread) {
    if (!thread) {
      return;
    }
    const uint32_t tid = thread->GetThreadID();
    for (size_t i = 0; i < count; ++i) {
      if (rows[i].id != tid) {
        continue;
      }
      // Kind 1 and idle host kind 2 rows copy their full NV set directly (nv_restore = true) and
      // skip ctx_hash in SitesDiffer; skip hashing them here unless needed.
      const bool host_idle_kind2 =
          rows[i].kind == 2 && rows[i].start == 0 && rows[i].site == 0 && rows[i].lr == 0;
      if (rows[i].kind == 1 || host_idle_kind2) {
        continue;
      }
      rows[i].ctx_hash = ContextHashOf(thread, rows[i].kind);
    }
  });
}

}  // namespace rex::savestate
