// Unlocked frame rate, Stage 1 (plan Task 4): the D3D12 unit that makes extra predicted pictures between the game's
// 60 Hz ticks. Its hook lines in the base files are marked `// unlocked`.
//
// Predicates (ruling V33 D-M5): Enabled() = the latched unlocked_frame_rate is 120/240/0; Instrumented() (scene.h) =
// DOA4_UF_DIR is set. With the rate at 60 and no DOA4_UF_ variable both are false and no hook body runs: the exit line
// then reads `unlocked: rate=60 hooks 0 allocations 0`.
//
// Threads: every function here runs on the GPU command processor thread, except Start (SetupContext, also that thread).
#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/xenos/state.h>
#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/host/d3d12/d3d12_api.h"

namespace rex::gpu {
class Presenter;
}  // namespace rex::gpu

namespace rex::gpu::d3d12 {

class D3D12CommandProcessor;
class D3D12Shader;
class DeferredCommandList;

namespace unlocked {

using ::rex::gpu::unlocked::Instrumented;
using ::rex::gpu::unlocked::StandDown;

// The latched rate is 120 / 240 / 0 (read once, at the first call; Start makes that call in SetupContext).
bool Enabled();

// SetupContext's first line, always: latches the switches and logs `unlocked: rate=<60|120|240|0>`.
void Start(D3D12CommandProcessor& cp);

// ShutdownContext, right after AwaitAllQueueOperationsCompletion, always: the dev unit's last rows, drain and files,
// then the exit line (rate 120+: the pass counts; rate 60: `unlocked: rate=60 hooks <H> allocations <A>`).
void AtExit(D3D12CommandProcessor& cp);

// The prediction amount t (DOA4_UF_T, default 0.5), as parsed at the latch.
float PredictT();

// ---- hooks (each call site is behind its predicate; see the design's hook table) ----

// IssueSwap's entry, before any early return (Enabled or Instrumented): numbers the swap; the dev unit's echo line and
// debug-layer control at the first swap.
void OnSwapEntry(D3D12CommandProcessor& cp);

// IssueSwap, after the swap tail's BeginSubmission (Enabled): the stream position where the swap pass starts (Q5).
void MarkSwapTail(const DeferredCommandList& list);

// B3b (brief rev 2 B1): the swap pass's inputs, as the refresher uses them (Enabled).
struct SwapInputs {
  ID3D12Resource* swap_texture = nullptr;  // the frontbuffer texture RequestSwapTexture returned
  D3D12_SHADER_RESOURCE_VIEW_DESC swap_srv = {};
  uint32_t width = 0;  // the guest output's size
  uint32_t height = 0;
  bool use_fxaa = false;
  bool fxaa_extreme = false;
  bool use_pwl_gamma_ramp = false;
  ID3D12Resource* gamma_ramp = nullptr;    // gamma_ramp_buffer_
  ID3D12Resource* fxaa_source = nullptr;   // fxaa_source_texture_ (apply-gamma's destination with FXAA)
  ID3D12Resource* guest_output = nullptr;  // the presenter's: compared only, never written by the unit (G2)
  uint32_t swap_guest_address = 0;         // Batch 4+: frontbuffer guest physical address (key.base_page << 12)
  uint32_t swap_guest_size = 0;            // Batch 4+: frontbuffer unscaled guest byte extent (GetGuestBaseSize)
  uint32_t display_aspect_ratio_x = 16;    // Task 7: presenter aspect ratio for predicted refresh
  uint32_t display_aspect_ratio_y = 9;
};
void NoteSwapInputs(const SwapInputs& inputs);

// IssueSwap's refresher, before its EndSubmission (Enabled): a cache clear in this tick means no replay (R11).
void NoteCacheClear(bool cache_clear_requested);

// IssueSwap, right after RefreshGuestOutput returns (Enabled or Instrumented): the real picture's save and stamps.
void AfterRefresh(D3D12CommandProcessor& cp, gpu::Presenter* presenter, bool refreshed);

struct Context {
  D3D12CommandProcessor* cp = nullptr;
  gpu::Presenter* presenter = nullptr;
  bool refreshed = false;
  bool draining = false;
};

struct PassResult {
  StandDown reason;
  uint64_t fence_value;
};

// IssueSwap's end (Enabled): records and submits the pass; never waits, except on a shot swap with Instrumented().
PassResult MakePredicted(const Context& ctx, float t);

// One fence read of the unit's fence. Value 0 (nothing submitted), or no fence yet, is complete.
bool PassComplete(uint64_t fence_value);

// Task 7: multi-slot pacing inside WAIT_REG_MEM, and while the ring is empty (GPU command thread): waits for the event
// or the timeout and presents each slot that comes due meanwhile.
bool HasPendingPresents();
void WaitForRegisterWake(D3D12CommandProcessor& cp, void* wake_event_native_handle,
                         std::chrono::milliseconds timeout);

// BeginSubmission, before CheckSubmissionFence (Enabled). skip_tick is true during rollback discard/drain.
void OnBeginSubmission(D3D12CommandProcessor& cp, bool skip_tick = false);

// CheckSubmissionFence, before the release block (Enabled).
bool HoldReclaim();
bool ForceRelease();

// The frame opening's frame-indexed reclaims (Enabled; ruling M6).
uint64_t ReclaimFrame(uint64_t frame_completed);
bool SkipFrameReclaim(uint64_t frame_completed);

// EndSubmission, after SubmitBarriers (Enabled or Instrumented): keeps the stream before it executes.
void OnEndSubmission(const DeferredCommandList& list, bool is_swap);

// B3d (DOA4_UF_GPU_TIME=1).
bool GpuTime();
void BeforeRealExecute(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* list, bool is_swap);
void AfterRealExecute(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* list);

// IssueDraw, after UpdateBindings (Enabled or Instrumented).
void OnDraw(D3D12CommandProcessor& cp, const D3D12Shader* vertex_shader, const D3D12Shader* pixel_shader,
            xenos::PrimitiveType primitive_type, uint32_t index_count);

// UpdateBindings, when the vertex float constants get a new buffer (Enabled; ruling Q2).
uint8_t* BeginVertexConstants(ID3D12Resource* resource, size_t offset, size_t size);

// A range of the GPU copy of guest memory the tick writes (Enabled): resolves (RTC) and memexport ranges.
void NoteRange(uint32_t address, uint32_t length, bool scaled);
void NoteMemexportRanges(const std::vector<draw_state::MemExportRange>& ranges);

// A readback buffer released by the base (Enabled): pointer-only match with the kept lists' drop set (R10).
void NoteReadbackReleased(ID3D12Resource* resource);

// The bindless sampler heap overflow reuse (Enabled; ruling Q6): voids an in-flight pass.
void NoteSamplerHeapReuse();

// Rollback GPU drain / discarded swap (Enabled): zero-stall cancellation of pending predicted presents, safe
// transfer of any open kept tick's start-save fence into HoldMachine, and cross-tick capture invalidation.
void OnDrainGpu(D3D12CommandProcessor& cp);

}  // namespace unlocked
}  // namespace rex::gpu::d3d12
